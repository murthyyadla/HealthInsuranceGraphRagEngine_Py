"""Use case: answer a member's coverage question from the graph, or the handbook as fallback."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timedelta
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from myhealthinsure.domain.errors import MemberInputNeededError, PlanYearNotFoundError
from myhealthinsure.domain.models import (
    AnswerAuditEntry,
    AuthContext,
    CoverageAnswer,
    CoverageQuestion,
    MemberPromptKind,
    PausedConversation,
    RoutingPath,
)
from myhealthinsure.domain.ports import (
    NO_AUDIT,
    NO_MEMBER_RECORD,
    NO_PLAN_CALENDAR,
    NO_TERM_MATCHER,
    AnswerAuditLog,
    AnswerTokens,
    Clock,
    CoverageLanguageModel,
    FlowRun,
    GraphStore,
    HandbookRetriever,
    MemberHealthRecord,
    PlanCalendar,
    QuestionTermMatcher,
    system_clock,
)
from myhealthinsure.log import kv
from myhealthinsure.service.agent import coverage_graph, member_replies
from myhealthinsure.service.agent.flow_ports import FlowPorts
from myhealthinsure.service.agent.state import CoverageState, initial, routing_path
from myhealthinsure.service.conversation_store import ConversationStore

log = logging.getLogger(__name__)

REPLY_WINDOW = timedelta(minutes=15)
"""How long a paused flow waits for the member's reply."""
SWEEP_INTERVAL = timedelta(minutes=1)
"""How often expired paused flows are cleared away (a claim checks expiry itself)."""
PAUSED = "(paused for the member's reply)"
"""What a run that paused for the member's reply is recorded as having said."""


class CoverageInquiryService:
    """Answers a member's coverage question. The flow may pause to ask the member something
    (MemberInputNeededError); their reply, sent with the prompt's conversation id, resumes it where it
    stopped."""

    def __init__(
        self,
        ports: FlowPorts,
        conversations: ConversationStore | None = None,
        audit: AnswerAuditLog = NO_AUDIT,
    ) -> None:
        self._ports = ports
        self._conversations = conversations or ConversationStore.in_memory()
        self._audit = audit
        self._flow = coverage_graph.build(ports, self._conversations.checkpoints)
        self._last_sweep: datetime | None = None
        self._sweep_lock = threading.Lock()

    @classmethod
    def build(
        cls,
        llm: CoverageLanguageModel,
        graph_store: GraphStore,
        retriever: HandbookRetriever,
        matcher: QuestionTermMatcher = NO_TERM_MATCHER,
        calendar: PlanCalendar = NO_PLAN_CALENDAR,
        member_record: MemberHealthRecord = NO_MEMBER_RECORD,
        clock: Clock = system_clock,
        conversations: ConversationStore | None = None,
    ) -> CoverageInquiryService:
        """Terms ``matcher`` finds skip the model; the model extracts the rest. A question about a year
        after the member's plan's latest (``calendar``; for a plan it doesn't know, the current
        calendar year on ``clock``) is refused with PlanYearNotFoundError. A question that names a
        procedure but no condition reads ``member_record``: the flow pauses for the member to approve
        the condition it lists, or to name one. Paused flows are kept in ``conversations``."""
        return cls(FlowPorts(llm, graph_store, retriever, matcher, calendar, member_record, clock), conversations)

    @property
    def flow(self) -> CompiledStateGraph:
        """The underlying LangGraph graph, e.g. for drawing it."""
        return self._flow

    def answer(
        self,
        question: CoverageQuestion,
        auth: AuthContext,
        conversation_id: str | None = None,
        tokens: AnswerTokens | None = None,
    ) -> CoverageAnswer:
        """Answers ``question``, or, when ``conversation_id`` names a flow paused for this member and
        ``question`` replies to its prompt, resumes that flow with the reply. A reply that is a new
        question (it names a procedure or a plan year, or doesn't answer the prompt) starts over, and
        the paused flow is dropped. An unknown, expired or other member's conversation id is ignored.

        ``tokens`` is handed the answer's text as it is written. Only the answer that is returned is
        streamed: a graph answer that doesn't apply hands over nothing before the handbook answers.

        Raises PlanYearNotFoundError when the question asks about a plan year after the plan's
        latest, and MemberInputNeededError when the flow paused to ask the member something.
        """
        log.info(
            "Coverage question received",
            extra=kv(member_id=auth.member_id, plan_id=auth.plan_id, question=question.text,
                     conversation_id=conversation_id),
        )
        self._drop_expired()
        flow = self._flow if tokens is None else coverage_graph.build(
            self._ports, self._conversations.checkpoints, tokens)

        paused = self._claim(conversation_id, auth)
        resume: str | None = None
        if paused is not None and conversation_id is not None and self._replies_to(paused.kind, question.text):
            thread_id = conversation_id
            resume = question.text
            log.info("Member replied; resuming the flow",
                     extra=kv(conversation_id=conversation_id, prompt=paused.kind.name))
        else:
            if paused is not None and conversation_id is not None:
                self._release(conversation_id)
            thread_id = str(uuid.uuid4())

        result = self._invoke(flow, thread_id, initial(question.text, auth), resume,
                              FlowRun(thread_id, auth.member_id, question.text))
        if result.get("rejected_plan_years"):
            raise PlanYearNotFoundError(result["rejected_plan_years"], result.get("latest_plan_year", 0))
        path = routing_path(result)
        if path is None:
            raise RuntimeError("Flow ended without an answer")
        answer = CoverageAnswer(
            auth=auth,
            question=result["user_query"],
            extracted_terms=tuple(result.get("extracted_entities", [])),
            executed_cypher=result.get("executed_cypher", ""),
            routing_path=path,
            response=result.get("final_response", ""),
        )
        self._record(result, thread_id, answer)
        log.info(
            "Coverage question answered",
            extra=kv(member_id=auth.member_id, plan_id=auth.plan_id, routing_path=path.label,
                     terms=list(answer.extracted_terms), plan_years=result.get("plan_years", [])),
        )
        return answer

    def _record(self, result: CoverageState, thread_id: str, answer: CoverageAnswer) -> None:
        """Keeps why this answer was given. A failure to keep it is logged, not shown to the member:
        the answer has been written already."""
        try:
            self._audit.record(AnswerAuditEntry(
                answered_at=self._ports.clock(),
                member_id=result["member_id"],
                plan_id=result["plan_id"],
                conversation_id=thread_id,
                question=result["user_query"],
                routing_path=answer.routing_path,
                plan_years=tuple(result.get("plan_years", [])),
                terms=tuple(result.get("extracted_entities", [])),
                graph_records=tuple(result.get("graph_results", [])),
                handbook_context=result.get("vector_context", "")
                if answer.routing_path is RoutingPath.HANDBOOK else "",
                member_record_read=bool(result.get("member_record_read")),
                condition_source=result.get("condition_source", ""),
                added_conditions=tuple(result.get("added_conditions", [])),
                answer=answer.response,
            ))
        except Exception:
            log.warning("Answer audit entry not kept", exc_info=True, extra=kv(conversation_id=thread_id))

    def _claim(self, conversation_id: str | None, auth: AuthContext) -> PausedConversation | None:
        """The flow paused for this member under ``conversation_id``, removed so only one reply
        resumes it. An expired one is dropped."""
        if conversation_id is None:
            return None
        claimed = self._conversations.paused.claim(conversation_id, auth.member_id)
        if claimed is not None and claimed.expired_at(self._ports.clock()):
            self._release(conversation_id)
            claimed = None
        if claimed is None:
            log.info("No paused flow for this conversation", extra=kv(conversation_id=conversation_id))
        return claimed

    def _replies_to(self, kind: MemberPromptKind, reply: str) -> bool:
        """A reply to the prompt, not a new question: it names no procedure or plan year, and it names
        a condition, or declines, or (for the record's condition) approves."""
        terms = self._ports.matcher.match(reply)
        if terms.benefits or terms.plan_years:
            return False
        if terms.symptoms or member_replies.is_refusal(reply):
            return True
        return kind is MemberPromptKind.CONFIRM_RECORD_CONDITION and member_replies.is_approval(reply)

    def _invoke(
        self,
        flow: CompiledStateGraph,
        thread_id: str,
        start: CoverageState,
        resume: str | None,
        traced: FlowRun,
    ) -> CoverageState:
        """Runs the flow, or resumes it with the member's reply (the paused node's interrupt() returns
        it); when it pauses, records the wait and asks the member."""
        config: Any = {"configurable": {"thread_id": thread_id}}

        def run() -> CoverageState | None:
            flow.invoke(start if resume is None else Command(resume=resume), config)
            snapshot = flow.get_state(config)
            return None if snapshot.interrupts else snapshot.values

        try:
            finished = self._ports.tracer.run(
                traced, run, lambda result: result.get("final_response", "") if result else PAUSED)
        except Exception:
            self._release(thread_id)
            raise
        if finished is not None:
            self._release(thread_id)  # a finished flow's state holds member data: drop it
            return finished

        snapshot = flow.get_state(config)
        state: CoverageState = snapshot.values
        prompt = coverage_graph.member_prompt(thread_id, snapshot.interrupts[0].value)
        self._conversations.paused.save(PausedConversation(
            thread_id, state["member_id"], prompt.kind, self._ports.clock() + REPLY_WINDOW))
        log.info("Flow paused for the member's reply",
                 extra=kv(member_id=state["member_id"], conversation_id=thread_id, prompt=prompt.kind.name))
        raise MemberInputNeededError(prompt)

    def _drop_expired(self) -> None:
        """Clears away expired paused flows, at most once per SWEEP_INTERVAL."""
        now = self._ports.clock()
        with self._sweep_lock:
            if self._last_sweep is not None and now < self._last_sweep + SWEEP_INTERVAL:
                return
            self._last_sweep = now
        for conversation_id in self._conversations.paused.remove_expired(now):
            self._release(conversation_id)
            log.info("Paused flow expired", extra=kv(conversation_id=conversation_id))

    def _release(self, thread_id: str) -> None:
        """Drops a flow's saved state."""
        try:
            self._conversations.checkpoints.delete_thread(thread_id)
        except Exception:
            log.debug("No saved flow state to release", extra=kv(conversation_id=thread_id))
