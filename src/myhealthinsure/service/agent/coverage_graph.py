"""LangGraph flow: extract terms -> (when the question names only a procedure: the member's health
record, if configured, then a pause for the member to approve its condition or name one) -> look coverage up in the
graph -> answer, falling back to handbook retrieval when the graph can't answer: no terms, no records,
an outage, or records that don't apply to what was asked. Nodes reach the outside world only through
the domain ports they are given.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from myhealthinsure.domain.errors import (
    GraphUnavailableError,
    HandbookUnavailableError,
    MemberRecordUnavailableError,
)
from myhealthinsure.domain.models import GraphOutcome, MemberPrompt, MemberPromptKind, RoutingPath
from myhealthinsure.domain.ports import NO_MEMBER_RECORD, AnswerTokens, GraphRecord
from myhealthinsure.log import kv
from myhealthinsure.service.agent import member_replies
from myhealthinsure.service.agent.flow_ports import FlowPorts
from myhealthinsure.service.agent.state import (
    FROM_MEMBER,
    FROM_RECORD,
    CoverageState,
    graph_outcome,
    graph_results,
)

log = logging.getLogger(__name__)

NO_HANDBOOK_CONTEXT = "No backup policy parameters resolved."

CONFIRM_CONDITION = "confirm_condition"
ASK_CONDITION = "ask_condition"
PAUSES = (CONFIRM_CONDITION, ASK_CONDITION)
"""The nodes that pause the flow for the member's reply, with interrupt()."""

Update = dict[str, Any]


class _Nodes:
    def __init__(self, ports: FlowPorts, tokens: AnswerTokens | None) -> None:
        self._ports = ports
        # Not in the state: checkpointers store the state, and a callback can't be stored.
        self._tokens = tokens

    def traced(self, name: str, node: Callable[[CoverageState], Update]) -> Callable[[CoverageState], Update]:
        """``node``, recorded by the tracer as the flow step ``name``. A pause (interrupt() raises
        GraphInterrupt) ends the step normally, then reaches LangGraph: it isn't a failure."""

        def run(state: CoverageState) -> Update:
            paused: GraphInterrupt | None = None

            def work() -> Update:
                nonlocal paused
                try:
                    return node(state)
                except GraphInterrupt as e:
                    paused = e
                    return {}

            update = self._ports.tracer.step(name, work)
            if paused is not None:
                raise paused
            return update

        run.__name__ = name
        return run

    def extract(self, state: CoverageState) -> Update:
        """Terms the graph knows are matched directly, which takes no model call: the model's terms
        would only be matched against the same names and aliases. The model extracts terms only for a
        question that names none of them."""
        question = state["user_query"]
        terms = self._ports.matcher.match(question)
        source = "ontology"
        if terms.other_body_site:
            # The graph has no rule for that body site: no model extraction, no graph search, the
            # handbook answers.
            log.info("Procedure at a body site the graph has no rules for",
                     extra=kv(body_site=terms.other_body_site))
        elif terms.is_empty():
            terms = self._ports.llm.extract_terms(question)
            source = "llm"
        log.info(
            "Clinical terms extracted",
            extra=kv(source=source, terms=terms.all(), plan_years=list(terms.plan_years)),
        )
        latest = self._latest_plan_year(state["plan_id"])
        missing = [year for year in terms.plan_years if year > latest]
        if missing:
            # The flow stops rather than raising, which keeps an expected refusal out of the error
            # log; the service refuses the question.
            log.info(
                "Question about a plan year that doesn't exist rejected",
                extra=kv(plan_years=missing, latest_plan_year=latest),
            )
            return {
                "extracted_entities": terms.all(),
                "plan_years": list(terms.plan_years),
                "rejected_plan_years": missing,
                "latest_plan_year": latest,
            }
        # Only procedures the graph knows (matched, not model-extracted) can be paired with a
        # condition: the graph has no rule for anything else.
        condition_needed = (
            source == "ontology"
            and not terms.symptoms
            and bool(terms.benefits)
        )
        return {
            "extracted_entities": terms.all(),
            "plan_years": list(terms.plan_years),
            "condition_needed": condition_needed,
            "procedures": list(terms.benefits),
        }

    def _latest_plan_year(self, plan_id: str) -> int:
        """Plan years after the plan's latest don't exist, and the handbook would answer them with
        today's terms. For a plan the calendar doesn't know, the latest is the current calendar year."""
        latest = self._ports.calendar.latest_plan_year(plan_id)
        return latest if latest is not None else self._ports.clock().year

    def read_member_record(self, state: CoverageState) -> Update:
        """The question names a procedure but not what it's for: the member's health record may say.
        Conditions it lists that the graph links to the procedure are only proposed: the flow pauses before
        CONFIRM_CONDITION for the member to approve them. With none, it pauses before ASK_CONDITION.
        Without a health record configured, the member is asked which condition. When a configured
        record can't be read, the search goes ahead with the question's terms. Conditions are
        protected health information: only counts are logged."""
        procedures = state.get("procedures", [])
        if self._ports.member_record is NO_MEMBER_RECORD:
            log.info("No member health record configured; asking the member which condition")
            return {"example_conditions": self._ports.matcher.known_conditions(procedures)}
        try:
            codes = self._ports.member_record.active_condition_codes(state["member_id"])
        except MemberRecordUnavailableError:
            log.warning("Member health record unavailable; searching without it", exc_info=True)
            return {"member_record_read": False, "member_record_unavailable": True}
        conditions = self._ports.matcher.conditions_coded(codes, procedures)
        log.info(
            "Member health record read",
            extra=kv(active_conditions=len(codes), conditions_in_graph=len(conditions)),
        )
        return {
            "member_record_read": True,
            "record_conditions": conditions,
            "example_conditions": self._ports.matcher.known_conditions(procedures),
        }

    def confirm_condition(self, state: CoverageState) -> Update:
        """Asks "may your record's condition be used?" and pauses for the reply. Approval uses the
        record's conditions; a reply naming a condition uses that one; anything else asks which
        condition it is."""
        proposed = state.get("record_conditions", [])
        procedures = self._ports.matcher.procedures_for(proposed, state.get("procedures", []))
        reply = _ask_member(MemberPromptKind.CONFIRM_RECORD_CONDITION, procedures, proposed)
        named = self._conditions_named(state, reply)
        if named:
            return self._conditions_added(state, named, FROM_MEMBER)
        if member_replies.is_approval(reply):
            return self._conditions_added(state, proposed, FROM_RECORD)
        log.info("Member declined the health record's condition")
        return {}

    def ask_condition(self, state: CoverageState) -> Update:
        """Asks "which condition is it for?" and pauses for the reply. A condition the graph knows is
        searched with the question's terms; otherwise the search goes ahead without one."""
        reply = _ask_member(
            MemberPromptKind.NAME_CONDITION, state.get("procedures", []), state.get("example_conditions", []))
        named = self._conditions_named(state, reply)
        return self._conditions_added(state, named, FROM_MEMBER) if named else {}

    def _conditions_named(self, state: CoverageState, reply: str) -> list[str]:
        """The conditions ``reply`` names. A name several share ("a herniated disc") means the ones that
        are a reason for the question's procedures, when any is: for a neck MRI, the cervical one."""
        named = list(self._ports.matcher.match(reply).symptoms)
        relevant = self._ports.matcher.known_conditions(state.get("procedures", []))
        return [condition for condition in named if condition in relevant] or named

    def _conditions_added(self, state: CoverageState, conditions: list[str], source: str) -> Update:
        """Searches with ``conditions`` and the question's procedures they are a reason for: "an MRI"
        for a rotator cuff tear is the shoulder MRI. The question named no condition of its own."""
        procedures = self._ports.matcher.procedures_for(conditions, state.get("procedures", []))
        log.info("Condition added to the question", extra=kv(source=source))
        return {"extracted_entities": [*procedures, *conditions], "added_conditions": list(conditions),
                "condition_source": source}

    def query_graph(self, state: CoverageState) -> Update:
        terms = state.get("extracted_entities", [])
        if not terms:
            return _graph_outcome("", [], GraphOutcome.EMPTY)
        store = self._ports.graph_store
        query = store.coverage_query()
        try:
            records = store.find_coverage(state["plan_id"], terms, state.get("plan_years", []))
        except GraphUnavailableError:
            log.warning("Graph unavailable; falling back to handbook", exc_info=True)
            return _graph_outcome(query, [], GraphOutcome.FAILED)
        return _graph_outcome(query, records, GraphOutcome.FOUND if records else GraphOutcome.EMPTY)

    def retrieve_handbook(self, state: CoverageState) -> Update:
        try:
            chunks = self._ports.retriever.retrieve(state["plan_id"], state["user_query"])
        except HandbookUnavailableError as e:
            log.warning("Handbook retrieval failed", exc_info=True)
            return {"vector_context": f"Vector index read fault: {e}"}
        return {"vector_context": "\n".join(chunks) if chunks else NO_HANDBOOK_CONTEXT}

    def answer_from_graph(self, state: CoverageState) -> Update:
        llm = self._ports.llm
        question = graph_question(state)
        records = graph_results(state)
        if self._tokens is None:
            response = llm.answer_from_graph(question, records)
        else:
            response = llm.stream_answer_from_graph(question, records, self._tokens)
        if response is None:
            return {"graph_outcome": GraphOutcome.NOT_APPLICABLE.value}
        return _answered(response, RoutingPath.GRAPH)

    def answer_from_handbook(self, state: CoverageState) -> Update:
        llm = self._ports.llm
        question, context = state["user_query"], state.get("vector_context", "")
        if self._tokens is None:
            response = llm.answer_from_handbook(question, context)
        else:
            response = llm.stream_answer_from_handbook(question, context, self._tokens)
        return _answered(response, RoutingPath.HANDBOOK)


def _ask_member(kind: MemberPromptKind, procedures: list[str], conditions: list[str]) -> str:
    """Pauses the flow to ask the member ``kind`` about ``procedures``, and returns their
    reply once the flow is resumed with it (Command(resume=reply)). On resumption LangGraph runs the
    node again from the top, and this call returns the reply instead of pausing: nothing before it in
    a node may have side effects. The value is stored with the paused flow, so it is plain JSON."""
    reply = interrupt({"kind": kind.name, "procedures": list(procedures),
                       "conditions": list(conditions)})
    return str(reply)


def member_prompt(conversation_id: str, value: Any) -> MemberPrompt:
    """What a paused flow asks the member: the value _ask_member paused with."""
    return MemberPrompt(conversation_id, MemberPromptKind[value["kind"]],
                        tuple(value.get("procedures", [])), tuple(value.get("conditions", [])))


def _graph_outcome(query: str, records: list[GraphRecord], outcome: GraphOutcome) -> Update:
    return {
        "executed_cypher": query,
        "graph_results": [dict(record) for record in records],
        "graph_outcome": outcome.value,
    }


def _answered(response: str, path: RoutingPath) -> Update:
    return {"final_response": response, "routing_path_taken": path.name}


def graph_question(state: CoverageState) -> str:
    """The question, plus the condition the member approved or named: the answer step uses a record
    only when its condition matches the question's, and the question named none."""
    added = state.get("added_conditions", [])
    question = state["user_query"]
    if not added:
        return question
    conditions = ", ".join(added)
    if state.get("condition_source") == FROM_RECORD:
        note = (
            "The member confirmed the question is about this active condition from their health "
            f"record: {conditions}. Say that the answer is for this condition from their record."
        )
    else:
        note = f"The member said the question is about this condition: {conditions}."
    return f"{question}\n\n({note})"


def _route_after_extract(state: CoverageState) -> str:
    if state.get("rejected_plan_years"):
        return "plan_year_not_found"
    return "member_record" if state.get("condition_needed") else "search"


def _route_after_member_record(state: CoverageState) -> str:
    if state.get("member_record_unavailable"):
        return "search"
    return "confirm" if state.get("record_conditions") else "ask"


def _route_after_confirmation(state: CoverageState) -> str:
    return "search" if state.get("added_conditions") else "ask"


def _route_after_graph(state: CoverageState) -> str:
    return "graph_path" if graph_outcome(state) is GraphOutcome.FOUND else "fallback_path"


def _route_after_graph_answer(state: CoverageState) -> str:
    return "not_applicable" if graph_outcome(state) is GraphOutcome.NOT_APPLICABLE else "answered"


def build(
    ports: FlowPorts, checkpointer: BaseCheckpointSaver, tokens: AnswerTokens | None = None
) -> CompiledStateGraph:
    """The compiled flow.

    ``checkpointer`` keeps the state of flows paused in CONFIRM_CONDITION or ASK_CONDITION, by
    thread id. ``tokens`` receives the answer's text as it is written; None for a flow that answers
    whole, which can be shared by every question.
    """
    nodes = _Nodes(ports, tokens)
    graph = StateGraph(CoverageState)
    graph.add_node("extract", nodes.traced("extract", nodes.extract))
    graph.add_node("member_record", nodes.traced("member_record", nodes.read_member_record))
    graph.add_node(CONFIRM_CONDITION, nodes.traced(CONFIRM_CONDITION, nodes.confirm_condition))
    graph.add_node(ASK_CONDITION, nodes.traced(ASK_CONDITION, nodes.ask_condition))
    graph.add_node("execute_neo4j", nodes.traced("execute_neo4j", nodes.query_graph))
    graph.add_node("vector_fallback", nodes.traced("vector_fallback", nodes.retrieve_handbook))
    graph.add_node("synthesize_graph", nodes.traced("synthesize_graph", nodes.answer_from_graph))
    graph.add_node("synthesize_vector", nodes.traced("synthesize_vector", nodes.answer_from_handbook))
    graph.add_edge(START, "extract")
    graph.add_conditional_edges(
        "extract",
        _route_after_extract,
        {"search": "execute_neo4j", "member_record": "member_record", "plan_year_not_found": END},
    )
    graph.add_conditional_edges(
        "member_record",
        _route_after_member_record,
        {"confirm": CONFIRM_CONDITION, "ask": ASK_CONDITION, "search": "execute_neo4j"},
    )
    graph.add_conditional_edges(
        CONFIRM_CONDITION, _route_after_confirmation, {"search": "execute_neo4j", "ask": ASK_CONDITION}
    )
    graph.add_edge(ASK_CONDITION, "execute_neo4j")
    graph.add_conditional_edges(
        "execute_neo4j",
        _route_after_graph,
        {"graph_path": "synthesize_graph", "fallback_path": "vector_fallback"},
    )
    graph.add_conditional_edges(
        "synthesize_graph",
        _route_after_graph_answer,
        {"answered": END, "not_applicable": "vector_fallback"},
    )
    graph.add_edge("vector_fallback", "synthesize_vector")
    graph.add_edge("synthesize_vector", END)
    return graph.compile(checkpointer=checkpointer)

