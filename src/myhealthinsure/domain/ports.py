"""Ports: what the service reaches the outside world through. Adapters implement them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypeVar

from myhealthinsure.domain.models import AnswerAuditEntry, ClinicalTerms, PausedConversation

T = TypeVar("T")

GraphRecord = Mapping[str, Any]
"""One coverage path from the graph: column name to value."""

AnswerTokens = Callable[[str], None]
"""Receives an answer's text in pieces, in order, as the model writes it."""

Clock = Callable[[], datetime]
"""The current time, timezone-aware. Its zone decides "today" and the current calendar year."""


def system_clock() -> datetime:
    """Now, in this machine's local zone."""
    return datetime.now().astimezone()


class CoverageLanguageModel(ABC):
    """The LLM steps of a coverage inquiry."""

    @abstractmethod
    def extract_terms(self, question: str) -> ClinicalTerms: ...

    @abstractmethod
    def answer_from_graph(self, question: str, records: Sequence[GraphRecord]) -> str | None:
        """Answer from graph records, or None when none of them applies to what was asked (e.g. the
        records describe a knee MRI and the question is about a shoulder MRI)."""

    @abstractmethod
    def answer_from_handbook(self, question: str, handbook_context: str) -> str: ...

    def stream_answer_from_graph(
        self, question: str, records: Sequence[GraphRecord], tokens: AnswerTokens
    ) -> str | None:
        """``answer_from_graph``, handing ``tokens`` the answer's text as it is written. Nothing is
        handed over when the records don't apply. By default the answer is handed over whole."""
        answer = self.answer_from_graph(question, records)
        if answer is not None:
            tokens(answer)
        return answer

    def stream_answer_from_handbook(self, question: str, handbook_context: str, tokens: AnswerTokens) -> str:
        """``answer_from_handbook``, handing ``tokens`` the answer's text as it is written."""
        answer = self.answer_from_handbook(question, handbook_context)
        tokens(answer)
        return answer


class GraphStore(ABC):
    """Read-only access to the coverage graph."""

    @abstractmethod
    def find_coverage(
        self, plan_id: str, terms: Sequence[str], plan_years: Sequence[int]
    ) -> list[GraphRecord]:
        """The coverage paths (condition, procedure, coverage rule) in health plan ``plan_id`` whose
        condition or procedure name contains any of ``terms``, ignoring case: in the plan versions of
        ``plan_years`` when it names any, otherwise in the version in effect today. Oldest plan year
        first.

        Raises GraphUnavailableError when the graph can't answer.
        """

    @abstractmethod
    def coverage_query(self) -> str:
        """The query ``find_coverage`` runs, as shown to API callers."""


class HandbookRetriever(ABC):
    @abstractmethod
    def retrieve(self, plan_id: str, query: str) -> list[str]:
        """Handbook passages of health plan ``plan_id`` (ignoring case) relevant to ``query``; empty
        when there is no index or no handbook for that plan.

        Raises HandbookUnavailableError on read faults.
        """


class MemberHealthRecord(ABC):
    """The member's clinical record, e.g. on a FHIR server. It holds protected health information:
    callers log counts, never the codes."""

    @abstractmethod
    def active_condition_codes(self, member_id: str) -> list[str]:
        """The ICD-10 codes of the member's active conditions; empty when the member has none or has
        no record. Raises MemberRecordUnavailableError when the record can't be read."""


class _NoMemberHealthRecord(MemberHealthRecord):
    def active_condition_codes(self, member_id: str) -> list[str]:
        return []


NO_MEMBER_RECORD: MemberHealthRecord = _NoMemberHealthRecord()
"""No record is consulted: the flow answers from the question alone."""


class PausedConversations(ABC):
    """Which conversations are paused for a member's reply."""

    @abstractmethod
    def save(self, conversation: PausedConversation) -> None: ...

    @abstractmethod
    def claim(self, conversation_id: str, member_id: str) -> PausedConversation | None:
        """Removes and returns the paused conversation if it belongs to ``member_id``, so only one
        reply resumes it; another member's conversation is left as it is. The caller checks whether
        it has expired."""

    @abstractmethod
    def remove_expired(self, now: datetime) -> list[str]:
        """Removes the conversations that expired before ``now``, returning their ids."""


class PlanCalendar(ABC):
    """Which plan years each health plan has."""

    @abstractmethod
    def latest_plan_year(self, plan_id: str) -> int | None:
        """The latest plan year of ``plan_id`` (ignoring case), or None when the plan is unknown."""


class _NoPlanCalendar(PlanCalendar):
    def latest_plan_year(self, plan_id: str) -> int | None:
        return None


NO_PLAN_CALENDAR: PlanCalendar = _NoPlanCalendar()
"""Knows no plan: the current calendar year is taken as every plan's latest."""


class QuestionTermMatcher(ABC):
    """Finds the clinical terms a question names using the graph's own vocabulary, without a model
    call. When it finds none, terms are extracted by the CoverageLanguageModel instead."""

    @abstractmethod
    def match(self, question: str | None) -> ClinicalTerms:
        """The terms (and plan years) ``question`` names; ``is_empty()`` when none."""

    def conditions_coded(self, icd10_codes: Collection[str], procedures: Collection[str]) -> list[str]:
        """The conditions the graph knows by these ICD-10 codes that are a reason for any of
        ``procedures``, as ``match`` would name them."""
        return []

    def known_conditions(self, procedures: Collection[str]) -> list[str]:
        """Every condition the graph knows that is a reason for any of ``procedures``, as ``match``
        would name them."""
        return []

    def procedures_for(self, conditions: Collection[str], procedures: Collection[str]) -> list[str]:
        """The ``procedures`` any of ``conditions`` is a reason for; all of them when none is."""
        return list(procedures)


class _NoTermMatcher(QuestionTermMatcher):
    def match(self, question: str | None) -> ClinicalTerms:
        return ClinicalTerms.none()


NO_TERM_MATCHER: QuestionTermMatcher = _NoTermMatcher()
"""Matches nothing, so every question goes to the model."""


class AnswerAuditLog(ABC):
    """Keeps an AnswerAuditEntry for every answer given. Entries hold protected health information."""

    @abstractmethod
    def record(self, entry: AnswerAuditEntry) -> None: ...


class _NoAuditLog(AnswerAuditLog):
    def record(self, entry: AnswerAuditEntry) -> None:
        pass


NO_AUDIT: AnswerAuditLog = _NoAuditLog()
"""Keeps nothing."""


@dataclass(frozen=True)
class FlowRun:
    """One run of the flow, for one message from a member: a new question, or a reply that resumes a
    paused run under the same ``conversation_id``. ``message`` is protected health information."""

    conversation_id: str
    member_id: str
    message: str


class FlowTracer(ABC):
    """Records each step of the coverage flow, e.g. as a tracing span, around the step's work."""

    def run(self, run: FlowRun, work: Callable[[], T], output: Callable[[T], str]) -> T:
        """Runs ``work``, the whole flow for ``run``, recording it as one unit that its steps belong
        to. ``output`` gives what the member is told, from ``work``'s result."""
        return work()

    @abstractmethod
    def step(self, name: str, work: Callable[[], T]) -> T:
        """Runs ``work``, recording it as the flow step ``name``."""


class _NoTracer(FlowTracer):
    def step(self, name: str, work: Callable[[], T]) -> T:
        return work()


NO_TRACER: FlowTracer = _NoTracer()
"""Records nothing: runs the step."""
