"""Domain records. Immutable; validated on construction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

from myhealthinsure.domain.errors import AuthenticationError, EmptyQuestionError


class RoutingPath(Enum):
    """Which source the answer was built from. The labels are part of the public API."""

    GRAPH = "Graph Ontology Path (Neo4j)"
    HANDBOOK = "Vector Fallback Path (ChromaDB)"

    @property
    def label(self) -> str:
        return self.value


class GraphOutcome(str, Enum):
    """What querying the coverage graph produced. Only FOUND answers from the graph."""

    FOUND = "FOUND"
    EMPTY = "EMPTY"
    FAILED = "FAILED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    """Records matched, but none applies to what was asked."""


def _blank(value: str | None) -> bool:
    return value is None or not value.strip()


@dataclass(frozen=True)
class AuthContext:
    """Who is asking: the authenticated member and the health plan they belong to."""

    member_id: str
    plan_id: str

    def __post_init__(self) -> None:
        if _blank(self.member_id) or _blank(self.plan_id):
            raise AuthenticationError("Both member_id and plan_id are required.")


@dataclass(frozen=True)
class ClinicalTerms:
    """Clinical symptoms/conditions and the standard SBC benefit categories they map to, plus the
    plan years the question asks about (such as 2025 and 2026 for a comparison). No plan years means
    "the plan year in effect today". Plan years are kept only if plausible (MIN_PLAN_YEAR to
    MAX_PLAN_YEAR: not a CPT code or a dollar amount), distinct and sorted, at most MAX_PLAN_YEARS.

    ``other_body_site``: the question names a procedure the graph knows, but at a body site the graph
    has no rules for ("an ankle MRI", where the graph holds the knee MRI); it then has no terms.
    """

    MIN_PLAN_YEAR = 2000
    MAX_PLAN_YEAR = 2100
    MAX_PLAN_YEARS = 5
    """At most this many years are looked up, so one question can't pull in every version."""

    symptoms: tuple[str, ...] = ()
    benefits: tuple[str, ...] = ()
    plan_years: tuple[int, ...] = ()
    other_body_site: str = ""

    def __init__(
        self,
        symptoms: Iterable[str] | None = None,
        benefits: Iterable[str] | None = None,
        plan_years: Iterable[int | None] | None = None,
        other_body_site: str = "",
    ) -> None:
        years = sorted({
            year for year in (plan_years or ())
            if year is not None and self.MIN_PLAN_YEAR <= year <= self.MAX_PLAN_YEAR
        })
        object.__setattr__(self, "symptoms", tuple(symptoms or ()))
        object.__setattr__(self, "benefits", tuple(benefits or ()))
        object.__setattr__(self, "plan_years", tuple(years[: self.MAX_PLAN_YEARS]))
        object.__setattr__(self, "other_body_site", other_body_site)

    @classmethod
    def none(cls) -> ClinicalTerms:
        return cls()

    def is_empty(self) -> bool:
        """True when no symptom or benefit was found (plan years alone search nothing)."""
        return not self.symptoms and not self.benefits

    def all(self) -> list[str]:
        return [*self.symptoms, *self.benefits]


@dataclass(frozen=True)
class CoverageQuestion:
    text: str

    def __post_init__(self) -> None:
        if not self.text:
            raise EmptyQuestionError("The coverage question is empty.")


@dataclass(frozen=True)
class CoverageAnswer:
    auth: AuthContext
    question: str
    extracted_terms: tuple[str, ...]
    executed_cypher: str
    routing_path: RoutingPath
    response: str


class MemberPromptKind(Enum):
    CONFIRM_RECORD_CONDITION = "CONFIRM_RECORD_CONDITION"
    """May the condition in the member's health record be used for this question?"""
    NAME_CONDITION = "NAME_CONDITION"
    """Which condition is the procedure for?"""


@dataclass(frozen=True)
class MemberPrompt:
    """A question the flow asks the member before it can answer. The flow is paused until the member
    replies in the same conversation.

    ``conditions``: for CONFIRM_RECORD_CONDITION, the conditions found in the member's health record;
    for NAME_CONDITION, conditions the graph knows, as examples.
    """

    conversation_id: str
    kind: MemberPromptKind
    procedures: tuple[str, ...]
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class PausedConversation:
    """A coverage flow paused for a member's reply: whose it is, what they were asked, and until when
    the reply is accepted. The flow's own state is kept separately, by the same id."""

    id: str
    member_id: str
    kind: MemberPromptKind
    expires: datetime

    def expired_at(self, now: datetime) -> bool:
        return self.expires < now


@dataclass(frozen=True)
class AnswerAuditEntry:
    """Why a member got the answer they got, kept so it can be explained later: who asked what, which
    source answered, the evidence it was given, and what the member approved from their record.

    ``graph_records`` is empty when the graph wasn't searched; ``handbook_context`` is "" for a graph
    answer; ``condition_source`` is "health_record", "member" or "".
    """

    answered_at: datetime
    member_id: str
    plan_id: str
    conversation_id: str
    question: str
    routing_path: RoutingPath
    plan_years: tuple[int, ...]
    terms: tuple[str, ...]
    graph_records: tuple[Mapping[str, Any], ...]
    handbook_context: str
    member_record_read: bool
    condition_source: str
    added_conditions: tuple[str, ...]
    answer: str
