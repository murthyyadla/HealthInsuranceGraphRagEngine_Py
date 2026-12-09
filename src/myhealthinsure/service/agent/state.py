"""LangGraph state for one coverage inquiry. Every key is last-write-wins.

Values are plain JSON-able data (strings, numbers, lists, dicts), so any checkpointer (memory or
Postgres) can store a paused flow. Enums are stored by name and read back through the accessors.
"""

from __future__ import annotations

from typing import Any, TypedDict

from myhealthinsure.domain.models import AuthContext, GraphOutcome, RoutingPath
from myhealthinsure.domain.ports import GraphRecord

FROM_RECORD = "health_record"
FROM_MEMBER = "member"


class CoverageState(TypedDict, total=False):
    member_id: str
    plan_id: str
    user_query: str
    extracted_entities: list[str]
    plan_years: list[int]
    """The plan years the question named; empty means the plan year in effect today."""
    rejected_plan_years: list[int]
    """Plan years the question named that are after the plan's latest; the flow stops when any are."""
    latest_plan_year: int
    """The plan's latest plan year, set when the flow stopped for rejected_plan_years."""
    condition_needed: bool
    """The question names a procedure the graph knows but no condition."""
    procedures: list[str]
    """The procedures the question named, when condition_needed."""
    member_record_read: bool
    """The member's health record was read (it may list no condition the graph knows)."""
    member_record_unavailable: bool
    """A configured health record couldn't be read: the search goes ahead without asking."""
    record_conditions: list[str]
    """Conditions the graph knows in the member's health record, proposed for the member to approve."""
    example_conditions: list[str]
    """Conditions the graph links to the procedures, to suggest when asking which condition the question is about."""
    added_conditions: list[str]
    """Conditions added to the question's terms after the member approved or named them."""
    condition_source: str
    """Where added_conditions came from: FROM_RECORD or FROM_MEMBER."""
    executed_cypher: str
    """The graph query that ran, or "" when the graph was not queried."""
    graph_results: list[dict[str, Any]]
    graph_outcome: str
    vector_context: str
    final_response: str
    routing_path_taken: str


def initial(question: str, auth: AuthContext) -> CoverageState:
    return CoverageState(
        member_id=auth.member_id,
        plan_id=auth.plan_id,
        user_query=question,
        extracted_entities=[],
        plan_years=[],
        rejected_plan_years=[],
        condition_needed=False,
        procedures=[],
        member_record_read=False,
        member_record_unavailable=False,
        record_conditions=[],
        example_conditions=[],
        added_conditions=[],
        condition_source="",
        executed_cypher="",
        graph_results=[],
        graph_outcome=GraphOutcome.EMPTY.value,
        vector_context="",
        final_response="",
    )


def graph_outcome(state: CoverageState) -> GraphOutcome:
    return GraphOutcome(state.get("graph_outcome", GraphOutcome.EMPTY.value))


def routing_path(state: CoverageState) -> RoutingPath | None:
    name = state.get("routing_path_taken")
    return RoutingPath[name] if name else None


def graph_results(state: CoverageState) -> list[GraphRecord]:
    return list(state.get("graph_results", []))
