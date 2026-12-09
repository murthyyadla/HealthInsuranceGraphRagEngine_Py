"""What the coverage flow's nodes reach the outside world through."""

from __future__ import annotations

from dataclasses import dataclass

from myhealthinsure.domain.ports import (
    NO_MEMBER_RECORD,
    NO_PLAN_CALENDAR,
    NO_TERM_MATCHER,
    NO_TRACER,
    Clock,
    CoverageLanguageModel,
    FlowTracer,
    GraphStore,
    HandbookRetriever,
    MemberHealthRecord,
    PlanCalendar,
    QuestionTermMatcher,
    system_clock,
)


@dataclass(frozen=True)
class FlowPorts:
    """
    - ``matcher`` finds terms the graph knows without a model call; the model extracts terms only
      when it finds none.
    - ``calendar`` knows each plan's latest plan year: questions about later years are rejected.
    - ``member_record`` supplies the member's conditions when the question names a procedure but no
      condition; with NO_MEMBER_RECORD the member is asked which condition instead.
    - ``clock`` gives the latest plan year of a plan ``calendar`` doesn't know: the current calendar
      year.
    - ``tracer`` records each step the flow runs.
    """

    llm: CoverageLanguageModel
    graph_store: GraphStore
    retriever: HandbookRetriever
    matcher: QuestionTermMatcher = NO_TERM_MATCHER
    calendar: PlanCalendar = NO_PLAN_CALENDAR
    member_record: MemberHealthRecord = NO_MEMBER_RECORD
    clock: Clock = system_clock
    tracer: FlowTracer = NO_TRACER
