"""Each flow step is traced, and each answer, and only answers, is audited with its evidence."""

import contextvars
from datetime import UTC, datetime

import pytest

from myhealthinsure.domain.errors import MemberInputNeededError, PlanYearNotFoundError
from myhealthinsure.domain.models import AuthContext, CoverageQuestion, RoutingPath
from myhealthinsure.domain.ports import (
    NO_AUDIT,
    NO_MEMBER_RECORD,
    NO_PLAN_CALENDAR,
    NO_TERM_MATCHER,
    AnswerAuditLog,
    FlowTracer,
)
from myhealthinsure.service.agent.flow_ports import FlowPorts
from myhealthinsure.service.coverage_inquiry import PAUSED, CoverageInquiryService
from tests.support.fakes import (
    FakeCoverageLanguageModel,
    FakeGraphStore,
    FakeRecord,
    FakeRetriever,
    FixedCalendar,
    Vocabulary,
    fixed_clock,
)

AUTH = AuthContext("M-1001", "PPO-Gold")
CLOCK = fixed_clock(datetime(2026, 6, 1, 12, tzinfo=UTC))
MRI_RULE = {"procedure": "Knee MRI Scan", "coinsurance": 0.25}


class RecordingTracer(FlowTracer):
    def __init__(self) -> None:
        self.steps: list[str] = []
        self.failed: list[str] = []
        self.runs: list[str] = []

    def run(self, run, work, output):
        result = work()
        self.runs.append(f"{run.conversation_id}|{run.member_id}|{run.message} -> {output(result)}")
        return result

    def step(self, name, work):
        self.steps.append(name)
        try:
            return work()
        except Exception:
            self.failed.append(name)
            raise


class ListAudit(AnswerAuditLog):
    def __init__(self) -> None:
        self.entries = []

    def record(self, entry):
        self.entries.append(entry)


class FailingAudit(AnswerAuditLog):
    def record(self, entry):
        raise RuntimeError("database down")


class Setup:
    def __init__(self) -> None:
        self.tracer = RecordingTracer()
        self.audit = ListAudit()
        self.store = FakeGraphStore([MRI_RULE])
        self.retriever = FakeRetriever(["Imaging: 45% coinsurance"])

    def service(self, llm, matcher=NO_TERM_MATCHER, record=NO_MEMBER_RECORD, audit=None, calendar=NO_PLAN_CALENDAR):
        return CoverageInquiryService(
            FlowPorts(llm, self.store, self.retriever, matcher, calendar, record, CLOCK, self.tracer),
            audit=audit if audit is not None else self.audit)


@pytest.fixture
def setup():
    return Setup()


def test_each_step_of_a_graph_answer_is_traced_in_order(setup):
    setup.service(FakeCoverageLanguageModel(["meniscus tear"], ["MRI"])).answer(
        CoverageQuestion("Is an MRI covered for a meniscus tear?"), AUTH)

    assert setup.tracer.steps == ["extract", "execute_neo4j", "synthesize_graph"]


def test_steps_run_in_the_callers_trace_context(setup):
    # Regression (Java port): steps ran on the flow engine's own threads, so their spans started new
    # traces instead of joining the request's.
    context = contextvars.ContextVar("trace", default=None)
    seen: list[str] = []

    class Contextual(FlowTracer):
        def step(self, name, work):
            seen.append(f"{name}@{context.get()}")
            return work()

    service = CoverageInquiryService(FlowPorts(
        FakeCoverageLanguageModel(["meniscus tear"], ["MRI"]), setup.store, setup.retriever,
        NO_TERM_MATCHER, NO_PLAN_CALENDAR, NO_MEMBER_RECORD, CLOCK, Contextual()), audit=NO_AUDIT)

    token = context.set("request-trace")
    try:
        service.answer(CoverageQuestion("Is an MRI covered?"), AUTH)
    finally:
        context.reset(token)

    assert seen == ["extract@request-trace", "execute_neo4j@request-trace", "synthesize_graph@request-trace"]


def test_a_graph_answer_is_audited_with_the_records_it_was_written_from(setup):
    answer = setup.service(FakeCoverageLanguageModel(["meniscus tear"], ["MRI"], [2026])).answer(
        CoverageQuestion("MRI for a meniscus tear in 2026?"), AUTH)

    [entry] = setup.audit.entries
    assert entry.answered_at == CLOCK()
    assert entry.member_id == "M-1001"
    assert entry.plan_id == "PPO-Gold"
    assert entry.conversation_id
    assert entry.question == "MRI for a meniscus tear in 2026?"
    assert entry.routing_path is RoutingPath.GRAPH
    assert entry.plan_years == (2026,)
    assert entry.terms == ("meniscus tear", "MRI")
    assert entry.graph_records == (MRI_RULE,)
    assert entry.handbook_context == ""
    assert entry.member_record_read is False
    assert entry.answer == answer.response


def test_a_handbook_answer_is_audited_with_the_passages_it_was_written_from(setup):
    llm = FakeCoverageLanguageModel(["meniscus tear"], ["MRI"])
    llm.decline_graph_records = True

    setup.service(llm).answer(CoverageQuestion("Is an MRI covered?"), AUTH)

    [entry] = setup.audit.entries
    assert entry.routing_path is RoutingPath.HANDBOOK
    assert entry.handbook_context == "Imaging: 45% coinsurance"
    assert entry.graph_records == (MRI_RULE,), "what the graph offered, though declined"
    assert setup.tracer.steps == [
        "extract", "execute_neo4j", "synthesize_graph", "vector_fallback", "synthesize_vector"]


def test_a_resumed_answer_is_audited_with_the_approved_condition_under_the_prompts_conversation(setup):
    service = setup.service(FakeCoverageLanguageModel([], []), Vocabulary(), FakeRecord(["M23.26"]))

    with pytest.raises(MemberInputNeededError) as raised:
        service.answer(CoverageQuestion("Do I need prior authorization for an MRI?"), AUTH)
    prompt = raised.value.prompt
    assert setup.audit.entries == [], "a pause is not an answer"

    service.answer(CoverageQuestion("yes"), AUTH, prompt.conversation_id)

    [entry] = setup.audit.entries
    assert entry.conversation_id == prompt.conversation_id
    assert entry.question == "Do I need prior authorization for an MRI?"
    assert entry.member_record_read is True
    assert entry.condition_source == "health_record"
    assert entry.added_conditions == ("Lateral Meniscus Tear",)
    # confirm_condition runs twice: it asks (interrupt() pauses the flow), then runs again on the reply.
    assert setup.tracer.steps == ["extract", "member_record", "confirm_condition", "confirm_condition",
                                  "execute_neo4j", "synthesize_graph"]
    cid = prompt.conversation_id
    assert setup.tracer.runs == [
        f"{cid}|M-1001|Do I need prior authorization for an MRI? -> {PAUSED}",
        f"{cid}|M-1001|yes -> {entry.answer}",
    ]


def test_a_rejected_plan_year_is_not_audited(setup):
    llm = FakeCoverageLanguageModel(["meniscus tear"], ["MRI"], [2030])
    service = setup.service(llm, calendar=FixedCalendar(2027))

    with pytest.raises(PlanYearNotFoundError):
        service.answer(CoverageQuestion("MRI in 2030?"), AUTH)
    assert setup.audit.entries == []


def test_an_audit_failure_does_not_take_the_answer_away(setup):
    answer = setup.service(FakeCoverageLanguageModel(["meniscus tear"], ["MRI"]), audit=FailingAudit()).answer(
        CoverageQuestion("Is an MRI covered?"), AUTH)

    assert answer.routing_path is RoutingPath.GRAPH


def test_a_pause_for_the_members_reply_is_not_a_failed_step(setup):
    """Regression: interrupt() pauses by raising inside the node; the step's span must not record
    that as an error, or every pause shows as a failure in Jaeger, Langfuse and LangSmith."""
    service = setup.service(FakeCoverageLanguageModel([], []), Vocabulary(), FakeRecord(["M23.26"]))

    with pytest.raises(MemberInputNeededError):
        service.answer(CoverageQuestion("Do I need prior authorization for an MRI?"), AUTH)

    assert setup.tracer.steps == ["extract", "member_record", "confirm_condition"]
    assert setup.tracer.failed == []
