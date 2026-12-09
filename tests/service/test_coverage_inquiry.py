"""CoverageInquiryService against in-memory fakes of its ports."""

import logging

import pytest

from myhealthinsure.domain.errors import (
    GraphUnavailableError,
    HandbookUnavailableError,
    PlanYearNotFoundError,
)
from myhealthinsure.domain.models import AuthContext, ClinicalTerms, CoverageQuestion, RoutingPath
from myhealthinsure.domain.ports import NO_TERM_MATCHER
from myhealthinsure.service.coverage_inquiry import CoverageInquiryService
from tests.support.fakes import (
    IN_2026,
    QUERY,
    FakeCoverageLanguageModel,
    FakeGraphStore,
    FakeRetriever,
    FixedCalendar,
    FixedMatcher,
)

AUTH = AuthContext("M-1001", "PPO-GOLD")
QUESTION = CoverageQuestion("Is a knee MRI covered for a meniscus tear?")
MRI_RULE = {"procedure": "Knee MRI Scan", "requirement": "Prior Authorization Required"}
HANDBOOK = ["Diagnostic imaging (MRI): 20% coinsurance after deductible"]


def answer(llm, store, retriever):
    return CoverageInquiryService.build(llm, store, retriever).answer(QUESTION, AUTH)


def answer_in_2026(plan_years, store, retriever):
    llm = FakeCoverageLanguageModel(["torn meniscus"], ["Imaging (MRI)"], plan_years)
    return CoverageInquiryService.build(llm, store, retriever, NO_TERM_MATCHER, clock=IN_2026).answer(QUESTION, AUTH)


def test_graph_records_are_answered_from_the_graph():
    llm, store, retriever = FakeCoverageLanguageModel(), FakeGraphStore([MRI_RULE]), FakeRetriever(HANDBOOK)

    result = answer(llm, store, retriever)

    assert result.routing_path is RoutingPath.GRAPH
    assert result.extracted_terms == ("meniscus tear", "Imaging")
    assert result.executed_cypher == QUERY
    assert store.searches == [["meniscus tear", "Imaging"]]
    assert llm.graph_answers == [[MRI_RULE]]
    assert retriever.queries == []


def test_the_graph_is_searched_only_within_the_members_own_plan():
    store = FakeGraphStore([MRI_RULE])
    answer(FakeCoverageLanguageModel(), store, FakeRetriever(HANDBOOK))
    assert store.plan_ids == [AUTH.plan_id]


def test_the_graph_is_searched_in_the_plan_years_the_question_names():
    llm = FakeCoverageLanguageModel(["torn meniscus"], ["Imaging (MRI)"], [2026, 2025])
    store, retriever = FakeGraphStore([MRI_RULE]), FakeRetriever(HANDBOOK)

    result = answer(llm, store, retriever)

    assert store.plan_years == [[2025, 2026]]
    assert result.routing_path is RoutingPath.GRAPH
    assert retriever.queries == []


def test_a_question_naming_no_year_searches_the_version_in_effect_today():
    store = FakeGraphStore([MRI_RULE])
    answer(FakeCoverageLanguageModel(), store, FakeRetriever(HANDBOOK))
    assert store.plan_years == [[]]


def test_terms_the_matcher_finds_skip_the_model():
    llm = FakeCoverageLanguageModel(["from the model"], [])
    store = FakeGraphStore([MRI_RULE])
    matcher = FixedMatcher(ClinicalTerms(["Lateral Meniscus Tear"], ["Knee MRI Scan"], [2025, 2026]))

    result = CoverageInquiryService.build(llm, store, FakeRetriever(HANDBOOK), matcher, clock=IN_2026).answer(
        QUESTION, AUTH)

    assert llm.extractions == []
    assert store.searches == [["Lateral Meniscus Tear", "Knee MRI Scan"]]
    assert store.plan_years == [[2025, 2026]]
    assert result.extracted_terms == ("Lateral Meniscus Tear", "Knee MRI Scan")
    assert result.routing_path is RoutingPath.GRAPH


def test_a_question_the_matcher_finds_nothing_in_is_extracted_by_the_model():
    llm = FakeCoverageLanguageModel(["chest pain"], ["Emergency room"])
    store = FakeGraphStore([])

    CoverageInquiryService.build(llm, store, FakeRetriever(HANDBOOK), FixedMatcher(ClinicalTerms.none()),
                                 clock=IN_2026).answer(QUESTION, AUTH)

    assert llm.extractions == [QUESTION.text]
    assert store.searches == [["chest pain", "Emergency room"]]


def test_a_future_plan_year_is_rejected_without_searching_the_graph_or_the_handbook():
    store, retriever = FakeGraphStore([MRI_RULE]), FakeRetriever(HANDBOOK)

    with pytest.raises(PlanYearNotFoundError) as raised:
        answer_in_2026([2026, 2027], store, retriever)

    assert raised.value.years == (2027,)
    assert raised.value.latest_plan_year == 2026
    assert store.searches == []
    assert retriever.queries == []


def test_a_future_plan_year_rejection_is_not_logged_as_an_error(caplog):
    # Regression (Java port): the rejection was thrown inside the flow, which logged every refused
    # 2027 question at ERROR with a stack trace, as if the app had failed.
    caplog.set_level(logging.DEBUG)
    with pytest.raises(PlanYearNotFoundError):
        answer_in_2026([2027], FakeGraphStore([]), FakeRetriever(HANDBOOK))

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert "Question about a plan year that doesn't exist rejected" in [r.getMessage() for r in caplog.records]


def test_a_year_after_the_current_one_is_answered_when_the_plan_has_it():
    llm = FakeCoverageLanguageModel(["torn meniscus"], ["Imaging (MRI)"], [2026, 2027])
    store = FakeGraphStore([MRI_RULE])

    result = CoverageInquiryService.build(llm, store, FakeRetriever(HANDBOOK), NO_TERM_MATCHER,
                                          FixedCalendar(2027), clock=IN_2026).answer(QUESTION, AUTH)

    assert result.routing_path is RoutingPath.GRAPH
    assert store.plan_years == [[2026, 2027]]


def test_a_year_after_the_plans_latest_is_rejected_naming_the_latest():
    llm = FakeCoverageLanguageModel(["torn meniscus"], ["Imaging (MRI)"], [2027, 2028])
    store = FakeGraphStore([MRI_RULE])
    service = CoverageInquiryService.build(llm, store, FakeRetriever(HANDBOOK), NO_TERM_MATCHER,
                                           FixedCalendar(2027), clock=IN_2026)

    with pytest.raises(PlanYearNotFoundError) as raised:
        service.answer(QUESTION, AUTH)

    assert raised.value.years == (2028,)
    assert raised.value.latest_plan_year == 2027
    assert store.searches == []


def test_the_current_and_past_plan_years_are_still_answered():
    store = FakeGraphStore([MRI_RULE])
    result = answer_in_2026([2025, 2026], store, FakeRetriever(HANDBOOK))
    assert result.routing_path is RoutingPath.GRAPH
    assert store.plan_years == [[2025, 2026]]


def test_the_handbook_is_searched_only_within_the_members_own_plan():
    retriever = FakeRetriever(HANDBOOK)
    answer(FakeCoverageLanguageModel(), FakeGraphStore([]), retriever)
    assert retriever.plan_ids == [AUTH.plan_id]


def test_graph_records_that_dont_apply_to_the_question_fall_back_to_the_handbook():
    llm = FakeCoverageLanguageModel(["shoulder MRI"], ["Imaging"])
    llm.decline_graph_records = True
    store, retriever = FakeGraphStore([MRI_RULE]), FakeRetriever(HANDBOOK)

    result = answer(llm, store, retriever)

    assert llm.graph_answers == [[MRI_RULE]]
    assert retriever.queries == [QUESTION.text]
    assert result.routing_path is RoutingPath.HANDBOOK
    assert result.response == "HANDBOOK ANSWER from " + HANDBOOK[0]
    assert result.executed_cypher == QUERY


def test_empty_graph_result_falls_back_to_the_handbook():
    llm, retriever = FakeCoverageLanguageModel(), FakeRetriever(HANDBOOK)

    result = answer(llm, FakeGraphStore([]), retriever)

    assert result.routing_path is RoutingPath.HANDBOOK
    assert retriever.queries == [QUESTION.text]
    assert llm.handbook_answers == [HANDBOOK[0]]


def test_question_without_clinical_terms_never_queries_the_graph():
    store = FakeGraphStore([MRI_RULE])

    result = answer(FakeCoverageLanguageModel([], []), store, FakeRetriever(HANDBOOK))

    assert store.searches == []
    assert result.executed_cypher == ""
    assert result.routing_path is RoutingPath.HANDBOOK


def test_graph_outage_falls_back_to_the_handbook():
    llm = FakeCoverageLanguageModel()
    store = FakeGraphStore(error=GraphUnavailableError("ServiceUnavailable: refused"))

    result = answer(llm, store, FakeRetriever(HANDBOOK))

    assert result.routing_path is RoutingPath.HANDBOOK
    assert result.executed_cypher == QUERY
    assert llm.handbook_answers == [HANDBOOK[0]]


def test_empty_handbook_still_answers_with_a_placeholder_context():
    llm = FakeCoverageLanguageModel()
    answer(llm, FakeGraphStore([]), FakeRetriever([]))
    assert llm.handbook_answers == ["No backup policy parameters resolved."]


def test_unreadable_handbook_answers_with_the_fault_as_context():
    llm = FakeCoverageLanguageModel()
    retriever = FakeRetriever(error=HandbookUnavailableError("InternalError: index corrupt"))

    result = answer(llm, FakeGraphStore([]), retriever)

    assert result.routing_path is RoutingPath.HANDBOOK
    assert llm.handbook_answers == ["Vector index read fault: InternalError: index corrupt"]


def test_unexpected_errors_are_not_swallowed():
    store = FakeGraphStore(error=RuntimeError("bug"))
    with pytest.raises(RuntimeError) as raised:
        answer(FakeCoverageLanguageModel(), store, FakeRetriever(HANDBOOK))
    assert raised.value is store.error  # the node's own exception (LangGraph only adds a note to it)


def test_answer_carries_the_callers_auth_context():
    result = answer(FakeCoverageLanguageModel(), FakeGraphStore([MRI_RULE]), FakeRetriever([]))
    assert result.auth == AUTH


def test_streamed_tokens_hand_over_the_answer_returned():
    pieces: list[str] = []
    result = CoverageInquiryService.build(FakeCoverageLanguageModel(), FakeGraphStore([MRI_RULE]),
                                          FakeRetriever([])).answer(QUESTION, AUTH, tokens=pieces.append)
    assert "".join(pieces) == result.response
