import pytest

from myhealthinsure.domain.errors import AuthenticationError, EmptyQuestionError
from myhealthinsure.domain.models import AuthContext, ClinicalTerms, CoverageQuestion, RoutingPath


def test_empty_question_is_rejected():
    with pytest.raises(EmptyQuestionError):
        CoverageQuestion("")
    with pytest.raises(EmptyQuestionError):
        CoverageQuestion(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("member_id,plan_id", [("", "PPO-GOLD"), ("M-1001", ""), ("  ", "PPO-GOLD"),
                                               (None, "PPO-GOLD")])
def test_auth_context_needs_both_member_and_plan(member_id, plan_id):
    with pytest.raises(AuthenticationError):
        AuthContext(member_id, plan_id)


def test_clinical_terms_list_symptoms_before_benefits():
    assert ClinicalTerms(["meniscus tear"], ["Imaging"]).all() == ["meniscus tear", "Imaging"]


def test_clinical_terms_plan_years_are_distinct_and_sorted_and_default_to_none():
    assert ClinicalTerms([], [], [2026, 2025, 2026]).plan_years == (2025, 2026)
    assert ClinicalTerms(["x"], []).plan_years == ()
    assert ClinicalTerms(None, None, None).plan_years == ()


def test_clinical_terms_keep_only_plausible_plan_years_at_most_five():
    assert ClinicalTerms([], [], [73721, 150, 2025]).plan_years == (2025,)
    assert ClinicalTerms([], [], [2020, 2021, 2022, 2023, 2024, 2025, 2026]).plan_years == (
        2020, 2021, 2022, 2023, 2024)


def test_clinical_terms_with_only_plan_years_are_empty():
    assert ClinicalTerms([], [], [2025]).is_empty()
    assert not ClinicalTerms([], ["Imaging"]).is_empty()


def test_routing_path_labels_are_the_public_contract():
    assert RoutingPath.GRAPH.label == "Graph Ontology Path (Neo4j)"
    assert RoutingPath.HANDBOOK.label == "Vector Fallback Path (ChromaDB)"
