"""The ontology, its seeder, the term matcher, and Neo4jGraphStore against a mocked driver."""

from datetime import UTC, date, datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from neo4j import READ_ACCESS
from neo4j.exceptions import ClientError, ServiceUnavailable, TransientError

from myhealthinsure.adapter.neo4j import drivers, ontology, seeder
from myhealthinsure.adapter.neo4j.graph_store import Neo4jGraphStore, searchable_terms
from myhealthinsure.adapter.neo4j.term_matcher import OntologyPlanCalendar, OntologyTermMatcher, years
from myhealthinsure.domain.errors import GraphUnavailableError
from myhealthinsure.domain.models import ClinicalTerms
from tests.support.fakes import fixed_clock

PLAN = "PPO-Gold"
MRI_RULE = {"procedure": "Knee MRI Scan", "copay": "$250"}
CLOCK = fixed_clock(datetime(2026, 12, 7, 15, tzinfo=UTC))
TODAY = date(2026, 12, 7)


# --- Neo4jGraphStore ------------------------------------------------------------------------------

class Driver:
    """A mocked driver whose read transactions return ``rows``."""

    def __init__(self, rows=(), error=None):
        self.driver = MagicMock()
        self.session = MagicMock()
        self.tx = MagicMock()
        self.driver.session.return_value.__enter__.return_value = self.session
        records = []
        for row in rows:
            record = MagicMock()
            record.data.return_value = row
            records.append(record)
        self.tx.run.return_value = records
        if error is not None:
            self.session.execute_read.side_effect = error
        else:
            self.session.execute_read.side_effect = lambda work: work(self.tx)

    def store(self, clock=CLOCK):
        return Neo4jGraphStore(self.driver, 5.0, clock)

    def ran(self):
        return self.tx.run.call_args.args


def params(terms, plan_years=(), plan_id=PLAN, as_of=TODAY):
    return {"plan_id": plan_id, "terms": terms, "plan_years": list(plan_years), "as_of": as_of}


def test_looks_coverage_up_as_of_today_so_only_the_current_plan_year_answers():
    # 23:30 on 31 Dec in New York is already 1 Jan in UTC: the clock's zone decides the day.
    new_york = timezone(timedelta(hours=-5))
    new_years_eve = fixed_clock(datetime(2027, 1, 1, 4, 30, tzinfo=UTC).astimezone(new_york))
    neo4j = Driver()

    neo4j.store(new_years_eve).find_coverage(PLAN, ["MRI"], [])

    assert neo4j.ran() == (ontology.COVERAGE_QUERY, params(["MRI"], as_of=date(2026, 12, 31)))
    assert "size($plan_years) = 0 AND pv.validFrom <= $as_of AND $as_of <= pv.validTo" in ontology.COVERAGE_QUERY


def test_named_plan_years_are_looked_up_instead_of_todays_version_oldest_first():
    neo4j = Driver()
    neo4j.store().find_coverage(PLAN, ["meniscus tear"], [2025, 2026])

    assert neo4j.ran() == (ontology.COVERAGE_QUERY, params(["meniscus tear"], [2025, 2026]))
    assert "version.planYear IN $plan_years" in ontology.COVERAGE_QUERY
    assert "ORDER BY plan_year" in ontology.COVERAGE_QUERY


def test_looks_coverage_up_only_in_the_members_plan():
    neo4j = Driver()
    neo4j.store().find_coverage("HMO-Silver", ["MRI"], [])

    assert neo4j.ran() == (ontology.COVERAGE_QUERY, params(["MRI"], plan_id="HMO-Silver"))
    assert "toLower(plan.planId) = toLower($plan_id)" in ontology.COVERAGE_QUERY


def test_returns_each_matching_record_as_a_map():
    neo4j = Driver([MRI_RULE])
    assert neo4j.store().find_coverage(PLAN, ["meniscus tear", "Imaging"], []) == [MRI_RULE]


def test_neo4j_dates_become_iso_strings():
    from neo4j.time import Date

    neo4j = Driver([{"plan_version": {"validFrom": Date(2026, 1, 1)}}])
    assert neo4j.store().find_coverage(PLAN, ["MRI"], []) == [{"plan_version": {"validFrom": "2026-01-01"}}]


def test_terms_reach_neo4j_only_as_a_parameter_never_in_the_query_text():
    hostile = "x' OR 1=1 DETACH DELETE c //"
    neo4j = Driver()
    neo4j.store().find_coverage(PLAN, [hostile], [])

    assert neo4j.ran() == (ontology.COVERAGE_QUERY, params([hostile]))
    assert neo4j.store().coverage_query() == ontology.COVERAGE_QUERY


def test_blank_too_short_and_repeated_terms_are_not_searched():
    # "" matches every name and "er" matches "Lateral"; "mri" repeats "MRI".
    assert searchable_terms([" MRI ", "", "  ", None, "er", "mri", "Imaging"]) == ["MRI", "Imaging"]


def test_no_searchable_terms_means_no_query_at_all():
    neo4j = Driver()
    assert neo4j.store().find_coverage(PLAN, ["", "er"], []) == []
    neo4j.driver.session.assert_not_called()


def test_runs_only_in_a_read_transaction_with_a_timeout():
    neo4j = Driver([MRI_RULE])
    neo4j.store().find_coverage(PLAN, ["meniscus tear"], [])

    neo4j.driver.session.assert_called_once_with(default_access_mode=READ_ACCESS)
    [work] = neo4j.session.execute_read.call_args.args
    assert work.timeout == 5.0
    neo4j.session.execute_write.assert_not_called()
    neo4j.driver.session.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("error", [
    ServiceUnavailable("Couldn't connect to neo4j-db:7687"),
    ClientError("Writing in read access mode not allowed"),
    TransientError("query exceeded 5s"),
])
def test_driver_failures_surface_as_graph_unavailable(error):
    neo4j = Driver(error=error)
    with pytest.raises(GraphUnavailableError) as raised:
        neo4j.store().find_coverage(PLAN, ["meniscus tear"], [])
    assert raised.value.__cause__ is error


def test_one_driver_serves_every_query_until_closed():
    neo4j = Driver([MRI_RULE])
    store = neo4j.store()
    store.find_coverage(PLAN, ["meniscus tear"], [])
    store.find_coverage(PLAN, ["Knee MRI"], [])
    neo4j.driver.close.assert_not_called()

    store.close()
    neo4j.driver.close.assert_called_once()


def test_driver_has_a_connection_timeout_and_never_retries_transactions():
    assert drivers.config(3.0) == {"connection_timeout": 3.0, "max_transaction_retry_time": 0}


# --- Ontology and seeding -------------------------------------------------------------------------

def seed(seeded_in):
    driver = MagicMock()
    session = driver.session.return_value.__enter__.return_value
    seeder.seed(driver, 7.0, seeded_in)
    return [(c.args[0], c.args[1]) for c in session.run.call_args_list]


def test_wipes_then_constrains_then_creates_nodes_relationships_and_plans_with_a_timeout():
    ran = seed(2026)

    expected = [ontology.WIPE_STATEMENT, ontology.DROP_LEGACY_CONSTRAINT, ontology.PLAN_ID_CONSTRAINT,
                *ontology.NODE_STATEMENTS, *ontology.RELATIONSHIP_STATEMENTS, ontology.PLAN_STATEMENT]
    assert [query.text for query, _ in ran] == expected
    assert ran[-1][1]["plan_id"] == "PPO-Gold"
    assert ran[-1][1]["plan_name"] == "PPO Gold"
    assert ran[-1][1]["plan_type"] == "PPO"
    assert {query.timeout for query, _ in ran} == {7.0}


def rule_of(version):
    """The version's one MRI benefit, the same for every MRI."""
    assert [rule["procedure"] for rule in version["rules"]] == ["P002", "P003", "P004", "P005", "P006", "P007"]
    first, *others = [rule["properties"] for rule in version["rules"]]
    assert all(other == first for other in others)
    return first


def test_ppo_gold_has_a_2025_a_2026_and_a_2027_version_with_their_own_mri_rule():
    versions = ontology.plan_versions("PPO-Gold")

    assert [v["planYear"] for v in versions] == [2025, 2026, 2027]
    for version in versions:
        year = version["planYear"]
        assert version["validFrom"] == date(year, 1, 1)
        assert version["validTo"] == date(year, 12, 31)
    assert rule_of(versions[0]) == {"service": "MRI", "copay": 150, "priorAuth": False}
    # 2026 is the handbook's coverage period: its MRI terms.
    assert rule_of(versions[1]) == {"service": "MRI", "coinsurance": 0.45, "priorAuth": False,
                                    "deductibleApplies": False}
    assert rule_of(versions[2]) == {"service": "MRI", "coinsurance": 0.45, "priorAuth": False,
                                    "deductibleApplies": False}


def test_a_plans_latest_plan_year_is_its_last_version():
    assert ontology.latest_plan_year("ppo-gold") == 2027
    assert ontology.latest_plan_year("HMO-Silver") is None
    assert OntologyPlanCalendar().latest_plan_year("PPO-GOLD") == 2027
    assert OntologyPlanCalendar().latest_plan_year("HMO-Silver") is None


def test_reseeding_in_a_later_year_keeps_every_plan_version_unchanged():
    # Regression (Java port): terms were once keyed by years back from the seed date, so re-seeding in a
    # new year shifted every year's terms onto the next.
    def versions(year):
        return next(p["versions"] for q, p in seed(year) if q.text == ontology.PLAN_STATEMENT)

    assert versions(2027) == versions(2026)


def test_a_plan_without_a_version_this_year_is_reported_rather_than_filled_in():
    assert ontology.plans_without_version(2027) == []
    assert ontology.plans_without_version(2028) == ["PPO-Gold"]


def test_every_rule_applies_to_a_seeded_procedure():
    for plan_id in ontology.plan_ids():
        for version in ontology.plan_versions(plan_id):
            for rule in version["rules"]:
                assert rule["procedure"] in ontology.PROCEDURE_IDS
                assert any(f"fhir_id: '{rule['procedure']}'" in s for s in ontology.NODE_STATEMENTS)


def test_every_seeded_label_and_relationship_is_used_by_the_coverage_query():
    statements = [*ontology.NODE_STATEMENTS, *ontology.RELATIONSHIP_STATEMENTS, ontology.PLAN_STATEMENT]
    for name in ["FHIR_Condition", "FHIR_Procedure", "HealthPlan", "PlanVersion", "CoverageRule",
                 "INDICATES_PROCEDURE", "HAS_VERSION", "HAS_RULE", "APPLIES_TO"]:
        assert any(name in s for s in statements)
        assert name in ontology.COVERAGE_QUERY


def test_every_version_property_is_written_by_the_plan_statement():
    for key in ["planYear", "validFrom", "validTo"]:
        assert f"{key}: v.{key}" in ontology.PLAN_STATEMENT


def test_the_alias_regex_reaches_cypher_as_a_word_boundary():
    assert r"'(?s).*\\b' + alias + '\\b.*'" in ontology.COVERAGE_QUERY


def test_one_plan_node_per_plan_id_is_enforced_and_the_old_rule_constraint_is_dropped():
    assert "IF NOT EXISTS" in ontology.PLAN_ID_CONSTRAINT
    assert "plan.planId IS UNIQUE" in ontology.PLAN_ID_CONSTRAINT
    assert ontology.DROP_LEGACY_CONSTRAINT == "DROP CONSTRAINT coverage_rule_version IF EXISTS"


def test_a_knee_mri_is_indicated_for_either_meniscus_tear_and_each_link_is_seeded_once():
    def indication(condition_id, procedure_id):
        return (f"MATCH (c:FHIR_Condition {{fhir_id: '{condition_id}'}}), (p:FHIR_Procedure {{fhir_id: "
                f"'{procedure_id}'}}) CREATE (c)-[:INDICATES_PROCEDURE]->(p)")

    assert indication("C001", "P002") in ontology.RELATIONSHIP_STATEMENTS
    assert indication("C002", "P002") in ontology.RELATIONSHIP_STATEMENTS
    assert len(set(ontology.RELATIONSHIP_STATEMENTS)) == len(ontology.RELATIONSHIP_STATEMENTS)


def test_clinical_nodes_render_as_the_seed_statements():
    assert ontology.NODE_STATEMENTS[0] == (
        "CREATE (:FHIR_Condition {fhir_id: 'C001', icd10_code: 'M23.26', display_name: 'Lateral Meniscus Tear', "
        "aliases: ['meniscus tear', 'torn meniscus', 'meniscal tear', 'lateral meniscus']})")
    assert ontology.NODE_STATEMENTS[-6] == (
        "CREATE (:FHIR_Procedure {fhir_id: 'P002', cpt_code: '73721', display_name: 'Knee MRI Scan', "
        "aliases: ['knee mri']})")
    assert ontology.PROCEDURE_IDS == ("P001", "P002", "P003", "P004", "P005", "P006", "P007")


def test_generic_aliases_are_not_seeded():
    # COVERAGE_QUERY matches aliases inside a term: "mri" would make "Brain MRI Scan" find every MRI.
    for node in ontology.CLINICAL_NODES:
        for generic in node.generic_aliases:
            assert f"'{generic}'" not in node.create_statement()


def test_every_procedure_is_indicated_by_a_condition_the_member_can_be_offered():
    for procedure in ontology.nodes_of(ontology.ClinicalKind.PROCEDURE):
        assert matcher.known_conditions([procedure.display_name]), procedure.display_name


def test_a_seeded_procedures_body_site_is_not_listed_as_one_without_rules():
    for node in ontology.CLINICAL_NODES:
        assert not set(node.body_sites) & set(ontology.OTHER_BODY_SITES)


def test_clinical_values_that_could_break_a_seed_statement_are_rejected():
    with pytest.raises(ValueError):
        ontology.ClinicalNode(ontology.ClinicalKind.CONDITION, "C9", "X", "O'Brien Syndrome", ("obrien",))


def test_seeded_plan_ids_match_ignoring_case():
    assert ontology.seeded_plan_id("ppo-GOLD") == "PPO-Gold"
    assert ontology.seeded_plan_id("HMO-Silver") is None


def test_aliases_render_as_a_cypher_list_and_unsafe_ones_are_rejected():
    assert ontology.aliases("mri", "knee mri") == "['mri', 'knee mri']"
    for unsafe in ["MRI", "mri.*", "o'neil", " mri", "mri  scan", ""]:
        with pytest.raises(ValueError):
            ontology.aliases(unsafe)


# --- OntologyTermMatcher --------------------------------------------------------------------------

matcher = OntologyTermMatcher()
ALL_MRIS = ("Knee MRI Scan", "Shoulder MRI Scan", "Lumbar Spine MRI Scan", "Brain MRI Scan",
            "Hip MRI Scan", "Cervical Spine MRI Scan")


def test_a_procedure_named_by_alias_becomes_its_display_name():
    terms = matcher.match("Do I need prior authorization for a knee MRI?")
    assert terms.symptoms == ()
    assert terms.benefits == ("Knee MRI Scan",)
    assert terms.plan_years == ()


def test_a_comparison_gets_its_conditions_procedure_and_plan_years():
    terms = matcher.match("compare plan details for torn meniscus MRI in 2026 and 2025.")
    assert terms.symptoms == ("Lateral Meniscus Tear", "Medial Meniscus Tear")
    assert terms.benefits == ("Knee MRI Scan",)
    assert terms.plan_years == (2025, 2026)


def test_a_specific_condition_is_not_also_matched_by_the_alias_its_name_contains():
    assert matcher.match("MRI for a medial meniscus tear in 2027").symptoms == ("Medial Meniscus Tear",)
    assert matcher.match("is it for my Lateral Meniscus Tear?").symptoms == ("Lateral Meniscus Tear",)
    assert matcher.match("medial meniscus").symptoms == ("Medial Meniscus Tear",)


def test_a_generic_mention_elsewhere_still_matches_both():
    assert matcher.match("a medial meniscus tear, or is any meniscal tear covered?").symptoms == (
        "Lateral Meniscus Tear", "Medial Meniscus Tear")


def test_plurals_and_case_still_match():
    assert matcher.match("ARE MRIs COVERED FOR MENISCAL TEARS?").all() == [
        "Lateral Meniscus Tear", "Medial Meniscus Tear", "Knee MRI Scan"]


def test_a_procedure_at_a_body_site_the_graph_has_no_rules_for_matches_no_terms():
    for question in ("Is an ankle MRI covered?", "How much will I pay for an MRI of my wrist?",
                     "Do I need prior authorization for a chest MRI in 2027?"):
        terms = matcher.match(question)
        assert terms.is_empty(), question
        assert terms.other_body_site, question
    assert matcher.match("Do I need prior authorization for a chest MRI in 2027?").plan_years == (2027,)


def test_the_procedures_own_body_site_or_none_still_matches_it():
    assert matcher.match("Is a knee MRI covered?").benefits == ("Knee MRI Scan",)
    assert matcher.match("Is an MRI covered?").benefits == ALL_MRIS
    assert not matcher.match("Is an MRI covered?").other_body_site
    assert matcher.match("Is an MRI of my knee or ankle covered?").benefits == ("Knee MRI Scan",)


@pytest.mark.parametrize(("question", "procedures"), [
    ("Is a shoulder MRI covered?", ("Shoulder MRI Scan",)),
    ("How much will I pay for an MRI of my lower back?", ("Lumbar Spine MRI Scan",)),
    ("Is a lumbar spine MRI covered?", ("Lumbar Spine MRI Scan",)),
    ("Is a head MRI covered?", ("Brain MRI Scan",)),
    ("Is a hip MRI covered?", ("Hip MRI Scan",)),
    ("How much will I pay for an MRI of my neck?", ("Cervical Spine MRI Scan",)),
    ("Is a cervical spine MRI covered?", ("Cervical Spine MRI Scan",)),
    ("Is an MRI for cervical cancer covered?", ALL_MRIS),
    ("Is magnetic resonance imaging of the brain covered?", ("Brain MRI Scan",)),
    ("Is an MRI of my knee or shoulder covered?", ("Knee MRI Scan", "Shoulder MRI Scan")),
])
def test_an_mri_is_the_one_at_the_body_site_the_question_names(question, procedures):
    assert matcher.match(question).benefits == procedures


@pytest.mark.parametrize(("condition", "name", "procedure"), [
    ("a torn rotator cuff", "Rotator Cuff Tear", "Shoulder MRI Scan"),
    ("a herniated disc in my lower back", "Lumbar Disc Herniation", "Lumbar Spine MRI Scan"),
    ("a slipped cervical disc or disc herniation", "Cervical Disc Herniation", "Cervical Spine MRI Scan"),
    ("a herniated disc in my neck", "Cervical Disc Herniation", "Cervical Spine MRI Scan"),
    ("avascular necrosis", "Hip Avascular Necrosis", "Hip MRI Scan"),
    ("epilepsy", "Epilepsy", "Brain MRI Scan"),
    ("a medial meniscus tear", "Medial Meniscus Tear", "Knee MRI Scan"),
])
def test_an_mri_at_no_named_site_is_the_one_its_condition_indicates(condition, name, procedure):
    terms = matcher.match(f"Is an MRI covered for {condition}?")
    assert terms.symptoms == (name,)
    assert terms.benefits == (procedure,)


def test_a_herniated_disc_at_no_named_site_is_either_one():
    terms = matcher.match("Is an MRI covered for a herniated disc?")
    assert terms.symptoms == ("Lumbar Disc Herniation", "Cervical Disc Herniation")
    assert terms.benefits == ("Lumbar Spine MRI Scan", "Cervical Spine MRI Scan")


def test_the_query_limit_fits_every_rule_of_a_question_about_the_most_plan_years():
    limit = int(ontology.COVERAGE_QUERY.rsplit("LIMIT ", 1)[1])
    paths = sum(i.procedure_id in ontology.MRI_PROCEDURE_IDS for i in ontology.INDICATIONS)
    assert paths * ClinicalTerms.MAX_PLAN_YEARS <= limit


def test_a_body_site_with_a_condition_the_graph_knows_still_matches():
    terms = matcher.match("Is an ankle MRI covered for a torn meniscus?")
    assert terms.benefits == ("Knee MRI Scan",)
    assert not terms.other_body_site


def test_a_body_site_without_a_procedure_is_not_flagged():
    assert matcher.match("Is physical therapy for my shoulder covered?") == ClinicalTerms.none()


def test_a_question_naming_nothing_the_graph_knows_matches_nothing():
    assert matcher.match("Is a CT scan covered in 2026?").is_empty()
    assert matcher.match("Is primary care covered?").is_empty()
    assert matcher.match(None).is_empty()


def test_codes_and_amounts_are_not_plan_years():
    assert years("CPT 73721 MRI, $2025 or 2,025 dollars") == []
    assert years("MRI in 2025, and 2026") == [2025, 2026]


@pytest.mark.parametrize("listed", ["2026,2027", "2026, 2027", "2026/2027", "2026-2027", "2026 and 2027"])
def test_every_year_of_a_list_is_read_with_or_without_spaces(listed):
    # Regression: "2026,2027" was taken for one number with a thousands comma, so neither year was looked up.
    terms = matcher.match(f"compare plan benefits for Lateral Meniscus Tear in years {listed}")
    assert terms.plan_years == (2026, 2027)


def test_three_years_listed_without_spaces_are_all_read():
    assert years("2025,2026,2027") == [2025, 2026, 2027]


def test_conditions_are_found_by_their_icd10_code_ignoring_case_and_spaces():
    assert matcher.conditions_coded([" m23.26 ", "E11.9"], ALL_MRIS) == ["Lateral Meniscus Tear"]
    assert matcher.conditions_coded(["E11.9"], ALL_MRIS) == []


def test_the_lateral_tear_has_a_lateral_meniscus_code():
    # Regression: it was seeded with ICD-10-CM M23.22, the posterior horn of the medial meniscus.
    assert matcher.conditions_coded(["M23.26"], ALL_MRIS) == ["Lateral Meniscus Tear"]
    assert "Lateral Meniscus Tear" not in matcher.conditions_coded(["M23.22"], ALL_MRIS)


def test_only_conditions_that_indicate_the_procedure_are_offered():
    assert matcher.conditions_coded(["M23.26", "G40.909"], ["Knee MRI Scan"]) == ["Lateral Meniscus Tear"]
    assert matcher.known_conditions(["Knee MRI Scan"]) == ["Lateral Meniscus Tear", "Medial Meniscus Tear"]
    assert matcher.known_conditions(["Brain MRI Scan"]) == ["Epilepsy"]
    assert len(matcher.known_conditions(ALL_MRIS)) == 7


def test_a_condition_picks_the_procedures_it_indicates_and_keeps_them_all_when_none():
    assert matcher.procedures_for(["Rotator Cuff Tear"], ALL_MRIS) == ["Shoulder MRI Scan"]
    assert matcher.procedures_for(["Epilepsy"], ["Knee MRI Scan"]) == ["Knee MRI Scan"]


def test_a_plan_is_seeded_and_returned_with_its_name_beside_its_id():
    assert ontology.PPO_GOLD_NAME == "PPO Gold"
    assert ontology.plan_name("ppo-gold") == "PPO Gold"
    assert ontology.plan_name("HMO-Silver") == "HMO-Silver"
    assert "CREATE (plan:HealthPlan {planId: $plan_id, planName: $plan_name" in ontology.PLAN_STATEMENT
    assert "plan.planName AS plan_name" in ontology.COVERAGE_QUERY


def test_a_plan_is_seeded_and_returned_with_its_type():
    assert ontology.plan_type("ppo-gold") == "PPO"
    assert ontology.plan_type("HMO-Silver") is None
    assert "planType: $plan_type" in ontology.PLAN_STATEMENT
    assert "plan.planType AS plan_type" in ontology.COVERAGE_QUERY
