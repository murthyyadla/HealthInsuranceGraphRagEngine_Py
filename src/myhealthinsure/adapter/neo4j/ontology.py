"""The coverage graph's ontology: what the seed command writes and how coverage is looked up.
Keep COVERAGE_QUERY and the seed statements in step: change the ontology here only.

    (:HealthPlan {planId, planName, planType})
      -[:HAS_VERSION {planYear}]-> (:PlanVersion {validFrom, validTo})
      -[:HAS_RULE]-> (:CoverageRule {service, copay | coinsurance, priorAuth})
      -[:APPLIES_TO]-> (:FHIR_Procedure) <-[:INDICATES_PROCEDURE]- (:FHIR_Condition)
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any

COVERAGE_QUERY = r"""MATCH (plan:HealthPlan)-[version:HAS_VERSION]->(pv:PlanVersion)-[:HAS_RULE]->(r:CoverageRule)-[:APPLIES_TO]->(p:FHIR_Procedure)<-[:INDICATES_PROCEDURE]-(c:FHIR_Condition)
WHERE toLower(plan.planId) = toLower($plan_id)
  AND (version.planYear IN $plan_years
       OR (size($plan_years) = 0 AND pv.validFrom <= $as_of AND $as_of <= pv.validTo))
  AND any(term IN $terms WHERE
        toLower(c.display_name) CONTAINS toLower(term)
     OR toLower(p.display_name) CONTAINS toLower(term)
     OR any(alias IN coalesce(c.aliases, []) + coalesce(p.aliases, [])
            WHERE toLower(term) =~ ('(?s).*\\b' + alias + '\\b.*')))
RETURN plan.planId AS plan_id, plan.planName AS plan_name, plan.planType AS plan_type, version.planYear AS plan_year, properties(pv) AS plan_version,
       properties(c) AS condition, properties(p) AS procedure, properties(r) AS coverage_rule
ORDER BY plan_year
LIMIT 50"""
"""Coverage paths in the member's plan ($plan_id, ignoring case), in the plan versions of $plan_years
when that list is not empty, otherwise in the version in effect on $as_of (a date), oldest plan year
first, where ANY of $terms names the condition or the procedure, ignoring case: the display name
contains the term, or the term contains one of the node's aliases as whole words (so "left knee MRI"
finds "Knee MRI Scan" through "knee mri").

A fixed query, not one the LLM writes: generated queries required a condition term AND a procedure
term to match, so one term worded as a benefit category ("Imaging") hid records that were there.
"""

SAFE_ALIAS = re.compile(r"[a-z0-9]+( [a-z0-9]+)*")
"""Aliases become part of a regular expression in COVERAGE_QUERY, so they are limited to lowercase
words of letters and digits. Keep them specific: a generic word such as "imaging" would make every
imaging question match this procedure."""

WIPE_STATEMENT = "MATCH (n) DETACH DELETE n"

DROP_LEGACY_CONSTRAINT = "DROP CONSTRAINT coverage_rule_version IF EXISTS"
"""Constraints outlive the wipe. This one belonged to coverage rules versioned on the rule node
(HL7_CoverageRule), which this ontology replaced with plan versions."""

PLAN_ID_CONSTRAINT = (
    "CREATE CONSTRAINT health_plan_id IF NOT EXISTS\n"
    "FOR (plan:HealthPlan) REQUIRE plan.planId IS UNIQUE"
)
"""One node per health plan, so its versions hang off a single plan."""


def aliases(*values: str) -> str:
    """A Cypher list literal of aliases; fails if one isn't SAFE_ALIAS."""
    for value in values:
        if not SAFE_ALIAS.fullmatch(value):
            raise ValueError(f"Unsafe ontology alias: '{value}'")
    return "[" + ", ".join(f"'{v}'" for v in values) + "]"


class ClinicalKind(Enum):
    """The kinds of clinical node, each with its Neo4j label and the property holding its code."""

    CONDITION = ("FHIR_Condition", "icd10_code")
    PROCEDURE = ("FHIR_Procedure", "cpt_code")

    @property
    def label(self) -> str:
        return self.value[0]

    @property
    def code_property(self) -> str:
        return self.value[1]


@dataclass(frozen=True)
class ClinicalNode:
    """A condition or procedure node: fhir_id, its ICD-10 or CPT code, display_name, aliases and the
    body sites it concerns. The graph seed and the handbook index's chunk metadata both read these."""

    kind: ClinicalKind
    fhir_id: str
    code: str
    display_name: str
    aliases: tuple[str, ...]
    body_sites: tuple[str, ...] = ()
    """Where on the body, as a question would name it ("lumbar", "lower back"); see at_named_site."""
    generic_aliases: tuple[str, ...] = ()
    """Names it shares with nodes at other body sites ("mri", "herniated disc"). They match text, but are
    not seeded: in COVERAGE_QUERY, "mri" would make the term "Brain MRI Scan" find every MRI."""

    def __post_init__(self) -> None:
        for literal in (self.fhir_id, self.code, self.display_name):
            if "'" in literal or "\\" in literal:
                raise ValueError(f"Unsafe ontology value: {literal}")
        aliases(*self.aliases, *self.generic_aliases)

    def create_statement(self) -> str:
        return (
            f"CREATE (:{self.kind.label} {{fhir_id: '{self.fhir_id}', {self.kind.code_property}: "
            f"'{self.code}', display_name: '{self.display_name}', aliases: {aliases(*self.aliases)}}})"
        )


MRI_ALIASES = ("mri", "mri scan", "magnetic resonance imaging")
"""Every MRI's generic_aliases."""

DISC_ALIASES = ("herniated disc", "herniated disk", "slipped disc", "slipped disk", "disc herniation")
"""Every disc herniation's generic_aliases: the body site says which disc."""

CLINICAL_NODES: tuple[ClinicalNode, ...] = (
    ClinicalNode(ClinicalKind.CONDITION, "C001", "M23.26", "Lateral Meniscus Tear",
                 ("meniscus tear", "torn meniscus", "meniscal tear", "lateral meniscus")),
    ClinicalNode(ClinicalKind.CONDITION, "C002", "M23.23", "Medial Meniscus Tear",
                 ("meniscus tear", "torn meniscus", "meniscal tear", "medial meniscus")),
    ClinicalNode(ClinicalKind.CONDITION, "C003", "M75.100", "Rotator Cuff Tear",
                 ("rotator cuff", "torn rotator cuff")),
    ClinicalNode(ClinicalKind.CONDITION, "C004", "M51.26", "Lumbar Disc Herniation",
                 ("herniated lumbar disc",), body_sites=("lumbar", "lower back"), generic_aliases=DISC_ALIASES),
    ClinicalNode(ClinicalKind.CONDITION, "C005", "G40.909", "Epilepsy",
                 ("epileptic", "seizure", "seizure disorder")),
    ClinicalNode(ClinicalKind.CONDITION, "C006", "M87.059", "Hip Avascular Necrosis",
                 ("avascular necrosis", "osteonecrosis", "hip necrosis")),
    ClinicalNode(ClinicalKind.CONDITION, "C007", "M50.20", "Cervical Disc Herniation",
                 ("herniated cervical disc",), body_sites=("cervical", "neck"), generic_aliases=DISC_ALIASES),
    ClinicalNode(ClinicalKind.PROCEDURE, "P001", "29881", "Arthroscopic Meniscectomy",
                 ("meniscectomy", "knee arthroscopy", "arthroscopic knee surgery")),
    ClinicalNode(ClinicalKind.PROCEDURE, "P002", "73721", "Knee MRI Scan",
                 ("knee mri",), body_sites=("knee",), generic_aliases=MRI_ALIASES),
    ClinicalNode(ClinicalKind.PROCEDURE, "P003", "73221", "Shoulder MRI Scan",
                 ("shoulder mri",), body_sites=("shoulder",), generic_aliases=MRI_ALIASES),
    ClinicalNode(ClinicalKind.PROCEDURE, "P004", "72148", "Lumbar Spine MRI Scan",
                 ("lumbar mri", "lumbar spine mri", "lower back mri"),
                 body_sites=("lumbar", "lower back"), generic_aliases=MRI_ALIASES),
    ClinicalNode(ClinicalKind.PROCEDURE, "P005", "70551", "Brain MRI Scan",
                 ("brain mri", "head mri"), body_sites=("brain", "head"), generic_aliases=MRI_ALIASES),
    # The CPT code is the knee MRI's too: 73721 is an MRI of any joint of the lower extremity.
    ClinicalNode(ClinicalKind.PROCEDURE, "P006", "73721", "Hip MRI Scan",
                 ("hip mri",), body_sites=("hip",), generic_aliases=MRI_ALIASES),
    # Not "cervical" alone as a site: "an MRI for cervical cancer" isn't of the neck.
    ClinicalNode(ClinicalKind.PROCEDURE, "P007", "72141", "Cervical Spine MRI Scan",
                 ("cervical mri", "cervical spine mri", "neck mri"),
                 body_sites=("cervical spine", "neck"), generic_aliases=MRI_ALIASES),
)

OTHER_BODY_SITES: tuple[str, ...] = (
    "ankle", "foot", "wrist", "elbow", "spine", "spinal", "upper back", "chest", "breast", "heart",
    "abdomen", "abdominal", "pelvis", "pelvic", "prostate",
)
"""Body sites no seeded procedure concerns. A question naming a procedure at one of these (and no
condition the graph knows) has no rule in the graph: "Is an ankle MRI covered?" goes to the handbook
instead of being read as one of the seeded MRIs. Matched as whole words, also in the plural. When a
procedure is seeded for one of these, move the site to its body_sites."""

NODE_STATEMENTS: tuple[str, ...] = tuple(node.create_statement() for node in CLINICAL_NODES)

PROCEDURE_IDS: tuple[str, ...] = tuple(n.fhir_id for n in CLINICAL_NODES if n.kind is ClinicalKind.PROCEDURE)
"""The procedure ids NODE_STATEMENTS creates; every rule must apply to one of them."""


@dataclass(frozen=True)
class Indication:
    """A procedure (fhir_id) a condition (fhir_id) is a reason for."""

    condition_id: str
    procedure_id: str

    def create_statement(self) -> str:
        return (
            f"MATCH (c:FHIR_Condition {{fhir_id: '{self.condition_id}'}}), (p:FHIR_Procedure {{fhir_id: "
            f"'{self.procedure_id}'}}) CREATE (c)-[:INDICATES_PROCEDURE]->(p)"
        )


INDICATIONS: tuple[Indication, ...] = (
    Indication("C001", "P001"),  # Lateral Meniscus Tear -> Arthroscopic Meniscectomy
    Indication("C002", "P001"),  # Medial Meniscus Tear -> Arthroscopic Meniscectomy
    Indication("C001", "P002"),  # Lateral Meniscus Tear -> Knee MRI Scan
    Indication("C002", "P002"),  # Medial Meniscus Tear -> Knee MRI Scan
    Indication("C003", "P003"),  # Rotator Cuff Tear -> Shoulder MRI Scan
    Indication("C004", "P004"),  # Lumbar Disc Herniation -> Lumbar Spine MRI Scan
    Indication("C005", "P005"),  # Epilepsy -> Brain MRI Scan
    Indication("C006", "P006"),  # Hip Avascular Necrosis -> Hip MRI Scan
    Indication("C007", "P007"),  # Cervical Disc Herniation -> Cervical Spine MRI Scan
)
"""The coverage query reaches a rule only through a condition linked to its procedure: a condition
with no link here is never answered from the graph. A member asking about a procedure is offered only
the conditions linked to it, so every procedure needs one."""

RELATIONSHIP_STATEMENTS: tuple[str, ...] = tuple(i.create_statement() for i in INDICATIONS)
"""Run after the conditions and procedures exist."""


@dataclass(frozen=True)
class Rule:
    """A coverage rule in one plan version, and the procedure (fhir_id) it applies to."""

    procedure_id: str
    properties: Mapping[str, Any]


PPO_GOLD = "PPO-Gold"
"""The seeded plan the handbook PDF describes: the handbook's chunks are tagged with it and name it in
place of the PDF's own plan name (config's HANDBOOK_PLAN_ID default), so graph and handbook answers
name the same plan."""
PPO_GOLD_NAME = "PPO Gold"
PPO_GOLD_PLAN_TYPE = "PPO"

PLAN_NAMES: dict[str, str] = {PPO_GOLD: PPO_GOLD_NAME}
"""Each seeded plan's name, as answers show it; the id (in members' tokens) is what lookups match.
Seeded on the plan node (planName), returned by COVERAGE_QUERY (plan_name), and written into the
handbook's chunks in place of the PDF's plan name and as their plan_name metadata."""

PLAN_TYPES: dict[str, str] = {PPO_GOLD: PPO_GOLD_PLAN_TYPE}
"""Each seeded plan's type (PPO, EPO, HMO...). Seeded on the plan node (planType) and returned by
COVERAGE_QUERY (plan_type); the handbook's chunks state it in place of the PDF's own type. A plan with
no entry has no type in the graph and keeps the PDF's in the handbook."""

INSURER_NAME = "Boston"
"""The insurer's brand, as answers show it: written into the handbook's chunks in place of the PDF's
and stated in the handbook prompt."""

INSURER_COMPANY_NAME = f"{INSURER_NAME} Health and Life Insurance Co."

MRI_PROCEDURE_IDS = ("P002", "P003", "P004", "P005", "P006", "P007")


def mri_rules(**terms: Any) -> tuple[Rule, ...]:
    """The plan's one MRI benefit, as a rule for each MRI: plans price MRIs alike at every body site."""
    return tuple(Rule(pid, {"service": "MRI", **terms}) for pid in MRI_PROCEDURE_IDS)


PLANS: dict[str, dict[int, tuple[Rule, ...]]] = {
    PPO_GOLD: {
        2025: mri_rules(copay=150, priorAuth=False),
        # 2026 matches the handbook PDF (2026 coverage period): MRIs at 45% coinsurance, no limitation
        # listed (so no prior authorization), deductible does not apply.
        2026: mri_rules(coinsurance=0.45, priorAuth=False, deductibleApplies=False),
        2027: mri_rules(coinsurance=0.45, priorAuth=False, deductibleApplies=False),
    },
}
"""Each health plan's rules, by the plan year they apply to. For a new plan year, add its entry and
re-run seed-graph; until then the plan has no version that year, the graph finds nothing and answers
fall back to the handbook. Earlier entries never change. A plan year runs from 1 January to
31 December."""

PLAN_STATEMENT = """CREATE (plan:HealthPlan {planId: $plan_id, planName: $plan_name, planType: $plan_type})
WITH plan
UNWIND $versions AS v
CREATE (plan)-[:HAS_VERSION {planYear: v.planYear}]->(pv:PlanVersion {validFrom: v.validFrom, validTo: v.validTo})
WITH pv, v
UNWIND v.rules AS rule
MATCH (p:FHIR_Procedure {fhir_id: rule.procedure})
CREATE (pv)-[:HAS_RULE]->(r:CoverageRule)-[:APPLIES_TO]->(p)
SET r = rule.properties"""
"""Writes one plan ($plan_id) with a version per entry of $versions, as built by plan_versions, and the
rules of each version. Run after the procedures exist: a rule whose procedure is missing would be
dropped, so the seeder tests check they match."""


def plan_ids() -> list[str]:
    """The plan ids to seed, each written by PLAN_STATEMENT."""
    return sorted(PLANS)


def _whole_words(alias: str) -> re.Pattern[str]:
    return re.compile(r"\b" + re.escape(alias) + r"(?:s|es)?\b")


def _names_site_of(node: ClinicalNode, text: str) -> bool:
    return any(_whole_words(site).search(text.lower()) for site in node.body_sites)


def at_named_site(text: str | None, nodes: Sequence[ClinicalNode]) -> list[ClinicalNode]:
    """``nodes`` without those at body sites other than the ones ``text`` names: "a herniated disc in my
    neck" leaves the cervical one. All of them when it names none of their sites."""
    here = [node for node in nodes if _names_site_of(node, text or "")]
    return [node for node in nodes if node in here or not node.body_sites] if here else list(nodes)


def conditions_meant(text: str | None, mentioned: Sequence[ClinicalNode]) -> list[ClinicalNode]:
    """The ``mentioned`` conditions ``text`` is about, narrowed by the body site it names."""
    return at_named_site(text, [node for node in mentioned if node.kind is ClinicalKind.CONDITION])


def procedures_meant(text: str | None, mentioned: Sequence[ClinicalNode]) -> list[ClinicalNode]:
    """The ``mentioned`` procedures ``text`` is about. "MRI" mentions every MRI, so those are narrowed to
    the ones at a body site it names ("an MRI of my lower back"), otherwise to the ones indicated by a
    condition it names ("an MRI for a rotator cuff tear"); "an MRI" alone leaves them all."""
    procedures = [node for node in mentioned if node.kind is ClinicalKind.PROCEDURE]
    if any(_names_site_of(p, text or "") for p in procedures):
        return at_named_site(text, procedures)
    return procedures_indicated(procedures, conditions_meant(text, mentioned))


def procedures_indicated(
    procedures: Sequence[ClinicalNode], conditions: Sequence[ClinicalNode]
) -> list[ClinicalNode]:
    """The ``procedures`` any of ``conditions`` is a reason for; all of them when none is."""
    return [p for p in procedures if any(indicates(c, p) for c in conditions)] or list(procedures)


def indicates(condition: ClinicalNode, procedure: ClinicalNode) -> bool:
    return Indication(condition.fhir_id, procedure.fhir_id) in INDICATIONS


def other_body_site(text: str | None, mentioned: Sequence[ClinicalNode]) -> str:
    """The body site ``text`` names that none of the ``mentioned`` procedures concerns, when it names a
    procedure but no condition and none of those procedures' own sites; "" otherwise. "an MRI" and
    "a knee MRI" name none; "an ankle MRI" names "ankle"."""
    procedures = [node for node in mentioned if node.kind is ClinicalKind.PROCEDURE]
    if not procedures or any(node.kind is ClinicalKind.CONDITION for node in mentioned):
        return ""
    lower = (text or "").lower()
    if any(_names_site_of(node, lower) for node in procedures):
        return ""
    return next((site for site in OTHER_BODY_SITES if _whole_words(site).search(lower)), "")


def mentioned_in(text: str | None) -> list[ClinicalNode]:
    """The clinical nodes ``text`` names, in ontology order: it contains a node's display name, or one
    of its aliases (generic ones too) as whole words, also in the plural ("MRIs", "meniscal tears"), ignoring case. A node
    is left out when every mention of it lies inside a longer mention of another node: "medial
    meniscus tear" names the medial tear only, though "meniscus tear" is an alias of both tears.
    Handbook chunks are tagged, and questions matched, by this rule."""
    lower = (text or "").lower()
    mentions: dict[ClinicalNode, list[tuple[int, int]]] = {}
    for node in CLINICAL_NODES:
        patterns = [re.compile(re.escape(node.display_name.lower())),
                    *map(_whole_words, (*node.aliases, *node.generic_aliases))]
        spans = [m.span() for pattern in patterns for m in pattern.finditer(lower)]
        if spans:
            mentions[node] = spans

    def inside_longer_mention(span: tuple[int, int], node: ClinicalNode) -> bool:
        return any(
            start <= span[0] and span[1] <= end and end - start > span[1] - span[0]
            for other, spans in mentions.items() if other is not node
            for start, end in spans
        )

    return [node for node, spans in mentions.items()
            if any(not inside_longer_mention(span, node) for span in spans)]


def plan_name(plan_id: str) -> str:
    """The name of seeded plan ``plan_id`` (ignoring case), from PLAN_NAMES; the id itself for a plan
    without one."""
    return PLAN_NAMES.get(seeded_plan_id(plan_id) or plan_id, plan_id)


def plan_type(plan_id: str) -> str | None:
    """The type of seeded plan ``plan_id`` (ignoring case), from PLAN_TYPES; None when it has none."""
    return PLAN_TYPES.get(seeded_plan_id(plan_id) or plan_id)


def seeded_plan_id(plan_id: str | None) -> str | None:
    """The seeded plan id that ``plan_id`` names, ignoring case as COVERAGE_QUERY does."""
    wanted = (plan_id or "").lower()
    return next((pid for pid in plan_ids() if pid.lower() == wanted), None)


def plan_versions(plan_id: str) -> list[dict[str, Any]]:
    """The $versions of ``plan_id`` for PLAN_STATEMENT, oldest first."""
    return [
        {
            "planYear": year,
            "validFrom": date(year, 1, 1),
            "validTo": date(year, 12, 31),
            "rules": [{"procedure": r.procedure_id, "properties": dict(r.properties)} for r in rules],
        }
        for year, rules in sorted(PLANS[plan_id].items())
    ]


def latest_plan_year(plan_id: str | None) -> int | None:
    """The latest plan year of seeded plan ``plan_id`` (ignoring case), or None when not seeded."""
    seeded = seeded_plan_id(plan_id)
    return max(PLANS[seeded]) if seeded else None


def plans_without_version(plan_year: int) -> list[str]:
    """The plans with no version for ``plan_year``: lookups in that year find none of their rules."""
    return [pid for pid in plan_ids() if plan_year not in PLANS[pid]]


def nodes_of(kind: ClinicalKind, nodes: Sequence[ClinicalNode] = CLINICAL_NODES) -> list[ClinicalNode]:
    return [n for n in nodes if n.kind is kind]
