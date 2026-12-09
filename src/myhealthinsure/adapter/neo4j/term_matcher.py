"""Matches questions against the conditions and procedures the graph is seeded with."""

from __future__ import annotations

import re
from collections.abc import Collection

from myhealthinsure.adapter.neo4j import ontology
from myhealthinsure.adapter.neo4j.ontology import ClinicalKind, ClinicalNode
from myhealthinsure.domain.models import ClinicalTerms
from myhealthinsure.domain.ports import PlanCalendar, QuestionTermMatcher

YEAR = re.compile(r"(?<![$\d])\b(\d{4})\b(?!,\d{3}\b)")
"""A four-digit number on its own: not part of a longer number (CPT 73721), a dollar amount ($2025)
or a number with a thousands comma (2,025). Years listed without spaces ("2026,2027") are each one."""


def _named(names: Collection[str], kind: ClinicalKind) -> list[ClinicalNode]:
    return [n for n in ontology.nodes_of(kind) if n.display_name in names]


def _conditions_for(procedures: Collection[str]) -> list[ClinicalNode]:
    """The conditions that are a reason for any of ``procedures`` (display names)."""
    wanted = _named(procedures, ClinicalKind.PROCEDURE)
    return [c for c in ontology.nodes_of(ClinicalKind.CONDITION)
            if any(ontology.indicates(c, p) for p in wanted)]


def years(question: str | None) -> list[int]:
    """The four-digit numbers in ``question``; ClinicalTerms keeps the plausible years."""
    return [int(match.group(1)) for match in YEAR.finditer(question or "")]


class OntologyTermMatcher(QuestionTermMatcher):
    """Matches a question against the ontology (ontology.mentioned_in) and reads the plan years it
    names. Each matched node becomes its display name, which COVERAGE_QUERY finds by name. "MRI" becomes
    the MRIs the question's body site or condition points to (ontology.procedures_meant). A procedure
    at a body site the graph has no rules for (ontology.other_body_site) matches no terms."""

    def match(self, question: str | None) -> ClinicalTerms:
        mentioned = ontology.mentioned_in(question)
        if not mentioned:
            return ClinicalTerms.none()
        site = ontology.other_body_site(question, mentioned)
        if site:
            return ClinicalTerms(plan_years=years(question), other_body_site=site)
        return ClinicalTerms(
            [n.display_name for n in ontology.conditions_meant(question, mentioned)],
            [n.display_name for n in ontology.procedures_meant(question, mentioned)],
            years(question))

    def conditions_coded(self, icd10_codes: Collection[str], procedures: Collection[str]) -> list[str]:
        codes = {code.strip().upper() for code in icd10_codes}
        return [n.display_name for n in _conditions_for(procedures) if n.code in codes]

    def known_conditions(self, procedures: Collection[str]) -> list[str]:
        return [n.display_name for n in _conditions_for(procedures)]

    def procedures_for(self, conditions: Collection[str], procedures: Collection[str]) -> list[str]:
        return [n.display_name for n in ontology.procedures_indicated(
            _named(procedures, ClinicalKind.PROCEDURE), _named(conditions, ClinicalKind.CONDITION))]


class OntologyPlanCalendar(PlanCalendar):
    """The plan years the ontology seeds into the graph: a plan's latest is its last version."""

    def latest_plan_year(self, plan_id: str) -> int | None:
        return ontology.latest_plan_year(plan_id)
