"""Destructively (re)seeds the coverage ontology into Neo4j."""

from __future__ import annotations

import logging
from typing import Any

from neo4j import Driver, Query

from myhealthinsure.adapter.neo4j import ontology
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

Statement = tuple[str, dict[str, Any]]


def statements() -> list[Statement]:
    """In order: wipe, constraints, condition and procedure nodes, their relationships, then one
    statement per health plan. The same whatever year the seed runs in."""
    result: list[Statement] = [
        (ontology.WIPE_STATEMENT, {}),
        (ontology.DROP_LEGACY_CONSTRAINT, {}),
        (ontology.PLAN_ID_CONSTRAINT, {}),
    ]
    result += [(s, {}) for s in ontology.NODE_STATEMENTS]
    result += [(s, {}) for s in ontology.RELATIONSHIP_STATEMENTS]
    result += [
        (ontology.PLAN_STATEMENT, {"plan_id": plan_id, "plan_name": ontology.plan_name(plan_id),
                                   "plan_type": ontology.plan_type(plan_id),
                                   "versions": ontology.plan_versions(plan_id)})
        for plan_id in ontology.plan_ids()
    ]
    return result


def seed(driver: Driver, query_timeout: float, current_plan_year: int) -> None:
    """Wipe every node, then write the ontology: conditions and procedures, then each health plan with
    every plan version that has rules. Warns when a plan has no version for ``current_plan_year``,
    since its lookups this year will then fall back to the handbook. Neo4j errors propagate."""
    todo = statements()
    log.info("Seeding ontology", extra=kv(statements=len(todo), plans=ontology.plan_ids()))
    missing = ontology.plans_without_version(current_plan_year)
    if missing:
        log.warning(
            "No plan version for the current plan year: add its rules to the ontology; until then "
            "these plans' rules are never found and answers come from the handbook",
            extra=kv(plan_year=current_plan_year, plans=missing),
        )
    with driver.session() as session:
        for text, parameters in todo:
            session.run(Query(text, timeout=query_timeout), parameters).consume()
