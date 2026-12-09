"""Tags handbook chunks with the coverage graph's metadata, taken from the ontology: the health plan the
handbook belongs to, and the conditions and procedures each chunk mentions, by ontology.mentioned_in.

Chroma metadata values are scalars, so several ids or codes are joined with commas.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from myhealthinsure.adapter.neo4j import ontology
from myhealthinsure.adapter.neo4j.ontology import ClinicalKind, ClinicalNode

PLAN_ID = "plan_id"
"""The plan's id as seeded in Neo4j (HealthPlan.planId)."""
PLAN_NAME = "plan_name"
"""The plan's name as answers show it (HealthPlan.planName, ontology.PLAN_NAMES)."""
PLAN_TYPE = "plan_type"
"""The plan's type (HealthPlan.planType, ontology.PLAN_TYPES); left out for a plan without one, since
Chroma refuses empty metadata values."""
PLAN_KEY = "plan_key"
"""PLAN_ID in lowercase: retrieval filters on it, since plan ids match ignoring case."""
CONDITION_IDS = "condition_ids"
ICD10_CODES = "icd10_codes"
PROCEDURE_IDS = "procedure_ids"
CPT_CODES = "cpt_codes"


@dataclass(frozen=True)
class Chunk:
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


def plan_key(plan_id: str) -> str:
    """The PLAN_KEY value for ``plan_id``."""
    return plan_id.lower()


def tag(chunks: Sequence[Chunk], plan_id: str) -> list[Chunk]:
    """Copies of ``chunks``, each tagged with seeded plan ``plan_id`` and the clinical nodes it mentions.
    Existing metadata (page number, file name) is kept.

    Raises ValueError if ``plan_id`` is not a plan the ontology seeds.
    """
    plan = ontology.seeded_plan_id(plan_id)
    if plan is None:
        raise ValueError(
            f"Handbook plan '{plan_id}' is not seeded in the graph; seeded plans: {ontology.plan_ids()}")
    return [Chunk(chunk.text, metadata(chunk, plan)) for chunk in chunks]


def metadata(chunk: Chunk, plan_id: str) -> dict[str, Any]:
    result = {**chunk.metadata, PLAN_ID: plan_id, PLAN_NAME: ontology.plan_name(plan_id), PLAN_KEY: plan_key(plan_id)}
    plan_type = ontology.plan_type(plan_id)
    if plan_type:
        result[PLAN_TYPE] = plan_type
    mentioned = ontology.mentioned_in(chunk.text)
    _put_joined(result, CONDITION_IDS, ICD10_CODES, mentioned, ClinicalKind.CONDITION)
    _put_joined(result, PROCEDURE_IDS, CPT_CODES, mentioned, ClinicalKind.PROCEDURE)
    return result


def _put_joined(result: dict[str, Any], id_key: str, code_key: str,
                mentioned: Sequence[ClinicalNode], kind: ClinicalKind) -> None:
    of_kind = [n for n in mentioned if n.kind is kind]
    if of_kind:
        result[id_key] = ",".join(n.fhir_id for n in of_kind)
        result[code_key] = ",".join(n.code for n in of_kind)
