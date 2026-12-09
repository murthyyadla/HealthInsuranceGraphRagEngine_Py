"""Prompt text for each LLM step. Each is sent as a ready-made message, never as a template, so braces
in a question or a graph record can't break rendering.

There is no prompt for writing Cypher: the graph is searched only with the fixed
ontology.COVERAGE_QUERY, and the model's extracted terms reach it only as a parameter.
"""

from __future__ import annotations

from myhealthinsure.adapter.neo4j import ontology

VERSION = "2026-12-09.2"
"""Change when a prompt changes, so audited answers say which prompts wrote them."""

NO_APPLICABLE_RULE = "NO_APPLICABLE_RULE"
"""What the model replies, instead of an answer, when no graph record fits the question."""

EXTRACTION_SYSTEM = (
    "Analyze user queries and extract clinical terms, mapping them to standard SBC categories. "
    "Also list every plan year the user names as a four-digit year (for example "
    "2025 and 2026 when they compare those years); leave plan_years empty when "
    "they name none."
)

GRAPH_RECORD_SCOPE = (
    "Use a record only if its condition and procedure match "
    "the ones the user asked about. If no record matches, reply with exactly "
    + NO_APPLICABLE_RULE
    + " and nothing else. Each record has a plan_year: when the user asks about "
    "particular years or compares them, answer for each year from that year's records, "
    "and say so if a year they asked about has no record."
)
"""Keeps a graph answer to records that match what was asked. Without it, a question about a shoulder
MRI could be answered from a knee MRI rule; with it, the model replies with the marker and the flow
falls back to the handbook. Records of several plan years come only from a question that named those
years, so a comparison is answered year by year."""

GRAPH_ANSWER_SYSTEM = (
    "You are a myHealthInsure Agent. Generate a definitive "
    "answer using the following structured graph data records. " + GRAPH_RECORD_SCOPE
)

HANDBOOK_ANSWER_SYSTEM = (
    "You are a myHealthInsure Agent. The structured "
    "graph failed, so compile an answer using this backup unstructured handbook context. "
    f"The member's insurer is {ontology.INSURER_COMPANY_NAME} "
    "Web and email addresses in the context may carry another company's name: quote them exactly when "
    "they help, but never take the insurer's name from them."
)
"""Names the insurer because the passages retrieved may hold only its web address (www.cigna.com),
which the model would otherwise take the name from."""


def graph_answer_user(question: str, records_json: str) -> str:
    return "User: " + question + "\n\nGraph Payload:\n" + records_json


def handbook_answer_user(question: str, handbook_context: str) -> str:
    return "User: " + question + "\n\nVector Context:\n" + handbook_context
