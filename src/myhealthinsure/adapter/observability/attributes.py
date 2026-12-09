"""Span attributes Langfuse reads (its OpenTelemetry mapping); LangSmithSpanExporter renames them to LangSmith's."""

from __future__ import annotations

TRACE_NAME = "langfuse.trace.name"
SESSION_ID = "langfuse.session.id"
USER_ID = "langfuse.user.id"
OBSERVATION_TYPE = "langfuse.observation.type"
INPUT = "langfuse.observation.input"
OUTPUT = "langfuse.observation.output"

CONTENT = frozenset({USER_ID, INPUT, OUTPUT})
"""The attributes that hold members' identifiers or health information: only Langfuse and LangSmith
receive them, each only when its content capture is on."""
