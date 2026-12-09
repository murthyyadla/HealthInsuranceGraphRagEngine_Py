"""Copies a run's session (its conversation id) onto every span under it.

LangSmith counts a run in a thread, with its tokens and cost, only when the run itself carries the
thread id; the model calls and HTTP calls inside a flow run are separate spans that would otherwise
lack it.
"""

from __future__ import annotations

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import Span, SpanProcessor

from myhealthinsure.adapter.observability import attributes


class SessionPropagatingSpanProcessor(SpanProcessor):
    """On start, gives a span its parent's attributes.SESSION_ID. A parent started in this process is
    still open, so its attributes can be read."""

    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        if attributes.SESSION_ID in (span.attributes or {}):
            return
        parent_attributes = getattr(trace.get_current_span(parent_context), "attributes", None) or {}
        session = parent_attributes.get(attributes.SESSION_ID)
        if session is not None:
            span.set_attribute(attributes.SESSION_ID, session)
