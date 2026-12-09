"""Each flow step, and each flow run, as an OpenTelemetry span."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from opentelemetry import trace

from myhealthinsure.adapter.observability import attributes
from myhealthinsure.domain.ports import FlowRun, FlowTracer

T = TypeVar("T")

STEP_SPAN = "flow {name}"
RUN_SPAN = "coverage inquiry"


class OpenTelemetryFlowTracer(FlowTracer):
    """Steps are spans named "flow <step>" with attribute ``step``: the model, FHIR and database calls a
    step makes nest under it. LangGraph runs steps with the caller's context (contextvars), so they
    join the request's trace."""

    def __init__(self, tracer: trace.Tracer | None = None, capture_content: bool = False) -> None:
        """``capture_content``: whether a run also records the member id, their message and the reply
        (for Langfuse and LangSmith): protected health information."""
        self._tracer = tracer or trace.get_tracer("myhealthinsure.flow")
        self._capture_content = capture_content

    def run(self, run: FlowRun, work: Callable[[], T], output: Callable[[T], str]) -> T:
        """The run as Langfuse's agent observation, in the session of the conversation, so a paused run
        and its resumption are grouped. The span the run is in (the HTTP request) gets the session too:
        it is the trace's root, which LangSmith groups into threads."""
        enclosing = trace.get_current_span()
        if enclosing.is_recording():
            enclosing.set_attribute(attributes.SESSION_ID, run.conversation_id)
        with self._tracer.start_as_current_span(RUN_SPAN, attributes={
            attributes.OBSERVATION_TYPE: "agent",
            attributes.TRACE_NAME: RUN_SPAN,
            attributes.SESSION_ID: run.conversation_id,
        }) as span:
            if self._capture_content:
                span.set_attribute(attributes.USER_ID, run.member_id)
                span.set_attribute(attributes.INPUT, run.message)
            result = work()
            if self._capture_content:
                span.set_attribute(attributes.OUTPUT, output(result))
            return result

    def step(self, name: str, work: Callable[[], T]) -> T:
        with self._tracer.start_as_current_span(STEP_SPAN.format(name=name), attributes={"step": name}):
            return work()


def current_trace_id() -> str | None:
    """The current trace's id (32 hex digits), or None outside a trace."""
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None
