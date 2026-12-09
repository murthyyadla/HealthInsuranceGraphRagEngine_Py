"""Span exporters: Langfuse's (signed with the project's keys), LangSmith's (which renames Langfuse's
attributes to LangSmith's), and one that keeps content from the exporters not cleared to receive it."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from typing import Any

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from myhealthinsure.adapter.observability import attributes


def authorization(public_key: str, secret_key: str) -> str:
    credentials = f"{public_key}:{secret_key}".encode()
    return "Basic " + base64.b64encode(credentials).decode("ascii")


class LangfuseSpanExporter(SpanExporter):
    """Sends spans to Langfuse's OTLP/HTTP endpoint, e.g.
    http://langfuse-web:3000/api/public/otel/v1/traces. ``timeout`` (seconds) bounds each export."""

    def __init__(self, endpoint: str, public_key: str, secret_key: str, timeout: float,
                 delegate: SpanExporter | None = None) -> None:
        self._delegate = delegate or OTLPSpanExporter(
            endpoint=endpoint,
            headers={
                "Authorization": authorization(public_key, secret_key),
                # Without it, Langfuse may take minutes to show a trace.
                "x-langfuse-ingestion-version": "4",
            },
            timeout=timeout,
        )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._delegate.export(spans)

    def shutdown(self) -> None:
        self._delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._delegate.force_flush(timeout_millis)


def with_attributes(span: ReadableSpan, replaced: Mapping[str, Any]) -> ReadableSpan:
    """A copy of ``span`` with ``replaced`` as its attributes."""
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=replaced,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


def redact(span: ReadableSpan) -> ReadableSpan:
    """``span`` without the content attributes; the same span when it has none."""
    original = span.attributes or {}
    if not any(key in attributes.CONTENT for key in original):
        return span
    return with_attributes(span, {key: value for key, value in original.items() if key not in attributes.CONTENT})


class ContentRedactingSpanExporter(SpanExporter):
    """An exporter that never sends attributes.CONTENT: put in front of every exporter not cleared to
    receive prompts and answers (Jaeger always; Langfuse and LangSmith unless their capture is on)."""

    def __init__(self, delegate: SpanExporter) -> None:
        self.delegate = delegate

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self.delegate.export([redact(span) for span in spans])

    def shutdown(self) -> None:
        self.delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self.delegate.force_flush(timeout_millis)


_LANGSMITH_SPAN_KIND = {"generation": "llm", "agent": "chain"}


def _prompt_messages(value: Any) -> list[dict[str, Any]]:
    """The messages of a generation's input (chat_spans.messages_json); none when it isn't that."""
    try:
        messages = json.loads(value)
    except (TypeError, ValueError):
        return []
    if not isinstance(messages, list):
        return []
    return [message for message in messages if isinstance(message, dict)]


def langsmith_attributes(original: Mapping[str, Any]) -> dict[str, Any]:
    """The span's attributes as LangSmith reads them: Langfuse's become LangSmith's run name, run type,
    thread and user metadata, inputs and outputs; the others (gen_ai.*, step, http.*) are kept."""
    converted = {key: value for key, value in original.items() if not key.startswith("langfuse.")}
    llm = original.get(attributes.OBSERVATION_TYPE) == "generation"
    if (kind := _LANGSMITH_SPAN_KIND.get(original.get(attributes.OBSERVATION_TYPE))) is not None:
        converted["langsmith.span.kind"] = kind
    if attributes.TRACE_NAME in original:
        converted["langsmith.trace.name"] = original[attributes.TRACE_NAME]
    if attributes.SESSION_ID in original:
        # LangSmith groups runs into a thread by this metadata key (its "session" means project).
        converted["langsmith.metadata.thread_id"] = original[attributes.SESSION_ID]
    if attributes.USER_ID in original:
        converted["langsmith.metadata.user_id"] = original[attributes.USER_ID]
    if attributes.INPUT in original:
        if llm:
            for n, message in enumerate(_prompt_messages(original[attributes.INPUT])):
                converted[f"gen_ai.prompt.{n}.role"] = str(message.get("role", ""))
                converted[f"gen_ai.prompt.{n}.content"] = str(message.get("content", ""))
        else:
            converted["input.value"] = original[attributes.INPUT]
    if attributes.OUTPUT in original:
        if llm:
            converted["gen_ai.completion.0.role"] = "assistant"
            converted["gen_ai.completion.0.content"] = original[attributes.OUTPUT]
        else:
            converted["output.value"] = original[attributes.OUTPUT]
    return converted


class LangSmithSpanExporter(SpanExporter):
    """Sends spans to LangSmith's OTLP/HTTP endpoint, e.g. https://api.smith.langchain.com/otel/v1/traces,
    with Langfuse's attributes renamed to LangSmith's. ``project`` blank = the workspace's default
    project. ``timeout`` (seconds) bounds each export."""

    def __init__(self, endpoint: str, api_key: str, project: str, timeout: float,
                 delegate: SpanExporter | None = None) -> None:
        headers = {"x-api-key": api_key}
        if project.strip():
            headers["Langsmith-Project"] = project.strip()
        self._delegate = delegate or OTLPSpanExporter(endpoint=endpoint, headers=headers, timeout=timeout)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._delegate.export(
            [with_attributes(span, langsmith_attributes(span.attributes or {})) for span in spans])

    def shutdown(self) -> None:
        self._delegate.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._delegate.force_flush(timeout_millis)
