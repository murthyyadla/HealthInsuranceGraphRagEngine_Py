"""OpenTelemetry setup: every request is one trace (HTTP request, flow steps, model, FHIR and Chroma
calls), sent over OTLP/HTTP (Jaeger) and, when configured, to Langfuse and LangSmith."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

from myhealthinsure.adapter.observability.exporters import (
    ContentRedactingSpanExporter,
    LangfuseSpanExporter,
    LangSmithSpanExporter,
)
from myhealthinsure.adapter.observability.session_processor import SessionPropagatingSpanProcessor
from myhealthinsure.config import Settings
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

OTLP_TIMEOUT_SECONDS = 5.0

LANGCHAIN_TRACING_VARIABLES = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2")


def _cleared(exporter: SpanExporter, receives_content: bool) -> SpanExporter:
    return exporter if receives_content else ContentRedactingSpanExporter(exporter)


def tracer_provider(settings: Settings) -> TracerProvider:
    """Spans are always recorded (trace ids in logs, X-Trace-Id, answer_audit); they are sent only to the
    configured endpoints. Only Langfuse and LangSmith, each when its capture is on, receive the content
    attributes; every other exporter loses them before it sends."""
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.service_name}),
        sampler=ParentBased(TraceIdRatioBased(settings.tracing_sampling_probability)),
    )
    provider.add_span_processor(SessionPropagatingSpanProcessor())
    endpoint = settings.otel_exporter_otlp_traces_endpoint.strip()
    if endpoint:
        provider.add_span_processor(BatchSpanProcessor(ContentRedactingSpanExporter(
            OTLPSpanExporter(endpoint=endpoint, timeout=OTLP_TIMEOUT_SECONDS))))
    if settings.langfuse_enabled:
        log.info("Traces also sent to Langfuse", extra=kv(
            endpoint=settings.langfuse_otlp_endpoint, capture_content=settings.langfuse_receives_content))
        provider.add_span_processor(BatchSpanProcessor(_cleared(LangfuseSpanExporter(
            settings.langfuse_otlp_endpoint, settings.langfuse_public_key, settings.langfuse_secret_key,
            settings.langfuse_timeout), settings.langfuse_receives_content)))
    if settings.langsmith_enabled:
        log.info("Traces also sent to LangSmith", extra=kv(
            endpoint=settings.langsmith_otlp_endpoint, project=settings.langsmith_project or "default",
            capture_content=settings.langsmith_receives_content))
        provider.add_span_processor(BatchSpanProcessor(_cleared(LangSmithSpanExporter(
            settings.langsmith_otlp_endpoint, settings.langsmith_api_key, settings.langsmith_project,
            settings.langsmith_timeout), settings.langsmith_receives_content)))
    return provider


def warn_of_langchain_tracing(environ: Mapping[str, str] = os.environ) -> bool:
    """LangChain's own LangSmith tracing (LANGSMITH_TRACING=true) sends every prompt and reply,
    bypassing the content settings above; warn when it is on. True when it is."""
    on = [name for name in LANGCHAIN_TRACING_VARIABLES if environ.get(name, "").strip().lower() == "true"]
    if on:
        log.warning("LangChain's own LangSmith tracing is on: prompts and replies (health information) go "
                    "to LangSmith whatever LANGSMITH_CAPTURE_CONTENT says; use LANGSMITH_OTLP_ENDPOINT instead",
                    extra=kv(variables=",".join(on)))
    return bool(on)


def configure_tracing(settings: Settings) -> TracerProvider:
    provider = tracer_provider(settings)
    trace.set_tracer_provider(provider)
    warn_of_langchain_tracing()
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    HTTPXClientInstrumentor().instrument()
    return provider
