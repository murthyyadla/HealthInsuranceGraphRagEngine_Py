"""Flow and model-call spans, content redaction, and the Langfuse exporter."""

import base64
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from myhealthinsure.adapter.observability import attributes
from myhealthinsure.adapter.observability.chat_spans import messages_json
from myhealthinsure.adapter.observability.exporters import (
    ContentRedactingSpanExporter,
    LangfuseSpanExporter,
    LangSmithSpanExporter,
    authorization,
    langsmith_attributes,
    redact,
)
from myhealthinsure.adapter.observability.flow_tracer import OpenTelemetryFlowTracer
from myhealthinsure.adapter.observability.session_processor import SessionPropagatingSpanProcessor
from myhealthinsure.domain.ports import FlowRun


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    exporter.provider = provider
    return exporter


def test_a_step_is_a_span_with_its_name_and_its_result_returned(spans):
    tracer = OpenTelemetryFlowTracer(spans.provider.get_tracer("t"))

    assert tracer.step("execute_neo4j", lambda: "records") == "records"

    [span] = spans.get_finished_spans()
    assert span.name == "flow execute_neo4j"
    assert span.attributes["step"] == "execute_neo4j"


def test_a_failing_step_is_recorded_as_an_error_and_reraised(spans):
    failure = RuntimeError("Neo4j down")

    def fail():
        raise failure

    with pytest.raises(RuntimeError) as raised:
        OpenTelemetryFlowTracer(spans.provider.get_tracer("t")).step("execute_neo4j", fail)

    assert raised.value is failure
    [span] = spans.get_finished_spans()
    assert not span.status.is_ok
    assert span.events[0].name == "exception"


def test_steps_nest_under_their_run(spans):
    tracer = OpenTelemetryFlowTracer(spans.provider.get_tracer("t"))
    tracer.run(FlowRun("conv-1", "M-1001", "MRI?"), lambda: tracer.step("extract", lambda: 1), str)

    step, run = spans.get_finished_spans()
    assert step.parent.span_id == run.context.span_id


def test_a_run_is_the_conversations_session_without_the_members_text_by_default(spans):
    result = OpenTelemetryFlowTracer(spans.provider.get_tracer("t")).run(
        FlowRun("conv-1", "M-1001", "MRI for my tear?"), lambda: "state", lambda _: "Yes, covered")

    assert result == "state"
    [run] = spans.get_finished_spans()
    assert run.attributes[attributes.SESSION_ID] == "conv-1"
    assert run.attributes[attributes.TRACE_NAME] == "coverage inquiry"
    assert run.attributes[attributes.OBSERVATION_TYPE] == "agent"
    assert not attributes.CONTENT & set(run.attributes)


def test_with_capture_a_run_carries_the_member_their_message_and_the_reply(spans):
    OpenTelemetryFlowTracer(spans.provider.get_tracer("t"), capture_content=True).run(
        FlowRun("conv-1", "M-1001", "MRI for my tear?"), lambda: "state", lambda _: "Yes, covered")

    [run] = spans.get_finished_spans()
    assert run.attributes[attributes.USER_ID] == "M-1001"
    assert run.attributes[attributes.INPUT] == "MRI for my tear?"
    assert run.attributes[attributes.OUTPUT] == "Yes, covered"


def test_messages_become_the_generations_input():
    assert messages_json([("system", "Answer from {records}"), ("user", "MRI?")]) == (
        '[{"role":"system","content":"Answer from {records}"},{"role":"user","content":"MRI?"}]')


def test_content_is_removed_for_every_exporter_but_langfuse_and_everything_else_kept():
    jaeger, langfuse = InMemorySpanExporter(), InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(ContentRedactingSpanExporter(jaeger)))
    provider.add_span_processor(SimpleSpanProcessor(langfuse))

    with provider.get_tracer("t").start_as_current_span("chat gpt-5-mini") as span:
        span.set_attribute(attributes.INPUT, '[{"role":"user","content":"MRI for my M23.26?"}]')
        span.set_attribute(attributes.OUTPUT, "Yes, 25% coinsurance")
        span.set_attribute(attributes.USER_ID, "M-1001")
        span.set_attribute(attributes.SESSION_ID, "conv-1")
        span.set_attribute("gen_ai.request.model", "gpt-5-mini")

    [sent] = jaeger.get_finished_spans()
    assert set(sent.attributes) == {attributes.SESSION_ID, "gen_ai.request.model"}
    assert sent.name == "chat gpt-5-mini"
    [kept] = langfuse.get_finished_spans()
    assert set(kept.attributes) >= attributes.CONTENT


def test_a_span_without_content_is_sent_as_it_is(spans):
    with spans.provider.get_tracer("t").start_as_current_span("flow extract", attributes={"step": "extract"}):
        pass
    [original] = spans.get_finished_spans()
    assert redact(original) is original


class Collector:
    """A local OTLP endpoint recording each request's method and the given headers."""

    def __init__(self, headers=("Authorization", "x-langfuse-ingestion-version")) -> None:
        received = self.received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                received.append(" ".join(["POST", *(str(self.headers[name]) for name in headers)]))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/api/public/otel/v1/traces"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_spans_are_posted_with_basic_auth_and_the_real_time_ingestion_header(spans):
    collector = Collector()
    try:
        with spans.provider.get_tracer("t").start_as_current_span("coverage inquiry"):
            pass
        exporter = LangfuseSpanExporter(collector.endpoint, "pk-lf-test", "sk-lf-test", 2.0)

        assert exporter.export(spans.get_finished_spans()) is SpanExportResult.SUCCESS
        assert collector.received == ["POST Basic cGstbGYtdGVzdDpzay1sZi10ZXN0 4"]
        exporter.shutdown()
    finally:
        collector.close()
    assert authorization("pk-lf-test", "sk-lf-test") == "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode()


def test_an_unreachable_langfuse_fails_the_export_within_the_timeout(spans):
    with spans.provider.get_tracer("t").start_as_current_span("x"):
        pass
    exporter = LangfuseSpanExporter("http://127.0.0.1:1/api/public/otel/v1/traces", "pk", "sk", 0.5)

    started = time.monotonic()
    result = exporter.export(spans.get_finished_spans())

    assert result is SpanExportResult.FAILURE
    assert time.monotonic() - started < 5
    exporter.shutdown()


def test_langfuse_attributes_become_langsmiths_run_name_type_thread_and_io():
    converted = langsmith_attributes({
        attributes.OBSERVATION_TYPE: "agent",
        attributes.TRACE_NAME: "coverage inquiry",
        attributes.SESSION_ID: "conv-1",
        attributes.USER_ID: "M-1001",
        attributes.INPUT: "MRI for my tear?",
        attributes.OUTPUT: "Yes, covered",
        "step": "extract",
    })

    assert converted == {
        "langsmith.span.kind": "chain",
        "langsmith.trace.name": "coverage inquiry",
        "langsmith.metadata.thread_id": "conv-1",
        "langsmith.metadata.user_id": "M-1001",
        "input.value": "MRI for my tear?",
        "output.value": "Yes, covered",
        "step": "extract",
    }


def test_a_generation_becomes_an_llm_run_with_its_messages_model_and_tokens():
    converted = langsmith_attributes({
        attributes.OBSERVATION_TYPE: "generation",
        attributes.INPUT: messages_json([("system", "Answer from {records}"), ("user", "MRI?")]),
        attributes.OUTPUT: "Yes, 25% coinsurance",
        "gen_ai.request.model": "gpt-5-mini",
        "gen_ai.usage.input_tokens": 120,
    })

    assert converted == {
        "langsmith.span.kind": "llm",
        "gen_ai.prompt.0.role": "system",
        "gen_ai.prompt.0.content": "Answer from {records}",
        "gen_ai.prompt.1.role": "user",
        "gen_ai.prompt.1.content": "MRI?",
        "gen_ai.completion.0.role": "assistant",
        "gen_ai.completion.0.content": "Yes, 25% coinsurance",
        "gen_ai.request.model": "gpt-5-mini",
        "gen_ai.usage.input_tokens": 120,
    }


def test_a_generation_input_that_is_not_messages_is_left_out():
    assert langsmith_attributes({attributes.OBSERVATION_TYPE: "generation", attributes.INPUT: "{not json"}) == {
        "langsmith.span.kind": "llm"}


def test_langsmith_receives_renamed_spans_and_never_content_behind_the_redactor(spans):
    received = InMemorySpanExporter()
    exporter = ContentRedactingSpanExporter(LangSmithSpanExporter("unused", "lsv2-key", "", 1.0, delegate=received))
    OpenTelemetryFlowTracer(spans.provider.get_tracer("t"), capture_content=True).run(
        FlowRun("conv-1", "M-1001", "MRI?"), lambda: "state", lambda _: "Yes")

    exporter.export(spans.get_finished_spans())

    [run] = received.get_finished_spans()
    assert dict(run.attributes) == {"langsmith.span.kind": "chain", "langsmith.trace.name": "coverage inquiry",
                                    "langsmith.metadata.thread_id": "conv-1"}


def test_every_span_under_a_run_carries_its_session(spans):
    spans.provider.add_span_processor(SessionPropagatingSpanProcessor())
    tracer = OpenTelemetryFlowTracer(spans.provider.get_tracer("t"))
    model = spans.provider.get_tracer("m")

    def step():
        with model.start_as_current_span("chat gpt-5-mini"):
            pass

    tracer.run(FlowRun("conv-1", "M-1001", "MRI?"), lambda: tracer.step("extract", step), str)
    with model.start_as_current_span("outside a run"):
        pass

    chat, extract, run, outside = spans.get_finished_spans()
    assert [s.attributes.get(attributes.SESSION_ID) for s in (chat, extract, run)] == ["conv-1"] * 3
    assert attributes.SESSION_ID not in outside.attributes


def test_spans_are_posted_to_langsmith_with_the_api_key_and_project(spans):
    collector = Collector(headers=("x-api-key", "Langsmith-Project"))
    try:
        with spans.provider.get_tracer("t").start_as_current_span("coverage inquiry"):
            pass
        exporter = LangSmithSpanExporter(collector.endpoint, "lsv2-test", "coverage-engine", 2.0)

        assert exporter.export(spans.get_finished_spans()) is SpanExportResult.SUCCESS
        assert collector.received == ["POST lsv2-test coverage-engine"]
        exporter.shutdown()
    finally:
        collector.close()


def test_the_request_around_a_run_carries_its_session_so_the_whole_trace_is_in_the_thread(spans):
    tracer = OpenTelemetryFlowTracer(spans.provider.get_tracer("t"))
    with spans.provider.get_tracer("http").start_as_current_span("POST /api/v1/chat"):
        tracer.run(FlowRun("conv-1", "M-1001", "MRI?"), lambda: "state", str)

    run, request = spans.get_finished_spans()
    assert request.attributes[attributes.SESSION_ID] == "conv-1"
    assert run.attributes[attributes.SESSION_ID] == "conv-1"
