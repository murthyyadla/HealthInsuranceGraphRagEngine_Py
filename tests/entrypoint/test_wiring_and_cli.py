"""Settings, the OpenAI options wired from them, the production app's startup checks, and the CLI."""

import pytest

from myhealthinsure.config import Settings, parse_duration
from myhealthinsure.entrypoint import cli, wiring


def settings(**values):
    return Settings(_env_file=None, **values)


def test_durations_read_like_the_java_ones():
    assert parse_duration("5s") == 5.0
    assert parse_duration("250ms") == 0.25
    assert parse_duration("2m") == 120.0
    assert parse_duration(3) == 3.0


def test_blank_options_are_left_out_so_the_model_defaults_apply():
    blank = settings(llm_extract_reasoning_effort="", llm_answer_reasoning_effort=" ", llm_answer_verbosity="")
    assert wiring.extract_options(blank) is None
    assert wiring.answer_options(blank) is None


def test_set_options_reach_their_step():
    chosen = settings(llm_extract_reasoning_effort="minimal", llm_answer_reasoning_effort="low",
                      llm_answer_verbosity="")
    assert wiring.extract_options(chosen) == {"reasoning_effort": "minimal"}
    assert wiring.answer_options(chosen) == {"reasoning_effort": "low"}


def test_the_api_refuses_to_start_without_a_jwks_url():
    with pytest.raises(RuntimeError, match="JWT_JWKS_URL must be set"):
        wiring.build_app(settings(jwt_jwks_url=""))


def test_fhir_is_used_only_when_configured():
    from myhealthinsure.domain.ports import NO_MEMBER_RECORD

    assert wiring.member_health_record(settings(fhir_base_url="")) is NO_MEMBER_RECORD
    assert wiring.member_health_record(settings(fhir_base_url="http://fhir.test/fhir")) is not NO_MEMBER_RECORD


def test_the_diagram_shows_every_step_and_both_pauses():
    diagram = cli.mermaid()
    for step in ["extract", "member_record", "confirm_condition", "ask_condition", "execute_neo4j",
                 "vector_fallback", "synthesize_graph", "synthesize_vector"]:
        assert f"\t{step}(" in diagram
    assert "__interrupt" not in diagram  # the pauses are interrupt() calls inside the nodes
    assert "\tclass confirm_condition paused;" in diagram
    assert "\tclass ask_condition paused;" in diagram
    assert "synthesize_graph -. &nbsp;not_applicable&nbsp; .-> vector_fallback;" in diagram


def test_draw_graph_writes_the_mermaid_file_without_any_service(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    target = tmp_path / "flow.mmd"

    assert cli.main(["draw-graph", "--output", str(target)]) == 0
    assert target.read_text() == cli.mermaid()


def test_ingesting_a_missing_pdf_fails_without_calling_anything(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDBOOK_PDF_PATH", str(tmp_path / "missing.pdf"))
    assert cli.main(["ingest-handbook"]) == 1


def test_spans_record_content_only_for_a_backend_on_with_capture_asked_for():
    assert not settings(langfuse_capture_content=True, langsmith_capture_content=True).capture_content
    langsmith = settings(langsmith_otlp_endpoint="https://ls.test/otel/v1/traces", langsmith_capture_content=True)
    assert langsmith.capture_content and langsmith.langsmith_receives_content
    assert not langsmith.langfuse_receives_content
    assert not settings(langsmith_otlp_endpoint="https://ls.test/otel/v1/traces").capture_content


def exporters(provider):
    """Each batch processor's exporter (processors are not public in the SDK)."""
    return [processor.span_exporter for processor in provider._active_span_processor._span_processors
            if hasattr(processor, "span_exporter")]


def test_only_a_backend_cleared_for_content_receives_it():
    from myhealthinsure.adapter.observability.exporters import (
        ContentRedactingSpanExporter,
        LangfuseSpanExporter,
        LangSmithSpanExporter,
    )
    from myhealthinsure.entrypoint.tracing import tracer_provider

    provider = tracer_provider(settings(
        langfuse_otlp_endpoint="http://langfuse.test/api/public/otel/v1/traces", langfuse_capture_content=False,
        langsmith_otlp_endpoint="https://ls.test/otel/v1/traces", langsmith_capture_content=True))
    try:
        langfuse, langsmith = exporters(provider)
        assert isinstance(langfuse, ContentRedactingSpanExporter)
        assert isinstance(langfuse.delegate, LangfuseSpanExporter)
        assert isinstance(langsmith, LangSmithSpanExporter)
    finally:
        provider.shutdown()


def test_langchains_own_langsmith_tracing_is_warned_of(caplog):
    from myhealthinsure.entrypoint.tracing import warn_of_langchain_tracing

    assert warn_of_langchain_tracing({"LANGSMITH_TRACING": "true"})
    assert "LangChain's own LangSmith tracing is on" in caplog.text
    assert not warn_of_langchain_tracing({"LANGSMITH_TRACING": "false"})


def test_term_extraction_reasons_minimally_by_default():
    assert wiring.extract_options(settings()) == {"reasoning_effort": "minimal"}


def test_answers_reason_minimally_and_briefly_by_default():
    assert wiring.answer_options(settings()) == {"reasoning_effort": "minimal", "verbosity": "low"}
