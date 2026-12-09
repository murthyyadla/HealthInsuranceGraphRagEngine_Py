"""Composition root: wires production adapters into the coverage inquiry service and the REST API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI

from myhealthinsure.adapter.auth.member_jwt import MemberJwtVerifier
from myhealthinsure.adapter.fhir.member_record import FhirMemberHealthRecord
from myhealthinsure.adapter.llm.langchain_model import PROMPT_VERSION, LangChainCoverageLanguageModel
from myhealthinsure.adapter.neo4j import drivers
from myhealthinsure.adapter.neo4j.graph_store import Neo4jGraphStore
from myhealthinsure.adapter.neo4j.term_matcher import OntologyPlanCalendar, OntologyTermMatcher
from myhealthinsure.adapter.observability.flow_tracer import OpenTelemetryFlowTracer, current_trace_id
from myhealthinsure.adapter.postgres.answer_audit import SqlAnswerAuditLog
from myhealthinsure.adapter.postgres.conversations import PostgresConversations
from myhealthinsure.adapter.vectorstore.chroma import ChromaApi, ChromaHandbookIndex
from myhealthinsure.adapter.vectorstore.retriever import VectorStoreHandbookRetriever
from myhealthinsure.config import Settings
from myhealthinsure.domain.ports import (
    NO_AUDIT,
    NO_MEMBER_RECORD,
    AnswerAuditLog,
    MemberHealthRecord,
    system_clock,
)
from myhealthinsure.entrypoint.rest.app import create_app
from myhealthinsure.service.agent.flow_ports import FlowPorts
from myhealthinsure.service.conversation_store import ConversationStore
from myhealthinsure.service.coverage_inquiry import CoverageInquiryService

log = logging.getLogger(__name__)

CLOCK = system_clock
"""One clock decides "today" for the graph lookup and the current plan year for the flow."""


def _blank_to_none(value: str | None) -> str | None:
    return value.strip() if value and value.strip() else None


def extract_options(settings: Settings) -> dict[str, Any] | None:
    """OpenAI options for term extraction, or None when its effort is left blank."""
    effort = _blank_to_none(settings.llm_extract_reasoning_effort)
    return {"reasoning_effort": effort} if effort else None


def answer_options(settings: Settings) -> dict[str, Any] | None:
    """OpenAI options for answer writing, or None when every setting is left blank."""
    options = {
        "reasoning_effort": _blank_to_none(settings.llm_answer_reasoning_effort),
        "verbosity": _blank_to_none(settings.llm_answer_verbosity),
    }
    options = {key: value for key, value in options.items() if value}
    return options or None


def embeddings(settings: Settings) -> Any:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        api_key=settings.openai_api_key or None,  # type: ignore[arg-type]
        timeout=settings.llm_timeout,
        max_retries=settings.llm_max_retries,
    )


def language_model(settings: Settings) -> LangChainCoverageLanguageModel:
    from langchain_openai import ChatOpenAI

    chat = ChatOpenAI(
        model=settings.chat_model,
        api_key=settings.openai_api_key or None,  # type: ignore[arg-type]
        timeout=settings.llm_timeout,  # per request; for a stream, the wait for each piece
        max_retries=settings.llm_max_retries,
        stream_usage=True,
    )
    return LangChainCoverageLanguageModel(
        chat, extract_options(settings), answer_options(settings), settings.chat_model, settings.capture_content)


def member_health_record(settings: Settings) -> MemberHealthRecord:
    """The member's health record on FHIR, or NO_MEMBER_RECORD when unconfigured."""
    if not settings.fhir_enabled:
        return NO_MEMBER_RECORD
    return FhirMemberHealthRecord(
        settings.fhir_base_url, settings.fhir_member_identifier_system, settings.fhir_timeout)


def build_app(settings: Settings) -> FastAPI:
    """The production API. Refuses to start without a JWKS URL. Connects to nothing but Postgres (when
    configured) at startup: Neo4j, Chroma and OpenAI are reached on first use."""
    if not settings.jwt_jwks_url.strip():
        raise RuntimeError("JWT_JWKS_URL must be set: the chat API only accepts verified tokens.")
    on_shutdown: list[Callable[[], None]] = []

    driver = drivers.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                             settings.neo4j_connection_timeout)
    on_shutdown.append(driver.close)
    chroma = ChromaApi(settings.chroma_url, settings.chroma_timeout)
    on_shutdown.append(chroma.close)
    retriever = VectorStoreHandbookRetriever(
        ChromaHandbookIndex(chroma, embeddings(settings), settings.chroma_tenant, settings.chroma_database,
                            settings.chroma_collection),
        settings.retriever_k)

    conversations = ConversationStore.in_memory()
    audit: AnswerAuditLog = NO_AUDIT
    if settings.conversations_in_postgres:
        postgres = PostgresConversations(settings.conversations_database_url, settings.postgres_user,
                                         settings.postgres_password, settings.postgres_timeout)
        on_shutdown.append(postgres.close)
        conversations = ConversationStore(postgres.checkpoints, postgres.paused)
        audit = SqlAnswerAuditLog(postgres.database, settings.chat_model, PROMPT_VERSION,
                                  current_trace_id).create_table()
    else:
        log.warning("Paused conversations kept in memory: a restart loses them (set CONVERSATIONS_DATABASE_URL)")
        log.warning("Answers are not audited: no database (set CONVERSATIONS_DATABASE_URL)")

    ports = FlowPorts(
        llm=language_model(settings),
        graph_store=Neo4jGraphStore(driver, settings.neo4j_query_timeout, CLOCK),
        retriever=retriever,
        matcher=OntologyTermMatcher(),
        calendar=OntologyPlanCalendar(),
        member_record=member_health_record(settings),
        clock=CLOCK,
        tracer=OpenTelemetryFlowTracer(capture_content=settings.capture_content),
    )
    verifier = MemberJwtVerifier(
        settings.jwt_jwks_url, settings.jwt_algorithm_list, settings.jwks_timeout,
        settings.jwt_issuer, settings.jwt_audience, settings.jwt_leeway)
    app = create_app(CoverageInquiryService(ports, conversations, audit), verifier,
                     settings.allowed_origin_list, on_shutdown=on_shutdown)

    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app, excluded_urls="health")
    return app
