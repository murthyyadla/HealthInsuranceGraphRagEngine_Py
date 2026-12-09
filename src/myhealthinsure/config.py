"""Typed runtime configuration, read once at startup from the environment (and a .env file).

Environment variable names match the Java engine and docker-compose. Durations accept ``5s``,
``500ms``, ``2m`` or a number of seconds.
"""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import AliasChoices, BeforeValidator, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from myhealthinsure.adapter.neo4j.ontology import PPO_GOLD

_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*$")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, None: 1.0}


def parse_duration(value: object) -> float:
    """Seconds, from ``5s``, ``500ms``, ``2m``, ``1h`` or a plain number of seconds."""
    if isinstance(value, int | float):
        return float(value)
    match = _DURATION.match(str(value))
    if not match:
        raise ValueError(f"Not a duration: {value!r} (use e.g. 5s, 500ms, 2m)")
    return float(match.group(1)) * _UNIT_SECONDS[match.group(2)]


Seconds = Annotated[float, BeforeValidator(parse_duration)]


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    port: int = 8000
    log_level: str = "INFO"

    # --- OpenAI (LLM + embeddings). The handbook index must be built and queried with the same model.
    openai_api_key: str = ""
    chat_model: str = "gpt-5-mini"
    llm_timeout: Seconds = 60.0
    """Per request, and how long a streamed answer may go without new text."""
    llm_max_retries: int = 2
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    # Blank = model default. Answer writing runs after routing, so it can't change the source. "minimal"
    # halves answer time (median 3.2 s vs 5.6 s a question at "low", 2026-12-09) with the same eval results.
    llm_answer_reasoning_effort: str = "minimal"
    llm_answer_verbosity: str = "low"
    # Term extraction runs only for questions that name nothing in the ontology. "minimal" halves its time
    # (median 1.7 s vs 3.5 s at "low", 2026-12-09) with the same terms on everyday-words graph questions.
    llm_extract_reasoning_effort: str = "minimal"

    # --- Neo4j. Defaults match docker-compose; for host runs set NEO4J_URI=bolt://localhost:7687.
    neo4j_uri: str = "bolt://neo4j-db:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_connection_timeout: Seconds = 3.0
    neo4j_query_timeout: Seconds = 5.0

    # --- Handbook index (Chroma). Chroma's own defaults, so an index built by the other engines is reused.
    chroma_url: str = "http://chroma:8000"
    chroma_tenant: str = "default_tenant"
    chroma_database: str = "default_database"
    chroma_collection: str = "langchain"
    chroma_timeout: Seconds = 10.0
    # Handbook passages per question. At 2, a similar amount could hide the right one: the family drug
    # deductible ranked above the overall family deductible, which came third (2026-12-09).
    retriever_k: int = 5
    handbook_pdf_path: str = "data/BenefitSummary.pdf"
    handbook_chunk_size_tokens: int = 150
    handbook_plan_id: str = PPO_GOLD
    """The seeded plan the handbook PDF describes; chunks are tagged with it, and name it in place of
    the PDF's own plan name (indexer.SOURCE_PLAN_NAME)."""

    # --- Member tokens: RS256 JWTs carrying member_id and plan_id, verified against the issuer's JWKS.
    jwt_jwks_url: str = ""
    jwt_issuer: str = ""
    jwt_audience: str = ""
    jwt_algorithms: str = "RS256"
    jwt_leeway: Seconds = 30.0
    jwks_timeout: Seconds = 5.0

    # --- FHIR R4 server with members' health records. Blank = off.
    fhir_base_url: str = ""
    fhir_member_identifier_system: str = "urn:myhealthinsure:member"
    fhir_timeout: Seconds = 5.0

    # --- Paused conversations and the answer audit. Blank = in memory (lost on restart), no audit.
    conversations_database_url: str = Field(
        default="", validation_alias=AliasChoices("CONVERSATIONS_DATABASE_URL", "CONVERSATIONS_JDBC_URL"))
    postgres_user: str = "myhealthinsure"
    postgres_password: str = "myhealthinsure"
    postgres_timeout: Seconds = 5.0

    # --- Tracing (OpenTelemetry over OTLP/HTTP, e.g. Jaeger). Blank = spans recorded but not sent.
    otel_exporter_otlp_traces_endpoint: str = Field(
        default="",
        validation_alias=AliasChoices("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "TRACING_OTLP_ENDPOINT"))
    tracing_sampling_probability: float = 1.0
    service_name: str = "myhealthinsure-graphrag-engine"

    # --- Langfuse (LLM observability). Blank endpoint = off.
    langfuse_otlp_endpoint: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_capture_content: bool = False
    """Also send member ids, questions, prompts and answers (health information) to Langfuse."""
    langfuse_timeout: Seconds = 5.0

    # --- LangSmith (LLM observability, over its OTLP endpoint). Blank endpoint = off.
    langsmith_otlp_endpoint: str = ""
    """e.g. https://api.smith.langchain.com/otel/v1/traces (EU: https://eu.api.smith.langchain.com/...)."""
    langsmith_api_key: str = ""
    langsmith_project: str = ""
    """Blank = the workspace's default project."""
    langsmith_capture_content: bool = False
    """Also send member ids, questions, prompts and answers (health information) to LangSmith."""
    langsmith_timeout: Seconds = 5.0

    allowed_origins: str = (
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000")

    @property
    def jwt_algorithm_list(self) -> list[str]:
        return _split(self.jwt_algorithms)

    @property
    def allowed_origin_list(self) -> list[str]:
        return _split(self.allowed_origins)

    @property
    def fhir_enabled(self) -> bool:
        return bool(self.fhir_base_url.strip())

    @property
    def conversations_in_postgres(self) -> bool:
        return bool(self.conversations_database_url.strip())

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_otlp_endpoint.strip())

    @property
    def langsmith_enabled(self) -> bool:
        return bool(self.langsmith_otlp_endpoint.strip())

    @property
    def langfuse_receives_content(self) -> bool:
        return self.langfuse_enabled and self.langfuse_capture_content

    @property
    def langsmith_receives_content(self) -> bool:
        return self.langsmith_enabled and self.langsmith_capture_content

    @property
    def capture_content(self) -> bool:
        """Whether spans record member text: only when Langfuse or LangSmith is on with capture asked for.
        Each exporter not cleared for it removes it before sending."""
        return self.langfuse_receives_content or self.langsmith_receives_content
