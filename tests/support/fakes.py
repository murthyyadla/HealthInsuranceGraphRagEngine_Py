"""In-memory fakes of the ports, and a LangChain chat model stand-in. No network."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from myhealthinsure.domain.errors import MemberRecordUnavailableError
from myhealthinsure.domain.models import ClinicalTerms
from myhealthinsure.domain.ports import (
    CoverageLanguageModel,
    GraphRecord,
    GraphStore,
    HandbookRetriever,
    MemberHealthRecord,
    PlanCalendar,
    QuestionTermMatcher,
)


class FakeCoverageLanguageModel(CoverageLanguageModel):
    """Records what it was asked."""

    def __init__(self, symptoms: Sequence[str] = ("meniscus tear",), benefits: Sequence[str] = ("Imaging",),
                 plan_years: Sequence[int] = (), terms: ClinicalTerms | None = None) -> None:
        self.terms = terms or ClinicalTerms(symptoms, benefits, plan_years)
        self.decline_graph_records = False
        """When true, graph records are judged not to apply to the question."""
        self.graph_answers: list[list[GraphRecord]] = []
        self.graph_questions: list[str] = []
        self.handbook_answers: list[str] = []
        self.extractions: list[str] = []

    def extract_terms(self, question: str) -> ClinicalTerms:
        self.extractions.append(question)
        return self.terms

    def answer_from_graph(self, question: str, records: Sequence[GraphRecord]) -> str | None:
        self.graph_answers.append(list(records))
        self.graph_questions.append(question)
        return None if self.decline_graph_records else f"GRAPH ANSWER from {list(records)}"

    def answer_from_handbook(self, question: str, handbook_context: str) -> str:
        self.handbook_answers.append(handbook_context)
        return f"HANDBOOK ANSWER from {handbook_context}"


QUERY = "FAKE COVERAGE QUERY"


class FakeGraphStore(GraphStore):
    def __init__(self, records: Sequence[GraphRecord] = (), error: Exception | None = None) -> None:
        self.records = list(records)
        self.error = error
        self.searches: list[list[str]] = []
        self.plan_ids: list[str] = []
        self.plan_years: list[list[int]] = []

    def find_coverage(self, plan_id: str, terms: Sequence[str], plan_years: Sequence[int]) -> list[GraphRecord]:
        self.plan_ids.append(plan_id)
        self.plan_years.append(list(plan_years))
        self.searches.append(list(terms))
        if self.error is not None:
            raise self.error
        return self.records

    def coverage_query(self) -> str:
        return QUERY


class FakeRetriever(HandbookRetriever):
    def __init__(self, chunks: Sequence[str] = (), error: Exception | None = None) -> None:
        self.chunks = list(chunks)
        self.error = error
        self.queries: list[str] = []
        self.plan_ids: list[str] = []

    def retrieve(self, plan_id: str, query: str) -> list[str]:
        self.plan_ids.append(plan_id)
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.chunks


class FixedMatcher(QuestionTermMatcher):
    def __init__(self, terms: ClinicalTerms) -> None:
        self.terms = terms

    def match(self, question: str | None) -> ClinicalTerms:
        return self.terms


class FixedCalendar(PlanCalendar):
    def __init__(self, latest: int | None) -> None:
        self.latest = latest

    def latest_plan_year(self, plan_id: str) -> int | None:
        return self.latest


class Vocabulary(QuestionTermMatcher):
    """A tiny ontology: matches the MRI and the two meniscus tears by name."""

    def match(self, question: str | None) -> ClinicalTerms:
        lower = (question or "").lower()
        conditions = []
        if "lateral" in lower or "torn meniscus" in lower:
            conditions.append("Lateral Meniscus Tear")
        if "medial" in lower:
            conditions.append("Medial Meniscus Tear")
        procedures = ["Knee MRI Scan"] if "mri" in lower else []
        years = [2027] if "2027" in lower else []
        if procedures and not conditions and "shoulder" in lower:
            return ClinicalTerms(plan_years=years, other_body_site="shoulder")
        if not conditions and not procedures:
            return ClinicalTerms.none()
        return ClinicalTerms(conditions, procedures, years)

    def conditions_coded(self, icd10_codes: Collection[str], procedures: Collection[str]) -> list[str]:
        return ["Lateral Meniscus Tear"] if "M23.26" in icd10_codes else []

    def known_conditions(self, procedures: Collection[str]) -> list[str]:
        return ["Lateral Meniscus Tear", "Medial Meniscus Tear"]


class FakeRecord(MemberHealthRecord):
    """Records the members it was asked about."""

    def __init__(self, codes: Sequence[str] = (), unavailable: bool = False) -> None:
        self.codes = list(codes)
        self.unavailable = unavailable
        self.members: list[str] = []

    def active_condition_codes(self, member_id: str) -> list[str]:
        self.members.append(member_id)
        if self.unavailable:
            raise MemberRecordUnavailableError("FHIR down")
        return self.codes


class MovableClock:
    """A clock the test moves forward."""

    def __init__(self, now: datetime = datetime(2026, 6, 1, tzinfo=UTC)) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def fixed_clock(when: datetime) -> MovableClock:
    return MovableClock(when)


IN_2026 = fixed_clock(datetime(2026, 12, 8, 12, tzinfo=UTC))
"""Today, as the service sees it, in plan year 2026."""

DEFAULT_MODEL = "gpt-5-mini"
STREAM_PIECE = 5


class FakeChatModel(BaseChatModel):
    """LangChain chat-model stand-in, used to drive the real LangChain adapter.

    - A term-extraction prompt gets the configured symptoms/benefits back as JSON.
    - Any other prompt is answer synthesis: the reply echoes the prompt, so a test can see which source
      (graph records or handbook text) the answer was built from.
    """

    symptoms: list[str] = ["meniscus tear"]
    benefits: list[str] = ["Imaging"]
    plan_years: list[int] | None = None
    """Plan years in the extraction reply; None leaves the field out, as older replies did."""
    graph_answer_reply: str | None = None
    """When set, the reply to graph-answer prompts (e.g. the "no applicable rule" marker)."""
    synthesis_prompts: list[str] = []
    options_by_kind: dict[str, dict[str, Any]] = {}
    """The request options each kind of call arrived with: "extract" or "synthesis"."""
    streamed_calls: int = 0
    fail_with: str | None = None
    """When set, every call (and stream) fails with this message."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return DEFAULT_MODEL

    def _reply(self, messages: list[BaseMessage], options: dict[str, Any]) -> str:
        if self.fail_with:
            raise RuntimeError(self.fail_with)
        text = "\n".join(str(m.content) for m in messages)
        if "extract clinical terms" in text:
            self.options_by_kind["extract"] = options
            body: dict[str, Any] = {"extracted_symptoms": self.symptoms, "standard_sbc_benefits": self.benefits}
            if self.plan_years is not None:
                body["plan_years"] = self.plan_years
            return json.dumps(body)
        self.options_by_kind["synthesis"] = options
        self.synthesis_prompts.append(text)
        if self.graph_answer_reply is not None and "Graph Payload:" in text:
            return self.graph_answer_reply
        return "ANSWER built from: " + text

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._reply(messages, kwargs)))])

    def _stream(self, messages: list[BaseMessage], stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """Streams the same reply as a call, in pieces of STREAM_PIECE characters."""
        self.streamed_calls += 1
        reply = self._reply(messages, kwargs)
        for i in range(0, len(reply), STREAM_PIECE):
            yield ChatGenerationChunk(message=AIMessageChunk(content=reply[i:i + STREAM_PIECE]))


def fake_chat(**fields: Any) -> FakeChatModel:
    """A FakeChatModel with fresh recording lists."""
    return FakeChatModel(synthesis_prompts=[], options_by_kind={}, **fields)
