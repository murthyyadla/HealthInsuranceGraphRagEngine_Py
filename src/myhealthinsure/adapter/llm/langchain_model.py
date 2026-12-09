"""LangChain implementation of the CoverageLanguageModel port.

Prompts are sent as ready-made messages, never as templates, so braces in user text or graph records
can't break rendering. LLM output is untrusted: structured output is parsed into a typed record before
it leaves this module. Timeouts and retries are configured on the underlying chat model.

Each step can run with lighter options (such as a lower reasoning effort) for speed. Answer writing
comes after routing, so its options can't change which source answers. Extraction's terms decide what
the graph is searched for; it runs only for questions that name nothing the graph knows, which
matching finds without the model.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from myhealthinsure.adapter.llm import prompts
from myhealthinsure.adapter.llm.marker_gate import MarkerGate, without_closing_marker
from myhealthinsure.adapter.llm.structured_terms import RESPONSE_FORMAT, AnthemSbcStructuredTerms
from myhealthinsure.adapter.observability.chat_spans import chat_span
from myhealthinsure.domain.models import ClinicalTerms
from myhealthinsure.domain.ports import AnswerTokens, CoverageLanguageModel, GraphRecord
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

PROMPT_VERSION = prompts.VERSION
"""The version of the prompts answers are written from."""
NO_APPLICABLE_RULE = prompts.NO_APPLICABLE_RULE


def _text(message: BaseMessage | Any) -> str:
    """A reply's text: string content, or the text parts of content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, str) or (isinstance(part, Mapping) and part.get("type") in (None, "text"))
        )
    return ""


def records_json(records: Sequence[GraphRecord]) -> str:
    return json.dumps([dict(r) for r in records], ensure_ascii=False, default=str)


class LangChainCoverageLanguageModel(CoverageLanguageModel):
    """``extract_options`` and ``answer_options`` are extra request parameters (e.g.
    ``{"reasoning_effort": "low"}``) for term extraction and answer writing; None keeps the model's
    defaults. ``capture_content`` puts prompts and replies on the model calls' spans (for Langfuse and LangSmith)."""

    def __init__(
        self,
        chat: BaseChatModel,
        extract_options: Mapping[str, Any] | None = None,
        answer_options: Mapping[str, Any] | None = None,
        model_name: str | None = None,
        capture_content: bool = False,
    ) -> None:
        self._chat = chat
        self._extract_options = dict(extract_options) if extract_options else None
        self._answer_options = dict(answer_options) if answer_options else None
        self._model_name = model_name or str(getattr(chat, "model_name", None) or "unknown")
        self._capture_content = capture_content

    def extract_terms(self, question: str) -> ClinicalTerms:
        reply = self._complete(
            "extract_terms",
            {**(self._extract_options or {}), "response_format": RESPONSE_FORMAT},
            prompts.EXTRACTION_SYSTEM,
            question,
        )
        try:
            parsed = AnthemSbcStructuredTerms.model_validate_json(reply)
        except ValidationError:
            log.warning("Term extraction returned malformed output; searching without terms")
            return ClinicalTerms.none()
        return ClinicalTerms(parsed.extracted_symptoms, parsed.standard_sbc_benefits, parsed.valid_plan_years())

    def answer_from_graph(self, question: str, records: Sequence[GraphRecord]) -> str | None:
        answer = self._complete(
            "answer_from_graph", self._answer_options, prompts.GRAPH_ANSWER_SYSTEM,
            prompts.graph_answer_user(question, records_json(records)))
        # The reply must open with the marker: an answer that merely mentions it is still an answer.
        if answer.strip().startswith(NO_APPLICABLE_RULE):
            log.info("Graph records don't apply to the question")
            return None
        return without_closing_marker(answer, NO_APPLICABLE_RULE)

    def stream_answer_from_graph(
        self, question: str, records: Sequence[GraphRecord], tokens: AnswerTokens
    ) -> str | None:
        gate = MarkerGate(NO_APPLICABLE_RULE, tokens)
        answer = self._stream(
            "answer_from_graph", prompts.GRAPH_ANSWER_SYSTEM,
            prompts.graph_answer_user(question, records_json(records)), gate.accept)
        gate.finish()
        if gate.declined:
            log.info("Graph records don't apply to the question")
            return None
        return without_closing_marker(answer, NO_APPLICABLE_RULE)

    def answer_from_handbook(self, question: str, handbook_context: str) -> str:
        return self._complete(
            "answer_from_handbook", self._answer_options, prompts.HANDBOOK_ANSWER_SYSTEM,
            prompts.handbook_answer_user(question, handbook_context))

    def stream_answer_from_handbook(self, question: str, handbook_context: str, tokens: AnswerTokens) -> str:
        return self._stream(
            "answer_from_handbook", prompts.HANDBOOK_ANSWER_SYSTEM,
            prompts.handbook_answer_user(question, handbook_context), tokens)

    def _model(self, options: Mapping[str, Any] | None) -> Any:
        return self._chat.bind(**options) if options else self._chat

    def _complete(self, step: str, options: Mapping[str, Any] | None, system: str, user: str) -> str:
        started = time.monotonic()
        with chat_span(self._model_name, step, [("system", system), ("user", user)],
                       self._capture_content) as call:
            reply = self._model(options).invoke([SystemMessage(system), HumanMessage(user)])
            call.reply = _text(reply)
            call.usage(getattr(reply, "usage_metadata", None))
        _log_call(step, started)
        return call.reply

    def _stream(self, step: str, system: str, user: str, on_text: Callable[[str], None]) -> str:
        """Streams an answer step, handing each piece of text to ``on_text``, and returns the whole
        answer. The chat model's read timeout bounds the wait for each piece."""
        started = time.monotonic()
        pieces: list[str] = []
        with chat_span(self._model_name, step, [("system", system), ("user", user)],
                       self._capture_content) as call:
            for chunk in self._model(self._answer_options).stream([SystemMessage(system), HumanMessage(user)]):
                piece = _text(chunk)
                if piece:
                    pieces.append(piece)
                    on_text(piece)
                call.usage(getattr(chunk, "usage_metadata", None) or None)
            call.reply = "".join(pieces)
        _log_call(step, started)
        return call.reply


def _log_call(step: str, started: float) -> None:
    log.info("LLM call completed", extra=kv(step=step, duration_ms=int((time.monotonic() - started) * 1000)))
