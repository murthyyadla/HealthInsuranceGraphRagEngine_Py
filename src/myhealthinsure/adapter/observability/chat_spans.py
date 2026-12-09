"""Each model call as a span: Langfuse shows it as a generation, with its model and tokens, and, when
content capture is on, its messages and reply (protected health information, removed from every other
exporter by ContentRedactingSpanExporter)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace

from myhealthinsure.adapter.observability import attributes

_tracer = trace.get_tracer("myhealthinsure.llm")


@dataclass
class ChatCall:
    """What a model call reports back to its span."""

    reply: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def usage(self, usage: Any) -> None:
        """Takes the token counts of a LangChain ``usage_metadata`` (a mapping), if any."""
        if usage:
            self.input_tokens = usage.get("input_tokens")
            self.output_tokens = usage.get("output_tokens")


def messages_json(messages: Sequence[tuple[str, str]]) -> str:
    """The messages as Langfuse's generation input: ``[{"role": ..., "content": ...}]``."""
    return json.dumps([{"role": role, "content": content} for role, content in messages],
                      ensure_ascii=False, separators=(",", ":"))


@contextmanager
def chat_span(model: str, step: str, messages: Sequence[tuple[str, str]],
              capture_content: bool) -> Iterator[ChatCall]:
    """A "chat <model>" span around one model call, with gen_ai attributes; the caller fills in the
    yielded ChatCall."""
    with _tracer.start_as_current_span(f"chat {model}", kind=trace.SpanKind.CLIENT, attributes={
        "gen_ai.operation.name": "chat",
        "gen_ai.system": "openai",
        "gen_ai.request.model": model,
        "coverage.llm.step": step,
        attributes.OBSERVATION_TYPE: "generation",
    }) as span:
        call = ChatCall()
        if capture_content:
            span.set_attribute(attributes.INPUT, messages_json(messages))
        yield call
        if call.input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", call.input_tokens)
        if call.output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", call.output_tokens)
        if capture_content and call.reply is not None:
            span.set_attribute(attributes.OUTPUT, call.reply)
