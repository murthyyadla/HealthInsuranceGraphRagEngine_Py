"""Console logging: ``time level [trace id] logger message key=value ...``."""

from __future__ import annotations

import logging
import sys
from typing import Any

from myhealthinsure.adapter.observability.flow_tracer import current_trace_id
from myhealthinsure.log import KEY_VALUES


def _value(value: Any) -> str:
    text = str(value)
    return f'"{text}"' if not text or any(c.isspace() for c in text) else text


class KeyValueFormatter(logging.Formatter):
    """Prints the key-values attached with ``extra=kv(...)`` after the message, and the current trace id
    (the same id as the X-Trace-Id header, the tracing UI and answer_audit.trace_id)."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)5s [%(trace_id)s] %(name)s %(message)s%(key_values)s")

    def format(self, record: logging.LogRecord) -> str:
        record.trace_id = current_trace_id() or ""
        values = getattr(record, KEY_VALUES, None) or {}
        record.key_values = "".join(f" {key}={_value(value)}" for key, value in values.items())
        return super().format(record)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(KeyValueFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpcore", "neo4j", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
