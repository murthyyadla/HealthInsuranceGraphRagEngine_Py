"""Structured logging helper shared by every layer (no framework imports).

Log with key-values, never ``print``::

    log.info("Coverage question received", extra=kv(member_id=..., plan_id=...))

The formatter installed by ``entrypoint.logging_config`` prints them as ``key=value`` after the
message, with the current trace id.
"""

from __future__ import annotations

from typing import Any

KEY_VALUES = "kv"


def kv(**values: Any) -> dict[str, Any]:
    """The ``extra`` argument carrying ``values`` as the log line's key-values."""
    return {KEY_VALUES: values}
