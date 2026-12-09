"""The process-wide Neo4j driver, with explicit timeouts."""

from __future__ import annotations

from typing import Any

from neo4j import Driver, GraphDatabase


def config(connection_timeout: float) -> dict[str, Any]:
    """Driver settings: a connection timeout, and no transaction retries (managed transactions retry
    for 30 s by default; the handbook fallback must not wait)."""
    return {"connection_timeout": connection_timeout, "max_transaction_retry_time": 0}


def connect(uri: str, user: str, password: str, connection_timeout: float) -> Driver:
    """Create the process-wide driver. It connects lazily, on first use."""
    return GraphDatabase.driver(uri, auth=(user, password), **config(connection_timeout))
