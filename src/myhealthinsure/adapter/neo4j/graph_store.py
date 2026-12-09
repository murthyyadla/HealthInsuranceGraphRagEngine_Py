"""Looks coverage up with the fixed COVERAGE_QUERY, read-only and with a timeout."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from neo4j import READ_ACCESS, Driver, ManagedTransaction, unit_of_work
from neo4j.exceptions import DriverError, Neo4jError

from myhealthinsure.adapter.neo4j import ontology
from myhealthinsure.domain.errors import GraphUnavailableError
from myhealthinsure.domain.ports import Clock, GraphRecord, GraphStore, system_clock
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

MIN_TERM_LENGTH = 3
"""Shorter terms match by accident: "" matches every name and "er" matches "Lateral"."""


class Neo4jGraphStore(GraphStore):
    """Runs over one long-lived driver. Terms and plan years reach Neo4j only as query parameters.
    Coverage rules are looked up in the member's plan: in the plan years the question named, or else as
    of today on ``clock``, so only the plan version in effect today answers. Each read runs in
    ``execute_read`` (AccessMode.READ) with a transaction timeout; the driver never retries."""

    def __init__(self, driver: Driver, query_timeout: float, clock: Clock = system_clock) -> None:
        self._driver = driver
        self._query_timeout = query_timeout
        self._clock = clock

    def find_coverage(
        self, plan_id: str, terms: Sequence[str], plan_years: Sequence[int]
    ) -> list[GraphRecord]:
        searchable = searchable_terms(terms)
        if not searchable:
            return []
        return self._run_read(ontology.COVERAGE_QUERY, {
            "plan_id": plan_id,
            "terms": searchable,
            "plan_years": list(plan_years),
            "as_of": self._clock().date(),
        })

    def coverage_query(self) -> str:
        return ontology.COVERAGE_QUERY

    def _run_read(self, cypher: str, parameters: dict[str, Any]) -> list[GraphRecord]:
        started = time.monotonic()

        @unit_of_work(timeout=self._query_timeout)
        def read(tx: ManagedTransaction) -> list[GraphRecord]:
            return [_plain(record.data()) for record in tx.run(cypher, parameters)]

        try:
            with self._driver.session(default_access_mode=READ_ACCESS) as session:
                records = session.execute_read(read)
        except (Neo4jError, DriverError) as e:
            log.warning("Neo4j read failed",
                        extra=kv(error_type=type(e).__name__, timeout=self._query_timeout))
            raise GraphUnavailableError(f"{type(e).__name__}: {e}") from e
        log.info("Neo4j read completed",
                 extra=kv(records=len(records), duration_ms=int((time.monotonic() - started) * 1000)))
        return records

    def close(self) -> None:
        self._driver.close()


def searchable_terms(terms: Sequence[str | None]) -> list[str]:
    """Trimmed, at least MIN_TERM_LENGTH characters, without case-insensitive repeats."""
    by_lower_case: dict[str, str] = {}
    for term in terms:
        trimmed = (term or "").strip()
        if len(trimmed) >= MIN_TERM_LENGTH:
            by_lower_case.setdefault(trimmed.lower(), trimmed)
    return list(by_lower_case.values())


def _plain(value: Any) -> Any:
    """Neo4j values as plain data: temporal values (a plan version's dates) become ISO strings, so
    records can be checkpointed, audited and shown to the model."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    iso_format = getattr(value, "iso_format", None)
    if callable(iso_format):
        return iso_format()
    return value
