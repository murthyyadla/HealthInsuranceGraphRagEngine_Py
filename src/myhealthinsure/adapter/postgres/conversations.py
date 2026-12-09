"""Paused coverage flows kept in Postgres, so they outlive restarts and are shared by every API
instance: LangGraph's PostgresSaver holds the checkpoints, and the paused_conversation table who each
waits for. Connecting and each statement have a timeout."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit, urlunsplit

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from myhealthinsure.adapter.postgres.paused_conversations import SqlPausedConversations
from myhealthinsure.adapter.postgres.sql import PsycopgDatabase
from myhealthinsure.log import kv

log = logging.getLogger(__name__)


def _redacted(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


class PostgresConversations:
    def __init__(self, url: str, user: str, password: str, timeout: float) -> None:
        """Connects to ``url`` (``postgresql://host:port/db``; a ``jdbc:`` prefix is ignored) and creates
        the tables if they don't exist. ``timeout`` (seconds) bounds connecting, waiting for a pooled
        connection, and each statement."""
        conninfo = url.removeprefix("jdbc:")
        self.pool = ConnectionPool(
            conninfo,
            min_size=1,
            max_size=10,
            timeout=max(0.25, timeout),
            name="conversations",
            open=False,
            # What PostgresSaver needs: autocommit, dict rows, no prepared statements.
            kwargs={
                "user": user,
                "password": password,
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "connect_timeout": max(1, int(timeout)),
                "options": f"-c statement_timeout={int(timeout * 1000)}",
            },
        )
        try:
            self.pool.open(wait=True, timeout=max(1.0, timeout))
            self.checkpoints = PostgresSaver(self.pool)  # type: ignore[arg-type]
            self.checkpoints.setup()
            self.database = PsycopgDatabase(self.pool)
            self.paused = SqlPausedConversations(self.database).create_table()
        except Exception as e:
            self.pool.close()
            raise RuntimeError("Could not set up the conversation store in Postgres") from e
        log.info("Paused conversations kept in Postgres", extra=kv(url=_redacted(conninfo)))

    def close(self) -> None:
        self.pool.close()
