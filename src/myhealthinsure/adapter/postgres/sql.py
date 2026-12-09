"""The little SQL the tables need, over any DB-API database: Postgres in production (psycopg), SQLite
in tests. Statements are written with ``%s`` placeholders and use only SQL both understand."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from typing import Any

from psycopg.rows import tuple_row
from psycopg_pool import ConnectionPool


class SqlDatabase(ABC):
    """Connections run in autocommit: each statement is its own transaction."""

    placeholder = "%s"

    @abstractmethod
    def connection(self) -> AbstractContextManager[Any]: ...

    def cursor(self, connection: Any) -> Any:
        """A cursor whose rows are tuples."""
        return connection.cursor()

    def sql(self, statement: str) -> str:
        return statement if self.placeholder == "%s" else statement.replace("%s", self.placeholder)

    def timestamp(self, value: datetime) -> Any:
        return value

    def read_timestamp(self, value: Any) -> datetime:
        return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        """Runs one statement; the rows it returns, if any."""
        with self.connection() as connection:
            cursor = self.cursor(connection)
            try:
                cursor.execute(self.sql(statement), parameters)
                return list(cursor.fetchall()) if cursor.description else []
            finally:
                cursor.close()


class PsycopgDatabase(SqlDatabase):
    """Over a psycopg connection pool whose connections are in autocommit."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def connection(self) -> AbstractContextManager[Any]:
        return self._pool.connection()

    def cursor(self, connection: Any) -> Any:
        return connection.cursor(row_factory=tuple_row)


class SqliteDatabase(SqlDatabase):
    """A SQLite database (tests and local experiments). Timestamps are stored as UTC ISO text."""

    placeholder = "?"

    def __init__(self, path: str = ":memory:") -> None:
        import sqlite3

        self._connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)

    @contextmanager
    def connection(self) -> Iterator[Any]:
        yield self._connection

    def timestamp(self, value: datetime) -> Any:
        return value.astimezone(UTC).isoformat()
