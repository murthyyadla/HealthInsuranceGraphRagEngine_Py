"""Every answer in the answer_audit table."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any

from myhealthinsure.adapter.postgres.sql import SqlDatabase
from myhealthinsure.domain.models import AnswerAuditEntry
from myhealthinsure.domain.ports import AnswerAuditLog

CREATE_TABLE = """CREATE TABLE IF NOT EXISTS answer_audit (
    audit_id VARCHAR(36) PRIMARY KEY,
    answered_at TIMESTAMP WITH TIME ZONE NOT NULL,
    member_id VARCHAR(255) NOT NULL,
    plan_id VARCHAR(255) NOT NULL,
    conversation_id VARCHAR(64) NOT NULL,
    trace_id VARCHAR(64),
    question TEXT NOT NULL,
    routing_path VARCHAR(64) NOT NULL,
    plan_years TEXT NOT NULL,
    terms TEXT NOT NULL,
    graph_records TEXT NOT NULL,
    handbook_context TEXT NOT NULL,
    member_record_read BOOLEAN NOT NULL,
    condition_source VARCHAR(32) NOT NULL,
    added_conditions TEXT NOT NULL,
    model VARCHAR(128) NOT NULL,
    prompt_version VARCHAR(64) NOT NULL,
    answer TEXT NOT NULL
)"""
CREATE_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_answer_audit_member_answered_at ON answer_audit(member_id, answered_at)"
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


class SqlAnswerAuditLog(AnswerAuditLog):
    """Each answer with the model and prompt version that wrote it and the trace it ran in. Lists and
    the graph's records are stored as JSON text. Rows are only ever inserted. They hold protected
    health information (questions, conditions, answers).

    ``trace_id`` gives the current trace's id, or None outside a trace."""

    def __init__(self, database: SqlDatabase, model: str, prompt_version: str,
                 trace_id: Callable[[], str | None]) -> None:
        self._db = database
        self._model = model
        self._prompt_version = prompt_version
        self._trace_id = trace_id

    def create_table(self) -> SqlAnswerAuditLog:
        """Creates the table if it doesn't exist."""
        self._db.execute(CREATE_TABLE)
        self._db.execute(CREATE_INDEXES)
        return self

    def record(self, entry: AnswerAuditEntry) -> None:
        self._db.execute(
            "INSERT INTO answer_audit (audit_id, answered_at, member_id, plan_id, conversation_id, "
            "trace_id, question, routing_path, plan_years, terms, graph_records, handbook_context, "
            "member_record_read, condition_source, added_conditions, model, prompt_version, answer) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                str(uuid.uuid4()),
                self._db.timestamp(entry.answered_at),
                entry.member_id,
                entry.plan_id,
                entry.conversation_id,
                self._trace_id(),
                entry.question,
                entry.routing_path.label,
                _json(list(entry.plan_years)),
                _json(list(entry.terms)),
                _json([dict(r) for r in entry.graph_records]),
                entry.handbook_context,
                entry.member_record_read,
                entry.condition_source,
                _json(list(entry.added_conditions)),
                self._model,
                self._prompt_version,
                entry.answer,
            ),
        )
