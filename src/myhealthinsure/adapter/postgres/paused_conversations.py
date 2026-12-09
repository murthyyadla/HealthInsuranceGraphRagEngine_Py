"""Paused conversations in the paused_conversation table."""

from __future__ import annotations

from datetime import datetime

from myhealthinsure.adapter.postgres.sql import SqlDatabase
from myhealthinsure.domain.models import MemberPromptKind, PausedConversation
from myhealthinsure.domain.ports import PausedConversations

CREATE_TABLE = """CREATE TABLE IF NOT EXISTS paused_conversation (
    conversation_id VARCHAR(64) PRIMARY KEY,
    member_id VARCHAR(255) NOT NULL,
    prompt_kind VARCHAR(40) NOT NULL,
    expires_at TIMESTAMP WITH TIME ZONE NOT NULL
)"""
CREATE_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_paused_conversation_expires_at ON paused_conversation(expires_at)"
)


class SqlPausedConversations(PausedConversations):
    """A claim deletes the row it reads in one statement (DELETE ... RETURNING), so only one reply
    resumes a flow."""

    def __init__(self, database: SqlDatabase) -> None:
        self._db = database

    def create_table(self) -> SqlPausedConversations:
        """Creates the table if it doesn't exist."""
        self._db.execute(CREATE_TABLE)
        self._db.execute(CREATE_INDEX)
        return self

    def save(self, conversation: PausedConversation) -> None:
        self._db.execute(
            "INSERT INTO paused_conversation (conversation_id, member_id, prompt_kind, expires_at) "
            "VALUES (%s, %s, %s, %s)",
            (conversation.id, conversation.member_id, conversation.kind.name,
             self._db.timestamp(conversation.expires)),
        )

    def claim(self, conversation_id: str, member_id: str) -> PausedConversation | None:
        rows = self._db.execute(
            "DELETE FROM paused_conversation WHERE conversation_id = %s AND member_id = %s "
            "RETURNING prompt_kind, expires_at",
            (conversation_id, member_id),
        )
        if not rows:
            return None
        kind, expires = rows[0]
        return PausedConversation(
            conversation_id, member_id, MemberPromptKind[kind], self._db.read_timestamp(expires))

    def remove_expired(self, now: datetime) -> list[str]:
        rows = self._db.execute(
            "DELETE FROM paused_conversation WHERE expires_at < %s RETURNING conversation_id",
            (self._db.timestamp(now),),
        )
        return [row[0] for row in rows]
