"""Paused conversations in this process's memory: lost on restart."""

from __future__ import annotations

import threading
from datetime import datetime

from myhealthinsure.domain.models import PausedConversation
from myhealthinsure.domain.ports import PausedConversations

DEFAULT_LIMIT = 10_000


class InMemoryPausedConversations(PausedConversations):
    """At most ``limit`` are kept: past it, the conversation expiring soonest is dropped first."""

    def __init__(self, limit: int = DEFAULT_LIMIT) -> None:
        self._by_id: dict[str, PausedConversation] = {}
        self._limit = limit
        self._lock = threading.Lock()

    def save(self, conversation: PausedConversation) -> None:
        with self._lock:
            while len(self._by_id) >= self._limit:
                oldest = min(self._by_id.values(), key=lambda c: c.expires)
                del self._by_id[oldest.id]
            self._by_id[conversation.id] = conversation

    def claim(self, conversation_id: str, member_id: str) -> PausedConversation | None:
        with self._lock:
            candidate = self._by_id.get(conversation_id)
            if candidate is None or candidate.member_id != member_id:
                return None
            return self._by_id.pop(conversation_id)

    def remove_expired(self, now: datetime) -> list[str]:
        with self._lock:
            expired = [c.id for c in self._by_id.values() if c.expired_at(now)]
            for conversation_id in expired:
                del self._by_id[conversation_id]
            return expired

    def __len__(self) -> int:
        return len(self._by_id)
