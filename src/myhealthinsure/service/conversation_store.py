"""Where paused coverage flows are kept."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from myhealthinsure.domain.ports import PausedConversations
from myhealthinsure.service.in_memory_paused import InMemoryPausedConversations


@dataclass(frozen=True)
class ConversationStore:
    """The flows' checkpointed state, and the record of who each is waiting for. Both must be equally
    durable: a checkpoint without its paused conversation, or the reverse, can't be resumed."""

    checkpoints: BaseCheckpointSaver
    paused: PausedConversations

    @classmethod
    def in_memory(cls) -> ConversationStore:
        """In this process's memory: a restart loses every paused flow."""
        return cls(InMemorySaver(), InMemoryPausedConversations())
