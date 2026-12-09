"""Member replies and the in-memory paused conversations."""

from datetime import UTC, datetime, timedelta

import pytest

from myhealthinsure.domain.models import MemberPromptKind, PausedConversation
from myhealthinsure.service.agent import member_replies
from myhealthinsure.service.in_memory_paused import InMemoryPausedConversations

T0 = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.mark.parametrize("reply", ["yes", "Yes!", " YES. ", "yeah", "ok", "Sure", "yes please", "that’s right",
                                   "go ahead"])
def test_approvals(reply):
    assert member_replies.is_approval(reply)
    assert not member_replies.is_refusal(reply)


@pytest.mark.parametrize("reply", ["no", "No.", "nope", "not sure", "I don't know", "I don’t know", "skip"])
def test_refusals(reply):
    assert member_replies.is_refusal(reply)
    assert not member_replies.is_approval(reply)


@pytest.mark.parametrize("reply", ["", "yes but is a CT covered?", "Is a CT scan covered?", "know", "yesterday"])
def test_neither(reply):
    assert not member_replies.is_approval(reply)
    assert not member_replies.is_refusal(reply)


def paused(conversation_id, member, expires):
    return PausedConversation(conversation_id, member, MemberPromptKind.NAME_CONDITION, expires)


def test_only_its_member_can_claim_a_conversation_and_only_once():
    store = InMemoryPausedConversations()
    store.save(paused("c1", "M-1", T0))

    assert store.claim("c1", "M-2") is None
    assert store.claim("c1", "M-1") is not None
    assert store.claim("c1", "M-1") is None


def test_expired_conversations_are_removed():
    store = InMemoryPausedConversations()
    store.save(paused("old", "M-1", T0))
    store.save(paused("new", "M-1", T0 + timedelta(seconds=600)))

    assert store.remove_expired(T0 + timedelta(seconds=1)) == ["old"]
    assert len(store) == 1


def test_past_the_limit_the_one_expiring_soonest_is_dropped():
    store = InMemoryPausedConversations(limit=2)
    store.save(paused("soon", "M-1", T0))
    store.save(paused("late", "M-1", T0 + timedelta(seconds=600)))
    store.save(paused("newest", "M-1", T0 + timedelta(seconds=900)))

    assert store.claim("soon", "M-1") is None
    assert store.claim("late", "M-1") is not None
    assert store.claim("newest", "M-1") is not None
