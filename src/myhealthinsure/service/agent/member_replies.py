"""Reads a member's short reply to a prompt: an approval, a refusal, or neither."""

from __future__ import annotations

import re

_YES = frozenset({
    "yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "correct", "right", "confirm",
    "confirmed", "approve", "approved", "go ahead", "yes please", "please do", "that's right",
    "that is right", "it is", "yes it is",
})
_NO = frozenset({
    "no", "n", "nope", "nah", "not that", "no it isn't", "no it is not", "wrong", "incorrect",
    "don't", "do not", "not sure", "i don't know", "i do not know", "don't know", "dont know",
    "skip", "none", "no thanks",
})
_END_PUNCTUATION = re.compile(r"[.!?,;:]+")
_SPACES = re.compile(r"\s+")


def is_approval(reply: str | None) -> bool:
    return normalize(reply) in _YES


def is_refusal(reply: str | None) -> bool:
    return normalize(reply) in _NO


def normalize(reply: str | None) -> str:
    """Lower case, typographic apostrophes straightened, end punctuation and extra spaces dropped."""
    text = (reply or "").lower().replace("’", "'")
    return _SPACES.sub(" ", _END_PUNCTUATION.sub(" ", text)).strip()
