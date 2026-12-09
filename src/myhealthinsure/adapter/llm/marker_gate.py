"""Keeps a marker out of the text members see: a reply that opens with it is declined, and one that
closes an answer, on a line of its own, is dropped."""

from __future__ import annotations

import re

from myhealthinsure.domain.ports import AnswerTokens

_SPACES = re.compile(r"\s+")


def without_closing_marker(text: str, marker: str) -> str:
    """``text`` without a last line that is only ``marker``."""
    start = _closing_line(text, marker, partial=False)
    return text[:start]


def _closing_line(text: str, marker: str, partial: bool) -> int:
    """Where the line break before a last line holding only ``marker`` starts; the text's length when it
    has none. With ``partial``, also a last line that could still become the marker."""
    for gap in _SPACES.finditer(text):
        rest = text[gap.end():]
        if "\n" in gap.group() and (
            re.fullmatch(re.escape(marker) + r"[\s.]*", rest) or (partial and marker.startswith(rest))
        ):
            return gap.start()
    return len(text)


class MarkerGate:
    """Passes streamed text on. The opening is held back only until the reply (ignoring leading
    whitespace) is either known to start with ``marker``, in which case nothing is passed on, or known
    not to; after that, only a last line that could still be the marker is held."""

    def __init__(self, marker: str, tokens: AnswerTokens) -> None:
        self._marker = marker
        self._tokens = tokens
        self._held = ""
        self._declined: bool | None = None

    def accept(self, text: str) -> None:
        self._held += text
        if self._declined is None:
            opening = self._held.lstrip()
            if len(opening) >= len(self._marker) or not self._marker.startswith(opening):
                self._declined = opening.startswith(self._marker)
        if self._declined is False:
            self._pass_on(_closing_line(self._held, self._marker, partial=True))

    def finish(self) -> None:
        """Called when the reply is complete: passes on what was held if it wasn't the marker after all."""
        if self._declined is None:
            self._declined = self._held.strip().startswith(self._marker)
        if not self._declined:
            self._pass_on(_closing_line(self._held, self._marker, partial=False))

    def _pass_on(self, end: int) -> None:
        ready, self._held = self._held[:end], self._held[end:]
        if ready:
            self._tokens(ready)

    @property
    def declined(self) -> bool:
        return self._declined is True
