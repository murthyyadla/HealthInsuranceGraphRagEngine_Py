"""Every error the domain and services raise on purpose."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from myhealthinsure.domain.models import MemberPrompt


class DomainError(Exception):
    """Base class for every error the domain and services raise on purpose."""


class AuthenticationError(DomainError):
    """The caller's credentials are missing, invalid, expired, or lack required claims."""


class TokenVerificationUnavailableError(DomainError):
    """A token can't be verified because the issuer's keys (JWKS) can't be fetched: our outage."""


class EmptyQuestionError(DomainError):
    """The member asked nothing."""


class GraphUnavailableError(DomainError):
    """The coverage graph could not answer: unreachable, timed out, or the query was rejected."""


class HandbookUnavailableError(DomainError):
    """The handbook (vector) index could not be read."""


class MemberRecordUnavailableError(DomainError):
    """The member's health record could not be read (unreachable, timed out, or ambiguous)."""


class MemberInputNeededError(DomainError):
    """The flow paused to ask the member something; it resumes when they reply in the conversation."""

    def __init__(self, prompt: MemberPrompt) -> None:
        super().__init__(f"Member input needed: {prompt.kind.name}")
        self.prompt = prompt


class PlanYearNotFoundError(DomainError):
    """The question asks about plan years after the plan's latest one: those plan years don't exist."""

    def __init__(self, years: Sequence[int], latest_plan_year: int) -> None:
        super().__init__(f"Plan years {list(years)} are after the latest plan year {latest_plan_year}")
        self.years: tuple[int, ...] = tuple(years)
        self.latest_plan_year = latest_plan_year
