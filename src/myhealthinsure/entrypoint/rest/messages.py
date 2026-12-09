"""What the member is shown instead of an answer, in the chat like any reply."""

from __future__ import annotations

from collections.abc import Sequence

from myhealthinsure.domain.errors import PlanYearNotFoundError
from myhealthinsure.domain.models import MemberPrompt, MemberPromptKind
from myhealthinsure.entrypoint.rest.dto import ChatPrompt

EMPTY_QUERY_NOTICE = "⚠️ Error: The request payload was empty."


def prompt(member_prompt: MemberPrompt) -> ChatPrompt:
    """A question to the member, shown in the chat like the notices."""
    procedures = _either(member_prompt.procedures)
    if member_prompt.kind is MemberPromptKind.CONFIRM_RECORD_CONDITION:
        return ChatPrompt(
            final_response=(
                f"🩺 Your health record shows {' and '.join(member_prompt.conditions)}. "
                f"Is your question about the {procedures} for this condition? "
                "Reply yes to use it, or name the condition you mean."
            ),
            conversation_id=member_prompt.conversation_id,
            awaiting="condition_approval",
        )
    example = f", for example: {_either(member_prompt.conditions)}." if member_prompt.conditions else "."
    return ChatPrompt(
        final_response=(
            f"🩺 Which condition is the {procedures} for? Coverage depends on it. "
            f"Reply with the condition{example}"
        ),
        conversation_id=member_prompt.conversation_id,
        awaiting="condition",
    )


def _either(names: Sequence[str]) -> str:
    """ "A", "A or B", "A, B or C"."""
    *rest, last = names or ("",)
    return f"{', '.join(rest)} or {last}" if rest else last


def plan_year_not_found_notice(e: PlanYearNotFoundError) -> str:
    years = " and ".join(str(year) for year in e.years)
    does_not_exist = f"Plan year {years} doesn't exist" if len(e.years) == 1 else f"Plan years {years} don't exist"
    return (
        f"📅 {does_not_exist}: your plan's latest plan year is {e.latest_plan_year}. "
        f"Ask about {e.latest_plan_year} or an earlier year."
    )
