"""Request and response bodies. The JSON field names are the public contract shared with the React UI."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from myhealthinsure.domain.models import CoverageAnswer


class ChatRequest(BaseModel):
    """Body of POST /api/v1/chat. Unknown fields are rejected (HTTP 422), not ignored."""

    model_config = ConfigDict(extra="forbid")

    user_query: str | None = ""
    conversation_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        description="The conversation a reply belongs to, from a prompt; null for a new question. "
        "A conversation id is a UUID the API issued.",
    )

    @property
    def question_text(self) -> str:
        return self.user_query or ""


class ChatResponse(BaseModel):
    member_id: str
    plan_id: str
    user_query: str
    extracted_entities: list[str]
    executed_cypher: str
    routing_path_taken: str
    final_response: str

    @classmethod
    def from_answer(cls, answer: CoverageAnswer) -> ChatResponse:
        return cls(
            member_id=answer.auth.member_id,
            plan_id=answer.auth.plan_id,
            user_query=answer.question,
            extracted_entities=list(answer.extracted_terms),
            executed_cypher=answer.executed_cypher,
            routing_path_taken=answer.routing_path.label,
            final_response=answer.response,
        )


class ChatNotice(BaseModel):
    """Returned with HTTP 200 when there was nothing to answer (kept for the current UI)."""

    final_response: str


class ChatPrompt(BaseModel):
    """Returned with HTTP 200 when the flow paused to ask the member something. Like a notice, the text
    is in final_response; the member's reply, sent with conversation_id, resumes the flow. awaiting is
    "condition_approval" or "condition"."""

    final_response: str
    conversation_id: str
    awaiting: str


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: str
    engine: str
    api_gateway: str


class StreamedText(BaseModel):
    """A piece of a streamed answer: the body of a token event from /api/v1/chat/stream."""

    text: str
