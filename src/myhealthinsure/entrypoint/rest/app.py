"""The REST API: thin handlers that parse the request, call the coverage inquiry use case, and map the
result."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from myhealthinsure.adapter.observability.flow_tracer import current_trace_id
from myhealthinsure.domain.errors import EmptyQuestionError, MemberInputNeededError, PlanYearNotFoundError
from myhealthinsure.domain.models import AuthContext, CoverageQuestion
from myhealthinsure.entrypoint import security
from myhealthinsure.entrypoint.rest import errors, messages
from myhealthinsure.entrypoint.rest.dto import (
    ChatNotice,
    ChatPrompt,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    StreamedText,
)
from myhealthinsure.entrypoint.rest.errors import InvalidRequestBodyError
from myhealthinsure.entrypoint.rest.streaming import BoundedExecutor, Events, ExecutorBusyError
from myhealthinsure.log import kv
from myhealthinsure.service.coverage_inquiry import CoverageInquiryService

log = logging.getLogger(__name__)

TRACE_ID_HEADER = "X-Trace-Id"
STREAM_UNAVAILABLE = "The answer could not be completed; please try again."
STREAM_BUSY = "Too many answers are being written right now; please try again shortly."


async def _raw_body(request: Request) -> bytes:
    return await request.body()


def _parse(body: bytes) -> ChatRequest:
    try:
        return ChatRequest.model_validate_json(body)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in error['loc']) or 'body'}: {error['msg']}" for error in e.errors())
        raise InvalidRequestBodyError(problems) from e


class _TraceIdHeader:
    """Names each response's trace in an X-Trace-Id header, so a reported problem can be found in the
    tracing UI and in the answer audit. Refused requests are named too."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_trace_id(message: Any) -> None:
            if message["type"] == "http.response.start":
                trace_id = current_trace_id()
                if trace_id:
                    message.setdefault("headers", []).append((TRACE_ID_HEADER.lower().encode(), trace_id.encode()))
            await send(message)

        await self.app(scope, receive, send_with_trace_id)


def create_app(
    inquiry: CoverageInquiryService,
    verifier: security.TokenVerifier,
    allowed_origins: Sequence[str] = (),
    stream_executor: BoundedExecutor | None = None,
    on_shutdown: Sequence[Callable[[], None]] = (),
) -> FastAPI:
    executor = stream_executor or BoundedExecutor()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        executor.shutdown()
        for close in on_shutdown:
            try:
                close()
            except Exception:
                log.warning("Shutdown step failed", exc_info=True)

    app = FastAPI(title="myHealthInsure GraphRAG Engine", version="2.0.0", lifespan=lifespan)
    security.install(app, verifier)
    errors.install(app)
    app.add_middleware(_TraceIdHeader)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[TRACE_ID_HEADER],
    )

    @app.get("/health")
    def system_health_check() -> HealthResponse:
        """Cheap liveness check; needs no token."""
        return HealthResponse(status="healthy", engine="LangGraph Active", api_gateway="FastAPI REST API Online")

    @app.post("/api/v1/chat", response_model=None)
    def process_insurance_inquiry(
        member: AuthContext = Depends(security.authenticated_member),
        body: bytes = Depends(_raw_body),
    ) -> ChatResponse | ChatNotice | ChatPrompt:
        """A ChatResponse; a ChatNotice (HTTP 200) for an empty question or one about a plan year that
        doesn't exist; or a ChatPrompt (HTTP 200) when the member is asked something, which their next
        message, sent with its conversation_id, answers. Body: ChatRequest."""
        request = _parse(body)
        try:
            question = CoverageQuestion(request.question_text)
        except EmptyQuestionError:
            return ChatNotice(final_response=messages.EMPTY_QUERY_NOTICE)
        try:
            return ChatResponse.from_answer(inquiry.answer(question, member, request.conversation_id))
        except PlanYearNotFoundError as e:
            return ChatNotice(final_response=messages.plan_year_not_found_notice(e))
        except MemberInputNeededError as e:
            return messages.prompt(e.prompt)

    @app.post("/api/v1/chat/stream", response_model=None)
    async def stream_insurance_inquiry(
        member: AuthContext = Depends(security.authenticated_member),
        body: bytes = Depends(_raw_body),
    ) -> StreamingResponse:
        """The same question as POST /api/v1/chat, answered as Server-Sent Events, each with a JSON body:
        ``token`` {"text"} pieces of the answer; then ``answer`` (the /chat body), or ``notice``
        {"final_response"} (an empty question, or a plan year that doesn't exist), or ``prompt``
        {"final_response", "conversation_id", "awaiting"}, or ``error`` {"detail"}.

        Only the answer that is returned is streamed: a graph answer that turns out not to apply sends
        nothing before the handbook answers. If the caller disconnects, the rest is dropped quietly."""
        request = _parse(body)
        events = Events(asyncio.get_running_loop())
        try:
            question = CoverageQuestion(request.question_text)
        except EmptyQuestionError:
            events.finish("notice", ChatNotice(final_response=messages.EMPTY_QUERY_NOTICE))
            return _event_stream(events)

        def answer() -> None:
            try:
                result = inquiry.answer(question, member, request.conversation_id,
                                        lambda text: events.send("token", StreamedText(text=text)))
                events.finish("answer", ChatResponse.from_answer(result))
            except PlanYearNotFoundError as e:
                events.finish("notice", ChatNotice(final_response=messages.plan_year_not_found_notice(e)))
            except MemberInputNeededError as e:
                events.finish("prompt", messages.prompt(e.prompt))
            except Exception:
                log.error("Streamed answer failed", exc_info=True, extra=kv(member_id=member.member_id))
                events.finish("error", ErrorResponse(detail=STREAM_UNAVAILABLE))
            if events.gone:
                log.info("Streamed answer: client disconnected", extra=kv(member_id=member.member_id))

        try:
            executor.submit(answer)
        except ExecutorBusyError:
            log.warning("Streamed answer refused: executor busy", extra=kv(member_id=member.member_id))
            events.finish("error", ErrorResponse(detail=STREAM_BUSY))
        return _event_stream(events)

    return app


def _event_stream(events: Events) -> StreamingResponse:
    return StreamingResponse(events.stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
