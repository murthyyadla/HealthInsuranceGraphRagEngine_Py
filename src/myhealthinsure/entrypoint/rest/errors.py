"""Translates failures into HTTP responses; with entrypoint/security, the only place that chooses status
codes."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from myhealthinsure.entrypoint.rest.dto import ErrorResponse
from myhealthinsure.log import kv

log = logging.getLogger(__name__)


class InvalidRequestBodyError(Exception):
    """Malformed JSON, a missing body or an unknown field: the body failed validation."""


def install(app: FastAPI) -> None:
    async def invalid_body(request: Request, e: Exception) -> JSONResponse:
        return JSONResponse(ErrorResponse(detail=f"Invalid request body: {e}").model_dump(), status_code=422)

    app.add_exception_handler(InvalidRequestBodyError, invalid_body)

    @app.middleware("http")
    async def unhandled(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Last-resort boundary: logged with the stack trace, then reported to the caller."""
        try:
            return await call_next(request)
        except Exception as e:
            log.error("Unhandled error", exc_info=e, extra=kv(path=request.url.path))
            detail = f"Internal Cognitive Engine Crash: {type(e).__name__} - {e}"
            return JSONResponse(ErrorResponse(detail=detail).model_dump(), status_code=500)
