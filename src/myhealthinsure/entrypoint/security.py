"""Stateless bearer-token API: /api/v1/** needs a verified member JWT; /health is open. A missing or bad
token is 401; a token that can't be checked because the JWKS is unreachable is 503."""

from __future__ import annotations

import logging
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from myhealthinsure.domain.errors import AuthenticationError, TokenVerificationUnavailableError
from myhealthinsure.domain.models import AuthContext
from myhealthinsure.entrypoint.rest.dto import ErrorResponse
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

MISSING = "Missing bearer token."
INVALID = "Invalid bearer token."
UNAVAILABLE = "Token verification is unavailable; try again shortly."
RETRY_AFTER_SECONDS = "30"


class TokenVerifier(Protocol):
    def verify(self, token: str) -> AuthContext: ...


class MissingBearerTokenError(AuthenticationError):
    """No ``Authorization: Bearer <token>`` header."""


def authenticated_member(request: Request) -> AuthContext:
    """FastAPI dependency: the member a verified bearer token names. Runs before the body is read, so an
    unauthenticated request runs nothing."""
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise MissingBearerTokenError(MISSING)
    verifier: TokenVerifier = request.app.state.verifier
    return verifier.verify(token.strip())


def install(app: FastAPI, verifier: TokenVerifier) -> None:
    """Token verification, and the 401/503 responses for failed authentication."""
    app.state.verifier = verifier

    async def unauthenticated(request: Request, e: Exception) -> JSONResponse:
        detail = MISSING if isinstance(e, MissingBearerTokenError) else INVALID
        return JSONResponse(ErrorResponse(detail=detail).model_dump(), status_code=401,
                            headers={"WWW-Authenticate": "Bearer"})

    async def unavailable(request: Request, e: Exception) -> JSONResponse:
        # Our outage, not the caller's fault: 503 rather than a bad-token 401 or a crash 500.
        log.warning("Token verification unavailable: the JWKS endpoint could not be read",
                    exc_info=e, extra=kv(path=request.url.path))
        return JSONResponse(ErrorResponse(detail=UNAVAILABLE).model_dump(), status_code=503,
                            headers={"Retry-After": RETRY_AFTER_SECONDS})

    app.add_exception_handler(AuthenticationError, unauthenticated)
    app.add_exception_handler(TokenVerificationUnavailableError, unavailable)
