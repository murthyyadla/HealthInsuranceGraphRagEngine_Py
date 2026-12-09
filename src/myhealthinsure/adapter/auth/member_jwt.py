"""Verifies member tokens: the signature against the issuer's JWKS, then the claims."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import jwt
from jwt import PyJWKClient, PyJWKClientConnectionError

from myhealthinsure.domain.errors import AuthenticationError, TokenVerificationUnavailableError
from myhealthinsure.domain.models import AuthContext

log = logging.getLogger(__name__)

MEMBER_ID = "member_id"
PLAN_ID = "plan_id"


class MemberJwtVerifier:
    """Signature checked against the issuer's JWKS (keys cached, refreshed on an unknown key id), only
    the configured algorithms accepted (RS256 by default, so a token signed with a shared secret is
    refused). The token must expire, be unexpired (within ``leeway`` seconds), come from the configured
    issuer and audience when set, and carry non-blank ``member_id`` and ``plan_id`` claims.

    ``jwks_timeout`` (seconds) bounds each JWKS fetch.
    """

    def __init__(
        self,
        jwks_url: str,
        algorithms: Sequence[str] = ("RS256",),
        jwks_timeout: float = 5.0,
        issuer: str | None = None,
        audience: str | None = None,
        leeway: float = 30.0,
    ) -> None:
        for name in algorithms:
            if name not in jwt.algorithms.get_default_algorithms():
                raise ValueError(f"Unsupported JWT signature algorithm: {name}")
        self._keys = PyJWKClient(jwks_url, cache_keys=True, timeout=jwks_timeout)
        self._algorithms = list(algorithms)
        self._issuer = issuer or None
        self._audience = audience or None
        self._leeway = leeway

    def verify(self, token: str) -> AuthContext:
        """The member a verified token names.

        Raises AuthenticationError for a token that isn't trustworthy, and
        TokenVerificationUnavailableError when the issuer's keys can't be fetched.
        """
        try:
            key = self._keys.get_signing_key_from_jwt(token)
            claims: dict[str, Any] = jwt.decode(
                token,
                key.key,
                algorithms=self._algorithms,
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": ["exp"], "verify_aud": self._audience is not None},
            )
        except PyJWKClientConnectionError as e:
            raise TokenVerificationUnavailableError(str(e)) from e
        except jwt.PyJWTError as e:
            raise AuthenticationError(f"Invalid bearer token: {type(e).__name__}") from e
        member_id, plan_id = claims.get(MEMBER_ID), claims.get(PLAN_ID)
        if not _non_blank(member_id) or not _non_blank(plan_id):
            raise AuthenticationError("Both member_id and plan_id are required.")
        return AuthContext(str(member_id).strip(), str(plan_id).strip())


def _non_blank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
