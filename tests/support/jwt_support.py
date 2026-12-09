"""Real RS256 tokens, and a local JWKS endpoint that publishes the issuer's public key."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

ISSUER = "https://idp.example.test/"
AUDIENCE = "myhealthinsure-api"
KEY_ID = "issuer-key"
ISSUER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
"""Another key published under the same key id: its signatures must fail."""


def claims(**changes: Any) -> dict[str, Any]:
    now = int(time.time())
    result: dict[str, Any] = {
        "sub": "user-1", "member_id": "M-1001", "plan_id": "PPO-GOLD", "iss": ISSUER, "aud": AUDIENCE,
        "iat": now, "exp": now + 300,
    }
    result.update(changes)
    return {key: value for key, value in result.items() if value is not None}


def sign(token_claims: dict[str, Any], key: rsa.RSAPrivateKey = ISSUER_KEY) -> str:
    return jwt.encode(token_claims, key, algorithm="RS256", headers={"kid": KEY_ID})


def sign_hs256(token_claims: dict[str, Any]) -> str:
    """A token signed with a shared secret (HS256): must never be accepted."""
    return jwt.encode(token_claims, "a-shared-secret-that-is-at-least-32-bytes!", algorithm="HS256",
                      headers={"kid": KEY_ID})


class JwksServer:
    """Serves {"keys": [issuer public key]} at http://127.0.0.1:{port}/jwks.json."""

    def __init__(self) -> None:
        jwk = json.loads(RSAAlgorithm.to_jwk(ISSUER_KEY.public_key()))
        jwk.update({"kid": KEY_ID, "alg": "RS256", "use": "sig"})
        body = json.dumps({"keys": [jwk]}).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/jwks.json"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
