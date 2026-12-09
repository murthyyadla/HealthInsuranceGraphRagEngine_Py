#!/usr/bin/env python3
"""Member tokens for local testing, signed by a local key that the dev-jwks Compose service publishes.

The first run creates an RSA key in .dev-jwt/ (git-ignored): private.pem, and jwks.json with its public
half. Point the API at that JWKS:

  JWT_JWKS_URL=http://dev-jwks:8000/jwks.json      # API in Compose
  JWT_JWKS_URL=http://localhost:8090/jwks.json     # API on the host

Usage (with the project's virtualenv, which has PyJWT and cryptography):
  .venv/bin/python scripts/dev_jwt.py                          # token for M-1001 on PPO-Gold, 8 hours
  .venv/bin/python scripts/dev_jwt.py --member M-2002 --plan PPO-Gold --hours 1
  .venv/bin/python scripts/dev_jwt.py --out evals/.token       # write the token to a file too

For local testing only: anyone holding .dev-jwt/private.pem can sign in as any member.
"""

import argparse
import json
import os
import sys
import time
import uuid

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY_DIR = os.path.join(ROOT, ".dev-jwt")
PRIVATE_KEY = os.path.join(KEY_DIR, "private.pem")
JWKS = os.path.join(KEY_DIR, "jwks.json")


def load_or_create_key():
    """The local signing key and its key id; created, with its JWKS, on first use."""
    if os.path.exists(PRIVATE_KEY) and os.path.exists(JWKS):
        with open(PRIVATE_KEY, "rb") as f:
            key = serialization.load_pem_private_key(f.read(), password=None)
        with open(JWKS) as f:
            return key, json.load(f)["keys"][0]["kid"]
    os.makedirs(KEY_DIR, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    kid = uuid.uuid4().hex
    descriptor = os.open(PRIVATE_KEY, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    with open(JWKS, "w") as f:
        json.dump({"keys": [{**public, "kid": kid, "use": "sig", "alg": "RS256"}]}, f, indent=1)
    print(f"Created a local signing key in {KEY_DIR}", file=sys.stderr)
    return key, kid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--member", default="M-1001", help="member_id claim (default M-1001)")
    parser.add_argument("--plan", default="PPO-Gold", help="plan_id claim (default PPO-Gold)")
    parser.add_argument("--hours", type=float, default=8, help="lifetime in hours (default 8)")
    parser.add_argument("--issuer", default=os.environ.get("JWT_ISSUER", ""), help="iss claim (default $JWT_ISSUER)")
    parser.add_argument("--audience", default=os.environ.get("JWT_AUDIENCE", ""),
                        help="aud claim (default $JWT_AUDIENCE)")
    parser.add_argument("--out", help="also write the token to this file")
    args = parser.parse_args()

    key, kid = load_or_create_key()
    now = int(time.time())
    claims = {"sub": args.member, "member_id": args.member, "plan_id": args.plan,
              "iat": now, "exp": now + int(args.hours * 3600)}
    if args.issuer:
        claims["iss"] = args.issuer
    if args.audience:
        claims["aud"] = args.audience
    token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})
    if args.out:
        with open(args.out, "w") as f:
            f.write(token + "\n")
    print(token)


if __name__ == "__main__":
    main()
