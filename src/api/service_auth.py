"""ID tokens for calling a private Cloud Run service, such as stoa-microsim.

On Cloud Run the metadata server hands out an ID token for the service's own runtime account
and any audience. When STOA_MICROSIM_AUDIENCE is set (ops/gcp/deploy_api.sh sets it to the
microsim service's URL), `auth_headers()` returns an Authorization header carrying such a
token, cached until a minute before it expires. When the variable is unset, or the metadata
server can't be reached (a laptop), it returns no header and the call goes out without one,
which a public service still accepts and a private one refuses with 403.

The caller adds it to its request:

    requests.post(url, json=payload, timeout=t, headers=service_auth.auth_headers())
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time

METADATA_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/identity"
)
ENV_AUDIENCE = "STOA_MICROSIM_AUDIENCE"
# Google's ID tokens last an hour; one whose expiry can't be read is kept 50 minutes.
FALLBACK_TTL_S = 50 * 60
MARGIN_S = 60

log = logging.getLogger("stoa.api.service_auth")
_cache: dict[str, tuple[str, float]] = {}
_lock = threading.Lock()


def token_expiry(token: str) -> float | None:
    """The `exp` claim of a JWT, in epoch seconds, or None if it can't be read."""
    try:
        body = token.split(".")[1]
        body += "=" * (-len(body) % 4)
        return float(json.loads(base64.urlsafe_b64decode(body))["exp"])
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def id_token(audience: str, timeout_s: float = 5.0) -> str | None:
    """An ID token for `audience` from the metadata server, or None when there is none."""
    import requests

    now = time.time()
    with _lock:
        hit = _cache.get(audience)
        if hit and hit[1] > now:
            return hit[0]
    try:
        r = requests.get(
            METADATA_URL,
            params={"audience": audience, "format": "full"},
            headers={"Metadata-Flavor": "Google"},
            timeout=timeout_s,
        )
    except requests.RequestException as e:
        log.warning("no ID token for %s: %s", audience, e)
        return None
    if r.status_code != 200 or not r.text.strip():
        log.warning(
            "no ID token for %s: metadata server answered %s", audience, r.status_code
        )
        return None
    token = r.text.strip()
    expires = token_expiry(token) or now + FALLBACK_TTL_S + MARGIN_S
    with _lock:
        _cache[audience] = (token, expires - MARGIN_S)
    return token


def auth_headers(env: str = ENV_AUDIENCE) -> dict[str, str]:
    """`{"Authorization": "Bearer <token>"}` for the audience in `env`, or `{}`."""
    audience = os.environ.get(env, "").strip()
    if not audience:
        return {}
    token = id_token(audience)
    return {"Authorization": f"Bearer {token}"} if token else {}
