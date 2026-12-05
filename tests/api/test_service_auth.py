"""src/api/service_auth.py: ID tokens from the metadata server, with no network."""

from __future__ import annotations

import base64
import json
import time

import pytest
import requests

from src.api import service_auth as sa


def jwt(exp: float) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).rstrip(b"=")
    return f"h.{body.decode()}.s"


class FakeGet:
    def __init__(self, token: str = "", status: int = 200, error: bool = False):
        self.token, self.status, self.error = token, status, error
        self.calls: list[dict] = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        if self.error:
            raise requests.ConnectionError("no metadata server")
        return type("R", (), {"status_code": self.status, "text": self.token})()


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    sa._cache.clear()
    monkeypatch.delenv(sa.ENV_AUDIENCE, raising=False)
    yield
    sa._cache.clear()


def test_no_audience_sends_no_header_and_asks_nothing(monkeypatch):
    get = FakeGet(jwt(time.time() + 3600))
    monkeypatch.setattr(requests, "get", get)
    assert sa.auth_headers() == {}
    assert get.calls == []


def test_token_for_the_audience_is_fetched_once_and_cached(monkeypatch):
    token = jwt(time.time() + 3600)
    get = FakeGet(token)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setenv(sa.ENV_AUDIENCE, "https://stoa-microsim-x.a.run.app")
    assert sa.auth_headers() == {"Authorization": f"Bearer {token}"}
    assert sa.auth_headers() == {"Authorization": f"Bearer {token}"}
    assert len(get.calls) == 1
    call = get.calls[0]
    assert call["url"] == sa.METADATA_URL
    assert call["headers"] == {"Metadata-Flavor": "Google"}
    assert call["params"]["audience"] == "https://stoa-microsim-x.a.run.app"


def test_a_token_about_to_expire_is_fetched_again(monkeypatch):
    get = FakeGet(jwt(time.time() + 30))  # inside the one-minute margin
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setenv(sa.ENV_AUDIENCE, "https://a")
    sa.auth_headers()
    sa.auth_headers()
    assert len(get.calls) == 2


@pytest.mark.parametrize(
    "get", [FakeGet(error=True), FakeGet("", status=404)], ids=["laptop", "refused"]
)
def test_without_a_metadata_server_the_call_goes_out_bare(monkeypatch, get):
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setenv(sa.ENV_AUDIENCE, "https://a")
    assert sa.auth_headers() == {}


def test_expiry_is_read_from_the_token_or_left_unknown():
    assert sa.token_expiry(jwt(123.0)) == 123.0
    assert sa.token_expiry("not-a-jwt") is None
