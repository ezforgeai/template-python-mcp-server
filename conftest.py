"""Shared ASGI test helpers for python-mcp-server tests."""

import json
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock

# auth.py resolves OAUTH_BASE_URL at import time and now fails closed when it is
# unset (issue #4195). conftest is imported before test modules, so set a valid
# default here; tests that exercise the "not configured" branch reload auth with
# the env var removed (see test_auth.py).
os.environ.setdefault("OAUTH_BASE_URL", "https://auth.example.com")


class MockASGISend:
    """Captures ASGI send messages so tests can inspect status/body/headers."""

    def __init__(self) -> None:
        self._messages: list[dict[str, Any]] = []

    async def __call__(self, message: dict[str, Any]) -> None:
        self._messages.append(message)

    @property
    def status_code(self) -> int:
        for msg in self._messages:
            if msg["type"] == "http.response.start":
                return int(msg["status"])
        raise AssertionError("No http.response.start message captured")

    @property
    def response_body(self) -> dict[str, Any]:
        for msg in self._messages:
            if msg["type"] == "http.response.body":
                return json.loads(msg["body"])  # type: ignore[no-any-return]
        raise AssertionError("No http.response.body message captured")

    def get_header(self, name: str) -> str | None:
        for msg in self._messages:
            if msg["type"] == "http.response.start":
                for raw_key, raw_value in msg.get("headers", []):
                    if raw_key.decode().lower() == name.lower():
                        return raw_value.decode()
        return None


def make_request(
    headers: dict[str, str] | None = None,
) -> tuple[MagicMock, MockASGISend]:
    """Return a mock Starlette Request and an ASGI send capture object."""
    if headers is None:
        headers = {}
    send = MockASGISend()
    request = MagicMock()
    request.headers = headers
    request.scope = {"type": "http"}
    request.receive = AsyncMock()
    request._send = send
    request.url.scheme = "https"
    return request, send
