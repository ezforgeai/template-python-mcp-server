"""Unit tests for fly_replay.py — platform-lookup subdomain routing middleware.

Mirrors the coverage in base/src/__tests__/fly-replay.test.ts, adapted to pytest
and pytest-asyncio.

These tests drive the real fly_replay code and real httpx request building;
only the HTTP transport is stubbed (httpx.MockTransport), per the repo's
no-self-mock rule. The timeout test goes through a real loopback socket.
"""

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Generator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import fly_replay
import httpx
import pytest
from starlette.responses import Response

PLATFORM_URL = "https://platform.example.com"
ROUTING_TOKEN = "routing-token-secret-value"


# ── Helpers ───────────────────────────────────────────────────────────────────


def make_request(
    host: str,
    path: str = "/sse",
    fly_replay_src: str | None = None,
    cache_status: str | None = None,
) -> MagicMock:
    req = MagicMock()
    headers = {"host": host}
    if fly_replay_src is not None:
        headers["fly-replay-src"] = fly_replay_src
    if cache_status is not None:
        headers["fly-replay-cache-status"] = cache_status
    req.headers = headers
    req.url.path = path
    return req


def make_middleware() -> fly_replay.FlyReplayMiddleware:
    return fly_replay.FlyReplayMiddleware(app=MagicMock())


def stub_platform(handler: Any) -> Any:
    """Patch httpx.AsyncClient so every client fly_replay builds is a real
    client whose transport is `handler` — nothing else about httpx is faked.
    """
    real_client = httpx.AsyncClient

    def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    return patch("fly_replay.httpx.AsyncClient", factory)


def json_handler(requests: list[httpx.Request], machine_id: str = "machine-xyz") -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"machineId": machine_id})

    return handler


def status_handler(requests: list[httpx.Request], status: int) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status)

    return handler


def set_platform_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "abc123.mcp.ezforge.ai")
    monkeypatch.setattr(fly_replay, "MCP_DOMAIN", "mcp.ezforge.ai")
    monkeypatch.setattr(fly_replay, "EZFORGE_ROUTING_TOKEN", ROUTING_TOKEN)
    monkeypatch.setattr(fly_replay, "OAUTH_BASE_URL", PLATFORM_URL)


async def dispatch_host(
    host: str, fly_replay_src: str | None = None, path: str = "/sse"
) -> tuple[Response, AsyncMock]:
    call_next = AsyncMock(return_value=Response(status_code=200))
    result = await make_middleware().dispatch(
        make_request(host, path=path, fly_replay_src=fly_replay_src), call_next
    )
    return result, call_next


async def let_loop_run() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


def queried_subdomains(requests: list[httpx.Request]) -> list[str]:
    return sorted(r.url.params["subdomain"] for r in requests)


@contextlib.asynccontextmanager
async def _stalling_server() -> AsyncIterator[str]:
    """A loopback TCP server that accepts a connection and never responds.

    Used to exercise httpx's *real* read-timeout enforcement end to end —
    httpx.MockTransport bypasses that enforcement entirely (it just awaits
    the handler directly, ignoring the client's configured timeout), so it
    cannot be used to prove the timeout actually fires. This stays local
    (127.0.0.1) — no outbound network call.
    """

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        with contextlib.suppress(Exception):
            await reader.read(65536)
        await asyncio.sleep(10)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()[:2]
    serve_task = asyncio.create_task(server.serve_forever())
    try:
        yield f"http://{host}:{port}"
    finally:
        serve_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serve_task
        server.close()
        await server.wait_closed()


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_module_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    # Pin the credential regardless of the ambient environment; tests that need
    # a configured machine call set_platform_env().
    monkeypatch.setattr(fly_replay, "EZFORGE_ROUTING_TOKEN", "")
    fly_replay._resolve_cache.clear()
    fly_replay._subdomain_in_flight.clear()
    fly_replay._background_refreshes.clear()
    yield
    fly_replay._resolve_cache.clear()
    fly_replay._subdomain_in_flight.clear()
    fly_replay._background_refreshes.clear()


# ── SERVER_SUBDOMAIN not set ──────────────────────────────────────────────────


class TestServerSubdomainNotSet:
    async def test_calls_next_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "")
        call_next = AsyncMock(return_value=Response(status_code=200))

        await make_middleware().dispatch(
            make_request("anything.mcp.ezforge.ai"), call_next
        )

        call_next.assert_awaited_once()


# ── Host matches SERVER_SUBDOMAIN ─────────────────────────────────────────────


class TestHostMatchesServerSubdomain:
    async def test_calls_next_when_host_matches_exactly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "abc123.mcp.ezforge.ai")
        call_next = AsyncMock(return_value=Response(status_code=200))

        await make_middleware().dispatch(
            make_request("abc123.mcp.ezforge.ai"), call_next
        )

        call_next.assert_awaited_once()

    async def test_calls_next_when_host_has_port_suffix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "abc123.mcp.ezforge.ai")
        call_next = AsyncMock(return_value=Response(status_code=200))

        await make_middleware().dispatch(
            make_request("abc123.mcp.ezforge.ai:8080"), call_next
        )

        call_next.assert_awaited_once()


# ── fly-replay-cache-status logging on the replay target ─────────────────────


class TestCacheStatusLogging:
    """The replay target logs the inbound `fly-replay-cache-status` value so
    `flyctl logs` can show a cache hit. These drive the real middleware.
    """

    OWN_HOST = "abc123.mcp.ezforge.ai"

    @staticmethod
    def _cache_status_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
        return [
            r.getMessage() for r in caplog.records if "cache-status" in r.getMessage()
        ]

    async def test_header_present_logs_exactly_one_line_value_only(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", self.OWN_HOST)
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(
            self.OWN_HOST, path="/secret/path?token=abc", cache_status="hit"
        )

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(request, call_next)

        lines = self._cache_status_lines(caplog)
        assert lines == [f"cache-status=hit for {self.OWN_HOST}"]
        assert "secret" not in caplog.text
        assert "token" not in caplog.text
        call_next.assert_awaited_once()

    async def test_header_absent_logs_no_cache_status_line(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", self.OWN_HOST)
        call_next = AsyncMock(return_value=Response(status_code=200))

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(make_request(self.OWN_HOST), call_next)

        assert self._cache_status_lines(caplog) == []
        call_next.assert_awaited_once()

    async def test_oversized_value_is_truncated(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", self.OWN_HOST)
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(self.OWN_HOST, cache_status="x" * 5000)

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(request, call_next)

        assert self._cache_status_lines(caplog) == [
            f"cache-status={'x' * 32} for {self.OWN_HOST}"
        ]
        assert "x" * 33 not in caplog.text

    async def test_empty_header_logs_no_cache_status_line(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", self.OWN_HOST)
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(self.OWN_HOST, cache_status="")

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(request, call_next)

        assert request.headers["fly-replay-cache-status"] == ""
        assert self._cache_status_lines(caplog) == []
        call_next.assert_awaited_once()

    async def test_non_printable_characters_are_replaced(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", self.OWN_HOST)
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(
            self.OWN_HOST, cache_status="hit\r\ncache-status=forged\x00é"
        )

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(request, call_next)

        assert self._cache_status_lines(caplog) == [
            f"cache-status=hit??cache-status=forged?? for {self.OWN_HOST}"
        ]
        assert "\r" not in caplog.text
        assert "\n" not in caplog.text.rstrip("\n")

    async def test_oversized_hostname_is_capped(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_platform_env(monkeypatch)
        long_host = f"{'h' * 1000}.example.com"
        requests: list[httpx.Request] = []
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(long_host, cache_status="hit")

        with (
            caplog.at_level("INFO", logger="fly-replay"),
            stub_platform(json_handler(requests)),
        ):
            await make_middleware().dispatch(request, call_next)

        expected = f"cache-status=hit for {'h' * 253}"
        assert self._cache_status_lines(caplog) == [expected]
        assert requests == []

    async def test_logs_before_the_health_shortcut_for_another_subdomain(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request(
            "other.mcp.ezforge.ai", path="/health", cache_status="hit"
        )

        with (
            caplog.at_level("INFO", logger="fly-replay"),
            stub_platform(json_handler(requests)),
        ):
            await make_middleware().dispatch(request, call_next)

        expected = "cache-status=hit for other.mcp.ezforge.ai"
        assert self._cache_status_lines(caplog) == [expected]
        assert requests == []
        call_next.assert_awaited_once()

    async def test_logs_before_the_lookup_path_for_another_subdomain(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []
        call_next = AsyncMock(return_value=Response(status_code=200))
        request = make_request("other.mcp.ezforge.ai", cache_status="hit")

        with (
            caplog.at_level("INFO", logger="fly-replay"),
            stub_platform(json_handler(requests)),
        ):
            result = await make_middleware().dispatch(request, call_next)

        assert len(requests) == 1
        assert result.headers["fly-replay"] == "instance=machine-xyz"
        call_next.assert_not_awaited()
        expected = "cache-status=hit for other.mcp.ezforge.ai"
        assert self._cache_status_lines(caplog) == [expected]

    async def test_logs_nothing_when_server_subdomain_is_unset(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "")
        call_next = AsyncMock(return_value=Response(status_code=200))

        with caplog.at_level("INFO", logger="fly-replay"):
            await make_middleware().dispatch(
                make_request(self.OWN_HOST, cache_status="hit"), call_next
            )

        assert self._cache_status_lines(caplog) == []
        call_next.assert_awaited_once()


# ── Host header missing ───────────────────────────────────────────────────────


class TestHostHeaderMissing:
    async def test_calls_next(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(fly_replay, "SERVER_SUBDOMAIN", "abc123.mcp.ezforge.ai")
        req = MagicMock()
        req.headers = {}
        req.url.path = "/sse"
        call_next = AsyncMock(return_value=Response(status_code=200))

        await make_middleware().dispatch(req, call_next)

        call_next.assert_awaited_once()


# ── Health-check passthrough ──────────────────────────────────────────────────


class TestHealthCheckPassthrough:
    @pytest.mark.parametrize("path", ["/health", "/healthz"])
    async def test_health_passes_through_on_host_mismatch_without_a_request(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            result, call_next = await dispatch_host("other.mcp.ezforge.ai", path=path)

        assert requests == []
        call_next.assert_awaited_once()
        assert "fly-replay" not in result.headers


# ── Non-MCP hostname ──────────────────────────────────────────────────────────


class TestNonMcpHostname:
    async def test_calls_next_for_hostname_outside_mcp_domain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            _, call_next = await dispatch_host("somehost.example.com")

        assert requests == []
        call_next.assert_awaited_once()


# ── EZFORGE_ROUTING_TOKEN not set ─────────────────────────────────────────────


class TestMissingRoutingToken:
    """A machine without EZFORGE_ROUTING_TOKEN cannot authenticate to the
    lookup. A broken deployment fails closed (503), never bounces (#4286), and
    issues no request.
    """

    async def test_returns_503_without_a_request_when_routing_token_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        monkeypatch.setattr(fly_replay, "EZFORGE_ROUTING_TOKEN", "")

        with patch("fly_replay.httpx.AsyncClient") as mock_cls:
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")
            mock_cls.assert_not_called()

        call_next.assert_not_awaited()
        assert result.status_code == 503
        assert "fly-replay" not in result.headers
        assert "fly-replay-cache" not in result.headers

    async def test_still_serves_own_host_and_health_probes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        monkeypatch.setattr(fly_replay, "EZFORGE_ROUTING_TOKEN", "")

        _, own = await dispatch_host("abc123.mcp.ezforge.ai")
        _, health = await dispatch_host("other.mcp.ezforge.ai", path="/healthz")

        own.assert_awaited_once()
        health.assert_awaited_once()


# ── Config parsing ────────────────────────────────────────────────────────────


class TestParseLookupTimeoutS:
    def test_defaults_on_missing_or_invalid_input(self) -> None:
        assert fly_replay._parse_lookup_timeout_s(None) == 2.0
        assert fly_replay._parse_lookup_timeout_s("not-a-number") == 2.0
        assert fly_replay._parse_lookup_timeout_s("-100") == 2.0

    def test_rejects_non_finite_values(self) -> None:
        assert fly_replay._parse_lookup_timeout_s("inf") == 2.0
        assert fly_replay._parse_lookup_timeout_s("nan") == 2.0

    def test_converts_milliseconds_to_seconds(self) -> None:
        assert fly_replay._parse_lookup_timeout_s("250") == 0.25
        assert fly_replay._parse_lookup_timeout_s("3000") == 3.0

    def test_honours_custom_default(self) -> None:
        assert fly_replay._parse_lookup_timeout_s(None, 3.0) == 3.0
        assert fly_replay._parse_lookup_timeout_s("bad", 3.0) == 3.0

    def test_lookup_timeout_defaults_to_2_seconds(self) -> None:
        assert fly_replay.LOOKUP_TIMEOUT_S == 2.0


class TestGetCachedMachine:
    def test_returns_fresh_entry_as_not_stale(self) -> None:
        now = time.monotonic()
        fly_replay._resolve_cache["x"] = ("machine-1", now + 30, now + 60)
        assert fly_replay._get_cached_machine("x") == ("machine-1", False)

    def test_returns_stale_entry_as_stale(self) -> None:
        now = time.monotonic()
        fly_replay._resolve_cache["x"] = ("machine-1", now - 1, now + 30)
        assert fly_replay._get_cached_machine("x") == ("machine-1", True)

    def test_hard_expired_entry_is_dropped_and_returns_none(self) -> None:
        now = time.monotonic()
        fly_replay._resolve_cache["x"] = ("machine-1", now - 30, now - 1)
        assert fly_replay._get_cached_machine("x") is None
        assert "x" not in fly_replay._resolve_cache

    def test_missing_entry_returns_none(self) -> None:
        assert fly_replay._get_cached_machine("nope") is None


class TestStaleDefaults:
    def test_stale_ttl_defaults_to_30_seconds(self) -> None:
        assert fly_replay.STALE_TTL_S == 30.0


class TestParseMaxBounces:
    def test_defaults_on_missing_or_invalid_input(self) -> None:
        assert fly_replay._parse_max_bounces(None) == 3
        assert fly_replay._parse_max_bounces("not-a-number") == 3
        assert fly_replay._parse_max_bounces("-1") == 3

    def test_converts_valid_input(self) -> None:
        assert fly_replay._parse_max_bounces("5") == 5
        assert fly_replay._parse_max_bounces("0") == 0

    def test_max_bounces_defaults_to_3(self) -> None:
        assert fly_replay.MAX_BOUNCES == 3


class TestParseCacheTtlS:
    def test_defaults_on_missing_or_invalid_input(self) -> None:
        assert fly_replay._parse_cache_ttl_s(None) == 60
        assert fly_replay._parse_cache_ttl_s("not-a-number") == 60

    def test_rejects_non_finite_values(self) -> None:
        assert fly_replay._parse_cache_ttl_s("inf") == 60
        assert fly_replay._parse_cache_ttl_s("nan") == 60

    def test_honors_valid_input_at_or_above_the_minimum(self) -> None:
        assert fly_replay._parse_cache_ttl_s("120") == 120
        assert fly_replay._parse_cache_ttl_s("10") == 10

    def test_clamps_and_logs_when_below_the_documented_minimum(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("ERROR", logger="fly-replay"):
            assert fly_replay._parse_cache_ttl_s("5") == 10
        assert "FLY_REPLAY_CACHE_TTL_SECS" in caplog.text

    def test_clamps_a_negative_value_to_the_minimum(self) -> None:
        assert fly_replay._parse_cache_ttl_s("-5") == 10

    def test_cache_ttl_s_defaults_to_60(self) -> None:
        assert fly_replay.CACHE_TTL_S == 60


class TestOauthBaseUrlParsing:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("https://platform.example.com", "https://platform.example.com"),
            ("https://platform.example.com/", "https://platform.example.com"),
            ("HTTPS://platform.example.com/some/path", "https://platform.example.com"),
            ("http://platform.example.com", ""),
            ("https://", ""),
            ("platform.example.com", ""),
            ("", ""),
            (None, ""),
        ],
    )
    def test_oauth_base_url_is_https_only(self, raw: str | None, expected: str) -> None:
        assert fly_replay._resolve_oauth_base_url(raw) == expected


# ── Routing lookup ────────────────────────────────────────────────────────────


class TestPlatformLookup:
    async def test_miss_makes_one_request_naming_only_that_subdomain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")

        assert len(requests) == 1
        req = requests[0]
        assert req.method == "GET"
        assert req.url.scheme == "https"
        assert req.url.host == "platform.example.com"
        assert req.url.path == "/api/v1/internal/mcp-routing"
        assert dict(req.url.params) == {"subdomain": "other"}
        assert req.headers["authorization"] == f"Bearer {ROUTING_TOKEN}"
        call_next.assert_not_awaited()
        assert result.status_code == 200
        assert result.headers.get("fly-replay") == "instance=machine-xyz"
        assert result.headers.get("fly-replay-cache") == "other.mcp.ezforge.ai/*"
        assert result.headers.get("fly-replay-cache-ttl-secs") == "60"

    async def test_port_is_stripped_from_the_host_for_lookup_and_cache_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            result, _ = await dispatch_host("other.mcp.ezforge.ai:8080")

        assert dict(requests[0].url.params) == {"subdomain": "other"}
        assert result.headers.get("fly-replay-cache") == "other.mcp.ezforge.ai/*"

    async def test_cache_hit_avoids_second_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            first, _ = await dispatch_host("other.mcp.ezforge.ai")
            second, _ = await dispatch_host("other.mcp.ezforge.ai")

        assert len(requests) == 1
        assert first.headers.get("fly-replay") == "instance=machine-xyz"
        assert second.headers.get("fly-replay") == "instance=machine-xyz"
        # Cache is an optimization, not a guarantee: the second response still
        # carries the full replay headers.
        assert second.headers.get("fly-replay-cache-ttl-secs") == "60"

    async def test_cache_ttl_override_is_advertised_on_the_positive_replay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        monkeypatch.setattr(fly_replay, "CACHE_TTL_S", 120)

        with stub_platform(json_handler([])):
            result, _ = await dispatch_host("other.mcp.ezforge.ai")

        assert result.headers.get("fly-replay-cache-ttl-secs") == "120"

    async def test_host_is_lowercased_for_lookup_and_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            await dispatch_host("Other.mcp.ezforge.ai")

        assert dict(requests[0].url.params) == {"subdomain": "other"}
        assert "other" in fly_replay._resolve_cache

    async def test_404_falls_through_without_cache_headers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(status_handler(requests, 404)):
            result, call_next = await dispatch_host("unknown.mcp.ezforge.ai")

        assert len(requests) == 1
        call_next.assert_awaited_once()
        assert "fly-replay" not in result.headers
        assert "fly-replay-cache" not in result.headers
        assert "fly-replay-cache-ttl-secs" not in result.headers

    async def test_404_drops_a_stale_cached_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        now = time.monotonic()
        fly_replay._resolve_cache["other"] = ("machine-old", now - 1, now + 10)

        with stub_platform(status_handler([], 404)):
            assert await fly_replay._resolve_subdomain("other") == "machine-old"
            await fly_replay._subdomain_in_flight["other"]

        assert "other" not in fly_replay._resolve_cache

    @pytest.mark.parametrize("status", [401, 429, 500, 502, 503])
    async def test_error_status_bounces_elsewhere(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        set_platform_env(monkeypatch)

        with stub_platform(status_handler([], status)):
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")

        call_next.assert_not_awaited()
        assert result.status_code == 200
        assert result.headers.get("fly-replay") == "elsewhere=true;state=1"
        # Cache headers must never accompany a bounce (state and cache are
        # mutually exclusive).
        assert "fly-replay-cache" not in result.headers
        assert "fly-replay-cache-ttl-secs" not in result.headers
        assert "other" not in fly_replay._resolve_cache

    async def test_network_error_bounces_elsewhere(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("boom", request=request)

        with stub_platform(handler):
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")

        call_next.assert_not_awaited()
        assert result.headers.get("fly-replay") == "elsewhere=true;state=1"

    @pytest.mark.parametrize(
        "body",
        [
            b"not json",
            b"[]",
            b"{}",
            b'{"machineId": 5}',
            b'{"machineId": ""}',
            b'{"machineId": "abc;state=9"}',
            b'{"machineId": "abc\\r\\nx-injected: 1"}',
        ],
    )
    async def test_malformed_200_body_bounces_and_is_not_cached(
        self, monkeypatch: pytest.MonkeyPatch, body: bytes
    ) -> None:
        set_platform_env(monkeypatch)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body)

        with stub_platform(handler):
            result, _ = await dispatch_host("other.mcp.ezforge.ai")

        assert result.headers.get("fly-replay") == "elsewhere=true;state=1"
        assert "other" not in fly_replay._resolve_cache

    async def test_redirect_is_not_followed_and_bounces(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bearer token must never be replayed to a redirect target."""
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(302, headers={"location": "https://evil.example/x"})

        with stub_platform(handler):
            result, _ = await dispatch_host("other.mcp.ezforge.ai")

        assert [r.url.host for r in requests] == ["platform.example.com"]
        assert result.headers.get("fly-replay") == "elsewhere=true;state=1"

    async def test_returns_503_once_bounce_cap_exceeded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)

        with stub_platform(status_handler([], 503)):
            # This request has already bounced MAX_BOUNCES (3) times.
            result, call_next = await dispatch_host(
                "other.mcp.ezforge.ai", fly_replay_src="state=3"
            )

        call_next.assert_not_awaited()
        assert result.status_code == 503
        assert "fly-replay" not in result.headers
        assert "fly-replay-cache" not in result.headers

    async def test_honors_max_bounces_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        monkeypatch.setattr(fly_replay, "MAX_BOUNCES", 1)

        with stub_platform(status_handler([], 503)):
            result, _ = await dispatch_host(
                "other.mcp.ezforge.ai", fly_replay_src="state=1"
            )

        assert result.status_code == 503

    @pytest.mark.parametrize(
        ("src", "expected"),
        [
            ("state=1", "elsewhere=true;state=2"),
            ("state=2", "elsewhere=true;state=3"),
            ("; state = 2 ;", "elsewhere=true;state=3"),
            ("not-a-state-field", "elsewhere=true;state=1"),
        ],
    )
    async def test_hop_count_is_read_from_fly_replay_src(
        self, monkeypatch: pytest.MonkeyPatch, src: str, expected: str
    ) -> None:
        set_platform_env(monkeypatch)

        with stub_platform(status_handler([], 500)):
            result, _ = await dispatch_host("other.mcp.ezforge.ai", fly_replay_src=src)

        assert result.status_code == 200
        assert result.headers.get("fly-replay") == expected

    @pytest.mark.parametrize("host", ["a.b.mcp.ezforge.ai", "-bad.mcp.ezforge.ai"])
    async def test_host_that_cannot_name_a_server_falls_through_without_a_request(
        self, monkeypatch: pytest.MonkeyPatch, host: str
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            result, call_next = await dispatch_host(host)

        assert requests == []
        call_next.assert_awaited_once()
        assert "fly-replay" not in result.headers

    async def test_missing_base_url_is_a_config_error_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        monkeypatch.setattr(fly_replay, "OAUTH_BASE_URL", "")

        with patch("fly_replay.httpx.AsyncClient") as mock_cls:
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")
            mock_cls.assert_not_called()

        call_next.assert_not_awaited()
        assert result.status_code == 503
        assert "fly-replay" not in result.headers

    async def test_never_logs_the_credential_url_or_body(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        set_platform_env(monkeypatch)

        def leaky_body(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, content=b"leaky-response-body")

        def raising(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

        with caplog.at_level("DEBUG", logger="fly-replay"):
            with stub_platform(leaky_body):
                await dispatch_host("other.mcp.ezforge.ai")
            with stub_platform(raising):
                await dispatch_host("another.mcp.ezforge.ai")

        logged = "\n".join(
            r.getMessage() + (r.exc_text or "")
            for r in caplog.records
            if r.name == "fly-replay"
        )
        assert logged  # something was logged, so the assertions below bite
        assert ROUTING_TOKEN not in logged
        assert "leaky-response-body" not in logged
        assert "/api/v1/internal/mcp-routing" not in logged
        assert "platform.example.com" not in logged

    async def test_timeout_is_enforced_end_to_end_and_bounces(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        # Far under the 2.0s default and far under the server's 10s stall — if
        # the middleware ignored this value, the test would hang/time out
        # rather than observe the bounce promptly.
        monkeypatch.setattr(fly_replay, "LOOKUP_TIMEOUT_S", 0.05)

        async with _stalling_server() as base_url:
            monkeypatch.setattr(fly_replay, "OAUTH_BASE_URL", base_url)
            result, call_next = await dispatch_host("other.mcp.ezforge.ai")

        call_next.assert_not_awaited()
        assert result.headers.get("fly-replay") == "elsewhere=true;state=1"

    async def test_issues_no_request_without_traffic_and_has_no_refresh_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """There is no background refresh: nothing runs until a misrouted
        request arrives, and the lifespan hook that started the old loop is gone.
        """
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests)):
            await let_loop_run()

        assert requests == []
        assert fly_replay._subdomain_in_flight == {}
        assert fly_replay._background_refreshes == set()
        assert not hasattr(fly_replay, "start_background_refresh_loop")


class TestPlatformSingleFlight:
    async def test_concurrent_misses_for_one_subdomain_coalesce(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            await gate.wait()
            return httpx.Response(200, json={"machineId": "machine-xyz"})

        with stub_platform(handler):
            t1 = asyncio.create_task(dispatch_host("other.mcp.ezforge.ai"))
            t2 = asyncio.create_task(dispatch_host("other.mcp.ezforge.ai"))
            await let_loop_run()
            assert len(requests) == 1
            gate.set()
            results = await asyncio.gather(t1, t2)

        assert len(requests) == 1
        for result, _ in results:
            assert result.headers.get("fly-replay") == "instance=machine-xyz"
        assert fly_replay._subdomain_in_flight == {}

    async def test_miss_for_a_different_subdomain_runs_its_own_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        requests: list[httpx.Request] = []
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            await gate.wait()
            sub = request.url.params["subdomain"]
            return httpx.Response(200, json={"machineId": f"machine-{sub}"})

        with stub_platform(handler):
            t1 = asyncio.create_task(dispatch_host("alpha.mcp.ezforge.ai"))
            t2 = asyncio.create_task(dispatch_host("alpha.mcp.ezforge.ai"))
            t3 = asyncio.create_task(dispatch_host("beta.mcp.ezforge.ai"))
            await let_loop_run()
            gate.set()
            (r1, _), (r2, _), (r3, _) = await asyncio.gather(t1, t2, t3)

        assert queried_subdomains(requests) == ["alpha", "beta"]
        assert r1.headers.get("fly-replay") == "instance=machine-alpha"
        assert r2.headers.get("fly-replay") == "instance=machine-alpha"
        assert r3.headers.get("fly-replay") == "instance=machine-beta"

    async def test_cancelling_one_coalesced_caller_does_not_cancel_the_lookup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            await gate.wait()
            return httpx.Response(200, json={"machineId": "machine-xyz"})

        with stub_platform(handler):
            task1 = asyncio.create_task(fly_replay._resolve_subdomain("other"))
            task2 = asyncio.create_task(fly_replay._resolve_subdomain("other"))
            await let_loop_run()

            task1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task1

            gate.set()
            assert await task2 == "machine-xyz"

        assert fly_replay._subdomain_in_flight == {}


class TestPlatformStaleWhileRevalidate:
    def _seed_stale(self, subdomain: str, machine_id: str) -> None:
        now = time.monotonic()
        fly_replay._resolve_cache[subdomain] = (machine_id, now - 1.0, now + 10.0)

    async def test_stale_hit_returns_immediately_and_refreshes_only_that_subdomain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        self._seed_stale("other", "machine-old")
        self._seed_stale("untouched", "machine-untouched")
        requests: list[httpx.Request] = []
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            await gate.wait()
            return httpx.Response(200, json={"machineId": "machine-new"})

        with stub_platform(handler):
            # Resolves without waiting on the (still-hanging) refresh.
            result = await asyncio.wait_for(
                fly_replay._resolve_subdomain("other"), timeout=1.0
            )
            assert result == "machine-old"
            bg_task = fly_replay._subdomain_in_flight["other"]
            await let_loop_run()
            assert len(requests) == 1
            gate.set()
            await bg_task

        assert queried_subdomains(requests) == ["other"]
        assert fly_replay._resolve_cache["other"][0] == "machine-new"
        assert fly_replay._resolve_cache["untouched"][0] == "machine-untouched"

    async def test_concurrent_stale_hits_for_one_subdomain_produce_one_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        self._seed_stale("other", "machine-old")
        requests: list[httpx.Request] = []
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            await gate.wait()
            return httpx.Response(200, json={"machineId": "machine-new"})

        with stub_platform(handler):
            assert await fly_replay._resolve_subdomain("other") == "machine-old"
            assert await fly_replay._resolve_subdomain("other") == "machine-old"
            bg_task = fly_replay._subdomain_in_flight["other"]
            await let_loop_run()
            gate.set()
            await bg_task

        assert len(requests) == 1

    async def test_stale_hits_for_different_subdomains_each_refresh_their_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        self._seed_stale("alpha", "machine-old-a")
        self._seed_stale("beta", "machine-old-b")
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            sub = request.url.params["subdomain"]
            return httpx.Response(200, json={"machineId": f"machine-new-{sub}"})

        with stub_platform(handler):
            await fly_replay._resolve_subdomain("alpha")
            await fly_replay._resolve_subdomain("beta")
            await asyncio.gather(*fly_replay._background_refreshes)

        assert queried_subdomains(requests) == ["alpha", "beta"]
        assert fly_replay._resolve_cache["alpha"][0] == "machine-new-alpha"
        assert fly_replay._resolve_cache["beta"][0] == "machine-new-beta"

    async def test_failed_stale_refresh_keeps_serving_the_stale_entry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        self._seed_stale("other", "machine-old")

        with stub_platform(status_handler([], 503)):
            assert await fly_replay._resolve_subdomain("other") == "machine-old"
            await fly_replay._subdomain_in_flight["other"]

        assert fly_replay._resolve_cache["other"][0] == "machine-old"

    async def test_hard_expired_entry_is_dropped_and_blocks_on_a_cold_lookup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_platform_env(monkeypatch)
        now = time.monotonic()
        fly_replay._resolve_cache["other"] = ("machine-old", now - 30, now - 1)
        requests: list[httpx.Request] = []

        with stub_platform(json_handler(requests, machine_id="machine-new")):
            assert await fly_replay._resolve_subdomain("other") == "machine-new"

        assert len(requests) == 1
