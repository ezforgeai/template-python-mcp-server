"""Unit tests for auth.py — OAuth 2.1 Bearer token validation.

Mirrors the coverage in base/src/__tests__/auth.test.ts, adapted to pytest
and httpx.AsyncClient mocking.
"""

import asyncio
import importlib
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import auth
import pytest
from conftest import make_request


def _make_httpx_response(
    valid: bool = True,
    scopes: list[str] | None = None,
    is_success: bool = True,
    extra: dict[str, Any] | None = None,
    include_iss: bool = True,
) -> MagicMock:
    """Fake introspection response.

    ``auth`` rejects a valid-token result whose ``iss`` is absent, so the
    fixture reports the platform issuer by default; pass ``include_iss=False``
    to omit it, or ``extra={"iss": ...}`` to override it.
    """
    resp = MagicMock()
    resp.is_success = is_success
    resp.status_code = 200 if is_success else 500
    body: dict[str, Any] = {"valid": valid}
    if include_iss:
        body["iss"] = "https://auth.example.com"
    if scopes is not None:
        body["scopes"] = scopes
    if extra:
        body.update(extra)
    resp.json.return_value = body
    return resp


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def set_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OAUTH_INTROSPECTION_TOKEN", "test-service-token")
    monkeypatch.setenv("EZFORGE_MCP_PUBLIC_URL", "https://test.mcp.ezforge.ai")


@pytest.fixture(autouse=True)
def reset_introspection_cache() -> Any:
    """Every test starts with an empty introspection cache (issue #4799).

    The cache is module-global state shared across all tests in this file;
    without this reset, a cache entry populated by one test's successful
    introspection could leak into another test that reuses the same bearer
    token string and expects a fresh fetch.
    """
    auth.reset_introspection_cache_for_tests()
    yield
    auth.reset_introspection_cache_for_tests()


@pytest.fixture()
def mock_httpx_client() -> Any:
    """Patch httpx.AsyncClient used inside auth.require_oauth."""
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(
        return_value=_make_httpx_response(valid=True, scopes=["mcp:read", "mcp:write"])
    )
    with patch("auth.httpx.AsyncClient") as mock_cls:
        mock_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cls.return_value.__aexit__ = AsyncMock(return_value=False)
        yield mock_client


# ── require_oauth ─────────────────────────────────────────────────────────────


class TestRequireOAuth:
    async def test_returns_none_and_401_when_authorization_absent(
        self, mock_httpx_client: Any
    ) -> None:
        request, send = make_request()

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 401
        assert send.response_body["error"] == "unauthorized"
        # WWW-Authenticate must be present but must not include error= when no token sent
        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        assert "error=" not in www_auth

    async def test_returns_none_and_401_invalid_token_when_header_malformed(
        self, mock_httpx_client: Any
    ) -> None:
        request, send = make_request({"authorization": "NotBearer abc123"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 401
        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        assert 'error="invalid_token"' in www_auth

    async def test_returns_none_and_503_when_introspection_token_absent(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        monkeypatch.delenv("OAUTH_INTROSPECTION_TOKEN")
        request, send = make_request({"authorization": "Bearer sometoken"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 503
        mock_httpx_client.post.assert_not_called()

    async def test_returns_none_and_503_when_oauth_base_url_not_configured(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        # Reload auth with OAUTH_BASE_URL unset so the fail-closed branch is exercised
        # (issue #4195). Restore the module afterwards so later tests are unaffected.
        monkeypatch.delenv("OAUTH_BASE_URL", raising=False)
        importlib.reload(auth)
        try:
            assert auth.OAUTH_BASE_URL == ""
            request, send = make_request({"authorization": "Bearer sometoken"})

            result = await auth.require_oauth(request)

            assert result is None
            assert send.status_code == 503
            mock_httpx_client.post.assert_not_called()
        finally:
            monkeypatch.setenv("OAUTH_BASE_URL", "https://auth.example.com")
            importlib.reload(auth)

    async def test_returns_none_and_503_when_oauth_base_url_is_bare_scheme(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        # OAUTH_BASE_URL="https://" parses with a valid https scheme but an
        # empty netloc (urlparse("https://").netloc == ""). Without the
        # `and _parsed.netloc` guard (auth.py:31) this produced a
        # truthy-but-broken OAUTH_BASE_URL of "https://" instead of failing
        # closed to "" like the unset case above.
        monkeypatch.setenv("OAUTH_BASE_URL", "https://")
        importlib.reload(auth)
        try:
            assert auth.OAUTH_BASE_URL == ""
            request, send = make_request({"authorization": "Bearer sometoken"})

            result = await auth.require_oauth(request)

            assert result is None
            assert send.status_code == 503
            mock_httpx_client.post.assert_not_called()
        finally:
            monkeypatch.setenv("OAUTH_BASE_URL", "https://auth.example.com")
            importlib.reload(auth)

    async def test_accepts_uppercase_https_scheme(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        # Scheme comparison must be case-insensitive, matching base/src/auth.ts's
        # `new URL(raw).protocol` behavior (RFC 3986 §3.1 — schemes are case-insensitive).
        monkeypatch.setenv("OAUTH_BASE_URL", "HTTPS://auth.example.com")
        importlib.reload(auth)
        try:
            assert auth.OAUTH_BASE_URL == "https://auth.example.com"
            request, send = make_request({"authorization": "Bearer sometoken"})

            result = await auth.require_oauth(request)

            assert result == {"scopes": ["mcp:read", "mcp:write"]}
            assert not send._messages  # no error response written on success
        finally:
            monkeypatch.setenv("OAUTH_BASE_URL", "https://auth.example.com")
            importlib.reload(auth)

    async def test_returns_none_and_401_invalid_token_when_introspection_returns_false(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=False)
        )
        request, send = make_request({"authorization": "Bearer expired-token"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 401
        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        assert 'error="invalid_token"' in www_auth
        assert send.response_body["error"] == "invalid_token"

    async def test_returns_scopes_when_token_valid(
        self, mock_httpx_client: Any
    ) -> None:
        request, send = make_request({"authorization": "Bearer valid-token"})

        result = await auth.require_oauth(request)

        assert result == {"scopes": ["mcp:read", "mcp:write"]}
        assert not send._messages  # no error response written on success

    # ── Issuer binding (issue #13050, RFC 9207 / RFC 7662 ``iss``) ────────────

    async def test_accepts_token_whose_iss_equals_platform_issuer(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True,
                scopes=["mcp:read"],
                extra={"iss": "https://auth.example.com"},
            )
        )
        request, send = make_request({"authorization": "Bearer iss-ok"})

        result = await auth.require_oauth(request)

        assert result == {"scopes": ["mcp:read"]}
        assert not send._messages

    @pytest.mark.parametrize(
        "iss",
        [
            "https://evil.example.org",  # different host
            "https://auth.example.com/",  # trailing slash — exact match required
            "http://auth.example.com",  # different scheme
            "",  # empty string
            42,  # non-string
            None,  # explicit null
        ],
    )
    async def test_rejects_valid_looking_token_with_mismatched_issuer(
        self, mock_httpx_client: Any, iss: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True, scopes=["mcp:read", "mcp:write"], extra={"iss": iss}
            )
        )
        request, send = make_request({"authorization": "Bearer iss-bad"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 401
        assert send.response_body["error"] == "invalid_token"
        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        assert 'error="invalid_token"' in www_auth

    async def test_issuer_mismatch_is_not_cached(self, mock_httpx_client: Any) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True,
                scopes=["mcp:read"],
                extra={"iss": "https://evil.example.org"},
            )
        )
        request1, _s1 = make_request({"authorization": "Bearer iss-uncached"})
        await auth.require_oauth(request1)
        request2, send2 = make_request({"authorization": "Bearer iss-uncached"})

        result = await auth.require_oauth(request2)

        assert result is None
        assert send2.status_code == 401
        assert mock_httpx_client.post.call_count == 2

    async def test_rejects_result_with_no_iss_and_does_not_cache_it(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True, scopes=["mcp:read", "mcp:write"], include_iss=False
            )
        )
        request, send = make_request({"authorization": "Bearer iss-absent"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 401
        assert send.response_body["error"] == "invalid_token"
        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        assert 'error="invalid_token"' in www_auth

        # Rejected results are not cached: the next request re-introspects.
        request2, send2 = make_request({"authorization": "Bearer iss-absent"})
        assert await auth.require_oauth(request2) is None
        assert send2.status_code == 401
        assert mock_httpx_client.post.call_count == 2

    async def test_returns_empty_scopes_when_introspection_omits_scopes(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, scopes=None)
        )
        request, _send = make_request({"authorization": "Bearer valid-no-scopes"})

        result = await auth.require_oauth(request)

        assert result == {"scopes": []}

    async def test_returns_none_and_503_when_introspection_unreachable(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(side_effect=Exception("network error"))
        request, send = make_request({"authorization": "Bearer sometoken"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 503
        assert send.response_body["error"] == "service_unavailable"

    async def test_returns_none_and_503_when_introspection_returns_non_200(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, is_success=False)
        )
        request, send = make_request({"authorization": "Bearer sometoken"})

        result = await auth.require_oauth(request)

        assert result is None
        assert send.status_code == 503

    async def test_www_authenticate_includes_resource_metadata_url(
        self, mock_httpx_client: Any
    ) -> None:
        request, send = make_request()

        await auth.require_oauth(request)

        www_auth = send.get_header("www-authenticate")
        assert www_auth is not None
        expected = (
            'resource_metadata="https://test.mcp.ezforge.ai'
            '/.well-known/oauth-protected-resource"'
        )
        assert expected in www_auth

    async def test_sends_bearer_token_and_audience_in_introspection_body(
        self, mock_httpx_client: Any
    ) -> None:
        request, _send = make_request({"authorization": "Bearer my-bearer-token"})

        await auth.require_oauth(request)

        mock_httpx_client.post.assert_called_once()
        call_kwargs = mock_httpx_client.post.call_args.kwargs
        body: dict[str, str] = call_kwargs["json"]
        assert body["token"] == "my-bearer-token"
        assert body["audience"] == "https://test.mcp.ezforge.ai"


# ── Introspection result cache (issue #4799) ─────────────────────────────────


class TestIntrospectionCache:
    async def test_second_call_with_same_token_is_a_cache_hit(
        self, mock_httpx_client: Any
    ) -> None:
        request1, _send1 = make_request({"authorization": "Bearer reused-token"})
        request2, _send2 = make_request({"authorization": "Bearer reused-token"})

        result1 = await auth.require_oauth(request1)
        result2 = await auth.require_oauth(request2)

        assert result1 == {"scopes": ["mcp:read", "mcp:write"]}
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}
        mock_httpx_client.post.assert_called_once()

    async def test_different_tokens_are_not_conflated(
        self, mock_httpx_client: Any
    ) -> None:
        request1, _send1 = make_request({"authorization": "Bearer token-a"})
        request2, _send2 = make_request({"authorization": "Bearer token-b"})

        await auth.require_oauth(request1)
        await auth.require_oauth(request2)

        assert mock_httpx_client.post.call_count == 2

    async def test_same_token_different_audience_is_not_a_cache_hit(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        request1, _send1 = make_request({"authorization": "Bearer shared-token"})
        await auth.require_oauth(request1)

        monkeypatch.setenv("EZFORGE_MCP_PUBLIC_URL", "https://other.mcp.ezforge.ai")
        request2, _send2 = make_request({"authorization": "Bearer shared-token"})
        await auth.require_oauth(request2)

        assert mock_httpx_client.post.call_count == 2

    async def test_cache_expires_after_ttl(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _send1 = make_request({"authorization": "Bearer ttl-token"})
        await auth.require_oauth(request1)

        # Still within the TTL window — cache hit, no second fetch.
        fake_clock["now"] += 4.0
        request2, _send2 = make_request({"authorization": "Bearer ttl-token"})
        await auth.require_oauth(request2)
        assert mock_httpx_client.post.call_count == 1

        # Past the fresh TTL but within the stale window — served stale, and a
        # background refresh re-fetches (stale-while-revalidate, issue #4886).
        fake_clock["now"] += 2.0
        request3, _send3 = make_request({"authorization": "Bearer ttl-token"})
        result3 = await auth.require_oauth(request3)
        assert result3 == {"scopes": ["mcp:read", "mcp:write"]}
        await _drain_background_revalidations()
        assert mock_httpx_client.post.call_count == 2

    async def test_invalid_token_result_is_never_cached(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=False)
        )
        request1, _send1 = make_request({"authorization": "Bearer bad-token"})
        request2, _send2 = make_request({"authorization": "Bearer bad-token"})

        await auth.require_oauth(request1)
        await auth.require_oauth(request2)

        assert mock_httpx_client.post.call_count == 2

    async def test_caching_disabled_when_ttl_is_zero(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 0.0)
        request1, _send1 = make_request({"authorization": "Bearer no-cache-token"})
        request2, _send2 = make_request({"authorization": "Bearer no-cache-token"})

        await auth.require_oauth(request1)
        await auth.require_oauth(request2)

        assert mock_httpx_client.post.call_count == 2
        assert auth._introspection_cache == {}

    def test_parse_cache_ttl_ms_defaults_on_missing_or_invalid_input(self) -> None:
        assert auth._parse_cache_ttl_ms(None) == 8000.0
        assert auth._parse_cache_ttl_ms("not-a-number") == 8000.0
        assert auth._parse_cache_ttl_ms("-5") == 8000.0
        assert auth._parse_cache_ttl_ms("0") == 0.0
        assert auth._parse_cache_ttl_ms("2500") == 2500.0

    def test_parse_cache_ttl_ms_rejects_non_finite_values(self) -> None:
        # float("inf") parses without raising, and inf >= 0 is True — without
        # an explicit isfinite() guard this would yield an unbounded TTL that
        # never expires, silently defeating the TTL-bounded revocation
        # guarantee documented at the top of this module.
        assert auth._parse_cache_ttl_ms("inf") == 8000.0
        assert auth._parse_cache_ttl_ms("Infinity") == 8000.0
        assert auth._parse_cache_ttl_ms("-inf") == 8000.0
        assert auth._parse_cache_ttl_ms("nan") == 8000.0

    def test_cache_key_differs_by_token_and_by_audience(self) -> None:
        key_a = auth._cache_key("token1", "https://a.mcp.ezforge.ai")
        key_b = auth._cache_key("token2", "https://a.mcp.ezforge.ai")
        key_c = auth._cache_key("token1", "https://b.mcp.ezforge.ai")

        assert key_a != key_b
        assert key_a != key_c

    def test_cache_evicts_oldest_entry_when_max_size_reached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_MAX_ENTRIES", 2)

        auth._set_cached_scopes("key1", ["a"])
        auth._set_cached_scopes("key2", ["b"])
        auth._set_cached_scopes("key3", ["c"])

        assert len(auth._introspection_cache) == 2
        assert "key1" not in auth._introspection_cache
        assert "key2" in auth._introspection_cache
        assert "key3" in auth._introspection_cache


# ── In-flight introspection request coalescing (issue #4886) ────────────────
#
# Mirrors base/src/__tests__/auth.test.ts's "in-flight introspection
# coalescing" describe block. A shared `pending` asyncio.Future stands in for
# JS's manually-resolved mock Promise: `client.post()` awaits it, so the
# request stays suspended until the test explicitly resolves (or rejects) it,
# giving the test a window to assert on `mock_httpx_client.post.call_count`
# before letting the coalesced fetch complete.


class TestInFlightIntrospectionCoalescing:
    async def test_coalesces_concurrent_requests_for_same_token_and_audience(
        self, mock_httpx_client: Any
    ) -> None:
        pending: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def _delayed_post(*_args: Any, **_kwargs: Any) -> Any:
            return await pending

        mock_httpx_client.post = AsyncMock(side_effect=_delayed_post)
        request1, _send1 = make_request({"authorization": "Bearer concurrent-token"})
        request2, _send2 = make_request({"authorization": "Bearer concurrent-token"})

        task1 = asyncio.ensure_future(auth.require_oauth(request1))
        task2 = asyncio.ensure_future(auth.require_oauth(request2))
        await asyncio.sleep(0.01)

        # Both calls are now waiting on the single in-flight fetch — only one
        # network call has been made even though two requests are pending.
        assert mock_httpx_client.post.call_count == 1

        pending.set_result(_make_httpx_response(valid=True, scopes=["mcp:read"]))
        result1, result2 = await asyncio.gather(task1, task2)

        assert result1 == {"scopes": ["mcp:read"]}
        assert result2 == {"scopes": ["mcp:read"]}
        assert mock_httpx_client.post.call_count == 1

    async def test_counts_a_coalesced_cold_cache_burst_as_a_single_cache_miss(
        self, mock_httpx_client: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Regression test: _cache_misses must reflect real network fetches,
        # not per-request cache-miss checks — N concurrent requests sharing
        # one cold cache key issue exactly one fetch and must log exactly one
        # miss, or the hit-rate log this counter exists to support (issue
        # #4799) misrepresents how many fetches this fix actually saved.
        caplog.set_level(logging.DEBUG, logger="auth")
        pending: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def _delayed_post(*_args: Any, **_kwargs: Any) -> Any:
            return await pending

        mock_httpx_client.post = AsyncMock(side_effect=_delayed_post)
        request1, _send1 = make_request({"authorization": "Bearer miss-count-token"})
        request2, _send2 = make_request({"authorization": "Bearer miss-count-token"})
        request3, _send3 = make_request({"authorization": "Bearer miss-count-token"})

        tasks = [
            asyncio.ensure_future(auth.require_oauth(request1)),
            asyncio.ensure_future(auth.require_oauth(request2)),
            asyncio.ensure_future(auth.require_oauth(request3)),
        ]
        await asyncio.sleep(0.01)

        pending.set_result(_make_httpx_response(valid=True, scopes=["mcp:read"]))
        await asyncio.gather(*tasks)

        assert mock_httpx_client.post.call_count == 1
        # All three coalesced callers resume past the shared fetch and each
        # log their own "fetched fresh" line, but the counter they all read
        # must report exactly one real miss, not one per resumed caller.
        miss_logs = [
            record.getMessage()
            for record in caplog.records
            if "introspection cache miss" in record.getMessage()
        ]
        assert len(miss_logs) == 3
        for line in miss_logs:
            assert "misses=1" in line

    async def test_does_not_coalesce_concurrent_requests_for_different_tokens(
        self, mock_httpx_client: Any
    ) -> None:
        pending_futures: list[asyncio.Future[Any]] = []

        async def _delayed_post(*_args: Any, **_kwargs: Any) -> Any:
            fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
            pending_futures.append(fut)
            return await fut

        mock_httpx_client.post = AsyncMock(side_effect=_delayed_post)

        request1, _send1 = make_request({"authorization": "Bearer token-x"})
        request2, _send2 = make_request({"authorization": "Bearer token-y"})

        task1 = asyncio.ensure_future(auth.require_oauth(request1))
        task2 = asyncio.ensure_future(auth.require_oauth(request2))
        await asyncio.sleep(0.01)

        assert mock_httpx_client.post.call_count == 2

        pending_futures[0].set_result(
            _make_httpx_response(valid=True, scopes=["mcp:read"])
        )
        pending_futures[1].set_result(
            _make_httpx_response(valid=True, scopes=["mcp:write"])
        )
        result1, result2 = await asyncio.gather(task1, task2)

        assert result1 == {"scopes": ["mcp:read"]}
        assert result2 == {"scopes": ["mcp:write"]}

    async def test_does_not_poison_key_after_coalesced_fetch_fails(
        self, mock_httpx_client: Any
    ) -> None:
        mock_httpx_client.post = AsyncMock(side_effect=Exception("network error"))
        request1, send1 = make_request({"authorization": "Bearer retry-token"})

        failed = await auth.require_oauth(request1)
        assert failed is None
        assert send1.status_code == 503
        assert mock_httpx_client.post.call_count == 1

        # The in-flight entry must be cleared on settlement (success or
        # failure) — a call for the same key afterward issues a fresh fetch
        # rather than replaying (or being stuck behind) the failed one.
        mock_httpx_client.post.side_effect = None
        mock_httpx_client.post.return_value = _make_httpx_response(
            valid=True, scopes=["mcp:read"]
        )
        request2, _send2 = make_request({"authorization": "Bearer retry-token"})
        succeeded = await auth.require_oauth(request2)

        assert succeeded == {"scopes": ["mcp:read"]}
        assert mock_httpx_client.post.call_count == 2

    async def test_propagates_a_shared_fetch_failure_to_every_coalesced_caller(
        self, mock_httpx_client: Any
    ) -> None:
        pending: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def _delayed_post(*_args: Any, **_kwargs: Any) -> Any:
            return await pending

        mock_httpx_client.post = AsyncMock(side_effect=_delayed_post)
        request1, send1 = make_request({"authorization": "Bearer shared-failure-token"})
        request2, send2 = make_request({"authorization": "Bearer shared-failure-token"})

        task1 = asyncio.ensure_future(auth.require_oauth(request1))
        task2 = asyncio.ensure_future(auth.require_oauth(request2))
        await asyncio.sleep(0.01)

        assert mock_httpx_client.post.call_count == 1
        pending.set_exception(Exception("network error"))

        result1, result2 = await asyncio.gather(task1, task2)

        assert result1 is None
        assert result2 is None
        assert send1.status_code == 503
        assert send2.status_code == 503

    async def test_cancelling_one_coalesced_caller_does_not_cancel_the_shared_fetch(
        self, mock_httpx_client: Any
    ) -> None:
        # Regression test for the asyncio.shield fix: unlike JS Promises,
        # awaiting a shared asyncio.Task directly registers the awaiter as
        # the task's _fut_waiter, so cancelling one caller's outer task
        # (e.g. a streamable-HTTP client disconnects while its introspection
        # is in flight — server.py) would otherwise cancel the shared
        # _fetch_introspection task too, propagating an unhandled
        # asyncio.CancelledError to every other, unrelated, still-connected
        # caller coalesced on the same fetch. With require_oauth awaiting
        # the shared task through asyncio.shield, only the cancelled
        # caller's own wait is affected — the shared fetch, and every other
        # coalesced caller, must be unaffected.
        pending: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def _delayed_post(*_args: Any, **_kwargs: Any) -> Any:
            return await pending

        mock_httpx_client.post = AsyncMock(side_effect=_delayed_post)
        request1, _send1 = make_request({"authorization": "Bearer cancel-token"})
        request2, _send2 = make_request({"authorization": "Bearer cancel-token"})

        task1 = asyncio.ensure_future(auth.require_oauth(request1))
        task2 = asyncio.ensure_future(auth.require_oauth(request2))
        await asyncio.sleep(0.01)

        assert mock_httpx_client.post.call_count == 1

        task1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task1

        # The shared fetch must still be alive — task1's cancellation must
        # not have propagated into it.
        assert not pending.cancelled()

        pending.set_result(_make_httpx_response(valid=True, scopes=["mcp:read"]))
        result2 = await task2

        assert result2 == {"scopes": ["mcp:read"]}
        assert mock_httpx_client.post.call_count == 1


# ── Stale-while-revalidate (issue #4886) ─────────────────────────────────────
#
# Mirrors base/src/__tests__/auth.test.ts's "stale-while-revalidate" describe
# block. A patched time.monotonic() advances the clock across the fresh-TTL and
# stale-window boundaries.
#
# NOTE: patching time.monotonic freezes the event loop's own clock too, so a
# timer-based asyncio.sleep(delay>0) would never wake. The helpers below drive
# detached background refresh tasks without scheduling a timer: _drain awaits
# them to completion, _yield_loop pumps the loop with bare sleep(0) yields (which
# are special-cased to not schedule a timer) so a deliberately-hung refresh can
# start without the test blocking on it.


async def _drain_background_revalidations() -> None:
    for task in list(auth._background_revalidations):
        await task


async def _yield_loop(n: int = 6) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


class TestStaleWhileRevalidate:
    def test_parse_cache_ttl_ms_honours_custom_default(self) -> None:
        assert auth._parse_cache_ttl_ms(None, 60000.0) == 60000.0
        assert auth._parse_cache_ttl_ms("bad", 60000.0) == 60000.0
        assert auth._parse_cache_ttl_ms("-5", 60000.0) == 60000.0
        assert auth._parse_cache_ttl_ms("1234", 60000.0) == 1234.0

    async def test_serves_stale_and_refreshes_in_background(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer swr-token"})
        result1 = await auth.require_oauth(request1)
        assert result1 == {"scopes": ["mcp:read", "mcp:write"]}
        assert mock_httpx_client.post.call_count == 1

        # Past the fresh TTL (5s) but well within the stale window (default +60s).
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, scopes=["mcp:read"])
        )

        request2, _s2 = make_request({"authorization": "Bearer swr-token"})
        result2 = await auth.require_oauth(request2)
        # Stale hit returns the OLD scopes immediately, without awaiting a fetch.
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}
        assert mock_httpx_client.post.call_count == 0

        # Let the detached background refresh run and overwrite the cache entry.
        await _drain_background_revalidations()
        assert mock_httpx_client.post.call_count == 1

        # The refreshed entry is fresh again — next call returns the NEW scopes.
        request3, _s3 = make_request({"authorization": "Bearer swr-token"})
        result3 = await auth.require_oauth(request3)
        assert result3 == {"scopes": ["mcp:read"]}
        assert mock_httpx_client.post.call_count == 1

    async def test_stale_hit_counts_as_hit_only_and_refresh_as_a_refresh_not_a_miss(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_httpx_client: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Regression test (issue #4906): before this fix, a stale hit
        # incremented _cache_hits AND the resulting background fetch
        # separately incremented _cache_misses, so hits+misses could exceed
        # the number of requests and skew the #4799 cache-hit-rate metric. A
        # stale hit must count only as a hit; its background fetch must be
        # tracked by the distinct _background_refreshes counter instead.
        caplog.set_level(logging.DEBUG, logger="auth")
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer swr-counter-token"})
        await auth.require_oauth(request1)
        assert auth._cache_misses == 1
        assert auth._background_refreshes == 0

        # Past the fresh TTL but within the stale window — a stale hit that
        # schedules a background refresh (as a detached asyncio.Task, which
        # has not yet had a turn on the event loop at this point).
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, scopes=["mcp:read"])
        )
        request2, _s2 = make_request({"authorization": "Bearer swr-counter-token"})
        await auth.require_oauth(request2)

        # The stale hit itself must not be double-counted as a miss: the miss
        # count stays at 1 (from priming the cache above) instead of climbing
        # to 2, both immediately after the stale hit...
        assert auth._cache_misses == 1
        stale_hit_logs = [
            record.getMessage()
            for record in caplog.records
            if "stale hit" in record.getMessage()
        ]
        assert len(stale_hit_logs) == 1
        assert "misses=1" in stale_hit_logs[0]

        # ...and once the scheduled background task actually runs, which
        # increments the distinct refresh counter, never _cache_misses.
        await _drain_background_revalidations()
        assert auth._background_refreshes == 1
        assert auth._cache_misses == 1

    async def test_serves_stale_without_blocking_on_slow_refresh(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer slow-swr-token"})
        await auth.require_oauth(request1)
        assert mock_httpx_client.post.call_count == 1

        fake_clock["now"] += 6.0
        # The refresh hangs on this future — a blocking refetch would deadlock.
        pending: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        async def _hang(*_args: Any, **_kwargs: Any) -> Any:
            return await pending

        mock_httpx_client.post = AsyncMock(side_effect=_hang)

        request2, _s2 = make_request({"authorization": "Bearer slow-swr-token"})
        result2 = await auth.require_oauth(request2)
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}

        await _yield_loop()
        assert mock_httpx_client.post.call_count == 1

        # A second stale request coalesces onto the in-flight refresh — no 2nd fetch.
        request3, _s3 = make_request({"authorization": "Bearer slow-swr-token"})
        result3 = await auth.require_oauth(request3)
        assert result3 == {"scopes": ["mcp:read", "mcp:write"]}
        await _yield_loop()
        assert mock_httpx_client.post.call_count == 1

        # Release the hanging refresh so no pending task leaks into teardown.
        pending.set_result(_make_httpx_response(valid=True, scopes=["mcp:read"]))
        await _drain_background_revalidations()

    async def test_background_refresh_evicts_entry_when_token_now_invalid(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer revoked-swr-token"})
        await auth.require_oauth(request1)
        assert mock_httpx_client.post.call_count == 1

        # Token was revoked upstream: the background refresh returns valid=false.
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=False)
        )

        request2, _s2 = make_request({"authorization": "Bearer revoked-swr-token"})
        result2 = await auth.require_oauth(request2)
        # The stale hit still serves the old scopes for this one request.
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}

        # Background refresh evicts the now-invalid entry.
        await _drain_background_revalidations()

        # Next request is a cold miss and fails closed with 401 — proving eviction.
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=False)
        )
        request3, send3 = make_request({"authorization": "Bearer revoked-swr-token"})
        result3 = await auth.require_oauth(request3)
        assert result3 is None
        assert send3.status_code == 401
        assert mock_httpx_client.post.call_count == 1

    async def test_background_refresh_evicts_entry_when_issuer_mismatched(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer iss-swr-token"})
        await auth.require_oauth(request1)

        # Past the fresh TTL: stale hit; the background refresh reports a foreign issuer.
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True,
                scopes=["mcp:read"],
                extra={"iss": "https://evil.example.org"},
            )
        )
        request2, _s2 = make_request({"authorization": "Bearer iss-swr-token"})
        result2 = await auth.require_oauth(request2)
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}
        await _drain_background_revalidations()

        # Entry evicted: the next request re-introspects and fails closed.
        request3, send3 = make_request({"authorization": "Bearer iss-swr-token"})
        result3 = await auth.require_oauth(request3)
        assert result3 is None
        assert send3.status_code == 401
        assert mock_httpx_client.post.call_count == 2

    async def test_blocks_and_refetches_past_stale_window(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)
        monkeypatch.setattr(auth, "_INTROSPECTION_STALE_TTL_MS", 10000.0)

        request1, _s1 = make_request({"authorization": "Bearer hard-expired-token"})
        await auth.require_oauth(request1)
        assert mock_httpx_client.post.call_count == 1

        # Past stale_until (5s TTL + 10s stale window = 15s): hard-expired, so the
        # entry is dropped and this request blocks on a fresh introspection call.
        fake_clock["now"] += 16.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, scopes=["mcp:execute"])
        )
        request2, _s2 = make_request({"authorization": "Bearer hard-expired-token"})
        result2 = await auth.require_oauth(request2)
        assert result2 == {"scopes": ["mcp:execute"]}
        assert mock_httpx_client.post.call_count == 1

    async def test_background_refresh_failure_keeps_serving_stale_entry(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request(
            {"authorization": "Bearer swr-refresh-failure-token"}
        )
        await auth.require_oauth(request1)
        assert mock_httpx_client.post.call_count == 1

        # Past the fresh TTL: the background refresh rejects outright (network
        # failure), matching the foreground-path rejection pattern used elsewhere
        # in this file (test_returns_none_and_503_when_introspection_unreachable).
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(side_effect=Exception("network error"))

        # Stale hit still serves the old scopes immediately and kicks off the
        # (doomed) background refresh.
        request2, _s2 = make_request(
            {"authorization": "Bearer swr-refresh-failure-token"}
        )
        result2 = await auth.require_oauth(request2)
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}

        # Let the rejected background refresh settle. A failed refresh must
        # never evict the entry — only a valid=false response does that.
        await _drain_background_revalidations()

        # Still within the stale window: served stale again, unaffected by the
        # failed refresh attempt, and with no additional fetch.
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(
                valid=True, scopes=["mcp:read", "mcp:write"]
            )
        )
        request3, _s3 = make_request(
            {"authorization": "Bearer swr-refresh-failure-token"}
        )
        result3 = await auth.require_oauth(request3)
        assert result3 == {"scopes": ["mcp:read", "mcp:write"]}
        # Still stale, so the request itself never awaits a new fetch — only
        # the (again detached) background refresh it triggers does.
        assert mock_httpx_client.post.call_count == 0

        # Drain the second background refresh so no pending task leaks into
        # teardown (mirrors test_serves_stale_without_blocking_on_slow_refresh).
        await _drain_background_revalidations()

    async def test_concurrent_stale_hits_schedule_only_one_background_refresh(
        self, monkeypatch: pytest.MonkeyPatch, mock_httpx_client: Any
    ) -> None:
        """Regression test for the check-then-act race flagged in PR #4905
        review: ``asyncio.create_task`` only *schedules* ``_run()`` — it does
        not execute it synchronously the way calling an async function does
        in JS. Two stale-hit requests for the same cache key, back to back
        with no intervening await, both reach
        ``_revalidate_introspection_in_background`` before the first
        request's ``_run()`` coroutine ever gets a turn to register itself in
        ``_in_flight_introspections``. Without the synchronous
        ``_pending_revalidations`` registration, both would independently
        pass the guard and schedule a redundant background task.
        """
        fake_clock = {"now": 1000.0}
        monkeypatch.setattr(auth.time, "monotonic", lambda: fake_clock["now"])
        monkeypatch.setattr(auth, "_INTROSPECTION_CACHE_TTL_MS", 5000.0)

        request1, _s1 = make_request({"authorization": "Bearer swr-race-token"})
        await auth.require_oauth(request1)
        assert mock_httpx_client.post.call_count == 1

        # Past the fresh TTL: every request below is a stale hit that calls
        # _revalidate_introspection_in_background. Neither await point is hit
        # before the second/third call runs — both requests' foreground path
        # is entirely synchronous up to the stale-hit return (see
        # require_oauth) — so this reproduces the race without needing
        # asyncio.gather.
        fake_clock["now"] += 6.0
        mock_httpx_client.post = AsyncMock(
            return_value=_make_httpx_response(valid=True, scopes=["mcp:read"])
        )

        request2, _s2 = make_request({"authorization": "Bearer swr-race-token"})
        request3, _s3 = make_request({"authorization": "Bearer swr-race-token"})
        result2 = await auth.require_oauth(request2)
        result3 = await auth.require_oauth(request3)
        assert result2 == {"scopes": ["mcp:read", "mcp:write"]}
        assert result3 == {"scopes": ["mcp:read", "mcp:write"]}

        # Exactly one background task was scheduled for this cache key, not
        # two — this is what the fix's _pending_revalidations guard exists to
        # guarantee. _get_or_fetch_introspection's own in-flight dict already
        # de-dupes the actual HTTP fetch even without this fix, so a fetch-
        # count assertion alone would not discriminate the bug from the fix.
        assert len(auth._background_revalidations) == 1

        await _drain_background_revalidations()
        assert mock_httpx_client.post.call_count == 1


# ── get_protected_resource_metadata ──────────────────────────────────────────


class TestGetProtectedResourceMetadata:
    def test_returns_required_rfc9728_fields(self) -> None:
        metadata = auth.get_protected_resource_metadata("https://test.mcp.ezforge.ai")

        assert metadata["resource"] == "https://test.mcp.ezforge.ai"
        assert auth.OAUTH_BASE_URL in metadata["authorization_servers"]
        assert "mcp:read" in metadata["scopes_supported"]
        assert "mcp:write" in metadata["scopes_supported"]
        assert "mcp:execute" in metadata["scopes_supported"]
        assert "offline_access" in metadata["scopes_supported"]
        assert "header" in metadata["bearer_methods_supported"]

    def test_does_not_include_jwks_uri(self) -> None:
        metadata = auth.get_protected_resource_metadata("https://test.mcp.ezforge.ai")

        assert "jwksUri" not in metadata
        assert "jwks_uri" not in metadata

    def test_returns_none_when_oauth_base_url_not_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Reload auth with OAUTH_BASE_URL unset so the fail-closed branch is exercised
        # (issue #4195). Restore the module afterwards so later tests are unaffected.
        monkeypatch.delenv("OAUTH_BASE_URL", raising=False)
        importlib.reload(auth)
        try:
            assert auth.OAUTH_BASE_URL == ""
            assert (
                auth.get_protected_resource_metadata("https://test.mcp.ezforge.ai")
                is None
            )
        finally:
            monkeypatch.setenv("OAUTH_BASE_URL", "https://auth.example.com")
            importlib.reload(auth)


# ── get_server_url ────────────────────────────────────────────────────────────


class TestGetServerUrl:
    def test_returns_env_url_without_trailing_slash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EZFORGE_MCP_PUBLIC_URL", "https://server.mcp.ezforge.ai/")

        assert auth.get_server_url(MagicMock()) == "https://server.mcp.ezforge.ai"

    def test_derives_url_from_host_header_when_env_absent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EZFORGE_MCP_PUBLIC_URL", raising=False)
        request = MagicMock()
        request.headers = {"host": "myserver.mcp.ezforge.ai"}
        request.url.scheme = "https"

        assert auth.get_server_url(request) == "https://myserver.mcp.ezforge.ai"

    def test_prefers_forwarded_proto_over_url_scheme_behind_fly_tls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Fly terminates TLS upstream, so request.url.scheme is "http" (issue #4195).
        monkeypatch.delenv("EZFORGE_MCP_PUBLIC_URL", raising=False)
        request = MagicMock()
        request.headers = {
            "host": "myserver.mcp.ezforge.ai",
            "x-forwarded-proto": "https",
        }
        request.url.scheme = "http"

        assert auth.get_server_url(request) == "https://myserver.mcp.ezforge.ai"

    def test_uses_first_value_of_comma_separated_forwarded_proto(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EZFORGE_MCP_PUBLIC_URL", raising=False)
        request = MagicMock()
        request.headers = {
            "host": "myserver.mcp.ezforge.ai",
            "x-forwarded-proto": "https, http",
        }
        request.url.scheme = "http"

        assert auth.get_server_url(request) == "https://myserver.mcp.ezforge.ai"

    def test_falls_back_to_localhost_scheme_when_host_header_absent_and_no_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EZFORGE_MCP_PUBLIC_URL", raising=False)
        request = MagicMock()
        request.headers = {}
        request.url.scheme = "https"

        result = auth.get_server_url(request)

        assert result.startswith("https://")
