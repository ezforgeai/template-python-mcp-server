"""Unit tests for server.py — tool handlers, scope enforcement, /mcp anti-buffering.

Two layers:
  * handler/unit tests call ``handle_call_tool`` / ``handle_mcp`` directly;
  * real-path tests (``TestRealMcpEndpoint``) drive the real ``starlette_app``
    over HTTP through the real mcp 2.x ``Server`` and
    ``StreamableHTTPSessionManager`` — only ``require_oauth`` (the out-of-process
    token introspection) is stubbed.
"""

import asyncio
import json
import logging
from typing import Any, cast
from unittest.mock import patch

import mcp.types as types
import pytest
import server as server_module
from conftest import make_request
from mcp.server import ServerRequestContext
from mcp.shared.exceptions import MCPError
from server import (
    _session_scopes,
    handle_call_tool,
    handle_list_tools,
    handle_mcp,
    protected_resource_metadata,
)
from starlette.testclient import TestClient

# The handlers ignore ctx; the real one is built by the SDK per request.
_NO_CTX = cast(ServerRequestContext, None)


async def _fake_auth_error(req: Any) -> None:
    await req._send({"type": "http.response.start", "status": 401, "headers": []})
    await req._send({"type": "http.response.body", "body": b"{}", "more_body": False})
    return None


async def _fake_auth_ok(_req: Any) -> dict[str, Any]:
    return {"scopes": ["mcp:read"]}


def _call(name: str, arguments: dict[str, Any] | None) -> types.CallToolRequestParams:
    return types.CallToolRequestParams(name=name, arguments=arguments)


class _FakeSessionManager:
    """Stands in for StreamableHTTPSessionManager at its ASGI edge."""

    def __init__(self, exc: BaseException | None = None) -> None:
        self.exc = exc
        self.count_during: list[int] = []
        self.scopes_during: list[list[str] | None] = []

    async def handle_request(self, scope: Any, receive: Any, send: Any) -> None:
        self.count_during.append(server_module._active_session_count)
        self.scopes_during.append(_session_scopes.get())
        if self.exc is not None:
            raise self.exc


# ── handle_mcp anti-buffering headers ────────────────────────────────────────


class TestHandleMcpAntiBufferingHeaders:
    async def test_sets_cache_control_no_cache_before_processing(self) -> None:
        request, send = make_request()
        with patch("server.require_oauth", _fake_auth_error):
            await handle_mcp(request)
        assert send.get_header("cache-control") == "no-cache"

    async def test_sets_x_accel_buffering_no_before_processing(self) -> None:
        request, send = make_request()
        with patch("server.require_oauth", _fake_auth_error):
            await handle_mcp(request)
        assert send.get_header("x-accel-buffering") == "no"

    async def test_deduplicates_existing_headers(self) -> None:
        request, send = make_request()

        async def _fake_auth_with_headers(req) -> None:  # type: ignore[no-untyped-def]
            await req._send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"cache-control", b"max-age=0"),
                        (b"x-accel-buffering", b"yes"),
                    ],
                }
            )
            await req._send(
                {"type": "http.response.body", "body": b"{}", "more_body": False}
            )

        with patch("server.require_oauth", _fake_auth_with_headers):
            await handle_mcp(request)
        start = next(m for m in send._messages if m["type"] == "http.response.start")
        cc_vals = [v for k, v in start["headers"] if k.lower() == b"cache-control"]
        assert cc_vals == [b"no-cache"]
        xab_vals = [v for k, v in start["headers"] if k.lower() == b"x-accel-buffering"]
        assert xab_vals == [b"no"]


# ── Tool handlers + scope enforcement ────────────────────────────────────────


class TestListTools:
    async def test_lists_echo_and_add_with_object_input_schemas(self) -> None:
        result = await handle_list_tools(_NO_CTX, None)
        assert [t.name for t in result.tools] == ["echo", "add"]
        assert all(t.input_schema["type"] == "object" for t in result.tools)


class TestCallToolHandlers:
    async def test_echo_returns_message(self) -> None:
        result = await handle_call_tool(_NO_CTX, _call("echo", {"message": "hi"}))
        assert result.content[0].text == "hi"  # type: ignore[union-attr]
        assert not result.is_error

    async def test_add_returns_integer_string_for_whole_result(self) -> None:
        result = await handle_call_tool(_NO_CTX, _call("add", {"a": 1, "b": 2}))
        assert result.content[0].text == "3"  # type: ignore[union-attr]

    async def test_add_returns_decimal_string_for_fractional_result(self) -> None:
        result = await handle_call_tool(_NO_CTX, _call("add", {"a": 0.5, "b": 1}))
        assert result.content[0].text == "1.5"  # type: ignore[union-attr]

    async def test_missing_arguments_default_instead_of_crashing(self) -> None:
        # mcp 2.x hands the handler arguments=None when the client sends none.
        result = await handle_call_tool(_NO_CTX, _call("echo", None))
        assert result.content[0].text == ""  # type: ignore[union-attr]

    async def test_unknown_tool_is_reported_as_a_tool_error(self) -> None:
        result = await handle_call_tool(_NO_CTX, _call("nope", {}))
        assert result.is_error is True
        assert "Unknown tool: nope" in result.content[0].text  # type: ignore[union-attr]


class TestCallToolScopeEnforcement:
    async def test_denied_with_empty_scopes(self) -> None:
        tok = _session_scopes.set([])
        try:
            with pytest.raises(MCPError, match="Insufficient scope: mcp:read"):
                await handle_call_tool(_NO_CTX, _call("echo", {"message": "hi"}))
        finally:
            _session_scopes.reset(tok)

    async def test_allowed_with_correct_scope(self) -> None:
        tok = _session_scopes.set(["mcp:read"])
        try:
            result = await handle_call_tool(_NO_CTX, _call("echo", {"message": "hi"}))
            assert result.content[0].text == "hi"  # type: ignore[union-attr]
        finally:
            _session_scopes.reset(tok)

    async def test_skips_enforcement_when_scopes_none(self) -> None:
        tok = _session_scopes.set(None)
        try:
            result = await handle_call_tool(_NO_CTX, _call("echo", {"message": "hi"}))
            assert result.content[0].text == "hi"  # type: ignore[union-attr]
        finally:
            _session_scopes.reset(tok)


# ── protected_resource_metadata fail-closed path (issue #4195) ───────────────


class TestProtectedResourceMetadata:
    async def test_returns_503_when_oauth_base_url_not_configured(self) -> None:
        request, _send = make_request()
        with patch("server.get_protected_resource_metadata", return_value=None):
            response = await protected_resource_metadata(request)
        assert response.status_code == 503

    async def test_returns_200_with_metadata_when_configured(self) -> None:
        request, _send = make_request()
        metadata = {"resource": "https://test.mcp.ezforge.ai"}
        with patch("server.get_protected_resource_metadata", return_value=metadata):
            response = await protected_resource_metadata(request)
        assert response.status_code == 200


# ── Active-request gauge (issue #4949) ────────────────────────────────────────
#
# This template is stateless (no session store/capacity gate like the JS/TS
# templates), so a lightweight _active_session_count counter of in-flight /mcp
# requests was added for gauge-log parity only. These tests verify the counter
# tracks the handle_mcp() lifecycle (increment on entry, decrement once the
# request ends — cleanly or via exception), that the per-request scopes are in
# place while the transport runs and reset after, and that log_session_gauge()
# reports the count.


class TestActiveSessionGauge:
    def setup_method(self) -> None:
        server_module._active_session_count = 0
        self._orig_manager = server_module._session_manager

    def teardown_method(self) -> None:
        server_module._active_session_count = 0
        server_module._session_manager = self._orig_manager

    async def test_increments_and_decrements_around_a_clean_request(self) -> None:
        request, _send = make_request()
        manager = _FakeSessionManager()
        server_module._session_manager = cast(Any, manager)

        with patch("server.require_oauth", _fake_auth_ok):
            await handle_mcp(request)

        assert manager.count_during == [1]
        assert manager.scopes_during == [["mcp:read"]]
        assert server_module._active_session_count == 0
        assert _session_scopes.get() is None

    async def test_decrements_even_when_the_transport_raises(self) -> None:
        request, _send = make_request()
        server_module._session_manager = cast(
            Any, _FakeSessionManager(RuntimeError("transport failed"))
        )

        with (
            patch("server.require_oauth", _fake_auth_ok),
            pytest.raises(RuntimeError, match="transport failed"),
        ):
            await handle_mcp(request)

        assert server_module._active_session_count == 0
        assert _session_scopes.get() is None

    async def test_does_not_increment_when_auth_fails(self) -> None:
        request, _send = make_request()
        manager = _FakeSessionManager()
        server_module._session_manager = cast(Any, manager)

        with patch("server.require_oauth", _fake_auth_error):
            await handle_mcp(request)

        assert manager.count_during == []
        assert server_module._active_session_count == 0

    async def test_returns_503_when_transport_is_not_running(self) -> None:
        request, send = make_request()
        server_module._session_manager = None

        with patch("server.require_oauth", _fake_auth_ok):
            await handle_mcp(request)

        assert send.status_code == 503
        assert send.response_body["error"] == "service_unavailable"
        assert server_module._active_session_count == 0

    def test_log_session_gauge_reports_the_current_count(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        server_module._active_session_count = 3
        caplog.set_level(logging.INFO, logger="server")
        server_module.log_session_gauge()
        assert "active-session gauge" in caplog.text
        assert "3" in caplog.text


class TestStartSessionGaugeLoop:
    """asyncio only holds a *weak* reference to a task once its creator drops
    the return value of asyncio.create_task() — without a strong module-level
    reference, the gauge-loop task can be garbage-collected at any time,
    silently stopping the gauge log forever. _start_session_gauge_loop() must
    keep a strong reference in _session_gauge_task, mirroring auth.py's
    _background_revalidations pattern."""

    def setup_method(self) -> None:
        server_module._session_gauge_task = None

    def teardown_method(self) -> None:
        task = server_module._session_gauge_task
        if task is not None and not task.done():
            task.cancel()
        server_module._session_gauge_task = None

    async def test_keeps_a_strong_reference_to_the_created_task(self) -> None:
        await server_module._start_session_gauge_loop()
        assert server_module._session_gauge_task is not None
        assert isinstance(server_module._session_gauge_task, asyncio.Task)
        assert not server_module._session_gauge_task.done()

    def test_starlette_lifespan_wiring_invokes_it_via_the_asgi_lifespan(
        self,
    ) -> None:
        """starlette_app registers _start_session_gauge_loop via a lifespan=
        async context manager (Starlette's constructor no longer accepts the
        older on_startup=[...] kwarg); this is the only test that actually
        exercises that wiring end-to-end (TestStartSessionGaugeLoop's other
        test calls the coroutine directly). Entering TestClient as a context
        manager drives the ASGI lifespan protocol, which invokes the lifespan
        startup phase the same way a real deployment's startup does."""
        with TestClient(server_module.starlette_app):
            assert server_module._session_gauge_task is not None
            assert isinstance(server_module._session_gauge_task, asyncio.Task)
            assert not server_module._session_gauge_task.done()
            assert server_module._session_manager is not None
        assert server_module._session_manager is None


# ── Real-path: HTTP → starlette_app → mcp 2.x Server (no self-mock) ──────────

_MCP_HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
}


def _rpc(client: TestClient, method: str, params: dict[str, Any]) -> dict[str, Any]:
    """POST one JSON-RPC request to /mcp; return the decoded JSON-RPC response.

    The transport answers either ``application/json`` or an SSE-framed
    ``text/event-stream``; accept both.
    """
    response = client.post(
        "/mcp",
        headers=_MCP_HEADERS,
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
    )
    assert response.status_code == 200, response.text
    if response.headers["content-type"].startswith("application/json"):
        return cast(dict[str, Any], response.json())
    data_lines = [
        line.removeprefix("data:").strip()
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert data_lines, response.text
    return cast(dict[str, Any], json.loads(data_lines[-1]))


def _auth_with_scopes(scopes: list[str]) -> Any:
    async def _auth(_req: Any) -> dict[str, Any]:
        return {"scopes": scopes}

    return _auth


class TestRealMcpEndpoint:
    def test_unauthenticated_request_is_rejected_with_401(self) -> None:
        with TestClient(server_module.starlette_app) as client:
            response = client.post("/mcp", headers=_MCP_HEADERS, json={})
        assert response.status_code == 401
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["x-accel-buffering"] == "no"

    def test_tools_list_over_the_real_transport(self) -> None:
        with (
            patch("server.require_oauth", _auth_with_scopes(["mcp:read"])),
            TestClient(server_module.starlette_app) as client,
        ):
            body = _rpc(client, "tools/list", {})
        names = [t["name"] for t in body["result"]["tools"]]
        assert names == ["echo", "add"]

    def test_tools_call_echo_over_the_real_transport(self) -> None:
        with (
            patch("server.require_oauth", _auth_with_scopes(["mcp:read"])),
            TestClient(server_module.starlette_app) as client,
        ):
            body = _rpc(
                client, "tools/call", {"name": "echo", "arguments": {"message": "hi"}}
            )
        assert body["result"]["content"][0]["text"] == "hi"

    def test_tools_call_add_over_the_real_transport(self) -> None:
        with (
            patch("server.require_oauth", _auth_with_scopes(["mcp:read"])),
            TestClient(server_module.starlette_app) as client,
        ):
            body = _rpc(
                client, "tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}}
            )
        assert body["result"]["content"][0]["text"] == "5"

    def test_tools_call_without_required_scope_is_a_jsonrpc_error(self) -> None:
        with (
            patch("server.require_oauth", _auth_with_scopes([])),
            TestClient(server_module.starlette_app) as client,
        ):
            body = _rpc(
                client, "tools/call", {"name": "echo", "arguments": {"message": "hi"}}
            )
        assert "result" not in body
        assert "Insufficient scope: mcp:read" in body["error"]["message"]

    def test_scopes_do_not_leak_between_requests(self) -> None:
        """A denied caller after an allowed caller must still be denied: the
        stateless transport evaluates each request under its own scopes."""
        with TestClient(server_module.starlette_app) as client:
            with patch("server.require_oauth", _auth_with_scopes(["mcp:read"])):
                ok = _rpc(
                    client,
                    "tools/call",
                    {"name": "echo", "arguments": {"message": "hi"}},
                )
            with patch("server.require_oauth", _auth_with_scopes([])):
                denied = _rpc(
                    client,
                    "tools/call",
                    {"name": "echo", "arguments": {"message": "hi"}},
                )
        assert ok["result"]["content"][0]["text"] == "hi"
        assert "error" in denied

    def test_lifespan_builds_the_real_manager_in_stateless_mode(self) -> None:
        """The lifespan must construct the SDK's real session manager with
        ``stateless=True``. The spy wraps (does not replace) the real class, so
        the rest of the suite still drives the real transport."""
        real_manager_cls = server_module.StreamableHTTPSessionManager
        built_kwargs: list[dict[str, Any]] = []

        def _spy(*args: Any, **kwargs: Any) -> Any:
            built_kwargs.append(kwargs)
            return real_manager_cls(*args, **kwargs)

        with (
            patch("server.StreamableHTTPSessionManager", _spy),
            TestClient(server_module.starlette_app),
        ):
            pass

        assert len(built_kwargs) == 1
        assert built_kwargs[0]["stateless"] is True
        assert built_kwargs[0]["app"] is server_module.server

    def test_requests_are_served_without_initialize_or_session_id(self) -> None:
        """Stateless transport: no handshake and no session state are needed, so
        independent requests (as if hitting different machines) all succeed. A
        stateful transport would reject the first call for lacking a session."""
        with (
            patch("server.require_oauth", _auth_with_scopes(["mcp:read"])),
            TestClient(server_module.starlette_app) as client,
        ):
            first = _rpc(client, "tools/list", {})
            second = _rpc(
                client, "tools/call", {"name": "add", "arguments": {"a": 1, "b": 1}}
            )
        assert [t["name"] for t in first["result"]["tools"]] == ["echo", "add"]
        assert second["result"]["content"][0]["text"] == "2"

    def test_removed_sse_routes_are_not_served(self) -> None:
        with TestClient(server_module.starlette_app) as client:
            assert client.get("/sse").status_code == 404
            assert client.post("/messages/").status_code == 404
