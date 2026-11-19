"""
ezForge MCP Server — Python template

Implements the Model Context Protocol (MCP) over Streamable HTTP (`POST /mcp`,
stateless: one fresh transport per request, no session store) using the
official `mcp` 2.x package. Exposes two sample tools:
  - echo: returns whatever you send it
  - add:  adds two numbers and returns the result

To add your own tools, add a `types.Tool` entry in handle_list_tools() and a
branch in handle_call_tool(). In mcp 2.x the low-level `Server` takes its
handlers as `on_*` constructor arguments (the `@server.list_tools()` /
`@server.call_tool()` decorators were removed).

Docs: https://modelcontextprotocol.io/docs
"""

import asyncio
import contextvars
import logging
import os
from contextlib import asynccontextmanager

import mcp.types as types
import uvicorn
from auth import get_protected_resource_metadata, get_server_url, require_oauth
from fly_replay import FlyReplayMiddleware
from mcp.server import Server, ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

logger = logging.getLogger(__name__)

PORT = int(os.environ.get("PORT", "8080"))

# Per-request scope store — set in handle_mcp() after OAuth validation; read by
# the call-tool handler. The session manager runs stateless (a fresh server task
# per request, spawned from the request's own context), so the value the handler
# sees is always the scopes of the request being served — never another
# caller's. Do not switch the manager to stateful mode without moving this to
# per-request data (ctx.request): a stateful session's server task would keep
# the *first* request's context.
# None = no enforcement (legacy / unauthenticated path); list = enforce.
_session_scopes: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_session_scopes", default=None
)

TOOL_REQUIRED_SCOPE: dict[str, str] = {
    "echo": "mcp:read",
    "add": "mcp:read",
}

# ── Tool definitions ──────────────────────────────────────────────────────────


async def handle_list_tools(
    _ctx: ServerRequestContext, _params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name="echo",
                description="Echoes back whatever message you provide.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "The message to echo back.",
                        },
                    },
                    "required": ["message"],
                },
            ),
            types.Tool(
                name="add",
                description="Adds two numbers together.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "a": {"type": "number", "description": "First number."},
                        "b": {"type": "number", "description": "Second number."},
                    },
                    "required": ["a", "b"],
                },
            ),
        ]
    )


# ── Tool handlers ─────────────────────────────────────────────────────────────


def _text_result(text: str, *, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], is_error=is_error
    )


async def handle_call_tool(
    _ctx: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    name = params.name
    # mcp 2.x passes arguments=None when the client sends none.
    arguments = params.arguments or {}

    scopes = _session_scopes.get()
    required = TOOL_REQUIRED_SCOPE.get(name)
    if scopes is not None and required is not None and required not in scopes:
        raise MCPError(
            types.INVALID_REQUEST, f"Insufficient scope: {required} required"
        )

    if name == "echo":
        return _text_result(str(arguments.get("message", "")))

    if name == "add":
        a = float(arguments.get("a", 0))
        b = float(arguments.get("b", 0))
        result = a + b
        # Return integer string when result is a whole number
        text = str(int(result)) if result == int(result) else str(result)
        return _text_result(text)

    # mcp 2.x no longer converts handler exceptions into tool errors (a bare
    # exception would surface as a JSON-RPC error), so report it explicitly.
    return _text_result(f"Unknown tool: {name}", is_error=True)


# ── MCP Server setup ──────────────────────────────────────────────────────────

server = Server(
    "my-mcp-server",
    version="1.0.0",
    on_list_tools=handle_list_tools,
    on_call_tool=handle_call_tool,
)

# ── Streamable HTTP transport ─────────────────────────────────────────────────
#
# A StreamableHTTPSessionManager can only be run once, so a fresh one is built
# per ASGI lifespan (see _lifespan) and published here for handle_mcp().
_session_manager: StreamableHTTPSessionManager | None = None

# ── Active-request gauge (issue #4949) ────────────────────────────────────────
#
# The JS/TS MCP server templates track live sessions in an explicit transports
# Map, so a periodic gauge log (added for issue #4949 — the ramp-window 503
# burst was traced to that map's size climbing toward its capacity cap during a
# connection burst) can report the live count directly from the map. This
# template is stateless (no session store, no eviction, no cap — see
# handle_mcp below), so a lightweight counter of in-flight /mcp requests is
# tracked here for gauge-log parity only; it does not add an eviction or
# capacity-cap mechanism.
_active_session_count = 0

SESSION_GAUGE_INTERVAL_SECONDS = 30


def log_session_gauge() -> None:
    """Logs the current in-flight /mcp request count (issue #4949)."""
    logger.info("[MCP /mcp] active-session gauge: %d", _active_session_count)


async def _session_gauge_loop() -> None:
    while True:
        await asyncio.sleep(SESSION_GAUGE_INTERVAL_SECONDS)
        log_session_gauge()


# Strong reference to the perpetual gauge-loop task, so the event loop does
# not garbage-collect it — asyncio only holds a *weak* reference to a task
# once its creator drops the return value of asyncio.create_task(), per the
# asyncio docs. See auth.py's _background_revalidations for the same hazard
# on a (there, finite-lived) set of background tasks.
_session_gauge_task: asyncio.Task[None] | None = None


async def _start_session_gauge_loop() -> None:
    global _session_gauge_task
    _session_gauge_task = asyncio.create_task(_session_gauge_loop())


async def handle_mcp(request: Request) -> None:
    # Wrap send to inject anti-buffering headers before Fly's edge proxy sees the
    # response-start event; without them, error responses (401, 503) and
    # event-stream responses are buffered and the client sees zero bytes.
    _orig_send = request._send

    async def _send(message):
        if message.get("type") == "http.response.start":
            headers = [
                (k, v)
                for k, v in message.get("headers", [])
                if k.lower() not in (b"cache-control", b"x-accel-buffering")
            ]
            headers += [
                (b"cache-control", b"no-cache"),
                (b"x-accel-buffering", b"no"),
            ]
            message = {**message, "headers": headers}
        await _orig_send(message)

    request._send = _send

    auth = await require_oauth(request)
    if auth is None:
        return

    manager = _session_manager
    if manager is None:
        # Only reachable if a request races startup/shutdown: fail closed.
        response = JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "MCP transport not running",
            },
            status_code=503,
        )
        await response(request.scope, request.receive, request._send)
        return

    token = _session_scopes.set(auth.get("scopes", []))
    global _active_session_count
    _active_session_count += 1
    try:
        await manager.handle_request(request.scope, request.receive, request._send)
    finally:
        _active_session_count -= 1
        _session_scopes.reset(token)


class _McpEndpoint:
    """Raw ASGI endpoint for /mcp.

    handle_mcp() writes its own response (including 401s from require_oauth), so
    it must not be wrapped by Starlette's function-endpoint adapter, which would
    try to send a second response from the handler's return value.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await handle_mcp(Request(scope, receive, send))


async def healthz(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


async def protected_resource_metadata(request: Request) -> JSONResponse:
    metadata = get_protected_resource_metadata(get_server_url(request))
    if metadata is None:
        return JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "Authentication service not configured",
            },
            status_code=503,
        )
    return JSONResponse(metadata)


@asynccontextmanager
async def _lifespan(_app: Starlette):
    # `on_startup=[...]` is no longer accepted by Starlette's constructor
    # (removed in favor of the `lifespan` async context manager) — this is
    # the replacement wiring for _start_session_gauge_loop, invoked via the
    # ASGI lifespan protocol exactly as on_startup hooks used to be.
    #
    # stateless=True: every POST /mcp gets a fresh transport and server task, so
    # there is no session store to scale or evict, and any machine can serve any
    # request (matches the Node templates' stateless /mcp).
    global _session_manager
    await _start_session_gauge_loop()
    manager = StreamableHTTPSessionManager(app=server, stateless=True)
    async with manager.run():
        _session_manager = manager
        try:
            yield
        finally:
            _session_manager = None


starlette_app = Starlette(
    routes=[
        Route("/healthz", healthz),
        Route("/.well-known/oauth-protected-resource", protected_resource_metadata),
        Route("/mcp", _McpEndpoint()),
    ],
    lifespan=_lifespan,
)

# fly-replay: route misrouted requests to the correct machine in the shared Fly app.
starlette_app.add_middleware(FlyReplayMiddleware)

if __name__ == "__main__":
    # uvicorn's default LOGGING_CONFIG only sets levels/handlers for the
    # uvicorn/uvicorn.error/uvicorn.access loggers — it does not touch the
    # root logger, whose default level is WARNING. Without this, every
    # logger.info(...) call in this module (including log_session_gauge())
    # is silently dropped and never reaches Fly logs.
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(starlette_app, host="0.0.0.0", port=PORT)
