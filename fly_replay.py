"""
fly-replay middleware — routes misrouted requests to the correct Fly machine.

In the shared ezforge-mcp Fly app, many machines (one per tenant MCP server)
share the same Fly app name. Fly's HTTP load balancer round-robins inbound
requests across all running machines. When a request for
abc123.mcp.ezforge.ai lands on the wrong machine, this middleware detects
the Host-header mismatch, looks up the correct machine ID, and responds with a
`fly-replay` header so the Fly proxy can forward the request to the right
machine.

Lookup (issue #12036, parent #12027, decision record #12028): on a cache miss,
ask the platform for ONE subdomain at
`${OAUTH_BASE_URL}/api/v1/internal/mcp-routing?subdomain=<base>` with
`Authorization: Bearer <EZFORGE_ROUTING_TOKEN>`. No Fly credential is needed
on the machine. 200 `{"machineId": ...}` resolves the subdomain, 404 means no
machine claims it (falls through), anything else is a transient failure
(_FETCH_ERROR). If EZFORGE_ROUTING_TOKEN is unset, or OAUTH_BASE_URL is
missing or non-HTTPS, the result is _CONFIG_ERROR (503) and no request is
issued.

Reference: https://fly.io/docs/networking/dynamic-request-routing/#the-fly-replay-response-header

Environment variables:
  SERVER_SUBDOMAIN  — This machine's full subdomain (e.g. "abc123.mcp.ezforge.ai"),
                      set by the lifecycle module at provision time.
  MCP_DOMAIN        — Domain suffix for MCP servers (default: "mcp.ezforge.ai").
  EZFORGE_ROUTING_TOKEN — Per-machine credential for the platform routing
                      lookup (#12033). Required: when unset the lookup is a
                      _CONFIG_ERROR. Never logged.
  OAUTH_BASE_URL    — Platform base URL, already injected on every machine and
                      shared with auth.py. Must be HTTPS (the credential is a
                      bearer token); anything else is treated as unset.
  FLY_REPLAY_LOOKUP_TIMEOUT_MS — Lookup timeout in milliseconds (default:
                      2000). See "Lookup timeout" below.
  FLY_REPLAY_STALE_TTL_MS — How much longer, past CACHE_TTL_S, a cached
                      machine ID may still be served *stale* while a
                      background refresh runs (stale-while-revalidate).
                      Milliseconds (default: 30000).
  FLY_REPLAY_MAX_BOUNCES — Maximum number of `fly-replay: elsewhere=true`
                      hops a single client request may accumulate before
                      this middleware gives up and returns 503 instead of
                      bouncing again (default: 3). See "Fail-open bounce on
                      transient failure" below.
  FLY_REPLAY_CACHE_TTL_SECS — TTL, in seconds, advertised to the Fly proxy
                      via `fly-replay-cache-ttl-secs` on the positive
                      (`instance=`) replay branch only (default: 60).
                      Values below Fly's documented 10 s minimum are
                      clamped to 10 and logged once as a configuration
                      error rather than silently accepted. See "Replay
                      caching" below.

Cache and convergence window:
  Resolved machine IDs are fresh for CACHE_TTL_S (60 s by default,
  FLY_REPLAY_CACHE_TTL_SECS), then servable *stale*
  for a further FLY_REPLAY_STALE_TTL_MS (30 s default) while a background
  refresh runs, then hard-expire. If a machine is replaced mid-cache-window,
  requests will replay to the old instance ID until the entry is refreshed
  with the replacement. An entry is refreshed only when it is requested after
  CACHE_TTL_S (there is no background refresh loop), so the window is up to
  CACHE_TTL_S for a hot subdomain; the documented worst case — if the
  platform is unreachable for an extended period — is CACHE_TTL_S +
  FLY_REPLAY_STALE_TTL_MS (90 s by default) before a subdomain falls back to
  a blocking cold lookup. This is acceptable for the MCP routing use case.

No background refresh:
  A lookup is per subdomain and only on demand, so lookups scale with
  distinct misrouted subdomains rather than with time. No task runs.

Single-flight:
  Concurrent lookups for the same uncached subdomain are coalesced into one
  request, keyed per subdomain (_subdomain_in_flight): a miss for a different
  subdomain runs its own request. A stale hit refreshes just its own subdomain
  in the background through the same slot.

Lookup timeout:
  Bounded by LOOKUP_TIMEOUT_S, default 2.0 s, override in milliseconds via
  FLY_REPLAY_LOOKUP_TIMEOUT_MS. Basis: a 750 ms in-datacenter budget (the
  removed Machines API lookup's) plus an allowance for a fresh TLS handshake
  and a cross-region round trip to the platform. This is an Assumption: platform latency from an MCP machine is
  Unknown and unmeasured. A timeout only costs a capped bounce, so a value
  that is too tight degrades routing rather than correctness. Revisit with
  measured p99 once the endpoint carries traffic.
  A lookup that has not returned within the budget raises
  httpx.TimeoutException, which is treated the same as any other lookup
  failure — _FETCH_ERROR — rather than waiting further (PERF-R04 step 1/5,
  issue #6662).

Fail-open bounce on transient failure (PERF-R04 step 3/5, issue #6664,
Member-approved with binding conditions):
  The lookup can fail for two structurally different reasons, and this
  middleware treats them differently:
    - _CONFIG_ERROR — EZFORGE_ROUTING_TOKEN is unset, or OAUTH_BASE_URL is
      missing or not HTTPS. This machine cannot authenticate to the lookup;
      that is a broken deployment, not a transient blip, and must stay loud.
      Responds 503 (see #4286).
    - _FETCH_ERROR — the lookup timed out, hit a network error, or the
      platform returned an error (including 401 and 429). This is transient. Instead of 503, the middleware responds
      `fly-replay: elsewhere=true`, which tells the Fly proxy to re-balance
      the request to a different machine, excluding this one
      (https://fly.io/docs/networking/dynamic-request-routing/). The
      bounced request carries an incrementing hop count in the `state`
      field, read back from the `fly-replay-src` header Fly sets on the
      replayed request. Once the hop count exceeds FLY_REPLAY_MAX_BOUNCES
      (default 3), the middleware gives up and returns 503 instead of
      bouncing again — an uncapped bounce loop under a persistent lookup
      outage would otherwise walk machines indefinitely. A distinct log
      line is emitted on every bounce and on every cap trip, so the bounce
      rate is observable from logs without a new metric — see issue #4082,
      whose measured ~25% proxy-edge timeout rate for cross-subdomain
      replay motivates keeping this rate visible and capped rather than
      assumed safe.
  The None outcome (lookup succeeded; no machine currently claims this
  subdomain: a platform 404, or a subdomain that is not a valid DNS label and
  so cannot belong to any server) is unaffected by any of the above — it still falls
  through to call_next() so route handlers 404 naturally. Bouncing a
  genuinely nonexistent subdomain would walk every machine in the app for
  no reason.

Replay caching (PERF-R04 step 4/5, issue #6665):
  Fly's proxy can remember a replay decision and apply it to subsequent
  requests for the same host, so they never reach a wrong machine at all
  (https://fly.io/docs/networking/dynamic-request-routing/#replay-caching).
  This middleware requests that caching by adding `fly-replay-cache:
  <hostname>/*` and `fly-replay-cache-ttl-secs: <CACHE_TTL_S>` — but only
  alongside the positive `instance=` replay, never alongside
  `elsewhere=true`, the 503 branches, or the call_next() fallthrough. Per
  the docs, caching is "an optimization, not a guarantee" — Fly may consult
  the origin at any moment — so this middleware remains fully correct with
  the cache ignored entirely; caching can only ever reduce how often a
  misroute happens, never something the middleware depends on.
  The docs also forbid combining a cacheable replay with `state`, `timeout`,
  or `fallback`. `state` is exactly what the fail-open bounce above uses to
  carry its hop counter — but that value is only ever emitted on the
  `elsewhere=true` branch, never on the `instance=` branch that carries the
  cache headers, so the two are structurally disjoint and never appear on
  the same response.

Logging:
  The lookup never logs the credential, the request URL or path, or a
  response body — only a status code or an exception class name.
"""

import asyncio
import logging
import math
import os
import re
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("fly-replay")

SERVER_SUBDOMAIN = os.environ.get("SERVER_SUBDOMAIN", "")
MCP_DOMAIN = os.environ.get("MCP_DOMAIN", "mcp.ezforge.ai")
EZFORGE_ROUTING_TOKEN = os.environ.get("EZFORGE_ROUTING_TOKEN", "")

ROUTING_LOOKUP_PATH = "/api/v1/internal/mcp-routing"


def _resolve_oauth_base_url(raw: str | None) -> str:
    """Normalise OAUTH_BASE_URL the way auth.py does: HTTPS only, scheme and
    host kept, trailing slash and any path dropped. Anything else resolves to
    "" (not configured), because the routing credential is a bearer token and
    must not be sent over plaintext HTTP.
    """
    value = (raw or "").rstrip("/")
    if not value:
        return ""
    parsed = urlparse(value)
    if parsed.scheme.lower() == "https" and parsed.netloc:
        return f"https://{parsed.netloc}"
    return ""


OAUTH_BASE_URL: str = _resolve_oauth_base_url(os.environ.get("OAUTH_BASE_URL"))

# One DNS label, lowercase — the platform endpoint's own shape rule
# (apps/web/src/app/api/v1/internal/mcp-routing/route.ts). Checked locally so a
# Host header that cannot name a server (e.g. "a.b") falls through instead of
# costing a platform request and a bounce.
_BASE_SUBDOMAIN_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")

# Shape of a machine id accepted from the platform before it is placed in a
# `fly-replay: instance=<id>` header. Fly ids are alphanumeric; the hyphen and
# underscore are allowed so test ids and any future format keep working, while
# `;`, `=`, whitespace and control characters are rejected.
_MACHINE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Cache: base subdomain -> (machine_id, expires_at, stale_until), where the
# timestamps are time.monotonic() values. Fresh until expires_at; servable
# stale (while a background refresh runs) until stale_until; hard-expired
# past it. Mirrors the shape of _introspection_cache in auth.py.
_resolve_cache: dict[str, tuple[str, float, float]] = {}
CACHE_TTL_S = 60  # placeholder; rebound from FLY_REPLAY_CACHE_TTL_SECS below


def _parse_lookup_timeout_s(raw: str | None, default: float = 2.0) -> float:
    """Parse a milliseconds env var into seconds.

    Mirrors _parse_cache_ttl_ms in auth.py: unset, malformed, non-finite, or
    negative input falls back to the default.
    """
    if raw is None:
        return default
    try:
        value_ms = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value_ms) or value_ms < 0:
        return default
    return value_ms / 1000


# How long to wait for the platform lookup before aborting and failing via
# _FETCH_ERROR. See "Lookup timeout" above for the basis of the default (an
# unmeasured Assumption).
LOOKUP_TIMEOUT_S: float = _parse_lookup_timeout_s(
    os.environ.get("FLY_REPLAY_LOOKUP_TIMEOUT_MS"), 2.0
)

# How much longer, past CACHE_TTL_S, a cached entry may still be served stale
# while a background refresh runs. See "Cache and convergence window" above.
STALE_TTL_S: float = _parse_lookup_timeout_s(
    os.environ.get("FLY_REPLAY_STALE_TTL_MS"), 30.0
)


def _parse_max_bounces(raw: str | None, default: int = 3) -> int:
    """Parse FLY_REPLAY_MAX_BOUNCES. Unset, malformed, or negative input falls
    back to the default.
    """
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


# Maximum number of elsewhere=true bounces a single client request may
# accumulate before this middleware fails closed with a 503. See "Fail-open
# bounce on transient failure" above.
MAX_BOUNCES: int = _parse_max_bounces(os.environ.get("FLY_REPLAY_MAX_BOUNCES"))

# Fly's documented minimum TTL for a cacheable replay. See "Replay caching"
# above.
CACHE_MIN_TTL_S = 10
CACHE_DEFAULT_TTL_S = 60


def _parse_cache_ttl_s(raw: str | None) -> int:
    """Parse FLY_REPLAY_CACHE_TTL_SECS.

    Unset or malformed input falls back to the default, mirroring the other
    numeric env vars above. A valid value below Fly's documented minimum is a
    configuration error — clamp it and log once, rather than either silently
    accepting an out-of-spec TTL or letting Fly reject the response.
    """
    if raw is None:
        return CACHE_DEFAULT_TTL_S
    try:
        value = float(raw)
    except ValueError:
        return CACHE_DEFAULT_TTL_S
    if not math.isfinite(value):
        return CACHE_DEFAULT_TTL_S
    if value < CACHE_MIN_TTL_S:
        logger.error(
            "FLY_REPLAY_CACHE_TTL_SECS=%s is below Fly's documented %ds minimum — clamping to %ds",
            raw,
            CACHE_MIN_TTL_S,
            CACHE_MIN_TTL_S,
        )
        return CACHE_MIN_TTL_S
    return int(value)


# TTL, in seconds, advertised via fly-replay-cache-ttl-secs on the positive
# replay branch. See "Replay caching" above.
CACHE_TTL_S: int = _parse_cache_ttl_s(os.environ.get("FLY_REPLAY_CACHE_TTL_SECS"))


# Sentinel returned when this machine cannot authenticate to the lookup at all
# (EZFORGE_ROUTING_TOKEN or a usable OAUTH_BASE_URL not configured). A broken
# deployment, not a transient blip — the middleware fails closed with a 503
# so it stays detectable (#4286) rather than being silently bounced away.
class _ConfigErrorType:
    pass


_CONFIG_ERROR = _ConfigErrorType()


# Sentinel returned when the platform lookup itself failed (timed out,
# network error, or a non-ok response) despite valid configuration. Distinct
# from None ("no machine owns this subdomain", a legitimate fallthrough) and
# from _CONFIG_ERROR (fails closed). _FETCH_ERROR is transient, so the
# middleware responds with a capped `fly-replay: elsewhere=true` bounce
# instead of a 503 — see "Fail-open bounce on transient failure" above.
class _FetchErrorType:
    pass


_FETCH_ERROR = _FetchErrorType()


def _get_cached_machine(subdomain: str) -> tuple[str, bool] | None:
    """Return ``(machine_id, is_stale)`` for `subdomain`, or None if absent or
    hard-expired. ``is_stale`` is True when past the fresh TTL but still
    within the stale window (stale-while-revalidate). Mirrors
    _get_cached_scopes in auth.py.
    """
    entry = _resolve_cache.get(subdomain)
    if entry is None:
        return None
    machine_id, expires_at, stale_until = entry
    now = time.monotonic()
    if now < expires_at:
        return (machine_id, False)
    if now < stale_until:
        return (machine_id, True)
    # Hard-expired: drop it and force a blocking re-fetch.
    _resolve_cache.pop(subdomain, None)
    return None


# Strong references to detached background-refresh tasks, so the event loop
# does not garbage-collect them mid-flight (mirrors _background_revalidations
# in auth.py). Each task removes itself on completion.
_background_refreshes: set["asyncio.Task[Any]"] = set()

_LookupResult = str | None | _ConfigErrorType | _FetchErrorType

# Single-flight slots, one per subdomain: coalesces concurrent
# misses for the same subdomain into one request. Also used, unawaited, by
# background refreshes triggered from a stale cache hit.
_subdomain_in_flight: "dict[str, asyncio.Task[_LookupResult]]" = {}


async def _lookup_subdomain(subdomain: str) -> _LookupResult:
    """Ask the platform which machine serves `subdomain` (one request).

    200 with a well-formed ``machineId`` caches and returns it. 404 drops any
    cached entry and returns None (no machine claims the subdomain). Timeout,
    network error, 401, 429, 5xx, any other status, or a malformed body
    returns _FETCH_ERROR and leaves the cache untouched. A missing
    credential or base URL returns _CONFIG_ERROR.

    Never logs the credential, the URL, or the response body.
    """
    if not EZFORGE_ROUTING_TOKEN or not OAUTH_BASE_URL:
        logger.error(
            "OAUTH_BASE_URL (https) or EZFORGE_ROUTING_TOKEN not configured — refusing to serve misrouted request"
        )
        return _CONFIG_ERROR

    try:
        # No redirect following (httpx default): the bearer token must not be
        # replayed to a Location chosen by the response.
        async with httpx.AsyncClient(timeout=LOOKUP_TIMEOUT_S) as client:
            res = await client.get(
                f"{OAUTH_BASE_URL}{ROUTING_LOOKUP_PATH}",
                params={"subdomain": subdomain},
                headers={"Authorization": f"Bearer {EZFORGE_ROUTING_TOKEN}"},
            )
        if res.status_code == 404:
            _resolve_cache.pop(subdomain, None)
            return None
        if res.status_code != 200:
            logger.error(
                "platform routing lookup returned %d — cannot resolve subdomain",
                res.status_code,
            )
            return _FETCH_ERROR

        body = res.json()
        machine_id = body.get("machineId") if isinstance(body, dict) else None
        if not isinstance(machine_id, str) or not _MACHINE_ID_RE.fullmatch(machine_id):
            logger.error("platform routing lookup returned a malformed machine id")
            return _FETCH_ERROR
        now = time.monotonic()
        _resolve_cache[subdomain] = (
            machine_id,
            now + CACHE_TTL_S,
            now + CACHE_TTL_S + STALE_TTL_S,
        )
        return machine_id
    except Exception as exc:
        # Class name only: exception text can embed the request URL.
        logger.error("platform routing lookup failed (%s)", type(exc).__name__)
        return _FETCH_ERROR


def _start_lookup_task(subdomain: str) -> "asyncio.Task[_LookupResult]":
    """Start a per-subdomain platform lookup and register it in
    `_subdomain_in_flight` synchronously (before any await), so concurrent
    callers checking the slot immediately afterward coalesce onto it. Cleanup
    is tied to the task's own completion, not to a caller's await — a
    try/finally in a caller would clear the slot as soon as THIS caller's
    shielded wait is cancelled, even though the shared lookup (kept alive by
    shield) is still running for other coalesced callers, orphaning it from
    the slot.
    """
    task: asyncio.Task[_LookupResult] = asyncio.create_task(
        _lookup_subdomain(subdomain)
    )

    def _cleanup(_task: "asyncio.Task[_LookupResult]") -> None:
        if _subdomain_in_flight.get(subdomain) is task:
            del _subdomain_in_flight[subdomain]

    task.add_done_callback(_cleanup)
    _subdomain_in_flight[subdomain] = task
    return task


def _trigger_background_lookup(subdomain: str) -> None:
    """Kick off a detached refresh of just `subdomain`, coalescing with any
    lookup for it already in flight. Never awaited by the caller.
    """
    if subdomain in _subdomain_in_flight:
        return
    task = _start_lookup_task(subdomain)
    _background_refreshes.add(task)
    task.add_done_callback(_background_refreshes.discard)


async def _resolve_subdomain(subdomain: str) -> _LookupResult:
    """Resolve a base subdomain: cache, then a per-subdomain single-flight
    lookup. A stale hit returns immediately and refreshes only that subdomain
    in the background; a cold miss blocks on its own lookup.
    """
    key = subdomain.lower()
    if not _BASE_SUBDOMAIN_RE.fullmatch(key):
        # Cannot be a server's subdomain; same outcome as an unknown one.
        return None

    cached = _get_cached_machine(key)
    if cached is not None:
        machine_id, is_stale = cached
        if is_stale:
            _trigger_background_lookup(key)
        return machine_id

    task = _subdomain_in_flight.get(key) or _start_lookup_task(key)
    # shield: awaiting a shared Task directly registers this caller's own task
    # as its _fut_waiter, so if THIS caller's outer task is cancelled (e.g. a
    # streamable-HTTP client disconnects while a lookup is in flight —
    # dispatch() below), Task.cancel() would cancel the shared lookup too,
    # propagating an
    # unhandled asyncio.CancelledError to every other, unrelated,
    # still-connected caller coalesced on it. shield() decouples this
    # caller's cancellation from the shared task.
    return await asyncio.shield(task)


def _get_hostname(request: Request) -> str | None:
    """Extract the hostname (without port) from the Host header."""
    host = request.headers.get("host")
    if not host:
        return None
    result: str | None = host.split(":")[0]
    return result


_STATE_RE = re.compile(r"(?:^|;)\s*state\s*=\s*(\d+)\s*(?:;|$)")


def _get_bounce_hop_count(request: Request) -> int:
    """Read the hop count this request has already accumulated across prior
    elsewhere=true bounces, from the `state` field of the inbound
    `fly-replay-src` header (which Fly sets on a replayed request, echoing
    the `state` value this middleware set on its own `fly-replay` response
    header). Missing, malformed, or negative values are treated as 0 — a
    request's first bounce.
    """
    value = request.headers.get("fly-replay-src")
    if not value:
        return 0
    match = _STATE_RE.search(value)
    if match is None:
        return 0
    parsed = int(match.group(1))
    return parsed if parsed >= 0 else 0


_CACHE_STATUS_LOG_MAX_CHARS = 32
# The DNS name limit: caps the (client-controlled) Host value that is logged.
_HOSTNAME_LOG_MAX_CHARS = 253
_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]")


def _sanitize_for_log(value: str, max_chars: int) -> str:
    """Make a client-controlled value safe to log on one line: replace every
    character outside printable ASCII (including CR/LF, so a hostile client
    cannot forge a log line) with `?`, then cap the length.
    """
    return _NON_PRINTABLE_ASCII_RE.sub("?", value)[:max_chars]


def _get_replay_cache_status(request: Request) -> str | None:
    """Read the inbound `fly-replay-cache-status` header (set by the Fly proxy
    on a request it routed from its replay cache, e.g. `hit`), sanitized and
    truncated to _CACHE_STATUS_LOG_MAX_CHARS so a hostile client cannot flood
    or forge logs. Returns None when absent or empty.
    """
    value = request.headers.get("fly-replay-cache-status")
    if not value:
        return None
    return _sanitize_for_log(value, _CACHE_STATUS_LOG_MAX_CHARS)


def _respond_bounce(request: Request, subdomain: str) -> Response:
    """Respond to a transient lookup failure (_FETCH_ERROR) with a
    capped `fly-replay: elsewhere=true` bounce, or a 503 once the request has
    already accumulated MAX_BOUNCES hops. See "Fail-open bounce on transient
    failure" in the module docstring.
    """
    hop_count = _get_bounce_hop_count(request)
    next_hop = hop_count + 1
    if next_hop > MAX_BOUNCES:
        logger.error(
            "bounce cap (%d) exceeded for %s after %d hop(s) — returning 503",
            MAX_BOUNCES,
            subdomain,
            hop_count,
        )
        return Response(status_code=503)
    logger.warning(
        "transient lookup failure for %s — bouncing elsewhere (hop %d/%d)",
        subdomain,
        next_hop,
        MAX_BOUNCES,
    )
    return Response(
        status_code=200,
        headers={"fly-replay": f"elsewhere=true;state={next_hop}"},
    )


class FlyReplayMiddleware(BaseHTTPMiddleware):  # type: ignore[misc]
    """Starlette middleware for fly-replay subdomain routing."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        # Pass through when SERVER_SUBDOMAIN is not set (local dev, tests).
        if not SERVER_SUBDOMAIN:
            return await call_next(request)

        hostname = _get_hostname(request)
        if not hostname:
            return await call_next(request)

        # Make the Fly proxy's replay-cache decision observable: `flyctl logs`
        # shows only what this process prints. Logged at INFO because server.py
        # configures the root logger at INFO, so a DEBUG record never reaches
        # Fly logs. Log the value and hostname only — never the path,
        # querystring, or other headers.
        cache_status = _get_replay_cache_status(request)
        if cache_status is not None:
            logger.info(
                "cache-status=%s for %s",
                cache_status,
                _sanitize_for_log(hostname, _HOSTNAME_LOG_MAX_CHARS),
            )

        # Request is for this machine's own subdomain — no replay needed.
        if hostname == SERVER_SUBDOMAIN:
            return await call_next(request)

        # Health checks always respond from the current machine regardless of
        # the Host header.
        if request.url.path in ("/health", "/healthz"):
            return await call_next(request)

        # Only intercept requests targeting the MCP domain.
        if not hostname.endswith(f".{MCP_DOMAIN}"):
            return await call_next(request)

        # Extract the base subdomain by stripping the domain suffix.
        requested_subdomain = hostname[: -(len(MCP_DOMAIN) + 1)]

        machine_id = await _resolve_subdomain(requested_subdomain)
        if isinstance(machine_id, _ConfigErrorType):
            # This machine cannot authenticate to the routing lookup at all
            # — a broken deployment, not a transient blip. Fail closed so it
            # stays detectable rather than being silently bounced away
            # (#4286).
            logger.error(
                "configuration error for %s — returning 503 to prevent cross-machine fan-out",
                requested_subdomain,
            )
            return Response(status_code=503)
        if isinstance(machine_id, _FetchErrorType):
            # Transient lookup failure (timeout, network error,
            # non-ok response). Bounce to another machine instead of
            # failing the client's otherwise-valid request — see "Fail-open
            # bounce on transient failure" in the module docstring.
            return _respond_bounce(request, requested_subdomain)
        if machine_id:
            # Log at debug level only — avoid logging the full path, which
            # could carry tokens in querystrings.
            logger.debug("routing %s to machine %s", request.method, machine_id)
            # Ask the Fly proxy to cache this replay decision for the
            # requested host, so subsequent requests for it skip this
            # middleware entirely until the TTL expires. Only ever set
            # alongside the positive instance= replay — never alongside
            # elsewhere=true, state, timeout, or fallback. See "Replay
            # caching" in the module docstring.
            return Response(
                status_code=200,
                headers={
                    "fly-replay": f"instance={machine_id}",
                    "fly-replay-cache": f"{hostname}/*",
                    "fly-replay-cache-ttl-secs": str(CACHE_TTL_S),
                },
            )

        # No machine claims this subdomain — let the request fall through.
        # Route handlers will return 404 naturally.
        return await call_next(request)
