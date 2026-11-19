# OAuth 2.1 Bearer token validation for the ezForge MCP server template.
#
# Env vars consumed:
#   OAUTH_BASE_URL            — control-plane auth base URL. REQUIRED, no default.
#                               Injected per-machine by the platform (see
#                               packages/api/src/modules/lifecycle/index.ts). A missing
#                               or non-HTTPS value fails closed: every request is denied
#                               with 503 rather than silently pointing at a dead host.
#   OAUTH_INTROSPECTION_TOKEN — per-server service token issued at provisioning time
#   EZFORGE_MCP_PUBLIC_URL    — canonical public URL for this server (audience binding)
#   OAUTH_INTROSPECTION_CACHE_TTL_MS — how long a *valid* introspection result is
#                               cached, in milliseconds. Default 8000 (8s). Set to 0 to
#                               disable caching entirely. See "Introspection result
#                               cache" below for why this exists (issue #4799).
#   OAUTH_INTROSPECTION_STALE_TTL_MS — how much longer, past the fresh TTL, a cached
#                               result may still be served *stale* while a background
#                               refresh runs (stale-while-revalidate). Milliseconds.
#                               Default 60000 (60s). Has no effect when
#                               OAUTH_INTROSPECTION_CACHE_TTL_MS=0 — caching is
#                               disabled entirely in that mode, so no entry is ever
#                               cached for the stale path to serve. See
#                               "Stale-while-revalidate" below for why this exists
#                               (issue #4886).
#
# Spec references: RFC 6750, RFC 8707, RFC 9728

import asyncio
import hashlib
import logging
import math
import os
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

# ── Introspection result cache ──────────────────────────────────────────────────
#
# Every authenticated request previously made a fresh introspection call, with no
# caching. Under concurrent load, agents reusing the same token drove the
# introspection endpoint past the platform's per-IP rate limit; a 429 there was
# surfaced to the MCP client as a 503 (issue #4799). Caching *valid* results for a
# short TTL — well under real token lifetime — cuts the introspection call volume
# roughly in proportion to token reuse, without materially widening the window in
# which a revoked token is still accepted (bounded by the configured TTL).
#
# Invalid/expired results are deliberately NOT cached: they are cheap to keep
# fail-closed and re-checking on every request avoids any revocation-propagation
# tradeoff for the rejection path, which is not the path this fix targets.
#
# Scope: in-process, per machine — each Fly replica keeps its own cache. This is
# intentional; a shared cache would need its own availability story and is not
# needed to fix the observed defect.


def _parse_cache_ttl_ms(raw: str | None, default: float = 8000.0) -> float:
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= 0 else default


_INTROSPECTION_CACHE_TTL_MS: float = _parse_cache_ttl_ms(
    os.environ.get("OAUTH_INTROSPECTION_CACHE_TTL_MS")
)

# How much longer, past the fresh TTL, a cached result may still be served while
# a background refresh runs. See "Stale-while-revalidate" below.
_INTROSPECTION_STALE_TTL_MS: float = _parse_cache_ttl_ms(
    os.environ.get("OAUTH_INTROSPECTION_STALE_TTL_MS"), 60000.0
)

# Bounds unbounded growth from a long-running machine seeing many distinct
# tokens. Eviction is oldest-inserted-first (dicts preserve insertion order in
# Python 3.7+) — a simple, adequate policy at this scale, not a true LRU.
_INTROSPECTION_CACHE_MAX_ENTRIES = 1000

# key -> (scopes, expires_at, stale_until) where the timestamps are
# time.monotonic() values. Fresh until expires_at; served stale (once, while a
# background refresh runs) until stale_until; hard-expired past it.
_introspection_cache: dict[str, tuple[list[str], float, float]] = {}

# Cumulative counters, logged on every cache check for post-deploy validation
# of the cache hit rate (issue #4799 acceptance criteria).
#
# _cache_hits/_cache_misses are request-level: exactly one of them is
# incremented per require_oauth call, so hits+misses always equals the number
# of requests that reached the cache check. A stale hit counts as a hit (the
# request itself never blocked), even though it also triggers a background
# refresh — that refresh is not a second request, so it must not also
# increment _cache_misses (issue #4906; before this fix it did, letting
# hits+misses exceed request count and skewing the #4799 cache-hit-rate
# acceptance metric). Background refreshes are tracked separately below.
_cache_hits = 0
_cache_misses = 0
_background_refreshes = 0


def _cache_key(token: str, audience: str) -> str:
    # Hash the token before joining with audience so the join point can't be
    # shifted by attacker-controlled token content (audience always contains
    # "://", so a naive f"{token}:{audience}" join is not collision-safe).
    token_digest = hashlib.sha256(token.encode()).hexdigest()
    return hashlib.sha256(f"{token_digest}:{audience}".encode()).hexdigest()


def _get_cached_scopes(key: str) -> tuple[list[str], bool] | None:
    """Return ``(scopes, is_stale)`` for ``key``, or None if absent/hard-expired.

    ``is_stale`` is True when the entry is past its fresh TTL but still within
    the stale window — served once while a background refresh runs
    (stale-while-revalidate).
    """
    entry = _introspection_cache.get(key)
    if entry is None:
        return None
    scopes, expires_at, stale_until = entry
    now = time.monotonic()
    if now < expires_at:
        return (scopes, False)
    # Past the fresh TTL but still within the stale window: serve stale and let
    # the caller trigger a background refresh (stale-while-revalidate).
    if now < stale_until:
        return (scopes, True)
    # Hard-expired: drop it and force a blocking re-fetch.
    _introspection_cache.pop(key, None)
    return None


def _set_cached_scopes(key: str, scopes: list[str]) -> None:
    if _INTROSPECTION_CACHE_TTL_MS <= 0:
        return
    if (
        key not in _introspection_cache
        and len(_introspection_cache) >= _INTROSPECTION_CACHE_MAX_ENTRIES
    ):
        oldest_key = next(iter(_introspection_cache), None)
        if oldest_key is not None:
            _introspection_cache.pop(oldest_key, None)
    now = time.monotonic()
    _introspection_cache[key] = (
        scopes,
        now + _INTROSPECTION_CACHE_TTL_MS / 1000.0,
        now + (_INTROSPECTION_CACHE_TTL_MS + _INTROSPECTION_STALE_TTL_MS) / 1000.0,
    )


# ── In-flight introspection request coalescing ───────────────────────────────
#
# The cache above only helps a request that arrives once a key is already
# populated. It does nothing for the cold-cache case: many requests bearing
# the same token+audience arriving concurrently (a load test's fixed
# client-credentials token, or a burst of real sessions from the same
# client) each independently miss the cache and each fire their own
# introspection fetch — a thundering herd on the control plane every time a
# cache entry is empty or has just expired. This was the dominant
# contributor to SSE session-setup tail latency under concurrent load
# (issue #4886), and this coalescing fix mirrors the one already shipped for
# the Node templates in ``base/src/auth.ts`` (PR #4890).
#
# ``_in_flight_introspections`` de-duplicates concurrent fetches for the same
# cache key: the first caller for a cold/expired key starts the fetch and
# registers its Task; every other caller for that same key awaits the
# identical Task instead of issuing a second network call. The entry is
# removed the instant the fetch settles (success or failure) so a single
# failed attempt never poisons the key beyond that one attempt.
_in_flight_introspections: dict[str, "asyncio.Task[dict[str, Any]]"] = {}


class IntrospectionHttpError(Exception):
    """Raised when the introspection endpoint responds with a non-2xx status."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Introspection endpoint returned HTTP {status_code}")
        self.status_code = status_code


async def _fetch_introspection(
    bearer_token: str, audience: str, introspection_token: str
) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{OAUTH_BASE_URL}/api/v1/internal/oauth/introspect",
            json={"token": bearer_token, "audience": audience},
            headers={"Authorization": f"Bearer {introspection_token}"},
        )
    if not resp.is_success:
        raise IntrospectionHttpError(resp.status_code)
    data: dict[str, Any] = resp.json()
    # Applied here, at the single network edge, so every consumer — the foreground
    # path, coalesced callers, and the stale-while-revalidate background refresh —
    # sees an issuer-mismatched token as plain ``{"valid": False}``. That also means
    # a mismatch is never cached, and a refresh that discovers one evicts the entry.
    if data.get("valid", False) and not _issuer_matches_platform(data):
        logger.error(
            "[auth] introspection result issuer does not match the platform "
            "issuer; rejecting token"
        )
        return {"valid": False}
    return data


def _issuer_matches_platform(data: dict[str, Any]) -> bool:
    """Issuer binding (RFC 9207 / RFC 7662 ``iss``).

    A token is only acceptable if it was minted under this deployment's platform
    issuer, i.e. ``OAUTH_BASE_URL`` (the normalized origin that is also advertised
    as ``authorization_servers[0]`` in the RFC 9728 metadata and emitted as ``iss``
    on authorization responses). Exact string match, per RFC 9207 §2.4 — no
    trailing-slash or case folding.

    Fail-closed: an ``iss`` that is absent, not a string, or that differs is
    rejected. The control-plane introspection endpoint emits ``iss`` on every
    valid-token response, so absence means the result did not come from a current
    platform and cannot be bound to this deployment's issuer.
    """
    if "iss" not in data:
        return False
    iss = data["iss"]
    return isinstance(iss, str) and iss == OAUTH_BASE_URL


def _get_or_fetch_introspection(
    cache_key: str,
    bearer_token: str,
    audience: str,
    introspection_token: str,
    is_background_refresh: bool = False,
) -> "asyncio.Task[dict[str, Any]]":
    """Fetch introspection for ``cache_key``, coalescing concurrent callers
    onto a single in-flight request. See "In-flight introspection request
    coalescing" above.
    """
    global _cache_misses, _background_refreshes

    existing = _in_flight_introspections.get(cache_key)
    if existing is not None:
        return existing

    # Counts real network fetches, not per-request cache misses — N
    # concurrent requests coalescing onto this one fetch increment this
    # exactly once.
    #
    # A background refresh (stale-while-revalidate) is not itself a request
    # that reached the cache check — the foreground request that triggered it
    # already counted as a hit. Attribute its fetch to
    # _background_refreshes instead, so hits+misses stays request-level
    # (issue #4906).
    if is_background_refresh:
        _background_refreshes += 1
    else:
        _cache_misses += 1

    task: asyncio.Task[dict[str, Any]] = asyncio.create_task(
        _fetch_introspection(bearer_token, audience, introspection_token)
    )

    def _cleanup(_task: "asyncio.Task[dict[str, Any]]") -> None:
        _in_flight_introspections.pop(cache_key, None)

    task.add_done_callback(_cleanup)
    _in_flight_introspections[cache_key] = task
    return task


# ── Stale-while-revalidate ───────────────────────────────────────────────────
#
# Coalescing (above) collapses a concurrent cold-cache burst onto a single
# fetch, but every caller in that burst still *blocks* on it. Under sustained
# load the control-plane introspection call can take seconds, so at each TTL
# boundary the whole burst stalls behind one slow refetch — the bimodal tail
# (fast median cache hits, multi-second p99 at every expiry) that dominated SSE
# session-setup latency (issue #4886).
#
# Stale-while-revalidate removes the block from the hot path: once an entry is
# past its fresh TTL but still within the stale window, require_oauth returns
# the stale scopes immediately and kicks off a background refresh instead of
# awaiting one. Callers only ever block on a truly cold key (nothing cached) or
# a hard-expired one (past stale_until). Revocation stays tightly bounded in the
# common case: the first request after expiry triggers the refresh, and a
# now-invalid token evicts the entry so the next request fails closed. The stale
# window only widens acceptance when the endpoint itself is unreachable —
# exactly when re-checking could not confirm a revocation anyway.

# Strong references to detached background refresh tasks, so the event loop does
# not garbage-collect them mid-flight. Each task removes itself on completion.
_background_revalidations: set["asyncio.Task[None]"] = set()

# Cache keys with a background revalidation already scheduled. Registered
# synchronously in ``_revalidate_introspection_in_background`` — unlike
# ``_in_flight_introspections``, which is only populated once the scheduled
# ``_run()`` coroutine below actually gets its first turn on the event loop.
# ``asyncio.create_task`` merely schedules ``_run()``; it does not execute it
# synchronously the way calling an async function does in JS (where the
# mirrored TS check in ``base/src/auth.ts`` is safe because
# ``getOrFetchIntrospection`` registers into its in-flight map synchronously
# before returning). Under a concurrent burst of requests sharing one stale
# cache key, every request's ``require_oauth`` — including this check — can
# run to completion before any previously-scheduled ``_run()`` gets a turn,
# since each newly created task lands at the back of the ready queue behind
# still-pending request tasks. Registering here, before ``create_task``
# returns control to the event loop, makes the check-and-register atomic the
# same way ``_get_or_fetch_introspection``'s own dict already is (#4905).
_pending_revalidations: set[str] = set()


def _revalidate_introspection_in_background(
    cache_key: str, bearer_token: str, audience: str, introspection_token: str
) -> None:
    # A refresh for this key is already running (started by an earlier stale
    # hit or a concurrent cold miss), or has already been scheduled by a
    # concurrent caller in this same event-loop tick; avoid scheduling a
    # redundant background task. See ``_pending_revalidations`` above for why
    # both sets must be checked.
    if cache_key in _in_flight_introspections or cache_key in _pending_revalidations:
        return
    _pending_revalidations.add(cache_key)

    async def _run() -> None:
        try:
            # shield: this detached task must not, if cancelled (e.g. at loop
            # shutdown), cancel the shared fetch out from under any foreground
            # caller coalesced on it.
            data = await asyncio.shield(
                _get_or_fetch_introspection(
                    cache_key,
                    bearer_token,
                    audience,
                    introspection_token,
                    is_background_refresh=True,
                )
            )
        except IntrospectionHttpError as exc:
            logger.error(
                "[auth] background introspection refresh failed: HTTP %d",
                exc.status_code,
            )
            return
        except Exception as exc:
            logger.error("[auth] background introspection refresh failed: %s", exc)
            return
        if data.get("valid", False):
            _set_cached_scopes(cache_key, data.get("scopes", []))
        else:
            # Token was revoked/expired since it was cached — drop the stale entry
            # so the next request fails closed instead of serving it again.
            _introspection_cache.pop(cache_key, None)

    task = asyncio.create_task(_run())
    _background_revalidations.add(task)
    task.add_done_callback(_background_revalidations.discard)
    task.add_done_callback(lambda _t: _pending_revalidations.discard(cache_key))


def reset_introspection_cache_for_tests() -> None:
    """Test-only: clear the introspection cache, in-flight requests, and
    hit/miss counters.

    Not called by generated server code — exists so pytest can isolate
    cache-behavior tests from each other without reloading the module (module
    reload also resets ``OAUTH_BASE_URL``, which most tests don't want to
    disturb).
    """
    global _cache_hits, _cache_misses, _background_refreshes
    _introspection_cache.clear()
    _in_flight_introspections.clear()
    _pending_revalidations.clear()
    _background_revalidations.clear()
    _cache_hits = 0
    _cache_misses = 0
    _background_refreshes = 0


def get_background_refreshes_for_tests() -> int:
    """Test-only: read the current background-refresh counter.

    See ``_background_refreshes`` for what it tracks.
    """
    return _background_refreshes


# Resolved control-plane auth base URL, or "" when unset/invalid. An empty value
# is treated as "not configured" and causes require_oauth to fail closed with 503.
# There is deliberately no default host — a wrong-but-plausible default (e.g. an
# unresolvable domain) silently breaks introspection in a way that is hard to debug.
_raw_url = os.environ.get("OAUTH_BASE_URL", "").rstrip("/")
_parsed = urlparse(_raw_url) if _raw_url else None
if _parsed is not None and _parsed.scheme.lower() == "https" and _parsed.netloc:
    OAUTH_BASE_URL: str = f"https://{_parsed.netloc}"
else:
    if _raw_url:
        logger.error(
            "[auth] OAUTH_BASE_URL invalid (must be an HTTPS URL); "
            "all MCP requests will be denied: %r",
            _raw_url,
        )
    else:
        logger.error(
            "[auth] OAUTH_BASE_URL is not set; all MCP requests will be denied"
        )
    OAUTH_BASE_URL = ""


def get_server_url(request: Request) -> str:
    env_url = os.environ.get("EZFORGE_MCP_PUBLIC_URL", "").rstrip("/")
    if env_url:
        return env_url
    host = request.headers.get("host", "localhost")
    # Prefer X-Forwarded-Proto: behind Fly's TLS termination request.url.scheme is
    # "http", which yields a non-HTTPS audience that the introspection endpoint rejects
    # with 400 (issue #4195). The header carries the original client scheme; take the
    # first value if a proxy chain produced a comma-separated list.
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    scheme = forwarded_proto or getattr(request.url, "scheme", "https") or "https"
    return f"{scheme}://{host}"


def _www_authenticate(server_url: str, error: str | None = None) -> str:
    parts = [f'Bearer realm="{server_url or "unknown"}"']
    if server_url:
        parts.append(
            f'resource_metadata="{server_url}/.well-known/oauth-protected-resource"'
        )
    if error:
        parts.append(f'error="{error}"')
    return ", ".join(parts)


async def require_oauth(request: Request) -> dict | None:
    """Validate the Bearer token in the request.

    Returns ``{"scopes": [...]}`` on success. On failure, writes a 401 or 503
    response directly and returns ``None`` — callers must check and return early.
    """
    server_url = get_server_url(request)
    auth_header = request.headers.get("authorization", "")

    if not auth_header:
        resp = JSONResponse(
            {"error": "unauthorized", "error_description": "Bearer token required"},
            status_code=401,
            headers={"WWW-Authenticate": _www_authenticate(server_url)},
        )
        await resp(request.scope, request.receive, request._send)
        return None

    match = re.match(r"^bearer\s+(\S+)$", auth_header, re.IGNORECASE)
    if not match:
        resp = JSONResponse(
            {
                "error": "invalid_token",
                "error_description": "Malformed Authorization header",
            },
            status_code=401,
            headers={
                "WWW-Authenticate": _www_authenticate(server_url, "invalid_token")
            },
        )
        await resp(request.scope, request.receive, request._send)
        return None

    bearer_token = match.group(1)

    global _cache_hits
    cache_key = _cache_key(bearer_token, server_url)
    cached = _get_cached_scopes(cache_key)
    if cached is not None and not cached[1]:
        _cache_hits += 1
        logger.debug(
            "[auth] introspection cache hit (hits=%d misses=%d size=%d)",
            _cache_hits,
            _cache_misses,
            len(_introspection_cache),
        )
        return {"scopes": cached[0]}

    if not OAUTH_BASE_URL:
        logger.error(
            "[auth] OAUTH_BASE_URL is not configured; cannot reach introspection endpoint"
        )
        resp = JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "Authentication service not configured",
            },
            status_code=503,
        )
        await resp(request.scope, request.receive, request._send)
        return None

    introspection_token = os.environ.get("OAUTH_INTROSPECTION_TOKEN", "")

    if not introspection_token:
        logger.error("[auth] OAUTH_INTROSPECTION_TOKEN not set; denying request")
        resp = JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "Authentication service not configured",
            },
            status_code=503,
        )
        await resp(request.scope, request.receive, request._send)
        return None

    # Stale-while-revalidate: a stale-but-usable entry exists. Serve it now and
    # refresh in the background so this request never blocks on introspection
    # (issue #4886). Reached only after the config checks above, so the
    # background refresh has everything it needs to run.
    if cached is not None and cached[1]:
        _cache_hits += 1
        _revalidate_introspection_in_background(
            cache_key, bearer_token, server_url, introspection_token
        )
        logger.debug(
            "[auth] introspection stale hit — serving stale, revalidating in "
            "background (hits=%d misses=%d refreshes=%d size=%d)",
            _cache_hits,
            _cache_misses,
            _background_refreshes,
            len(_introspection_cache),
        )
        return {"scopes": cached[0]}

    try:
        # asyncio.shield: awaiting a shared Task directly registers this
        # caller's own task as its _fut_waiter, so if THIS caller's outer
        # task is cancelled (e.g. a streamable-HTTP client disconnects while
        # introspection is in flight — server.py), Task.cancel() would
        # cancel the shared _fetch_introspection task too, propagating an
        # unhandled asyncio.CancelledError (a BaseException, not caught by
        # `except Exception` below) to every other, unrelated, still-
        # connected caller coalesced on that same fetch. shield() decouples
        # this caller's cancellation from the shared task: only this
        # caller's wait is cancelled, the fetch itself keeps running for
        # the rest.
        data = await asyncio.shield(
            _get_or_fetch_introspection(
                cache_key, bearer_token, server_url, introspection_token
            )
        )
    except IntrospectionHttpError as exc:
        logger.error("[auth] Introspection endpoint returned HTTP %d", exc.status_code)
        resp = JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "Authentication service temporarily unavailable",
            },
            status_code=503,
        )
        await resp(request.scope, request.receive, request._send)
        return None
    except Exception as exc:
        logger.error("[auth] Token introspection failed: %s", exc)
        resp = JSONResponse(
            {
                "error": "service_unavailable",
                "error_description": "Authentication service temporarily unavailable",
            },
            status_code=503,
        )
        await resp(request.scope, request.receive, request._send)
        return None

    if not data.get("valid", False):
        resp = JSONResponse(
            {
                "error": "invalid_token",
                "error_description": "Token is invalid, expired, or not bound to this server",
            },
            status_code=401,
            headers={
                "WWW-Authenticate": _www_authenticate(server_url, "invalid_token")
            },
        )
        await resp(request.scope, request.receive, request._send)
        return None

    scopes = data.get("scopes", [])
    logger.debug(
        "[auth] introspection cache miss — fetched fresh (hits=%d misses=%d size=%d)",
        _cache_hits,
        _cache_misses,
        len(_introspection_cache),
    )
    _set_cached_scopes(cache_key, scopes)
    return {"scopes": scopes}


def get_protected_resource_metadata(server_url: str) -> dict | None:
    """Return RFC 9728 Protected Resource Metadata for this MCP server.

    Returns ``None`` when OAUTH_BASE_URL is not configured — callers must
    respond 503 rather than advertise an empty authorization_servers entry
    (issue #4195).
    """
    if not OAUTH_BASE_URL:
        return None
    return {
        "resource": server_url,
        "authorization_servers": [OAUTH_BASE_URL],
        "scopes_supported": ["mcp:read", "mcp:write", "mcp:execute", "offline_access"],
        "bearer_methods_supported": ["header"],
    }
