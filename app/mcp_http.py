"""The MCP server over HTTP at /mcp: match tokens, finding the match, rate limits and request logs.

A token decides which match a request is about. No session is kept per client, so a restart doesn't break one.
"""

import asyncio
import json
import logging
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from mcp.server.auth.middleware.auth_context import AuthContextMiddleware, get_access_token
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from app.analysis import Evaluation, StockfishEvaluator
from app.desperado import MATCH_TOKEN_SECONDS, InvalidToken, create_match_token, read_match_token
from app.jobs import JobStore
from app.mcp_server import MatchContext, build_context, build_server
from app.models import WebhookPayload
from app.report import stockfish

if TYPE_CHECKING:
    from app.main import Settings   # type only: app.main imports this module


log = logging.getLogger(__name__)

MAX_CACHED_MATCHES = 20
ENGINE_CALLS_PER_MINUTE = 20
MAX_ENGINE_SECONDS = 1.0


def mcp_access(settings: "Settings", match_id: str) -> dict:
    """The report's "mcp" field, with a token for this match, or nothing when MCP is off."""
    if not settings.mcp_token_secret:
        return {}
    expires_at = int(time.time()) + MATCH_TOKEN_SECONDS
    return {"mcp": {
        "url": f"{settings.public_url.rstrip('/')}/mcp",
        "token": create_match_token(settings.mcp_token_secret.get_secret_value(), match_id, expires_at),
        "expiresAt": datetime.fromtimestamp(expires_at, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }}


# ---------- finding the match ----------

class MatchExpired(ResourceError):
    """The SDK shows a ResourceError's message to the client, from tools as well as resources."""


class MatchLibrary:
    """Analysed matches by id. Loads a match from the jobs table on first use and keeps the last few in memory."""

    def __init__(self, store: JobStore, settings: "Settings"):
        self._store = store
        self._settings = settings
        self._cache: OrderedDict[str, MatchContext] = OrderedDict()
        self._lock = asyncio.Lock()   # so parallel first requests don't analyse the same match twice

    async def get(self, match_id: str) -> MatchContext:
        ctx = self._cache.get(match_id)
        if ctx is None:
            async with self._lock:
                ctx = self._cache.get(match_id) or await self._load(match_id)
                self._cache[match_id] = ctx
                while len(self._cache) > MAX_CACHED_MATCHES:
                    self._cache.popitem(last=False)
        if match_id in self._cache:   # another request may have pushed it out while this one waited
            self._cache.move_to_end(match_id)
        return ctx

    async def _load(self, match_id: str) -> MatchContext:
        payload = self._store.get_match_payload(match_id)
        if payload is None:
            raise MatchExpired("match expired from the coach's storage")
        return await asyncio.to_thread(self._analyse, payload)

    def _analyse(self, payload: dict) -> MatchContext:
        match = WebhookPayload.model_validate(payload).match
        path, depth = self._settings.stockfish_path, self._settings.analysis_depth
        with stockfish(path) as engine:
            ctx = build_context(match, StockfishEvaluator(engine, depth=depth))
        return replace(ctx, evaluator=OneOffEvaluator(path, depth))


class OneOffEvaluator:
    """Starts an engine per position (~50 ms), so cached matches don't each keep a process running. Searches also
    have a time limit: a client can send positions that take far longer than the ones in a match."""

    def __init__(self, stockfish_path: str, depth: int):
        self._path = stockfish_path
        self._depth = depth

    def evaluate(self, fen: str) -> Evaluation:
        with stockfish(self._path) as engine:
            return StockfishEvaluator(engine, depth=self._depth, max_seconds=MAX_ENGINE_SECONDS).evaluate(fen)


class RateLimiter:
    """At most `limit` calls per key in any window of `seconds`. In memory, so a restart resets it."""

    def __init__(self, limit: int, seconds: float = 60.0):
        self._limit = limit
        self._seconds = seconds
        self._calls: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        # Keys without recent calls are dropped, so old tokens don't pile up.
        self._calls = {k: calls for k, calls in self._calls.items() if calls[-1] > now - self._seconds}
        calls = self._calls.setdefault(key, deque())
        while calls and calls[0] <= now - self._seconds:
            calls.popleft()
        if len(calls) >= self._limit:
            return False
        calls.append(now)
        return True


# ---------- the endpoint ----------

class McpEndpoint:
    """ASGI app for /mcp: answers 401 without a valid token, otherwise hands the request to the MCP transport."""

    def __init__(self, secret: str, public_url: str):
        self._secret = secret
        self._library: MatchLibrary | None = None
        limiter = RateLimiter(ENGINE_CALLS_PER_MINUTE)

        async def current_match() -> MatchContext:
            return await self._library.get(get_access_token().client_id)

        def check_rate() -> None:
            if not limiter.allow(get_access_token().token):
                raise ToolError(f"Rate limit reached: at most {ENGINE_CALLS_PER_MINUTE} engine calls per minute. "
                                "Try again in a minute.")

        self._server = build_server(current_match, before_engine_call=check_rate, middleware=[log_request])
        # Clients on the 2026-07-28 spec never have a session; stateless_http gives older clients the same.
        transport = self._server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True,
                                                     json_response=True, transport_security=_allowed(public_url))
        self._app = AuthContextMiddleware(transport)   # makes get_access_token() work inside the tools

    @asynccontextmanager
    async def running(self, library: MatchLibrary) -> AsyncIterator[None]:
        self._library = library
        async with self._server.session_manager.run():
            yield

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scheme, _, token = Headers(scope=scope).get("authorization", "").partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            await _unauthorized("A bearer token is required")(scope, receive, send)
            return
        try:
            granted = read_match_token(self._secret, token)
        except InvalidToken as e:
            await _unauthorized(str(e), error="invalid_token")(scope, receive, send)
            return
        # client_id is the SDK's field for who a token belongs to. Here that is a match.
        user = AuthenticatedUser(AccessToken(token=token, client_id=granted.match_id, scopes=[],
                                             expires_at=granted.expires_at))
        await self._app({**scope, "user": user}, receive, send)


def build_mcp_endpoint(settings: "Settings") -> McpEndpoint:
    return McpEndpoint(settings.mcp_token_secret.get_secret_value(), settings.public_url)


def _unauthorized(description: str, error: str | None = None) -> JSONResponse:
    """401 with the challenge from RFC 6750, which has no error code when the token is simply missing. There is no
    resource_metadata parameter: it would send clients looking for an OAuth server, and there is none."""
    challenge = 'Bearer realm="desperado-coach"'
    if error:
        challenge += f', error="{error}", error_description="{description}"'
    return JSONResponse({"error": error or "unauthorized", "error_description": description}, status_code=401,
                        headers={"WWW-Authenticate": challenge})


def _allowed(public_url: str) -> TransportSecuritySettings:
    """The spec requires checking Origin, and the SDK checks Host as well. Local use is always allowed."""
    public = urlsplit(public_url)
    return TransportSecuritySettings(
        allowed_hosts=[public.netloc, f"{public.hostname}:*", "localhost:*", "127.0.0.1:*"],
        allowed_origins=[f"{public.scheme}://{public.netloc}", "http://localhost:*", "http://127.0.0.1:*"])


async def log_request(ctx: ServerRequestContext, call_next: CallNext) -> HandlerResult:
    """One JSON log line per MCP request, without the token or any arguments."""
    if ctx.request_id is None:   # a notification, not a request
        return await call_next(ctx)
    started = time.perf_counter()
    result: HandlerResult = None
    status = "error"
    try:
        result = await call_next(ctx)
        failed = result.get("isError") if isinstance(result, dict) else getattr(result, "is_error", False)
        status = "error" if failed else "ok"
        return result
    finally:
        params = ctx.params or {}
        name = params.get("name") or params.get("uri")
        token = get_access_token()
        log.info("mcp_request %s", json.dumps({
            "matchId": token.client_id if token else None,
            "method": ctx.method[:100],                  # both are sent by the client, so they can be any length
            "name": str(name)[:100] if name else None,
            "durationMs": round((time.perf_counter() - started) * 1000),
            "resultBytes": _size(result), "status": status}))


def _size(result: HandlerResult) -> int:
    if result is None:
        return 0
    text = (result.model_dump_json(by_alias=True, exclude_none=True) if isinstance(result, BaseModel)
            else json.dumps(result, default=str))
    return len(text.encode())
