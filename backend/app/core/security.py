"""Security helpers: API key authentication, sliding-window rate limiting, and response headers."""

from __future__ import annotations

from collections import defaultdict, deque
import hmac
import threading
import time
from typing import Callable, Deque, Dict, Optional

from fastapi import HTTPException, Request, Response, WebSocket
from fastapi.responses import JSONResponse

from app.core.config import settings


def extract_api_key(headers, query_params=None) -> str:
    """Extract an API key from X-API-Key, Authorization Bearer, or optional query params."""
    key = (headers.get("x-api-key") or "").strip()
    if key:
        return key
    auth = (headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if query_params is not None:
        return (query_params.get("api_key") or "").strip()
    return ""


def _is_valid_key(candidate: str, expected: str) -> bool:
    return bool(candidate) and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def _client_ip(request: Request) -> str:
    forwarded = (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding 60-second request limiter."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int, now: Optional[float] = None) -> bool:
        if limit <= 0:
            return True
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(ts)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter(window_seconds=60)


_PUBLIC_AUTH_PATHS = frozenset({"/api/auth/login", "/api/auth/register", "/api/auth/google", "/api/auth/providers"})


async def api_key_middleware(request: Request, call_next: Callable) -> Response:
    """Enforce API key or valid signed session Bearer auth on /api/* endpoints when configured or in production."""
    path = request.url.path
    if request.method == "OPTIONS" or not path.startswith("/api") or path == "/api/health" or path in _PUBLIC_AUTH_PATHS:
        return await call_next(request)

    expected = settings.API_KEY.strip()
    if settings.is_production and not expected:
        return JSONResponse(status_code=503, content={"detail": "Server authentication is not configured."})

    if expected:
        provided = extract_api_key(request.headers)
        if _is_valid_key(provided, expected):
            return await call_next(request)
        if provided.startswith("surv."):
            from app.core.auth import verify_session_token
            if verify_session_token(provided) is not None:
                return await call_next(request)
        return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key."})

    return await call_next(request)


async def verify_ws_api_key(websocket: WebSocket) -> bool:
    """Validate API key on WebSocket upgrades; closes with 1008 if unauthorized."""
    expected = settings.API_KEY.strip()
    if settings.is_production and not expected:
        await websocket.close(code=1008)
        return False
    if expected:
        provided = extract_api_key(websocket.headers, websocket.query_params)
        if not _is_valid_key(provided, expected):
            await websocket.close(code=1008)
            return False
    return True


def require_admin_routes() -> None:
    """Block internal admin/training/system endpoints in production unless explicitly enabled."""
    if settings.is_production and not settings.ENABLE_ADMIN_ROUTES:
        raise HTTPException(status_code=403, detail="Admin endpoints are disabled in production.")


async def rate_limit_middleware(request: Request, call_next: Callable) -> Response:
    """Apply per-IP sliding window limits on /api/* with tighter bounds on inference routes."""
    path = request.url.path
    if request.method == "OPTIONS" or not path.startswith("/api") or path == "/api/health":
        return await call_next(request)

    ip = _client_ip(request)
    is_inference = path.startswith("/api/inference/")
    bucket = f"{'inf' if is_inference else 'gen'}:{ip}"
    limit = settings.INFERENCE_RATE_LIMIT_PER_MINUTE if is_inference else settings.RATE_LIMIT_PER_MINUTE
    if not rate_limiter.allow(bucket, limit):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again shortly."},
            headers={"Retry-After": "60"},
        )
    return await call_next(request)


async def security_headers_middleware(request: Request, call_next: Callable) -> Response:
    """Attach defensive HTTP security headers to all responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path.startswith("/api"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response
