from time import monotonic

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send


_METRICS_PATH = "/metrics"
_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"})
_DURATION_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
    1, 2.5, 5, 10, 30, 60, 120, 300, 600,
)


class HttpMetricsMiddleware:
    def __init__(self, app: ASGIApp, requests: Counter, duration: Histogram) -> None:
        self.app = app
        self.requests = requests
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == _METRICS_PATH:
            await self.app(scope, receive, send)
            return

        start = monotonic()
        status_code: int | None = None

        async def record_response_start(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, record_response_start)
        except Exception:
            if status_code is None:
                status_code = 500
            raise
        finally:
            route = getattr(scope.get("route"), "path_format", None) or "unmatched"
            if status_code is not None and route != _METRICS_PATH:
                method = scope["method"]
                if method not in _HTTP_METHODS:
                    method = "OTHER"
                self.requests.labels(method, route, str(status_code)).inc()
                self.duration.labels(method, route, str(status_code)).observe(monotonic() - start)


def install_http_metrics(app: FastAPI, registry: CollectorRegistry | None = None) -> None:
    if registry is None:
        registry = CollectorRegistry()
    requests = Counter(
        "http_requests_total",
        "Total HTTP requests by method, route and status code.",
        ("method", "route", "status_code"),
        registry=registry,
    )
    duration = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration in seconds by method, route and status code.",
        ("method", "route", "status_code"),
        buckets=_DURATION_BUCKETS,
        registry=registry,
    )
    app.add_middleware(HttpMetricsMiddleware, requests=requests, duration=duration)

    @app.get(_METRICS_PATH, include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})
