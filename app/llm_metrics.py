from time import monotonic

from anyio import get_cancelled_exc_class
from prometheus_client import CollectorRegistry, Counter, Histogram

from app.llm import LLMClient, LLMRequest, LLMResponse, LLMTimeoutError


_DURATION_BUCKETS = (0.01, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


class LLMTelemetry:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.requests = Counter(
            "ai_llm_requests_total", "Total LLM requests by status.",
            ("status",), registry=registry,
        )
        self.retries = Counter(
            "ai_llm_retries_total", "Additional LLM attempts by preceding failure.",
            ("reason",), registry=registry,
        )
        self.duration = Histogram(
            "ai_llm_request_duration_seconds", "LLM request duration in seconds by status.",
            ("status",), buckets=_DURATION_BUCKETS, registry=registry,
        )

    def record_retry(self, reason: str) -> None:
        self.retries.labels(reason).inc()

    def record(self, status: str, duration: float) -> None:
        self.requests.labels(status).inc()
        self.duration.labels(status).observe(duration)


class MetricsLLMClient:
    def __init__(self, client: LLMClient, telemetry: LLMTelemetry) -> None:
        self._client = client
        self._telemetry = telemetry

    async def complete(self, request: LLMRequest) -> LLMResponse:
        start = monotonic()
        status = "error"
        try:
            response = await self._client.complete(request)
            status = "success"
            return response
        except LLMTimeoutError:
            status = "timeout"
            raise
        except get_cancelled_exc_class():
            status = "cancelled"
            raise
        finally:
            self._telemetry.record(status, monotonic() - start)
