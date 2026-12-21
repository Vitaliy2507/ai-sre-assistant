from time import monotonic
from typing import Protocol

from anyio import get_cancelled_exc_class
from prometheus_client import CollectorRegistry, Counter, Histogram

from app.agent import InvestigationRequest, InvestigationResult


_TOOL_OUTCOMES = ("executed", "cached", "invalid", "failed", "rejected", "skipped")
_DURATION_BUCKETS = (0.01, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)
_ITERATION_BUCKETS = (0, 1, 2, 3, 5, 8, 13, 20, 50, 100)


class Investigator(Protocol):
    async def investigate(self, request: InvestigationRequest) -> InvestigationResult: ...


class InvestigationTelemetry:
    def __init__(self, registry: CollectorRegistry) -> None:
        self.investigations = Counter(
            "ai_investigations_total", "Total AI investigations by status.",
            ("status",), registry=registry,
        )
        self.duration = Histogram(
            "ai_investigation_duration_seconds", "AI investigation duration in seconds by status.",
            ("status",), buckets=_DURATION_BUCKETS, registry=registry,
        )
        self.iterations = Histogram(
            "ai_investigation_iterations", "Iterations per returned AI investigation by status.",
            ("status",), buckets=_ITERATION_BUCKETS, registry=registry,
        )
        self.tool_requests = Counter(
            "ai_tool_requests_total", "AI tool requests reported by investigations.", registry=registry,
        )
        self.tool_results = Counter(
            "ai_tool_results_total", "AI tool results reported by investigations by outcome.",
            ("outcome",), registry=registry,
        )
        self.mcp_attempts = Counter(
            "ai_mcp_attempts_total", "MCP attempts reported by investigations.", registry=registry,
        )

    def record_status(self, status: str, duration: float) -> None:
        self.investigations.labels(status).inc()
        self.duration.labels(status).observe(duration)

    def record_result(self, result: InvestigationResult, duration: float) -> None:
        status = result.status.value
        self.record_status(status, duration)
        self.iterations.labels(status).observe(result.iterations)
        metrics = result.metrics
        self.tool_requests.inc(metrics.tool_requests)
        self.mcp_attempts.inc(metrics.mcp_attempts)
        for outcome in _TOOL_OUTCOMES:
            self.tool_results.labels(outcome).inc(getattr(metrics, outcome))


class InstrumentedOrchestrator:
    def __init__(self, orchestrator: Investigator, telemetry: InvestigationTelemetry) -> None:
        self._orchestrator = orchestrator
        self._telemetry = telemetry

    async def investigate(self, request: InvestigationRequest) -> InvestigationResult:
        start = monotonic()
        try:
            result = await self._orchestrator.investigate(request)
        except get_cancelled_exc_class():
            self._telemetry.record_status("cancelled", monotonic() - start)
            raise
        except Exception:
            self._telemetry.record_status("exception", monotonic() - start)
            raise
        self._telemetry.record_result(result, monotonic() - start)
        return result
