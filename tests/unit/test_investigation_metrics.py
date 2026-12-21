import asyncio
from unittest.mock import AsyncMock

import pytest
from prometheus_client import CollectorRegistry

from app.agent import InvestigationMetrics, InvestigationRequest, InvestigationResult, InvestigationStatus
from app import investigation_metrics
from app.investigation_metrics import InstrumentedOrchestrator, InvestigationTelemetry, Investigator


@pytest.mark.parametrize("status", list(InvestigationStatus))
def test_counts_each_returned_result_and_preserves_it(status, monkeypatch) -> None:
    registry = CollectorRegistry()
    delegate = AsyncMock(spec=Investigator)
    counters = InvestigationMetrics(
        tool_requests=21, executed=1, cached=2, invalid=3, failed=4, rejected=5, skipped=6,
        mcp_attempts=5,
    )
    result = InvestigationResult(status, iterations=4, metrics=counters)
    delegate.investigate.return_value = result
    orchestrator = InstrumentedOrchestrator(delegate, InvestigationTelemetry(registry))
    request = InvestigationRequest("private incident", "private service", "private ID")
    times = iter((1.0, 381.0, 400.0, 410.0))
    monkeypatch.setattr(investigation_metrics, "monotonic", lambda: next(times))

    async def run() -> None:
        assert await orchestrator.investigate(request) is result
        assert await orchestrator.investigate(request) is result

    asyncio.run(run())
    assert [call.args for call in delegate.investigate.await_args_list] == [(request,), (request,)]
    labels = {"status": status.value}
    assert registry.get_sample_value("ai_investigations_total", labels) == 2
    assert registry.get_sample_value("ai_investigation_duration_seconds_count", labels) == 2
    assert registry.get_sample_value("ai_investigation_duration_seconds_sum", labels) == 390
    assert registry.get_sample_value(
        "ai_investigation_duration_seconds_bucket", labels | {"le": "600.0"}
    ) == 2
    assert registry.get_sample_value("ai_investigation_iterations_count", labels) == 2
    assert registry.get_sample_value("ai_investigation_iterations_sum", labels) == 8
    assert registry.get_sample_value("ai_tool_requests_total") == 42
    assert registry.get_sample_value("ai_mcp_attempts_total") == 10
    for outcome, count in {
        "executed": 2, "cached": 4, "invalid": 6, "failed": 8, "rejected": 10, "skipped": 12,
    }.items():
        assert registry.get_sample_value("ai_tool_results_total", {"outcome": outcome}) == count


@pytest.mark.parametrize(
    ("error", "status"),
    [(RuntimeError("private error"), "exception"), (asyncio.CancelledError(), "cancelled")],
)
def test_aborted_investigation_propagates_error_and_records_only_status_and_duration(
    error, status
) -> None:
    registry = CollectorRegistry()
    delegate = AsyncMock(spec=Investigator)
    delegate.investigate.side_effect = error
    orchestrator = InstrumentedOrchestrator(delegate, InvestigationTelemetry(registry))
    request = InvestigationRequest("private incident")

    with pytest.raises(type(error)) as raised:
        asyncio.run(orchestrator.investigate(request))

    assert raised.value is error
    delegate.investigate.assert_awaited_once_with(request)
    labels = {"status": status}
    assert registry.get_sample_value("ai_investigations_total", labels) == 1
    assert registry.get_sample_value("ai_investigation_duration_seconds_count", labels) == 1
    assert registry.get_sample_value("ai_investigation_iterations_count", labels) is None
    assert registry.get_sample_value("ai_tool_requests_total") == 0
    assert registry.get_sample_value("ai_mcp_attempts_total") == 0
    assert all(not metric.samples for metric in registry.collect() if metric.name == "ai_tool_results")
