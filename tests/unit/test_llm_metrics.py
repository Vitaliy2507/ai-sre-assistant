import asyncio
from unittest.mock import AsyncMock

import pytest
from prometheus_client import CollectorRegistry

from app import llm_metrics
from app.llm import (
    AssistantMessage, LLMClient, LLMHTTPError, LLMRequest, LLMResponse,
    LLMResponseError, LLMTimeoutError, TextMessage,
)
from app.llm_metrics import LLMTelemetry, MetricsLLMClient


def test_repeated_completions_preserve_messages_and_measure_each_call(monkeypatch) -> None:
    registry = CollectorRegistry()
    provider = AsyncMock(spec=LLMClient)
    response = LLMResponse(AssistantMessage("private response"))
    provider.complete.return_value = response
    client = MetricsLLMClient(provider, LLMTelemetry(registry))
    request = LLMRequest((TextMessage("user", "private prompt"),))
    times = iter((1, 381, 400, 410))
    monkeypatch.setattr(llm_metrics, "monotonic", lambda: next(times))

    async def run() -> None:
        assert await client.complete(request) is response
        assert await client.complete(request) is response

    asyncio.run(run())
    assert provider.complete.await_count == 2
    assert all(call.args[0] is request for call in provider.complete.await_args_list)
    labels = {"status": "success"}
    assert registry.get_sample_value("ai_llm_requests_total", labels) == 2
    assert registry.get_sample_value("ai_llm_request_duration_seconds_count", labels) == 2
    assert registry.get_sample_value("ai_llm_request_duration_seconds_sum", labels) == 390
    for bound, count in (("5.0", 0), ("10.0", 1), ("300.0", 1), ("600.0", 2), ("+Inf", 2)):
        assert registry.get_sample_value(
            "ai_llm_request_duration_seconds_bucket", labels | {"le": bound}
        ) == count


@pytest.mark.parametrize(("error", "status"), [
    (LLMTimeoutError("private timeout"), "timeout"),
    (LLMHTTPError(503), "error"),
    (LLMResponseError("private response"), "error"),
    (RuntimeError("private error"), "error"),
    (asyncio.CancelledError(), "cancelled"),
])
def test_failure_is_measured_once_and_propagated(error, status, monkeypatch) -> None:
    registry = CollectorRegistry()
    provider = AsyncMock(spec=LLMClient)
    provider.complete.side_effect = error
    client = MetricsLLMClient(provider, LLMTelemetry(registry))
    request = LLMRequest(())
    times = iter((10, 12.5))
    monkeypatch.setattr(llm_metrics, "monotonic", lambda: next(times))

    with pytest.raises(type(error)) as raised:
        asyncio.run(client.complete(request))

    assert raised.value is error
    provider.complete.assert_awaited_once_with(request)
    labels = {"status": status}
    assert registry.get_sample_value("ai_llm_requests_total", labels) == 1
    assert registry.get_sample_value("ai_llm_request_duration_seconds_count", labels) == 1
    assert registry.get_sample_value("ai_llm_request_duration_seconds_sum", labels) == 2.5
    for metric in registry.collect():
        for sample in metric.samples:
            assert sample.labels["status"] == status
            assert sample.labels.keys() <= {"status", "le"}
