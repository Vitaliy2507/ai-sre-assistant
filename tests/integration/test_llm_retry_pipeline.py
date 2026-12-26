from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from prometheus_client import CollectorRegistry

from app import model_clients
from app.config import Settings
from app.llm import LLMRequest, LLMTimeoutError, RetryingLLMClient, SanitizingLLMClient, TextMessage
from app.llm.ollama import OllamaClient
from app.llm_metrics import LLMTelemetry, MetricsLLMClient


@pytest.mark.anyio
@pytest.mark.parametrize("failure, reason, status", [
    (httpx.ConnectError("unavailable"), "connection", "error"),
    (httpx.ConnectTimeout("timeout"), "connection", "timeout"),
    (httpx.Response(503, headers={"Retry-After": "4"}), "http_503", "error"),
    (httpx.Response(429, headers={"Retry-After": "4"}), "http_429", "error"),
])
async def test_factory_retries_sanitized_request_and_measures_attempts(monkeypatch, failure, reason, status):
    registry = CollectorRegistry()
    monkeypatch.setattr(model_clients, "llm_telemetry", LLMTelemetry(registry))
    handler = Mock(side_effect=[failure, httpx.Response(200, json={
        "message": {"role": "assistant", "content": "ok"}
    })])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = model_clients.create_llm_client(Settings(_env_file=None), http)
        assert isinstance(client, SanitizingLLMClient)
        retry = client._client
        assert isinstance(retry, RetryingLLMClient)
        assert isinstance(retry._client, MetricsLLMClient)
        assert isinstance(retry._client._client, OllamaClient)
        sleep = AsyncMock()
        monkeypatch.setattr(retry, "_sleep", sleep)
        monkeypatch.setattr(retry, "_jitter", lambda low, high: 0)
        result = await client.complete(LLMRequest((TextMessage("user", "password=private-value"),)))
    assert result.message.content == "ok"
    sleep.assert_awaited_once_with(0 if reason == "connection" else 4)
    first, second = handler.call_args_list
    assert first.args[0].content == second.args[0].content
    assert b"private-value" not in first.args[0].content
    assert registry.get_sample_value("ai_llm_retries_total", {"reason": reason}) == 1
    for value in (status, "success"):
        assert registry.get_sample_value("ai_llm_requests_total", {"status": value}) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout])
async def test_non_connect_timeouts_are_not_replayed(error):
    handler = Mock(side_effect=error("timeout"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = model_clients.create_llm_client(Settings(_env_file=None), http)
        with pytest.raises(LLMTimeoutError):
            await client.complete(LLMRequest(()))
    handler.assert_called_once()
