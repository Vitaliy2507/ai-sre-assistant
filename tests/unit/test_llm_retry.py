import asyncio
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.llm import (
    AssistantMessage, LLMClient, LLMConnectionError, LLMConnectTimeoutError, LLMError,
    LLMHTTPError, LLMRequest, LLMResponse, LLMResponseError, LLMTimeoutError, RetryingLLMClient,
)

REQUEST = LLMRequest(())
RESULT = LLMResponse(AssistantMessage("ok"))


def setup_client(*effects, retries=2):
    provider = AsyncMock(spec=LLMClient)
    provider.complete.side_effect = effects
    sleep = AsyncMock()
    jitter = Mock(side_effect=lambda low, high: high / 2)
    record = Mock()
    client = RetryingLLMClient(
        provider, max_retries=retries, base_delay=1, max_delay=3,
        on_retry=record, sleep=sleep, jitter=jitter,
    )
    return client, provider.complete, sleep, jitter, record


def test_immediate_success():
    client, complete, sleep, jitter, record = setup_client(RESULT)
    assert asyncio.run(client.complete(REQUEST)) is RESULT
    complete.assert_awaited_once_with(REQUEST)
    sleep.assert_not_awaited()
    jitter.assert_not_called()
    record.assert_not_called()


@pytest.mark.parametrize("error, reason", [
    (LLMConnectionError(), "connection"), (LLMConnectTimeoutError(), "connection"),
    *[(LLMHTTPError(code), f"http_{code}") for code in (429, 500, 502, 503, 504)],
])
def test_transient_then_success(error, reason):
    client, complete, sleep, _, record = setup_client(error, RESULT)
    assert asyncio.run(client.complete(REQUEST)) is RESULT
    assert complete.await_args_list == [call(REQUEST), call(REQUEST)]
    sleep.assert_awaited_once_with(0.5)
    record.assert_called_once_with(reason)


@pytest.mark.parametrize("retries", [0, 4])
def test_exhaustion_preserves_last_error_and_caps_jitter(retries):
    errors = [LLMHTTPError(502) for _ in range(retries + 1)]
    client, complete, sleep, jitter, record = setup_client(*errors, retries=retries)
    with pytest.raises(LLMHTTPError) as caught:
        asyncio.run(client.complete(REQUEST))
    assert caught.value is errors[-1]
    assert complete.await_count == retries + 1
    assert jitter.call_args_list == [call(0, n) for n in (1, 2, 3, 3)][:retries]
    assert sleep.await_count == record.call_count == retries


@pytest.mark.parametrize("error", [
    LLMTimeoutError(), LLMResponseError(), LLMError(), RuntimeError(), ValueError(),
    asyncio.CancelledError(), *[LLMHTTPError(n) for n in (400, 401, 403, 408, 422, 501)],
])
def test_other_failures_propagate(error):
    client, complete, sleep, _, record = setup_client(error)
    with pytest.raises(type(error)) as caught:
        asyncio.run(client.complete(REQUEST))
    assert caught.value is error
    complete.assert_awaited_once()
    sleep.assert_not_awaited()
    record.assert_not_called()


def test_cancel_during_backoff():
    client, complete, sleep, _, record = setup_client(LLMConnectionError(), RESULT)
    sleep.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(client.complete(REQUEST))
    complete.assert_awaited_once()
    record.assert_not_called()


@pytest.mark.parametrize("status, minimum, expected", [
    (429, 2, 2), (503, 3, 3), (503, 0, 0.5), (500, 99, 0.5),
])
def test_retry_after_floor(status, minimum, expected):
    client, _, sleep, _, _ = setup_client(LLMHTTPError(status, minimum), RESULT)
    assert asyncio.run(client.complete(REQUEST)) is RESULT
    sleep.assert_awaited_once_with(expected)


@pytest.mark.parametrize("code", [429, 503])
def test_excessive_retry_after(code):
    error = LLMHTTPError(code, 3.01)
    client, complete, sleep, _, record = setup_client(error)
    with pytest.raises(LLMHTTPError) as caught:
        asyncio.run(client.complete(REQUEST))
    assert caught.value is error
    complete.assert_awaited_once()
    sleep.assert_not_awaited()
    record.assert_not_called()
