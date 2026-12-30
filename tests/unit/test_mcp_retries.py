import asyncio
import errno
from unittest.mock import AsyncMock, Mock, call

import anyio
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, CallToolResult, ErrorData, TextContent

from app.config import Settings
from app.llm import ToolCall, ToolDefinition
from app.llm.client import ToolExecutionStatus
from app.mcp_client import MCPClient, ToolExecutor
from app.metrics import metrics_registry


@pytest.fixture
def anyio_backend():
    return "asyncio"


pytestmark = pytest.mark.anyio
CALL = ToolCall("search_logs", {})
TOOLS = [ToolDefinition(CALL.name, "", {"type": "object"})]
OK = CallToolResult(content=[TextContent(type="text", text="event")])


def retry_count(reason):
    return metrics_registry.get_sample_value("ai_mcp_retries_total", {"reason": reason}) or 0


@pytest.mark.parametrize("failures", [0, 1, 3])
async def test_success_and_cache_after_full_jitter(failures):
    client = AsyncMock(spec=MCPClient)
    client.call_tool.side_effect = [anyio.WouldBlock()] * failures + [OK]
    sleep = AsyncMock()
    jitter = Mock(side_effect=lambda low, high: high / 2)
    settings = Settings(_env_file=None, mcp_max_retries=3, mcp_retry_base_delay=0.5,
                        mcp_retry_max_delay=0.75)
    executor = ToolExecutor(client, TOOLS, settings=settings, sleep=sleep, jitter=jitter)
    before = retry_count("backpressure")
    result = await executor.execute(CALL)
    assert result.execution_status == ToolExecutionStatus.EXECUTED
    assert result.mcp_attempts == failures + 1
    cached = await executor.execute(ToolCall(CALL.name, {}))
    assert cached.execution_status == ToolExecutionStatus.CACHED
    assert cached.mcp_attempts == 0
    assert client.call_tool.await_count == failures + 1
    assert jitter.call_args_list == [call(0, cap) for cap in [0.5, 0.75, 0.75][:failures]]
    assert sleep.await_args_list == [call(delay) for delay in [0.25, 0.375, 0.375][:failures]]
    assert retry_count("backpressure") - before == failures


@pytest.mark.parametrize("retries", [0, 2])
async def test_exhausted_call_is_not_cached(retries):
    client = AsyncMock(spec=MCPClient)
    client.call_tool.side_effect = [BlockingIOError(errno.EAGAIN, "busy")] * (1 + retries) + [OK]
    sleep = AsyncMock()
    executor = ToolExecutor(client, TOOLS, settings=Settings(_env_file=None, mcp_max_retries=retries),
                            sleep=sleep, jitter=lambda low, high: low)
    failed = await executor.execute(CALL)
    assert failed.transient_exhausted and failed.is_error
    assert failed.mcp_attempts == 1 + retries
    assert sleep.await_count == retries
    assert (await executor.execute(CALL)).execution_status == ToolExecutionStatus.EXECUTED


@pytest.mark.parametrize("failure", [
    anyio.ClosedResourceError(), anyio.BrokenResourceError(), anyio.EndOfStream(),
    BrokenPipeError(), ConnectionResetError(), TimeoutError("unclassified"), ValueError(),
    McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed")),
    McpError(ErrorData(code=-32602, message="Invalid params")),
    CallToolResult(isError=True, content=[]),
])
async def test_terminal_failure(failure):
    client = AsyncMock(spec=MCPClient)
    client.call_tool.side_effect = [failure, OK]
    sleep, jitter = AsyncMock(), Mock()
    executor = ToolExecutor(client, TOOLS, sleep=sleep, jitter=jitter)
    result = await executor.execute(CALL)
    assert result.is_error and not result.transient_exhausted
    assert result.mcp_attempts == 1
    sleep.assert_not_awaited()
    jitter.assert_not_called()


async def test_attempt_timer_retries(monkeypatch):
    real_timeout = asyncio.timeout
    timers = []

    def capture(seconds):
        timers.append(real_timeout(seconds))
        return timers[-1]

    async def transport(call):
        if len(timers) == 1:
            timers[0].reschedule(asyncio.get_running_loop().time())
            await asyncio.Event().wait()
        return OK

    monkeypatch.setattr(asyncio, "timeout", capture)
    client = AsyncMock(spec=MCPClient)
    client.call_tool.side_effect = transport
    executor = ToolExecutor(client, TOOLS, sleep=AsyncMock(), jitter=lambda low, high: low)
    before = retry_count("timeout")
    result = await executor.execute(CALL)
    assert result.mcp_attempts == 2 and not result.is_error
    assert retry_count("timeout") == before + 1


async def test_external_cancellation_during_backoff():
    waiting = asyncio.Event()

    async def sleep(delay):
        waiting.set()
        await asyncio.Event().wait()

    client = AsyncMock(spec=MCPClient)
    client.call_tool.side_effect = anyio.WouldBlock()
    executor = ToolExecutor(client, TOOLS, sleep=sleep, jitter=lambda low, high: low)
    before = retry_count("backpressure")
    task = asyncio.create_task(executor.execute(CALL))
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    client.call_tool.assert_awaited_once()
    assert retry_count("backpressure") == before
