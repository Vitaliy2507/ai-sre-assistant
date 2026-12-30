import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from prometheus_client import CollectorRegistry

from app.agent import (
    AgentOrchestrator, InvestigationMetrics, InvestigationRequest, InvestigationStatus, orchestrator,
)
from app.alertmanager import Alert, Notification
from app.config import Settings
from app.investigation_metrics import InstrumentedOrchestrator, InvestigationTelemetry
from app.investigation_queue import InvestigationQueue, WebhookTelemetry
from app.llm import (
    AssistantMessage, LLMHTTPError, LLMResponse, LLMTimeoutError, RetryingLLMClient,
    ToolCall, ToolResult,
)
from app.llm.client import ToolExecutionStatus


@pytest.fixture
def anyio_backend():
    return "asyncio"


pytestmark = pytest.mark.anyio
REQUEST = InvestigationRequest("private incident")
CALL = ToolCall("search_logs", {})
TOOLS = LLMResponse(AssistantMessage("", (CALL,)))
REPORT = LLMResponse(AssistantMessage("Report"))
EVIDENCE = ToolResult(CALL, "private evidence", execution_status=ToolExecutionStatus.EXECUTED,
                      mcp_attempted=True)


@pytest.fixture
def deadlines(monkeypatch):
    # Advance only the investigation timer. The event loop delivers real cancellation.
    timers = []

    def capture(seconds):
        assert seconds == 17
        timer = asyncio.timeout(seconds)
        timers.append(timer)
        return timer

    monkeypatch.setattr(orchestrator, "timeout", capture)
    return timers


async def expire(timers):
    timers[-1].reschedule(asyncio.get_running_loop().time())
    await asyncio.sleep(0)
    pytest.fail("Investigation did not cancel at the deadline")


def agent(llm, rag=None, discovery=None):
    executor = SimpleNamespace(tools=(), execute=AsyncMock(return_value=EVIDENCE))
    return AgentOrchestrator(
        llm, discovery or AsyncMock(return_value=executor), rag or AsyncMock(return_value=""),
        max_iterations=4, max_tool_calls=1, investigation_timeout_seconds=17,
    )


@pytest.mark.parametrize("stage, iterations", [
    ("rag", 0), ("discovery", 0), ("llm", 1), ("execution", 1),
    ("second_turn", 2), ("finalize", 3), ("retry", 1), ("backoff", 1),
])
async def test_single_deadline_across_stages(stage, iterations, deadlines):
    async def block(*args):
        await expire(deadlines)

    rag = AsyncMock(side_effect=block) if stage == "rag" else None
    executor = SimpleNamespace(tools=(), execute=AsyncMock(return_value=EVIDENCE))
    if stage == "execution":
        executor.execute.side_effect = block
    discovery = AsyncMock(return_value=executor)
    if stage == "discovery":
        discovery.side_effect = block

    async def complete(request):
        if stage in ("execution", "second_turn", "finalize") and provider.complete.await_count == 1:
            return TOOLS
        if stage == "finalize" and provider.complete.await_count == 2:
            return TOOLS
        if stage in ("retry", "backoff") and provider.complete.await_count == 1:
            raise LLMHTTPError(503)
        await expire(deadlines)

    provider = AsyncMock()
    provider.complete.side_effect = complete
    record = Mock()
    llm = RetryingLLMClient(
        provider, max_retries=2, base_delay=1, max_delay=10, on_retry=record,
        sleep=block if stage == "backoff" else AsyncMock(), jitter=lambda low, high: high,
    )
    result = await agent(llm, rag, discovery).investigate(REQUEST)
    assert len(deadlines) == 1
    assert result.status == InvestigationStatus.TIMEOUT
    assert result.iterations == iterations
    assert result.error == "Investigation deadline exceeded"
    assert result.report is None
    assert record.call_count == int(stage == "retry")
    if stage in ("second_turn", "finalize"):
        skipped = int(stage == "finalize")
        assert result.metrics == InvestigationMetrics(
            tool_requests=1 + skipped, executed=1, mcp_attempts=1, skipped=skipped,
        )
    elif stage == "execution":
        assert result.metrics.tool_requests == 1
    else:
        assert result.metrics == InvestigationMetrics()


async def test_provider_timeout_and_external_cancellation(deadlines):
    llm = AsyncMock()
    runner = agent(llm)
    llm.complete.side_effect = LLMTimeoutError("provider")
    assert (await runner.investigate(REQUEST)).status == InvestigationStatus.FAILED
    llm.complete.side_effect = TimeoutError("inner")
    with pytest.raises(TimeoutError, match="inner"):
        await runner.investigate(REQUEST)

    started = asyncio.Event()

    async def blocked(request):
        started.set()
        await asyncio.Event().wait()

    llm.complete.side_effect = blocked
    task = asyncio.create_task(runner.investigate(REQUEST))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(not timer.expired() for timer in deadlines)


async def test_worker_starts_fresh_budget_after_dequeue_and_recovers(deadlines):
    registry = CollectorRegistry()
    telemetry = InvestigationTelemetry(registry)
    queue = InvestigationQueue(
        Settings(max_concurrent_investigations=1, max_investigation_queue_size=2),
        WebhookTelemetry(registry),
    )
    closed = []

    async def complete(request):
        if not closed:
            await expire(deadlines)
        return REPORT

    llm = AsyncMock()
    llm.complete.side_effect = complete

    @asynccontextmanager
    async def factory():
        try:
            yield InstrumentedOrchestrator(agent(llm), telemetry)
        finally:
            closed.append(True)

    alerts = [Alert(status="firing", fingerprint=name, labels={"ai_investigation": "true"},
                    startsAt="2026-01-01T00:00:00Z") for name in ("a", "b")]
    notification = Notification(version="4", status="firing", alerts=alerts)
    await queue.submit(notification, factory)
    assert not deadlines
    queue.start()
    try:
        await asyncio.wait_for(queue.queue.join(), timeout=1)
        assert not queue.workers[0].done()
        assert (await queue.submit(notification, factory)).duplicate == 2
    finally:
        await queue.close(grace_seconds=0)
    assert len(closed) == len(deadlines) == 2
    assert deadlines[0].expired() and not deadlines[1].expired()
    for status in ("timeout", "completed"):
        assert registry.get_sample_value("ai_investigations_total", {"status": status}) == 1
        assert registry.get_sample_value("ai_investigation_iterations_sum", {"status": status}) == 1
        assert registry.get_sample_value("ai_background_investigations_total", {"outcome": status}) == 1


@pytest.mark.parametrize("stage", ["backoff", "second_attempt", "success"])
async def test_mcp_retries_share_deadline_and_logical_budget(stage, deadlines):
    from anyio import WouldBlock
    from mcp.types import CallToolResult, TextContent

    from app.llm import ToolDefinition
    from app.mcp_client import MCPClient, ToolExecutor
    from app.metrics import metrics_registry

    client = AsyncMock(spec=MCPClient)

    async def transport(call):
        if client.call_tool.await_count == 1:
            raise WouldBlock()
        if stage == "second_attempt":
            await expire(deadlines)
        if client.call_tool.await_count == 2:
            raise WouldBlock()
        return CallToolResult(content=[TextContent(type="text", text="event")])

    async def sleep(delay):
        if stage == "backoff":
            await expire(deadlines)

    client.call_tool.side_effect = transport
    executor = ToolExecutor(
        client, [ToolDefinition(CALL.name, "", {})], sleep=sleep, jitter=lambda low, high: low,
        settings=Settings(_env_file=None, mcp_max_retries=2),
    )
    llm = AsyncMock()
    llm.complete.side_effect = [TOOLS, REPORT]
    registry = CollectorRegistry()
    runner = InstrumentedOrchestrator(
        agent(llm, discovery=AsyncMock(return_value=executor)), InvestigationTelemetry(registry)
    )

    def retries():
        return metrics_registry.get_sample_value("ai_mcp_retries_total", {"reason": "backpressure"}) or 0

    before = retries()
    result = await runner.investigate(REQUEST)
    attempts = {"backoff": 1, "second_attempt": 2, "success": 3}[stage]
    success = stage == "success"
    assert result.status == (InvestigationStatus.COMPLETED if success else InvestigationStatus.TIMEOUT)
    assert result.iterations == (2 if success else 1)
    assert result.metrics == InvestigationMetrics(
        tool_requests=1, mcp_attempts=attempts, executed=int(success), failed=int(not success)
    )
    assert registry.get_sample_value("ai_tool_requests_total") == 1
    assert registry.get_sample_value("ai_mcp_attempts_total") == attempts
    outcome = "executed" if success else "failed"
    assert registry.get_sample_value("ai_tool_results_total", {"outcome": outcome}) == 1
    assert retries() - before == attempts - 1
    assert client.call_tool.await_count == attempts
