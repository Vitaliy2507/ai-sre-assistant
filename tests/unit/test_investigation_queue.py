import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from prometheus_client import CollectorRegistry

from app.agent import InvestigationResult, InvestigationStatus
from app.alertmanager import Alert, Notification
from app.config import Settings
from app.investigation_queue import InvestigationQueue, WebhookTelemetry


@pytest.fixture
def anyio_backend():
    return "asyncio"


pytestmark = pytest.mark.anyio


def group(*names):
    return Notification(version="4", status="firing", alerts=[
        Alert(status="firing", labels={"ai_investigation": "true", "service": name},
              fingerprint=name, startsAt="2026-01-01T00:00:00Z")
        for name in names
    ])


def pipeline(size=2, capacity=10, clock=lambda: 0, workers=1):
    settings = Settings(max_investigation_queue_size=size, investigation_dedup_capacity=capacity,
                        investigation_dedup_ttl_seconds=10, max_concurrent_investigations=workers)
    return InvestigationQueue(settings, WebhookTelemetry(CollectorRegistry()), clock)


@asynccontextmanager
async def factory():
    yield SimpleNamespace(investigate=AsyncMock(
        return_value=InvestigationResult(InvestigationStatus.COMPLETED, 1)
    ))


async def test_concurrent_duplicate_and_group_retry():
    queue = pipeline()
    results = await asyncio.gather(*(queue.submit(group("a"), factory) for _ in range(20)))
    assert sum(r.accepted for r in results) == 1
    assert sum(r.duplicate for r in results) == 19
    batch = group("a", "b", "c", "b")
    result = await queue.submit(batch, factory)
    assert (result.rejected, result.duplicate) == (2, 2)
    assert queue.queue.qsize() == len(queue.pending) == 1
    queue.start()
    await queue.queue.join()
    assert (await queue.submit(batch, factory)).accepted == 2
    await queue.close()
    assert len(queue.completed) == 3


async def test_ttl_starts_at_completion_and_protects_active_and_waiting():
    now = 0
    queue = pipeline(capacity=2, clock=lambda: now)
    started, release = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def blocked():
        started.set()
        await release.wait()
        async with factory() as investigator:
            yield investigator

    queue.start()
    await queue.submit(group("a", "b"), blocked)
    await started.wait()
    now = 50
    assert (await queue.submit(group("a", "b"), factory)).duplicate == 2
    assert (await queue.submit(group("c"), factory)).rejected == 1
    release.set()
    await queue.queue.join()
    now = 59
    assert (await queue.submit(group("a"), factory)).duplicate == 1
    assert (await queue.submit(group("c"), factory)).rejected == 1
    now = 60
    assert (await queue.submit(group("a", "c"), factory)).accepted == 2
    await queue.close()


async def test_worker_failure_isolated_and_graceful_drain(caplog):
    queue = pipeline()
    investigate = AsyncMock(side_effect=[
        RuntimeError("private-error"), InvestigationResult(InvestigationStatus.PARTIAL, 1, "private-report")
    ])

    @asynccontextmanager
    async def failing():
        yield SimpleNamespace(investigate=investigate)

    queue.start()
    await queue.submit(group("a", "b"), failing)
    await queue.close()
    assert investigate.await_count == 2
    assert "private-" not in caplog.text
    assert all(worker.done() for worker in queue.workers)
    for outcome in ("exception", "partial"):
        assert queue.metrics.results.labels(outcome)._value.get() == 1


async def test_shutdown_cancels_running_and_accounts_for_waiting():
    queue = pipeline(size=3, workers=2)
    ready = asyncio.Event()
    calls = []

    async def investigate(request):
        calls.append(request)
        if len(calls) == 2:
            ready.set()
        await asyncio.Event().wait()

    @asynccontextmanager
    async def blocked():
        yield SimpleNamespace(investigate=investigate)

    queue.start()
    await queue.submit(group("a", "b", "c"), blocked)
    await ready.wait()
    assert queue.metrics.active._value.get() == 2
    assert queue.metrics.depth._value.get() == 1
    await queue.close(grace_seconds=0)
    await asyncio.wait_for(queue.queue.join(), 1)
    assert len(calls) == 2
    assert queue.metrics.active._value.get() == queue.metrics.depth._value.get() == 0
    assert queue.metrics.results.labels("cancelled")._value.get() == 3
    assert not queue.pending
