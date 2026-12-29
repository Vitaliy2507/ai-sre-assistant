import asyncio
from unittest.mock import AsyncMock

import pytest
from prometheus_client import CollectorRegistry
from pydantic import ValidationError

from app.config import Settings
from app.rag.cache import CacheTelemetry, EmbeddingCache, document_key


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def registry():
    return CollectorRegistry()


@pytest.fixture
def cache(registry):
    return EmbeddingCache(2, CacheTelemetry(registry))


def counts(registry):
    return tuple(registry.get_sample_value("ai_rag_embedding_cache_" + name, {}) for name in (
        "hits_total", "misses_total", "coalesced_total", "evictions_total", "entries",
    ))


def test_capacity(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_CACHE_MAX_ENTRIES", raising=False)
    assert Settings(_env_file=None).rag_embedding_cache_max_entries == 1000
    for invalid in ("0", "-1", "1.5"):
        monkeypatch.setenv("RAG_EMBEDDING_CACHE_MAX_ENTRIES", invalid)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)


def test_key_includes_prefix_and_unambiguous_fields():
    settings = Settings(_env_file=None)
    key = document_key(settings, "ab", "c", "doc")
    assert key == document_key(settings, "ab", "c", "doc")
    assert key != document_key(settings, "a", "bc", "doc")
    assert key != document_key(settings, "ab", "c", "other")


@pytest.mark.anyio
async def test_lru_and_metrics(cache, registry):
    compute = AsyncMock(side_effect=[[1.], [2.], [3.], [4.]])
    results = [await cache.get(key, compute) for key in "abacab"]
    assert results == [[1.], [2.], [1.], [3.], [1.], [4.]]
    assert counts(registry) == (2, 4, 0, 2, 2)
    await cache.close()
    assert counts(registry) == (2, 4, 0, 2, 0)


@pytest.mark.anyio
async def test_singleflight_independent_keys_and_waiter_cancellation(cache, registry):
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked():
        started.set()
        await release.wait()
        return [1.]

    compute = AsyncMock(side_effect=blocked)
    first = asyncio.create_task(cache.get("a", compute))
    await started.wait()
    second = asyncio.create_task(cache.get("a", compute))
    await asyncio.sleep(0)  # Let the second waiter join before cancelling the first.
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    async with asyncio.timeout(2):
        assert await cache.get("b", AsyncMock(return_value=[2.])) == [2.]
    release.set()
    assert await second == [1.]
    assert await cache.get("a", compute) == [1.]
    compute.assert_awaited_once()
    assert counts(registry) == (1, 2, 1, 0, 2)


@pytest.mark.anyio
async def test_failure_is_shared_then_retried(cache, registry):
    compute = AsyncMock(side_effect=[ValueError("failed"), [1.]])
    errors = await asyncio.gather(cache.get("a", compute), cache.get("a", compute),
                                  return_exceptions=True)
    assert isinstance(errors[0], ValueError) and errors[0] is errors[1]
    assert counts(registry) == (0, 1, 1, 0, 0)
    assert await cache.get("a", compute) == [1.]
    assert counts(registry) == (0, 2, 1, 0, 1)


@pytest.mark.anyio
async def test_shutdown_drains_work_after_last_waiter_leaves(cache, registry):
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def blocked():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    waiter = asyncio.create_task(cache.get("a", blocked))
    await started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await cache.close()
    assert cleaned.is_set()
    assert counts(registry) == (0, 1, 0, 0, 0)
    with pytest.raises(RuntimeError):
        await cache.get("a", blocked)
