import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from functools import partial

from prometheus_client import CollectorRegistry, Counter, Gauge

from app.config import Settings


def document_key(settings: Settings, title: str, content: str, prefix: str) -> str:
    # Version the fixed provider and input formatting alongside configurable inputs.
    inputs = (
        "ollama-embed-v1", str(settings.embedding_base_url), settings.embedding_model,
        title, content, prefix,
    )
    return hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()


class CacheTelemetry:
    def __init__(self, registry: CollectorRegistry) -> None:
        prefix = "ai_rag_embedding_cache_"
        self.hits = Counter(prefix + "hits_total", "Ready vectors reused.", registry=registry)
        self.misses = Counter(prefix + "misses_total", "New computations.", registry=registry)
        self.coalesced = Counter(prefix + "coalesced_total", "Joined computations.", registry=registry)
        self.evictions = Counter(prefix + "evictions_total", "LRU removals.", registry=registry)
        self.entries = Gauge(prefix + "entries", "Resident vectors.", registry=registry)


class EmbeddingCache:
    """Owned by one application event loop. State transitions never await."""

    def __init__(self, max_entries: int, metrics: CacheTelemetry) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._limit = max_entries
        self._metrics = metrics
        self._values: OrderedDict[str, list[float]] = OrderedDict()
        self._pending: dict[str, asyncio.Task[list[float]]] = {}
        self._closed = False

    async def get(self, key: str, compute: Callable[[], Awaitable[list[float]]]) -> list[float]:
        if self._closed:
            raise RuntimeError("Embedding cache is closed")
        if key in self._values:
            self._metrics.hits.inc()
            self._values.move_to_end(key)
            return self._values[key].copy()

        task = self._pending.get(key)
        if task is None:
            self._metrics.misses.inc()
            task = asyncio.create_task(self._compute(key, compute))
            self._pending[key] = task
            task.add_done_callback(partial(self._finished, key))
        else:
            self._metrics.coalesced.inc()
        return (await asyncio.shield(task)).copy()

    async def _compute(self, key: str, compute: Callable[[], Awaitable[list[float]]]) -> list[float]:
        try:
            vector = await compute()
            if not self._closed:
                self._values[key] = vector
                if len(self._values) > self._limit:
                    self._values.popitem(last=False)
                    self._metrics.evictions.inc()
                self._metrics.entries.set(len(self._values))
            return vector
        finally:
            self._pending.pop(key, None)

    def _finished(self, key: str, task: asyncio.Task[list[float]]) -> None:
        # Cancellation before the coroutine starts skips its finally block.
        if self._pending.get(key) is task:
            del self._pending[key]
        if not task.cancelled():
            task.exception()  # Observe failures even when every waiter timed out.

    async def close(self) -> None:
        self._closed = True
        tasks = list(self._pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._values.clear()
        self._metrics.entries.set(0)
