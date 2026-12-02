from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import pytest

from app.config import Settings
from app.rag import embeddings


def test_embedding_client_closes_on_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = False

    async def run() -> None:
        nonlocal closed
        client = embeddings.EmbeddingClient(settings=Settings(_env_file=None))

        with anyio.CancelScope() as scope:
            async def post(*args, **kwargs):
                scope.cancel()
                await anyio.sleep_forever()

            @asynccontextmanager
            async def http_client(**kwargs):
                nonlocal closed
                try:
                    yield SimpleNamespace(post=post)
                finally:
                    await anyio.sleep(0)
                    closed = True

            monkeypatch.setattr(embeddings, "httpx", SimpleNamespace(AsyncClient=http_client))
            await client.embed("Investigate delays")
            pytest.fail("Cancellation did not propagate")

        assert scope.cancelled_caught

    anyio.run(run)
    assert closed
