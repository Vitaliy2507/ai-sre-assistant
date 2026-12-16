from contextlib import asynccontextmanager
from types import SimpleNamespace

import anyio
import httpx
import pytest

from app.config import Settings
from app.rag import embeddings


@pytest.mark.parametrize("override", [False, True])
def test_embedding_base_url_excludes_userinfo_and_preserves_basic_auth(monkeypatch, override) -> None:
    url = "https://user:example-password@embed.example.org/proxy/"
    settings = Settings(
        _env_file=None, embedding_base_url="https://unused.example.org" if override else url
    )
    client = embeddings.EmbeddingClient(base_url=url if override else None, settings=settings)
    assert client.base_url == "https://embed.example.org/proxy"

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://embed.example.org/proxy/api/embed"
        assert request.headers["Authorization"] == "Basic dXNlcjpleGFtcGxlLXBhc3N3b3Jk"
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    monkeypatch.setattr(embeddings, "httpx", SimpleNamespace(
        AsyncClient=lambda **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(handle), **kwargs
        )
    ))
    assert anyio.run(client.embed, "timeout") == [1.0]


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
