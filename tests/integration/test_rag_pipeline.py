import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.model_clients import create_embedding_client
from app.rag import embeddings, retriever as retriever_module
from app.rag.context import build_runbook_context
from app.rag.loader import Runbook
from app.rag.retriever import RunbookRetriever


def test_retriever_returns_only_relevant_approved_runbooks(monkeypatch):
    async def fake_embed(self, text):
        if text.startswith("search_query:"):
            return [1.0, 0.0]

        if "Payment Service Timeout" in text:
            return [0.8, 0.6]

        if "Kafka" in text:
            return [1.0, 0.0]

        return [0.0, 1.0]

    monkeypatch.setattr(
        "app.rag.embeddings.EmbeddingClient.embed",
        fake_embed,
    )

    retriever = RunbookRetriever()

    results = asyncio.run(
        retriever.search(
            query="Payment processing timeout",
            service="payment-service",
            min_score=0.65,
            top_k=3,
        )
    )

    assert len(results) == 1
    assert results[0].runbook.id == "RB-001"
    assert results[0].runbook.status == "approved"

def test_retriever_filters_by_service(monkeypatch):
    mock_embed = AsyncMock(return_value=[1.0, 0.0])

    monkeypatch.setattr(
        "app.rag.embeddings.EmbeddingClient.embed",
        mock_embed,
    )

    retriever = RunbookRetriever()

    results = asyncio.run(
        retriever.search(
            query="Payment processing timeout",
            service="unknown-service",
            min_score=0.65,
            top_k=3,
        )
    )

    assert results == []
    mock_embed.assert_not_called()

def test_rag_context_contains_only_approved_runbooks(monkeypatch):
    mock_embed = AsyncMock(return_value=[1.0, 0.0])

    monkeypatch.setattr(
        "app.rag.embeddings.EmbeddingClient.embed",
        mock_embed,
    )

    context = asyncio.run(
        build_runbook_context(
            query="Payment processing timeout",
            service="payment-service",
        )
    )

    assert "RB-001" in context
    assert "RB-003" not in context
    assert "Runbooks are not evidence of the current incident." in context


def test_retrieval_and_runbook_indexing_send_redacted_text(monkeypatch, caplog) -> None:
    original = "Timeout tx-123 password=example;password;value contact=sre@example.org"
    runbook = Runbook("RB-TEST", "Payment timeouts", "payment", "1", "approved", original)
    monkeypatch.setattr(retriever_module, "load_runbooks", lambda: [runbook])
    mock_http = AsyncMock(return_value=httpx.Response(200, json={"embeddings": [[1.0]]}))
    transport = httpx.MockTransport(mock_http)
    monkeypatch.setattr(
        embeddings, "httpx",
        SimpleNamespace(AsyncClient=lambda **kwargs: httpx.AsyncClient(transport=transport, **kwargs)),
    )
    settings = Settings(
        _env_file=None, embedding_base_url="https://test-user:test-password@embed.example.org"
    )
    with caplog.at_level("INFO", logger="httpx"):
        results = asyncio.run(RunbookRetriever(settings).search(original, service="payment"))

    requests = [entry.args[0] for entry in mock_http.await_args_list]
    assert all(request.url == "https://embed.example.org/api/embed" for request in requests)
    assert all(request.headers["Authorization"].startswith("Basic ") for request in requests)
    assert "test-user" not in caplog.text
    assert "test-password" not in caplog.text
    redacted = "Timeout tx-123 password=[REDACTED] contact=[EMAIL]"
    assert [json.loads(request.content)["input"] for request in requests] == [
        f"search_query: {redacted}", f"search_document: Payment timeouts\n{redacted}"
    ]
    assert len(results) == 1
    assert results[0].runbook is runbook
    assert runbook == Runbook("RB-TEST", "Payment timeouts", "payment", "1", "approved", original)


def test_embedding_factory_fails_closed_before_provider_invocation(monkeypatch) -> None:
    provider = AsyncMock()
    monkeypatch.setattr(embeddings.EmbeddingClient, "embed", provider)
    client = create_embedding_client(Settings(_env_file=None))

    with pytest.raises(ValueError, match="^Embedding input sanitization failed$"):
        asyncio.run(client.embed(
            '{"sre@example.org": 1, "ops@example.org": 2}', prefix="search_query: "
        ))

    provider.assert_not_awaited()


def test_cached_documents_follow_current_eligibility_and_embedding_inputs(monkeypatch):
    from prometheus_client import CollectorRegistry

    from app.rag.cache import CacheTelemetry, EmbeddingCache

    rb = Runbook("1", "Title", "payment", "1", "approved", "Body")
    monkeypatch.setattr(retriever_module, "load_runbooks", lambda: [rb])
    provider = AsyncMock(return_value=[1.0])
    monkeypatch.setattr(embeddings.EmbeddingClient, "embed", provider)

    async def run():
        cache = EmbeddingCache(10, CacheTelemetry(CollectorRegistry()))

        async def search(service="payment", **options):
            settings = Settings(_env_file=None, **options)
            return await RunbookRetriever(settings, cache=cache).search("query", service)

        assert await search()
        assert await search("other") == []
        rb.status = "draft"
        assert await search() == []
        rb.status = "approved"
        rb.title = "Updated"
        assert await search()
        rb.content = "Revised"
        assert await search()
        assert await search(embedding_model="other-model")
        assert await search(embedding_base_url="https://other.example.org")
        assert await search()
        await cache.close()

    asyncio.run(run())
    inputs = [call.args[0] for call in provider.await_args_list]
    assert inputs.count("search_query: query") == 6
    assert [text for text in inputs if text.startswith("search_document: ")] == [
        "search_document: Title\nBody",
        "search_document: Updated\nBody",
        *(["search_document: Updated\nRevised"] * 3),
    ]
