import asyncio

from app.rag.retriever import RunbookRetriever
from app.rag.context import build_runbook_context
from unittest.mock import AsyncMock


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
        "app.rag.retriever.EmbeddingClient.embed",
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
        "app.rag.retriever.EmbeddingClient.embed",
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
        "app.rag.retriever.EmbeddingClient.embed",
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