import math
from dataclasses import dataclass

from app.rag.embeddings import EmbeddingClient
from app.rag.loader import Runbook, load_runbooks


@dataclass
class SearchResult:
    runbook: Runbook
    score: float


def cosine_similarity(
    a: list[float],
    b: list[float],
) -> float:

    if len(a) != len(b):
        raise ValueError("Vector dimensions mismatch")

    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


class RunbookRetriever:
    def __init__(self):
        self.embedding_client = EmbeddingClient()

    async def search(
        self,
        query: str,
        service: str | None = None,
        top_k: int = 3,
        min_score: float = 0.65,
    ) -> list[SearchResult]:

        runbooks = [
            rb for rb in load_runbooks()
            if rb.status == "approved"
            and (service is None or rb.service == service)
        ]

        if not runbooks:
            return []

        query_vector = await self.embedding_client.embed(
            f"search_query: {query}"
        )

        results = []

        for rb in runbooks:
            document_vector = await self.embedding_client.embed(
                f"search_document: {rb.title}\n{rb.content}"
            )

            score = cosine_similarity(
                query_vector,
                document_vector,
            )
            if score >= min_score:
                results.append(
                    SearchResult(runbook=rb, score=score)
                )

        results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return results[:top_k]