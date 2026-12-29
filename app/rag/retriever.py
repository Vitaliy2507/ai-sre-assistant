import math
from functools import partial
from dataclasses import dataclass

from app.config import Settings
from app.model_clients import create_embedding_client
from app.rag.cache import EmbeddingCache, document_key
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
    def __init__(
        self, settings: Settings | None = None, *, cache: EmbeddingCache | None = None
    ) -> None:
        self.cache = cache
        self.settings = settings if settings is not None else Settings()
        self.embedding_client = create_embedding_client(self.settings)

    async def search(
        self,
        query: str,
        service: str | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        if top_k is None:
            top_k = self.settings.rag_top_k
        if min_score is None:
            min_score = self.settings.rag_min_similarity_score

        runbooks = [
            rb for rb in load_runbooks()
            if rb.status == "approved"
            and (service is None or rb.service == service)
        ]

        if not runbooks:
            return []

        query_vector = await self.embedding_client.embed(
            query, prefix="search_query: "
        )

        results = []

        for rb in runbooks:
            prefix = "search_document: "
            embed = partial(self.embedding_client.embed, rb.content, prefix=prefix, title=rb.title)
            if self.cache is None:
                document_vector = await embed()
            else:
                key = document_key(self.settings, rb.title, rb.content, prefix)
                document_vector = await self.cache.get(key, embed)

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
