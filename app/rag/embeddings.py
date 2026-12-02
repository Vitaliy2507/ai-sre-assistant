import os

import httpx


class EmbeddingClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.base_url = (
            base_url
            or os.getenv("EMBEDDING_BASE_URL", "http://localhost:11434")
        ).rstrip("/")

        self.model = model or os.getenv(
            "EMBEDDING_MODEL", "nomic-embed-text"
        )

    async def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding input cannot be empty")

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": text,
                },
            )

            response.raise_for_status()

            return response.json()["embeddings"][0]