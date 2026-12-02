import httpx
from anyio import CancelScope

from app.config import Settings


class EmbeddingClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        if settings is None:
            overrides = {}
            if base_url:
                overrides["embedding_base_url"] = base_url
            if model:
                overrides["embedding_model"] = model
            settings = Settings(**overrides)

        self.base_url = (base_url or str(settings.embedding_base_url)).rstrip("/")
        self.model = model or settings.embedding_model
        self.request_timeout = settings.embedding_request_timeout

    async def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding input cannot be empty")

        with CancelScope() as cleanup:
            async with httpx.AsyncClient(timeout=self.request_timeout) as client:
                try:
                    response = await client.post(
                        f"{self.base_url}/api/embed",
                        json={
                            "model": self.model,
                            "input": text,
                        },
                    )
                    response.raise_for_status()
                    return response.json()["embeddings"][0]
                finally:
                    cleanup.shield = True
