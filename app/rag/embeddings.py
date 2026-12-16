from typing import Protocol

import httpx
from anyio import CancelScope
from httpx import HTTPError, URL

from app.config import Settings
from app.llm import DataSanitizer
from app.provider_http import split_url_auth


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class SanitizingEmbeddingClient:
    def __init__(
        self, client: EmbeddingProvider, sanitizer: DataSanitizer | None = None
    ) -> None:
        self._client = client
        self._sanitizer = sanitizer if sanitizer is not None else DataSanitizer()

    async def embed(
        self, text: str, *, prefix: str = "", title: str | None = None
    ) -> list[float]:
        try:
            sanitized = self._sanitizer.sanitize_text(text)
            if title is not None:
                sanitized = f"{self._sanitizer.sanitize_text(title)}\n{sanitized}"
            sanitized = self._sanitizer.sanitize_text(prefix) + sanitized
        except Exception:
            raise ValueError("Embedding input sanitization failed") from None
        return await self._client.embed(sanitized)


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

        endpoint, self._auth = split_url_auth(base_url or str(settings.embedding_base_url))
        self.base_url = str(endpoint).rstrip("/")
        self.model = model or settings.embedding_model
        self.request_timeout = settings.embedding_request_timeout
        self._url = URL(f"{self.base_url}/api/embed")

    async def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding input cannot be empty")

        with CancelScope() as cleanup:
            async with httpx.AsyncClient(timeout=self.request_timeout) as client:
                try:
                    auth = {"auth": self._auth} if self._auth is not None else {}
                    response = await client.post(
                        self._url,
                        json={
                            "model": self.model,
                            "input": text,
                        },
                        **auth,
                    )
                    response.raise_for_status()
                    return response.json()["embeddings"][0]
                except HTTPError:
                    raise ValueError("Embedding provider request failed") from None
                finally:
                    cleanup.shield = True
