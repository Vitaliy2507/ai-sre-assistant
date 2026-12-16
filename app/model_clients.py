import httpx

from app.config import Settings
from app.llm import LLMClient, SanitizingLLMClient
from app.llm.ollama import OllamaClient
from app.rag.embeddings import EmbeddingClient, SanitizingEmbeddingClient


def create_llm_client(settings: Settings, http_client: httpx.AsyncClient) -> LLMClient:
    return SanitizingLLMClient(OllamaClient(settings, http_client))


def create_embedding_client(settings: Settings) -> SanitizingEmbeddingClient:
    return SanitizingEmbeddingClient(EmbeddingClient(settings=settings))
