import httpx

from app.config import Settings
from app.llm import LLMClient, SanitizingLLMClient
from app.llm.ollama import OllamaClient
from app.llm_metrics import MetricsLLMClient
from app.metrics import llm_telemetry
from app.rag.embeddings import EmbeddingClient, SanitizingEmbeddingClient


def create_llm_client(settings: Settings, http_client: httpx.AsyncClient) -> LLMClient:
    provider = OllamaClient(settings, http_client)
    return SanitizingLLMClient(MetricsLLMClient(provider, llm_telemetry))


def create_embedding_client(settings: Settings) -> SanitizingEmbeddingClient:
    return SanitizingEmbeddingClient(EmbeddingClient(settings=settings))
