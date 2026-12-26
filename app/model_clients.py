import httpx

from app.config import Settings
from app.llm import LLMClient, RetryingLLMClient, SanitizingLLMClient
from app.llm.ollama import OllamaClient
from app.llm_metrics import MetricsLLMClient
from app.metrics import llm_telemetry
from app.rag.embeddings import EmbeddingClient, SanitizingEmbeddingClient


def create_llm_client(settings: Settings, http_client: httpx.AsyncClient) -> LLMClient:
    provider = OllamaClient(settings, http_client)
    measured = MetricsLLMClient(provider, llm_telemetry)
    retrying = RetryingLLMClient(
        measured,
        max_retries=settings.llm_max_retries,
        base_delay=settings.llm_retry_base_delay,
        max_delay=settings.llm_retry_max_delay,
        on_retry=llm_telemetry.record_retry,
    )
    return SanitizingLLMClient(retrying)


def create_embedding_client(settings: Settings) -> SanitizingEmbeddingClient:
    return SanitizingEmbeddingClient(EmbeddingClient(settings=settings))
