from typing import Annotated

from pydantic import Field, HttpUrl, SecretStr, StringConstraints, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    llm_base_url: HttpUrl = "http://localhost:11434"
    llm_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = "qwen3:8b"
    llm_request_timeout: float = Field(default=120.0, gt=0, allow_inf_nan=False)

    llm_max_retries: int = Field(default=2, ge=0)
    llm_retry_base_delay: float = Field(default=1, gt=0, allow_inf_nan=False)
    llm_retry_max_delay: float = Field(default=10, gt=0, allow_inf_nan=False)

    @field_validator("llm_retry_max_delay")
    @classmethod
    def validate_retry_limit(cls, value: float, info: ValidationInfo) -> float:
        if value < info.data.get("llm_retry_base_delay", 0):
            raise ValueError("Maximum retry delay must be at least the base delay")
        return value

    mcp_max_retries: int = Field(default=2, ge=0)
    mcp_attempt_timeout_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
    mcp_retry_base_delay: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    mcp_retry_max_delay: float = Field(default=3, gt=0, allow_inf_nan=False, validate_default=True)

    @field_validator("mcp_retry_max_delay")
    @classmethod
    def validate_mcp_retry_limit(cls, value: float, info: ValidationInfo) -> float:
        if value < info.data.get("mcp_retry_base_delay", 0):
            raise ValueError("Maximum MCP retry delay must be at least the base delay")
        return value

    embedding_base_url: HttpUrl = "http://localhost:11434"
    embedding_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = "nomic-embed-text"
    embedding_request_timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)

    investigation_timeout_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    max_agent_iterations: int = Field(default=5, gt=0)
    max_agent_tool_calls: int = Field(default=10, gt=0)
    alertmanager_webhook_token: SecretStr | None = Field(default=None, repr=False)
    max_investigation_queue_size: int = Field(default=20, gt=0)
    max_concurrent_investigations: int = Field(default=1, gt=0)
    investigation_dedup_ttl_seconds: int = Field(default=86400, gt=0)
    investigation_dedup_capacity: int = Field(default=10000, gt=0)
    rag_top_k: int = Field(default=3, gt=0)
    rag_embedding_cache_max_entries: int = Field(default=1000, gt=0)
    rag_min_similarity_score: float = Field(default=0.65, ge=-1, le=1, allow_inf_nan=False)

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def validate_base_url(cls, value: HttpUrl) -> HttpUrl:
        if value.query is not None or value.fragment is not None:
            raise ValueError("Base URL must not contain a query or fragment")
        return value

