from typing import Annotated

from pydantic import Field, HttpUrl, StringConstraints, field_validator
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

    embedding_base_url: HttpUrl = "http://localhost:11434"
    embedding_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = "nomic-embed-text"
    embedding_request_timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)

    max_agent_iterations: int = Field(default=5, gt=0)
    max_agent_tool_calls: int = Field(default=10, gt=0)
    rag_top_k: int = Field(default=3, gt=0)
    rag_min_similarity_score: float = Field(default=0.65, ge=-1, le=1, allow_inf_nan=False)

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def validate_base_url(cls, value: HttpUrl) -> HttpUrl:
        if value.query is not None or value.fragment is not None:
            raise ValueError("Base URL must not contain a query or fragment")
        return value

