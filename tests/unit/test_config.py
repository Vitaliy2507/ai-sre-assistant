from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
        monkeypatch.delenv(field, raising=False)


def test_defaults_without_dotenv() -> None:
    settings = Settings()

    assert str(settings.llm_base_url).rstrip("/") == "http://localhost:11434"
    assert settings.llm_model == "qwen3:8b"
    assert settings.llm_request_timeout == 120.0
    assert str(settings.embedding_base_url).rstrip("/") == "http://localhost:11434"
    assert settings.embedding_model == "nomic-embed-text"
    assert settings.embedding_request_timeout == 30.0
    assert settings.max_agent_iterations == 5
    assert settings.max_agent_tool_calls == 10
    assert settings.rag_top_k == 3
    assert settings.rag_min_similarity_score == 0.65


def test_environment_overrides_all_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    overrides = {
        "LLM_BASE_URL": "https://llm.example.com/proxy/",
        "LLM_MODEL": "chat-model",
        "LLM_REQUEST_TIMEOUT": "45.5",
        "EMBEDDING_BASE_URL": "https://embeddings.example.com",
        "EMBEDDING_MODEL": "embedding-model",
        "EMBEDDING_REQUEST_TIMEOUT": "15",
        "MAX_AGENT_ITERATIONS": "7",
        "MAX_AGENT_TOOL_CALLS": "8",
        "RAG_TOP_K": "4",
        "RAG_MIN_SIMILARITY_SCORE": "0.8",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)

    settings = Settings()

    assert str(settings.llm_base_url) == "https://llm.example.com/proxy/"
    assert settings.llm_model == "chat-model"
    assert settings.llm_request_timeout == 45.5
    assert str(settings.embedding_base_url).rstrip("/") == "https://embeddings.example.com"
    assert settings.embedding_model == "embedding-model"
    assert settings.embedding_request_timeout == 15
    assert settings.max_agent_iterations == 7
    assert settings.max_agent_tool_calls == 8
    assert settings.rag_top_k == 4
    assert settings.rag_min_similarity_score == 0.8


def test_dotenv_and_environment_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text(
        "LLM_MODEL=file-model\nRAG_TOP_K=6\nUNRELATED_SETTING=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_MODEL", "environment-model")

    settings = Settings()

    assert settings.llm_model == "environment-model"
    assert settings.rag_top_k == 6


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_base_url", "localhost:11434"),
        ("embedding_base_url", "ftp://localhost"),
        ("embedding_base_url", "http://localhost?query=value"),
        ("llm_model", " "),
        ("embedding_model", ""),
        ("llm_request_timeout", "inf"),
        ("embedding_request_timeout", "0"),
        ("max_agent_iterations", "-1"),
        ("max_agent_tool_calls", "0"),
        ("max_agent_tool_calls", "-1"),
        ("max_agent_tool_calls", "1.5"),
        ("rag_top_k", "1.5"),
        ("rag_min_similarity_score", "1.01"),
        ("rag_min_similarity_score", "-1.01"),
    ],
)
def test_invalid_environment_value(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    monkeypatch.setenv(field.upper(), value)

    with pytest.raises(ValidationError) as error:
        Settings()

    assert error.value.errors()[0]["loc"] == (field,)


def test_invalid_provider_url_does_not_expose_credentials_in_error_text() -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, llm_base_url="https://u:pw-test@e.io?x=1")

    assert "Base URL must not contain a query or fragment" in str(error.value)
    assert "pw-test" not in str(error.value)


@pytest.mark.parametrize("name", [
    "MAX_INVESTIGATION_QUEUE_SIZE", "MAX_CONCURRENT_INVESTIGATIONS",
    "INVESTIGATION_DEDUP_CAPACITY", "INVESTIGATION_DEDUP_TTL_SECONDS",
])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "invalid"])
def test_invalid_webhook_settings(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_webhook_secret_is_optional_and_redacted(monkeypatch):
    assert Settings().alertmanager_webhook_token is None
    placeholder = "test-only-placeholder"
    monkeypatch.setenv("ALERTMANAGER_WEBHOOK_TOKEN", placeholder)
    settings = Settings()
    assert settings.alertmanager_webhook_token.get_secret_value() == placeholder
    assert placeholder not in repr(settings)
    assert placeholder not in settings.model_dump_json()
    with pytest.raises(ValidationError) as error:
        Settings(max_investigation_queue_size=0)
    assert placeholder not in str(error.value)


def test_retry_settings(monkeypatch):
    settings = Settings()
    assert (settings.llm_max_retries, settings.llm_retry_base_delay, settings.llm_retry_max_delay) == (2, 1, 10)
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_RETRY_BASE_DELAY", "0.5")
    monkeypatch.setenv("LLM_RETRY_MAX_DELAY", "0.5")
    settings = Settings()
    assert settings.llm_max_retries == 0
    assert settings.llm_retry_base_delay == settings.llm_retry_max_delay == 0.5


@pytest.mark.parametrize("options", [
    {"llm_max_retries": -1}, {"llm_max_retries": 1.5},
    {"llm_retry_base_delay": 11}, {"llm_retry_max_delay": 0.5},
    *[{field: value} for field in ("llm_retry_base_delay", "llm_retry_max_delay")
      for value in (0, -1, "nan", "inf")],
])
def test_invalid_retry_settings(options):
    with pytest.raises(ValidationError):
        Settings(**options)


def test_investigation_timeout_settings(monkeypatch):
    assert Settings().investigation_timeout_seconds == 300
    monkeypatch.setenv("INVESTIGATION_TIMEOUT_SECONDS", "1.25")
    assert Settings().investigation_timeout_seconds == 1.25


@pytest.mark.parametrize("value", ["0", "-1", "inf", "-inf", "nan", "invalid"])
def test_invalid_investigation_timeout(monkeypatch, value):
    monkeypatch.setenv("INVESTIGATION_TIMEOUT_SECONDS", value)
    with pytest.raises(ValidationError):
        Settings()


def test_mcp_defaults_and_environment(monkeypatch):
    s = Settings()
    assert (s.mcp_max_retries, s.mcp_attempt_timeout_seconds,
            s.mcp_retry_base_delay, s.mcp_retry_max_delay) == (2, 10, 0.5, 3)
    monkeypatch.setenv("MCP_MAX_RETRIES", "0")
    assert Settings().mcp_max_retries == 0


@pytest.mark.parametrize("overrides", [
    {"mcp_max_retries": -1}, {"mcp_max_retries": 1.5},
    {"mcp_attempt_timeout_seconds": 0}, {"mcp_attempt_timeout_seconds": float("inf")},
    {"mcp_retry_base_delay": -1}, {"mcp_retry_base_delay": float("nan")},
    {"mcp_retry_max_delay": 0}, {"mcp_retry_max_delay": float("inf")},
    {"mcp_retry_base_delay": 4}, {"mcp_retry_max_delay": 0.1},
])
def test_invalid_mcp_settings(overrides):
    with pytest.raises(ValidationError):
        Settings(**overrides)
