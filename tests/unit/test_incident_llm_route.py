import pytest
from fastapi.testclient import TestClient

from app.llm import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    ToolCall,
)
from app.main import app, get_llm_client


@pytest.mark.parametrize(
    ("outcome", "status", "body"),
    [
        (
            LLMResponse(AssistantMessage("Analysis")),
            200,
            {"service": "payment", "severity": "warning", "analysis": "Analysis"},
        ),
        (LLMTimeoutError(), 504, {"detail": "LLM provider timed out"}),
        (LLMResponseError(), 502, {"detail": "LLM provider request failed"}),
        (
            LLMResponse(AssistantMessage("", (ToolCall("search_logs", {}),))),
            502,
            {"detail": "LLM provider request failed"},
        ),
    ],
)
def test_analyze_incident_with_injected_llm(
    monkeypatch: pytest.MonkeyPatch,
    outcome: LLMResponse | LLMError,
    status: int,
    body: dict[str, str],
) -> None:
    class StubClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            assert request.system_instructions
            assert not request.tools
            if isinstance(outcome, LLMError):
                raise outcome
            return outcome

    def override() -> LLMClient:
        return StubClient()

    monkeypatch.setitem(app.dependency_overrides, get_llm_client, override)
    with TestClient(app) as client:
        response = client.post(
            "/incident/analyze",
            json={
                "service": "payment",
                "severity": "warning",
                "description": "Delayed confirmations",
                "duration": 3,
            },
        )

    assert response.status_code == status
    assert response.json() == body
