import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
from prometheus_client.parser import text_string_to_metric_families

from app import main, model_clients
from app.agent import InvestigationRequest, InvestigationResult, InvestigationStatus
from app.agent import orchestrator
from app.config import Settings
from app.llm import DataSanitizer
from app.mcp_client import client as mcp_client_module

INCIDENT = {
    "service": "payment",
    "severity": "warning",
    "description": "Delayed confirmations",
    "duration": 3,
}
FIELD_LIMITS = {"description": 8192, "service": 253, "correlation_id": 256}


@pytest.fixture
def investigate(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    investigate = AsyncMock(
        return_value=InvestigationResult(InvestigationStatus.COMPLETED, 2, "Report")
    )

    @asynccontextmanager
    async def open_orchestrator():
        yield SimpleNamespace(investigate=investigate)

    monkeypatch.setitem(main.app.dependency_overrides, main.get_orchestrator_factory,
                        lambda: open_orchestrator)
    return investigate


@pytest.mark.parametrize("extra", [{}, {"correlation_id": None}, {"correlation_id": "tx-1"}])
def test_success_and_request_mapping(investigate: AsyncMock, extra: dict) -> None:
    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT | extra)

    assert response.status_code == 200
    assert response.json() == {
        "service": "payment",
        "severity": "warning",
        "status": "completed",
        "iterations": 2,
        "report": "Report",
    }
    investigate.assert_awaited_once_with(
        InvestigationRequest("Delayed confirmations", "payment", extra.get("correlation_id"))
    )


def test_partial_investigation_returns_report_without_internal_error(investigate: AsyncMock) -> None:
    investigate.return_value = InvestigationResult(
        InvestigationStatus.PARTIAL, 3, "Partial investigation", error="private details"
    )

    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)

    assert response.status_code == 200
    assert response.json() == {
        "service": "payment",
        "severity": "warning",
        "status": "partial",
        "iterations": 3,
        "report": "Partial investigation",
    }


@pytest.mark.parametrize(
    ("status", "code"),
    [(InvestigationStatus.FAILED, 502), (InvestigationStatus.ITERATION_LIMIT, 504)],
)
def test_incomplete_investigation(investigate: AsyncMock, status: InvestigationStatus, code: int):
    investigate.return_value = InvestigationResult(status, 3, error="private upstream details")

    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)

    assert response.status_code == code
    assert response.json() == {
        "service": "payment", "severity": "warning", "status": status, "iterations": 3,
        "report": None,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {},
        INCIDENT | {"duration": -1},
        INCIDENT | {"correlation_id": 123},
        INCIDENT | {"extra_field": "unexpected"},
        *(
            pytest.param(INCIDENT | {field: value}, id=f"{field}-{case}")
            for field, limit in FIELD_LIMITS.items()
            for case, value in (("empty", ""), ("blank", " \t\n\u2003"), ("oversized", "x" * (limit + 1)))
        ),
    ],
)
def test_validation_precedes_resource_acquisition(monkeypatch: pytest.MonkeyPatch, payload: dict):
    def open_orchestrator():
        pytest.fail("Resources opened for an invalid request")

    monkeypatch.setitem(main.app.dependency_overrides, main.get_orchestrator_factory,
                        lambda: open_orchestrator)
    with TestClient(main.app) as client:
        assert client.post("/incident/analyze", json=payload).status_code == 422


@pytest.mark.parametrize("field", FIELD_LIMITS)
@pytest.mark.parametrize("boundary", ["min", "max"])
def test_analysis_accepts_exact_field_boundaries(
    investigate: AsyncMock, field: str, boundary: str
) -> None:
    value = "é" if boundary == "min" else " " + "é" * (FIELD_LIMITS[field] - 2) + " "
    payload = INCIDENT | {field: value}

    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=payload)

    assert response.status_code == 200
    investigate.assert_awaited_once_with(
        InvestigationRequest(payload["description"], payload["service"], payload.get("correlation_id"))
    )


@pytest.mark.parametrize("field", ["service", "description"])
def test_incident_route_also_enforces_shared_field_limits(field: str) -> None:
    with TestClient(main.app) as client:
        response = client.post("/incident", json=INCIDENT | {field: "x" * (FIELD_LIMITS[field] + 1)})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_existing_routes() -> None:
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/incident", json=INCIDENT).json() == {
            "service": "payment", "severity": "warning", "analysis": "INVESTIGATE",
        }
        assert client.post("/incident", json=INCIDENT | {"correlation_id": "id"}).status_code == 422


@pytest.fixture
def resources(monkeypatch: pytest.MonkeyPatch):
    events = []
    calls = []
    handler = AsyncMock()
    monkeypatch.setattr(
        model_clients, "RetryingLLMClient",
        partial(model_clients.RetryingLLMClient, jitter=lambda low, high: low),
    )

    @asynccontextmanager
    async def stdio(params):
        events.append("stdio opened")
        try:
            yield None, None
        finally:
            await anyio.sleep(0)
            events.append("stdio closed")

    @asynccontextmanager
    async def session_context(read, write):
        session = AsyncMock()
        session.list_tools.return_value = ListToolsResult(
            tools=[Tool(name="search_logs", inputSchema={"type": "object"})]
        )

        async def call_tool(name, arguments):
            calls.append((name, arguments))
            return CallToolResult(content=[TextContent(type="text", text="Evidence")])

        session.call_tool.side_effect = call_tool
        events.append("session opened")
        try:
            yield session
        except anyio.get_cancelled_exc_class():
            # The MCP SDK can absorb cancellation while closing its task group.
            pass
        finally:
            await anyio.sleep(0)
            events.append("session closed")

    @asynccontextmanager
    async def http_client():
        events.append("HTTP opened")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            try:
                yield client
            finally:
                await anyio.sleep(0)
                events.append("HTTP closed")

    monkeypatch.setattr(mcp_client_module, "stdio_client", stdio)
    monkeypatch.setattr(mcp_client_module, "ClientSession", session_context)
    monkeypatch.setattr(main, "httpx", SimpleNamespace(AsyncClient=http_client))
    monkeypatch.setattr(main, "Settings", lambda: Settings(_env_file=None, max_agent_iterations=3))
    monkeypatch.setattr(main, "build_runbook_context", AsyncMock(return_value="Runbook"))
    return events, calls, handler


RESOURCE_EVENTS = [
    "stdio opened", "session opened", "HTTP opened",
    "HTTP closed", "session closed", "stdio closed",
]


def test_llm_investigation_and_http_metrics_share_the_application_endpoint(resources) -> None:
    _, calls, handler = resources
    arguments = {"correlation_id": "private-correlation-id"}
    handler.side_effect = [
        httpx.Response(200, json={"message": {
            "role": "assistant", "tool_calls": [
                {"function": {"name": "search_logs", "arguments": arguments}}
            ],
        }}),
        httpx.Response(200, json={"message": {"role": "assistant", "content": "Private report"}}),
    ]

    def samples(client: TestClient) -> dict:
        response = client.get("/metrics")
        return {
            (sample.name, frozenset(sample.labels.items())): sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
        }

    with TestClient(main.app) as client:
        before = samples(client)
        response = client.post("/incident/analyze", json=INCIDENT | arguments)
        assert response.status_code == 200
        assert response.json()["report"] == "Private report"
        after = samples(client)
        exposition = client.get("/metrics").text

    assert calls == [("search_logs", arguments)]
    for name, labels, increment in (
        ("http_requests_total", {"method": "POST", "route": "/incident/analyze", "status_code": "200"}, 1),
        ("ai_llm_requests_total", {"status": "success"}, 2),
        ("ai_llm_request_duration_seconds_count", {"status": "success"}, 2),
        ("ai_investigations_total", {"status": "completed"}, 1),
        ("ai_investigation_duration_seconds_count", {"status": "completed"}, 1),
        ("ai_investigation_iterations_sum", {"status": "completed"}, 2),
        ("ai_tool_requests_total", {}, 1),
        ("ai_tool_results_total", {"outcome": "executed"}, 1),
        ("ai_mcp_attempts_total", {}, 1),
    ):
        key = (name, frozenset(labels.items()))
        assert after[key] - before.get(key, 0) == increment
    assert "private-correlation-id" not in exposition
    assert "Private report" not in exposition
    assert INCIDENT["description"] not in exposition


@pytest.mark.parametrize("upstream_code", [200, 503])
def test_resources_close_after_success_and_failure(resources, upstream_code: int) -> None:
    events, _, handler = resources
    handler.return_value = httpx.Response(
        upstream_code, json={"message": {"role": "assistant", "content": "Report"}}
    )

    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)

    assert response.status_code == (200 if upstream_code == 200 else 502)
    assert events == RESOURCE_EVENTS


def test_resources_close_when_request_is_cancelled(resources) -> None:
    events, _, handler = resources
    labels = {"status": "cancelled"}
    before = main.metrics_registry.get_sample_value("ai_investigations_total", labels) or 0

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as client:
            with anyio.CancelScope() as scope:
                async def cancel_request(request):
                    scope.cancel()
                    await anyio.sleep_forever()

                handler.side_effect = cancel_request
                await client.post("/incident/analyze", json=INCIDENT)
                pytest.fail("Cancellation did not propagate")

            assert scope.cancelled_caught

    anyio.run(run)
    assert events == RESOURCE_EVENTS
    assert main.metrics_registry.get_sample_value("ai_investigations_total", labels) == before + 1


def test_setup_exception_is_sanitized_and_resources_close(resources, monkeypatch, caplog) -> None:
    events, _, _ = resources

    def broken_client(*args):
        raise RuntimeError("private internal details")

    monkeypatch.setattr(main, "create_llm_client", broken_client)
    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)

    assert response.status_code == 500
    assert response.json() == {
        "service": "payment", "severity": "warning", "status": "failed", "iterations": 0,
        "report": None,
    }
    assert events == RESOURCE_EVENTS
    assert "private internal details" not in caplog.text


def test_investigations_have_separate_history_and_tool_caches(resources) -> None:
    events, calls, handler = resources
    first_turns = []
    tool_call = {"function": {"name": "search_logs", "arguments": {"correlation_id": "tx-1"}}}

    async def complete(request):
        messages = json.loads(request.content)["messages"]
        if messages[-1]["role"] == "user":
            first_turns.append(messages)
            message = {"role": "assistant", "content": "", "tool_calls": [tool_call, tool_call]}
        else:
            assert messages[-2]["content"] == "Evidence"
            assert "Here is the cached result:" in messages[-1]["content"]
            message = {"role": "assistant", "content": "Report"}
        return httpx.Response(200, json={"message": message})

    handler.side_effect = complete
    with TestClient(main.app) as client:
        for index in range(2):
            payload = INCIDENT | {"description": f"Incident {index}", "correlation_id": "tx-1"}
            response = client.post("/incident/analyze", json=payload)
            assert response.status_code == 200
            assert response.json()["iterations"] == 2

    assert calls == [("search_logs", {"correlation_id": "tx-1"})] * 2
    assert events == RESOURCE_EVENTS * 2
    assert [len(messages) for messages in first_turns] == [2, 2]
    assert "Incident 0" in first_turns[0][-1]["content"]
    assert "Incident 1" in first_turns[1][-1]["content"]


def test_sanitization_failure_does_not_send_an_llm_request(resources, monkeypatch) -> None:
    events, calls, handler = resources

    def broken_sanitizer(self, text):
        raise ValueError("password=private-value")

    def llm_samples():
        return [
            sample
            for metric in main.metrics_registry.collect()
            if metric.name.startswith("ai_llm_")
            for sample in metric.samples
        ]

    before = llm_samples()
    monkeypatch.setattr(DataSanitizer, "sanitize_text", broken_sanitizer)
    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)

    assert response.status_code == 502
    assert response.json() == {
        "service": "payment", "severity": "warning", "status": "failed", "iterations": 1,
        "report": None,
    }
    handler.assert_not_awaited()
    assert llm_samples() == before
    assert calls == []
    assert events == RESOURCE_EVENTS


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("collision", [False, True])
def test_report_sanitization_on_public_route(resources, monkeypatch, partial, collision) -> None:
    _, calls, handler = resources
    monkeypatch.setattr(main, "Settings", lambda: Settings(
        _env_file=None, max_agent_iterations=3, max_agent_tool_calls=1
    ))
    report = (
        '{"sre@example.org": "timeout", "ops@example.org": "retry"}'
        if collision else "Timeout tx-123 password=example;value owner=sre@example.org"
    )
    arguments = {"correlation_id": "tx-123", "filter": {"password": "keep;for;mcp"}}
    diagnostic = {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {"name": "search_logs", "arguments": arguments}}],
    }

    async def complete(request):
        payload = json.loads(request.content)
        turn = handler.await_count
        if turn == 1 or (turn == 2 and partial):
            message = diagnostic
        else:
            if partial:
                assert "tools" not in payload
            assert payload["messages"][-2]["tool_calls"][0]["function"]["arguments"] == {
                "correlation_id": "tx-123", "filter": {"password": "[REDACTED]"}
            }
            message = {"role": "assistant", "content": report}
        return httpx.Response(200, json={"message": message})

    handler.side_effect = complete
    with TestClient(main.app) as client:
        response = client.post(
            "/incident/analyze", json=INCIDENT | {"description": "Timeout Bearer sample-token"}
        )

    first_request = json.loads(handler.await_args_list[0].args[0].content)
    assert "Bearer [REDACTED]" in first_request["messages"][-1]["content"]
    assert calls == [("search_logs", arguments)]
    assert response.json()["iterations"] == (3 if partial else 2)
    if collision:
        assert response.status_code == 502
        assert response.json()["status"] == "failed"
        assert response.json()["report"] is None
    else:
        assert response.status_code == 200
        assert response.json()["status"] == ("partial" if partial else "completed")
        expected = "Timeout tx-123 password=[REDACTED] owner=[EMAIL]"
        if partial:
            expected = f"Partial investigation: Tool call budget exceeded: 2 requested, limit 1.\n\n{expected}"
        assert response.json()["report"] == expected


def test_retry_after_tool_result_preserves_iteration_and_mcp_counts(resources):
    events, calls, handler = resources
    tool = {"function": {"name": "search_logs", "arguments": {"correlation_id": "tx-1"}}}
    handler.side_effect = [
        httpx.Response(200, json={"message": {"role": "assistant", "tool_calls": [tool]}}),
        httpx.Response(502),
        httpx.Response(200, json={"message": {"role": "assistant", "content": "Report"}}),
    ]
    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT | {"correlation_id": "tx-1"})

    assert response.status_code == 200
    assert response.json()["iterations"] == 2
    assert calls == [("search_logs", {"correlation_id": "tx-1"})]
    assert events == RESOURCE_EVENTS
    _, failed, retry = handler.await_args_list
    assert failed.args[0].content == retry.args[0].content
    assert json.loads(retry.args[0].content)["messages"][-1]["content"] == "Evidence"


def test_deadline_returns_504_and_closes_resources(resources, monkeypatch):
    events, calls, handler = resources
    monkeypatch.setattr(main, "Settings", lambda: Settings(
        _env_file=None, investigation_timeout_seconds=42,
    ))
    timers = []

    def capture(seconds):
        assert seconds == 42
        timers.append(asyncio.timeout(seconds))
        return timers[-1]

    monkeypatch.setattr(orchestrator, "timeout", capture)

    async def blocked(request):
        timers[-1].reschedule(asyncio.get_running_loop().time())
        await asyncio.sleep(0)
        pytest.fail("Expected cancellation")

    handler.side_effect = blocked
    with TestClient(main.app) as client:
        response = client.post("/incident/analyze", json=INCIDENT)
    assert response.status_code == 504
    assert response.json() == {
        "service": "payment", "severity": "warning", "status": "timeout",
        "iterations": 1, "report": None,
    }
    assert events == RESOURCE_EVENTS
    assert not calls


def test_document_cache_shared_across_investigations_until_shutdown(resources, monkeypatch):
    from app.rag import context, embeddings, retriever
    from app.rag.loader import Runbook

    _, _, handler = resources
    handler.side_effect = [
        httpx.Response(200, json={"message": {"role": "assistant", "content": "Report"}})
        for _ in range(3)
    ]
    monkeypatch.setattr(main, "build_runbook_context", context.build_runbook_context)
    rb = Runbook("1", "Title", "payment", "1", "approved", "Body")
    monkeypatch.setattr(retriever, "load_runbooks", lambda: [rb])
    provider = AsyncMock(return_value=[1.0])
    monkeypatch.setattr(embeddings.EmbeddingClient, "embed", provider)
    for requests in (2, 1):
        with TestClient(main.app) as client:
            for _ in range(requests):
                assert client.post("/incident/analyze", json=INCIDENT).status_code == 200
            assert "ai_rag_embedding_cache_entries 1.0" in client.get("/metrics").text
        assert main.metrics_registry.get_sample_value("ai_rag_embedding_cache_entries") == 0
    inputs = [call.args[0] for call in provider.await_args_list]
    assert sum(text.startswith("search_query: ") for text in inputs) == 3
    assert inputs.count("search_document: Title\nBody") == 2
