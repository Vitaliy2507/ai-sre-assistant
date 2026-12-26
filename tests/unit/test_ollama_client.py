import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from app.config import Settings
from app.llm import (
    AssistantMessage,
    LLMHTTPError,
    LLMInvalidToolCall,
    LLMRequest,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    TextMessage,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from app.llm.ollama import OllamaClient


def complete(
    handler: Callable[[httpx.Request], httpx.Response],
    request: LLMRequest | None = None,
    settings: Settings | None = None,
) -> LLMResponse:
    async def run() -> LLMResponse:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await OllamaClient(
                settings or Settings(_env_file=None), http
            ).complete(request or LLMRequest(messages=[TextMessage("user", "Investigate")]))

    return asyncio.run(run())


def test_text_response_and_system_instructions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is False
        assert "tools" not in payload
        assert payload["messages"] == [
            {"role": "system", "content": "Use evidence"},
            {"role": "user", "content": "Investigate"},
        ]
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "Analysis"}}
        )

    response = complete(
        handler,
        LLMRequest(
            messages=[TextMessage("user", "Investigate")],
            system_instructions="Use evidence",
        ),
    )
    assert response == LLMResponse(AssistantMessage("Analysis"))


@pytest.mark.parametrize("names", [("search_logs",), ("search_logs", "get_context")])
def test_tool_calls_preserve_arguments_and_order(names: tuple[str, ...]) -> None:
    schema = {"type": "object", "properties": {"service": {"type": "string"}}}
    tools = [ToolDefinition(name, "Read diagnostics", schema) for name in names]
    arguments = {"service": "payment", "filters": ["error", {"recent": True}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": name, "description": "Read diagnostics", "parameters": schema
                },
            }
            for name in names
        ]
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "thinking": "Need diagnostics",
                    "tool_calls": [
                        {"function": {"name": name, "arguments": arguments}}
                        for name in names
                    ],
                }
            },
        )

    response = complete(handler, LLMRequest([TextMessage("user", "Investigate")], tools=tools))

    assert response.message.content == ""
    assert response.message.reasoning == "Need diagnostics"
    assert [(call.name, call.arguments) for call in response.message.tool_calls] == [
        (name, arguments) for name in names
    ]


def test_identical_calls_get_distinct_ids_and_keep_provider_id() -> None:
    function = {"name": "search_logs", "arguments": {"service": "payment"}}
    response = complete(
        lambda request: httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "provider-call", "function": function},
                        {"function": function},
                        {"function": function},
                    ],
                }
            },
        )
    )

    calls = response.message.tool_calls
    assert [call.name for call in calls] == ["search_logs"] * 3
    assert [call.arguments for call in calls] == [function["arguments"]] * 3
    assert calls[0].call_id == "provider-call"
    assert all(call.call_id for call in calls)
    assert len({call.call_id for call in calls}) == 3


def test_tool_results_and_assistant_history_are_sent_in_order() -> None:
    first = ToolCall("search_logs", {"service": "payment"}, call_id="provider-call")
    second = ToolCall("search_logs", {"service": "payment"})
    results = [ToolResult(first, "Log output"), ToolResult(second, "Cached log output")]
    assert [result.call_id for result in results] == [first.call_id, second.call_id]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["messages"] == [
            {"role": "user", "content": "Investigate"},
            {
                "role": "assistant",
                "content": "",
                "thinking": "Need diagnostics",
                "tool_calls": [
                    {"function": {"name": "search_logs", "arguments": {"service": "payment"}}},
                    {"function": {"name": "search_logs", "arguments": {"service": "payment"}}},
                ],
            },
            {"role": "tool", "content": "Log output"},
            {"role": "tool", "content": "Cached log output"},
        ]
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "Final analysis"}}
        )

    response = complete(
        handler,
        LLMRequest([
            TextMessage("user", "Investigate"),
            AssistantMessage("", (first, second), "Need diagnostics"),
            *results,
        ]),
    )
    assert response.message.content == "Final analysis"


def test_http_error() -> None:
    with pytest.raises(LLMHTTPError) as error:
        complete(lambda request: httpx.Response(503, text="Unavailable"))
    assert error.value.status_code == 503


def test_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    with pytest.raises(LLMTimeoutError):
        complete(handler)


@pytest.mark.parametrize(
    "body",
    [b"not JSON", b"[]", b"{}", b'{"message":{"role":"assistant","content":12}}'],
)
def test_malformed_response(body: bytes) -> None:
    with pytest.raises(LLMResponseError):
        complete(lambda request: httpx.Response(200, content=body))


@pytest.mark.parametrize("content", ["", " \t\n"])
def test_empty_final_response_is_rejected(content: str) -> None:
    with pytest.raises(LLMResponseError, match="neither text nor tool calls"):
        complete(
            lambda request: httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "thinking": "Reasoning alone is insufficient",
                        "tool_calls": [],
                    }
                },
            )
        )


@pytest.mark.parametrize(
    "calls",
    [
        {},
        [None],
        [{"function": {"name": " ", "arguments": {}}}],
        [{"function": {"name": "search_logs", "arguments": "not an object"}}],
        [{"function": {"name": "search_logs"}}],
        [{"id": 123, "function": {"name": "search_logs", "arguments": {}}}],
        [
            {"id": "duplicate", "function": {"name": "search_logs", "arguments": {}}},
            {"id": "duplicate", "function": {"name": "get_context", "arguments": {}}},
        ],
    ],
)
def test_invalid_tool_call(calls: object) -> None:
    with pytest.raises(LLMInvalidToolCall):
        complete(
            lambda request: httpx.Response(
                200, json={"message": {"role": "assistant", "tool_calls": calls}}
            )
        )


def test_configuration_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.com/proxy/")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT", "7.5")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://llm.example.com/proxy/api/chat"
        assert json.loads(request.content)["model"] == "custom-model"
        assert request.extensions["timeout"]["read"] == 7.5
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "OK"}})

    assert complete(handler, settings=Settings(_env_file=None)).message.content == "OK"


def test_provider_url_credentials_are_sent_as_auth_and_excluded_from_logs(caplog) -> None:
    settings = Settings(
        _env_file=None, llm_base_url="https://test-user:test-password@llm.example.com"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://llm.example.com/api/chat"
        assert request.headers["Authorization"].startswith("Basic ")
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "OK"}})

    with caplog.at_level("INFO", logger="httpx"):
        assert complete(handler, settings=settings).message.content == "OK"
    assert "test-user" not in caplog.text
    assert "test-password" not in caplog.text


@pytest.mark.parametrize("header, expected", [
    ("5", 5), ("Wed, 21 Oct 2015 07:28:00 GMT", 5),
    ("Wed, 21 Oct 2015 07:27:00 GMT", 0), ("invalid", None), ("-1", None),
])
def test_retry_after_parsing(header, expected):
    from datetime import datetime, timezone
    from app.llm.ollama import _retry_after

    assert _retry_after(header, datetime(2015, 10, 21, 7, 27, 55, tzinfo=timezone.utc)) == expected
