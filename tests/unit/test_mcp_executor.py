import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from mcp import ClientSession
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from app.llm import ToolCall
from app.llm.client import ToolExecutionStatus
from app.mcp_client import MCPClient, ToolExecutor, ToolRejectedError
from app.mcp_client import client as client_module


@pytest.fixture
def session() -> AsyncMock:
    session = AsyncMock(spec=ClientSession)
    session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(
                name="get_incident_context",
                description="Read incident details",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "correlation_id": {"type": "string"},
                        "service": {"type": "string"},
                    },
                    "required": ["correlation_id"],
                    "additionalProperties": False,
                },
            ),
            Tool(name="restart_service", inputSchema={"type": "object"}),
        ]
    )
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="Incident details")]
    )
    return session


async def make_executor(session: AsyncMock) -> ToolExecutor:
    client = MCPClient(session)
    return ToolExecutor(client, await client.list_tools())


def test_discovers_paginated_tools_and_only_exposes_allowlisted_tools(session: AsyncMock) -> None:
    tools = session.list_tools.return_value.tools
    session.list_tools.side_effect = [
        ListToolsResult(tools=tools[:1], nextCursor="next"),
        ListToolsResult(tools=tools[1:]),
    ]

    executor = asyncio.run(make_executor(session))

    assert [tool.name for tool in executor.tools] == ["get_incident_context"]
    assert executor.tools[0].description == "Read incident details"
    assert executor.tools[0].input_schema == tools[0].inputSchema
    assert session.list_tools.await_args.kwargs["params"].cursor == "next"


def test_duplicate_uses_cache_and_current_call_id(session: AsyncMock) -> None:
    async def run() -> None:
        executor = await make_executor(session)
        first = ToolCall("get_incident_context", {"correlation_id": "tx", "service": "payment"})
        second = ToolCall("get_incident_context", {"service": "payment", "correlation_id": "tx"})

        executed = await executor.execute(first)
        assert executed.call is first
        assert executed.execution_status is ToolExecutionStatus.EXECUTED
        assert executed.is_error is False
        cached = await executor.execute(second)
        assert cached.call_id == second.call_id != first.call_id
        assert cached.content == "Incident details"
        assert cached.execution_status is ToolExecutionStatus.CACHED
        assert cached.is_error is False
        session.call_tool.assert_awaited_once_with(first.name, first.arguments)

    asyncio.run(run())


def test_same_correlation_id_with_different_arguments_is_executed(session: AsyncMock) -> None:
    async def run() -> None:
        executor = await make_executor(session)
        for service in ("payment", "checkout"):
            result = await executor.execute(
                ToolCall("get_incident_context", {"correlation_id": "tx", "service": service})
            )
            assert result.execution_status is ToolExecutionStatus.EXECUTED
            assert result.is_error is False

    asyncio.run(run())
    assert session.call_tool.await_count == 2


def test_cache_isolation_between_investigations(session: AsyncMock) -> None:
    async def run() -> None:
        call = ToolCall("get_incident_context", {"correlation_id": "tx"})
        for _ in range(2):
            executor = await make_executor(session)
            result = await executor.execute(call)
            assert result.content == "Incident details"
            assert result.execution_status is ToolExecutionStatus.EXECUTED
            assert result.is_error is False

    asyncio.run(run())
    assert session.call_tool.await_count == 2


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("unknown", "Unknown tool"),
        ("search_logs", "Unknown tool"),
        ("restart_service", "Unauthorized tool"),
    ],
)
def test_rejects_unknown_and_unauthorized_tools(
    session: AsyncMock, name: str, message: str
) -> None:
    async def run() -> None:
        executor = await make_executor(session)
        with pytest.raises(ToolRejectedError, match=message):
            await executor.execute(ToolCall(name, {}))

    asyncio.run(run())
    session.call_tool.assert_not_awaited()


@pytest.mark.parametrize(
    "arguments",
    [{}, {"correlation_id": 1}, {"correlation_id": "tx", "unexpected": True}],
)
def test_invalid_arguments_never_reach_mcp(session: AsyncMock, arguments: dict) -> None:
    async def run() -> None:
        executor = await make_executor(session)
        call = ToolCall("get_incident_context", arguments)
        result = await executor.execute(call)
        assert result.call is call
        assert result.content.startswith("Invalid arguments")
        assert result.execution_status is ToolExecutionStatus.INVALID
        assert result.is_error is True

    asyncio.run(run())
    session.call_tool.assert_not_awaited()


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "invalid"}, id="malformed-schema"),
        pytest.param({"$ref": "#/$defs/missing"}, id="unresolvable-reference"),
    ],
)
def test_invalid_schema_never_reaches_mcp(session: AsyncMock, schema: dict) -> None:
    session.list_tools.return_value = ListToolsResult(
        tools=[Tool(name="get_incident_context", inputSchema=schema)]
    )

    async def run() -> None:
        executor = await make_executor(session)
        result = await executor.execute(ToolCall("get_incident_context", {}))
        assert result.content.startswith("Invalid input schema")
        assert result.execution_status is ToolExecutionStatus.INVALID
        assert result.is_error is True

    asyncio.run(run())
    session.call_tool.assert_not_awaited()


def test_invalid_json_never_reaches_mcp(session: AsyncMock) -> None:
    session.list_tools.return_value = ListToolsResult(
        tools=[Tool(name="get_incident_context", inputSchema={"type": "object"})]
    )

    async def run() -> None:
        executor = await make_executor(session)
        result = await executor.execute(ToolCall("get_incident_context", {"value": float("nan")}))
        assert result.content.startswith("Invalid JSON arguments")
        assert result.execution_status is ToolExecutionStatus.INVALID
        assert result.is_error is True

    asyncio.run(run())
    session.call_tool.assert_not_awaited()


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("Disconnected"),
        CallToolResult(isError=True, content=[TextContent(type="text", text="Tool failed")]),
    ],
)
def test_transport_and_tool_failures_are_retried(
    session: AsyncMock, failure: Exception | CallToolResult
) -> None:
    session.call_tool.side_effect = [failure, session.call_tool.return_value]

    async def run() -> None:
        executor = await make_executor(session)
        call = ToolCall("get_incident_context", {"correlation_id": "tx"})
        result = await executor.execute(call)
        assert result.call is call
        assert "failed" in result.content or "returned an error" in result.content
        assert result.execution_status is ToolExecutionStatus.FAILED
        assert result.is_error is True
        retried = await executor.execute(call)
        assert retried.content == "Incident details"
        assert retried.execution_status is ToolExecutionStatus.EXECUTED
        assert retried.is_error is False

    asyncio.run(run())
    assert session.call_tool.await_count == 2


def test_filter_domain_errors_are_not_cached(session: AsyncMock) -> None:
    session.list_tools.return_value = ListToolsResult(
        tools=[Tool(name="search_logs_by_filters", inputSchema={"type": "object"})]
    )
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="Error: invalid time range")]
    )

    async def run() -> None:
        executor = await make_executor(session)
        call = ToolCall("search_logs_by_filters", {})
        for _ in range(2):
            result = await executor.execute(call)
            assert result.content == "Error: invalid time range"
            assert result.execution_status is ToolExecutionStatus.FAILED
            assert result.is_error is True

    asyncio.run(run())
    assert session.call_tool.await_count == 2


@pytest.mark.parametrize("stage", ["initialize", "discovery"])
def test_connect_cleans_up_session_and_stdio_on_failure(
    session: AsyncMock, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    closed = []
    failing_method = session.initialize if stage == "initialize" else session.list_tools
    failing_method.side_effect = RuntimeError(stage)

    @asynccontextmanager
    async def stdio(params):
        try:
            yield "read", "write"
        finally:
            closed.append("stdio")

    @asynccontextmanager
    async def session_context(read, write):
        assert (read, write) == ("read", "write")
        try:
            yield session
        finally:
            closed.append("session")

    monkeypatch.setattr(client_module, "stdio_client", stdio)
    monkeypatch.setattr(client_module, "ClientSession", session_context)

    async def run() -> None:
        async with MCPClient.connect() as client:
            await client.list_tools()

    with pytest.raises(RuntimeError, match=stage):
        asyncio.run(run())
    session.initialize.assert_awaited_once()
    assert closed == ["session", "stdio"]
