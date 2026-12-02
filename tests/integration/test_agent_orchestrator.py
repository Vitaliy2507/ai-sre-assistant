import asyncio
from functools import partial
from unittest.mock import AsyncMock

import pytest
from mcp import ClientSession
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from app.agent import AgentOrchestrator, InvestigationRequest, InvestigationStatus
from app.llm import AssistantMessage, LLMResponse, LLMTimeoutError, ToolCall, ToolResult
from app.mcp_client import MCPClient, ToolExecutor


@pytest.fixture
def dependencies() -> tuple[AsyncMock, AsyncMock, AsyncMock]:
    llm = AsyncMock()
    session = AsyncMock(spec=ClientSession)
    session.list_tools.return_value = ListToolsResult(
        tools=[
            Tool(name="search_logs", inputSchema={"type": "object"}),
            Tool(name="get_incident_context", inputSchema={"type": "object"}),
            Tool(name="restart_service", inputSchema={"type": "object"}),
        ]
    )
    session.call_tool.return_value = CallToolResult(
        content=[TextContent(type="text", text="Evidence")]
    )
    rag = AsyncMock(return_value="Relevant runbook")
    return llm, session, rag


def build_agent(
    llm: AsyncMock, session: AsyncMock, rag: AsyncMock, max_iterations: int = 3
) -> AgentOrchestrator:
    return AgentOrchestrator(
        llm, partial(ToolExecutor.discover, MCPClient(session)), rag, max_iterations
    )


def test_direct_report_with_rag_and_only_permitted_tools(dependencies) -> None:
    llm, session, rag = dependencies
    llm.complete.return_value = LLMResponse(AssistantMessage("Evidence-based report"))

    result = asyncio.run(
        build_agent(*dependencies).investigate(
            InvestigationRequest("Payment confirmations are pending", "payment", "tx-1")
        )
    )

    assert result.status == InvestigationStatus.COMPLETED
    assert result.iterations == 1
    assert result.report == "Evidence-based report"
    rag.assert_awaited_once_with("Payment confirmations are pending", "payment")
    session.list_tools.assert_awaited_once()
    session.call_tool.assert_not_awaited()
    request = llm.complete.await_args.args[0]
    assert [tool.name for tool in request.tools] == ["search_logs", "get_incident_context"]
    assert "Never declare a root cause without sufficient evidence" in request.system_instructions
    for text in (
        "Payment confirmations are pending",
        "Service: payment",
        "Correlation ID: tx-1",
        "Reference knowledge base documents:\nRelevant runbook",
    ):
        assert text in request.messages[0].content


@pytest.mark.parametrize("names", [("search_logs",), ("search_logs", "get_incident_context")])
def test_tool_results_follow_assistant_in_call_order(dependencies, names: tuple[str, ...]) -> None:
    llm, session, _ = dependencies
    calls = tuple(ToolCall(name, {"correlation_id": "tx-1"}) for name in names)
    assistant = AssistantMessage("", calls)
    llm.complete.side_effect = [LLMResponse(assistant), LLMResponse(AssistantMessage("Report"))]

    result = asyncio.run(build_agent(*dependencies).investigate(InvestigationRequest("Delay")))

    assert result.status == InvestigationStatus.COMPLETED
    assert result.iterations == 2
    first, second = [entry.args[0] for entry in llm.complete.await_args_list]
    assert len(first.messages) == 1
    assert "Correlation ID:" not in first.messages[0].content
    assert "Service:" not in first.messages[0].content
    assert second.messages[1] is assistant
    assert second.messages[2:] == tuple(ToolResult(call, "Evidence") for call in calls)
    assert [entry.args for entry in session.call_tool.await_args_list] == [
        (call.name, call.arguments) for call in calls
    ]


def test_duplicates_are_cached_only_within_each_investigation(dependencies) -> None:
    llm, session, _ = dependencies
    first = ToolCall("search_logs", {"correlation_id": "tx-1"})
    duplicate = ToolCall("search_logs", first.arguments)
    llm.complete.side_effect = [
        LLMResponse(AssistantMessage("", (first, duplicate))),
        LLMResponse(AssistantMessage("First report")),
        LLMResponse(AssistantMessage("", (first,))),
        LLMResponse(AssistantMessage("Second report")),
    ]

    async def run() -> None:
        agent = build_agent(*dependencies)
        first_result = await agent.investigate(InvestigationRequest("First incident"))
        second_result = await agent.investigate(InvestigationRequest("Second incident"))
        assert first_result.report == "First report"
        assert second_result.report == "Second report"

    asyncio.run(run())
    assert session.call_tool.await_count == 2
    assert session.list_tools.await_count == 2
    first_followup = llm.complete.await_args_list[1].args[0]
    cached = first_followup.messages[-1]
    assert cached.call_id == duplicate.call_id
    assert "Here is the cached result:\nEvidence" in cached.content
    second_initial = llm.complete.await_args_list[2].args[0]
    assert len(second_initial.messages) == 1
    assert "Second incident" in second_initial.messages[0].content


def test_rejected_tool_fails_investigation(dependencies) -> None:
    llm, session, _ = dependencies
    llm.complete.return_value = LLMResponse(
        AssistantMessage("", (ToolCall("restart_service", {}),))
    )

    result = asyncio.run(build_agent(*dependencies).investigate(InvestigationRequest("Delay")))

    assert result.status == InvestigationStatus.FAILED
    assert result.iterations == 1
    assert result.report is None
    assert result.error == "Unauthorized tool requested: restart_service"
    session.call_tool.assert_not_awaited()


def test_llm_failure_is_explicit(dependencies) -> None:
    llm, _, _ = dependencies
    llm.complete.side_effect = LLMTimeoutError("timeout")

    result = asyncio.run(build_agent(*dependencies).investigate(InvestigationRequest("Delay")))

    assert result.status == InvestigationStatus.FAILED
    assert result.iterations == 1
    assert result.report is None
    assert result.error == "LLM request failed: timeout"


@pytest.mark.parametrize(
    ("stage", "message"),
    [("rag", "RAG context retrieval failed"), ("discovery", "MCP tool discovery failed")],
)
def test_setup_failures_do_not_start_llm(dependencies, stage: str, message: str) -> None:
    llm, session, rag = dependencies
    failing_dependency = rag if stage == "rag" else session.list_tools
    failing_dependency.side_effect = RuntimeError("unavailable")

    result = asyncio.run(build_agent(*dependencies).investigate(InvestigationRequest("Delay")))

    assert result.status == InvestigationStatus.FAILED
    assert result.iterations == 0
    assert result.report is None
    assert result.error == f"{message}: unavailable"
    llm.complete.assert_not_awaited()


def test_failed_tool_is_returned_to_llm_but_investigation_cannot_succeed(dependencies) -> None:
    llm, session, _ = dependencies
    call = ToolCall("search_logs", {})
    session.call_tool.return_value = CallToolResult(isError=True, content=[])
    llm.complete.side_effect = [
        LLMResponse(AssistantMessage("", (call,))),
        LLMResponse(AssistantMessage("Report")),
    ]

    result = asyncio.run(build_agent(*dependencies).investigate(InvestigationRequest("Delay")))

    assert result.status == InvestigationStatus.FAILED
    assert result.report is None
    error_result = llm.complete.await_args.args[0].messages[-1]
    assert error_result.call_id == call.call_id
    assert error_result.is_error


def test_iteration_limit_is_explicit(dependencies) -> None:
    llm, session, _ = dependencies
    llm.complete.side_effect = [
        LLMResponse(AssistantMessage("", (ToolCall("search_logs", {"page": page}),)))
        for page in range(2)
    ]

    result = asyncio.run(
        build_agent(*dependencies, max_iterations=2).investigate(InvestigationRequest("Delay"))
    )

    assert result.status == InvestigationStatus.ITERATION_LIMIT
    assert result.iterations == 2
    assert result.report is None
    assert llm.complete.await_count == session.call_tool.await_count == 2
