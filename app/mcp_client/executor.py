import asyncio
import json
from collections.abc import Iterable

from jsonschema import SchemaError, ValidationError, validate
from mcp.types import TextContent
from referencing import Registry
from referencing.exceptions import Unresolvable

from app.llm import ToolCall, ToolDefinition, ToolResult
from app.llm.client import ToolExecutionStatus

from .client import MCPClient


READ_ONLY_TOOLS = frozenset({
    "search_logs",
    "search_logs_by_service",
    "search_logs_by_filters",
    "get_incident_context",
})


class ToolRejectedError(ValueError):
    """The tool is unknown or outside the diagnostic allowlist."""


class ToolExecutor:
    """Validate and execute diagnostic calls for one investigation."""

    def __init__(self, client: MCPClient, discovered_tools: Iterable[ToolDefinition]) -> None:
        self._client = client
        self._discovered = {tool.name: tool for tool in discovered_tools}
        self._cache: dict[tuple[str, str], str] = {}
        self._lock = asyncio.Lock()

    @classmethod
    async def discover(cls, client: MCPClient) -> "ToolExecutor":
        return cls(client, await client.list_tools())

    @property
    def tools(self) -> tuple[ToolDefinition, ...]:
        return tuple(tool for tool in self._discovered.values() if tool.name in READ_ONLY_TOOLS)

    async def execute(self, call: ToolCall) -> ToolResult:
        tool = self._discovered.get(call.name)
        if tool is None:
            raise ToolRejectedError(f"Unknown tool requested: {call.name}")
        if call.name not in READ_ONLY_TOOLS:
            raise ToolRejectedError(f"Unauthorized tool requested: {call.name}")

        try:
            validate(call.arguments, tool.input_schema, registry=Registry())
        except ValidationError as error:
            return ToolResult(
                call,
                f"Invalid arguments for MCP tool {call.name}: {error.message}",
                is_error=True,
                execution_status=ToolExecutionStatus.INVALID,
            )
        except (SchemaError, Unresolvable):
            return ToolResult(
                call,
                f"Invalid input schema for MCP tool {call.name}",
                is_error=True,
                execution_status=ToolExecutionStatus.INVALID,
            )

        try:
            signature = (
                call.name,
                json.dumps(call.arguments, sort_keys=True, ensure_ascii=False, allow_nan=False),
            )
        except (ValueError, TypeError):
            return ToolResult(
                call,
                f"Invalid JSON arguments for MCP tool {call.name}",
                is_error=True,
                execution_status=ToolExecutionStatus.INVALID,
            )

        async with self._lock:
            if signature in self._cache:
                content = self._cache[signature]
                if call.name != "get_incident_context":
                    content = (
                        "This exact tool call was already executed. "
                        f"Here is the cached result:\n{content}"
                    )
                return ToolResult(
                    call,
                    content,
                    execution_status=ToolExecutionStatus.CACHED,
                )

            try:
                response = await self._client.call_tool(call)
            except Exception as error:
                return ToolResult(
                    call,
                    f"MCP tool {call.name} failed: {error}",
                    is_error=True,
                    execution_status=ToolExecutionStatus.FAILED,
                    mcp_attempted=True,
                )

            content = "\n".join(
                item.text for item in response.content if isinstance(item, TextContent)
            )
            if response.isError:
                details = content or "No error details provided."
                return ToolResult(
                    call,
                    f"MCP tool {call.name} returned an error.\n{details}",
                    is_error=True,
                    execution_status=ToolExecutionStatus.FAILED,
                    mcp_attempted=True,
                )

            # The existing filter tool also reports domain failures as plain text.
            if call.name == "search_logs_by_filters" and content.startswith("Error:"):
                return ToolResult(
                    call,
                    content,
                    is_error=True,
                    execution_status=ToolExecutionStatus.FAILED,
                    mcp_attempted=True,
                )
            self._cache[signature] = content
            return ToolResult(
                call,
                content,
                execution_status=ToolExecutionStatus.EXECUTED,
                mcp_attempted=True,
            )
