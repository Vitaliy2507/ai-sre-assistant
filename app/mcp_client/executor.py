import asyncio
import errno
import json
from collections.abc import Awaitable, Callable, Iterable
from random import uniform

from anyio import WouldBlock
from jsonschema import SchemaError, ValidationError, validate
from mcp.types import CallToolResult, TextContent
from referencing import Registry
from referencing.exceptions import Unresolvable

from app.config import Settings
from app.llm import ToolCall, ToolDefinition, ToolResult
from app.llm.client import ToolExecutionStatus
from app.metrics import mcp_retries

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

    def __init__(
        self, client: MCPClient, discovered_tools: Iterable[ToolDefinition], *,
        settings: Settings | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = uniform,
    ) -> None:
        self._settings = settings or Settings()
        self._sleep = sleep
        self._jitter = jitter
        self.total_attempts = 0
        self._client = client
        self._discovered = {tool.name: tool for tool in discovered_tools}
        self._cache: dict[tuple[str, str], str] = {}
        self._lock = asyncio.Lock()

    @classmethod
    async def discover(cls, client: MCPClient, *, settings: Settings | None = None) -> "ToolExecutor":
        return cls(client, await client.list_tools(), settings=settings)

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

            result = await self._call_with_retries(call)
            if not result.is_error:
                self._cache[signature] = result.content
            return result

    @staticmethod
    def _interpret(call: ToolCall, response: CallToolResult, attempts: int) -> ToolResult:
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
                mcp_attempts=attempts,
            )

        # The existing filter tool also reports domain failures as plain text.
        if call.name == "search_logs_by_filters" and content.startswith("Error:"):
            return ToolResult(
                call,
                content,
                is_error=True,
                execution_status=ToolExecutionStatus.FAILED,
                mcp_attempts=attempts,
            )
        return ToolResult(
            call,
            content,
            execution_status=ToolExecutionStatus.EXECUTED,
            mcp_attempts=attempts,
        )

    async def _call_with_retries(self, call: ToolCall) -> ToolResult:
        settings = self._settings
        ceiling = settings.mcp_retry_base_delay
        attempts = 0
        while True:
            attempts += 1
            self.total_attempts += 1
            timer = asyncio.timeout(settings.mcp_attempt_timeout_seconds)
            try:
                async with timer:
                    response = await self._client.call_tool(call)
            except Exception as error:
                # The SDK uses AnyIO streams over stdio. A closed stream/session
                # cannot recover here. Only our own timer identifies a local timeout.
                if isinstance(error, TimeoutError) and timer.expired():
                    reason = "timeout"
                elif isinstance(error, WouldBlock) or (
                    isinstance(error, BlockingIOError) and error.errno in (errno.EAGAIN, errno.EWOULDBLOCK)
                ):
                    reason = "backpressure"
                else:
                    return ToolResult(
                        call, f"MCP tool {call.name} failed: {error}", is_error=True,
                        execution_status=ToolExecutionStatus.FAILED, mcp_attempts=attempts,
                    )

            else:
                return self._interpret(call, response, attempts)

            if attempts > settings.mcp_max_retries:
                return ToolResult(
                    call, f"Diagnostic source unavailable: {call.name}. No conclusion can be drawn.",
                    is_error=True, execution_status=ToolExecutionStatus.FAILED,
                    mcp_attempts=attempts, transient_exhausted=True,
                )
            await self._sleep(self._jitter(0.0, ceiling))
            ceiling = min(settings.mcp_retry_max_delay, ceiling * 2)
            mcp_retries.labels(reason).inc()
