import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from anyio import CancelScope, get_cancelled_exc_class
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, PaginatedRequestParams

from app.llm import ToolCall, ToolDefinition


class MCPClient:
    """Transport for the local MCP server. Model requests go through ToolExecutor."""

    def __init__(self, session: ClientSession) -> None:
        self._session = session

    @classmethod
    @asynccontextmanager
    async def connect(cls) -> AsyncIterator["MCPClient"]:
        server = Path(__file__).resolve().parents[1] / "mcp_server.py"
        params = StdioServerParameters(command=sys.executable, args=[str(server)])
        cancellation: BaseException | None = None
        with CancelScope() as cleanup:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    try:
                        await session.initialize()
                        yield cls(session)
                    except get_cancelled_exc_class() as error:
                        cancellation = error
                    finally:
                        # Shield shutdown inside the same task and outside MCP's scopes.
                        cleanup.shield = True
        if cancellation is not None:
            # MCP cancels its own task group during shutdown. Propagate the caller's
            # cancellation after that group has exited.
            raise cancellation

    async def list_tools(self) -> list[ToolDefinition]:
        tools = []
        cursor = None
        seen_cursors: set[str] = set()
        while True:
            page = await self._session.list_tools(params=cursor)
            tools.extend(
                ToolDefinition(tool.name, tool.description or "", tool.inputSchema)
                for tool in page.tools
            )
            if page.nextCursor is None:
                return tools
            if page.nextCursor in seen_cursors:
                raise RuntimeError("MCP tool discovery repeated a pagination cursor")
            seen_cursors.add(page.nextCursor)
            cursor = PaginatedRequestParams(cursor=page.nextCursor)

    async def call_tool(self, call: ToolCall) -> CallToolResult:
        return await self._session.call_tool(call.name, call.arguments)
