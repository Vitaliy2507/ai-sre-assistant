import asyncio

from app.llm import ToolCall
from app.mcp_client import MCPClient, ToolExecutor


async def main() -> int:
    async with MCPClient.connect() as client:
        executor = await ToolExecutor.discover(client)
        print("Available diagnostic tools:")
        for tool in executor.tools:
            print(f"- {tool.name}: {tool.description}")

        logs = await executor.execute(
            ToolCall(
                "search_logs_by_filters",
                {
                    "start_time": "2026-10-31T12:00:00",
                    "end_time": "2026-10-31T12:05:00",
                    "service": "payment-service",
                    "level": "ERROR",
                },
            )
        )
        context = await executor.execute(
            ToolCall("get_incident_context", {"correlation_id": "tx-123456"})
        )

    print("\nSearch result:")
    print(logs.content)
    print("\nIncident context:")
    print(context.content)
    return int(logs.is_error or context.is_error)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
