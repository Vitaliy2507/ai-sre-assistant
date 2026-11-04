import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


async def main():
    server_params = StdioServerParameters(
        command="python3",
        args=["app/mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Available tools:")
            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description}")

            result = await session.call_tool(
                "search_logs_by_filters",
                {
                    "start_time": "2026-10-31T12:00:00",
                    "end_time": "2026-10-31T12:05:00",
                    "service": "payment-service",
                    "level": "ERROR"
                }
            )

            result = await session.call_tool(
                "get_incident_context",
                {"correlation_id": "tx-123456"}
            )

            print("\nIncident context:")
            print(result.content)

            print("\nSearch result:")
            for item in result.content:
                if isinstance(item, TextContent):
                    print(item.text)


if __name__ == "__main__":
    asyncio.run(main())