import asyncio
import httpx

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"


async def main():
    messages = [
        {
            "role": "system",
            "content": (
                "You are a Senior SRE engineer investigating production incidents. "
                "Use available tools to collect evidence before making conclusions. "
                "Strictly follow these rules:\n"
                "1. Separate confirmed facts from hypotheses.\n"
                "2. Never claim a root cause unless the evidence proves it.\n"
                "2.1. Never describe one event as the cause of another "
                "based only on timestamps or event order. "
                "Do not use words like 'caused', 'resulted in', or 'likely caused' "
                "unless supporting evidence confirms the causal relationship. "
                "If causality is unverified, describe the events as correlated "
                "and explicitly state that the relationship is unknown.\n"
                "2.2. Every hypothesis must be supported by at least one observed fact. "
                "Do not introduce specific failure mechanisms such as deadlocks, "
                "race conditions, message loss, or resource exhaustion unless "
                "there is evidence pointing to them. "
                "If evidence is insufficient, state the possibility as unknown "
                "instead of presenting it as a hypothesis.\n"
                "3. Never invent infrastructure, services, metrics, or events.\n"
                "4. Do not assume that a timeout means a transaction failed.\n"
                "5. Explicitly state what information is missing.\n"
                "6. Suggest the next diagnostic checks based on available evidence.\n"
                "7. Never recommend production changes without sufficient evidence.\n"
                "Structure your report into: Facts, Hypotheses, Unknowns, Next Steps."
                "8. When recommending additional diagnostic tool calls, "
                "only reference tools that are actually available. "
                "Use their exact registered names. "
                "Never invent tool names or suggest unavailable tools.\n"
            )
        },
        {
            "role": "user",
            "content": (
                "Investigate transaction tx-999999. "
                "Use the available diagnostic tools to collect evidence. "
                "After collecting the incident context, identify exactly "
                "what information is still missing. "
                "Do not search for the same log events again. "
                "Do not invent evidence or failure mechanisms. "
                "Do not ask for permission to perform checks that you can "
                "already execute with available tools. "
                "Provide a final investigation report."
            )
        }
    ]

    server_params = StdioServerParameters(
        command="python3",
        args=["app/mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = await session.list_tools()
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema
                    }
                }
                for tool in mcp_tools.tools
            ]
            
            print("\nTools registered in Ollama:")
            
            for tool in tools:
                print(f"- {tool['function']['name']}")
            print("\nDiscovered MCP tools:")
            for tool in mcp_tools.tools:
               print(f"- {tool.name}: {tool.description}")
            

            MAX_ITERATIONS = 5
    
            available_tools = {
                tool.name for tool in mcp_tools.tools
            }
    
            for iteration in range(MAX_ITERATIONS):
    
                print(f"\n--- Agent iteration {iteration + 1} ---")
    
                response = httpx.post(
                    OLLAMA_URL,
                    json={
                        "model": MODEL,
                        "messages": messages,
                        "tools": tools,
                        "stream": False
                    },
                    timeout=120.0
                )
    
                response.raise_for_status()
                assistant_message = response.json()["message"]
    
                tool_calls = assistant_message.get("tool_calls", [])
    
                # Модель закончила расследование
                if not tool_calls:
                    print("\nFinal LLM analysis:")
                    print(assistant_message.get("content", "No response"))
                    break
    
                # Сохраняем ответ модели с запросами инструментов
                messages.append(assistant_message)
    
                # Выполняем запрошенные инструменты
                for tool_call in tool_calls:
    
                    function = tool_call["function"]
                    tool_name = function["name"]
                    arguments = function["arguments"]
    
                    if tool_name not in available_tools:
                        raise ValueError(f"Tool not available: {tool_name}")
    
                    print(f"\nCalling MCP tool: {tool_name}")
                    print(f"Arguments: {arguments}")
    
                    result = await session.call_tool(
                        tool_name,
                        arguments
                    )
    
                    tool_output = "\n".join(
                        item.text
                        for item in result.content
                        if isinstance(item, TextContent)
                    )
    
                    print("\nMCP result:")
                    print(tool_output)
    
                    messages.append({
                        "role": "tool",
                        "content": tool_output
                    })
    
            else:
                print("\nMaximum agent iterations reached.")



if __name__ == "__main__":
    asyncio.run(main())