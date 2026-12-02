
import asyncio
import json
import httpx

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent
from app.rag.context import build_runbook_context


# Configuration

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
MAX_ITERATIONS = 5


# System prompt

SYSTEM_PROMPT = """
You are an AI SRE assistant investigating production incidents.

Your task is to investigate incidents using available MCP tools
and produce an evidence-based incident report.

Investigation rules:

1. Collect evidence before making conclusions.

2. Clearly distinguish between:
   - Facts: directly supported by tool results.
   - Hypotheses: possible explanations supported by some evidence.
   - Unknowns: information that cannot be established from available data.

3. Never declare a root cause without sufficient evidence.

4. Do not infer causation from temporal order alone.

5. Do not invent deadlocks, race conditions, message loss,
   resource exhaustion or other technical problems without evidence.

6. Do not invent infrastructure, services, metrics, events
   or system behavior.

7. A timeout does not necessarily mean that a transaction failed.

8. Explicitly identify missing information.

9. Absence of evidence in one data source does not prove
   that an event did not occur in another system.

10. Do not turn successful INFO log messages into claims
    that the entire transaction or workflow completed successfully.

11. Do not create hypotheses based only on missing data.
    Report such cases under Unknowns.

12. Next Steps must reference only registered MCP tools.
    If no available tool can perform a check, explicitly state
    that the check requires an external system or manual verification.

13. Do not describe a transaction as successful, completed,
    or failed unless the available evidence explicitly
    establishes that business outcome.

14. If get_incident_context has already returned events
    for a correlation ID, do not recommend searching
    for the same correlation ID again.

15. Every Next Step must specify an available MCP tool
    that can actually perform the requested check.

16. If no available MCP tool can perform a check,
    explicitly classify it as requiring external verification.
    Do not present it as an executable agent action.

Additional investigation rules:

- Use get_incident_context first when investigating a transaction
  by correlation ID.
- Do not call search_logs for the same correlation ID if
  get_incident_context has already returned the underlying events.
- Do not repeat identical tool calls within one investigation.
- Use available tools only when they can provide additional evidence.
- Do not ask for permission to execute available diagnostic tools.
- Do not repeat searches that cannot provide new information.
- Do not recommend production changes without supporting evidence.
- Do not claim that a diagnostic check was performed if it was not.

Available tools must be identified from the registered MCP tools.
Never invent tool names.

Final report format:

Facts:
- Evidence directly returned by the tools.

Hypotheses:
- Possible explanations supported by evidence.
- Clearly indicate uncertainty.

Unknowns:
- Information that cannot be established from available evidence.

Next Steps:
- Concrete additional diagnostic checks.
- Use only registered MCP tools.
- If a check requires an external system, say so explicitly.

Be precise, concise and evidence-based.
"""


# User request

USER_PROMPT = """
Investigate the incident with correlation ID tx-123456.

Use available MCP tools to collect evidence.

After obtaining incident context:
- Determine what information is still missing.
- Do not search the same log events again.
- Do not invent facts or technical explanations.
- Do not recommend tools that are not available.
- Do not ask for permission to perform available checks.

Produce a final incident report using the required structure.
"""


async def main():

    runbook_context = await build_runbook_context(
        query=(
            "Transaction processing is slow "
            "and confirmations are pending"
        ),
        service="payment-service",
    )

    print("\n--- Retrieved RAG context ---")
    print(runbook_context)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"{USER_PROMPT}\n\n"
                "Reference knowledge base documents:\n"
                f"{runbook_context}"
            ),
        },
    ]

    # Connect to MCP server

    server_params = StdioServerParameters(
        command="python3",
        args=["app/mcp_server.py"]
    )

    async with stdio_client(server_params) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            # Discover available MCP tools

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

            available_tools = {
                tool.name for tool in mcp_tools.tools
            }

            print("Registered MCP tools:")

            for tool_name in available_tools:
                print(f"- {tool_name}")

            # Cache exact tool call results within this investigation.
            # Key: (tool_name, serialized arguments)
            # Value: actual MCP tool output

            tool_call_results = {}
            incident_context_ids = set()

            # Agent Loop

            async with httpx.AsyncClient(timeout=120.0) as client:

                for iteration in range(MAX_ITERATIONS):

                    print(f"\n--- Agent iteration {iteration + 1} ---")

                    response = await client.post(
                        OLLAMA_URL,
                        json={
                            "model": MODEL,
                            "messages": messages,
                            "tools": tools,
                            "stream": False
                        }
                    )

                    response.raise_for_status()

                    assistant_message = response.json()["message"]

                    tool_calls = assistant_message.get(
                        "tool_calls", []
                    )

                    # No more tool calls: model produced final answer

                    if not tool_calls:

                        print("\nFinal LLM analysis:")
                        print(
                            assistant_message.get(
                                "content",
                                "No response"
                            )
                        )

                        break

                    # Preserve assistant message containing tool calls

                    messages.append(assistant_message)

                    # Execute requested tools

                    for tool_call in tool_calls:

                        function = tool_call["function"]

                        tool_name = function["name"]
                        arguments = function["arguments"]

                        print(f"\nRequested tool: {tool_name}")
                        print(f"Arguments: {arguments}")

                        # Validate tool name

                        if tool_name not in available_tools:
                            raise ValueError(
                                f"Unknown tool requested: {tool_name}"
                            )

                        # Create deterministic call signature

                        call_signature = (
                            tool_name,
                            json.dumps(
                                arguments,
                                sort_keys=True,
                                ensure_ascii=False
                            )
                        )

                        # Prevent repeated incident context retrieval
                        if tool_name == "get_incident_context":
                            correlation_id = arguments.get("correlation_id")

                            if correlation_id in incident_context_ids:
                                print(
                                    f"\nSkipping repeated incident context: "
                                    f"{correlation_id}"
                                )

                                tool_output = tool_call_results[call_signature]

                                messages.append({
                                    "role": "tool",
                                    "content": tool_output
                                })

                                continue

                        # Check whether this exact call was executed before
                        if call_signature in tool_call_results:

                            print(
                                f"\nSkipping duplicate tool call: "
                                f"{tool_name}"
                            )

                            tool_output = (
                                "This exact tool call was already executed. "
                                "Here is the cached result:\n"
                                f"{tool_call_results[call_signature]}"
                            )

                        else:

                            # Execute MCP tool

                            try:
                                result = await session.call_tool(
                                    tool_name,
                                    arguments
                                )

                                # Extract text from MCP response.
                                tool_output = "\n".join(
                                    item.text
                                    for item in result.content
                                    if isinstance(item, TextContent)
                                )

                                if result.isError:
                                    tool_output = (
                                        f"MCP tool {tool_name} returned an error.\n"
                                        f"{tool_output or 'No error details provided.'}"
                                    )
                                else:
                                    # Cache successful results only, so failed
                                    # calls can be retried if needed.
                                    tool_call_results[call_signature] = tool_output
                                    if tool_name == "get_incident_context":
                                        correlation_id = arguments.get(
                                            "correlation_id"
                                        )
                                        if correlation_id is not None:
                                            incident_context_ids.add(correlation_id)

                                print("\nMCP tool result:")
                                print(tool_output)
                            except Exception as error:
                                tool_output = (
                                    f"MCP tool {tool_name} failed: {error}"
                                )
                                print("\nMCP tool error:")
                                print(tool_output)

                        # Return tool result to the LLM

                        messages.append(
                            {
                                "role": "tool",
                                "content": tool_output
                            }
                        )

                else:

                    print(
                        "\nMaximum agent iterations reached."
                    )


if __name__ == "__main__":
    asyncio.run(main())
