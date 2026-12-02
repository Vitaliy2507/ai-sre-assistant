
import asyncio
import httpx

from app.config import Settings
from app.llm import (
    LLMRequest,
    Message,
    TextMessage,
)
from app.llm.ollama import OllamaClient
from app.mcp_client import MCPClient, ToolExecutor
from app.rag.context import build_runbook_context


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
    settings = Settings()

    runbook_context = await build_runbook_context(
        query=(
            "Transaction processing is slow "
            "and confirmations are pending"
        ),
        service="payment-service",
    )

    print("\n--- Retrieved RAG context ---")
    print(runbook_context)

    messages: list[Message] = [
        TextMessage(
            role="user",
            content=(
                f"{USER_PROMPT}\n\n"
                "Reference knowledge base documents:\n"
                f"{runbook_context}"
            ),
        ),
    ]

    async with MCPClient.connect() as mcp_client:
        executor = ToolExecutor(mcp_client, await mcp_client.list_tools())

        print("Registered MCP tools:")
        for tool in executor.tools:
            print(f"- {tool.name}")

        # Agent Loop

        async with httpx.AsyncClient() as http_client:
            client = OllamaClient(settings, http_client)
            request = LLMRequest(
                messages=messages,
                system_instructions=SYSTEM_PROMPT,
                tools=executor.tools,
            )

            for iteration in range(settings.max_agent_iterations):

                print(f"\n--- Agent iteration {iteration + 1} ---")

                response = await client.complete(request)
                assistant_message = response.message
                tool_calls = assistant_message.tool_calls

                # No more tool calls: model produced final answer

                if not tool_calls:

                    print("\nFinal LLM analysis:")
                    print(assistant_message.content)

                    break

                # Preserve assistant message containing tool calls

                messages.append(assistant_message)

                # Execute requested tools

                for tool_call in tool_calls:

                    tool_name = tool_call.name
                    arguments = tool_call.arguments

                    print(f"\nRequested tool: {tool_name}")
                    print(f"Arguments: {arguments}")

                    result = await executor.execute(tool_call)
                    print("\nMCP tool result:")
                    print(result.content)
                    messages.append(result)

            else:

                print(
                    "\nMaximum agent iterations reached."
                )


if __name__ == "__main__":
    asyncio.run(main())
