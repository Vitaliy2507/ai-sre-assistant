import asyncio
from functools import partial

import httpx

from app.agent import AgentOrchestrator, InvestigationRequest, InvestigationStatus
from app.config import Settings
from app.model_clients import create_llm_client
from app.mcp_client import MCPClient, ToolExecutor
from app.rag.context import build_runbook_context


async def main() -> int:
    settings = Settings()
    incident = InvestigationRequest(
        description="Transaction processing is slow and confirmations are pending",
        service="payment-service",
        correlation_id="tx-123456",
    )

    async with MCPClient.connect() as mcp_client, httpx.AsyncClient() as http_client:
        orchestrator = AgentOrchestrator(
            llm_client=create_llm_client(settings, http_client),
            tool_executor_factory=partial(ToolExecutor.discover, mcp_client),
            rag_context_provider=build_runbook_context,
            max_iterations=settings.max_agent_iterations,
            max_tool_calls=settings.max_agent_tool_calls,
            investigation_timeout_seconds=settings.investigation_timeout_seconds,
        )
        result = await orchestrator.investigate(incident)

    if result.status == InvestigationStatus.COMPLETED:
        print("\nFinal LLM analysis:")
        print(result.report)
        return 0
    if result.status == InvestigationStatus.PARTIAL:
        print(result.report)
        return 1
    if result.status == InvestigationStatus.ITERATION_LIMIT:
        print("\nMaximum agent iterations reached.")
    if result.status == InvestigationStatus.TIMEOUT:
        print("Investigation deadline exceeded.")
    if result.status == InvestigationStatus.FAILED:
        print("Investigation failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
