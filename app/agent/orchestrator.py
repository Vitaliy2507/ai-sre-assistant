from collections.abc import Awaitable, Callable

from app.llm import LLMClient, LLMError, LLMRequest, Message, TextMessage
from app.mcp_client import ToolExecutor, ToolRejectedError

from .models import InvestigationRequest, InvestigationResult, InvestigationStatus
from .prompts import SYSTEM_PROMPT, investigation_prompt


class AgentOrchestrator:
    def __init__(
        self,
        llm_client: LLMClient,
        tool_executor_factory: Callable[[], Awaitable[ToolExecutor]],
        rag_context_provider: Callable[[str, str | None], Awaitable[str]],
        max_iterations: int,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        self._llm_client = llm_client
        self._new_tool_executor = tool_executor_factory
        self._rag_context_provider = rag_context_provider
        self._max_iterations = max_iterations

    async def investigate(self, request: InvestigationRequest) -> InvestigationResult:
        try:
            context = await self._rag_context_provider(request.description, request.service)
        except Exception as error:
            return InvestigationResult(
                InvestigationStatus.FAILED, 0, error=f"RAG context retrieval failed: {error}"
            )

        try:
            executor = await self._new_tool_executor()
        except Exception as error:
            return InvestigationResult(
                InvestigationStatus.FAILED, 0, error=f"MCP tool discovery failed: {error}"
            )

        messages: list[Message] = [
            TextMessage(role="user", content=investigation_prompt(request, context))
        ]
        tool_failure = None

        for iteration in range(1, self._max_iterations + 1):
            try:
                response = await self._llm_client.complete(
                    LLMRequest(tuple(messages), SYSTEM_PROMPT, executor.tools)
                )
            except LLMError as error:
                return InvestigationResult(
                    InvestigationStatus.FAILED, iteration, error=f"LLM request failed: {error}"
                )

            assistant = response.message
            if not assistant.tool_calls:
                if tool_failure is not None or not assistant.content.strip():
                    return InvestigationResult(
                        InvestigationStatus.FAILED,
                        iteration,
                        error=tool_failure or "LLM returned an empty investigation report",
                    )
                return InvestigationResult(
                    InvestigationStatus.COMPLETED, iteration, report=assistant.content
                )

            messages.append(assistant)
            for call in assistant.tool_calls:
                try:
                    result = await executor.execute(call)
                except ToolRejectedError as error:
                    return InvestigationResult(
                        InvestigationStatus.FAILED, iteration, error=str(error)
                    )
                if result.is_error:
                    tool_failure = f"Diagnostic tool {call.name} failed"
                messages.append(result)

        return InvestigationResult(
            InvestigationStatus.ITERATION_LIMIT, self._max_iterations, error=tool_failure
        )
