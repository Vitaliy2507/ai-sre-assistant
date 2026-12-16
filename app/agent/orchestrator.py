from collections.abc import Awaitable, Callable

from app.llm import DataSanitizer, LLMClient, LLMError, LLMRequest, Message, TextMessage
from app.llm.client import ToolExecutionStatus
from app.mcp_client import ToolExecutor, ToolRejectedError

from .models import InvestigationMetrics, InvestigationRequest, InvestigationResult, InvestigationStatus
from .prompts import BUDGET_FINALIZATION_INSTRUCTIONS, SYSTEM_PROMPT, investigation_prompt


class AgentOrchestrator:
    def __init__(
        self,
        llm_client: LLMClient,
        tool_executor_factory: Callable[[], Awaitable[ToolExecutor]],
        rag_context_provider: Callable[[str, str | None], Awaitable[str]],
        max_iterations: int,
        max_tool_calls: int = 10,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        self._llm_client = llm_client
        self._new_tool_executor = tool_executor_factory
        self._rag_context_provider = rag_context_provider
        self._max_iterations = max_iterations
        self._max_tool_calls = max_tool_calls
        self._sanitizer = DataSanitizer()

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
        metrics = InvestigationMetrics()

        for iteration in range(1, self._max_iterations + 1):
            try:
                response = await self._llm_client.complete(
                    LLMRequest(tuple(messages), SYSTEM_PROMPT, executor.tools)
                )
            except LLMError as error:
                return InvestigationResult(
                    InvestigationStatus.FAILED,
                    iteration,
                    error=f"LLM request failed: {error}",
                    metrics=metrics,
                )

            assistant = response.message
            if not assistant.tool_calls:
                if tool_failure is not None or not assistant.content.strip():
                    return InvestigationResult(
                        InvestigationStatus.FAILED,
                        iteration,
                        error=tool_failure or "LLM returned an empty investigation report",
                        metrics=metrics,
                    )
                return self._report_result(
                    InvestigationStatus.COMPLETED, iteration, assistant.content, metrics
                )

            batch_size = len(assistant.tool_calls)
            metrics.tool_requests += batch_size
            if metrics.tool_requests > self._max_tool_calls:
                metrics.skipped += batch_size
                reason = (
                    f"Tool call budget exceeded: {metrics.tool_requests} requested, "
                    f"limit {self._max_tool_calls}"
                )
                if metrics.executed and iteration < self._max_iterations:
                    return await self._finalize_partial(messages, iteration + 1, metrics, reason)
                return InvestigationResult(
                    InvestigationStatus.FAILED,
                    iteration,
                    error=reason,
                    metrics=metrics,
                )

            messages.append(assistant)
            for position, call in enumerate(assistant.tool_calls, start=1):
                try:
                    result = await executor.execute(call)
                except ToolRejectedError as error:
                    metrics.rejected += 1
                    metrics.skipped += batch_size - position
                    return InvestigationResult(
                        InvestigationStatus.FAILED, iteration, error=str(error), metrics=metrics
                    )
                metrics.mcp_attempts += int(result.mcp_attempted)
                match result.execution_status:
                    case ToolExecutionStatus.EXECUTED:
                        metrics.executed += 1
                    case ToolExecutionStatus.CACHED:
                        metrics.cached += 1
                    case ToolExecutionStatus.INVALID:
                        metrics.invalid += 1
                    case ToolExecutionStatus.FAILED:
                        metrics.failed += 1
                if result.is_error:
                    tool_failure = f"Diagnostic tool {call.name} failed"
                messages.append(result)

        return InvestigationResult(
            InvestigationStatus.ITERATION_LIMIT,
            self._max_iterations,
            error=tool_failure,
            metrics=metrics,
        )

    async def _finalize_partial(
        self, messages: list[Message], iteration: int, metrics: InvestigationMetrics, reason: str
    ) -> InvestigationResult:
        try:
            response = await self._llm_client.complete(
                LLMRequest(tuple(messages), SYSTEM_PROMPT + BUDGET_FINALIZATION_INSTRUCTIONS, tools=())
            )
        except LLMError as error:
            return InvestigationResult(
                InvestigationStatus.FAILED, iteration, error=f"LLM request failed: {error}",
                metrics=metrics,
            )

        assistant = response.message
        if assistant.tool_calls:
            metrics.tool_requests += len(assistant.tool_calls)
            metrics.skipped += len(assistant.tool_calls)
            error = "LLM requested tools during partial report finalization"
        elif not assistant.content.strip():
            error = "LLM returned an empty partial investigation report"
        else:
            return self._report_result(
                InvestigationStatus.PARTIAL, iteration, assistant.content, metrics, reason
            )

        return InvestigationResult(
            InvestigationStatus.FAILED, iteration, error=error, metrics=metrics
        )

    def _report_result(
        self,
        status: InvestigationStatus,
        iteration: int,
        content: str,
        metrics: InvestigationMetrics,
        partial_reason: str | None = None,
    ) -> InvestigationResult:
        try:
            report = self._sanitizer.sanitize_text(content)
        except Exception:
            return InvestigationResult(
                InvestigationStatus.FAILED, iteration,
                error="Investigation report sanitization failed", metrics=metrics,
            )
        if partial_reason is not None:
            report = f"Partial investigation: {partial_reason}.\n\n{report}"
        return InvestigationResult(status, iteration, report, error=partial_reason, metrics=metrics)
