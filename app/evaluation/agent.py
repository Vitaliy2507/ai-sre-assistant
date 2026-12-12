from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.agent import InvestigationRequest, InvestigationResult, InvestigationStatus


class AgentCriteria(BaseModel):
    status: InvestigationStatus
    min_iterations: int = Field(ge=1)
    max_iterations: int = Field(ge=1)
    min_executed: int = Field(ge=0)
    max_invalid: int = Field(ge=0)
    max_failed: int = Field(ge=0)
    max_rejected: int = Field(ge=0)
    require_report: bool


class AgentCase(BaseModel):
    id: str
    request: InvestigationRequest
    criteria: AgentCriteria
    manual_checks: list[str] = Field(min_length=1)


@dataclass(frozen=True)
class CriterionResult:
    name: str
    expected: str
    actual: str
    passed: bool


def evaluate_result(
    result: InvestigationResult, criteria: AgentCriteria
) -> tuple[CriterionResult, ...]:
    metrics = result.metrics
    has_report = bool(result.report and result.report.strip())
    checks = [
        CriterionResult("status", criteria.status.value, result.status.value,
                        result.status == criteria.status),
        CriterionResult("iterations", f"{criteria.min_iterations}..{criteria.max_iterations}",
                        str(result.iterations),
                        criteria.min_iterations <= result.iterations <= criteria.max_iterations),
        CriterionResult("executed", f">= {criteria.min_executed}", str(metrics.executed),
                        metrics.executed >= criteria.min_executed),
        CriterionResult("invalid", f"<= {criteria.max_invalid}", str(metrics.invalid),
                        metrics.invalid <= criteria.max_invalid),
        CriterionResult("failed", f"<= {criteria.max_failed}", str(metrics.failed),
                        metrics.failed <= criteria.max_failed),
        CriterionResult("rejected", f"<= {criteria.max_rejected}", str(metrics.rejected),
                        metrics.rejected <= criteria.max_rejected),
    ]
    if criteria.require_report:
        checks.append(CriterionResult("report present", "True", str(has_report), has_report))
    return tuple(checks)


def availability_error(result: InvestigationResult) -> str | None:
    """Identify availability failures reported through the orchestrator's error field."""
    error = result.error or ""
    if error == "LLM request failed: LLM provider returned HTTP 404":
        return "MODEL UNAVAILABLE (Ollama returned HTTP 404)"
    if error.startswith(("RAG context retrieval failed:", "MCP tool discovery failed:")):
        return "INFRASTRUCTURE ERROR (RAG or MCP setup)"
    if error.startswith("LLM request failed: "):
        reason = error.removeprefix("LLM request failed: ")
        if reason in {"Ollama request failed", "Ollama request timed out"}:
            return "INFRASTRUCTURE ERROR (Ollama connection or timeout)"
        if reason.startswith("LLM provider returned HTTP "):
            return "INFRASTRUCTURE ERROR (Ollama HTTP failure)"
    return None
