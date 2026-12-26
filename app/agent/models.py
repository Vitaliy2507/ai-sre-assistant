from dataclasses import dataclass, field
from enum import StrEnum


class InvestigationStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    TIMEOUT = "timeout"
    ITERATION_LIMIT = "iteration_limit"
    FAILED = "failed"


@dataclass(frozen=True)
class InvestigationRequest:
    description: str
    service: str | None = None
    correlation_id: str | None = None


@dataclass
class InvestigationMetrics:
    tool_requests: int = 0
    executed: int = 0
    cached: int = 0
    invalid: int = 0
    failed: int = 0
    rejected: int = 0
    mcp_attempts: int = 0
    skipped: int = 0


@dataclass(frozen=True)
class InvestigationResult:
    status: InvestigationStatus
    iterations: int
    report: str | None = None
    error: str | None = None
    metrics: InvestigationMetrics = field(default_factory=InvestigationMetrics)
