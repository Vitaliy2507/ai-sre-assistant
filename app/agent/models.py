from dataclasses import dataclass
from enum import StrEnum


class InvestigationStatus(StrEnum):
    COMPLETED = "completed"
    ITERATION_LIMIT = "iteration_limit"
    FAILED = "failed"


@dataclass(frozen=True)
class InvestigationRequest:
    description: str
    service: str | None = None
    correlation_id: str | None = None


@dataclass(frozen=True)
class InvestigationResult:
    status: InvestigationStatus
    iterations: int
    report: str | None = None
    error: str | None = None
