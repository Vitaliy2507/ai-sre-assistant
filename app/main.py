import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from typing import Annotated

import httpx
from anyio import CancelScope
from fastapi import Depends, FastAPI, Response
from prometheus_client import CollectorRegistry
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.agent import (
    AgentOrchestrator,
    InvestigationRequest,
    InvestigationResult,
    InvestigationStatus,
)
from app.config import Settings
from app.http_metrics import install_http_metrics
from app.investigation_metrics import InstrumentedOrchestrator, InvestigationTelemetry, Investigator
from app.model_clients import create_llm_client
from app.mcp_client import MCPClient, ToolExecutor
from app.rag.context import build_runbook_context

app = FastAPI(title="AI SRE Assistant")
metrics_registry = CollectorRegistry()
install_http_metrics(app, metrics_registry)
investigation_telemetry = InvestigationTelemetry(metrics_registry)
logger = logging.getLogger(__name__)


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must contain a non-whitespace character")
    return value


NonBlankString = Annotated[str, AfterValidator(_require_non_blank)]


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: NonBlankString = Field(min_length=1, max_length=253)
    severity: str
    description: NonBlankString = Field(min_length=1, max_length=8192)
    duration: int = Field(ge=0)


class IncidentAnalysisRequest(Incident):
    correlation_id: Annotated[NonBlankString, Field(min_length=1, max_length=256)] | None = None


class IncidentAnalysisResponse(BaseModel):
    service: str
    severity: str
    status: InvestigationStatus
    iterations: int = Field(ge=0)
    report: str | None = Field(description="Report for completed and partial investigations.")


def analyze_incident(incident: Incident):
    severity = incident.severity

    if severity == "critical":
        return "URGENT"
    elif severity == "warning":
        return "INVESTIGATE"
    elif severity == "info":
        return "NORMAL"
    else:
        return "UNKNOWN"


@asynccontextmanager
async def open_orchestrator() -> AsyncIterator[Investigator]:
    settings = Settings()
    async with MCPClient.connect() as mcp_client:
        with CancelScope() as cleanup:
            async with httpx.AsyncClient() as http_client:
                try:
                    orchestrator = AgentOrchestrator(
                        llm_client=create_llm_client(settings, http_client),
                        tool_executor_factory=partial(ToolExecutor.discover, mcp_client),
                        rag_context_provider=build_runbook_context,
                        max_iterations=settings.max_agent_iterations,
                        max_tool_calls=settings.max_agent_tool_calls,
                    )
                    yield InstrumentedOrchestrator(orchestrator, investigation_telemetry)
                finally:
                    cleanup.shield = True


def get_orchestrator_factory() -> Callable[[], AbstractAsyncContextManager[Investigator]]:
    return open_orchestrator


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/incident")
def create_incident(incident: Incident):
    result = analyze_incident(incident)

    return {
        "service": incident.service,
        "severity": incident.severity,
        "analysis": result
    }


@app.post(
    "/incident/analyze",
    description=(
        "Run the investigation within the HTTP request. HTTP 200 includes a report "
        "with status completed or partial. Failed investigations and iteration limit "
        "responses use the same schema with a null report."
    ),
    responses={
        500: {"model": IncidentAnalysisResponse, "description": "Internal investigation error"},
        502: {"model": IncidentAnalysisResponse, "description": "Investigation failed"},
        504: {"model": IncidentAnalysisResponse, "description": "Iteration limit reached"},
    },
)
async def analyze_incident_with_ai(
    incident: IncidentAnalysisRequest,
    response: Response,
    orchestrator_factory: Annotated[
        Callable[[], AbstractAsyncContextManager[Investigator]],
        Depends(get_orchestrator_factory),
    ],
) -> IncidentAnalysisResponse:
    result: InvestigationResult | None = None
    try:
        async with orchestrator_factory() as orchestrator:
            result = await orchestrator.investigate(
                InvestigationRequest(
                    description=incident.description,
                    service=incident.service,
                    correlation_id=incident.correlation_id,
                )
            )
    except Exception:
        logger.error("Unexpected incident investigation error")
        response.status_code = 500
        status = InvestigationStatus.FAILED
    else:
        status = result.status
        if status == InvestigationStatus.FAILED:
            response.status_code = 502
        elif status == InvestigationStatus.ITERATION_LIMIT:
            response.status_code = 504

    return IncidentAnalysisResponse(
        service=incident.service,
        severity=incident.severity,
        status=status,
        iterations=result.iterations if result is not None else 0,
        report=(
            result.report
            if result is not None
            and status in (InvestigationStatus.COMPLETED, InvestigationStatus.PARTIAL)
            else None
        ),
    )
