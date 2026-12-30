import logging
import re
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from typing import Annotated

import httpx
from anyio import CancelScope
from fastapi import Depends, FastAPI, Request, Response
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from app.agent import (
    AgentOrchestrator,
    InvestigationRequest,
    InvestigationResult,
    InvestigationStatus,
)
from app.alertmanager import Alert, InvalidAlertText, Notification, Summary
from app.investigation_queue import Factory, InvestigationQueue, WebhookTelemetry
from app.config import Settings
from app.http_metrics import install_http_metrics
from app.investigation_metrics import InstrumentedOrchestrator, InvestigationTelemetry, Investigator
from app.metrics import metrics_registry
from app.model_clients import create_llm_client
from app.mcp_client import MCPClient, ToolExecutor
from app.rag.cache import CacheTelemetry, EmbeddingCache
from app.rag.context import build_runbook_context

cache_metrics = CacheTelemetry(metrics_registry)
webhook_metrics = WebhookTelemetry(metrics_registry)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    application.state.alertmanager_webhook_token = settings.alertmanager_webhook_token
    queue = InvestigationQueue(settings, webhook_metrics)
    application.state.investigations = queue
    cache = EmbeddingCache(settings.rag_embedding_cache_max_entries, cache_metrics)
    application.state.embedding_cache = cache
    queue.start()
    try:
        yield
    finally:
        with CancelScope(shield=True):
            try:
                await queue.close()
            finally:
                await cache.close()


app = FastAPI(title="AI SRE Assistant", lifespan=lifespan)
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
async def open_orchestrator(cache: EmbeddingCache | None = None) -> AsyncIterator[Investigator]:
    settings = Settings()
    async with MCPClient.connect() as mcp_client:
        with CancelScope() as cleanup:
            async with httpx.AsyncClient() as http_client:
                try:
                    orchestrator = AgentOrchestrator(
                        llm_client=create_llm_client(settings, http_client),
                        tool_executor_factory=partial(ToolExecutor.discover, mcp_client, settings=settings),
                        rag_context_provider=partial(build_runbook_context, cache=cache),
                        max_iterations=settings.max_agent_iterations,
                        max_tool_calls=settings.max_agent_tool_calls,
                        investigation_timeout_seconds=settings.investigation_timeout_seconds,
                    )
                    yield InstrumentedOrchestrator(orchestrator, investigation_telemetry)
                finally:
                    cleanup.shield = True


def get_orchestrator_factory(request: Request) -> Callable[[], AbstractAsyncContextManager[Investigator]]:
    return partial(open_orchestrator, cache=request.app.state.embedding_cache)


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
        "with status completed or partial. Failures, timeouts and iteration limit "
        "responses use the same schema with a null report."
    ),
    responses={
        500: {"model": IncidentAnalysisResponse, "description": "Internal investigation error"},
        502: {"model": IncidentAnalysisResponse, "description": "Investigation failed"},
        504: {"model": IncidentAnalysisResponse, "description": "Iteration limit or investigation deadline reached"},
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
        elif status in (InvestigationStatus.ITERATION_LIMIT, InvestigationStatus.TIMEOUT):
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


_VALIDATION_TYPES = frozenset({
    "json_invalid", "extra_forbidden", "missing", "literal_error", "model_type",
    "dict_type", "list_type", "string_type", "string_too_long", "string_too_short",
    "string_pattern_mismatch", "too_long", "too_short", "int_type", "value_error",
    "greater_than_equal", "less_than_equal", "timezone_aware", "datetime_parsing",
})


def _validation_details(error: ValidationError) -> tuple[str, str]:
    # Only the first error is reported. Map keys and extra fields are untrusted.
    first = error.errors(include_input=False, include_context=False, include_url=False)[0]
    kind = first["type"] if first["type"] in _VALIDATION_TYPES else "other"
    loc = first["loc"]
    field = "body"
    if loc and loc[0] in Notification.model_fields:
        field = loc[0]
        if field == "alerts" and len(loc) >= 3 and loc[2] in Alert.model_fields:
            field = f"alerts.{loc[2]}"
    return kind, field


def _invalid_webhook(response: Response, kind: str, field: str) -> Summary:
    logger.warning(
        "Alertmanager webhook validation failed",
        extra={"validation_type": kind, "validation_field": field},
    )
    response.status_code = 422
    webhook_metrics.requests.labels("invalid").inc()
    return Summary()


@app.post(
    "/webhooks/alertmanager",
    responses={code: {"model": Summary} for code in (202, 401, 422, 503)},
    description="Requires Bearer authentication. Alertmanager v4 JSON, up to 1 MiB and 100 alerts per group.",
)
async def alertmanager_webhook(
    request: Request,
    response: Response,
    factory: Annotated[Factory, Depends(get_orchestrator_factory)],
) -> Summary:
    secret = request.app.state.alertmanager_webhook_token
    if secret is None or not secret.get_secret_value().strip():
        response.status_code = 503
        webhook_metrics.requests.labels("disabled").inc()
        return Summary()

    headers = request.headers.getlist("authorization")
    match = None
    if len(headers) == 1:
        match = re.fullmatch(r"Bearer ([a-z0-9._~+/-]+=*)", headers[0], re.IGNORECASE | re.ASCII)
    if not match or not secrets.compare_digest(
        match[1].encode("utf-8"), secret.get_secret_value().encode("utf-8")
    ):
        response.status_code = 401
        response.headers["WWW-Authenticate"] = "Bearer"
        webhook_metrics.requests.labels("unauthorized").inc()
        return Summary()

    # Bound input before JSON decoding and never echo validation errors or input.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 1024 * 1024:
            return _invalid_webhook(response, "body_too_large", "body")
        body.extend(chunk)
    try:
        notification = Notification.model_validate_json(body)
        summary = await request.app.state.investigations.submit(notification, factory)
    except ValidationError as error:
        return _invalid_webhook(response, *_validation_details(error))
    except InvalidAlertText:
        return _invalid_webhook(response, "invalid_alert_text", "alerts")

    if summary.rejected:
        response.status_code, outcome = 503, "rejected"
    elif summary.accepted:
        response.status_code, outcome = 202, "accepted"
    else:
        outcome = "duplicate" if summary.duplicate else "ignored"
    webhook_metrics.requests.labels(outcome).inc()
    return summary
