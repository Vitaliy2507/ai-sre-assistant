from prometheus_client import CollectorRegistry, Counter

from app.llm_metrics import LLMTelemetry


metrics_registry = CollectorRegistry()
llm_telemetry = LLMTelemetry(metrics_registry)
mcp_retries = Counter(
    "ai_mcp_retries_total", "Physical MCP retries started.", ("reason",), registry=metrics_registry,
)
