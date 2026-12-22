from prometheus_client import CollectorRegistry

from app.llm_metrics import LLMTelemetry


metrics_registry = CollectorRegistry()
llm_telemetry = LLMTelemetry(metrics_registry)
