import httpx

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

app = FastAPI(title="AI SRE Assistant")


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: str
    severity: str
    description: str
    duration: int = Field(ge=0)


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

def analyze_with_llm(incident: Incident):
    response = httpx.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen3:8b",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a Senior SRE engineer. "
                        "Analyze incidents carefully. "
                        "Separate hypotheses from confirmed facts. "
                        "Never invent metrics or root causes."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Service: {incident.service}\n"
                        f"Severity: {incident.severity}\n"
                        f"Description: {incident.description}\n\n"
                        "Analyze this incident. Provide possible causes "
                        "and metrics to investigate."
                    )
                }
            ],
            "stream": False
        },
        timeout=120.0
    )

    response.raise_for_status()

    return response.json()["message"]["content"]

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

@app.post("/incident/analyze")
def analyze_incident_with_ai(incident: Incident):
    result = analyze_with_llm(incident)

    return {
        "service": incident.service,
        "severity": incident.severity,
        "analysis": result
    }