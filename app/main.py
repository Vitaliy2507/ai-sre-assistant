from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="AI SRE Assistant")


class Incident(BaseModel):
    service: str
    severity: str
    description: str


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