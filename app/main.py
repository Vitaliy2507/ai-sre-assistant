from collections.abc import AsyncIterator
from typing import Annotated

import httpx

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app.config import Settings
from app.llm import (
    LLMClient,
    LLMError,
    LLMInvalidToolCall,
    LLMRequest,
    LLMTimeoutError,
    TextMessage,
)
from app.llm.ollama import OllamaClient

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


async def get_llm_client() -> AsyncIterator[LLMClient]:
    async with httpx.AsyncClient() as http_client:
        yield OllamaClient(Settings(), http_client)


async def analyze_with_llm(incident: Incident, client: LLMClient) -> str:
    response = await client.complete(
        LLMRequest(
            system_instructions=(
                "You are a Senior SRE engineer. "
                "Analyze incidents carefully. "
                "Separate hypotheses from confirmed facts. "
                "Never invent metrics or root causes."
            ),
            messages=[
                TextMessage(
                    role="user",
                    content=(
                        f"Service: {incident.service}\n"
                        f"Severity: {incident.severity}\n"
                        f"Description: {incident.description}\n\n"
                        "Analyze this incident. Provide possible causes "
                        "and metrics to investigate."
                    ),
                ),
            ],
        )
    )
    if response.message.tool_calls:
        raise LLMInvalidToolCall("Incident analysis does not offer diagnostic tools")
    return response.message.content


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
async def analyze_incident_with_ai(
    incident: Incident, client: Annotated[LLMClient, Depends(get_llm_client)]
) -> dict[str, str]:
    try:
        result = await analyze_with_llm(incident, client)
    except LLMTimeoutError as error:
        raise HTTPException(504, "LLM provider timed out") from error
    except LLMError as error:
        raise HTTPException(502, "LLM provider request failed") from error

    return {
        "service": incident.service,
        "severity": incident.severity,
        "analysis": result
    }
