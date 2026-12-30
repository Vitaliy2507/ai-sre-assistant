from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol
from uuid import uuid4
from enum import StrEnum

from pydantic import JsonValue


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, JsonValue]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, JsonValue]
    call_id: str = field(default_factory=lambda: uuid4().hex)

class ToolExecutionStatus(StrEnum):
    EXECUTED = "executed"
    CACHED = "cached"
    INVALID = "invalid"
    FAILED = "failed"

@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False
    execution_status: ToolExecutionStatus | None = None
    mcp_attempted: bool = False
    mcp_attempts: int = 0
    transient_exhausted: bool = False

    def __post_init__(self) -> None:
        # Keep older callers that construct a single-attempt result compatible.
        if self.mcp_attempted and not self.mcp_attempts:
            object.__setattr__(self, "mcp_attempts", 1)
        elif self.mcp_attempts:
            object.__setattr__(self, "mcp_attempted", True)

    @property
    def call_id(self) -> str:
        return self.call.call_id


@dataclass(frozen=True)
class TextMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class AssistantMessage:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str | None = None


Message = TextMessage | AssistantMessage | ToolResult


@dataclass(frozen=True)
class LLMRequest:
    messages: Sequence[Message]
    system_instructions: str | None = None
    tools: Sequence[ToolDefinition] = ()


@dataclass(frozen=True)
class LLMResponse:
    message: AssistantMessage


class LLMClient(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResponse: ...


class LLMError(Exception):
    """Failure while communicating with an LLM provider."""


class LLMTimeoutError(LLMError):
    pass


class LLMConnectionError(LLMError):
    """Connection establishment failed before the request was sent."""


class LLMConnectTimeoutError(LLMTimeoutError, LLMConnectionError):
    """Timeout while establishing a connection."""


class LLMHTTPError(LLMError):
    def __init__(self, status_code: int, retry_after: float | None = None) -> None:
        self.retry_after = retry_after
        self.status_code = status_code
        super().__init__(f"LLM provider returned HTTP {status_code}")


class LLMResponseError(LLMError):
    pass


class LLMInvalidToolCall(LLMResponseError):
    pass
