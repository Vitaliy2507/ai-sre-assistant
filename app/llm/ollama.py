from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx
from pydantic import JsonValue

from app.config import Settings
from app.provider_http import split_url_auth

from .client import (
    AssistantMessage,
    LLMConnectionError,
    LLMConnectTimeoutError,
    LLMError,
    LLMHTTPError,
    LLMInvalidToolCall,
    LLMRequest,
    LLMResponse,
    LLMResponseError,
    LLMTimeoutError,
    Message,
    ToolCall,
    ToolResult,
)


class OllamaClient:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient) -> None:
        self._url, self._auth = split_url_auth(
            f"{str(settings.llm_base_url).rstrip('/')}/api/chat"
        )
        self._model = settings.llm_model
        self._timeout = settings.llm_request_timeout
        self._http_client = http_client

    async def complete(self, request: LLMRequest) -> LLMResponse:
        messages = [_encode_message(message) for message in request.messages]
        if request.system_instructions is not None:
            messages.insert(0, {"role": "system", "content": request.system_instructions})

        payload: dict[str, JsonValue] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]

        try:
            auth = {"auth": self._auth} if self._auth is not None else {}
            response = await self._http_client.post(
                self._url, json=payload, timeout=self._timeout, **auth
            )
            response.raise_for_status()
        except httpx.ConnectTimeout as error:
            raise LLMConnectTimeoutError("Ollama request timed out") from error
        except httpx.ConnectError as error:
            raise LLMConnectionError("Ollama request failed") from error
        except httpx.TimeoutException as error:
            raise LLMTimeoutError("Ollama request timed out") from error
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            delay = None
            if status in (429, 503):
                delay = _retry_after(error.response.headers.get("Retry-After"), datetime.now(timezone.utc))
            raise LLMHTTPError(status, retry_after=delay) from error
        except httpx.RequestError as error:
            raise LLMError("Ollama request failed") from error

        try:
            data = response.json()
        except ValueError as error:
            raise LLMResponseError("Ollama returned invalid JSON") from error

        return LLMResponse(message=_decode_message(data))


def _retry_after(header: str | None, now: datetime) -> float | None:
    if not header:
        return None
    value = header.strip()
    if value.isascii() and value.isdecimal():
        return float(value)
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (date - now).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def _encode_message(message: Message) -> dict[str, JsonValue]:
    if isinstance(message, ToolResult):
        # Preserve the existing ordered exchange with Ollama.
        return {"role": "tool", "content": message.content}
    if isinstance(message, AssistantMessage):
        encoded: dict[str, JsonValue] = {
            "role": "assistant", "content": message.content
        }
        if message.reasoning is not None:
            encoded["thinking"] = message.reasoning
        if message.tool_calls:
            encoded["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}}
                for call in message.tool_calls
            ]
        return encoded
    return {"role": message.role, "content": message.content}


def _decode_message(data: object) -> AssistantMessage:
    message = data.get("message") if isinstance(data, dict) else None
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise LLMResponseError("Ollama response must contain an assistant message")

    raw_calls = message.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        raise LLMInvalidToolCall("Ollama tool_calls must be a list")
    tool_calls = tuple(_decode_tool_call(call) for call in raw_calls)
    if len({call.call_id for call in tool_calls}) != len(tool_calls):
        raise LLMInvalidToolCall("Ollama returned duplicate tool call identifiers")

    content = message.get("content", "")
    if not isinstance(content, str):
        raise LLMResponseError("Ollama assistant content must be a string")
    if not tool_calls and not content.strip():
        raise LLMResponseError("Ollama assistant response contains neither text nor tool calls")
    reasoning = message.get("thinking")
    if reasoning is not None and not isinstance(reasoning, str):
        raise LLMResponseError("Ollama assistant thinking must be a string")

    return AssistantMessage(content=content, tool_calls=tool_calls, reasoning=reasoning)


def _decode_tool_call(call: object) -> ToolCall:
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        raise LLMInvalidToolCall("Ollama tool call must be a function call")
    function = call.get("function")
    if not isinstance(function, dict):
        raise LLMInvalidToolCall("Ollama tool call must contain a function")

    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not name.strip():
        raise LLMInvalidToolCall("Ollama tool call must contain a non-empty name")
    if not isinstance(arguments, dict):
        raise LLMInvalidToolCall("Ollama tool call arguments must be a JSON object")

    call_id = call.get("id")
    if call_id is not None and not isinstance(call_id, str):
        raise LLMInvalidToolCall("Ollama tool call identifier must be a string")
    if call_id and call_id.strip():
        return ToolCall(name=name, arguments=arguments, call_id=call_id)
    return ToolCall(name=name, arguments=arguments)
