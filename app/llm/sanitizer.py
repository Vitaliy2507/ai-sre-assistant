import json
import re
from dataclasses import replace

from pydantic import JsonValue

from .client import (
    AssistantMessage,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    TextMessage,
    ToolCall,
    ToolResult,
)


_REDACTED = "[REDACTED]"
_SECRET_LABEL = r"(?:password|passwd|(?:x[-_])?api[ _-]?key|(?:access|refresh)[ _-]?token)"
_SECRET_KEY = re.compile(_SECRET_LABEL, re.IGNORECASE)
_BEARER = re.compile(r"(\bBearer[ \t]+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    rf"""(?P<prefix>(?<![\w-])["']?{_SECRET_LABEL}["']?[ \t]*[:=][ \t]*)"""
    r"""(?P<value>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"""Bearer[ \t]+[A-Za-z0-9._~+/-]+=*|\[REDACTED\]|[^\s,;"'}\]]+)""",
    re.IGNORECASE,
)
_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+?^_{}|~-]+@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}(?![\w-])"
)


def _redact_assignment(match: re.Match[str]) -> str:
    value = match["value"]
    quote = value[0] if value[0] in "\"'" and value[-1] == value[0] else ""
    return f"{match['prefix']}{quote}{_REDACTED}{quote}"


class DataSanitizer:
    """Redact known credential formats and email addresses in model input."""

    def sanitize_text(self, text: str) -> str:
        # Parse structured context before redacting so escaped strings keep their meaning.
        if text.lstrip().startswith(("{", "[")):
            try:
                document = json.loads(text)
            except json.JSONDecodeError:
                pass
            else:
                return json.dumps(self._sanitize_value(document), ensure_ascii=False)

        text = _ASSIGNMENT.sub(_redact_assignment, text)
        text = _BEARER.sub(r"\g<1>[REDACTED]", text)
        return _EMAIL.sub("[EMAIL]", text)

    def sanitize_arguments(self, arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {
            key: self._sanitize_value(value, bool(_SECRET_KEY.fullmatch(key)))
            for key, value in arguments.items()
        }

    def _sanitize_value(self, value: JsonValue, sensitive: bool = False) -> JsonValue:
        if isinstance(value, dict):
            return {
                key: self._sanitize_value(item, sensitive or bool(_SECRET_KEY.fullmatch(key)))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._sanitize_value(item, sensitive) for item in value]
        if sensitive and value is not None:
            return _REDACTED
        if isinstance(value, str):
            return self.sanitize_text(value)
        return value


class SanitizingLLMClient:
    def __init__(self, client: LLMClient, sanitizer: DataSanitizer | None = None) -> None:
        self._client = client
        self._sanitizer = sanitizer if sanitizer is not None else DataSanitizer()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            sanitized = replace(
                request,
                messages=tuple(self._sanitize_message(message) for message in request.messages),
                system_instructions=(
                    self._sanitizer.sanitize_text(request.system_instructions)
                    if request.system_instructions is not None else None
                ),
            )
        except Exception:
            raise LLMError("LLM request sanitization failed") from None
        return await self._client.complete(sanitized)

    def _sanitize_call(self, call: ToolCall) -> ToolCall:
        return replace(call, arguments=self._sanitizer.sanitize_arguments(call.arguments))

    def _sanitize_message(self, message: Message) -> Message:
        content = self._sanitizer.sanitize_text(message.content)
        if isinstance(message, AssistantMessage):
            return replace(
                message,
                content=content,
                tool_calls=tuple(self._sanitize_call(call) for call in message.tool_calls),
                reasoning=(
                    self._sanitizer.sanitize_text(message.reasoning)
                    if message.reasoning is not None else None
                ),
            )
        if isinstance(message, ToolResult):
            return replace(message, content=content, call=self._sanitize_call(message.call))
        if isinstance(message, TextMessage):
            return replace(message, content=content)
        raise TypeError("Unsupported LLM message type")
