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
_CONNECTION_CREDENTIALS = re.compile(
    r"(\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|https?)://)"
    r"[^/\s?#<>\"']+@(?=[\w\[])",
    re.IGNORECASE,
)
_JWT = re.compile(
    r"(?<![\w.-])e[w-z0-9_-][A-Za-z0-9_-]*\."
    r"(?:[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r"|[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*)(?![\w-]|\.[\w-])"
)
_FIELD = r"""(?:[\w.-]+|["'][^"'\r\n]+["'])[ \t]*[:=]"""
# A quoted value can use a compact separator. For bare values a separator
# without whitespace may be part of the credential, even before key=value.
_BARE_VALUE = rf"(?:(?![,;][ \t]+{_FIELD})\S)+"
_QUOTED_TAIL = rf"(?:(?![,;][ \t]*{_FIELD}){_BARE_VALUE})?"
_ASSIGNMENT = re.compile(
    rf"""(?P<prefix>(?<![\w-])["']?{_SECRET_LABEL}["']?[ \t]*[:=][ \t]*)"""
    rf"""(?:(?P<quoted>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'){_QUOTED_TAIL}|"""
    rf"""["'][^\r\n]*|(?:Bearer[ \t]+)?{_BARE_VALUE})""",
    re.IGNORECASE,
)
_TEXT_BOUNDARY = re.compile(
    _ASSIGNMENT.pattern + r'|(?P<json_start>\{(?=\s*["}])|\[(?=\s*["{\[\]0-9tfn-]))',
    _ASSIGNMENT.flags,
)
_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+?^_{}|~-]+@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}(?![\w-])"
)


def _redact_assignment(match: re.Match[str]) -> str:
    quoted = match["quoted"]
    quote = quoted[0] if quoted else ""
    return f"{match['prefix']}{quote}{_REDACTED}{quote}"


def _unique_json_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class DataSanitizer:
    """Redact recognized credential formats and email addresses."""

    def sanitize_text(self, text: str) -> str:
        # Parse JSON fragments before redacting their contents. An assignment
        # that starts first owns its value, even if it contains JSON-like text.
        decoder = json.JSONDecoder(object_pairs_hook=_unique_json_object)
        parts: list[str] = []
        cursor = plain_start = 0
        while match := _TEXT_BOUNDARY.search(text, cursor):
            cursor = match.end()
            if not match["json_start"]:
                continue
            try:
                document, end = decoder.raw_decode(text, match.start())
            except json.JSONDecodeError:
                continue
            parts.append(self._sanitize_plain_text(text[plain_start:match.start()]))
            sanitized = self._sanitize_value(document)
            parts.append(
                text[match.start():end] if sanitized == document
                else json.dumps(sanitized, ensure_ascii=False)
            )
            cursor = plain_start = end

        parts.append(self._sanitize_plain_text(text[plain_start:]))
        return "".join(parts)

    def _sanitize_plain_text(self, text: str) -> str:
        text = _CONNECTION_CREDENTIALS.sub(r"\g<1>[REDACTED]@", text)
        text = _ASSIGNMENT.sub(_redact_assignment, text)
        text = _BEARER.sub(r"\g<1>[REDACTED]", text)
        text = _EMAIL.sub("[EMAIL]", text)
        return _JWT.sub(_REDACTED, text)

    def sanitize_arguments(self, arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return self._sanitize_object(arguments, sensitive=False)

    def _sanitize_object(
        self, value: dict[str, JsonValue], sensitive: bool
    ) -> dict[str, JsonValue]:
        sanitized: dict[str, JsonValue] = {}
        for key, item in value.items():
            sanitized_key = self._sanitize_plain_text(key)
            if sanitized_key in sanitized:
                raise ValueError("Sanitized JSON keys collide")
            sanitized[sanitized_key] = self._sanitize_value(
                item, sensitive or bool(_SECRET_KEY.fullmatch(key))
            )
        return sanitized

    def _sanitize_value(self, value: JsonValue, sensitive: bool = False) -> JsonValue:
        if isinstance(value, dict):
            return self._sanitize_object(value, sensitive)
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
