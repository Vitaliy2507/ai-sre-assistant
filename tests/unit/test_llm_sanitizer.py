import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import JsonValue

from app.llm import (
    AssistantMessage,
    DataSanitizer,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    SanitizingLLMClient,
    TextMessage,
    ToolCall,
    ToolDefinition,
    ToolResult,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Authorization: bearer abc.def+/==", "Authorization: bearer [REDACTED]"),
        ("password='with spaces!'", "password='[REDACTED]'"),
        ('PASSWORD: "quote \\" text"', 'PASSWORD: "[REDACTED]"'),
        ("X-API-Key: sample-key", "X-API-Key: [REDACTED]"),
        ("api key = example-key", "api key = [REDACTED]"),
        ("accessToken=example-access", "accessToken=[REDACTED]"),
        ("refresh_token: Bearer example-refresh", "refresh_token: [REDACTED]"),
        ("password=ab;cd,ef![]{}=xyz next=timeout", "password=[REDACTED] next=timeout"),
        ('password="ab;cd,ef![]{}=xyz" next=timeout', 'password="[REDACTED]" next=timeout'),
        ('password="ab;cd";status=503,service=payment',
         'password="[REDACTED]";status=503,service=payment'),
        ("password=ab;cd,key=sample; status=503,service=payment",
         "password=[REDACTED]; status=503,service=payment"),
        ("password=ab, status=503,service=payment", "password=[REDACTED], status=503,service=payment"),
        ('access_token=Bearer ab;part=sample, status=503', 'access_token=[REDACTED], status=503'),
        ("password=ab;status=secret;service=secret next=timeout",
         "password=[REDACTED] next=timeout"),
        ('password="two words"suffix;part=sample status=503',
         'password="[REDACTED]" status=503'),
        ('password=prefix{"part":"sample"}suffix status=503', 'password=[REDACTED] status=503'),
        ("JWT eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.example_sig. Timeout",
         "JWT [REDACTED]. Timeout"),
        ("Encrypted JWT eyJhbGciOiJkaXIifQ..sample_iv.ciphertext.example_tag",
         "Encrypted JWT [REDACTED]"),
        ("Contact sre+alerts@example.org.", "Contact [EMAIL]."),
        ("owner=sre@example.org service=payment", "owner=[EMAIL] service=payment"),
        ("2026-12-16T12:03:00Z payment-service tx-123 timeout",
         "2026-12-16T12:03:00Z payment-service tx-123 timeout"),
    ],
)
def test_secret_formats_are_redacted_idempotently(text: str, expected: str) -> None:
    sanitizer = DataSanitizer()
    assert sanitizer.sanitize_text(text) == expected
    assert sanitizer.sanitize_text(expected) == expected


def test_json_context_preserves_multiline_text_and_escaped_values() -> None:
    document = {
        "incident": {
            "description": 'Строка 1: {"api_key": "contains \\"quotes\\""}\n'
                           "Строка 2: Bearer sample.bearer",
            "service": "payment-service",
            "correlation_id": "tx-123",
        },
        "reference_context": {"runbooks": "Owner: sre@example.org\nRun diagnostics"},
        "refresh_token": "a multiline\nvalue",
    }

    sanitizer = DataSanitizer()
    sanitized = sanitizer.sanitize_text(json.dumps(document, ensure_ascii=False))

    assert json.loads(sanitized) == {
        "incident": {
            "description": 'Строка 1: {"api_key": "[REDACTED]"}\n'
                           "Строка 2: Bearer [REDACTED]",
            "service": "payment-service",
            "correlation_id": "tx-123",
        },
        "reference_context": {"runbooks": "Owner: [EMAIL]\nRun diagnostics"},
        "refresh_token": "[REDACTED]",
    }
    assert sanitizer.sanitize_text(sanitized) == sanitized


def test_embedded_json_preserves_adjacent_fields_and_delimiters() -> None:
    sanitizer = DataSanitizer()
    text = (
        'ts=12:01 event={"password":123,"status":503,"service":"payment"}'
        ' trace=[{"accessToken":true,"attempt":2}] correlation_id=tx-123'
    )
    sanitized = sanitizer.sanitize_text(text)

    assert sanitized == (
        'ts=12:01 event={"password": "[REDACTED]", "status": 503, "service": "payment"}'
        ' trace=[{"accessToken": "[REDACTED]", "attempt": 2}] correlation_id=tx-123'
    )
    assert sanitizer.sanitize_text(sanitized) == sanitized


def test_embedded_json_key_collision_fails_closed() -> None:
    with pytest.raises(ValueError, match="Sanitized JSON keys collide"):
        DataSanitizer().sanitize_text('event={"sre@example.org":1,"ops@example.org":2}')


@pytest.mark.parametrize(
    "scheme", ["postgresql", "postgres", "mysql", "mongodb", "mongodb+srv", "redis", "rediss",
               "http", "https"],
)
def test_connection_url_credentials_are_redacted(scheme: str) -> None:
    sanitizer = DataSanitizer()
    text = f"Timeout connecting to {scheme}://user%40example.org:p%40ss;word@db.example.org:123/db"
    expected = f"Timeout connecting to {scheme}://[REDACTED]@db.example.org:123/db"
    assert sanitizer.sanitize_text(text) == expected
    assert sanitizer.sanitize_text(expected) == expected


def test_duplicate_json_keys_fail_closed() -> None:
    text = '{"password": "discarded-secret", "password": null}'
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        DataSanitizer().sanitize_text(text)


def test_dynamic_json_keys_are_redacted_without_mutating_data() -> None:
    original: dict[str, JsonValue] = {
        "filters": {
            "sre@example.org": {"password": "example-password", "timeout": 30},
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.example_sig": "error",
        }
    }
    snapshot = deepcopy(original)
    expected: dict[str, JsonValue] = {
        "filters": {"[EMAIL]": {"password": "[REDACTED]", "timeout": 30}, "[REDACTED]": "error"}
    }
    sanitizer = DataSanitizer()

    assert sanitizer.sanitize_arguments(original) == expected
    assert sanitizer.sanitize_arguments(expected) == expected
    assert json.loads(sanitizer.sanitize_text(json.dumps(original))) == expected
    assert original == snapshot


@pytest.mark.parametrize("second_key", ["ops@example.org", "[EMAIL]"])
def test_sanitized_json_key_collisions_fail_closed(second_key: str) -> None:
    sanitizer = DataSanitizer()
    original: dict[str, JsonValue] = {"sre@example.org": "first", second_key: "second"}
    with pytest.raises(ValueError, match="Sanitized JSON keys collide"):
        sanitizer.sanitize_arguments(original)
    with pytest.raises(ValueError, match="Sanitized JSON keys collide"):
        sanitizer.sanitize_text(json.dumps(original))

    provider = AsyncMock(spec=LLMClient)
    call = ToolCall("search_logs", original)
    request = LLMRequest((AssistantMessage("", (call,)),))
    with pytest.raises(LLMError, match="LLM request sanitization failed"):
        asyncio.run(SanitizingLLMClient(provider).complete(request))
    provider.complete.assert_not_awaited()


def test_decorator_sanitizes_request_without_mutating_history_or_tool_metadata() -> None:
    provider = AsyncMock(spec=LLMClient)
    provider.complete.return_value = LLMResponse(AssistantMessage("Report"))
    call = ToolCall("search_logs", {
        "filters": [{"API_KEY": "example-key", "owner": "sre@example.org"}, 4, True, None],
        "access_token": 12345,
        "query": "trace tx-123",
    }, call_id="original-call-id")
    tool = ToolDefinition("search_logs", "Read diagnostics", {"type": "object"})
    request = LLMRequest(
        messages=(
            TextMessage("user", "password=example-password"),
            AssistantMessage("Bearer sample-token", (call,), "Refresh-token: example-refresh"),
            ToolResult(call, "Error 504 for tx-123 (sre@example.org)", is_error=True),
        ),
        tools=(tool,),
        system_instructions="Use evidence.",
    )
    original = deepcopy(request)

    assert asyncio.run(SanitizingLLMClient(provider).complete(request)) is provider.complete.return_value

    provider.complete.assert_awaited_once()
    outbound = provider.complete.await_args.args[0]
    sanitized_call = ToolCall("search_logs", {
        "filters": [{"API_KEY": "[REDACTED]", "owner": "[EMAIL]"}, 4, True, None],
        "access_token": "[REDACTED]",
        "query": "trace tx-123",
    }, call_id="original-call-id")
    assert outbound.messages == (
        TextMessage("user", "password=[REDACTED]"),
        AssistantMessage("Bearer [REDACTED]", (sanitized_call,), "Refresh-token: [REDACTED]"),
        ToolResult(sanitized_call, "Error 504 for tx-123 ([EMAIL])", is_error=True),
    )
    assert outbound.tools == request.tools
    assert outbound.system_instructions == request.system_instructions
    assert request == original


def test_sanitization_failure_does_not_invoke_provider_or_expose_raw_details() -> None:
    provider = AsyncMock(spec=LLMClient)
    sanitizer = Mock(spec=DataSanitizer)
    sanitizer.sanitize_text.side_effect = ValueError("password=example-password")
    client = SanitizingLLMClient(provider, sanitizer)

    with pytest.raises(LLMError, match="^LLM request sanitization failed$") as captured:
        asyncio.run(client.complete(LLMRequest((TextMessage("user", "password=example-password"),))))

    assert captured.value.__suppress_context__
    provider.complete.assert_not_awaited()
