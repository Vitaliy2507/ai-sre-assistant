import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent import InvestigationResult, InvestigationStatus

TOKEN = "test-only-placeholder"
PATH = "/webhooks/alertmanager"
LABELS = {"alertname": "SlowCheckout", "service": "checkout", "ai_investigation": "true"}
ALERT = {
    "status": "firing", "labels": LABELS, "fingerprint": "abc",
    "startsAt": "2026-12-01T12:00:00Z", "endsAt": "0001-01-01T00:00:00Z",
    "annotations": {"summary": "Latency", "description": "password=private-value"},
    "generatorURL": "http://prometheus/graph",
}


def payload(*alerts):
    return {"version": "4", "status": "firing", "alerts": list(alerts),
            "groupKey": "{}", "truncatedAlerts": 0, "receiver": "assistant",
            "commonLabels": LABELS, "groupLabels": {}, "commonAnnotations": {},
            "externalURL": "http://alertmanager"}


@pytest.fixture
def endpoint(monkeypatch):
    investigate = AsyncMock(return_value=InvestigationResult(InvestigationStatus.COMPLETED, 1, "secret"))

    @asynccontextmanager
    async def factory():
        yield SimpleNamespace(investigate=investigate)

    monkeypatch.setitem(main.app.dependency_overrides, main.get_orchestrator_factory, lambda: factory)
    monkeypatch.setenv("MAX_INVESTIGATION_QUEUE_SIZE", "2")
    monkeypatch.setenv("ALERTMANAGER_WEBHOOK_TOKEN", TOKEN)
    with TestClient(main.app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
        yield client, investigate


def test_firing_mixed_group_and_idempotency(endpoint):
    client, investigate = endpoint
    result = client.post(PATH, json=payload(ALERT, ALERT, ALERT | {"status": "resolved"}))
    assert result.status_code == 202
    assert result.json() == {"accepted": 1, "duplicate": 1, "ignored": 1, "rejected": 0}
    retry = client.post(PATH, json=payload(ALERT | {"startsAt": "2026-12-01T15:00:00.000+03:00"}))
    assert retry.status_code == 200 and retry.json()["duplicate"] == 1
    assert client.post(PATH, json=payload(ALERT | {"startsAt": "2026-12-01T12:00:00.000000001Z"})).status_code == 202
    client.portal.call(main.app.state.investigations.queue.join)
    assert investigate.await_count == 2
    request = investigate.await_args.args[0]
    assert request.service == "checkout" and "Latency" in request.description
    assert "private-value" not in request.description
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("changes", [
    {"status": "resolved"}, {"labels": {}}, {"labels": LABELS | {"ai_investigation": "True"}},
    *[{"labels": LABELS | {"alertname": name}} for name in
      ("HighLLMLatency", "HighLLMErrorRate", "AIServiceDown")],
    {"labels": LABELS | {"job": "ai-sre-assistant-dev"}},
    {"labels": LABELS | {"service": "ai-sre-assistant"}},
])
def test_ignored(endpoint, changes):
    client, investigate = endpoint
    response = client.post(PATH, json=payload(ALERT | changes))
    assert response.status_code == 200 and response.json()["ignored"] == 1
    investigate.assert_not_awaited()


@pytest.mark.parametrize("invalid", [
    {"version": "3"}, {"alerts": []}, {"alerts": [ALERT] * 101}, {"status": "unknown"},
    *[{"alerts": [ALERT, ALERT | changes]} for changes in [
        {"startsAt": "2026-12-01T12:00:00"}, {"fingerprint": " "}, {"status": "pending"},
        {"labels": {"x": True}}, {"annotations": {"summary": "x" * 8193}},
    ]],
])
def test_invalid_group_does_not_echo_input(endpoint, invalid):
    client, investigate = endpoint
    response = client.post(PATH, json=payload(ALERT) | invalid)
    assert response.status_code == 422 and "private-value" not in response.text
    investigate.assert_not_awaited()


def test_metrics_and_batch_overflow(endpoint):
    client, investigate = endpoint
    def count(metric, **labels):
        return main.metrics_registry.get_sample_value(metric, labels) or 0

    metric = "ai_investigation_queue_rejections_total"
    before = count(metric, reason="queue")
    accepted = count("ai_alertmanager_alerts_total", outcome="accepted")
    completed = count("ai_background_investigations_total", outcome="completed")
    invalid = count("ai_alertmanager_requests_total", outcome="invalid")
    assert client.post(PATH, content=b"x" * 1048577).status_code == 422
    assert count("ai_alertmanager_requests_total", outcome="invalid") == invalid + 1
    alerts = [ALERT | {"fingerprint": str(i)} for i in range(3)]
    result = client.post(PATH, json=payload(*alerts))
    assert result.status_code == 503 and result.json()["rejected"] == 3
    assert count(metric, reason="queue") == before + 1
    assert client.post(PATH, json=payload(*alerts[:2])).status_code == 202
    client.portal.call(main.app.state.investigations.queue.join)
    assert investigate.await_count == 2
    assert count("ai_alertmanager_alerts_total", outcome="accepted") == accepted + 2
    assert count("ai_background_investigations_total", outcome="completed") == completed + 2
    assert "private-value" not in client.get("/metrics").text


def test_unprocessable_annotation_rejects_whole_group(endpoint):
    client, investigate = endpoint
    for text in ("[" * 3000 + "]" * 3000, '{"private-value":1,"private-value":2}'):
        bad = ALERT | {"fingerprint": "bad", "annotations": {"summary": text}}
        response = client.post(PATH, json=payload(ALERT, bad))
        assert response.status_code == 422 and "private-value" not in response.text
    investigate.assert_not_awaited()
    assert client.post(PATH, json=payload(ALERT)).status_code == 202


def assert_no_work():
    queue = main.app.state.investigations
    assert queue.queue.empty()
    assert not queue.pending
    assert not queue.completed


@pytest.mark.parametrize("configured", [None, "", " \t "])
def test_disabled_webhook_leaves_other_routes_available(monkeypatch, tmp_path, configured):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("alertmanager_webhook_token", raising=False)
    if configured is None:
        monkeypatch.delenv("ALERTMANAGER_WEBHOOK_TOKEN", raising=False)
    else:
        monkeypatch.setenv("ALERTMANAGER_WEBHOOK_TOKEN", configured)
    with TestClient(main.app) as client:
        for body in ({"content": b"invalid"}, {"json": payload(ALERT)}):
            response = client.post(PATH, headers={"Authorization": f"Bearer {TOKEN}"}, **body)
            assert response.status_code == 503
            assert TOKEN not in response.text
        assert_no_work()
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/metrics").status_code == 200
        incident = {"service": "test", "severity": "info", "description": "test", "duration": 1}
        assert client.post("/incident", json=incident).json()["analysis"] == "NORMAL"


@pytest.mark.parametrize("values", [
    [], [""], ["Bearer"], ["Bearer "], [f"Basic {TOKEN}"], [f"Bearer  {TOKEN}"],
    [f"Bearer\t{TOKEN}"], [f"Bearer {TOKEN} "], [f"Bearer {TOKEN} extra"],
    [f"Bearer {TOKEN}, Bearer {TOKEN}"], ["Bearer wrong-placeholder"],
    [f"Bearer {TOKEN}", f"Bearer {TOKEN}"], ["Bearer wrong-placeholder", f"Bearer {TOKEN}"],
])
def test_unauthorized_before_body_read(endpoint, values, monkeypatch, caplog):
    client, investigate = endpoint
    del client.headers["authorization"]
    headers = [("Authorization", value) for value in values]

    def unexpected_read(*args):
        pytest.fail("Unauthorized request read the body")

    with monkeypatch.context() as patch:
        patch.setattr(main.Request, "stream", unexpected_read)
        for body in ({"content": b"invalid"}, {"json": payload(ALERT)}):
            response = client.post(PATH, headers=headers, **body)
            assert response.status_code == 401
            assert response.headers["WWW-Authenticate"] == "Bearer"
            assert not any(response.json().values())
    assert_no_work()
    investigate.assert_not_awaited()
    retry = client.post(PATH, headers={"Authorization": f"bearer {TOKEN}"}, json=payload(ALERT))
    assert retry.status_code == 202
    output = response.text + retry.text + client.get("/metrics").text + caplog.text
    for value in (TOKEN, "wrong-placeholder"):
        assert value not in output


@pytest.fixture
def upstream_notification():
    path = Path(__file__).parents[1] / "fixtures" / "alertmanager-v0.35.1.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("legacy", [False, True])
def test_upstream_notification_and_retry(endpoint, upstream_notification, legacy):
    client, investigate = endpoint
    if legacy:
        del upstream_notification["notification_reason"]
        del upstream_notification["routeLabels"]
    first = client.post(PATH, json=upstream_notification)
    assert first.status_code == 202 and first.json()["accepted"] == 1
    client.portal.call(main.app.state.investigations.queue.join)
    retry = client.post(PATH, json=upstream_notification)
    assert retry.status_code == 200 and retry.json()["duplicate"] == 1
    investigate.assert_awaited_once()


@pytest.mark.parametrize("extra", [
    {"notification_reason": "x" * 8193},
    {"routeLabels": {"team": "x" * 1025}},
    {"routeLabels": {"x" * 254: "team"}},
    {"routeLabels": {str(i): "team" for i in range(65)}},
    {"routeLabels": {"team": False}},
    {"unknown": "unexpected"},
])
def test_upstream_metadata_bounds(endpoint, upstream_notification, extra):
    client, investigate = endpoint
    assert client.post(PATH, json=upstream_notification | extra).status_code == 422
    assert_no_work()
    investigate.assert_not_awaited()


def test_route_labels_cannot_opt_in(endpoint, upstream_notification):
    client, investigate = endpoint
    del upstream_notification["alerts"][0]["labels"]["ai_investigation"]
    upstream_notification["routeLabels"]["ai_investigation"] = "true"
    response = client.post(PATH, json=upstream_notification)
    assert response.status_code == 200 and response.json()["ignored"] == 1
    investigate.assert_not_awaited()


@pytest.mark.parametrize(("extra", "kind", "field"), [
    ({"private-key": "private-content"}, "extra_forbidden", "body"),
    ({"alerts": [ALERT | {"private-key": "private-content"}]}, "extra_forbidden", "alerts"),
    ({"routeLabels": {"private-key": ["private-content"]}}, "string_type", "routeLabels"),
    ({"alerts": [ALERT | {"labels": {"private-key": 123}}]}, "string_type", "alerts.labels"),
    ({"notification_reason": "private-content" * 600}, "string_too_long", "notification_reason"),
])
def test_validation_log_only_contains_safe_categories(endpoint, caplog, extra, kind, field):
    client, _ = endpoint
    result = client.post(PATH, json=payload(ALERT) | extra)
    assert result.status_code == 422
    records = [record for record in caplog.records if record.name == main.logger.name]
    assert len(records) == 1
    record = records[0]
    assert (record.validation_type, record.validation_field) == (kind, field)
    assert record.exc_info is None
    for private in ("private-key", "private-content", "private-value", TOKEN):
        assert private not in repr(vars(record))
