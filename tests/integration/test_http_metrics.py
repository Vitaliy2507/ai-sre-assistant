import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from app import http_metrics, main


@pytest.fixture
def metrics_app() -> tuple[FastAPI, CollectorRegistry]:
    app = FastAPI()
    registry = CollectorRegistry()
    http_metrics.install_http_metrics(app, registry)

    @app.get("/jobs/{job_id:int}")
    def job(job_id: int) -> dict[str, int]:
        return {"job_id": job_id}

    @app.get("/handled-error")
    def handled_error() -> None:
        raise HTTPException(503, "Unavailable")

    @app.get("/unhandled-error")
    def unhandled_error() -> None:
        raise RuntimeError("private error details")

    return app, registry


def test_application_exposes_prometheus_metrics() -> None:
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=")
    assert "# TYPE http_requests_total counter" in response.text
    assert "# TYPE http_request_duration_seconds histogram" in response.text


def test_request_count_and_latency_use_normalized_route(metrics_app, monkeypatch) -> None:
    app, registry = metrics_app
    times = iter((1.0, 421.0, 500.0, 501.0))
    monkeypatch.setattr(http_metrics, "monotonic", lambda: next(times))
    labels = {"method": "GET", "route": "/jobs/{job_id}", "status_code": "200"}

    with TestClient(app) as client:
        assert client.get("/jobs/123?correlation_id=private-id").status_code == 200
        assert client.get("/jobs/456").status_code == 200
        response = client.get("/metrics")

    assert registry.get_sample_value("http_requests_total", labels) == 2
    assert registry.get_sample_value("http_request_duration_seconds_count", labels) == 2
    assert registry.get_sample_value("http_request_duration_seconds_sum", labels) == 421
    assert registry.get_sample_value("http_request_duration_seconds_bucket", labels | {"le": "300.0"}) == 1
    assert registry.get_sample_value("http_request_duration_seconds_bucket", labels | {"le": "600.0"}) == 2
    assert "private-id" not in response.text
    assert "/jobs/123" not in response.text
    assert "/jobs/456" not in response.text


def test_error_metrics_preserve_existing_responses_and_exception_propagation(metrics_app) -> None:
    app, registry = metrics_app
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/handled-error").json() == {"detail": "Unavailable"}
        assert client.post("/jobs/123").status_code == 405
        response = client.get("/unhandled-error")
        assert response.status_code == 500
        assert response.text == "Internal Server Error"

    with TestClient(app) as client, pytest.raises(RuntimeError, match="private error details"):
        client.get("/unhandled-error")

    for method, route, status, count in (
        ("GET", "/handled-error", "503", 1),
        ("POST", "/jobs/{job_id}", "405", 1),
        ("GET", "/unhandled-error", "500", 2),
    ):
        labels = {"method": method, "route": route, "status_code": status}
        assert registry.get_sample_value("http_requests_total", labels) == count
        assert registry.get_sample_value("http_request_duration_seconds_count", labels) == count


def test_unmatched_requests_share_a_bounded_route_label(metrics_app) -> None:
    app, registry = metrics_app
    with TestClient(app) as client:
        assert client.get("/missing/private-one").status_code == 404
        assert client.get("/different/private-two").status_code == 404
        assert client.request("CUSTOM-METHOD", "/missing").status_code == 404
        response = client.get("/metrics")

    assert registry.get_sample_value(
        "http_requests_total", {"method": "GET", "route": "unmatched", "status_code": "404"}
    ) == 2
    assert registry.get_sample_value(
        "http_requests_total", {"method": "OTHER", "route": "unmatched", "status_code": "404"}
    ) == 1
    assert "private-one" not in response.text
    assert "private-two" not in response.text
    assert "CUSTOM-METHOD" not in response.text


def test_metrics_endpoint_does_not_record_its_own_requests(metrics_app) -> None:
    app, registry = metrics_app
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.post("/metrics").status_code == 405

    assert all(not metric.samples for metric in registry.collect())


def test_latency_separates_success_and_failure_on_same_route(metrics_app) -> None:
    app, registry = metrics_app

    @app.post("/incident/analyze")
    def analyze(fail: bool = False) -> dict:
        if fail:
            raise HTTPException(503)
        return {}

    with TestClient(app) as client:
        for fail in (False, False, True):
            client.post("/incident/analyze", params={"fail": fail})

    for status, expected in (("200", 2), ("503", 1)):
        labels = {"method": "POST", "route": "/incident/analyze", "status_code": status}
        assert registry.get_sample_value("http_request_duration_seconds_count", labels) == expected
