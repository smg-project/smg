"""CPU checks for the mixed worker case's provider and registration failures."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
import pytest
from infra.cloud_workers import check_provider_key, check_registration
from infra.no_startup_profile import no_startup_profile  # noqa: F401


@pytest.fixture(autouse=True)
def _keep_loopback_local(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")


@pytest.mark.parametrize(
    ("status", "failure"),
    [
        (200, None),
        (401, "OpenAI refused the API key (HTTP 401)"),
        (403, "OpenAI refused the API key (HTTP 403)"),
        (500, "OpenAI could not be reached (HTTP 500)"),
    ],
)
def test_key_check_sends_one_bearer_request_and_never_echoes_the_key(status, failure):
    seen = []

    class Models(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b"Incorrect API key: private-...-suffix")

        def log_message(self, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), Models) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            if failure is None:
                check_provider_key("OpenAI", url, "private-test-suffix")
            else:
                with pytest.raises(pytest.fail.Exception) as error:
                    check_provider_key("OpenAI", url, "private-test-suffix")
                assert str(error.value) == failure
        finally:
            server.shutdown()
            thread.join()
    assert seen == [("/v1/models", "Bearer private-test-suffix")]


def test_closed_port_reports_an_unreachable_provider():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        with pytest.raises(pytest.fail.Exception) as error:
            check_provider_key("xAI", f"http://127.0.0.1:{sock.getsockname()[1]}", "private-key")
    assert str(error.value) == "xAI could not be reached"


@pytest.mark.parametrize(
    ("key", "failure"),
    [
        ("private-key", "xAI could not be reached"),
        ("private–key", "xAI API key contains non-ASCII characters"),
    ],
    ids=["transport", "non-ascii"],
)
def test_header_errors_cannot_expose_the_bearer(monkeypatch, key, failure):
    def refuse(self, request):
        raise httpx.LocalProtocolError(request.headers["Authorization"])

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    with pytest.raises(pytest.fail.Exception) as error:
        check_provider_key("xAI", "https://provider.invalid", key)
    assert str(error.value) == failure
    assert not error.value.pytrace
    assert error.value.__context__ is None


@pytest.mark.parametrize("status", [403, 404, 500, None])
def test_registration_lookup_errors_are_not_pending_jobs(monkeypatch, status):
    def respond(self, request):
        assert request.url.path == "/workers/w1"
        if status is None:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(status)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    with pytest.raises(pytest.fail.Exception) as error:
        check_registration("OpenAI", "http://gateway.invalid", "w1")
    reason = f"HTTP {status}" if status is not None else "gateway could not be reached"
    assert str(error.value) == f"OpenAI registration lookup failed (GET /workers/w1, {reason})"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning:router.test_worker_api")
@pytest.mark.parametrize(
    ("openai_status", "xai_status", "list_status", "failure"),
    [
        (401, 200, 200, "OpenAI refused the API key (HTTP 401)"),
        (200, 403, 200, "xAI refused the API key (HTTP 403)"),
        (200, 500, 200, "xAI could not be reached (HTTP 500)"),
        (200, 200, 503, "GET /workers returned 503: unavailable"),
        (200, 200, 200, "xAI registration failed: discovery failed"),
    ],
)
def test_mixed_workers_stop_at_the_first_provider_or_registration_failure(
    monkeypatch, openai_status, xai_status, list_status, failure
):
    from router import test_worker_api as case

    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    ids = {"https://api.openai.com": "w1", "https://api.x.ai": "w2"}
    checks = []
    registrations: list[dict[str, str | bool]] = []

    def respond(self, request):
        if request.url.path == "/v1/models":
            assert request.method == "GET"
            assert set(request.extensions["timeout"].values()) == {5.0}
            checks.append((str(request.url), request.headers["Authorization"]))
            status = openai_status if request.url.host == "api.openai.com" else xai_status
            return httpx.Response(status)
        if request.method == "POST":
            assert str(request.url) == f"{gateway.base_url}/workers"
            spec = json.loads(request.content)
            url = spec["url"]
            if url in ids:
                registrations.append(spec)
            return httpx.Response(202, json={"worker_id": ids.get(url, "local")})
        if request.url.path == "/workers":
            if list_status != 200:
                return httpx.Response(list_status, text="unavailable")
            # Local ranks can fill the count while an external registration has failed.
            ranks = [{"id": f"rank{i}", "is_healthy": True} for i in range(6)]
            return httpx.Response(200, json={"workers": ranks})
        if request.url.path == "/workers/w1":
            return httpx.Response(200, json={"job_status": {"status": "processing"}})
        assert request.url.path == "/workers/w2"
        job = {"job_type": "AddWorker", "status": "failed", "message": "discovery failed"}
        return httpx.Response(200, json={"status": "pending", "job_status": job})

    def start_workers(model, *args, **kwargs):
        assert openai_status == xai_status == 200
        assert checks == [
            ("https://api.openai.com/v1/models", "Bearer openai-key"),
            ("https://api.x.ai/v1/models", "Bearer xai-key"),
        ]
        return [SimpleNamespace(model_id=model, base_url="http://local")]

    def start_gateway(*, env=None, **kwargs):
        assert env is None

    def unexpected_sleep(seconds):
        pytest.fail("waited after the registration failed")

    gateway = case.Gateway(port=8000, prometheus_port=8001)
    monkeypatch.setattr(gateway, "start", start_gateway)
    monkeypatch.setattr(case, "Gateway", lambda: gateway)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    monkeypatch.setattr(case, "start_workers", start_workers)
    monkeypatch.setattr(case, "stop_workers", lambda workers: None)
    monkeypatch.setattr(
        case, "time", SimpleNamespace(perf_counter=lambda: 0, sleep=unexpected_sleep)
    )
    with pytest.raises(pytest.fail.Exception if list_status == 200 else RuntimeError) as error:
        case.TestIGWMixedWorkerClassification().test_mixed_local_and_external_workers()
    assert str(error.value) == failure
    assert len(checks) == (2 if openai_status == 200 else 1)
    if openai_status == xai_status == 200:
        assert registrations == [
            {
                "url": "https://api.openai.com",
                "api_key": "openai-key",
                "runtime": "external",
                "disable_health_check": True,
            },
            {
                "url": "https://api.x.ai",
                "api_key": "xai-key",
                "runtime": "external",
                "disable_health_check": True,
            },
        ]
