"""Check external workers in the mixed local and cloud gateway case."""

from __future__ import annotations

import httpx
import pytest


def check_provider_key(provider: str, base_url: str, api_key: str) -> None:
    """Check model discovery without reading a body that may echo the key."""
    if not api_key.isascii():
        pytest.fail(f"{provider} API key contains non-ASCII characters", pytrace=False)

    try:
        with httpx.stream(
            "GET",
            f"{base_url}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        ) as response:
            if response.is_success:
                return
            status = response.status_code
            if status in (401, 403):
                message = f"{provider} refused the API key (HTTP {status})"
            elif response.is_server_error:
                message = f"{provider} could not be reached (HTTP {status})"
            else:
                message = f"{provider} /v1/models returned HTTP {status}"
    except httpx.RequestError:
        message = f"{provider} could not be reached"

    # A transport exception can quote the Authorization header in its traceback.
    pytest.fail(message, pytrace=False)


def check_registration(provider: str, gateway_url: str, worker_id: str) -> None:
    """A failed registration is absent from /workers but keeps its error at its ID."""
    path = f"/workers/{worker_id}"
    failure = f"{provider} registration lookup failed"
    try:
        response = httpx.get(f"{gateway_url}{path}", timeout=5.0)
    except httpx.RequestError:
        pytest.fail(f"{failure} (GET {path}, gateway could not be reached)", pytrace=False)
    if response.status_code != 200:
        pytest.fail(f"{failure} (GET {path}, HTTP {response.status_code})", pytrace=False)

    job = response.json().get("job_status")
    if job and job["status"] == "failed":
        pytest.fail(f"{provider} registration failed: {job['message']}", pytrace=False)
