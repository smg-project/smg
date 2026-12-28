"""The encode-prefill-decode gRPC path on each scheduler wire the mock serves, on the CPU row.

The gateway's vLLM form of encode-prefill-decode sends a request's media to
one encode worker first (the encode stage's push arm): the encoder answers a token-less
completion with the media identity and one encoder-cache handle per item, the
prefill side receives the identity and the handles, the decode side the
identity alone. The mock worker serves the encode role on this wire
(``--worker-type encode``): it advertises the producer side of the handoff
and names each media reference by a digest.

The TokenSpeed form sends the media to the encode worker's encoder service
(its ``Encode``) with one rendezvous room per media item, and hands the prefill
side those rooms with the encoder's bootstrap server in its
``encode_bootstrap_info``; the embedding would travel between the two engines
out of band. The mock worker serves the encode role on this wire too: its
``Encode`` accepts the media and the rooms, its prefill side checks that each
media item has a room, and nothing moves.

The SGLang form runs managed prepared-input EPD under ``--backend sglang``:
each role advertises a matching ``sglang_prepared`` capability contract (plus
``mm_processor=smg`` on the encode worker and a shared ``sglang_prepared_key``
across prefill and decode), the gateway calls the encode worker's
``SglangEncoder.Encode`` and relays the prefill side's ``PreparedDecodeInput``
to the decode side. The mock worker serves the encode role on this wire too:
the fixture states each role's capability through the mock's admin API
(``/admin/info/{port}``) before the gateway starts, the mock's ``Encode``
counts the media and answers an empty acknowledgement, and nothing moves.

Each class starts one encode, one prefill and one decode mock worker on its
wire, each running the mock's engine (so the admin pause has an engine to
hold), and drives three turns through the gateway: a text turn (prefill and
decode alone), an image turn (through the encoder) and the same image turn
streamed, with the roles read from ``/workers`` and the encode side from the
encode worker's own count of the encode requests it served (its admin API).

Usage:
    E2E_RUNTIME=mock E2E_ENGINE=mock pytest e2e_test/router/test_epd_scheduler_wires.py -v
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fixtures.mock_answers import class_workers
from infra.constants import WorkerType
from infra.streams import collect_streamed_chat

# The mock engine reads this model's tokenizer and chat template; an image
# turn needs a template with an image placeholder, so the model is the
# multimodal chat suite's (its files are json alone on the CPU lane).
_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

_LOG_DIR = Path(tempfile.gettempdir()) / f"smg-e2e-epd-wires-{os.getpid()}"
_GATEWAY_ARGS = ["--prefill-policy", "round_robin", "--decode-policy", "round_robin"]

_ANSWER = "The capital of France is Paris."
_QUESTION = [{"role": "user", "content": "What is the capital of France?"}]
# A solid 32x32 red PNG: the mock encoder names it by a digest and fetches nothing.
_RED_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzCMP5/"
    "un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg=="
)
_IMAGE_QUESTION = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What color is this image?"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_RED_PNG_B64}"}},
        ],
    }
]
_IMAGE_ANSWER = "The image is red."


def _registered_workers(gateway) -> list[dict]:
    resp = httpx.get(f"{gateway.base_url}/workers", timeout=5.0)
    assert resp.status_code == 200, f"GET /workers returned {resp.status_code}: {resp.text}"
    workers = resp.json().get("workers")
    assert workers, f"the gateway registered no worker: {resp.text}"
    return workers


def _by_role(gateway) -> dict[str, dict]:
    return {worker["worker_type"]: worker for worker in _registered_workers(gateway)}


def _class_worker(worker_type: WorkerType):
    """The class's one worker of `worker_type`."""
    workers = [w for w in class_workers() if w.worker_type == worker_type]
    assert len(workers) == 1, f"one {worker_type} worker expected: {workers}"
    return workers[0]


def _encodes_served() -> int:
    """The encoder completions the class's encode worker served so far, read
    off its admin API (the gateway counts no request on the encode side)."""
    resp = httpx.get(f"{_class_worker(WorkerType.ENCODE).admin_url}/admin/ops/all", timeout=5.0)
    assert resp.status_code == 200, f"GET /admin/ops/all returned {resp.status_code}: {resp.text}"
    return sum(int(entry.get("encodes") or 0) for entry in resp.json().get("workers") or [])


def _wait_for_encodes(count: int, turn: Future, timeout: float = 30.0) -> None:
    """Read the encode worker's count until it reaches `count`, `turn` has
    ended or `timeout` seconds have gone; the caller asserts the count."""
    deadline = time.monotonic() + timeout
    while _encodes_served() < count and not turn.done() and time.monotonic() < deadline:
        time.sleep(0.05)


def _engine_hook(worker, name: str) -> None:
    """The worker's engine hook `name` (``pause`` or ``resume``) on its admin API."""
    response = httpx.post(f"{worker.admin_url}/admin/fault/all/{name}", timeout=10.0)
    response.raise_for_status()


def _received_cursor(worker) -> int:
    """Latest receipt sequence number recorded on `worker`'s admin API."""
    resp = httpx.get(f"{worker.admin_url}/admin/received/all", timeout=5.0)
    assert resp.status_code == 200, (
        f"GET /admin/received/all returned {resp.status_code}: {resp.text}"
    )
    return int(resp.json().get("next") or 0)


def _received_request_ids(worker, since: int) -> list[str]:
    """Request IDs received by `worker` strictly after receipt sequence `since`."""
    resp = httpx.get(f"{worker.admin_url}/admin/received/all", params={"since": since}, timeout=5.0)
    assert resp.status_code == 200, (
        f"GET /admin/received/all returned {resp.status_code}: {resp.text}"
    )
    return [str(record["request_id"]) for record in resp.json().get("records") or []]


class _EncodePrefillDecodeTurns:
    """The three turns every wire's class drives: a text turn that needs no
    encoder, an image turn that goes through the encode worker and the same
    image turn streamed."""

    def _verify_image_turn_handoff(self, prefill_since: int, decode_since: int) -> None:
        """Wire-specific check run after each image turn completes."""

    def test_a_text_turn_runs_on_prefill_and_decode_alone(self, setup_backend, mock_answers):
        """A text turn needs no encoder: the scripted answer comes back with a
        stop and a usage, and the encode worker's count of encode requests stands."""
        _backend, model, client, _gateway = setup_backend
        encoded_before = _encodes_served()
        mock_answers.enqueue(_ANSWER)
        response = client.chat.completions.create(
            model=model, messages=_QUESTION, max_tokens=64, temperature=0
        )
        choice = response.choices[0]
        assert choice.message.content == _ANSWER
        assert choice.finish_reason == "stop"
        assert response.usage is not None and response.usage.completion_tokens > 0
        assert _encodes_served() == encoded_before

    def test_an_image_turn_runs_through_the_encoder(self, setup_backend, mock_answers):
        """An image turn goes to the encode worker (its count of encode
        requests rises by one) and to the prefill and the decode side: the
        decode side's scripted answer comes back with a stop and a usage.

        The decode worker stays paused until that count rose, and its
        scripted answer waits for the resume. The TokenSpeed wire sends the
        encode beside the prefill and decode sides and drops a send still in
        flight once the request is over; an engine's prefill side waits for
        the embedding, the mock's does not, so an answer that came back first
        could end the request ahead of its encode."""
        _backend, model, client, _gateway = setup_backend
        encoded_before = _encodes_served()
        prefill_before = _received_cursor(_class_worker(WorkerType.PREFILL))
        mock_answers.enqueue(_IMAGE_ANSWER)
        decode = _class_worker(WorkerType.DECODE)
        decode_before = _received_cursor(decode)
        with ThreadPoolExecutor(max_workers=1) as pool:
            _engine_hook(decode, "pause")
            try:
                turn = pool.submit(
                    client.chat.completions.create,
                    model=model,
                    messages=_IMAGE_QUESTION,
                    max_tokens=64,
                    temperature=0,
                )
                _wait_for_encodes(encoded_before + 1, turn)
                held = not turn.done()
            finally:
                _engine_hook(decode, "resume")
            response = turn.result()
        assert held, "the paused decode side answered before the encode was counted"
        choice = response.choices[0]
        assert choice.message.content == _IMAGE_ANSWER
        assert choice.finish_reason == "stop"
        assert response.usage is not None and response.usage.prompt_tokens > 0
        assert _encodes_served() == encoded_before + 1, (
            "the encode worker served the image turn's encode side"
        )
        self._verify_image_turn_handoff(prefill_before, decode_before)

    def test_a_streamed_image_turn_runs_through_the_encoder(self, setup_backend, mock_answers):
        """A streamed image turn goes the image turn's way: the encode
        worker's count of encode requests rises by one, and the stream joins
        to the decode side's scripted answer, ends on a stop and closes with
        a usage chunk.

        The decode worker is held as for the image turn. The thread reads
        the stream to its end: the client returns the stream once the
        gateway's response headers arrive, which may come ahead of any
        decode chunk, so a bare create would end the turn early."""
        _backend, model, client, _gateway = setup_backend
        encoded_before = _encodes_served()
        prefill_before = _received_cursor(_class_worker(WorkerType.PREFILL))
        mock_answers.enqueue(_IMAGE_ANSWER)
        decode = _class_worker(WorkerType.DECODE)
        decode_before = _received_cursor(decode)

        def streamed_turn():
            return collect_streamed_chat(
                client.chat.completions.create(
                    model=model,
                    messages=_IMAGE_QUESTION,
                    max_tokens=64,
                    temperature=0,
                    stream=True,
                    stream_options={"include_usage": True},
                )
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            _engine_hook(decode, "pause")
            try:
                turn = pool.submit(streamed_turn)
                _wait_for_encodes(encoded_before + 1, turn)
                held = not turn.done()
            finally:
                _engine_hook(decode, "resume")
            streamed = turn.result()
        assert held, "the paused decode side answered before the encode was counted"
        assert streamed.content == _IMAGE_ANSWER
        assert streamed.finish_reason == "stop"
        usage = streamed.chunks[-1].usage
        assert usage is not None and usage.prompt_tokens > 0 and usage.completion_tokens > 0
        assert _encodes_served() == encoded_before + 1, (
            "the encode worker served the streamed image turn's encode side"
        )
        self._verify_image_turn_handoff(prefill_before, decode_before)


def _healthy_roles(gateway, runtime: str) -> dict[str, dict]:
    """The three roles registered under `runtime`, every worker healthy."""
    by_role = _by_role(gateway)
    assert set(by_role) == {"encode", "prefill", "decode"}, f"the roles registered: {by_role}"
    runtimes = {role: worker.get("runtime_type") for role, worker in by_role.items()}
    assert set(runtimes.values()) == {runtime}, runtimes
    unhealthy = [role for role, worker in by_role.items() if not worker.get("is_healthy")]
    assert not unhealthy, f"unhealthy workers after startup: {unhealthy}"
    return by_role


@pytest.mark.engine("mock")
@pytest.mark.gpu(3)
@pytest.mark.e2e
@pytest.mark.model(_MODEL)
@pytest.mark.workers(extra_engine_args=["--grpc-wire", "vllm", "--engine", "realistic"])
@pytest.mark.gateway(log_level="debug", log_dir=str(_LOG_DIR / "vllm"), extra_args=_GATEWAY_ARGS)
@pytest.mark.parametrize(
    "setup_backend", [pytest.param(("epd_grpc", (1, 1, 1)), id="1e1p1d")], indirect=True
)
class TestVllmWireEncodePrefillDecode(_EncodePrefillDecodeTurns):
    """The three roles on the vLLM wire of the mock, through the gateway."""

    def test_the_three_roles_register_under_this_wire(self, setup_backend):
        """The encode, the prefill and the decode worker register under the
        vLLM runtime, each with its role, both ends of the encoder-cache
        handoff labelled: the encoder as the producer, the prefill side as
        the consumer, on one connector."""
        _backend, _model, _client, gateway = setup_backend
        by_role = _healthy_roles(gateway, "vllm")
        labels = {role: worker.get("labels") or {} for role, worker in by_role.items()}
        assert labels["encode"].get("supports_ec_transfer") == "true", labels["encode"]
        assert labels["encode"].get("ec_role") == "ec_producer", labels["encode"]
        assert labels["prefill"].get("ec_role") == "ec_consumer", labels["prefill"]
        assert labels["encode"].get("ec_connector") == labels["prefill"].get("ec_connector")
        assert "ec_role" not in labels["decode"], labels["decode"]


@pytest.mark.engine("mock")
@pytest.mark.gpu(3)
@pytest.mark.e2e
@pytest.mark.model(_MODEL)
@pytest.mark.workers(extra_engine_args=["--grpc-wire", "tokenspeed", "--engine", "realistic"])
@pytest.mark.gateway(
    log_level="debug", log_dir=str(_LOG_DIR / "tokenspeed"), extra_args=_GATEWAY_ARGS
)
@pytest.mark.parametrize(
    "setup_backend", [pytest.param(("epd_grpc", (1, 1, 1)), id="1e1p1d")], indirect=True
)
class TestTokenSpeedWireEncodePrefillDecode(_EncodePrefillDecodeTurns):
    """The three roles on the TokenSpeed wire of the mock, through the gateway:
    the encode side is the encoder service's ``Encode`` with one rendezvous room
    per media item, which the prefill side receives in its bootstrap info."""

    def test_the_three_roles_register_under_this_wire(self, setup_backend):
        """The encode, the prefill and the decode worker register under the
        TokenSpeed runtime, each with its role. The handoff here is the
        rendezvous the gateway mints per media item, not an encoder-cache
        connector: the encode worker advertises the bootstrap port where the
        prefill side's engine would come for the embedding, and no
        encoder-cache labels."""
        _backend, _model, _client, gateway = setup_backend
        by_role = _healthy_roles(gateway, "tokenspeed")
        labels = {role: worker.get("labels") or {} for role, worker in by_role.items()}
        for role in ("encode", "prefill", "decode"):
            assert labels[role].get("disaggregation_mode") == role, labels[role]
        assert labels["encode"].get("disaggregation_bootstrap_port"), labels["encode"]
        assert "ec_role" not in labels["encode"], labels["encode"]
        assert "ec_role" not in labels["prefill"], labels["prefill"]


@pytest.mark.engine("mock")
@pytest.mark.gpu(3)
@pytest.mark.e2e
@pytest.mark.model(_MODEL)
@pytest.mark.workers(extra_engine_args=["--grpc-wire", "sglang", "--engine", "realistic"])
@pytest.mark.gateway(
    log_level="debug",
    log_dir=str(_LOG_DIR / "sglang"),
    extra_args=_GATEWAY_ARGS,
)
@pytest.mark.parametrize(
    "setup_backend", [pytest.param(("epd_grpc", (1, 1, 1)), id="1e1p1d")], indirect=True
)
class TestSglangWireEncodePrefillDecode(_EncodePrefillDecodeTurns):
    """The three roles on the SGLang wire of the mock, through the gateway:
    ``_setup_epd`` enables managed prepared-input EPD (``--backend sglang``
    and per-role ``sglang_prepared`` server-info overrides), and the gateway
    calls ``SglangEncoder.Encode`` on the encode worker and relays the prefill
    side's ``PreparedDecodeInput`` to the decode worker."""

    def _verify_image_turn_handoff(self, prefill_since: int, decode_since: int) -> None:
        """Verify prefill and decode executed the managed prepared-input attempt
        (matching ``<attempt>-p`` and ``<attempt>-d`` request IDs)."""
        prefill_ids = _received_request_ids(_class_worker(WorkerType.PREFILL), prefill_since)
        decode_ids = _received_request_ids(_class_worker(WorkerType.DECODE), decode_since)
        assert len(prefill_ids) == 1 and prefill_ids[0].endswith("-p"), prefill_ids
        assert len(decode_ids) == 1 and decode_ids[0].endswith("-d"), decode_ids
        assert prefill_ids[0].removesuffix("-p") == decode_ids[0].removesuffix("-d"), (
            f"prepared attempt mismatch: prefill={prefill_ids[0]!r}, decode={decode_ids[0]!r}"
        )

    def test_the_three_roles_register_under_this_wire(self, setup_backend):
        """The encode, the prefill and the decode worker register under the
        SGLang runtime, each with its role and matching ``sglang_prepared``
        capability contract; the encode worker advertises ``mm_processor=smg``
        and the prefill and decode workers share ``sglang_prepared_key``."""
        _backend, _model, _client, gateway = setup_backend
        by_role = _healthy_roles(gateway, "sglang")
        labels = {role: worker.get("labels") or {} for role, worker in by_role.items()}
        expected_roles = {"encode": "encoder", "prefill": "prefill", "decode": "decode"}
        for role, capability_role in expected_roles.items():
            raw = labels[role].get("sglang_prepared")
            assert raw, f"{role} worker missing sglang_prepared label: {labels[role]}"
            capability = json.loads(raw)
            assert capability["role"] == capability_role, capability
            assert capability["layout_contract"] == "sglang_native_manifest_v1", capability
            assert capability["ready"] is True, capability
            if role == "encode":
                assert capability.get("receive_endpoint"), capability
            assert "ec_role" not in labels[role], labels[role]
        assert labels["encode"].get("mm_processor") == "smg", labels["encode"]
        assert labels["prefill"].get("sglang_prepared_key"), labels["prefill"]
        assert labels["prefill"].get("sglang_prepared_key") == labels["decode"].get(
            "sglang_prepared_key"
        ), (labels["prefill"], labels["decode"])
