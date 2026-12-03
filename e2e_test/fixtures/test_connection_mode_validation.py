"""Unit tests for connection-mode/engine validation (no GPU)."""

from __future__ import annotations

import pytest
from infra.constants import ConnectionMode, Runtime, zmq_backend
from infra.no_startup_profile import no_startup_profile  # noqa: F401

# setup_backend pulls in the cloud SDKs; skip if the env lacks them.
setup_backend = pytest.importorskip("fixtures.setup_backend")


@pytest.mark.parametrize(
    "engine",
    [Runtime.VLLM.value, Runtime.TOKENSPEED.value, Runtime.SGLANG.value, Runtime.MOCK.value],
)
def test_zmq_allowed_for_capable_engines(engine):
    # Does not raise.
    setup_backend._validate_connection_mode(ConnectionMode.ZMQ, engine)


def test_zmq_backend_pins_the_mock_to_the_vllm_wire():
    # The mock's ZMQ ranks speak the vLLM wire; an engine is its own backend.
    assert zmq_backend(Runtime.MOCK.value) == Runtime.VLLM.value
    for engine in (Runtime.VLLM.value, Runtime.TOKENSPEED.value, Runtime.SGLANG.value):
        assert zmq_backend(engine) == engine


@pytest.mark.parametrize("engine", [Runtime.TRTLLM.value, Runtime.MLX.value])
def test_zmq_rejected_for_incapable_engines(engine):
    with pytest.raises(ValueError, match="ConnectionMode.ZMQ is only supported"):
        setup_backend._validate_connection_mode(ConnectionMode.ZMQ, engine)


@pytest.mark.parametrize("mode", [ConnectionMode.GRPC, ConnectionMode.HTTP])
@pytest.mark.parametrize(
    "engine",
    [Runtime.SGLANG.value, Runtime.VLLM.value, Runtime.TOKENSPEED.value],
)
def test_non_zmq_modes_accept_any_engine(mode, engine):
    # Non-ZMQ wires impose no engine restriction.
    setup_backend._validate_connection_mode(mode, engine)
