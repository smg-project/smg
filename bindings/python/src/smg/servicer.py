"""Rust engine servicers exposed to Python, one class per engine servicer.

:class:`VllmGrpcServer`, the first, serves ``vllm.grpc.engine.VllmEngine`` (the contract
the Router already speaks to the Python servicer) over a same-host vLLM
EngineCore, from a Rust-owned thread. Python owns the lifecycle only: launch
the headless engine, construct the server, poll ``engine_ready`` /
``last_error``, close admission with ``set_serving(False)``, then wait for
``active_requests`` to reach zero (or the drain deadline) before ``stop``.
The count includes aborted requests until their response streams are released.
``set_ready(False)`` holds the health answer alone, admission open to the
launcher's own requests before SERVING (its planned warm-up's,
``smg-warmup-<nonce>-<n>`` under the constructor's ``warmup_nonce``, else
``smg-warmup-<n>``) and to nothing else; ``set_ready(True)`` releases it. ``kv_relay_subscribed``
says whether the KV-event relay's subscription reached the engine's publisher
(or there is none to wait for), which the launcher reads before it starts the
warm-up.
Worker-side media processing is the one request-time crossing, when the
Python processors are chosen: a ``media_processor`` object
(``smg_grpc_servicer.vllm.rust_media``) runs them for a request's
``media_refs``. The alternative, ``smg_media_processor`` (a dict of settings),
runs smg's own media pipeline inside the server with no Python on the path.

Every class takes the listener's TLS in the ``tls`` keyword: a mapping with
``cert_path``, ``key_path``, ``ca_cert_paths`` and ``callers`` (pairs of a
client's URI name and the full names of the methods it may call), and the
optional ``deny_list_path`` and ``allow_list_path``. With it the server serves
only clients whose certificate passes those rules; without it the listener is
plain. The launchers read it from the ``SMG_SERVICER_TLS_*`` variables
(``smg_grpc_servicer.rust_lifecycle.read_servicer_tls``).

The launcher that does all of that is ``serve_rust`` in
``smg_grpc_servicer.vllm.rust``, the default of upstream vLLM's gRPC
entrypoint once this package's plugin is installed
(``SMG_VLLM_SERVICER_IMPL=python`` selects the deprecated Python servicer).

:class:`TokenSpeedGrpcServer` serves ``tokenspeed.grpc.scheduler.TokenSpeedScheduler``
over same-host headless TokenSpeed scheduler(s) on their msgpack ZMQ wire, with the
same lifecycle shape; its launcher is ``serve_rust`` in
``smg_grpc_servicer.tokenspeed.rust``, the default of
``python -m smg_grpc_servicer.tokenspeed`` (``SMG_TOKENSPEED_SERVICER_IMPL=python``
selects the deprecated Python servicer).

:class:`TrtllmGrpcServer` serves ``trtllm.TrtllmService`` over a same-host
TensorRT-LLM engine behind the shim beside its LLM API (the shim dials the
msgpack ZMQ wire), with the same lifecycle shape; its launcher is ``serve_rust``
in ``smg_grpc_servicer.trtllm``, reached by setting ``SMG_TRTLLM_SERVICER_IMPL=rust``
on the engine's gRPC entrypoint (the engine's Python servicer stays that
entrypoint's default).
"""

from smg.smg_rs import (
    SglangGrpcServer,
    TokenSpeedGrpcServer,
    TrtllmGrpcServer,
    VllmGrpcServer,
    init_servicer_tracing,
)

__all__ = [
    "SglangGrpcServer",
    "TokenSpeedGrpcServer",
    "TrtllmGrpcServer",
    "VllmGrpcServer",
    "init_servicer_tracing",
]
