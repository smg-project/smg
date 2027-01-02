"""The Rust request path of the TokenSpeed gRPC servicer, the launcher's default.

``python -m smg_grpc_servicer.tokenspeed`` (what ``ts serve`` spawns) served
``tokenspeed.grpc.scheduler.TokenSpeedScheduler`` from Python over TokenSpeed's
in-process ``AsyncLLM``. Unless ``--servicer-impl python`` (this package's flag
on that launcher, see :func:`add_servicer_impl_argument`;
``SMG_TOKENSPEED_SERVICER_IMPL`` is the fallback the flag overrides) selects
that path, the same entrypoint hands the process to :func:`serve_rust` before
an ``AsyncLLM`` or a Python gRPC server exists: the contract is served by the Rust
:class:`smg.servicer.TokenSpeedGrpcServer` on a Rust-owned thread, and the
scheduler rank processes are started from this same process (the way
TokenSpeed's own ``launch_scheduler_headless``, what ``ts serve --headless``
runs, starts them), dialing the servicer's same-host msgpack ZMQ handshake.
Python keeps the lifecycle only. The Router cannot tell the two
implementations apart. This path is the default; the Python servicer is
selected with ``--servicer-impl python`` / ``SMG_TOKENSPEED_SERVICER_IMPL=python``
and is deprecated (the launcher logs its deprecation when it is chosen).

What the msgpack wire does not carry, the Rust path reports rather than
emulates: ``FlushCache`` and profiling ride the wire's control call on a
scheduler whose handshake declares its control reply, and answer UNIMPLEMENTED
on one that does not; ranked ``top_logprobs`` and prompt logprobs each ride to
schedulers whose handshakes all declare that one's output columns, and are
refused otherwise.
Prefill/decode disaggregation is served: the request's bootstrap fields ride
the wire as the Python servicer forwards them, and a prefill launch starts the
engine's KV bootstrap server here, ahead of the ranks, on an engine whose PD
registry hands the server class out (:func:`kv_bootstrap_server`); on an
engine whose headless launcher hosts its own, the prefill launch is left to
that launcher (:func:`prefill_bootstrap_server_is_the_launchers`). The EPD
prefill side is served the same way,
and the EPD encode role on an engine whose handshake lists the encode
request: the Rust servicer mounts the encoder service and hands each
``Encode`` to the worker over the wire, the launcher adds the worker's own
rendezvous address to the facts (:func:`encode_bootstrap_host`), an engine
whose wire predates the encode request is refused before anything starts
(:func:`refuse_encode_role_without_wire`: its encode rank never dials the
handshake, so nothing later could name the gap), and one that dials in but
lists no encode request fails the start by name. Multimodal items
of the Qwen3.5 lineage (an MRoPE family) are served: the Rust servicer
computes the engine's MRoPE position table itself from the checkpoint facts
:func:`mrope_layout` ships (the wire bypasses the engine's input processor,
which computes it on the Python path); items of other MRoPE families are
refused by name.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import inspect
import ipaddress
import json
import logging
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from smg_grpc_servicer.config_view import positive_int
from smg_grpc_servicer.constrained_decoding import (
    grammar_backend_entry,
    grammar_start_labels,
    structural_tag_vocabulary_entry,
    tokenspeed_constrained_decoding_start,
    tokenspeed_grammar_backend,
)
from smg_grpc_servicer.hostport import host_flags, host_port, parse_tcp_port, split_tcp_host_port
from smg_grpc_servicer.metrics_flag import add_metrics_arguments as _add_metrics_arguments
from smg_grpc_servicer.pd_pairing import pairing_protocol_from_env
from smg_grpc_servicer.redact import redact_secrets

# The lifecycle's defaults and the switch's flag and choices, re-exported:
# this launcher's own documented values.
from smg_grpc_servicer.rust_lifecycle import (  # noqa: F401
    DEFAULT_DRAIN_SECS,
    DEFAULT_PREFILL_TOKENS_PER_SEC,
    DEFAULT_SILENCE_TIMEOUT_SECS,
    DEFAULT_STARTUP_CEILING_SECS,
    DEFAULT_STARTUP_TIMEOUT_SECS,
    IMPLS,
    SERVICER_IMPL_FLAG,
    EngineProcess,
    EngineProcessGroup,
    FaultLatch,
    RustLauncher,
    SchedulerProcesses,
    ServicerConfigError,
    apply_kv_events_default,
    ensure_spawn_start_method,
    kv_events_left_off,
    on_fault_signal,
    resolve_tokenizer_dir,
    servicer_switch,
    wait_for_ready_reports,
)
from smg_grpc_servicer.servicer_impl_flag import (
    add_servicer_impl_argument as _add_servicer_impl_argument,
)
from smg_grpc_servicer.tokenspeed import (
    METRICS_HOST_ENV,
    METRICS_HOST_FLAG,
    METRICS_PORT_ENV,
    METRICS_PORT_FLAG,
    start_defaults,
)
from smg_grpc_servicer.tokenspeed.config_view import EngineConfigView, advertise_running_window
from smg_grpc_servicer.tokenspeed.kv_events import resolve_kv_events_config
from smg_grpc_servicer.tokenspeed.loads import running_window
from smg_grpc_servicer.tokenspeed.warmup import (
    DEFAULT_BUDGET_SECS,
    DEFAULT_REMAINDERS,
    REMAINDERS_ENV,
    WARMUP_ENV,
    parse_remainders,
    warmup_inputs,
    warmup_wire,
)

logger = logging.getLogger(__name__)

SERVICER_IMPL_ENV = "SMG_TOKENSPEED_SERVICER_IMPL"
HANDSHAKE_PORT_ENV = "SMG_TOKENSPEED_SERVICER_HANDSHAKE_PORT"
DRAIN_SECS_ENV = "SMG_TOKENSPEED_SERVICER_DRAIN_SECS"
# How long the engine stays up after the drain's last stream (default 1 s).
DRAIN_LINGER_SECS_ENV = "SMG_TOKENSPEED_SERVICER_DRAIN_LINGER_SECS"
STARTUP_TIMEOUT_SECS_ENV = "SMG_TOKENSPEED_SERVICER_STARTUP_TIMEOUT_SECS"
STARTUP_CEILING_SECS_ENV = "SMG_TOKENSPEED_SERVICER_STARTUP_CEILING_SECS"
SILENCE_TIMEOUT_SECS_ENV = "SMG_TOKENSPEED_SERVICER_SILENCE_TIMEOUT_SECS"
PREFILL_TOKENS_PER_SEC_ENV = "SMG_TOKENSPEED_SERVICER_PREFILL_TOKENS_PER_SEC"
# Set to 0/false/no/off to keep TokenSpeed's KV event publisher off when the
# launcher was given no --kv-events-config (see `default_kv_events_config`).
KV_EVENTS_ENV = "SMG_TOKENSPEED_SERVICER_KV_EVENTS"


def read_remainders_setting(environ: Mapping[str, str] | None = None) -> str:
    """The chunk-remainders knob's setting from ``environ[REMAINDERS_ENV]``
    (:func:`~smg_grpc_servicer.tokenspeed.warmup.parse_remainders`; the
    process environment by default). A value the knob does not take is a
    :class:`ServicerConfigError` naming the variable: both launchers read it
    before any engine work (the Rust launcher with its other knobs, the
    Python servicer beside its KV-events default), so a typo refuses the
    start whatever the warm-up level and the engine's role."""
    source = os.environ if environ is None else environ
    try:
        return parse_remainders(source.get(REMAINDERS_ENV))
    except ValueError as error:
        raise ServicerConfigError(str(error)) from None


def default_kv_events_json(endpoint: str, replay_endpoint: str | None = None) -> str:
    """What a launcher without --kv-events-config gets under the Rust servicer,
    as TokenSpeed's server args carry it (JSON text): the ZMQ publisher at
    ``endpoint`` and optional replay ROUTER at ``replay_endpoint``, with
    TokenSpeed's own defaults for the rest (the topic)."""
    config: dict[str, Any] = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": endpoint,
    }
    if replay_endpoint:
        config["replay_endpoint"] = replay_endpoint
    return json.dumps(config)


def add_servicer_impl_argument(parser: argparse.ArgumentParser) -> bool:
    """Add ``--servicer-impl`` to a launcher's parser that lacks it; returns
    whether it was added."""
    return _add_servicer_impl_argument(
        parser,
        help=(
            "Which implementation serves the gRPC contract: the Rust servicer (default; "
            "smg.servicer.TokenSpeedGrpcServer, with the scheduler(s) headless) or the "
            f"deprecated Python one. Unset falls back to ${SERVICER_IMPL_ENV}, then rust."
        ),
    )


def add_metrics_arguments(parser: argparse.ArgumentParser) -> bool:
    """Add ``--servicer-metrics-port`` and ``--servicer-metrics-host`` (the Rust servicer's
    Prometheus endpoint) to a launcher's parser that lacks them; returns
    whether they were added."""
    return _add_metrics_arguments(
        parser,
        port_env=METRICS_PORT_ENV,
        host_env=METRICS_HOST_ENV,
        server_class="smg.servicer.TokenSpeedGrpcServer",
        port_flag=METRICS_PORT_FLAG,
        host_flag=METRICS_HOST_FLAG,
    )


def resolve_servicer_impl(args: Any = None, environ: Mapping[str, str] | None = None) -> str:
    """Which implementation serves this process: ``args.servicer_impl`` when
    the launcher carried the flag, else ``$SMG_TOKENSPEED_SERVICER_IMPL``, else
    rust."""
    return servicer_impl_source(args, environ)[0]


def servicer_impl_source(
    args: Any = None, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """:func:`resolve_servicer_impl`'s answer with where it came from:
    ``flag``, ``env`` or ``default`` (the shared
    :func:`~smg_grpc_servicer.rust_lifecycle.servicer_switch`, which writes a
    flag decision back to the environment the scheduler processes inherit)."""
    return servicer_switch(SERVICER_IMPL_ENV, args, environ)


# ---------------------------------------------------------------------------
# What the Rust server advertises, from TokenSpeed's own config
# ---------------------------------------------------------------------------


def _model_config(server_args: Any) -> Any:
    """TokenSpeed's ``ModelConfig`` for the served model, built as ``AsyncLLM``
    builds its own (the facts below are what the Python servicer reads off
    that instance)."""
    from tokenspeed.runtime.configs.model_config import ModelConfig

    return ModelConfig(
        server_args.model,
        trust_remote_code=server_args.trust_remote_code,
        revision=server_args.revision,
        context_length=server_args.max_model_len,
        model_override_args=server_args.hf_overrides,
        dtype=server_args.dtype,
        quantization=server_args.quantization,
        server_args=server_args,
    )


def _dtype_name(dtype: Any) -> str:
    """``torch.bfloat16`` → ``bfloat16``, as the Python servicer reports it."""
    text = str(dtype or "")
    return text.removeprefix("torch.")


def _config_section(config: Any, name: str) -> Any:
    """``config[name]`` or ``config.name``, ``None`` when absent."""
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _rope_declares_mrope(rope: Any) -> bool:
    """Whether a rope config declares MRoPE: an ``mrope_section``, or a rope
    type named ``mrope``."""
    if _config_section(rope, "mrope_section") is not None:
        return True
    kind = _config_section(rope, "rope_type") or _config_section(rope, "type")
    return isinstance(kind, str) and "mrope" in kind


def mrope_positions(hf_config: Any, hf_text_config: Any = None) -> bool | None:
    """Whether the language model's rotary positions are MRoPE.

    With the engine's own text config (``ModelConfig.hf_text_config``, which
    looks below a Qwen Omni wrapper's ``thinker_config`` as the engine does),
    the reading is the engine executor's, exactly: ``"mrope_section" in
    get_rope_parameters(hf_text_config)``, the ``rope_parameters`` mapping or
    an empty one, so ``rope_scaling`` and a rope type's name do not count, and
    a text model without the section, or without any rope config (a recurrent
    hybrid), runs 1-D positions. Without it the
    checkpoint's own sections are read, ``text_config`` and the top level,
    either declaration meaning MRoPE (a config class may fill a plain rope
    default on one while the checkpoint declares its section on the other);
    ``None`` then says the config carries no rope section at all, which the
    servicer reads conservatively."""
    if hf_text_config is not None:
        rope = _config_section(hf_text_config, "rope_parameters")
        return rope is not None and _config_section(rope, "mrope_section") is not None
    if hf_config is None:
        return None
    sections = [hf_config]
    text = _config_section(hf_config, "text_config")
    if text is not None:
        sections.insert(0, text)
    found = False
    for section in sections:
        for key in ("rope_scaling", "rope_parameters"):
            rope = _config_section(section, key)
            if rope is None:
                continue
            found = True
            if _rope_declares_mrope(rope):
                return True
    return False if found else None


def _optional_int(value: Any) -> int | None:
    """``int(value)`` for a config scalar, ``None`` when absent or not one."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _optional_number(value: Any) -> float | None:
    """``float(value)`` for an integer or float config scalar, ``None`` when
    absent or neither."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _facts_root(hf_config: Any) -> Any:
    """The config that carries a multimodal checkpoint's placeholder ids,
    vision config and clock: a Qwen Omni wrapper keeps them below
    ``thinker_config`` (where the engine's own position rule reads them),
    every other checkpoint at the top level."""
    if hf_config is None:
        return None
    thinker = _config_section(hf_config, "thinker_config")
    return hf_config if thinker is None else thinker


def mrope_layout(hf_config: Any) -> dict[str, int | float | None]:
    """The checkpoint facts the Rust servicer's MRoPE position rules read
    besides the request, as the engine's own input processor reads them, off
    the facts root (:func:`_facts_root`): ``vision_config.spatial_merge_size``
    (patches per position along each axis), the ``image_token_id`` /
    ``video_token_id`` the Qwen3.5 rule checks each placeholder span against,
    and the Qwen3-Omni rule's clock, ``position_id_per_seconds`` and
    ``seconds_per_chunk``, read as the engine reads them,
    ``getattr(thinker_config, name, default)``: the engine's defaults (13, 2.0)
    for a thinker that leaves them unsaid, ``None`` for a checkpoint without a
    thinker. The root is the only root: a thinker's missing fact is never taken
    from the wrapper's top level, which the engine does not read. Each other
    fact is ``None`` when the checkpoint has none; a rule refuses the item
    without the facts it needs."""
    root = _facts_root(hf_config)
    vision = _config_section(root, "vision_config") if root is not None else None

    def fact(name: str) -> Any:
        return _config_section(root, name) if root is not None else None

    def clock(name: str, default: float) -> float | None:
        if root is None or root is hf_config:
            return None
        value = fact(name)
        return default if value is None else _optional_number(value)

    return {
        "spatial_merge_size": _optional_int(
            _config_section(vision, "spatial_merge_size") if vision is not None else None
        ),
        "image_token_id": _optional_int(fact("image_token_id")),
        "video_token_id": _optional_int(fact("video_token_id")),
        "position_id_per_seconds": clock("position_id_per_seconds", 13.0),
        "seconds_per_chunk": clock("seconds_per_chunk", 2.0),
    }


def model_facts(server_args: Any, model_config: Any | None = None) -> dict[str, Any]:
    """``TokenSpeedGrpcServer`` keyword arguments for ``GetModelInfo``: the
    Python servicer's ``GetModelInfo`` fields, computed up front."""
    from smg_grpc_servicer.tokenspeed.servicer import TokenSpeedSchedulerServicer

    model_config = model_config if model_config is not None else _model_config(server_args)
    view = EngineConfigView(server_args, model_config)
    args, model = view.server_args, view.model
    supported_modalities = TokenSpeedSchedulerServicer._static_supported_modalities(
        model_config, model.hf_config
    )
    dtype = _dtype_name(model.dtype)
    return {
        "model_path": args.model,
        "tokenizer_path": args.tokenizer or args.model,
        "served_model_name": str(args.served_model_name or args.model),
        "model_type": model.model_type,
        "architectures": model.architectures,
        "max_context_length": model.context_len,
        "vocab_size": model.vocab_size,
        "eos_token_ids": model.eos_token_ids,
        "pad_token_id": model.pad_token_id,
        "bos_token_id": model.bos_token_id,
        # The engine's declared constrained-decoding policy: off the server args,
        # else the model config, as the Python servicer reads it.
        "constrained_decoding": view.constrained_decoding,
        "default_sampling_params_json": str(args.preferred_sampling_params or ""),
        "supports_vision": any(modality in (1, 3) for modality in supported_modalities),
        "supports_multimodal": bool(supported_modalities),
        "supported_modalities": [int(modality) for modality in supported_modalities],
        "mrope_positions": mrope_positions(model.hf_config, model.hf_text_config),
        **mrope_layout(model.hf_config),
        "model_dtype": dtype,
        "multimodal_encoder_dtype": dtype,
    }


def _usable_peer_host(raw: Any) -> str:
    host = str(raw or "").strip()
    bare = host[1:-1].strip() if host.startswith("[") and host.endswith("]") else host
    if not bare or "[" in bare or "]" in bare or any(ch.isspace() for ch in bare):
        return ""
    if ":" in bare:
        try:
            ipaddress.IPv6Address(bare)
        except ValueError:
            return ""
    return "" if host_flags(bare)[1] else bare


def _peer_prefix_host(server_args: Any) -> str:
    explicit = _usable_peer_host(getattr(server_args, "peer_prefix_host", None))
    if explicit:
        return explicit
    with contextlib.suppress(ImportError, OSError, ValueError):
        from tokenspeed.runtime.utils.network import get_local_ip_by_remote

        if detected := _usable_peer_host(get_local_ip_by_remote()):
            return detected
    return _usable_peer_host(getattr(server_args, "host", None))


def _first_positive_int(*values: Any, default: int) -> int:
    for value in values:
        if (parsed := positive_int(value)) is not None:
            return parsed
    return default


def _arg_str(server_args: Any, name: str, default: str = "") -> str:
    return str(getattr(server_args, name, None) or "").strip() or default


def _engine_registers_peer_prefix() -> bool:
    try:
        zmq_wire = importlib.import_module("tokenspeed.runtime.engine.zmq_wire")
    except ImportError as error:
        if isinstance(error, ModuleNotFoundError) and error.name == "tokenspeed":
            return False  # no engine installed (the launcher's unit tests)
        raise ServicerConfigError(
            f"The Rust servicer cannot read the peer prefix capability off this engine "
            f"build ({error}): its wire module does not import"
        ) from None
    ready = getattr(zmq_wire, "WireEngineCoreReadyResponse", None)
    if ready is None:
        raise ServicerConfigError(
            "The Rust servicer cannot read the peer prefix capability off this engine "
            "build: tokenspeed.runtime.engine.zmq_wire lacks WireEngineCoreReadyResponse"
        )
    fields = getattr(ready, "__struct_fields__", None)
    if fields is not None:
        return "peer_prefix_endpoint" in fields and "peer_prefix_identity" in fields
    return hasattr(ready, "peer_prefix_endpoint") and hasattr(ready, "peer_prefix_identity")


def peer_prefix_fallback(server_args: Any, *, model_dtype: Any = None) -> dict[str, Any]:
    """Derive peer prefix endpoints and identity from ``ServerArgs`` when the
    engine's ready handshake omits them; the Rust servicer prefers handshake values."""
    view = EngineConfigView(server_args).server_args
    port = positive_int(getattr(server_args, "peer_prefix_port", None))
    if (
        view.disaggregation_mode == "encode"
        or port is None
        or port > 65535
        or _engine_registers_peer_prefix()
    ):
        return {}
    host = _peer_prefix_host(server_args)
    if not host:
        logger.warning(
            "--peer-prefix-port %s is set but no routable host resolved (set "
            "--peer-prefix-host); not advertising a peer prefix endpoint",
            port,
        )
        return {}
    mapping = getattr(server_args, "mapping", None)
    weight_version = view.weight_version.strip()
    resolved_dtype = _dtype_name(model_dtype).strip()
    if resolved_dtype == "auto":
        resolved_dtype = ""
    payload = {
        "source": "server_args_v1",
        "model": view.model,
        "revision": str(view.revision or "").strip(),
        "weight_version": "" if weight_version == "default" else weight_version,
        "dtype": resolved_dtype or _dtype_name(_arg_str(server_args, "dtype", "auto")),
        "kv_cache_dtype": _dtype_name(_arg_str(server_args, "kv_cache_dtype", "auto")),
        "kv_cache_quant_method": _arg_str(server_args, "kv_cache_quant_method", "none"),
        "quantization": _arg_str(server_args, "quantization"),
        "tp_size": _first_positive_int(
            getattr(getattr(mapping, "attn", None), "tp_size", None),
            getattr(server_args, "attn_tp_size", None),
            getattr(server_args, "tp_size", None),
            getattr(server_args, "tensor_parallel_size", None),
            default=1,
        ),
        "pp_size": _first_positive_int(
            getattr(mapping, "pp_size", None),
            getattr(server_args, "pipeline_parallel_size", None),
            getattr(server_args, "pp_size", None),
            default=1,
        ),
        "block_size": _first_positive_int(
            getattr(server_args, "prefix_granularity", None),
            getattr(server_args, "page_size", None),
            getattr(server_args, "block_size", None),
            default=0,
        ),
    }
    address = host_port(host, port)
    dp_size = view.attention_dp_size or 1
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {
        "peer_prefix_endpoints": [f"{address}/{r}" if r else address for r in range(dp_size)],
        "peer_prefix_identity": hashlib.sha256(encoded).hexdigest(),
    }


def server_facts(server_args: Any, *, model_dtype: Any = None) -> dict[str, Any]:
    """``TokenSpeedGrpcServer`` keyword arguments for ``GetServerInfo`` and
    ``GetLoads``: the server args as the Router's label source (with the
    attention-DP width and the operator's pairing protocol, as the Python
    servicer adds them), the admission window, the KV-event publisher."""
    from smg_grpc_servicer.tokenspeed.servicer import _make_json_serializable, _shm_namespace_id

    if dataclasses.is_dataclass(server_args) and not isinstance(server_args, type):
        args_dict = dataclasses.asdict(server_args)
    else:
        args_dict = dict(getattr(server_args, "__dict__", {}))
    args = EngineConfigView(server_args).server_args
    dp_size = args.attention_dp_size
    if dp_size is not None and dp_size > 1:
        args_dict["dp_size"] = dp_size
    advertise_running_window(args_dict, args)
    pairing_protocol = pairing_protocol_from_env()
    if pairing_protocol:
        args_dict["pairing_protocol"] = pairing_protocol
    # The engine's reasoning parser and where it starts a grammar on a thinking
    # prompt, as the Python servicer adds them.
    args_dict.update(grammar_start_labels(server_args, tokenspeed_constrained_decoding_start()))
    # The grammar backend the scheduler runs, resolved (an unset flag is the
    # checkpoint's default, which the engine may not have read yet): the Rust
    # servicer refuses a constraint that backend cannot enforce before the
    # scheduler, and judges nothing when the backend is not known.
    grammar_backend = tokenspeed_grammar_backend(server_args)
    if not grammar_backend and callable(getattr(server_args, "resolve_model_defaults", None)):
        # An unset flag on a checkpoint the engine had not read when it parsed
        # its arguments (a hub id its cache did not hold). The launcher's model
        # config step has fetched the checkpoint's config since, so the engine's
        # own method finds it in the cache now. Ask it on a deep copy: the
        # launch still finds its arguments unread and settles them itself, and
        # raises again whatever the method refuses here.
        with contextlib.suppress(Exception):
            settled = copy.deepcopy(server_args)
            settled.resolve_model_defaults()
            grammar_backend = tokenspeed_grammar_backend(settled)
    grammar_backend_entry(args_dict, grammar_backend)
    # The vocabulary of structural-tag nodes that backend takes.
    structural_tag_vocabulary_entry(args_dict, grammar_backend)
    # The encode role's worker names its own address in every encode request
    # (the Rust servicer reads it off these args, next to the bootstrap port).
    if EngineConfigView(server_args).server_args.disaggregation_mode == "encode":
        args_dict["encode_bootstrap_host"] = encode_bootstrap_host(server_args)
    kv_events = resolve_kv_events_config(server_args)
    try:
        from tokenspeed.version import __version__ as tokenspeed_version
    except ImportError:  # the launcher's unit tests run without TokenSpeed
        tokenspeed_version = ""
    scheduler_info: dict[str, Any] = {"shm_namespace_id": _shm_namespace_id()}
    scheduler_info.update(peer_prefix_fallback(server_args, model_dtype=model_dtype))
    return {
        "server_args_json": json.dumps(
            redact_secrets(_make_json_serializable(args_dict)), sort_keys=True
        ),
        "scheduler_info_json": json.dumps(scheduler_info),
        "tokenspeed_version": str(tokenspeed_version),
        "max_running_requests": running_window(server_args),
        "data_parallel_size": dp_size or 1,
        "kv_events_endpoint": kv_events.endpoint if kv_events else "",
        "kv_events_replay_endpoint": kv_events.replay_endpoint if kv_events else "",
        "kv_events_topic": kv_events.topic if kv_events else "",
    }


def cache_layer_labels(model_config: Any) -> tuple[str, ...]:
    """The served model's per-layer cache-group labels, read as TokenSpeed's
    cache recipes read them off its ``ModelConfig`` (the checkpoint's
    ``cache_layer_types``, else its ``layer_types``, on the config the engine
    holds, else on the text config nested in it); empty for a checkpoint that
    declares none, whose layers are all full attention."""
    hf_config = getattr(model_config, "hf_config", None)
    for config in (hf_config, getattr(hf_config, "text_config", None)):
        labels = getattr(config, "cache_layer_types", None) or getattr(config, "layer_types", None)
        if labels:
            return tuple(str(label) for label in labels)
    return ()


def _import_optional_module(module_name: str) -> Any | None:
    """Import ``module_name``, returning ``None`` only when it or a parent is
    absent; broken transitive or native imports raise with its name."""
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        parts = module_name.split(".")
        if isinstance(error, ModuleNotFoundError) and error.name in {
            ".".join(parts[: i + 1]) for i in range(len(parts))
        }:
            return None
        raise ImportError(f"failed to import {module_name}: {error}", name=error.name) from error


def kv_events_publish_full_history() -> bool:
    """Whether the installed engine publishes hybrid KV events from its
    continuous full-history cache group (marked by ``tokenspeed_engine.scheduler``)."""
    return _import_optional_module("tokenspeed_engine.scheduler") is not None


def kv_events_name_their_group() -> bool:
    """Whether the installed engine's scheduler publishes its KV events per
    cache group: its ``KVEvent.BlockStored`` carries ``group_idx``.

    Checks ``tokenspeed_engine.scheduler`` first and falls back to
    ``tokenspeed_scheduler.tokenspeed_scheduler_ext`` for older wheels."""
    for mod in ("tokenspeed_engine.scheduler", "tokenspeed_scheduler.tokenspeed_scheduler_ext"):
        scheduler_ext = _import_optional_module(mod)
        if scheduler_ext is None:
            continue
        stored = getattr(getattr(scheduler_ext, "KVEvent", None), "BlockStored", None)
        if stored is not None:
            return hasattr(stored, "group_idx")
    return False


def kv_events_unpublishable(server_args: Any, model_config: Any = None) -> str | None:
    """Why TokenSpeed's KV event publisher cannot serve the model this process
    loads, or ``None`` when it can.

    TokenSpeed requires a continuous full-history cache group (State-only,
    SWA-only, and State + SWA stay off on every engine). Full + State hybrids
    stay enabled only when the engine publishes full-history or per-group
    events (:func:`kv_events_publish_full_history` or
    :func:`kv_events_name_their_group`); older engines keep them off."""
    supports_hybrid = kv_events_publish_full_history() or kv_events_name_their_group()
    spec = _import_optional_module("tokenspeed.runtime.layers.attention.kv_cache.recipes.spec")
    if spec is None:
        logger.info(
            "TokenSpeed's cache-group vocabulary could not be read: the KV-events default "
            "is not guarded against layouts without a full-history cache group on this engine"
        )
        return None
    raw_kinds = getattr(spec, "_LAYER_TYPE_ATTN_KIND", None)
    kinds = raw_kinds if isinstance(raw_kinds, Mapping) else {}
    raw_state = getattr(spec, "STATE_LAYER_TYPES", None)
    state_types = frozenset(
        raw_state if raw_state is not None else (k for k, v in kinds.items() if v == "state")
    )
    if model_config is None:
        model_config = _model_config(server_args)
    labels = cache_layer_labels(model_config)
    if not labels:
        return None
    full_types = {
        "full_attention",
        "deepseek_sparse_attention",
        "indexed_attention",
        *(k for k, v in kinds.items() if v == "full_history"),
    }
    sliding_types = {"sliding_attention", *(k for k, v in kinds.items() if v == "sliding_window")}
    sliding_prefix = "sliding_attention_"
    non_full = [
        label
        for label in labels
        if label in state_types
        or label in sliding_types
        or (label.startswith(sliding_prefix) and label.removeprefix(sliding_prefix).isdigit())
    ]
    if non_full and not any(label in full_types for label in labels):
        return (
            f"{EngineConfigView(server_args).server_args.model} has no full-history cache group "
            f"({len(non_full)} of its {len(labels)} layers are {', '.join(sorted(set(non_full)))}): "
            "TokenSpeed's KV-event publisher requires a continuous full-history cache group"
        )
    state = [label for label in labels if label in state_types]
    if not state or supports_hybrid:
        return None
    return (
        f"{EngineConfigView(server_args).server_args.model} keeps recurrent state in "
        f"{len(state)} of its {len(labels)} layers ({', '.join(sorted(set(state)))}): State "
        "groups of TokenSpeed's cache, and this engine's KV-event feed publishes a boundary "
        "only while every group holds it, so the model's history chain would never reach the "
        "router (a TokenSpeed that ships tokenspeed_engine.scheduler publishes it)"
    )


_EXCLUDE_PORT_LABEL = (
    f"servicer handshake/metrics port ({HANDSHAKE_PORT_ENV} / {METRICS_PORT_FLAG})"
)


def _tcp_raw_port(endpoint: str) -> str | None:
    if not endpoint.startswith("tcp://"):
        return None
    host, raw_port = split_tcp_host_port(endpoint)
    if not host or (":" in host and not endpoint.startswith("tcp://[")):
        return None
    return raw_port


def _is_numeric_port(raw: str) -> bool:
    digits = raw[1:] if raw[:1] in "+-" else raw
    return bool(digits) and digits.isascii() and digits.isdigit()


def _reserved_port_labels(
    server_args: Any, exclude: Iterable[int | None] = ()
) -> dict[int, list[str]]:
    mode = EngineConfigView(server_args).server_args.disaggregation_mode
    dist_raw = str(getattr(server_args, "dist_init_addr", None) or "").strip()
    dist = None
    if dist_raw and not positive_int(getattr(server_args, "node_rank", None)):
        dist = parse_tcp_port(_tcp_raw_port(dist_raw if "://" in dist_raw else f"tcp://{dist_raw}"))
    raw_boot = getattr(server_args, "disaggregation_bootstrap_port", None)
    boot = () if isinstance(raw_boot, bool) else bootstrap_ports(server_args)
    peer = None if mode == "encode" else getattr(server_args, "peer_prefix_port", None)
    labels: dict[int, list[str]] = {}
    for flag, raw in (
        ("--port", getattr(server_args, "port", None)),
        ("--grpc-port", getattr(server_args, "grpc_port", None)),
        *(("--disaggregation-bootstrap-port", p) for p in boot),
        *(("--metrics-port", p) for p in engine_metrics_ports(server_args)),
        ("--peer-prefix-port", peer),
        ("--dist-init-addr", dist),
        *((_EXCLUDE_PORT_LABEL, p) for p in exclude),
    ):
        if (port := positive_int(raw)) and port <= 65535:
            if flag != _EXCLUDE_PORT_LABEL or port not in labels:
                labels.setdefault(port, []).append(flag)
    return labels


def reserved_launch_ports(server_args: Any) -> tuple[int, ...]:
    """Fixed TCP ports TokenSpeed binds beside ``--port`` and servicer listeners."""
    return tuple(p for p, fs in _reserved_port_labels(server_args).items() if set(fs) - {"--port"})


def validate_kv_events_ports(server_args: Any, *, exclude: Iterable[int | None] = ()) -> None:
    """Reject explicit ``--kv-events-config`` TCP ranges colliding with reserved ports."""
    view = EngineConfigView(server_args).server_args
    if view.disaggregation_mode == "encode" or not (
        cfg := resolve_kv_events_config(server_args, log=False)
    ):
        return
    dp_size = view.attention_dp_size or 1
    labels, blocks = _reserved_port_labels(server_args, exclude), []
    for field, ep in (("endpoint", cfg.endpoint), ("replay_endpoint", cfg.replay_endpoint)):
        if (raw_port := _tcp_raw_port(ep)) is None:
            continue
        if (base := parse_tcp_port(raw_port, allow_zero=True)) is None:
            if _is_numeric_port(raw_port):
                raise ServicerConfigError(
                    f"--kv-events-config {field}={ep!r} (dp_size={dp_size}) has invalid TCP port "
                    f"{raw_port!r} (must be 0..65535)"
                )
            continue
        if base == 0:
            continue
        last = base + dp_size - 1
        span = f"{base}..{last}" if dp_size > 1 else str(base)
        if last > 65535:
            raise ServicerConfigError(
                f"--kv-events-config {field}={ep!r} (dp_size={dp_size}) binds {span} (>65535)"
            )
        ports = range(base, last + 1)
        if hits := [f"{p} ({'/'.join(labels[p])})" for p in ports if p in labels]:
            raise ServicerConfigError(
                f"--kv-events-config {field}={ep!r} (dp_size={dp_size}, ports {span}) collides "
                f"with {', '.join(hits)}; pick a disjoint base or omit --kv-events-config"
            )
        blocks.append(ports)
    if len(blocks) == 2 and (overlap := sorted(set(blocks[0]) & set(blocks[1]))):
        raise ServicerConfigError(
            f"--kv-events-config endpoint={cfg.endpoint!r} and replay_endpoint="
            f"{cfg.replay_endpoint!r} overlap on port(s) {overlap} (dp_size={dp_size})"
        )


def default_kv_events_config(
    server_args: Any,
    environ: Mapping[str, str] | None = None,
    model_config: Any = None,
    unless: Callable[[], str | None] | None = None,
    exclude: Iterable[int | None] = (),
) -> str | None:
    """Turn TokenSpeed's KV event publisher on when the launcher was given no
    ``--kv-events-config``; returns the configuration applied, or None: the
    shared rule (``rust_lifecycle.apply_kv_events_default``) with
    :func:`default_kv_events_json` at a free port of this host, one per
    attention-DP rank (each publishes at the port after its predecessor's),
    clear of the gRPC port and of ``exclude``, applied to the server args before the facts and the schedulers are built
    from them, unless the engine cannot serve the publisher for this model
    (:func:`kv_events_unpublishable`, on ``model_config`` when the caller has
    TokenSpeed's ``ModelConfig`` already): then the publisher stays off and
    the reason is logged once. ``unless`` is that question as the caller asks
    it (the launcher keeps the answer for its facts). Also excludes
    :func:`reserved_launch_ports` and validates explicit configs."""
    if getattr(server_args, "kv_events_config", None) not in (None, ""):
        validate_kv_events_ports(server_args, exclude=exclude)
        return None
    return apply_kv_events_default(
        server_args,
        default_kv_events_json,
        env_name=KV_EVENTS_ENV,
        environ=environ,
        ranks=EngineConfigView(server_args).server_args.attention_dp_size or 1,
        unless=unless or (lambda: kv_events_unpublishable(server_args, model_config)),
        exclude=(*reserved_launch_ports(server_args), *exclude),
        replay=True,
    )


# ---------------------------------------------------------------------------
# Scheduler ranks: TokenSpeed's own launch from this process, dialing this servicer
# ---------------------------------------------------------------------------


def headless_server_args(server_args: Any, *, handshake_port: int) -> Any:
    """The parsed server args re-aimed at the servicer's handshake: what
    ``ts serve --headless`` sets, plus the dial target."""
    headless = copy.copy(server_args)
    headless.zmq_msgpack = True
    headless.skip_tokenizer_init = True
    headless.data_parallel_address = "127.0.0.1"
    headless.data_parallel_rpc_port = int(handshake_port)
    headless.zmq_engine_index = 0
    return headless


def _run_headless(server_args: Any) -> None:
    """Child target: TokenSpeed's own headless launch."""
    from tokenspeed.runtime.entrypoints.engine import launch_scheduler_headless

    launch_scheduler_headless(server_args)


def launch_headless_scheduler(server_args: Any) -> EngineProcess:
    """Start TokenSpeed's headless launcher in a spawned child: a fresh
    interpreter that inherits no Rust thread and never consults the servicer
    switch. Only the cases :func:`launch_scheduler_ranks` cannot serve, and a
    prefill launch whose KV bootstrap server the engine's launcher hosts
    (:func:`prefill_bootstrap_server_is_the_launchers`), go this way: the
    child is a second full Python/torch process per engine pod."""
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_run_headless, args=(server_args,), name="smg-headless-scheduler"
    )
    process.start()
    return EngineProcess(process)


_LAUNCHER_MODULE = "tokenspeed.runtime.entrypoints.engine"


def _is_missing_launcher_module(error: BaseException) -> bool:
    name = error.name if isinstance(error, ModuleNotFoundError) else None
    return bool(name) and (name == _LAUNCHER_MODULE or _LAUNCHER_MODULE.startswith(f"{name}."))


def _host_rank_starter(launcher: Any, server_args: Any) -> tuple[Any, str]:
    mode = getattr(server_args, "disaggregation_mode", None)
    name = "_start_encode_ranks" if mode == "encode" else "_start_ranks"
    starter = getattr(launcher, name, None)
    if not callable(starter):
        return None, f"missing {name}"
    try:
        inspect.signature(starter).bind(server_args, None, None, True)
    except TypeError as error:
        return None, f"incompatible {name} signature ({error})"
    except ValueError:
        pass
    return starter, ""


def _close_host_resource(what: str, close: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    try:
        close(*args, **kwargs)
    except Exception:
        logger.exception("Failed to close TokenSpeed %s", what)


def _launch_host_ranks(launcher: Any, host_starter: Any, server_args: Any) -> EngineProcessGroup:
    refusals_fn: Any = getattr(launcher, "rust_host_refusals", None)
    if getattr(server_args, "disaggregation_mode", None) != "encode" and callable(refusals_fn):
        refusals: Any = refusals_fn(server_args)
        if refusals:
            raise NotImplementedError(f"The engine host does not support {', '.join(refusals)} yet")
    cleanup = contextlib.ExitStack()
    rank_procs: list[Any] = []
    rank_readers: list[Any] = []
    try:
        if (metrics_service := getattr(launcher, "metrics_service", None)) is not None:
            metrics_service.prepare(server_args)
            cleanup.callback(
                _close_host_resource, "metrics service", metrics_service.close, timeout=2.0
            )
        launch_metrics: Any = getattr(launcher, "launch_metrics_server", None)
        if callable(launch_metrics) and (server := launch_metrics(server_args)) is not None:
            cleanup.callback(
                _close_host_resource, "metrics server", setattr, server, "should_exit", True
            )
        port_args = launcher.PortArgs.init_new(server_args)
        prepare = launcher.prepare_model_and_tokenizer
        server_args.model, server_args.tokenizer = prepare(server_args.model, server_args.tokenizer)
        latch = FaultLatch()
        on_fault_signal(latch, signal.SIGUSR1, signal.SIGQUIT, what="TokenSpeed scheduler")
        if metrics_service is not None:
            metrics_service.start(server_args, port_args)
        relay_cls: Any = getattr(launcher, "MetricsRelay", None)
        configs = getattr(port_args, "metrics_producer_configs", None)
        relay: Any = relay_cls(configs) if callable(relay_cls) and configs else None
        if relay is not None:
            cleanup.callback(_close_host_resource, "metrics relay", relay.close, timeout=2.0)
        processes, readers = host_starter(server_args, port_args, relay, True)
        rank_procs = list(processes)
        rank_readers = list(readers)

        def wait_ready() -> list[dict]:
            try:
                return wait_for_ready_reports(rank_readers, rank_procs)
            finally:
                for reader in rank_readers:
                    with contextlib.suppress(Exception):
                        reader.close()

        held = (argparse.Namespace(shutdown=cleanup.close),)
        ranks = SchedulerProcesses(rank_procs, ready=wait_ready, holding=held)
        engine = latch.attach(EngineProcessGroup(ranks))
        ranks.watch_ready("TokenSpeed scheduler", on_failure=engine.fault)
    except BaseException:
        for reader in rank_readers:
            with contextlib.suppress(Exception):
                reader.close()
        try:
            if rank_procs:
                _close_host_resource("scheduler ranks", SchedulerProcesses(rank_procs).shutdown)
        finally:
            cleanup.close()
        raise
    logger.info(
        "Started %d scheduler rank process(es) from the servicer process: pids %s",
        len(ranks.processes),
        ", ".join(str(pid) for pid in ranks.pids),
    )
    return engine


def launch_scheduler_ranks(server_args: Any) -> EngineProcessGroup | EngineProcess:
    """Start the scheduler rank processes from this process, the way
    TokenSpeed's headless launcher (``launch_scheduler_headless``, what ``ts
    serve --headless`` runs) starts them: the environment and start method it
    sets, one ``ts-host`` process per rank via ``_start_ranks`` /
    ``_start_encode_ranks`` (attention-DP included) or, on older builds,
    ``run_event_loop`` (or its data-parallel controller), each with a pipe for
    its ready report. ``server_args`` are the headless ones
    (:func:`headless_server_args`), so the ranks dial the servicer's
    handshake. This process has already imported TokenSpeed for the
    servicer's own facts, so hosting the launch here costs no second
    interpreter, where the spawned launcher was a full Python/torch process
    per engine pod, idle once the ranks ran.

    The ranks are spawned (TokenSpeed sets the start method), so they inherit
    no Rust thread. A rank that hits an exception signals its parent (SIGUSR1,
    then exits on its own terms; SIGQUIT from its process-tree cleanup);
    TokenSpeed's launch-phase handler kills the whole process tree, so the
    group's own handler takes its place and the servicer drains and exits
    through :func:`supervise`. The spawned launcher child is kept for a
    TokenSpeed that lacks these entry points (they are the launcher's own
    internals), for a caller off the main thread, where no handler can be
    installed, and for a prefill launch whose KV bootstrap server the
    engine's launcher hosts, which :meth:`TokenSpeedLauncher.launch` leaves
    to that launcher before this function is reached
    (:func:`prefill_bootstrap_server_is_the_launchers`).
    """
    if threading.current_thread() is not threading.main_thread():
        logger.info(
            "Scheduler launch left to TokenSpeed's headless launcher in a spawned process "
            "(not on the main thread)"
        )
        return launch_headless_scheduler(server_args)
    host_reason = ""
    try:
        launcher = importlib.import_module(_LAUNCHER_MODULE)

        set_envs_and_config = launcher._set_envs_and_config
        prepare_model_and_tokenizer = launcher.prepare_model_and_tokenizer
        configure_logger = launcher.configure_logger
        port_args_type = launcher.PortArgs
        host_starter, host_reason = _host_rank_starter(launcher, server_args)
        if host_starter is None:
            scheduler_ranks = launcher._scheduler_ranks
            run_event_loop = launcher.run_event_loop
            run_data_parallel_controller_process = launcher.run_data_parallel_controller_process
            memory_saver_type = launcher.TorchMemorySaverAdapter
    except (ImportError, AttributeError) as error:
        if isinstance(error, ImportError) and not _is_missing_launcher_module(error):
            raise
        logger.warning(
            "Scheduler launch left to TokenSpeed's headless launcher in a spawned process: %s",
            f"{host_reason} ({error})" if host_reason else error,
        )
        return launch_headless_scheduler(server_args)

    configure_logger(server_args)
    set_envs_and_config(server_args)
    ensure_spawn_start_method("TokenSpeed scheduler")
    if host_starter is not None:
        return _launch_host_ranks(launcher, host_starter, server_args)
    port_args = port_args_type.init_new(server_args)
    server_args.model, server_args.tokenizer = prepare_model_and_tokenizer(
        server_args.model, server_args.tokenizer
    )
    # The processes are built first and started only once the fault handlers
    # are in: a rank that fails during its start signals its parent at once.
    processes: list = []
    readers: list = []
    writers: list = []
    starts: list = []
    if not server_args.mapping.attn.has_dp:
        memory_saver = memory_saver_type.create(enable=server_args.enable_memory_saver)
        for rank in scheduler_ranks(server_args):
            rank_args = copy.copy(server_args)
            rank_args.mapping = copy.deepcopy(server_args.mapping)
            rank_args.mapping.rank = rank
            reader, writer = multiprocessing.Pipe(duplex=False)
            processes.append(
                multiprocessing.Process(
                    target=run_event_loop,
                    args=(rank_args, port_args, writer),
                    name=f"smg-scheduler-rank-{rank}",
                )
            )
            readers.append(reader)
            writers.append(writer)
            starts.append(memory_saver.configure_subprocess)
    else:
        reader, writer = multiprocessing.Pipe(duplex=False)
        processes.append(
            multiprocessing.Process(
                target=run_data_parallel_controller_process,
                args=(server_args, port_args, writer),
                name="smg-scheduler-dp-controller",
            )
        )
        readers.append(reader)
        writers.append(writer)
        starts.append(contextlib.nullcontext)
    latch = FaultLatch()
    on_fault_signal(latch, signal.SIGUSR1, signal.SIGQUIT, what="TokenSpeed scheduler")
    for process, writer, around_start in zip(processes, writers, starts):
        with around_start():
            process.start()
        # The child holds its end of the pipe; this one closes, so a rank that
        # dies before reporting shows as EOF on the reader rather than as a
        # wait, and no descriptor pair stays open for the servicer's life.
        writer.close()
    ranks = SchedulerProcesses(processes, ready=lambda: wait_for_ready_reports(readers, processes))
    engine = latch.attach(EngineProcessGroup(ranks))
    ranks.watch_ready("TokenSpeed scheduler", on_failure=engine.fault)
    logger.info(
        "Started %d scheduler rank process(es) from the servicer process: pids %s",
        len(ranks.processes),
        ", ".join(str(pid) for pid in ranks.pids),
    )
    return engine


def tokenizer_dir_for(server_args: Any) -> str | None:
    """The local tokenizer directory for the served model, or ``None``."""
    args = EngineConfigView(server_args).server_args
    return resolve_tokenizer_dir(args.tokenizer or args.model, args.revision)


# ---------------------------------------------------------------------------
# Disaggregation: the prefill side's bootstrap server, the roles this path serves
# ---------------------------------------------------------------------------


def prefill_bootstrap_server_is_the_launchers(server_args: Any) -> bool:
    """Whether a prefill launch's KV bootstrap server is the engine's own
    headless launcher's to host: the role is prefill and the engine's PD
    registry hands no bootstrap server class out. Since the engine's Rust
    control plane its launcher brings the server up itself ahead of the
    ranks, and the registry lost the class at the same commit; before that
    the registry hands the class out and no launcher hosts one. The
    registry's class is the capability read, so neither kind of engine is
    mistaken for the other."""
    args = EngineConfigView(server_args).server_args
    if args.disaggregation_mode != "prefill":
        return False
    pd_utils = importlib.import_module("tokenspeed.runtime.pd.utils")
    return getattr(getattr(pd_utils, "KVClassType", None), "BOOTSTRAP_SERVER", None) is None


def bootstrap_ports(server_args: Any) -> tuple[int, ...]:
    """The port a prefill side's KV bootstrap server binds
    (``--disaggregation-bootstrap-port``), whoever starts it (this launcher,
    the engine's headless launcher, or its frontend under the Python
    servicer), once the KV event publishers' ports are drawn; none for the
    other roles."""
    args = EngineConfigView(server_args).server_args
    if args.disaggregation_mode != "prefill" or not args.disaggregation_bootstrap_port:
        return ()
    return (args.disaggregation_bootstrap_port,)


def engine_metrics_ports(server_args: Any) -> tuple[int, ...]:
    """The fixed Prometheus port TokenSpeed's own launcher binds
    (``--enable-metrics --metrics-port N``); none when Prometheus metrics are
    off or the port is ephemeral."""
    if not getattr(server_args, "enable_metrics", False):
        return ()
    reporters = getattr(server_args, "metrics_reporters", None)
    if reporters is not None and "prometheus" not in reporters:
        return ()
    port = getattr(server_args, "metrics_port", None)
    if isinstance(port, bool) or not isinstance(port, int) or port <= 0:
        return ()
    return (port,)


def kv_bootstrap_server(server_args: Any) -> Any | None:
    """Start the engine's KV bootstrap server for a prefill launch and return
    it; ``None`` for any other role, and on an engine whose own headless
    launcher hosts it (:func:`prefill_bootstrap_server_is_the_launchers`).

    Under prefill/decode disaggregation the prefill side hosts the rendezvous
    the decode side discovers its KV at (``--disaggregation-bootstrap-port``).
    Who starts it is the engine's contract, not this launcher's launch path.
    Since the engine's Rust control plane its headless launcher brings the
    server up itself, and :meth:`TokenSpeedLauncher.launch` leaves a prefill
    launch on such an engine to that launcher: one started here too would
    bind the port twice. Before that the engine's frontend started it (which
    the Python servicer inherits), a headless launch had none, and the
    registry hands the class out: this launcher starts it, whichever way the
    ranks start (from this process or through the engine's spawned launcher).
    It must be up before the prefill ranks start: each rank registers with it
    once, and a rank that misses it is a prefill no decode can find. The
    server runs on its own thread and binds the port on every interface; the
    launcher closes it when it ends."""
    args = EngineConfigView(server_args).server_args
    if args.disaggregation_mode != "prefill" or prefill_bootstrap_server_is_the_launchers(
        server_args
    ):
        return None
    pd_utils = importlib.import_module("tokenspeed.runtime.pd.utils")
    backend = pd_utils.TransferBackend(args.disaggregation_transfer_backend)
    server = pd_utils.get_kv_class(backend, pd_utils.KVClassType.BOOTSTRAP_SERVER)(
        args.disaggregation_bootstrap_port
    )
    logger.info(
        "Bootstrap server started for disaggregation mode on port %s (%s transfer)",
        args.disaggregation_bootstrap_port,
        backend.value,
    )
    return server


def close_kv_bootstrap_server(server: Any) -> None:
    """Stop a bootstrap server :func:`kv_bootstrap_server` started; a
    failure to stop it is a logged line at the end of the launcher's life,
    never the exit code."""
    if server is None:
        return
    try:
        server.close()
    except Exception:  # noqa: BLE001 -- the process is ending; nothing to recover
        logger.exception("The KV bootstrap server did not stop cleanly")


def refuse_encode_role_without_wire(server_args: Any) -> None:
    """Refuse an EPD encode launch on an engine whose direct msgpack wire
    predates the encode request, before anything starts.

    On such an engine the encode rank reads the in-process channel only and
    never dials the servicer's handshake, so the handshake-time refusal of an
    engine that lists no encode request is never reached: the worker would
    wait in silence past its scheduler-startup bound (the engine rank's own
    start counts as its sign of life), SERVING nothing. The capability is read
    off the installed engine's wire module: the encode role's own READY
    builder (``zmq_wire.encode_ready_response``, the registration an encode
    rank dials in with on an engine whose ranks run its Rust control plane,
    where the encode request type lives in the wire crate, not in the Python
    module), or the request-type byte of a wire whose Python side carries the
    encode request itself (``zmq_wire.REQ_TYPE_ENCODE``). The other roles
    pass; an engine that is not installed (the launcher's unit tests) is left
    to the handshake-time check, while an installed engine whose wire module
    does not import is refused by name (a broken engine would otherwise wait
    in silence too)."""
    if EngineConfigView(server_args).server_args.disaggregation_mode != "encode":
        return
    try:
        zmq_wire = importlib.import_module("tokenspeed.runtime.engine.zmq_wire")
    except ImportError as error:
        if getattr(error, "name", None) == "tokenspeed":
            return  # no engine installed (the launcher's unit tests)
        raise ServicerConfigError(
            f"The Rust servicer cannot read the EPD encode capability off this engine "
            f"build ({error}): its wire module does not import; run this worker on the "
            f"deprecated Python servicer (--servicer-impl python / {SERVICER_IMPL_ENV}=python)"
        ) from None
    registers_encode_role = getattr(zmq_wire, "encode_ready_response", None) is not None
    if not registers_encode_role and getattr(zmq_wire, "REQ_TYPE_ENCODE", None) is None:
        raise ServicerConfigError(
            "The Rust servicer does not serve the EPD encode role on this engine build "
            "(disaggregation_mode='encode'): its direct msgpack wire carries no encode request, "
            "so the encode rank would never dial the servicer's handshake and the worker would "
            "wait in silence, serving nothing; run an engine whose wire carries the encode "
            "request, or this worker on the deprecated Python servicer (--servicer-impl python / "
            f"{SERVICER_IMPL_ENV}=python)"
        )


def encode_bootstrap_host(server_args: Any) -> str:
    """The encode worker's own address, which every encode request names as
    the host the prefill side pulls the embedding from: the engine's own
    reading of it (``get_local_ip_by_remote``), as the Python encoder
    servicer fills it. Empty when the engine's helper yields no address or
    cannot be imported: the Rust servicer refuses the launch by name then,
    rather than sending the worker a rendezvous no peer can reach (the
    launch's ``--host`` is usually an unspecified address)."""
    del server_args  # the address is the engine's reading, not the launch's --host
    try:
        from tokenspeed.runtime.utils.network import get_local_ip_by_remote
    except ImportError:
        return ""
    host = get_local_ip_by_remote()
    return str(host) if host else ""


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TokenSpeedLauncher(RustLauncher):
    """The TokenSpeed launcher's lifecycle: the facts come from TokenSpeed's
    model config and server args, and the scheduler rank processes start
    from this process on the headless server args."""

    engine = "TokenSpeed"
    started = "scheduler"
    counted = "DP rank"
    server_class = "TokenSpeedGrpcServer"
    ipc_prefix = "tokenspeed-servicer"
    handshake_port_env = HANDSHAKE_PORT_ENV
    drain_secs_env = DRAIN_SECS_ENV
    drain_linger_secs_env = DRAIN_LINGER_SECS_ENV
    startup_timeout_secs_env = STARTUP_TIMEOUT_SECS_ENV
    startup_ceiling_secs_env = STARTUP_CEILING_SECS_ENV
    silence_timeout_secs_env = SILENCE_TIMEOUT_SECS_ENV
    prefill_tokens_per_sec_env = PREFILL_TOKENS_PER_SEC_ENV
    kv_events_env = KV_EVENTS_ENV
    metrics_port_env = METRICS_PORT_ENV
    metrics_port_flag = METRICS_PORT_FLAG
    metrics_host_env = METRICS_HOST_ENV
    without_tokenizer = "string stops will be refused"
    warmup_env = WARMUP_ENV
    warmup_default_budget_secs = DEFAULT_BUDGET_SECS
    # TokenSpeed's ``ModelConfig`` for the served model, built on first use
    # and kept for the hooks after it: the KV-events default reads the cache's
    # layer labels off it, the facts the rest.
    _cached_model_config: Any = None
    # The prefill side's KV bootstrap server (:func:`kv_bootstrap_server`),
    # started before the ranks and closed when the launcher ends; ``None``
    # for the other roles and on an engine whose headless launcher hosts its
    # own.
    _bootstrap_server: Any = None
    # The line the KV-events default logged when the engine's own word kept
    # the publisher off; the facts hand it to the servicer.
    _kv_events_left_off: str | None = None
    # The chunk-remainders knob's setting (:func:`read_remainders_setting`),
    # read in ``prepare`` with the launcher's other knobs.
    _remainders: str = DEFAULT_REMAINDERS
    _start_defaults_state: start_defaults.StartDefaultsState | None = None

    def prepare(self, args: Any) -> None:
        # Read before any engine work, whether or not the warm-up runs and
        # whatever the role: a bad value is the same named exit as a bad
        # warm-up level, not a start that ignores it.
        self._remainders = read_remainders_setting()
        if self._start_defaults_state is None:
            self._start_defaults_state = start_defaults.StartDefaultsState()
        start_defaults.apply_start_defaults(args, state=self._start_defaults_state)

    def metrics_bind_address(
        self, args: Any, environ: Mapping[str, str] | None = None
    ) -> str | None:
        # ServerArgs.metrics_* belongs to the engine. The servicer's flags
        # are exported to its environment by the argument parser.
        return super().metrics_bind_address(
            argparse.Namespace(host=args.host, port=args.port), environ=environ
        )

    def model_config(self, args: Any) -> Any:
        if self._cached_model_config is None:
            self._cached_model_config = _model_config(args)
        return self._cached_model_config

    def listener_ports(self, args: Any) -> tuple[int, ...]:
        return reserved_launch_ports(args)

    def kv_events_default(self, args: Any, exclude: Iterable[int | None] = ()) -> str | None:
        # An encode worker runs the vision tower only, with no KV cache to
        # publish from: its server args are left as given (the Python server's
        # rule). The engine's word is asked on the model config the facts read
        # a hook later, and a reason is kept for them.
        if EngineConfigView(args).server_args.disaggregation_mode == "encode":
            return None

        def unpublishable() -> str | None:
            reason = kv_events_unpublishable(args, self.model_config(args))
            self._kv_events_left_off = kv_events_left_off(reason) if reason else None
            return reason

        return default_kv_events_config(args, unless=unpublishable, exclude=exclude)

    def facts(self, args: Any) -> dict[str, Any]:
        model = model_facts(args, self.model_config(args))
        facts = {**model, **server_facts(args, model_dtype=model.get("model_dtype"))}
        if self._kv_events_left_off:
            # One more launcher-derived entry of the server args: the Rust
            # servicer refuses SubscribeKvEvents with it in place of its
            # standing text, which names the flag and no reason.
            server_args = json.loads(facts["server_args_json"])
            server_args["kv_events_left_off"] = self._kv_events_left_off
            facts["server_args_json"] = json.dumps(server_args, sort_keys=True)
        return facts

    def tokenizer_dir(self, args: Any) -> str | None:
        return tokenizer_dir_for(args)

    def launch(self, args: Any, handshake_port: int, facts: Mapping[str, Any]) -> Any:
        headless = headless_server_args(args, handshake_port=handshake_port)
        if prefill_bootstrap_server_is_the_launchers(args):
            # The engine's headless launcher hosts the prefill side's KV
            # bootstrap server, so it starts the ranks, whatever entry points
            # the engine has: ranks started from this process would have no
            # server to register with. An in-process start on such an engine
            # brings the engine's own server up first (the launcher follow-up).
            logger.info(
                "Scheduler launch left to TokenSpeed's headless launcher in a spawned process "
                "(it hosts the prefill side's KV bootstrap server)"
            )
            return launch_headless_scheduler(headless)
        # Before the ranks, whichever way they start: a prefill rank registers
        # with the server once (``None`` for the other roles).
        self._bootstrap_server = kv_bootstrap_server(args)
        return launch_scheduler_ranks(headless)

    async def serve(self, args: Any) -> int:
        try:
            return await super().serve(args)
        finally:
            close_kv_bootstrap_server(self._bootstrap_server)
            self._bootstrap_server = None

    def warmup_inputs(self, args: Any, facts: Mapping[str, Any]) -> Any:
        return warmup_inputs(args, facts, remainders=self._remainders)

    def warmup_wire(self, target: str) -> Any:
        return warmup_wire(target)


async def serve_rust(server_args: Any) -> int:
    """Serve this process's gRPC contract from Rust: start the Rust server,
    start the scheduler ranks against its handshake, and supervise both
    until a signal or a failure (:class:`TokenSpeedLauncher`). Returns the
    process exit code. The EPD encode role runs here too: the Rust servicer
    mounts the encoder service on an engine whose handshake lists the encode
    request, and fails the start by name on one that does not; an engine whose
    wire predates the encode request is refused first
    (:func:`refuse_encode_role_without_wire`)."""
    refuse_encode_role_without_wire(server_args)
    return await TokenSpeedLauncher().serve(server_args)
