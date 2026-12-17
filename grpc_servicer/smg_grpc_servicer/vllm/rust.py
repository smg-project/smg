"""The Rust request path of the vLLM gRPC servicer, behind one flag.

Upstream vLLM's gRPC server (``vllm serve <model> --grpc`` /
``python -m vllm.entrypoints.grpc_server``) imports this package's servicer
classes and hosts them on an AsyncLLM. Setting ``SMG_VLLM_SERVICER_IMPL=rust``
(or ``--servicer-impl rust``, a flag this package adds to ``vllm serve``'s
parser as a vLLM general plugin, see :mod:`smg_grpc_servicer.vllm.plugin`) keeps that same
entrypoint but hands the process to :func:`serve_rust` before an AsyncLLM or
a Python gRPC server exists: the ``vllm.grpc.engine.VllmEngine`` contract is
served by the Rust :class:`smg.servicer.VllmGrpcServer` on a Rust-owned
thread, and the engine cores are started from this same process (vLLM's own
``CoreEngineProcManager``, built from the launcher's parsed namespace the way
``vllm serve --headless`` builds it), dialing the servicer's same-host ZMQ
handshake. Python keeps the lifecycle only. The Router cannot tell the two
implementations apart.

The switch runs ahead of the launcher's ``serve_grpc`` without a vLLM
change: the launcher imports this package's servicer classes at module
level, and that import installs the switch over ``serve_grpc`` (see
:mod:`smg_grpc_servicer.vllm.launcher_switch`). A launcher that carries the
check in its own source instead works the same::

    from smg_grpc_servicer.vllm import resolve_servicer_impl, serve_rust
    if resolve_servicer_impl(args) == "rust":
        raise SystemExit(await serve_rust(args))

Rust mode serves the whole contract: text generation, PD disaggregation
(connector KV-transfer params pass through both ways and ``GetServerInfo``
carries the pairing identity), Router-preprocessed media, worker-side media
processing (``media_refs``, through the same ``--mm-processor`` backends as
the Python servicer, see :mod:`smg_grpc_servicer.vllm.rust_media`, or through
smg's own pipeline with ``--mm-processor smg``, see :func:`smg_media_options`),
``Embed``, ``FlushCache``, ``GetTokenizer`` and ``SubscribeKvEvents``. The
Rust implementation is the default; the Python one is selected with
``--servicer-impl python`` / ``SMG_VLLM_SERVICER_IMPL=python`` and is
deprecated (the launcher logs its deprecation when it is chosen).
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import dataclasses
import glob
import importlib
import importlib.util
import inspect
import ipaddress
import json
import logging
import multiprocessing
import os
from collections.abc import Iterable, Mapping
from typing import Any

from smg_grpc_servicer.config_view import positive_int
from smg_grpc_servicer.constrained_decoding import structural_tag_vocabulary
from smg_grpc_servicer.hostport import (
    host_flags as _host_flags,
)
from smg_grpc_servicer.hostport import (
    host_port,
)
from smg_grpc_servicer.hostport import (
    split_tcp_host_port as _split_tcp_host_port,
)

# The lifecycle's defaults and the switch's choices, re-exported: this
# launcher's own documented values.
from smg_grpc_servicer.rust_lifecycle import (  # noqa: F401
    DEFAULT_DRAIN_SECS,
    DEFAULT_PREFILL_TOKENS_PER_SEC,
    DEFAULT_SILENCE_TIMEOUT_SECS,
    DEFAULT_STARTUP_CEILING_SECS,
    DEFAULT_STARTUP_TIMEOUT_SECS,
    DRAIN_LINGER_SECS,
    IMPLS,
    KV_EVENTS_ENDPOINT_UNDER_TLS,
    SERVICER_IMPL_FLAG,
    SOURCE_DEFAULT,
    EngineProcess,
    EngineProcessGroup,
    RustLauncher,
    ServicerConfigError,
    apply_kv_events_default,
    refuse_servicer_tls,
    resolve_tokenizer_dir,
    servicer_switch,
    servicer_tls_given,
)
from smg_grpc_servicer.vllm import METRICS_HOST_ENV, METRICS_PORT_ENV, MULTIPROC_METHOD_ENV
from smg_grpc_servicer.vllm.config_view import (
    EngineConfigView,
    mm_processor_kwargs,
    multimodal_config,
)
from smg_grpc_servicer.vllm.kv_transfer import runs_mooncake
from smg_grpc_servicer.vllm.launcher_switch import LAUNCHER_MODULES, SUPPORTED_VLLM_RELEASES
from smg_grpc_servicer.vllm.media_refs import FETCHABLE_MODALITIES
from smg_grpc_servicer.vllm.model_info import (
    constrained_decoding_start,
    engine_reasoning_parser,
    eos_token_ids_with_generation_config,
    mm_device_do_normalize,
    mm_encoder_budget,
    mm_item_limits,
    model_facts,
    server_facts,
)
from smg_grpc_servicer.vllm.warmup import WARMUP_ENV, warmup_inputs_from_config, warmup_wire

logger = logging.getLogger(__name__)

SERVICER_IMPL_ENV = "SMG_VLLM_SERVICER_IMPL"
HANDSHAKE_PORT_ENV = "SMG_VLLM_SERVICER_HANDSHAKE_PORT"
DRAIN_SECS_ENV = "SMG_VLLM_SERVICER_DRAIN_SECS"
# How long the engine stays up after the drain's last stream: 1 s, or
# KV_PRODUCER_DRAIN_LINGER_SECS for an engine that produces KV.
DRAIN_LINGER_SECS_ENV = "SMG_VLLM_SERVICER_DRAIN_LINGER_SECS"
# A PD prefill engine's stream ends when its prefill does; the decode worker
# pulls the KV over the connector (NIXL) afterwards, which the servicer does
# not see, so the engine stays up this long after the last stream. A busy
# decode worker can pull later than this (NIXL reads the KV when the decode
# scheduler admits the request); DRAIN_LINGER_SECS_ENV raises it.
KV_PRODUCER_DRAIN_LINGER_SECS = 5.0
KV_PRODUCER_ROLES = ("kv_producer", "kv_both")
STARTUP_TIMEOUT_SECS_ENV = "SMG_VLLM_SERVICER_STARTUP_TIMEOUT_SECS"
STARTUP_CEILING_SECS_ENV = "SMG_VLLM_SERVICER_STARTUP_CEILING_SECS"
SILENCE_TIMEOUT_SECS_ENV = "SMG_VLLM_SERVICER_SILENCE_TIMEOUT_SECS"
PREFILL_TOKENS_PER_SEC_ENV = "SMG_VLLM_SERVICER_PREFILL_TOKENS_PER_SEC"
# Set to 0/false/no/off to keep vLLM's KV event publisher off when the
# launcher was given no --kv-events-config (see `default_kv_events_config`).
KV_EVENTS_ENV = "SMG_VLLM_SERVICER_KV_EVENTS"
# What upstream's gRPC entrypoint references when it carries the switch.
HOOK_SYMBOL = "resolve_servicer_impl"
# The launcher files the switch binds when they are imported, by module name
# (``launcher_switch.LAUNCHER_MODULES``), relative to the vLLM package: derived
# from the one list, so a layout added there is counted by the preflight too.
LAUNCHER_PATHS = tuple(os.path.join(*name.split(".")[1:]) + ".py" for name in LAUNCHER_MODULES)


def model_info_from_config(
    vllm_config: Any, *, log_stats: bool | None = None, encoder_budget: int | None = None
) -> dict[str, Any]:
    """`VllmGrpcServer` keyword arguments from vLLM's own config: the facts
    both servicers advertise (`model_facts`, `server_facts`), plus the inputs
    only the Rust servicer needs up front because no Python runs on its
    request path. ``log_stats`` is whether the engine cores are started with
    their scheduler statistics on (``--disable-log-stats`` not given): such
    an engine's wire reports every scheduler step, which the servicer's
    pushed load records say from the first record; ``None`` leaves the
    servicer to classify the wire by what it shows. ``encoder_budget`` is the
    engine's encoder budget when the caller derived it already
    (:func:`~smg_grpc_servicer.vllm.model_info.mm_encoder_budget`); ``None``
    derives it here."""
    view = EngineConfigView(vllm_config)
    model_config = vllm_config.model_config
    facts = {**model_facts(model_config), **server_facts(vllm_config)}
    # `server_facts` carries the multimodal encoder dtype for the Python
    # servicer's GetServerInfo; the Rust servicer derives it from `model_dtype`
    # itself, by the same rule, and its binding takes no such keyword.
    facts.pop("multimodal_encoder_dtype", None)
    # KV-event publishing, as the Python servicer resolves it: only vLLM's ZMQ
    # publisher can be relayed; anything else leaves SubscribeKvEvents off.
    events = view.kv_events
    structured_outputs_backend = str(view.structured_outputs.backend or "auto")
    return {
        **facts,
        # The Rust servicer stops on the full set vLLM's frontend assembles
        # (the generation config's extras included) and advertises that set.
        "eos_token_ids": eos_token_ids_with_generation_config(model_config),
        # The pairing fields are absent when the config does not carry them;
        # the binding takes every keyword.
        "kv_cache_dtype": str(facts.get("kv_cache_dtype", "")),
        "attention_backend": str(facts.get("attention_backend", "")),
        "model_dtype": str(facts.get("model_dtype", "")),
        "block_size": int(facts.get("block_size", 0) or 0),
        "structured_outputs_backend": structured_outputs_backend,
        "kv_events_endpoint": events.endpoint if events.relayed else "",
        "kv_events_replay_endpoint": events.replay_endpoint if events.relayed else "",
        "kv_events_topic": events.topic if events.relayed else "",
        # The pooler config vLLM's frontend merges into a pooling request's
        # unset fields (`PoolingParams._merge_default_parameters`); absent on
        # most generation models.
        "pooler_use_activation": view.pooler.use_activation,
        "pooler_dimensions": view.pooler.dimensions,
        "mm_device_do_normalize": mm_device_do_normalize(vllm_config),
        "mm_item_limits": mm_item_limits(vllm_config),
        "mm_encoder_budget": (
            mm_encoder_budget(vllm_config) if encoder_budget is None else encoder_budget
        ),
        "engine_reasoning_parser": engine_reasoning_parser(vllm_config),
        "constrained_decoding_start": constrained_decoding_start(vllm_config),
        # The vocabulary of structural-tag nodes that backend takes, when the
        # xgrammar installed beside the engine predates the current one: the
        # Router spells such a worker's structural tags in the older vocabulary.
        "structural_tag_vocabulary": structural_tag_vocabulary(structured_outputs_backend),
        # Whether a Mooncake connector runs in the engine at all, off the raw
        # `kv_transfer_config` (the top-level connector or any child a wrapper
        # lists): the servicer withholds a PD decode side's KV-transfer rejection
        # notice there, whatever connector the projection above reports.
        "runs_mooncake": runs_mooncake(vllm_config),
        # How many trailing prompt tokens a PD decode side computes itself
        # after its KV pull; the servicer holds those to the model's
        # vocabulary even when the request's handoff is honoured.
        "pd_local_tail": pd_local_tail(vllm_config),
        # Encoder-cache disaggregation, off `ec_transfer_config` as the Python
        # servicer reads it; the Rust servicer refuses a request that names a
        # connector when none runs.
        **ec_transfer_facts(vllm_config),
        "log_stats": log_stats,
    }


def pd_local_tail(vllm_config: Any) -> int:
    """How many trailing prompt tokens a PD decode side still computes on
    this engine after pulling the prompt's KV: the last one, which the
    scheduler recomputes to sample the next, or the speculative drafter's
    prefill lookahead where that is longer. vLLM 0.31 and later read it as
    ``num_prefill_lookahead_tokens``, and NIXL pulls short of it so that the
    decoder computes the drafter's window itself (``_prefill_backoff``, one
    token less than the lookahead; the whole lookahead is a safe upper
    bound). An older vLLM has no such lookahead: its connectors pull the
    whole prompt, or all but the last token."""
    lookahead = getattr(vllm_config, "num_prefill_lookahead_tokens", 0)
    return max(1, int(lookahead or 0))


def ec_transfer_facts(vllm_config: Any) -> dict[str, Any]:
    """The encoder-cache disaggregation identity the Rust servicer advertises,
    read off ``ec_transfer_config`` as the Python servicer reads it: whether a
    connector runs at all, which, this engine's role, and for a Mooncake
    consumer one ZMQ address per data-parallel rank (``ec_port + rank *
    tensor_parallel_size`` on ``ec_ip``). The Rust servicer manages every rank
    it starts, so no rank's slot is left empty."""
    ec_config = getattr(vllm_config, "ec_transfer_config", None)
    if ec_config is None:
        return {
            "supports_ec_transfer": False,
            "ec_connector": "",
            "ec_role": "",
            "ec_zmq_addrs": [],
        }
    connector = str(getattr(ec_config, "ec_connector", None) or "")
    addrs: list[str] = []
    if connector == "ECMooncakeConnector" and bool(getattr(ec_config, "is_ec_consumer", False)):
        parallel = vllm_config.parallel_config
        tensor_parallel = int(getattr(parallel, "tensor_parallel_size", 1) or 1)
        ranks = int(getattr(parallel, "data_parallel_size", 1) or 1)
        host = str(getattr(ec_config, "ec_ip", None) or "127.0.0.1")
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = int(getattr(ec_config, "ec_port", 0) or 0)
        addrs = [f"tcp://{host}:{port + rank * tensor_parallel}" for rank in range(ranks)]
    return {
        "supports_ec_transfer": True,
        "ec_connector": connector,
        "ec_role": str(getattr(ec_config, "ec_role", None) or ""),
        "ec_zmq_addrs": addrs,
    }


def default_kv_events_config(
    args: argparse.Namespace,
    environ: Mapping[str, str] | None = None,
    exclude: Iterable[int | None] = (),
    *,
    skip_multinode: bool = False,
) -> Any | None:
    """Turn vLLM's KV event publisher on when the launcher was given no
    ``--kv-events-config``; returns the configuration applied, or None.

    The shared rule (``rust_lifecycle.apply_kv_events_default``) with vLLM's
    default, applied to the namespace before the engine args and the engine
    cores are built from it: the typed ``KVEventsConfig`` once ``vllm.config``
    is importable, else the JSON form the launcher's parser takes; the ZMQ
    endpoint at a free port of this host, one per data-parallel engine (each
    publishes at the port after its predecessor's), clear of the gRPC port
    and of ``exclude``; vLLM's own defaults for the rest (the topic). When
    ``skip_multinode`` is set (the Rust servicer path), multi-node
    data-parallel launches leave automatic publishing off unless
    ``--kv-events-config`` is passed explicitly because remote worker nodes
    cannot see a port probed on the leader.
    """
    unless = (
        (lambda: "multi-node data-parallel worker nodes run on separate hosts")
        if (skip_multinode and _is_multinode_dp_args(args))
        else None
    )
    ranks = int(getattr(args, "data_parallel_size", None) or 1)
    return apply_kv_events_default(
        args,
        _zmq_publisher_config,
        env_name=KV_EVENTS_ENV,
        environ=environ,
        ranks=ranks,
        unless=unless,
        exclude=exclude,
        # vLLM's publisher connects to a tcp:// address of one host, and
        # binds no IPv6: under TLS nothing is left for several ranks.
        endpoint_under_tls=KV_EVENTS_ENDPOINT_UNDER_TLS if ranks < 2 else None,
        replay=True,
    )


# vLLM's default for ``--data-parallel-rpc-port``.
DEFAULT_DATA_PARALLEL_RPC_PORT = 29550


def engine_handshake_ports(args: argparse.Namespace) -> tuple[int, ...]:
    """The port vLLM's own frontend binds its engine handshake on over TCP
    once the KV event publishers' ports are drawn (the Python servicer's
    launch; the Rust launch dials its own handshake instead): its
    ``--data-parallel-rpc-port`` under data parallelism, where an engine off
    this host or an elastic EP group makes the handshake TCP. None without
    data parallelism, where the handshake is IPC."""
    data_parallel = int(getattr(args, "data_parallel_size", None) or 1) > 1
    if not data_parallel and not getattr(args, "enable_elastic_ep", False):
        return ()
    port = getattr(args, "data_parallel_rpc_port", None)
    return (int(port) if port else DEFAULT_DATA_PARALLEL_RPC_PORT,)


def _zmq_publisher_config(endpoint: str, replay_endpoint: str | None = None) -> Any:
    """vLLM's configuration of its ZMQ KV event publisher at ``endpoint`` and
    optional replay ROUTER at ``replay_endpoint``: the typed form once
    ``vllm.config`` is importable, else as the launcher's parser takes it."""
    kwargs: dict[str, Any] = {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": endpoint,
    }
    if replay_endpoint:
        kwargs["replay_endpoint"] = replay_endpoint
    try:
        from vllm.config import KVEventsConfig

        return KVEventsConfig(**kwargs)
    except ImportError:  # the launcher's parser hands the config over as JSON too
        return kwargs


def smg_media_options(
    vllm_config, settings, tokenizer_dir: str | None, encoder_budget: int | None = None
) -> dict[str, Any] | None:
    """What the binding builds smg's own media pipeline from (``--mm-processor
    smg``): the model's config directory and id, the pixel format the engine
    takes, its dtype, and the ``--mm-*`` caps. ``None`` when the served model
    takes no media, in which case the mode is ignored as the Python processors
    ignore it.

    An engine that normalizes pixels on device (vLLM's ``mm_device_do_normalize``,
    the default where the model supports it) takes raw ``uint8`` pixels and
    would normalize anything else twice; the pipeline writes raw pixels then.
    The engine's ``mm_processor_kwargs`` go along as overrides of the
    preprocessor config (less ``device``, which only says where vLLM's own
    processor would run), read from its multimodal config, where the engine
    moves them at construction (:func:`.config_view.mm_processor_kwargs`; the
    model config's own attribute is init-only and reads ``None`` on every
    engine); a knob the pipeline has no field for is refused at launch rather
    than silently ignored. The engine's own per-prompt media
    limits (``--limit-mm-per-prompt``) go along too: the pipeline refuses
    above them as the engine's own server does, whatever its own caps say. So
    does the engine's video frame budget (``--media-io-kwargs``
    ``video.num_frames``, else its loader's default), so a clip costs the same
    tokens as on the engine's own server for the families whose processor
    takes the loader's frames (unless ``SMG_VLLM_MM_MAX_VIDEO_FRAMES`` caps the
    budget below the engine's count, when the pipeline samples fewer frames
    than the engine's server would, as the cap intends); the sampling rules
    of the engine's loader go along by name (``video_loader_rule``, which
    says which rule reaches which family), and the pipeline refuses the
    entries that reach the family (every rule the default loader reads for a
    family on that loader, the flag rules for a family whose loader the engine
    registers for its processor class, none for a sampler that never followed
    a loader), takes a ``video.fps`` entry as the rate of the interval walk
    and passes the rest. The engine's encoder budget goes along as
    well (``encoder_budget`` when the caller derived it, else derived here):
    the pipeline refuses an item above it before the engine, which would admit
    the item and never schedule it.
    """
    from smg_grpc_servicer.vllm.mm_processor import SOURCE_DEFAULT as MEDIA_SOURCE_DEFAULT

    model_config = vllm_config.model_config
    if not getattr(model_config, "is_multimodal_model", False):
        logger.warning(
            "mm_processor=%s ignored: the served model is not multimodal", settings.processor
        )
        return None
    model_path = str(model_config.model)
    model_dir = (
        model_path
        if os.path.isfile(os.path.join(model_path, "config.json"))
        else tokenizer_dir or model_path
    )
    dtype = str(getattr(model_config, "dtype", "") or "").removeprefix("torch.")
    processor_kwargs = {
        key: value for key, value in mm_processor_kwargs(model_config).items() if key != "device"
    }
    return {
        "model_dir": model_dir,
        "model_id": model_path,
        "raw_pixels": mm_device_do_normalize(vllm_config),
        "encoder_dtype": dtype or "float32",
        "processor_kwargs_json": (
            json.dumps(processor_kwargs, sort_keys=True) if processor_kwargs else None
        ),
        "max_inflight": settings.max_inflight,
        "max_items": settings.max_items,
        "engine_item_limits": engine_item_limits(model_config),
        "engine_encoder_budget": (
            mm_encoder_budget(vllm_config) if encoder_budget is None else encoder_budget
        )
        or None,
        "max_item_bytes": settings.max_item_bytes,
        "fetch_timeout_ms": settings.fetch_timeout_ms,
        "video_fetch_timeout_ms": settings.video_fetch_timeout_ms,
        "fetch_max_retries": settings.fetch_max_retries,
        "fetch_initial_backoff_ms": settings.fetch_initial_backoff_ms,
        "fetch_max_backoff_ms": settings.fetch_max_backoff_ms,
        "video_frame_budget": video_frame_budget(model_config),
        "video_loader_rule": video_loader_rule(model_config),
        # A launcher that was not given the policy sends none, so the pipeline
        # reads SMG_MM_TURBOJPEG as the router does; a value from the flag or
        # from SMG_VLLM_MM_TURBOJPEG travels as resolved.
        "turbojpeg": (
            settings.turbojpeg
            if settings.sources.get("turbojpeg") != MEDIA_SOURCE_DEFAULT
            else None
        ),
        "source": settings.source,
    }


def engine_item_limits(model_config) -> dict[str, int] | None:
    """The engine's per-prompt media limits for the modalities the pipeline
    fetches, as vLLM resolved ``--limit-mm-per-prompt`` (its own server refuses
    a prompt above them); ``None`` on a config that does not carry them, which
    leaves the pipeline to its own caps."""
    mm_config = multimodal_config(model_config)
    get_limit = getattr(mm_config, "get_limit_per_prompt", None)
    if not callable(get_limit):
        return None
    return {modality: int(get_limit(modality)) for modality in FETCHABLE_MODALITIES}


def video_frame_budget(model_config, environ: Mapping[str, str] | None = None) -> int | None:
    """The number of frames the engine's own loader samples a video to: its
    ``--media-io-kwargs`` ``video.num_frames`` when set (``0`` for a non-positive
    count, which vLLM reads as every frame), else the loader's default, under
    the same ``SMG_VLLM_MM_MAX_VIDEO_FRAMES`` cap the other processors apply
    (``clamp_video_frames``); ``None`` when neither is known, which leaves the
    pipeline's spec to its own constant. A sampling rule of the loader that the
    pipeline cannot follow is reported by ``video_loader_rule``, not here."""
    from smg_grpc_servicer.vllm.mm_processor import (
        DEFAULT_MAX_VIDEO_FRAMES,
        ENV_MAX_VIDEO_FRAMES,
        clamp_video_frames,
        env_int,
        vllm_default_video_frames,
    )

    source = os.environ if environ is None else environ
    mm_config = multimodal_config(model_config)
    kwargs = getattr(mm_config, "media_io_kwargs", None) or {}
    if not isinstance(kwargs, Mapping):
        kwargs = {}
    default = vllm_default_video_frames()
    max_frames = env_int(source, ENV_MAX_VIDEO_FRAMES, DEFAULT_MAX_VIDEO_FRAMES, minimum=0)
    capped = clamp_video_frames(kwargs, max_frames, default) or {}
    video = capped.get("video") if isinstance(capped, Mapping) else None
    num_frames = video.get("num_frames") if isinstance(video, Mapping) else None
    if num_frames is None:
        num_frames = default
    if num_frames is None:
        return None
    return max(int(num_frames), 0)


# The sampling keys of the ``--media-io-kwargs`` video dict that an engine
# loader reads: vLLM forwards every key that is not a codec option to the
# loader's frame picker; the default loader reads ``fps`` alone (``num_frames``
# is the frame budget ``video_frame_budget`` reports and the pipeline follows),
# the loaders the engine registers for a processor class read ``fps``,
# ``max_frames``, ``min_frames`` and ``temporal_patch_size``. Reported as
# given, values included: which of them reach a family, and what a value means
# to its loader (a non-positive ``fps`` is no rate to the default loader and
# ``min_frames`` per clip to the others), is the pipeline's call per family.
VIDEO_SAMPLING_KEYS = ("fps", "max_frames", "min_frames", "temporal_patch_size")


def video_loader_rule(model_config, environ: Mapping[str, str] | None = None) -> str | None:
    """The sampling rules of the engine's video loader that the smg pipeline
    cannot follow (but for the interval walk, which takes a reported
    ``video.fps`` as its rate), each named the way the launcher was given it,
    or ``None``:
    an explicit ``video.video_backend`` in ``--media-io-kwargs``, whatever its
    value (vLLM's media connector adds the loader it registers for a processor
    class only when the kwargs name none, so an explicit kwarg wins over that
    loader and over the environment, ``opencv`` included), else a
    ``VLLM_VIDEO_LOADER_BACKEND`` other than the default ``opencv``, and every
    sampling key of the video kwargs that an engine loader reads
    (``VIDEO_SAMPLING_KEYS``), whatever its value; several rules are joined by
    ``"; "``, each spelled the way it was given (the flag rules with the
    flag's name, the environment rule with the variable's). The pipeline
    refuses them at launch per family: for a family that samples the way the
    engine's default loader does (Gemma 4), the rules that loader reads (a
    kwarg naming ``opencv`` is its own loader, a non-positive ``fps`` is no
    rate to it, and it never reads the three keys of the per-class loaders, so
    those pass); for a family whose loader the engine registers for its
    processor class (the Qwen2-VL line, Qwen3-Omni, the GLM-5 family and the
    Qwen3-VL family: the environment variable never reaches that loader, an
    explicit ``opencv`` swaps it), the flag rules alone; and none for the
    families with a sampler of their own, which start as before, so a
    fleet-wide loader setting does not block them: they never followed the
    loader, but for the interval walk, which takes a reported ``fps`` as its
    rate."""
    source = os.environ if environ is None else environ
    mm_config = multimodal_config(model_config)
    kwargs = getattr(mm_config, "media_io_kwargs", None) or {}
    video = kwargs.get("video") if isinstance(kwargs, Mapping) else None
    video = video if isinstance(video, Mapping) else {}
    rules: list[str] = []
    # vLLM takes the kwarg over the loader it registers for a processor class
    # (the connector fills `video_backend` only when the kwargs carry none) and
    # over the environment (`kwargs.pop("video_backend") or
    # envs.VLLM_VIDEO_LOADER_BACKEND`), so an explicit kwarg is reported
    # whatever its value: whether `opencv` is a family's own loader or a swap
    # is the pipeline's call per family. The environment setting counts only
    # without a kwarg, and only when it names another loader than the default.
    backend = video.get("video_backend")
    loader = (source.get("VLLM_VIDEO_LOADER_BACKEND") or "").strip()
    if backend is not None:
        rules.append(f"--media-io-kwargs video.video_backend={backend}")
    elif loader and loader.lower() != "opencv":
        rules.append(f"VLLM_VIDEO_LOADER_BACKEND={loader}")
    for key in VIDEO_SAMPLING_KEYS:
        value = video.get(key)
        if value is not None:
            rules.append(f"--media-io-kwargs video.{key}={value}")
    return "; ".join(rules) or None


# ---------------------------------------------------------------------------
# Headless engine: upstream's own engine-core launch, from the parsed namespace
# ---------------------------------------------------------------------------


def _fill_frontend_defaults(ns: argparse.Namespace) -> None:
    """``run_headless`` reads a few frontend fields (``reasoning_parser_plugin``,
    ...) that only the ``vllm serve`` parser defines; a bare
    ``python -m vllm.entrypoints.grpc_server`` namespace gets their defaults."""
    try:  # vLLM 0.33+
        from vllm.entrypoints.common.cli_args import FrontendArgs
    except ImportError:
        try:
            from vllm.entrypoints.launchers.cli_args import FrontendArgs
        except ImportError:
            try:  # older layout
                from vllm.entrypoints.openai.cli_args import FrontendArgs
            except ImportError:
                return
    if not dataclasses.is_dataclass(FrontendArgs):
        return
    for field in dataclasses.fields(FrontendArgs):
        if hasattr(ns, field.name):
            continue
        if field.default is not dataclasses.MISSING:
            setattr(ns, field.name, field.default)
        elif field.default_factory is not dataclasses.MISSING:
            setattr(ns, field.name, field.default_factory())
        else:
            setattr(ns, field.name, None)


@dataclasses.dataclass(frozen=True)
class MultinodeDpPlan:
    """Resolved cross-node data-parallel topology behind one leader Rust
    gRPC servicer: local and remote engine cores dial ``tcp://<address>:<port>``
    and the leader spawns only its ``data_parallel_size_local`` local ranks."""

    data_parallel_size: int
    data_parallel_size_local: int
    data_parallel_address: str
    data_parallel_rpc_port: int


def _normalize_dp_address(raw: str) -> str:
    """Validate and normalize ``--data-parallel-address`` to a bare host or IP.

    Bracketed IPv6 literals (``[fd00::5]``) are validated and unbracketed so
    vLLM's ``ParallelConfig`` / ``get_tcp_uri`` receive a bare IPv6 literal
    while :func:`host_port` brackets it for ZMQ ``tcp://`` URLs. Schemes,
    embedded ports, userinfo, and whitespace are refused.
    """
    address = raw.strip()
    if "@" in address:
        raise ServicerConfigError("--data-parallel-address must be a host or IP without userinfo")
    if any(ch.isspace() for ch in address) or "/" in address:
        raise ServicerConfigError(
            f"--data-parallel-address must be a bare host or IP (no scheme or path), got {address!r}"
        )
    if "[" in address or "]" in address:
        if not (address.startswith("[") and address.endswith("]")):
            raise ServicerConfigError(
                f"--data-parallel-address has malformed brackets, got {address!r}"
            )
        bare = address[1:-1]
        try:
            ipaddress.IPv6Address(bare)
        except ValueError as error:
            raise ServicerConfigError(
                f"--data-parallel-address bracketed value must be an IPv6 literal, got {address!r}"
            ) from error
        return bare
    try:
        ipaddress.ip_address(address)
    except ValueError:
        if ":" in address:
            raise ServicerConfigError(
                "--data-parallel-address must be a bare host or IP without a port "
                f"(pass the port via --data-parallel-rpc-port), got {address!r}"
            ) from None
    return address


def _is_multinode_dp_args(args: Any) -> bool:
    """Whether ``args`` asks for DP ranks split across hosts
    (``data_parallel_size_local < data_parallel_size``, or ``nnodes > 1`` with
    ``data_parallel_size > 1`` when local size is unset)."""
    dp_size = positive_int(getattr(args, "data_parallel_size", None)) or 1
    if dp_size <= 1:
        return False
    dp_local = positive_int(getattr(args, "data_parallel_size_local", None))
    if dp_local is not None:
        return dp_local < dp_size
    nnodes = positive_int(getattr(args, "nnodes", None))
    return nnodes is not None and nnodes > 1


def _resolve_dp_local(args: Any, dp_size: int) -> int | None:
    """Resolve local DP rank count from ``--data-parallel-size-local`` or
    ``--nnodes`` (when ``dp_size > 1`` and local size is unset)."""
    raw_local = getattr(args, "data_parallel_size_local", None)
    if raw_local is not None:
        dp_local = positive_int(raw_local)
        if dp_local is None:
            raise ServicerConfigError(
                f"--data-parallel-size-local must be a positive integer, got {raw_local!r}"
            )
        if dp_local > dp_size:
            raise ServicerConfigError(
                f"--data-parallel-size-local ({dp_local}) cannot exceed "
                f"--data-parallel-size ({dp_size})"
            )
        return dp_local
    raw_nnodes = getattr(args, "nnodes", None)
    if raw_nnodes is None or dp_size <= 1:
        return None
    nnodes = positive_int(raw_nnodes)
    if nnodes is None:
        raise ServicerConfigError(f"--nnodes must be a positive integer, got {raw_nnodes!r}")
    if nnodes == 1:
        return None
    if dp_size % nnodes == 0:
        return dp_size // nnodes
    if nnodes % dp_size == 0:
        tp = positive_int(getattr(args, "tensor_parallel_size", None)) or 1
        pp = positive_int(getattr(args, "pipeline_parallel_size", None)) or 1
        pcp = positive_int(getattr(args, "prefill_context_parallel_size", None)) or 1
        world_size = dp_size * tp * pp * pcp
        if world_size % nnodes == 0:
            return 1
        raise ServicerConfigError(
            f"total parallel world size (dp={dp_size} * tp={tp} * pp={pp} * pcp={pcp} = "
            f"{world_size}) must be evenly divisible by --nnodes ({nnodes}) "
            "(or pass --data-parallel-size-local explicitly)"
        )
    raise ServicerConfigError(
        f"--data-parallel-size ({dp_size}) must be evenly divisible by --nnodes ({nnodes}) "
        "(or pass --data-parallel-size-local explicitly)"
    )


def _hosts_may_overlap(first: str, second: str) -> bool:
    """Return whether two bare hosts are equal or could resolve to the same IP.

    Two distinct literal IP addresses cannot collide; if either side is a
    hostname (not a literal IP), conservatively assume it may resolve to the
    other host without performing DNS lookups.
    """
    try:
        return ipaddress.ip_address(first) == ipaddress.ip_address(second)
    except ValueError:
        return True


def _check_multinode_kv_endpoint(
    field: str,
    endpoint: str,
    *,
    dp_local: int = 1,
    handshake_endpoint: tuple[str, int] | None = None,
    excluded_ports: tuple[int | None, ...] = (),
) -> None:
    """Reject KV-event publisher endpoints that cannot be bound and dialed across nodes.

    vLLM's ``ZmqEventPublisher`` special-cases ``tcp://*:0`` to resolve
    ``get_ip()`` (honoring ``VLLM_HOST_IP``), enable ``ZMQ_IPV6`` when needed,
    bind an ephemeral port on that IP, and report the concrete
    ``tcp://<node_ip>:<port>`` in the handshake. Non-``tcp://`` schemes,
    missing or non-numeric ports, concrete-host port-zero endpoints (e.g.
    ``tcp://10.0.0.8:0``, ``tcp://[fd00::5]:0``), fixed IPv6 endpoints (e.g.
    ``tcp://[fd00::5]:5557``), fixed-port wildcards (``tcp://*:5557``,
    ``tcp://0.0.0.0:...``, ``tcp://[::]:...``), loopback hosts, and node-local
    schemes remain unroutable across nodes. For ``endpoint`` (PUB), concrete
    IPv4/hostname addresses call ``PUB.connect()`` instead of ``PUB.bind()``
    (leaving no listener for SMG's ``SUB.connect()``), whereas
    ``replay_endpoint`` always binds across ``port .. port + dp_local - 1``
    (which must fit in ``1..65535`` and must not collide with the leader's
    handshake or gRPC/metrics listener ports).
    """
    if endpoint == "tcp://*:0":
        return
    guidance = (
        'set "tcp://*:0" (with VLLM_HOST_IP if needed) so each node binds an '
        "ephemeral port on its own reachable IP and reports it at handshake"
    )
    if endpoint.startswith(("ipc://", "inproc://")):
        raise ServicerConfigError(
            f"multi-node data parallelism cannot relay node-local --kv-events-config "
            f"{field}={endpoint!r}; {guidance}"
        )
    if not endpoint.startswith("tcp://"):
        raise ServicerConfigError(
            f"multi-node data parallelism requires a tcp:// --kv-events-config "
            f"{field}={endpoint!r}; {guidance}"
        )
    host, port = _split_tcp_host_port(endpoint)
    is_loopback, is_unspecified = _host_flags(host)
    if is_loopback or is_unspecified:
        raise ServicerConfigError(
            f"multi-node data parallelism cannot relay wildcard or loopback --kv-events-config "
            f"{field}={endpoint!r}; {guidance}"
        )
    if port is None or not port.isdigit():
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} must include a numeric port 1..65535; "
            f"{guidance}"
        )
    base_port = int(port)
    if base_port == 0:
        raise ServicerConfigError(
            f"multi-node data parallelism cannot use ephemeral port 0 on concrete "
            f"--kv-events-config {field}={endpoint!r} because vLLM only resolves and reports "
            f"assigned ephemeral ports for 'tcp://*:0'; {guidance}"
        )
    if ":" in host:
        raise ServicerConfigError(
            f"multi-node data parallelism cannot relay fixed IPv6 --kv-events-config "
            f"{field}={endpoint!r} because vLLM's ZmqEventPublisher does not enable ZMQ_IPV6 "
            f"on fixed endpoints; {guidance}"
        )
    if field == "endpoint":
        raise ServicerConfigError(
            f"multi-node data parallelism cannot relay concrete --kv-events-config "
            f"{field}={endpoint!r} because vLLM's ZmqEventPublisher connects instead of binding "
            f"non-wildcard IPv4/hostname PUB endpoints (leaving no listener for SMG's SUB "
            f"socket); {guidance}"
        )
    span = max(int(dp_local), 1)
    last_port = base_port + span - 1
    if last_port > 65535:
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} with --data-parallel-size-local "
            f"{span} spans ports {base_port}..{last_port}, exceeding 65535; {guidance}"
        )
    replay_ports = range(base_port, last_port + 1)
    if handshake_endpoint is not None:
        leader_host, leader_port = handshake_endpoint
        if leader_port in replay_ports and _hosts_may_overlap(host, leader_host):
            raise ServicerConfigError(
                f"--kv-events-config {field}={endpoint!r} (ports {base_port}..{last_port}) "
                f"conflicts with the leader data-parallel handshake "
                f"tcp://{host_port(leader_host, leader_port)}; "
                f'use a distinct port or "tcp://*:0"'
            )
    excluded = {p for p in excluded_ports if p}
    overlap = sorted(excluded.intersection(replay_ports))
    if overlap:
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} (ports {base_port}..{last_port}) "
            f"conflicts with the leader gRPC/metrics listener port(s) {overlap}; "
            f'use a distinct port or "tcp://*:0"'
        )


def _validate_multinode_kv_events(
    kv_events_config: Any,
    *,
    dp_local: int = 1,
    handshake_endpoint: tuple[str, int] | None = None,
    excluded_ports: tuple[int | None, ...] = (),
) -> None:
    """Validate explicit ``--kv-events-config`` on a multi-node DP launch.

    Accepts disabled or non-ZMQ configs, ``endpoint="tcp://*:0"`` (vLLM's
    native bind-and-resolve-IP mode), and ``replay_endpoint`` set to
    ``tcp://*:0`` or a non-loopback concrete fixed IPv4/hostname ``tcp://``
    address whose local-rank port range ``port .. port + dp_local - 1`` stays
    within ``1..65535`` and does not collide with the leader handshake or
    gRPC/metrics listeners. Refuses omitted or whitespace-padded endpoints,
    fixed-port wildcards, concrete-host port ``0``, fixed IPv6 endpoints,
    concrete IPv4/hostname PUB ``endpoint`` values, loopback hosts, node-local
    schemes, and colliding fixed replay port ranges.
    """
    if kv_events_config is None:
        return
    cfg: Any = kv_events_config
    if isinstance(cfg, str):
        stripped = cfg.strip()
        if not stripped:
            return
        try:
            cfg = json.loads(stripped)
        except ValueError:
            return
    if isinstance(cfg, Mapping):
        enabled = bool(cfg.get("enable_kv_cache_events", False))
        # vLLM's KVEventsConfig defaults `publisher` to "zmq" when omitted.
        publisher = cfg.get("publisher", "zmq")
        raw_endpoint = cfg.get("endpoint")
        raw_replay_endpoint = cfg.get("replay_endpoint")
    else:
        enabled = bool(getattr(cfg, "enable_kv_cache_events", False))
        publisher = getattr(cfg, "publisher", "zmq")
        raw_endpoint = getattr(cfg, "endpoint", None)
        raw_replay_endpoint = getattr(cfg, "replay_endpoint", None)
    if not enabled or publisher != "zmq":
        return
    endpoint = str(raw_endpoint) if raw_endpoint is not None else ""
    replay_endpoint = str(raw_replay_endpoint) if raw_replay_endpoint is not None else ""
    if endpoint and endpoint != endpoint.strip():
        raise ServicerConfigError(
            f"--kv-events-config endpoint={endpoint!r} must not have leading or trailing whitespace"
        )
    if replay_endpoint and replay_endpoint != replay_endpoint.strip():
        raise ServicerConfigError(
            f"--kv-events-config replay_endpoint={replay_endpoint!r} must not have leading or "
            "trailing whitespace"
        )
    if not endpoint:
        raise ServicerConfigError(
            "multi-node data parallelism requires an explicit --kv-events-config endpoint "
            '(omitting it defaults to "tcp://*:5557", which is unroutable across nodes); '
            'set "endpoint": "tcp://*:0" (with VLLM_HOST_IP if needed) so each node binds '
            "an ephemeral port on its own reachable IP and reports it at handshake"
        )
    _check_multinode_kv_endpoint(
        "endpoint",
        endpoint,
        dp_local=dp_local,
        handshake_endpoint=handshake_endpoint,
        excluded_ports=excluded_ports,
    )
    if replay_endpoint:
        _check_multinode_kv_endpoint(
            "replay_endpoint",
            replay_endpoint,
            dp_local=dp_local,
            handshake_endpoint=handshake_endpoint,
            excluded_ports=excluded_ports,
        )


_EC_CONSUMER_ROLES = ("ec_consumer", "ec_both")


def _is_ec_mooncake_consumer(ec_config: Any) -> bool:
    """Whether ``ec_config`` (a CLI JSON string, mapping, or ``ECTransferConfig``)
    configures an ``ECMooncakeConnector`` consumer."""
    if ec_config is None:
        return False
    cfg: Any = ec_config
    if isinstance(cfg, str):
        stripped = cfg.strip()
        if not stripped:
            return False
        try:
            cfg = json.loads(stripped)
        except ValueError:
            return False
    if isinstance(cfg, Mapping):
        connector = str(cfg.get("ec_connector") or "")
        is_consumer = bool(cfg.get("is_ec_consumer", False)) or (
            str(cfg.get("ec_role") or "") in _EC_CONSUMER_ROLES
        )
    else:
        connector = str(getattr(cfg, "ec_connector", None) or "")
        is_consumer = bool(getattr(cfg, "is_ec_consumer", False)) or (
            str(getattr(cfg, "ec_role", None) or "") in _EC_CONSUMER_ROLES
        )
    return connector == "ECMooncakeConnector" and is_consumer


def _validate_multinode_ec_transfer(ec_transfer_config: Any) -> None:
    """Refuse ``ECMooncakeConnector`` consumers on multi-node DP launches.

    ``ec_transfer_facts`` computes every DP rank's EC ZMQ address from the
    leader's single ``ec_ip``, which would route remote ranks' encoder-cache
    transfers to the leader node instead of their own host.
    """
    if _is_ec_mooncake_consumer(ec_transfer_config):
        raise ServicerConfigError(
            "multi-node data parallelism does not yet support ECMooncakeConnector consumers "
            "(remote ranks' encoder-cache endpoints cannot be derived from the leader's ec_ip)"
        )


def resolve_multinode_dp(
    args: Any,
    *,
    data_parallel_size: int | None = None,
    handshake_port: int | None = None,
    excluded_ports: tuple[int | None, ...] = (),
    require_port: bool = True,
) -> MultinodeDpPlan | None:
    """Validate data-parallel flags and return a :class:`MultinodeDpPlan` when
    DP ranks span hosts behind this leader servicer, or ``None`` for a
    same-host launch.

    Raises :class:`ServicerConfigError` on unsupported or conflicting flags
    (external/hybrid LB, non-zero start rank on the leader, invalid local size,
    unreachable loopback/wildcard address, unroutable ``--kv-events-config``
    endpoints, or missing/colliding RPC port).
    """
    if (
        bool(getattr(args, "data_parallel_hybrid_lb", False))
        or bool(getattr(args, "data_parallel_external_lb", False))
        or getattr(args, "data_parallel_rank", None) is not None
    ):
        raise ServicerConfigError(
            "--data-parallel-hybrid-lb, --data-parallel-external-lb, and --data-parallel-rank "
            "are not supported by the Rust vLLM servicer; run one gRPC servicer on the leader "
            "node with --data-parallel-address and --data-parallel-rpc-port, and "
            "`vllm serve --headless` on worker nodes"
        )
    start_rank = getattr(args, "data_parallel_start_rank", None)
    if start_rank is not None:
        try:
            parsed_start = int(start_rank)
        except (TypeError, ValueError) as error:
            raise ServicerConfigError(
                f"--data-parallel-start-rank must be 0 or unset on the leader, got {start_rank!r}"
            ) from error
        if parsed_start != 0:
            raise ServicerConfigError(
                f"the Rust vLLM gRPC servicer runs on the leader node "
                f"(--data-parallel-start-rank 0 or unset, got {parsed_start}); "
                "start worker nodes with `vllm serve --headless`"
            )
    dp_size = (
        data_parallel_size
        if data_parallel_size is not None
        else (positive_int(getattr(args, "data_parallel_size", None)) or 1)
    )
    dp_local = _resolve_dp_local(args, dp_size)
    if dp_local is None or dp_local == dp_size:
        return None
    node_rank = getattr(args, "node_rank", None)
    if node_rank is not None:
        try:
            parsed_node_rank = int(node_rank)
        except (TypeError, ValueError) as error:
            raise ServicerConfigError(
                f"--node-rank must be 0 or unset on the leader, got {node_rank!r}"
            ) from error
        if parsed_node_rank != 0:
            raise ServicerConfigError(
                f"the Rust vLLM gRPC servicer runs on the leader node "
                f"(--node-rank 0 or unset, got {parsed_node_rank}); "
                "start worker nodes with `vllm serve --headless`"
            )
    dp_backend = str(getattr(args, "data_parallel_backend", None) or "").strip().lower()
    if dp_backend == "ray":
        raise ServicerConfigError(
            "--data-parallel-backend ray is not supported for multi-node data parallelism "
            "with the Rust vLLM servicer (Ray engine actors skip the leader TCP handshake); "
            "use --data-parallel-backend mp and start worker nodes with `vllm serve --headless`"
        )

    raw_address = str(getattr(args, "data_parallel_address", None) or "").strip()
    if not raw_address:
        raise ServicerConfigError(
            f"multi-node data parallelism (--data-parallel-size-local {dp_local} < "
            f"--data-parallel-size {dp_size}) requires a reachable non-loopback "
            "--data-parallel-address so remote engine cores can connect"
        )
    address = _normalize_dp_address(raw_address)
    is_loopback, is_unspecified = _host_flags(address)
    if is_loopback or is_unspecified:
        raise ServicerConfigError(
            f"multi-node data parallelism (--data-parallel-size-local {dp_local} < "
            f"--data-parallel-size {dp_size}) requires a reachable non-loopback "
            f"--data-parallel-address, got {raw_address!r}"
        )

    raw_rpc_port = getattr(args, "data_parallel_rpc_port", None)
    cli_rpc_port: int | None = None
    if raw_rpc_port is not None:
        cli_rpc_port = positive_int(raw_rpc_port)
        if cli_rpc_port is None or not 1 <= cli_rpc_port <= 65535:
            raise ServicerConfigError(
                f"--data-parallel-rpc-port must be 1..65535, got {raw_rpc_port!r}"
            )
    if handshake_port is not None and cli_rpc_port is not None and handshake_port != cli_rpc_port:
        raise ServicerConfigError(
            f"{HANDSHAKE_PORT_ENV}={handshake_port} conflicts with --data-parallel-rpc-port "
            f"{cli_rpc_port}; remote engine cores dial the latter"
        )
    rpc_port = handshake_port if handshake_port is not None else cli_rpc_port
    if rpc_port is not None and not 1 <= rpc_port <= 65535:
        raise ServicerConfigError(f"--data-parallel-rpc-port must be 1..65535, got {rpc_port}")
    _validate_multinode_kv_events(
        getattr(args, "kv_events_config", None),
        dp_local=dp_local,
        handshake_endpoint=(address, rpc_port) if rpc_port is not None else None,
        excluded_ports=excluded_ports,
    )
    _validate_multinode_ec_transfer(getattr(args, "ec_transfer_config", None))

    if rpc_port is None:
        if not require_port:
            return None
        raise ServicerConfigError(
            f"multi-node data parallelism requires --data-parallel-rpc-port (1..65535) or "
            f"{HANDSHAKE_PORT_ENV} so remote engine cores know which port to dial"
        )
    if rpc_port in excluded_ports:
        raise ServicerConfigError(
            f"data-parallel handshake port {rpc_port} must differ from the gRPC and metrics ports"
        )
    return MultinodeDpPlan(
        data_parallel_size=dp_size,
        data_parallel_size_local=dp_local,
        data_parallel_address=address,
        data_parallel_rpc_port=rpc_port,
    )


def refuse_multinode_dp_under_tls(
    plan: MultinodeDpPlan, environ: Mapping[str, str] | None = None
) -> None:
    """A multi-node data-parallel plan under the servicer's TLS variables is
    a :class:`ServicerConfigError`.

    The engine cores of the other nodes dial the leader at
    ``tcp://<address>:<port>`` in plain text, and the requests' token ids
    cross hosts on it: the listener's TLS covers none of that. The leader's
    Rust servicer refuses the address when it is built, by its own name for
    it (``ipc_base_url``), which the operator never set. This refusal comes
    before, and names the flag. A worker node starts no servicer of this
    package (``vllm serve --headless``): nothing there reads the variables."""
    given = servicer_tls_given(environ)
    if given:
        joined_at = host_port(plan.data_parallel_address, plan.data_parallel_rpc_port)
        raise ServicerConfigError(
            f"{given[0]} is set, and multi-node data parallelism joins its nodes at "
            f"tcp://{joined_at} (--data-parallel-address) in plain text: the requests' token "
            "ids would cross hosts outside the servicer's TLS. Unset the variable to serve in "
            "plain text, or serve the model from one node"
        )


def headless_namespace(
    args: argparse.Namespace,
    *,
    handshake_port: int,
    data_parallel_size: int,
    multinode_dp: MultinodeDpPlan | None = None,
) -> argparse.Namespace:
    """The launcher's parsed namespace re-aimed at ``vllm serve --headless``.

    Every engine argument stays exactly as parsed (there is no argv round
    trip, so the ``vllm serve <model> --grpc`` and ``python -m`` entrypoints
    both work); on a same-host launch the data-parallel group is pinned to
    this host and to the handshake port the Rust server bound, with every
    engine local; on a multi-node DP launch ``multinode_dp`` keeps the leader's
    local rank count and reachable TCP address so remote worker nodes dial the
    same handshake.
    """
    ns = argparse.Namespace(**vars(args))
    _fill_frontend_defaults(ns)
    # vLLM 0.34+ `run_headless` reads this internal `vllm serve` argument;
    # `None` (upstream's default) keeps the handshake with SMG's own server.
    if not hasattr(ns, "headless_client_handshake_address"):
        ns.headless_client_handshake_address = None
    ns.model_tag = None  # `args.model` already carries the positional
    ns.grpc = False
    ns.headless = True
    ns.api_server_count = 0
    if multinode_dp is not None:
        ns.data_parallel_size = multinode_dp.data_parallel_size
        ns.data_parallel_size_local = multinode_dp.data_parallel_size_local
        ns.data_parallel_address = multinode_dp.data_parallel_address
        ns.data_parallel_rpc_port = multinode_dp.data_parallel_rpc_port
        ns.data_parallel_start_rank = 0
    else:
        ns.data_parallel_size = data_parallel_size
        ns.data_parallel_size_local = data_parallel_size
        ns.data_parallel_address = "127.0.0.1"
        ns.data_parallel_rpc_port = handshake_port
        ns.data_parallel_start_rank = None
    ns.data_parallel_hybrid_lb = False
    ns.data_parallel_external_lb = False
    return ns


def _run_headless(ns: argparse.Namespace) -> None:
    """Child target: vLLM's own headless launch (`vllm serve --headless`)."""
    from vllm.entrypoints.cli.serve import run_headless

    run_headless(ns)


def launch_headless_engine(ns: argparse.Namespace) -> EngineProcess:
    """Start vLLM's headless launcher in a spawned child: a fresh interpreter
    that inherits no Rust thread and never consults the servicer switch again
    (it enters ``run_headless`` directly, not ``serve_grpc``). Only the cases
    the launcher alone serves go this way (see :func:`launch_engine_cores`):
    the child is a second full Python/torch process per engine pod."""
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_run_headless, args=(ns,), name="smg-headless-engine")
    process.start()
    return EngineProcess(process)


def _headless_config(engine_args: Any) -> Any:
    """Build vLLM's headless ``VllmConfig`` once so rendezvous ports stay shared."""
    from vllm.usage.usage_lib import UsageContext

    return engine_args.create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER, headless=True
    )


_DP_RENDEZVOUS_REQUIRED = (
    "data_parallel_master_ip",
    "data_parallel_master_port",
    "data_parallel_size",
)
_DP_RENDEZVOUS_OPTIONAL = (
    "_data_parallel_master_port_list",
    "_coord_store_port",
)


def _binding_takes(server_class: str, keyword: str) -> bool:
    """Whether the installed ``smg.servicer`` binding's ``server_class``
    constructor takes ``keyword``: a binding older than this package may not."""
    constructor = getattr(importlib.import_module("smg.servicer"), server_class)
    try:
        inspect.signature(constructor).bind_partial(**{keyword: None})
    except (TypeError, ValueError):
        return False
    return True


def _needs_dp_rendezvous(vllm_config: Any) -> bool:
    """Whether multi-node DP ranks coordinate via a shared process group.

    Mirrors vLLM's ``coordinated_dp`` gate (``dp_size > 1 and
    model_config.is_moe``): MoE engines run ``DPEngineCoreProc`` and must
    adopt the leader's rendezvous fields, whereas dense engines call
    ``reconfigure_for_independent_dp_rank()`` (``dp_size=1, dp_rank=0``)
    and expect an empty ``parallel_config`` map in INIT. Sending
    ``data_parallel_size > 1`` to a dense engine overwrites the reset size
    while leaving ``data_parallel_rank=0``, deadlocking distributed init.
    """
    parallel = getattr(vllm_config, "parallel_config", None)
    if int(getattr(parallel, "data_parallel_size", 1) or 1) <= 1:
        return False
    model_config = getattr(vllm_config, "model_config", None)
    is_moe = getattr(model_config, "is_moe", None)
    if is_moe is not None:
        return bool(is_moe)
    get_num_experts = getattr(model_config, "get_num_experts", None)
    if callable(get_num_experts):
        return int(get_num_experts()) > 0
    return False


def _dp_rendezvous_config(vllm_config: Any) -> dict[str, Any]:
    """Extract the leader's data-parallel rendezvous fields to share in INIT.

    Private vLLM attributes (``_data_parallel_master_port_list`` and
    ``_coord_store_port``) are version-dependent and included only when present
    and non-None. Port lists are copied so later mutations in vLLM cannot alter
    the snapshot handed to the Rust servicer.
    """
    parallel = vllm_config.parallel_config
    payload: dict[str, Any] = {key: getattr(parallel, key) for key in _DP_RENDEZVOUS_REQUIRED}
    for key in _DP_RENDEZVOUS_OPTIONAL:
        value = getattr(parallel, key, None)
        if value is not None:
            payload[key] = list(value) if key == "_data_parallel_master_port_list" else value
    return payload


def launch_engine_cores(
    ns: argparse.Namespace, *, config: Any = None
) -> EngineProcessGroup | EngineProcess:
    """Start the engine cores from this process, the way vLLM's headless
    launcher (``run_headless``) starts them on the head node: the headless
    engine config from the same namespace, then ``CoreEngineProcManager``
    with every engine local and the servicer's handshake address. This
    process has already imported vLLM and torch for the servicer's own
    config, so hosting the launch here costs no second interpreter, where
    the spawned launcher was a full Python/torch process per engine pod,
    idle once the cores ran.

    The cores are started by vLLM's own process manager, spawned rather than
    forked: this process hosts the Rust runtime's threads, which no child may
    inherit (the Python servicer's process ends up spawning them too, vLLM
    forces it there once CUDA is initialized). The launcher keeps the cases
    only it serves: the worker ranks of a multi-node engine
    (``node_rank_within_dp > 0``) and the ray data-parallel backend go through
    :func:`launch_headless_engine` unchanged.
    """
    from vllm.engine.arg_utils import AsyncEngineArgs

    engine_args = AsyncEngineArgs.from_cli_args(ns)
    vllm_config = _headless_config(engine_args) if config is None else config
    view = EngineConfigView(vllm_config)
    parallel = view.parallel
    if parallel.node_rank_within_dp > 0 or parallel.data_parallel_backend == "ray":
        logger.info(
            "Engine launch left to vLLM's headless launcher in a spawned process "
            "(node rank %d within the data-parallel group, backend %s)",
            parallel.node_rank_within_dp,
            parallel.data_parallel_backend,
        )
        return launch_headless_engine(ns)

    from vllm.utils.network_utils import get_tcp_uri
    from vllm.v1.engine.utils import CoreEngineProcManager
    from vllm.v1.executor import Executor

    # vLLM's default start method is fork; an explicit choice is kept.
    if os.environ.setdefault(MULTIPROC_METHOD_ENV, "spawn") != "spawn":
        logger.warning(
            "%s=%s: the engine cores are forked from the servicer process",
            MULTIPROC_METHOD_ENV,
            os.environ[MULTIPROC_METHOD_ENV],
        )
    launch = view.launch
    # vLLM 0.35 renamed the manager's `log_stats` to `collect_stats`
    # (vllm-project/vllm#68674); the value goes under the name this vLLM takes.
    # Unlike 0.35's `run_headless`, an OTLP traces endpoint does not turn the
    # stats on: the Rust servicer exports no traces that would read them.
    stats_keyword = (
        "collect_stats"
        if "collect_stats" in inspect.signature(CoreEngineProcManager).parameters
        else "log_stats"
    )
    manager = CoreEngineProcManager(
        local_engine_count=launch.local_engine_count,
        start_index=launch.start_index,
        local_start_index=0,
        vllm_config=vllm_config,
        local_client=False,
        handshake_address=get_tcp_uri(launch.master_ip, launch.rpc_port),
        executor_class=Executor.get_class(vllm_config),
        **{stats_keyword: not engine_args.disable_log_stats},
    )
    # The engine's own request-drain budget bounds the shutdown when one is
    # configured; otherwise the manager's best-effort grace applies.
    engines = EngineProcessGroup(manager, shutdown_timeout=launch.shutdown_timeout or None)
    logger.info(
        "Started %d engine core process(es) from the servicer process: pids %s",
        len(engines.pids),
        ", ".join(str(pid) for pid in engines.pids),
    )
    return engines


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def kv_role(args: Any) -> str:
    """The ``kv_role`` of the launcher's ``--kv-transfer-config`` (typed, a
    mapping, or its JSON form), or ``""`` without one."""
    config = getattr(args, "kv_transfer_config", None)
    if isinstance(config, str):
        try:
            config = json.loads(config) if config.strip() else None
        except ValueError:
            return ""
    if config is None:
        return ""
    role = (
        config.get("kv_role") if isinstance(config, Mapping) else getattr(config, "kv_role", None)
    )
    return str(role or "")


def default_drain_linger_secs(args: Any) -> float:
    """The drain's linger when :data:`DRAIN_LINGER_SECS_ENV` is unset:
    :data:`KV_PRODUCER_DRAIN_LINGER_SECS` for an engine whose KV a decode
    worker pulls after the stream ended (``kv_role`` ``kv_producer`` or
    ``kv_both``), else :data:`DRAIN_LINGER_SECS`."""
    return (
        KV_PRODUCER_DRAIN_LINGER_SECS if kv_role(args) in KV_PRODUCER_ROLES else DRAIN_LINGER_SECS
    )


class VllmLauncher(RustLauncher):
    """The vLLM launcher's lifecycle: the engine config, built once from the
    launcher's parsed namespace, serves the facts, the tokenizer lookup and
    the worker-side media options; the engine cores start from this
    process."""

    engine = "vLLM"
    started = "engine"
    counted = "engine"
    server_class = "VllmGrpcServer"
    ipc_prefix = "servicer"
    handshake_port_env = HANDSHAKE_PORT_ENV
    drain_secs_env = DRAIN_SECS_ENV
    drain_linger_secs_env = DRAIN_LINGER_SECS_ENV
    startup_timeout_secs_env = STARTUP_TIMEOUT_SECS_ENV
    startup_ceiling_secs_env = STARTUP_CEILING_SECS_ENV
    silence_timeout_secs_env = SILENCE_TIMEOUT_SECS_ENV
    prefill_tokens_per_sec_env = PREFILL_TOKENS_PER_SEC_ENV
    kv_events_env = KV_EVENTS_ENV
    metrics_port_env = METRICS_PORT_ENV
    metrics_host_env = METRICS_HOST_ENV
    without_tokenizer = "string stops will be refused"
    warmup_env = WARMUP_ENV

    def __init__(self) -> None:
        self.vllm_config: Any = None
        self.media: Any = None
        self.encoder_budget: int = 0
        self.multinode_launch: tuple[argparse.Namespace, Any] | None = None

    def warmup_inputs(self, args: argparse.Namespace, facts: Mapping[str, Any]) -> Any:
        return warmup_inputs_from_config(self.vllm_config)

    def warmup_wire(self, target: str) -> Any:
        return warmup_wire(target)

    def default_drain_linger_secs(self, args: argparse.Namespace) -> float:
        return default_drain_linger_secs(args)

    def prepare(self, args: argparse.Namespace) -> None:
        configure_logging()
        # Reject unsupported/invalid multi-node DP flags before loading vLLM.
        resolve_multinode_dp(args, require_port=False)

    def kv_events_default(
        self, args: argparse.Namespace, exclude: Iterable[int | None] = ()
    ) -> Any | None:
        return default_kv_events_config(args, exclude=exclude, skip_multinode=True)

    def facts(self, args: argparse.Namespace) -> dict[str, Any]:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.usage.usage_lib import UsageContext

        config_args = args
        if _is_multinode_dp_args(args):
            raw_dp_address = str(getattr(args, "data_parallel_address", None) or "").strip()
            if raw_dp_address:
                normalized = _normalize_dp_address(raw_dp_address)
                if normalized != getattr(args, "data_parallel_address", None):
                    config_args = argparse.Namespace(**vars(args))
                    config_args.data_parallel_address = normalized
        engine_args = AsyncEngineArgs.from_cli_args(config_args)
        self.vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.OPENAI_API_SERVER
        )
        # The engine cores collect their statistics unless `disable_log_stats`
        # (`launch_engine_cores`); the servicer is told the same.
        disable_log_stats = getattr(engine_args, "disable_log_stats", None)
        # The engine's encoder budget, derived once here (vLLM's helper builds
        # the largest item the model's processor can produce): the servicer
        # advertises it and the worker-side pipeline holds each item to it.
        self.encoder_budget = mm_encoder_budget(self.vllm_config)
        logger.info(
            "Engine encoder budget: %s",
            f"{self.encoder_budget} feature tokens per media item"
            if self.encoder_budget
            else "none (item sizes are left to the engine)",
        )
        return model_info_from_config(
            self.vllm_config,
            log_stats=None if disable_log_stats is None else not disable_log_stats,
            encoder_budget=self.encoder_budget,
        )

    def tokenizer_dir(self, args: argparse.Namespace) -> str | None:
        model = EngineConfigView(self.vllm_config).model
        return resolve_tokenizer_dir(model.tokenizer, model.tokenizer_revision)

    def server_extras(self, args: argparse.Namespace, tokenizer_dir: str | None) -> dict[str, Any]:
        """Worker-side media processing, from the same ``--mm-*`` settings
        (flags when the launcher has them, else the environment) as the
        Python servicer: the Python processors behind a bridge, or smg's own
        pipeline in Rust."""
        from smg_grpc_servicer.vllm.mm_processor import MODE_SMG, MmSettings
        from smg_grpc_servicer.vllm.rust_media import RustMediaBridge

        settings = MmSettings.from_args(args).resolve()
        smg_media = None
        if settings.processor == MODE_SMG:
            smg_media = smg_media_options(
                self.vllm_config, settings, tokenizer_dir, encoder_budget=self.encoder_budget
            )
        else:
            self.media = RustMediaBridge.build(
                self.vllm_config, settings, asyncio.get_running_loop()
            )
        logger.info(
            "Worker-side media processing: %s (source=%s)",
            MODE_SMG
            if smg_media is not None
            else self.media.name
            if self.media is not None
            else "off",
            settings.source if (smg_media is not None or self.media is not None) else "-",
        )
        extras: dict[str, Any] = {"media_processor": self.media, "smg_media_processor": smg_media}
        if self.multinode_launch is not None:
            ns, config = self.multinode_launch
            # Only these ranks inherit this process's environment. A binding
            # that does not take the count predates the cap it bounds.
            if _binding_takes(self.server_class, "data_parallel_size_local"):
                extras["data_parallel_size_local"] = ns.data_parallel_size_local
            if _needs_dp_rendezvous(config):
                extras["parallel_config"] = _dp_rendezvous_config(config)
        return extras

    def engine_endpoints(
        self,
        args: argparse.Namespace,
        knobs: Any,
        facts: Mapping[str, Any],
        *,
        listener_ports: tuple[int | None, ...],
    ) -> tuple[str, str, int]:
        """Resolve multi-node TCP endpoints and build the shared headless
        config once, or fall back to the same-host ``ipc://`` wire."""
        plan = resolve_multinode_dp(
            args,
            data_parallel_size=facts["data_parallel_size"],
            handshake_port=knobs.handshake_port,
            excluded_ports=listener_ports,
        )
        if plan is None:
            self.multinode_launch = None
            return super().engine_endpoints(
                args,
                knobs,
                facts,
                listener_ports=listener_ports,
            )
        refuse_multinode_dp_under_tls(plan)
        _validate_multinode_ec_transfer(getattr(self.vllm_config, "ec_transfer_config", None))
        from vllm.engine.arg_utils import AsyncEngineArgs

        # Independent configs allocate independent rendezvous ports. Bind the
        # server and launch local EngineCores from the same headless config.
        ns = headless_namespace(
            args,
            handshake_port=plan.data_parallel_rpc_port,
            data_parallel_size=plan.data_parallel_size,
            multinode_dp=plan,
        )
        self.multinode_launch = ns, _headless_config(AsyncEngineArgs.from_cli_args(ns))
        tcp_addr = f"tcp://{host_port(plan.data_parallel_address, plan.data_parallel_rpc_port)}"
        return tcp_addr, tcp_addr, plan.data_parallel_rpc_port

    def launch(
        self, args: argparse.Namespace, handshake_port: int, facts: Mapping[str, Any]
    ) -> Any:
        if self.multinode_launch is not None:
            ns, config = self.multinode_launch
            return launch_engine_cores(ns, config=config)
        return launch_engine_cores(
            headless_namespace(
                args, handshake_port=handshake_port, data_parallel_size=facts["data_parallel_size"]
            )
        )

    def launched(self, engine: Any) -> None:
        logger.info("Launched the headless engine (pid %s)", engine.pid)
        if self.media is not None:
            self.media.start_warmup()


async def serve_rust(args: argparse.Namespace) -> int:
    """Serve this process's gRPC contract from Rust: start the Rust server,
    launch the engine cores from the same parsed namespace, and supervise
    both (:class:`VllmLauncher`). ``args`` is the upstream launcher's
    namespace (``--host``/``--port`` plus ``AsyncEngineArgs``, and the
    frontend fields under ``vllm serve``). Returns the process exit code."""
    return await VllmLauncher().serve(args)


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def resolve_servicer_impl(
    args: argparse.Namespace | None = None, environ: Mapping[str, str] | None = None
) -> str:
    """Which implementation serves this process: ``args.servicer_impl`` when the
    launcher exposes the flag, else ``$SMG_VLLM_SERVICER_IMPL``, else rust
    (:data:`~smg_grpc_servicer.rust_lifecycle.DEFAULT_IMPL`, through the shared
    :func:`~smg_grpc_servicer.rust_lifecycle.servicer_switch`). A
    decision made with the flag in hand is written back to the environment,
    so :func:`require_python_impl` (which has no flag) agrees with it when
    ``--servicer-impl python`` overrides an exported ``rust``."""
    return servicer_switch(SERVICER_IMPL_ENV, args, environ)[0]


def servicer_impl_source(
    args: Any = None, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """:func:`resolve_servicer_impl`'s answer with where it came from:
    ``flag``, ``env`` or ``default`` (the shared
    :func:`~smg_grpc_servicer.rust_lifecycle.servicer_switch`, which writes a
    flag decision back to the environment the engine processes inherit)."""
    return servicer_switch(SERVICER_IMPL_ENV, args, environ)


def require_python_impl(environ: Mapping[str, str] | None = None) -> None:
    """Refuse to start the Python servicer unless it was chosen explicitly. A
    launcher that gets this far with the flag asking for Rust, or with nothing
    chosen (the Rust servicer is the default), ran without the switch; a
    silent Python servicer would report Rust coverage that never ran.

    A Python servicer that was chosen is refused all the same under the
    servicer's TLS variables (:func:`refuse_servicer_tls`): its listener is
    plain. The switch refuses that launch first, with its exit code. This is
    the answer for a launcher the switch never ran in: its flag for the Rust
    servicer is read by nothing here, so the refusal names the launch that
    reads it."""
    impl, origin = servicer_impl_source(environ=environ)
    if impl == "python":
        refuse_servicer_tls(
            "vLLM's Python servicer",
            rust_by=f"Start through `vllm serve <model> --grpc` with {SERVICER_IMPL_FLAG} rust",
            environ=environ,
        )
        return
    asked = (
        f"{SERVICER_IMPL_ENV}={impl}, but"
        if origin != SOURCE_DEFAULT
        else f"nothing chose a servicer ({SERVICER_IMPL_ENV} unset: the Rust servicer is the default), and"
    )
    raise RuntimeError(
        f"{asked} this process is starting the Python "
        "servicer: the switch this package installs over vLLM's gRPC launcher "
        "never ran (a launcher run as a file path or with this package's plugin "
        "left out of VLLM_PLUGINS, or one that did not import "
        "smg_grpc_servicer.vllm.servicer before defining serve_grpc). Start "
        "through `vllm serve <model> --grpc` or `python -m` on the launcher "
        f"module (vLLM {SUPPORTED_VLLM_RELEASES}), or choose the deprecated Python "
        f"servicer explicitly (--servicer-impl python / {SERVICER_IMPL_ENV}=python); "
        "a silent Python servicer would report Rust coverage that never ran."
    )


def require_python_media_mode(
    args: argparse.Namespace | None = None, environ: Mapping[str, str] | None = None
) -> str:
    """The ``--mm-processor`` mode the Python servicer will serve, checked
    before the launcher builds the engine: ``smg`` is the Rust servicer's own
    pipeline, and the Python servicer's own refusal of it comes only once the
    engine exists, after the whole model loaded (under a restart policy a
    crash loop that pays a full load per turn). The mode is known from the
    flags and the environment here, so the switch refuses it now, as a
    :class:`~smg_grpc_servicer.rust_lifecycle.ServicerConfigError` with the
    servicer's own message."""
    from smg_grpc_servicer.vllm.mm_processor import MmSettings, require_python_servicer_mode

    settings = MmSettings.from_args(args) if args is not None else MmSettings()
    try:
        return require_python_servicer_mode(settings, os.environ if environ is None else environ)
    except ValueError as error:
        raise ServicerConfigError(str(error)) from None


def upstream_hook_installed(vllm_root: str | None = None) -> bool:
    """Whether the installed vLLM's gRPC entrypoint will consult this
    package's flag: a launcher at a module path the switch binds
    (:data:`LAUNCHER_PATHS`) imports this package's servicer modules at
    module level, where the switch installs itself
    (:mod:`smg_grpc_servicer.vllm.launcher_switch`), or a launcher anywhere
    under ``entrypoints/`` carries the check in its own source. A launcher of
    another shape (the module moved, the import absent) is never bound, so it
    does not count even where it imports this package. Scans the launcher
    source without importing vLLM, so a launcher (``smg serve``, the e2e
    harness) can refuse a Rust lane up front instead of starting workers that
    would run Python."""
    roots: list[str] = []
    if vllm_root is not None:
        roots = [vllm_root]
    else:
        try:
            spec = importlib.util.find_spec("vllm")
        except (ImportError, ValueError):
            spec = None
        if spec is not None:
            roots = list(spec.submodule_search_locations or [])
    for root in roots:
        known = [os.path.join(root, relative) for relative in LAUNCHER_PATHS]
        for path in known:
            source = _read_source(path)
            if source is not None and (
                HOOK_SYMBOL in source or _imports_servicer_at_module_level(source)
            ):
                return True
        for path in glob.glob(os.path.join(root, "entrypoints", "**", "*.py"), recursive=True):
            source = None if path in known else _read_source(path)
            if source is not None and HOOK_SYMBOL in source:
                return True
    return False


def _read_source(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return None


_SWITCH_MODULES = (
    "smg_grpc_servicer.vllm.servicer",
    "smg_grpc_servicer.vllm.health_servicer",
)


_SWITCH_NAMES = ("VllmEngineServicer", "VllmHealthServicer")


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _imports_servicer_at_module_level(source: str) -> bool:
    """Whether a launcher imports a switch-installing module of this package
    at module level: directly, inside a top-level ``try``/``if``/``with``, or
    through the package's own lazy names (``from smg_grpc_servicer.vllm import
    VllmEngineServicer``, which imports the module). An ``if TYPE_CHECKING:``
    body never runs, and an import inside ``serve_grpc`` would run too late
    (the switch would bind over the next call, not the running one); neither
    counts."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    statements = list(tree.body)
    while statements:
        node = statements.pop()
        if isinstance(node, ast.ImportFrom):
            if node.module in _SWITCH_MODULES:
                return True
            if node.module == "smg_grpc_servicer.vllm" and any(
                alias.name in _SWITCH_NAMES for alias in node.names
            ):
                return True
        if isinstance(node, ast.Import) and any(
            alias.name in _SWITCH_MODULES for alias in node.names
        ):
            return True
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            statements.extend(node.orelse)
            continue
        if isinstance(node, (ast.Try, ast.If, ast.With)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                for child in getattr(node, field, []) or []:
                    statements.extend(
                        getattr(child, "body", [child])
                        if isinstance(child, ast.ExceptHandler)
                        else [child]
                    )
    return False


def require_upstream_hook(explicit: bool = True) -> None:
    """Fail a Rust lane whose vLLM would ignore the choice. The refusal names
    the choice as it was made: the variable when a flag or variable asked for
    the Rust servicer (``explicit``), the default when nothing chose (the
    operator set no variable to be told about), and the way out in both."""
    if upstream_hook_installed():
        return
    chosen = (
        f"{SERVICER_IMPL_ENV}=rust"
        if explicit
        else f"the Rust servicer (the default; --servicer-impl rust / {SERVICER_IMPL_ENV}=rust)"
    )
    raise RuntimeError(
        f"{chosen} needs a vLLM whose gRPC launcher consults this "
        "package's flag: one that imports smg_grpc_servicer.vllm.servicer at module "
        "level from a module path the switch binds (vllm/entrypoints/launchers/"
        "grpc_server.py, or vllm/entrypoints/grpc_server.py on vLLM 0.28 and 0.29, "
        "where the switch installs itself) or carries the check in its own "
        "serve_grpc. This installation's launcher does neither, so its workers would "
        "run the Python servicer; see grpc_servicer/README.md or select the deprecated "
        f"Python servicer with --servicer-impl python / {SERVICER_IMPL_ENV}=python."
    )


def configure_logging() -> None:
    """Route this package's logs through vLLM's handlers when vLLM configured
    them, else a plain stderr handler: the Rust path's lifecycle messages
    (listener, engine launch, drain) must not vanish into an unconfigured
    logger. What the package logged before any handler existed (the plugin's
    parse step, under a vLLM that configures logging after the parse) comes
    out first, through whichever handler this leaves in place."""
    from smg_grpc_servicer.vllm import attach_vllm_logging, has_handlers, release_held_records

    if attach_vllm_logging() or has_handlers():
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    release_held_records()
