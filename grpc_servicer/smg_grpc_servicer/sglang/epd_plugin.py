"""Managed-only scheduler hooks; legacy workers register no hooks from this module."""

from __future__ import annotations

import base64
import binascii
import importlib
import logging
import os
import sys
from array import array

from . import prepared_input as native

ENVELOPE = "__smg_managed_epd_v1"
ENABLE_ENV = "SMG_SGLANG_EPD"
ROLE_ENV = "SMG_SGLANG_MANAGED_EPD_ROLE"
EVENTS_ENV = "SMG_SGLANG_MANAGED_EPD_EVENTS"
SGLANG_VLM_CACHE_MB_ENV = "SGLANG_VLM_CACHE_SIZE_MB"
_SERVER_ARGS = "sglang.srt.server_args.ServerArgs"
_SCHEDULER = "sglang.srt.managers.scheduler.Scheduler"
_MM_INPUTS_MODULES = (
    "sglang.srt.managers.req_types",
    "sglang.srt.managers.schedule_batch",
)
_ENCODER = "sglang.srt.disaggregation.encoder.server.MMEncoder"
_registered_role = None
_sender = None
_context = None


def _resolve_mm_inputs_release_target() -> str:
    """Resolve ``MultimodalInputs.release_features`` across SGLang module layouts."""
    for module_name in _MM_INPUTS_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            continue
        mm_inputs = getattr(module, "MultimodalInputs", None)
        if isinstance(mm_inputs, type) and callable(getattr(mm_inputs, "release_features", None)):
            return f"{module_name}.MultimodalInputs.release_features"
    raise ValueError("managed EPD missing MultimodalInputs.release_features")


def _server_args_init_targets() -> tuple[str, ...]:
    """Resolve existing ``ServerArgs`` initialization hooks across SGLang versions."""
    try:
        module = importlib.import_module("sglang.srt.server_args")
    except ModuleNotFoundError as exc:
        if exc.name not in ("sglang", "sglang.srt", "sglang.srt.server_args"):
            raise
        return (f"{_SERVER_ARGS}.__post_init__", f"{_SERVER_ARGS}.resolve_once")
    server_args_cls = getattr(module, "ServerArgs", None)
    if not isinstance(server_args_cls, type):
        return (f"{_SERVER_ARGS}.__post_init__",)
    targets = tuple(
        f"{_SERVER_ARGS}.{method}"
        for method in ("__post_init__", "resolve_once")
        if callable(getattr(server_args_cls, method, None))
    )
    return targets or (f"{_SERVER_ARGS}.__post_init__",)


def _register_server_args_cache_hooks(hook_registry, hook_type) -> None:
    """Wrap ``ServerArgs`` initialization entry points to preserve operator VLM cache env."""
    for target in _server_args_init_targets():
        hook_registry.register(target, preserve_encoder_vlm_cache_env, hook_type.AROUND)


def register():
    """Opt into native launch dispatch, or install hooks for an already configured role."""
    global _registered_role
    role = os.environ.get(ROLE_ENV)
    if not role:
        if os.environ.get(ENABLE_ENV, "0") not in ("", "0"):
            from sglang.srt.plugins.hook_registry import HookRegistry, HookType

            main_spec = getattr(sys.modules.get("__main__"), "__spec__", None)
            module = (
                "__main__"
                if getattr(main_spec, "name", None) == "sglang.launch_server"
                else "sglang.launch_server"
            )
            HookRegistry.register(f"{module}.run_server", native_launch, HookType.AROUND)
            _register_server_args_cache_hooks(HookRegistry, HookType)
        return
    if _registered_role == role:
        return
    if role not in ("encoder", "prefill", "decode"):
        raise ValueError("managed scheduler role must be encoder, prefill, or decode")
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if role == "encoder":
        hooks = [
            (f"{_ENCODER}.__init__", encoder_initialized, HookType.AFTER),
            (
                f"{_ENCODER}._calculate_hashes_from_features",
                reuse_materialized_feature_hashes,
                HookType.AROUND,
            ),
            (f"{_ENCODER}._compute_direct_embedding", cached_direct_embedding, HookType.AROUND),
            (f"{_ENCODER}._compute_embedding", await_encoder_forward, HookType.AROUND),
            *(
                (target, preserve_encoder_vlm_cache_env, HookType.AROUND)
                for target in _server_args_init_targets()
            ),
        ]
    else:
        hooks = [
            (f"{_SCHEDULER}.__init__", initialized, HookType.AFTER),
            (f"{_SCHEDULER}.handle_generate_request", prepare_request, HookType.AROUND),
            (
                "smg_grpc_servicer.sglang.zmq_msgpack.ready_response_for_scheduler",
                advertise,
                HookType.AFTER,
            ),
        ]
        if role == "prefill":
            from sglang.srt.managers.scheduler import Scheduler

            # SGLang renamed the completion queue from inflight to transfer.
            completion_queue = "process_disagg_prefill_transfer_queue"
            if not hasattr(Scheduler, completion_queue):
                completion_queue = "process_disagg_prefill_inflight_queue"
                if not hasattr(Scheduler, completion_queue):
                    raise ValueError("managed EPD missing Scheduler prefill completion queue")
            mm_release_target = _resolve_mm_inputs_release_target()
            hooks.extend(
                [
                    (
                        f"{_SCHEDULER}._get_multimodal_inputs",
                        retain_receiver_owner,
                        HookType.AROUND,
                    ),
                    (f"{_SCHEDULER}._add_request_to_queue", before_queue, HookType.AROUND),
                    (
                        f"{_SCHEDULER}.{completion_queue}",
                        release_inflight_owners,
                        HookType.AFTER,
                    ),
                    (
                        f"{_SCHEDULER}._retire_aborted_prefill_result",
                        release_aborted_prefill_owner,
                        HookType.AFTER,
                    ),
                    (
                        f"{_SCHEDULER}.handle_bootstrap_failure",
                        release_bootstrap_failure_owner,
                        HookType.AFTER,
                    ),
                    (
                        mm_release_target,
                        release_mm_features_owner,
                        HookType.AFTER,
                    ),
                ]
            )
    for target, callback, kind in hooks:
        HookRegistry.register(target, callback, kind)
    _registered_role = role


def _is_managed_encoder_env() -> bool:
    """Return whether the process environment selects managed EPD or encoder mode."""
    return os.environ.get(ENABLE_ENV, "0") == "1" or os.environ.get(ROLE_ENV) == "encoder"


def _should_restore_vlm_cache_env(server_args, prior_raw: str | None) -> bool:
    """Return whether a ``ServerArgs`` write to ``SGLANG_VLM_CACHE_SIZE_MB`` should be undone.

    Only reverts when the variable was unset before ``ServerArgs`` ran (matching SGLang's
    Hopper Qwen3-VL serving override) and ``rl_on_policy_target`` is unset so SGLang's
    deterministic-inference RL guard remains intact.
    """
    return (
        _is_managed_encoder_env()
        and bool(getattr(server_args, "encoder_only", False))
        and getattr(server_args, "rl_on_policy_target", None) is None
        and prior_raw is None
    )


def _restore_vlm_cache_env(prior_raw: str | None, *, log: bool = True) -> None:
    """Restore ``SGLANG_VLM_CACHE_SIZE_MB`` to its pre-``ServerArgs`` operator state."""
    current = os.environ.get(SGLANG_VLM_CACHE_MB_ENV)
    if current == prior_raw:
        return
    if prior_raw is None:
        os.environ.pop(SGLANG_VLM_CACHE_MB_ENV, None)
    else:
        os.environ[SGLANG_VLM_CACHE_MB_ENV] = prior_raw
    if log:
        logging.getLogger(__name__).info(
            "Preserved operator %s=%r for managed encoder (ignored SGLang ServerArgs override %r)",
            SGLANG_VLM_CACHE_MB_ENV,
            prior_raw,
            current,
        )


def preserve_encoder_vlm_cache_env(original, server_args, *args, **kwargs):
    """Undo SGLang's Hopper ``SGLANG_VLM_CACHE_SIZE_MB`` default on managed encoders.

    SGLang's Hopper Qwen3-VL serving override sets ``SGLANG_VLM_CACHE_SIZE_MB="0"`` when
    unset inside ``ServerArgs.resolve_once`` (or ``__post_init__`` on older releases) to
    steer monolithic prefill onto ``cuda_ipc``. That transport is inactive under
    ``--encoder-only``, yet the mutated env var would otherwise disable SMG's managed
    ``PerItemEmbeddingCache``. Deterministic RL mode (``rl_on_policy_target``) is left
    untouched.
    """
    prior_raw = os.environ.get(SGLANG_VLM_CACHE_MB_ENV)
    try:
        return original(server_args, *args, **kwargs)
    finally:
        if _should_restore_vlm_cache_env(server_args, prior_raw):
            _restore_vlm_cache_env(prior_raw)


def prepare_server_args_preserving_cache_env(prepare_fn, argv):
    """Run ``prepare_fn(argv)`` while preserving unset ``SGLANG_VLM_CACHE_SIZE_MB`` on encoders."""
    prior_raw = os.environ.get(SGLANG_VLM_CACHE_MB_ENV)
    try:
        server_args = prepare_fn(argv)
    except BaseException:
        if _is_managed_encoder_env():
            _restore_vlm_cache_env(prior_raw, log=False)
        raise
    if _should_restore_vlm_cache_env(server_args, prior_raw):
        _restore_vlm_cache_env(prior_raw)
    return server_args


def native_launch(original, server_args):
    """Intercept ``sglang.launch_server.run_server`` when ``SMG_SGLANG_EPD=1``."""
    enabled = os.environ.get(ENABLE_ENV, "0")
    if enabled in ("", "0"):
        return original(server_args)
    if enabled != "1":
        raise ValueError(f"{ENABLE_ENV} must be 0 or 1")
    from .epd_launcher import run_server

    return run_server(server_args)


def load_role_hooks():
    """Load SGLang plugins, register role-specific EPD hooks, and apply them."""
    from sglang.srt.plugins import load_plugins
    from sglang.srt.plugins.hook_registry import HookRegistry

    load_plugins()
    register()
    HookRegistry.apply_hooks()


def reuse_materialized_feature_hashes(original, encoder, mm_feature, *args, **kwargs):
    """Reuse Rust-derived per-item keys without re-hashing unpacked pixel tensors.

    Supports both sglang 0.5.23+ ``(mm_feature, preprocess_result, modality)`` and
    sglang v0.5.21 ``(mm_feature, grid_thw, modality, mm_inputs=None)`` signatures.
    """
    preprocess_or_grid = args[0] if args else kwargs.get("preprocess_result")
    keys = getattr(preprocess_or_grid, "_smg_item_keys", None)
    if keys is not None:
        grid_thw = getattr(preprocess_or_grid, "grid_thw", None)
        if grid_thw is not None and len(keys) == len(grid_thw):
            return list(keys)
    mm_inputs = args[2] if len(args) >= 3 else kwargs.get("mm_inputs")
    if isinstance(mm_inputs, dict):
        keys = mm_inputs.get("_smg_item_keys")
    else:
        keys = getattr(mm_inputs, "_smg_item_keys", None)
    grid_thw = args[0] if args else kwargs.get("grid_thw")
    if keys is not None and grid_thw is not None and len(keys) == len(grid_thw):
        return list(keys)
    return original(encoder, mm_feature, *args, **kwargs)


async def cached_direct_embedding(original, encoder, ctx, *args, **kwargs):
    """Serve per-item cached image embeddings around ``MMEncoder._compute_direct_embedding``."""
    from .epd_encoder import cached_compute_direct_embedding

    keep_on_gpu = kwargs.get("keep_on_gpu", args[0] if args else False)
    return await cached_compute_direct_embedding(original, encoder, ctx, keep_on_gpu=keep_on_gpu)


async def await_encoder_forward(original, encoder, *args, **kwargs):
    """Retain dispatch/encode owners while GPU readiness waits outside the control loop."""
    result = await original(encoder, *args, **kwargs)
    if result is None or not result.is_cuda:
        return result
    import torch

    from .epd_encoder import run_uninterruptible

    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(result.device))
    try:
        await run_uninterruptible(None, ready.synchronize)
    except RuntimeError:
        ready.synchronize()
        raise
    return result


def encoder_initialized(result, encoder, *args, **kwargs):
    """AFTER ``MMEncoder.__init__``: install the managed Rust preprocessor bridge."""
    from .epd_encoder import install_bridge
    from .epd_launcher import PROCESSOR_CONTRACT, resolve_max_context_bytes

    # Per-request artifacts are bounded by config["max_artifact_bytes"] in ManagedEncoderServer
    # and serve_native; RustPreprocessorBridge bounds the fused multi-request batch total across
    # all TP ranks (including spawned followers initialized before serve() computes per-model caps).
    install_bridge(encoder, PROCESSOR_CONTRACT, resolve_max_context_bytes())
    return None


def advertise(result, scheduler):
    """AFTER ``ready_response_for_scheduler``: verify contract and attach managed EPD capability."""
    import msgspec

    native.verify_contract(scheduler)
    managed = {
        "version": 1,
        "role": os.environ[ROLE_ENV],
        "layout": native.LAYOUT,
        "envelope": "b64",
    }
    if native.supports_compact_layout():
        managed["layouts"] = [native.LAYOUT, native.LAYOUT_COMPACT]
    return msgspec.structs.replace(result, sglang_managed=managed)


def initialized(result, scheduler, *args, **kwargs):
    """AFTER ``Scheduler.__init__``: enable managed receipts and connect P's metadata IPC push socket."""
    global _sender, _context
    from smg_grpc_servicer.sglang.zmq_plugin import _state

    if _state.sender is None:
        native.verify_contract(scheduler)
        return None
    _state.sender.managed_native_receipts = True
    if os.environ[ROLE_ENV] == "prefill":
        import zmq

        endpoint = os.environ.get(EVENTS_ENV, "")
        if not endpoint.startswith("ipc://"):
            raise ValueError("managed metadata channel must be a same-host IPC endpoint")
        _context = zmq.Context()
        _sender = _context.socket(zmq.PUSH)
        _sender.setsockopt(zmq.SNDHWM, 32)
        _sender.setsockopt(zmq.LINGER, 0)
        _sender.connect(endpoint)
    return None


def _select_b64_decoder():
    """Choose C ``binascii.a2b_base64(strict_mode=True)`` on Python 3.11+, else ``base64.b64decode``."""
    try:
        binascii.a2b_base64("", strict_mode=True)
    except TypeError:
        return lambda payload: base64.b64decode(payload, validate=True)
    return lambda payload: binascii.a2b_base64(payload, strict_mode=True)


_B64_DECODE_STRICT = _select_b64_decoder()


def _decode_envelope_bytes(raw, label):
    """Decode a bounded b64-prefixed or legacy hex protobuf payload."""
    if not isinstance(raw, str):
        raise ValueError(f"managed {label} must be str, got {type(raw).__name__}")
    if raw.startswith("b64:"):
        max_b64_len = 4 + ((native.MAX_MANIFEST_BYTES + 2) // 3) * 4
        if len(raw) > max_b64_len:
            raise ValueError(f"managed {label} exceeds byte bound")
        payload = raw[4:]
        if len(payload) % 4 != 0 or payload.endswith("==="):
            raise ValueError(f"invalid base64 managed {label}")
        try:
            decoded = _B64_DECODE_STRICT(payload)
        except ValueError as exc:
            raise ValueError(f"invalid base64 managed {label}") from exc
        if len(decoded) > native.MAX_MANIFEST_BYTES:
            raise ValueError(f"managed {label} exceeds byte bound")
        return decoded
    if len(raw) > native.MAX_MANIFEST_BYTES * 2:
        raise ValueError(f"managed {label} exceeds byte bound")
    return bytes.fromhex(raw)


def _envelope(req):
    """Extract and validate the private managed EPD control envelope and InputBinding."""
    params = req.sampling_params.custom_params or {}
    envelope = params.get(ENVELOPE)
    if envelope is None:
        raise ValueError("managed worker refuses an unregistered legacy Generate")
    if not isinstance(envelope, dict) or envelope.get("role") != os.environ[ROLE_ENV]:
        raise ValueError("managed request role mismatch")
    binding = native._proto().InputBinding.FromString(
        _decode_envelope_bytes(envelope.get("binding", ""), "binding")
    )
    return envelope, binding


def _ordinary_text(req, media_field="mm_inputs"):
    """Return True when a request carries neither a managed envelope nor multimodal/embedding inputs."""
    params = getattr(getattr(req, "sampling_params", None), "custom_params", None) or {}
    return (
        ENVELOPE not in params
        and getattr(req, media_field, object()) is None
        and not getattr(req, "need_wait_for_mm_inputs", False)
        and not getattr(req, "input_embeds", None)
    )


def prepare_request(original, scheduler, recv_req, *args, **kwargs):
    """Apply validated D metadata before the native handler; no raw-media fallback."""
    if _ordinary_text(recv_req):
        return original(scheduler, recv_req, *args, **kwargs)
    try:
        envelope, binding = _envelope(recv_req)
        if envelope["role"] == "decode" and envelope.get("manifest"):
            manifest = native._proto().PreparedDecodeInput.FromString(
                _decode_envelope_bytes(envelope["manifest"], "manifest")
            )
            if recv_req.mm_inputs is not None or recv_req.need_wait_for_mm_inputs:
                raise ValueError("managed D refuses raw media or encoder dispatch")
            recv_req.mm_inputs = native.decode_input(
                manifest,
                require_mrope=getattr(scheduler.model_config, "model_is_mrope", True),
            )
            unpadded_ids = getattr(recv_req.mm_inputs, "input_ids", None)
            if unpadded_ids is None:
                unpadded_ids = native.extract_unpadded_ids(manifest)
            if isinstance(recv_req.input_ids, array):
                recv_req.input_ids = array(recv_req.input_ids.typecode, unpadded_ids)
            else:
                recv_req.input_ids = list(unpadded_ids)
            recv_req.input_text = None
            logging.getLogger(__name__).info(
                "managed D metadata bound rid=%s room=%s images=%s",
                recv_req.rid,
                binding.bootstrap.room,
                len(manifest.images),
            )
    except Exception as error:
        logging.getLogger(__name__).warning("managed input refused rid=%s: %s", recv_req.rid, error)
        kwargs["mm_input_error"] = f"managed input refused: {error}"
    return original(scheduler, recv_req, *args, **kwargs)


def retain_receiver_owner(original, scheduler, received, *args, **kwargs):
    """Keep native pool ownership alive with the normalized P input, without copying embeddings."""
    prepared = original(scheduler, received, *args, **kwargs)
    if prepared is not None and prepared is not received:
        prepared._smg_managed_receiver_owner = received
    return prepared


def _release_receiver_owner(mm_inputs):
    """Drop retained MMReceiver pool ownership so weakref finalizers free GPU slots immediately."""
    if mm_inputs is not None and hasattr(mm_inputs, "_smg_managed_receiver_owner"):
        mm_inputs._smg_managed_receiver_owner = None


def _release_req_receiver_owner(req):
    """Release retained MMReceiver pool ownership held on a completed or aborted prefill Req."""
    _release_receiver_owner(getattr(req, "multimodal_inputs", None))


def release_mm_features_owner(result, mm_inputs, *args, **kwargs):
    """AFTER ``MultimodalInputs.release_features``: drop retained pool ownership immediately."""
    _release_receiver_owner(mm_inputs)
    return None


def release_inflight_owners(result, scheduler, *args, **kwargs):
    """Drop receiver ownership for requests returned by the prefill completion queue."""
    if result:
        for req in result:
            _release_req_receiver_owner(req)
    return None


def release_aborted_prefill_owner(result, scheduler, req, *args, **kwargs):
    """AFTER ``Scheduler._retire_aborted_prefill_result``: free GPU slot when req is retired."""
    if result:
        _release_req_receiver_owner(req)
    return None


def release_bootstrap_failure_owner(result, scheduler, req, *args, **kwargs):
    """AFTER ``Scheduler.handle_bootstrap_failure``: free GPU slot on prefill bootstrap failure."""
    _release_req_receiver_owner(req)
    return None


def _single_rank_tp(scheduler) -> bool:
    """Return True only when the scheduler is provably single-rank (TP=1, CP=1)."""
    server_args = getattr(scheduler, "server_args", None)
    tp_size = next(
        (
            v
            for v in (
                getattr(scheduler, "attn_tp_size", None),
                getattr(scheduler, "tp_size", None),
                getattr(server_args, "tp_size", None),
            )
            if v is not None
        ),
        None,
    )
    cp_size = getattr(server_args, "attn_cp_size", 1) if server_args is not None else 1
    return tp_size == 1 and cp_size == 1


def before_queue(original, scheduler, req, *args, **kwargs):
    """Export once after receiver/TP/layout preparation and before native PD bootstrap."""
    if (
        _ordinary_text(req, "multimodal_inputs")
        or req.to_finish is not None
        or getattr(req, "_smg_managed_exported", False)
    ):
        return original(scheduler, req, *args, **kwargs)
    try:
        envelope, binding = _envelope(req)
        if envelope.get("text_only"):
            return original(scheduler, req, *args, **kwargs)
        manifest = native.export_layout(
            req, binding, require_mrope=getattr(scheduler.model_config, "model_is_mrope", True)
        )
        raw = manifest.SerializeToString()
        if len(raw) > native.MAX_MANIFEST_BYTES:
            raise ValueError("managed P manifest exceeds byte limit")
    except Exception as error:
        req.set_finish_with_abort(f"managed layout refused: {error}")
        return original(scheduler, req, *args, **kwargs)
    if _sender is not None:
        import zmq

        try:
            _sender.send_multipart([req.rid.encode(), raw], flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            logging.getLogger(__name__).exception(
                "managed metadata publication failed rid=%s", req.rid
            )
            # Only abort locally at TP=1/CP=1; at TP/CP>1 let all ranks enqueue symmetrically
            # so the gateway's layout deadline aborts every rank uniformly.
            if _single_rank_tp(scheduler):
                req.set_finish_with_abort("managed metadata publication failed")
            return original(scheduler, req, *args, **kwargs)
        logging.getLogger(__name__).info(
            "managed P metadata exported before bootstrap rid=%s room=%s images=%s",
            req.rid,
            binding.bootstrap.room,
            len(manifest.images),
        )
    req._smg_managed_exported = True
    return original(scheduler, req, *args, **kwargs)
