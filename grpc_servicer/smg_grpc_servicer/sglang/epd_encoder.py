"""Native encoder batch, HTTP receiver facade, and ownership behind Rust E control."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import mmap
import os
import struct
import sys
import threading
import time
from collections import OrderedDict  # noqa: F401
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import urlsplit

import grpc

# Re-exported: callers and tests reach the item cache through this module.
from .epd_item_cache import (  # noqa: F401
    _D2H_BOUNCE_BYTES,
    _DEFAULT_ITEM_CACHE_MB,
    _SGLANG_CACHE_MB_ENV,
    ITEM_CACHE_MB_ENV,
    PerItemEmbeddingCache,
    _distinct_host_tensor_bytes,
    _encoder_item_cache_budget_bytes,
    _item_cache_budget_bytes,
    _parse_non_negative_int_env,
    _resolve_inflight_future,
    _tensor_is_pinned,
    _tensor_storage_info,
    _wake_inflight_waiters,
)

# Re-exported: callers and tests reach the staging pool through this module.
from .epd_staging_pool import (  # noqa: F401
    _DEFAULT_MOONCAKE_POOL_MB,
    _MIN_AUTO_MOONCAKE_POOL_FREE_BYTES,
    _PINNED_FAILED_SLABS,
    _PINNED_FAILED_SLABS_LOCK,
    _PINNED_UNCONFIRMED_COPY_REFS,
    _PINNED_UNCONFIRMED_COPY_REFS_LOCK,
    _STAGING_POOL_MAX_QUERY_RETRIES,
    _STAGING_POOL_POLL_INTERVAL_SECONDS,
    _STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS,
    _STAGING_POOL_WARN_INTERVAL_SECONDS,
    _UNCONFIRMED_RID_TYPES,
    MOONCAKE_POOL_MB_ENV,
    MooncakeStagingPool,
    _available_device_memory_bytes,
    _drain_device_copy,
    _get_device_module,
    _install_mooncake_staging_pool,
    _mooncake_staging_pool_bytes,
    _pin_unconfirmed_copy_refs,
    _prepare_device_sync,
    _PrestagedBatch,
    _PrestagedLeaseHolder,
    _query_device_event,
    _resolve_encoder_device,
    _rollback_staging_slot,
    _StagingSlotLease,
)
from .epd_video_inflight import (
    _get_ephemeral_video_store,
    _is_allocation_oom,
    _prefix_mm_cache_enabled,
    _register_ephemeral_video_interest,
    _retain_ephemeral_video_slices,
    _slice_video_preproc_for_forward,
)

logger = logging.getLogger(__name__)

ARTIFACT_KEY = "__smg_rust_encoder_artifact_v1"
ARTIFACT_V2_KEY = "__smg_rust_encoder_artifact_v2"
_EPD_SHM_PREFIX = "smg-epd-"
_EPD_SHM_DIR = "/dev/shm"
MAX_RECEIVER_HTTP_BODY_BYTES = 256 * 1024
_MAX_CONCURRENT_METRICS_SCRAPES = 2
MAX_ABANDONED_RIDS = 4096
ABANDONED_TTL_SECONDS = 125.0


@contextmanager
def _encoder_trace_span(rid, modality, trace_headers):
    """Join the caller's W3C trace for one native encode when OpenTelemetry is configured."""
    if not isinstance(trace_headers, dict) or not trace_headers:
        yield
        return
    span_cm = None
    try:
        from smg_grpc_servicer.trace_context import skip_request_trace

        if not skip_request_trace(trace_headers):
            from opentelemetry import propagate, trace

            provider = trace.get_tracer_provider()
            noop_types = tuple(
                cls
                for name in ("NoOpTracerProvider", "ProxyTracerProvider")
                if isinstance(cls := getattr(trace, name, None), type)
            )
            if not (noop_types and isinstance(provider, noop_types)):
                parent = propagate.extract(trace_headers)
                tracer = trace.get_tracer(__name__)
                candidate = tracer.start_as_current_span(
                    "sglang.encoder.execute",
                    context=parent,
                    kind=trace.SpanKind.SERVER,
                    attributes={"sglang.req_id": rid, "sglang.modality": modality},
                )
                candidate.__enter__()
                span_cm = candidate
    except Exception:
        logger.debug("encoder trace: skipping span setup for %s", rid, exc_info=True)
        span_cm = None
    if span_cm is None:
        yield
        return
    exc_info = (None, None, None)
    try:
        yield
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        try:
            span_cm.__exit__(*exc_info)
        except Exception:
            logger.debug("encoder trace: ignoring span close error for %s", rid, exc_info=True)
        finally:
            del exc_info, span_cm


_ROUTES = {
    "scheduler_receive_meta_data": "metadata",
    "scheduler_receive_url": "register",
    "send": "send",
}
# Every status must belong to `http.HTTPStatus` (SGLang calls `HTTPStatus(int(code))`
# and non-standard codes like 499 crash Prefill) and stay in `engine_abort_status`'s set.
_HTTP_STATUS = {
    grpc.StatusCode.INVALID_ARGUMENT: HTTPStatus.BAD_REQUEST,
    grpc.StatusCode.CANCELLED: HTTPStatus.NOT_FOUND,
    grpc.StatusCode.OUT_OF_RANGE: HTTPStatus.BAD_REQUEST,
    grpc.StatusCode.ALREADY_EXISTS: HTTPStatus.BAD_REQUEST,
    grpc.StatusCode.RESOURCE_EXHAUSTED: HTTPStatus.TOO_MANY_REQUESTS,
    grpc.StatusCode.DEADLINE_EXCEEDED: HTTPStatus.GATEWAY_TIMEOUT,
    grpc.StatusCode.NOT_FOUND: HTTPStatus.NOT_FOUND,
    grpc.StatusCode.INTERNAL: HTTPStatus.INTERNAL_SERVER_ERROR,
}


def _err(exc):
    """Format a bounded single-line error message from an exception."""
    return str(exc)[:1024] or type(exc).__name__


async def run_uninterruptible(executor, fn, *args):
    """Run blocking work on an executor, retaining ownership across repeated cancellation."""
    work = asyncio.get_running_loop().run_in_executor(executor, fn, *args)
    return await _await_owner(work)


async def _await_owner(work):
    """Observe cancellation only after the underlying owner finishes."""
    cancelled = False
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
            break
    if cancelled:
        if not work.cancelled():
            work.exception()
        raise asyncio.CancelledError
    return work.result()


def _extract_artifact(request):
    """Read the serialized Rust artifact from top-level metadata or `mm_items[0]`."""
    raw = request.get(ARTIFACT_KEY)
    if isinstance(raw, bytes) and raw:
        return raw
    mm_items = request.get("mm_items")
    if isinstance(mm_items, (list, tuple)) and mm_items and isinstance(mm_items[0], dict):
        nested = mm_items[0].get(ARTIFACT_KEY)
        if isinstance(nested, bytes) and nested:
            return nested
    return None


def _extract_artifact_v2(request):
    """Read the compact/cache-hit v2 Rust artifact from top-level metadata or `mm_items[0]`."""
    raw = request.get(ARTIFACT_V2_KEY)
    if isinstance(raw, dict):
        return raw
    mm_items = request.get("mm_items")
    if isinstance(mm_items, (list, tuple)) and mm_items and isinstance(mm_items[0], dict):
        nested = mm_items[0].get(ARTIFACT_V2_KEY)
        if isinstance(nested, dict):
            return nested
    return None


def _validate_partial_indices(hit_indices, miss_indices, item_count):
    """Validate that hit and miss index lists are strictly increasing and partition 0..item_count."""
    if (
        not isinstance(hit_indices, list)
        or not isinstance(miss_indices, list)
        or not hit_indices
        or not miss_indices
        or len(hit_indices) + len(miss_indices) != item_count
    ):
        raise ValueError("invalid managed partial_cache_hit index layout")
    seen = set()
    for seq in (hit_indices, miss_indices):
        prev = -1
        for idx in seq:
            if type(idx) is not int or idx <= prev or idx >= item_count or idx in seen:
                raise ValueError("invalid managed partial_cache_hit index layout")
            seen.add(idx)
            prev = idx


def _active_item_cache(encoder):
    """Return the active rank-0 per-item embedding cache for ``encoder``, or ``None``."""
    if getattr(encoder, "rank", 0) != 0:
        return None
    budget_bytes = _encoder_item_cache_budget_bytes(encoder)
    if budget_bytes <= 0:
        return None
    tp_size = _resolve_encoder_tp_size(encoder)
    if tp_size > 1 and _resolve_tp_cpu_sync(encoder, tp_size) is None:
        return None
    return getattr(encoder, "_smg_item_cache", None)


def _evicted_with_cache(encoder, missing_keys):
    """Combine missing key strings with any pending evictions drained from the active cache."""
    evicted = [k for k in missing_keys if isinstance(k, str)]
    cache = _active_item_cache(encoder)
    if cache is not None:
        evicted.extend(cache.drain_evictions())
    return evicted


def _get_validated_cache_entry(cache, key, *, can_pin, expected_rows):
    """Look up ``key`` in ``cache`` and validate row count without leaking an eviction pin."""
    if isinstance(cache, PerItemEmbeddingCache):
        return cache.get(key, pin=can_pin, expected_rows=expected_rows)
    val = cache.get(key, pin=True) if can_pin else cache.get(key)
    if val is None or expected_rows is None:
        return val
    try:
        shape = getattr(val, "shape", None)
        valid = bool(shape) and int(shape[0]) == expected_rows
    except BaseException:
        if can_pin:
            cache.unpin_keys((key,))
        raise
    if not valid:
        if can_pin:
            cache.unpin_keys((key,))
        logger.warning(
            "Item-cache entry %s has %s rows but the item needs %d; ignoring hit",
            key.hex()[:16] if isinstance(key, (bytes, bytearray)) else key,
            (shape[0] if shape else 0) if shape is not None else None,
            expected_rows,
        )
        return None
    return val


def _pin_cached_embeddings(encoder, item_keys_hex, *, pin_keys=None, expected_token_counts=None):
    """Pin cached host embeddings for ``item_keys_hex``, or return evicted keys on any miss."""
    cache = _active_item_cache(encoder)
    if cache is None or not item_keys_hex:
        return None, _evicted_with_cache(encoder, item_keys_hex)
    can_pin = pin_keys is not None and callable(getattr(cache, "unpin_keys", None))
    check_rows = (
        expected_token_counts
        if isinstance(expected_token_counts, list)
        and len(expected_token_counts) == len(item_keys_hex)
        else None
    )
    pinned = []
    missing = []
    acquired = []
    try:
        for idx, key_hex in enumerate(item_keys_hex):
            if not isinstance(key_hex, str):
                missing.append(key_hex)
                continue
            try:
                key_bytes = bytes.fromhex(key_hex)
            except ValueError:
                missing.append(key_hex)
                continue
            expected_rows = (
                check_rows[idx]
                if check_rows is not None and type(check_rows[idx]) is int and check_rows[idx] > 0
                else None
            )
            tensor = _get_validated_cache_entry(
                cache, key_bytes, can_pin=can_pin, expected_rows=expected_rows
            )
            if tensor is None:
                missing.append(key_hex)
            else:
                try:
                    pinned.append(tensor)
                    if can_pin:
                        acquired.append(key_bytes)
                except BaseException:
                    if can_pin:
                        cache.unpin_keys((key_bytes,))
                    raise
        if missing:
            pinned.clear()
            if acquired:
                cache.unpin_keys(acquired)
                acquired.clear()
            evicted = [k for k in missing if isinstance(k, str)]
            evicted.extend(cache.drain_evictions())
            return None, list(dict.fromkeys(evicted))
        if acquired:
            pin_keys.extend(acquired)
            acquired.clear()
        return pinned, None
    except BaseException:
        pinned.clear()
        if acquired:
            cache.unpin_keys(acquired)
        raise


def _validate_shm_path(name):
    """Validate an EPD `/dev/shm` segment name and return its full path."""
    if (
        not isinstance(name, str)
        or not name.startswith(_EPD_SHM_PREFIX)
        or "/" in name
        or "\x00" in name
        or name in (".", "..")
    ):
        raise ValueError("invalid managed encoder SHM segment name")
    return os.path.join(_EPD_SHM_DIR, name)


def _unlink_shm_best_effort(name):
    """Best-effort unlink of a validated EPD `/dev/shm` segment."""
    if not isinstance(name, str) or not name.startswith(_EPD_SHM_PREFIX):
        return
    try:
        path = _validate_shm_path(name)
        os.unlink(path)
    except (ValueError, OSError):
        pass


def _open_shm_mmap(name, nbytes):
    """Map Rust pixels with copy-on-write and leave the segment linked for retries."""
    path = _validate_shm_path(name)
    if type(nbytes) is not int or nbytes < 0:
        raise ValueError("invalid managed encoder SHM byte length")
    if nbytes == 0:
        return b""
    fd = os.open(path, os.O_RDONLY)
    try:
        if os.fstat(fd).st_size < nbytes:
            raise ValueError("managed encoder SHM segment truncated")
        return mmap.mmap(fd, nbytes, access=mmap.ACCESS_COPY)
    finally:
        os.close(fd)


def _validate_video_timestamps(raw_timestamps, grid_rows):
    """Validate per-video temporal-group timestamps against ``video_grid_thw`` rows."""
    if not isinstance(raw_timestamps, list) or len(raw_timestamps) != len(grid_rows):
        raise ValueError("invalid Rust video_timestamps layout")
    validated = []
    for clip_timestamps, row in zip(raw_timestamps, grid_rows):
        grid_t = int(row[0])
        if grid_t <= 0:
            raise ValueError("invalid Rust video_timestamps temporal length")
        if clip_timestamps is None:
            validated.append(None)
            continue
        if not isinstance(clip_timestamps, list) or len(clip_timestamps) != grid_t:
            raise ValueError("invalid Rust video_timestamps temporal length")
        normalized = []
        for ts in clip_timestamps:
            if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
                raise ValueError("invalid Rust video_timestamps value")
            normalized.append(float(ts))
        validated.append(normalized)
    return validated


def _update_hasher_video_timestamps(hasher, video_timestamps, *, present=False):
    """Mix optional per-video float64 timestamps into an item identity digest."""
    if not present and video_timestamps is None:
        return
    if video_timestamps is None:
        hasher.update(b"vts-none\0")
        return
    packed = struct.pack(f"<{len(video_timestamps)}d", *video_timestamps)
    hasher.update(b"vts\0")
    hasher.update(len(packed).to_bytes(4, "little"))
    hasher.update(packed)


def _derive_item_key_from_rust_hash(
    stable_ns,
    modality_name,
    rust_hash_hex,
    grid_row,
    second_per_grid=None,
    video_timestamps=None,
    video_timestamps_present=False,
):
    """Derive a deterministic 32-byte item key from Rust's raw-content BLAKE3 hash (<1 us)."""
    import torch

    hasher = hashlib.sha256(stable_ns)
    hasher.update(b"rust-v2\0")
    for part in (
        modality_name.encode("ascii"),
        rust_hash_hex.encode("ascii"),
        b",".join(str(int(v)).encode("ascii") for v in grid_row),
    ):
        hasher.update(len(part).to_bytes(4, "little"))
        hasher.update(part)
    if second_per_grid is not None:
        spg_bytes = memoryview(second_per_grid.contiguous().reshape(-1).view(torch.uint8).numpy())
        hasher.update(len(spg_bytes).to_bytes(4, "little"))
        hasher.update(spg_bytes)
    else:
        hasher.update(b"\x00\x00\x00\x00")
    _update_hasher_video_timestamps(hasher, video_timestamps, present=video_timestamps_present)
    return hasher.digest()


def _derive_compact_batch_keys(ns, mod, hashes, grids, spg=None, vts=None):
    """Derive 32-byte item keys for every item in one compact Rust batch."""
    n, has_ts = len(grids), vts is not None
    keys = []
    for i, (h, r) in enumerate(zip(hashes, grids)):
        s = None if spg is None else (spg[i : i + 1] if len(spg) == n else spg)
        keys.append(
            _derive_item_key_from_rust_hash(ns, mod, h, r, s, vts[i] if has_ts else None, has_ts)
        )
    return keys


_DEEPSEEK_V41_VISION_ATTRS = (
    "vision_n_layers",
    "vision_dim",
    "vision_n_heads",
    "vision_inter_dim",
    "vision_patch_size",
    "vision_rope_theta",
    "vision_downsample_ratio",
    "vision_max_n_token",
    "vision_min_pixels",
    "vision_max_wh_ratio",
)


def _import_encoder_preprocess_output():
    """Import SGLang's ``EncoderPreprocessOutput`` container for per-item encoder inputs."""
    try:
        from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput

        return EncoderPreprocessOutput
    except ImportError:
        pass
    try:
        from sglang.srt.disaggregation.encoder import preprocessor as preproc_mod

        cls = getattr(preproc_mod, "EncoderPreprocessOutput", None)
        if cls is not None:
            return cls
    except ImportError:
        pass
    raise ValueError("managed deepseek_v41 encoder requires SGLang EncoderPreprocessOutput")


def _validate_deepseek_v41_batch(pixel, grid_rows, token_counts, v41_vision=None):
    """Validate one DeepSeek-V4.1 4D patch batch against its grid rows and token counts."""
    from .config_view import v41_image_tokens, v41_patch_row_values

    if (
        pixel.ndim != 4
        or pixel.shape[1] != 3
        or pixel.shape[2] <= 0
        or pixel.shape[2] != pixel.shape[3]
    ):
        raise ValueError(f"invalid DeepSeek-V4.1 patch tensor shape {list(pixel.shape)}")
    if len(grid_rows) != len(token_counts):
        raise ValueError("DeepSeek-V4.1 token counts do not match grid items")
    if v41_vision is not None:
        patch_size, downsample_ratio = v41_vision
        row_values = math.prod(pixel.shape[1:])
        expected_row_values = v41_patch_row_values(patch_size)
        if row_values != expected_row_values:
            raise ValueError(
                f"DeepSeek-V4.1 patch row holds {row_values} values, expected {expected_row_values}"
            )
    else:
        downsample_ratio = None

    offset = 0
    total_rows = int(pixel.shape[0])
    validated = []
    for row, token_count in zip(grid_rows, token_counts):
        if len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError(f"invalid DeepSeek-V4.1 grid row: {row!r}")
        t_dim, n_vit_h, n_vit_w = row[0], row[1], row[2]
        if t_dim != 1 or n_vit_h <= 0 or n_vit_w <= 0:
            raise ValueError(f"invalid DeepSeek-V4.1 grid row: [{t_dim}, {n_vit_h}, {n_vit_w}]")
        if downsample_ratio is not None:
            expected_tokens = v41_image_tokens(n_vit_h, n_vit_w, downsample_ratio)
            if int(token_count) != expected_tokens:
                raise ValueError(
                    f"DeepSeek-V4.1 token count {int(token_count)} disagrees with grid "
                    f"{n_vit_h}x{n_vit_w} ({expected_tokens} tokens)"
                )
        patches = n_vit_h * n_vit_w
        if offset + patches > total_rows:
            raise ValueError("DeepSeek-V4.1 patch tensor truncated relative to grid_thw")
        validated.append((n_vit_h, n_vit_w, offset, offset + patches))
        offset += patches
    if offset != total_rows:
        raise ValueError(
            f"DeepSeek-V4.1 patch rows ({total_rows}) disagree with grid_thw total ({offset})"
        )
    return validated


def _build_deepseek_v41_mm_items(pixel, grid_rows, token_counts, modality, v41_vision=None):
    """Slice a batched DeepSeek-V4.1 4D patch tensor into per-image ``MultimodalDataItem``s."""
    from .prepared_input import _import_mm_item_types

    validated = _validate_deepseek_v41_batch(pixel, grid_rows, token_counts, v41_vision)
    MultimodalDataItem, _ = _import_mm_item_types()
    return [
        MultimodalDataItem(
            modality=modality,
            feature=pixel[start:end],
            model_specific_data={"n_vit_h": n_vit_h, "n_vit_w": n_vit_w},
        )
        for n_vit_h, n_vit_w, start, end in validated
    ]


def _normalize_feature_output(output, expected_token_counts=None):
    """Normalize a 2D tensor or sequence of per-item tensors into one 2D tensor."""
    import torch

    tensor_cls = getattr(torch, "Tensor", None)

    def _to_2d(value):
        if tensor_cls is not None and not isinstance(value, tensor_cls):
            raise ValueError("encoder get_feature_fn must return non-scalar tensors")
        shape = getattr(value, "shape", None)
        if shape is None or len(shape) == 0:
            raise ValueError("encoder get_feature_fn must return non-scalar tensors")
        if len(shape) != 2:
            return value.reshape(-1, shape[-1])
        return value

    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError("encoder get_feature_fn returned an empty embedding sequence")
        normalized = [_to_2d(elem) for elem in output]
        if expected_token_counts is not None:
            if len(normalized) != len(expected_token_counts):
                raise ValueError(
                    "encoder get_feature_fn returned "
                    f"{len(normalized)} tensors for {len(expected_token_counts)} items"
                )
            for idx, (elem, expected) in enumerate(zip(normalized, expected_token_counts)):
                if elem.shape[0] != expected:
                    raise ValueError(
                        f"encoder get_feature_fn item {idx} returned {elem.shape[0]} rows, "
                        f"expected {expected}"
                    )
        return normalized[0] if len(normalized) == 1 else torch.cat(normalized, dim=0)
    return _to_2d(output)


def _build_stable_identity_namespace(encoder, processor_contract):
    """Build a host-, path-, and rank-independent 32-byte namespace for EPD item identities."""
    model_config = getattr(encoder, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    revision = getattr(model_config, "revision", None) or getattr(
        getattr(encoder, "server_args", None), "revision", None
    )
    model_type = getattr(encoder, "model_type", None) or getattr(hf_config, "model_type", None)
    emb_dtype = getattr(encoder, "_embedding_dtype", None) or getattr(model_config, "dtype", None)
    vision_cfg = getattr(hf_config, "vision_config", None)
    if vision_cfg is not None:
        if hasattr(vision_cfg, "to_dict"):
            vision_cfg = vision_cfg.to_dict()
        elif isinstance(vision_cfg, dict):
            vision_cfg = dict(vision_cfg)
        else:
            vision_cfg = {k: v for k, v in vars(vision_cfg).items() if not k.startswith("_")}
        vision_cfg.pop("_name_or_path", None)
        vision_cfg.pop("model_path", None)
    elif model_type == "deepseek_v41" and hf_config is not None:
        flattened = {
            attr: getattr(hf_config, attr)
            for attr in _DEEPSEEK_V41_VISION_ATTRS
            if hasattr(hf_config, attr)
        }
        if flattened:
            vision_cfg = flattened
    payload = json.dumps(
        {
            "v": "smg-epd-item-id-v1",
            "processor_contract": processor_contract,
            "revision": revision,
            "model_type": model_type,
            "embedding_dtype": str(emb_dtype) if emb_dtype is not None else None,
            "vision_config": vision_cfg,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _hash_materialized_item(
    stable_ns,
    modality_name,
    pixel_slice,
    grid_row,
    second_per_grid=None,
    video_timestamps=None,
    video_timestamps_present=False,
):
    """Compute a deterministic 32-byte content digest from preprocessed item features."""
    import torch

    flat = pixel_slice.contiguous().reshape(-1)
    hasher = hashlib.sha256(stable_ns)
    for part in (
        modality_name.encode("ascii"),
        str(pixel_slice.dtype).encode("ascii"),
        b",".join(str(int(v)).encode("ascii") for v in grid_row)
        + b";"
        + str(tuple(flat.shape)).encode("ascii"),
    ):
        hasher.update(len(part).to_bytes(4, "little"))
        hasher.update(part)
    if second_per_grid is not None:
        spg_bytes = memoryview(second_per_grid.contiguous().reshape(-1).view(torch.uint8).numpy())
        hasher.update(len(spg_bytes).to_bytes(4, "little"))
        hasher.update(spg_bytes)
    else:
        hasher.update(b"\x00\x00\x00\x00")
    _update_hasher_video_timestamps(hasher, video_timestamps, present=video_timestamps_present)
    hasher.update(memoryview(flat.view(torch.uint8).numpy()))
    return hasher.digest()


def _hash_batch_items(
    stable_ns,
    modality,
    pixel,
    grid_rows,
    get_num_patches,
    spg_tensor=None,
    video_timestamps=None,
):
    """Hash every item slice in a materialized batch; return None if shapes mismatch."""
    if pixel.ndim == 0:
        return None
    total_patches = int(pixel.shape[0])
    offset = 0
    keys = []
    vts_present = video_timestamps is not None
    for row_idx, row in enumerate(grid_rows):
        patches = int(get_num_patches(row, modality))
        if patches <= 0 or offset + patches > total_patches:
            return None
        item_spg = None
        if spg_tensor is not None:
            item_spg = (
                spg_tensor[row_idx : row_idx + 1]
                if len(spg_tensor) == len(grid_rows)
                else spg_tensor
            )
        item_ts = video_timestamps[row_idx] if vts_present else None
        keys.append(
            _hash_materialized_item(
                stable_ns,
                modality.name,
                pixel[offset : offset + patches],
                row,
                item_spg,
                item_ts,
                vts_present,
            )
        )
        offset += patches
    return keys if offset == total_patches else None


class RustPreprocessorBridge:
    """Use artifacts distributed by the native TP request IPC; never read media on a rank."""

    def __init__(
        self,
        original,
        max_artifact_bytes,
        *,
        stable_identity_ns=None,
        identity_sink=None,
        pinned_embeddings_source=None,
        rank=0,
        tp_size=1,
        item_cache_enabled=None,
        model_type=None,
        v41_vision=None,
        v41_output_cls=None,
    ):
        """Wrap SGLang's encoder preprocessor to consume immutable Rust-produced artifacts."""
        self.original = original
        self.max_artifact_bytes = max_artifact_bytes
        self.stable_identity_ns = (
            stable_identity_ns
            if stable_identity_ns is not None
            else hashlib.sha256(b"smg-epd-item-id-v1:default").digest()
        )
        self.identity_sink = identity_sink
        self.pinned_embeddings_source = pinned_embeddings_source
        self.rank = int(rank)
        self.tp_size = max(1, int(tp_size))
        self.model_type = model_type
        self.v41_vision = v41_vision
        self._v41_output_cls = (
            v41_output_cls
            if v41_output_cls is not None or model_type != "deepseek_v41"
            else _import_encoder_preprocess_output()
        )
        self._item_cache_enabled = (
            bool(item_cache_enabled)
            if item_cache_enabled is not None
            else (self.rank == 0 and self.tp_size == 1 and _item_cache_budget_bytes() > 0)
        )

    def _resolve_pinned_hits(self, art_v2, req_id, expected_count, kind):
        """Return ``(pinned_list, rank0_error)`` on rank 0, or ``(None, None)`` on followers."""
        if self.rank != 0:
            return None, None
        req_pinned = art_v2.get("pinned_embeddings")
        if (
            req_pinned is None
            and isinstance(req_id, str)
            and req_id
            and self.pinned_embeddings_source is not None
        ):
            req_pinned = self.pinned_embeddings_source.get(req_id)
        if not isinstance(req_pinned, list) or len(req_pinned) != expected_count:
            err = f"invalid managed {kind} artifact layout"
            if self.tp_size == 1:
                raise ValueError(err)
            return None, err
        return req_pinned, None

    def supports_modality(self, modality):
        """Return True only for modalities supported by managed EPD for the served model."""
        if self.model_type == "deepseek_v41":
            return modality.name == "IMAGE"
        return modality.name in ("IMAGE", "VIDEO")

    def get_num_patches(self, grid, modality):
        """Delegate patch-count calculation to the native preprocessor for supported modalities."""
        if not self.supports_modality(modality):
            if self.model_type == "deepseek_v41" and modality.name == "VIDEO":
                raise ValueError("managed DeepSeek-V4.1 encoder supports image modality only")
            raise ValueError("managed encoder supports image and video artifacts only")
        return self.original.get_num_patches(grid, modality)

    async def process_batch_mm_items(self, requests, modality):
        """Materialize a fused batch of Rust artifacts on the preprocessor executor."""
        return await run_uninterruptible(
            self.original.preproc_executor, self._materialize_batch, requests, modality
        )

    def _batch_token_counts_from_lengths(self, lengths, grid, modality, is_video):
        """Derive per-item embedding token counts from Rust placeholder lengths and grid rows."""
        if not is_video:
            if len(lengths) != len(grid):
                raise ValueError("Rust token counts do not match grid items")
            return [int(length) for length in lengths]
        if len(lengths) == len(grid):
            return [int(length) for length in lengths]
        if len(grid) == 1 and lengths:
            return [sum(int(length) for length in lengths)]
        counts = [self.original.get_num_tokens(row, modality) for row in grid]
        if sum(counts) != sum(int(length) for length in lengths):
            raise ValueError("Rust token counts do not match grid items")
        return counts

    def _batch_token_counts(self, batch, grid, modality, is_video):
        """Extract per-item token counts from a legacy protobuf multimodal batch."""
        return self._batch_token_counts_from_lengths(
            [p.length for p in batch.mm_placeholders], grid, modality, is_video
        )

    def _materialize_batch(self, requests, modality):
        """Merge Rust artifacts in native batch order without CPU decoding or normalization."""
        import torch
        from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessResult

        if not self.supports_modality(modality):
            if self.model_type == "deepseek_v41" and modality.name == "VIDEO":
                raise ValueError("managed DeepSeek-V4.1 encoder supports image modality only")
            raise ValueError("managed encoder refuses non-image/video preprocessing")
        is_video = modality.name == "VIDEO"
        feature_key = "pixel_values_videos" if is_video else "pixel_values"
        grid_key = "video_grid_thw" if is_video else "image_grid_thw"
        get_patches = (
            self.original.get_num_patches
            if self.original is not None
            else (lambda row, _mod: int(row[0]) * int(row[1]) * int(row[2]))
        )
        need_legacy_keys = self.identity_sink is not None or self._item_cache_enabled
        is_deepseek_v41 = self.model_type == "deepseek_v41"
        pixels, grids, counts, items_per_req, second_per_grids, all_keys = [], [], [], [], [], []
        video_timestamps_all = []
        v41_items = []
        v41_grid_rows = []
        v41_token_counts = []
        pinned_embs = []
        pixel_item_indices = []
        batch_rids = []
        has_cache_hit = False
        rank0_cache_error = None
        has_second_per_grid = None
        has_video_timestamps = None
        all_keys_valid = True
        total_item_offset = 0
        sg = None

        for request in requests:
            if isinstance(request, dict):
                batch_req_id = request.get("req_id")
                if isinstance(batch_req_id, str) and batch_req_id:
                    batch_rids.append(batch_req_id)
            art_v2 = _extract_artifact_v2(request)
            if art_v2 is not None:
                kind = art_v2.get("kind")
                if kind == "cache_hit":
                    if is_video:
                        raise ValueError("cache_hit artifact is supported for images only")
                    item_keys_hex = art_v2.get("item_keys") or []
                    grid_rows = art_v2.get("grid_thw") or []
                    token_counts = art_v2.get("token_counts") or []
                    item_count = len(grid_rows)
                    if (
                        item_count != len(request["mm_items"])
                        or len(item_keys_hex) != item_count
                        or len(token_counts) != item_count
                    ):
                        raise ValueError("invalid managed cache_hit artifact layout")
                    req_id = request.get("req_id")
                    req_pinned, pinned_err = self._resolve_pinned_hits(
                        art_v2, req_id, item_count, "cache_hit"
                    )
                    if pinned_err is not None and rank0_cache_error is None:
                        rank0_cache_error = pinned_err
                    grid = torch.tensor(grid_rows, dtype=torch.int64)
                    if grid.ndim != 2 or grid.shape[1] != 3:
                        raise ValueError("invalid Rust media grid")
                    req_keys = [bytes.fromhex(k) for k in item_keys_hex]
                    grids.append(grid)
                    counts.extend(int(c) for c in token_counts)
                    if req_pinned is not None:
                        pinned_embs.extend(req_pinned)
                    elif self.rank == 0:
                        pinned_embs.extend([None] * item_count)
                    items_per_req.append(item_count)
                    if isinstance(req_id, str) and req_id and self.identity_sink is not None:
                        self.identity_sink[req_id] = list(item_keys_hex)
                    all_keys.extend(req_keys)
                    has_cache_hit = True
                    total_item_offset += item_count
                    continue

                if kind not in ("compact", "partial_cache_hit"):
                    raise ValueError(f"unsupported managed artifact_v2 kind: {kind!r}")

                is_partial_hit = kind == "partial_cache_hit"
                expected_items = len(request["mm_items"])
                hit_indices = None
                miss_indices = None
                hit_grid_rows = None
                hit_token_counts = None
                hit_pinned = None
                hit_keys = None
                if is_partial_hit:
                    if is_video:
                        raise ValueError("partial_cache_hit artifact is supported for images only")
                    hit_indices = art_v2.get("hit_indices")
                    miss_indices = art_v2.get("miss_indices")
                    _validate_partial_indices(hit_indices, miss_indices, expected_items)
                    hit_keys_hex = art_v2.get("item_keys") or []
                    hit_grid_rows = art_v2.get("grid_thw") or []
                    hit_token_counts = art_v2.get("token_counts") or []
                    hit_count = len(hit_indices)
                    if (
                        len(hit_keys_hex) != hit_count
                        or len(hit_grid_rows) != hit_count
                        or len(hit_token_counts) != hit_count
                        or any(not isinstance(k, str) for k in hit_keys_hex)
                        or any(type(c) is not int or c <= 0 for c in hit_token_counts)
                        or any(
                            not isinstance(row, (list, tuple)) or len(row) != 3
                            for row in hit_grid_rows
                        )
                    ):
                        raise ValueError("invalid managed partial_cache_hit artifact layout")
                    hit_pinned, pinned_err = self._resolve_pinned_hits(
                        art_v2, request.get("req_id"), hit_count, "partial_cache_hit"
                    )
                    if pinned_err is not None and rank0_cache_error is None:
                        rank0_cache_error = pinned_err
                    hit_grid = torch.tensor(hit_grid_rows, dtype=torch.int64)
                    if hit_grid.ndim != 2 or hit_grid.shape[1] != 3:
                        raise ValueError("invalid Rust media grid")
                    hit_keys = [bytes.fromhex(k) for k in hit_keys_hex]
                    expected_compact_items = len(miss_indices)
                else:
                    expected_compact_items = expected_items

                batches = art_v2.get("batches") or []
                if not batches:
                    raise ValueError("managed compact artifact has no batches")
                shm_name = art_v2.get("shm_name")
                if shm_name is not None:
                    shm_nbytes = art_v2.get("shm_nbytes", 0)
                    if shm_nbytes > self.max_artifact_bytes:
                        raise ValueError("managed native request exceeds artifact budget")
                    source_buf = _open_shm_mmap(shm_name, shm_nbytes)
                    copy_pixels = False
                else:
                    source_buf = art_v2.get("inline_pixels", b"")
                    if not isinstance(source_buf, (bytes, bytearray, memoryview)):
                        raise ValueError("managed compact artifact missing inline pixel bytes")
                    if len(source_buf) > self.max_artifact_bytes:
                        raise ValueError("managed native request exceeds artifact budget")
                    copy_pixels = True

                item_count = 0
                req_counts = []
                req_grid_rows = []
                req_grids = []
                req_keys = []
                req_keys_valid = True
                for batch in batches:
                    pixel = _tensor_from_buffer(
                        source_buf,
                        batch["pixel_dtype"],
                        batch["pixel_shape"],
                        offset=batch["pixel_offset"],
                        nbytes=batch["pixel_nbytes"],
                        copy=copy_pixels,
                    )
                    grid_rows = batch["grid_thw"]
                    grid = torch.tensor(grid_rows, dtype=torch.int64)
                    if grid.dtype != torch.int64 or grid.ndim != 2 or grid.shape[1] != 3:
                        raise ValueError("invalid Rust media grid")
                    spg_tensor = None
                    batch_video_timestamps = None
                    raw_video_timestamps = batch.get("video_timestamps")
                    if is_video:
                        batch_spg = batch.get("second_per_grid_ts")
                        batch_has_spg = batch_spg is not None
                        batch_has_vts = raw_video_timestamps is not None
                        if batch_has_spg and batch_has_vts:
                            raise ValueError("conflicting Rust video timing metadata")
                        if has_second_per_grid is None:
                            has_second_per_grid = batch_has_spg
                        elif batch_has_spg != has_second_per_grid:
                            raise ValueError("inconsistent Rust video timing metadata")
                        if has_video_timestamps is None:
                            has_video_timestamps = batch_has_vts
                        elif batch_has_vts != has_video_timestamps:
                            raise ValueError("inconsistent Rust video timing metadata")
                        if batch_has_spg:
                            spg_shape = batch.get("second_per_grid_shape") or [len(batch_spg)]
                            spg_tensor = torch.tensor(batch_spg, dtype=torch.float32).reshape(
                                spg_shape
                            )
                            second_per_grids.append(spg_tensor)
                        if batch_has_vts:
                            batch_video_timestamps = _validate_video_timestamps(
                                raw_video_timestamps, grid_rows
                            )
                            video_timestamps_all.extend(batch_video_timestamps)
                    elif raw_video_timestamps is not None:
                        raise ValueError("video_timestamps metadata is supported for videos only")
                    batch_counts = self._batch_token_counts_from_lengths(
                        batch["placeholder_lengths"], grid, modality, is_video
                    )
                    req_counts.extend(batch_counts)
                    if is_deepseek_v41:
                        _validate_deepseek_v41_batch(
                            pixel, grid_rows, batch_counts, self.v41_vision
                        )
                        v41_grid_rows.extend(grid_rows)
                        v41_token_counts.extend(batch_counts)
                    item_hashes = batch.get("item_hashes") or []
                    if req_keys_valid and len(item_hashes) == len(grid_rows):
                        req_keys.extend(
                            _derive_compact_batch_keys(
                                self.stable_identity_ns,
                                modality.name,
                                item_hashes,
                                grid_rows,
                                spg_tensor,
                                batch_video_timestamps,
                            )
                        )
                    elif req_keys_valid and need_legacy_keys:
                        batch_keys = _hash_batch_items(
                            self.stable_identity_ns,
                            modality,
                            pixel,
                            grid_rows,
                            get_patches,
                            spg_tensor,
                            batch_video_timestamps,
                        )
                        if batch_keys is None:
                            req_keys_valid = False
                        else:
                            req_keys.extend(batch_keys)
                    else:
                        req_keys_valid = False
                    pixels.append(pixel)
                    req_grids.append(grid)
                    if is_partial_hit:
                        req_grid_rows.extend(grid_rows)
                    item_count += len(grid)
                if item_count != expected_compact_items:
                    raise ValueError("Rust artifact lost a media occurrence")
                if is_partial_hit:
                    full_grid_rows = [None] * expected_items
                    full_counts = [0] * expected_items
                    full_pinned = [None] * expected_items if hit_pinned is not None else None
                    full_keys = (
                        [None] * expected_items
                        if (req_keys_valid and len(req_keys) == item_count)
                        else None
                    )
                    for pos, orig_idx in enumerate(hit_indices):
                        full_grid_rows[orig_idx] = hit_grid_rows[pos]
                        full_counts[orig_idx] = int(hit_token_counts[pos])
                        if full_pinned is not None:
                            full_pinned[orig_idx] = hit_pinned[pos]
                        if full_keys is not None:
                            full_keys[orig_idx] = hit_keys[pos]
                    for pos, orig_idx in enumerate(miss_indices):
                        full_grid_rows[orig_idx] = req_grid_rows[pos]
                        full_counts[orig_idx] = req_counts[pos]
                        if full_keys is not None:
                            full_keys[orig_idx] = req_keys[pos]
                    grids.append(torch.tensor(full_grid_rows, dtype=torch.int64))
                    counts.extend(full_counts)
                    if full_pinned is not None:
                        pinned_embs.extend(full_pinned)
                    elif self.rank == 0:
                        pinned_embs.extend([None] * expected_items)
                    pixel_item_indices.extend(total_item_offset + idx for idx in miss_indices)
                    items_per_req.append(expected_items)
                    has_cache_hit = True
                    total_item_offset += expected_items
                    if full_keys is not None:
                        req_id = request.get("req_id")
                        if isinstance(req_id, str) and req_id and self.identity_sink is not None:
                            self.identity_sink[req_id] = [key.hex() for key in full_keys]
                        all_keys.extend(full_keys)
                    else:
                        all_keys_valid = False
                else:
                    grids.extend(req_grids)
                    counts.extend(req_counts)
                    items_per_req.append(item_count)
                    if self.rank == 0:
                        pinned_embs.extend([None] * item_count)
                    pixel_item_indices.extend(
                        range(total_item_offset, total_item_offset + item_count)
                    )
                    total_item_offset += item_count
                    if req_keys_valid and len(req_keys) == item_count:
                        req_id = request.get("req_id")
                        if isinstance(req_id, str) and req_id and self.identity_sink is not None:
                            self.identity_sink[req_id] = [key.hex() for key in req_keys]
                        all_keys.extend(req_keys)
                    else:
                        all_keys_valid = False
                continue

            # Legacy protobuf artifact path (retained for backward compatibility and unit tests).
            if sg is None:
                from smg_grpc_proto.generated import sglang_scheduler_pb2 as sg

            raw = _extract_artifact(request)
            if not isinstance(raw, bytes) or not raw:
                raise ValueError("managed encoder is missing its immutable Rust artifact")
            if len(raw) > self.max_artifact_bytes:
                raise ValueError("managed native request exceeds artifact budget")
            artifact = sg.GenerateRequest.FromString(raw)
            if not artifact.HasField("mm_inputs"):
                raise ValueError("managed Rust artifact has no pixels")
            item_count = 0
            req_keys = []
            req_keys_valid = need_legacy_keys
            legacy_batches = [artifact.mm_inputs, *artifact.extra_mm_inputs]
            copy_single_legacy = len(requests) == 1 and len(legacy_batches) == 1
            for batch in legacy_batches:
                if grid_key not in batch.model_specific_tensors:
                    raise ValueError("unsupported Rust artifact model fields")
                pixel = _tensor(batch.pixel_values, copy=copy_single_legacy)
                grid = _tensor(batch.model_specific_tensors[grid_key])
                if grid.dtype != torch.int64 or grid.ndim != 2 or grid.shape[1] != 3:
                    raise ValueError("invalid Rust media grid")
                spg_tensor = None
                if is_video:
                    batch_has_spg = "video_second_per_grid" in batch.model_specific_tensors
                    if has_second_per_grid is None:
                        has_second_per_grid = batch_has_spg
                    elif batch_has_spg != has_second_per_grid:
                        raise ValueError("inconsistent Rust video timing metadata")
                    if has_video_timestamps is None:
                        has_video_timestamps = False
                    elif has_video_timestamps:
                        raise ValueError("inconsistent Rust video timing metadata")
                    if batch_has_spg:
                        spg_tensor = _tensor(batch.model_specific_tensors["video_second_per_grid"])
                        second_per_grids.append(spg_tensor)
                batch_counts = self._batch_token_counts(batch, grid, modality, is_video)
                counts.extend(batch_counts)
                if is_deepseek_v41:
                    grid_list = grid.tolist()
                    _validate_deepseek_v41_batch(pixel, grid_list, batch_counts, self.v41_vision)
                    v41_grid_rows.extend(grid_list)
                    v41_token_counts.extend(batch_counts)
                if req_keys_valid:
                    batch_keys = _hash_batch_items(
                        self.stable_identity_ns,
                        modality,
                        pixel,
                        grid.tolist(),
                        get_patches,
                        spg_tensor,
                    )
                    if batch_keys is None:
                        req_keys_valid = False
                    else:
                        req_keys.extend(batch_keys)
                pixels.append(pixel)
                grids.append(grid)
                item_count += len(grid)
            if item_count != len(request["mm_items"]):
                raise ValueError("Rust artifact lost a media occurrence")
            items_per_req.append(item_count)
            if self.rank == 0:
                pinned_embs.extend([None] * item_count)
            pixel_item_indices.extend(range(total_item_offset, total_item_offset + item_count))
            total_item_offset += item_count
            if req_keys_valid and len(req_keys) == item_count:
                req_id = request.get("req_id")
                if isinstance(req_id, str) and req_id and self.identity_sink is not None:
                    self.identity_sink[req_id] = [key.hex() for key in req_keys]
                all_keys.extend(req_keys)
            else:
                all_keys_valid = False

        grid = grids[0] if len(grids) == 1 else torch.cat(grids, dim=0)
        has_pixels = bool(pixels)
        if has_pixels:
            pixel_tensor = pixels[0] if len(pixels) == 1 else torch.cat(pixels, dim=0)
            pixels.clear()
            if is_deepseek_v41 and v41_grid_rows:
                v41_items = _build_deepseek_v41_mm_items(
                    pixel_tensor, v41_grid_rows, v41_token_counts, modality, self.v41_vision
                )
        else:
            pixel_tensor = torch.empty((0,), dtype=torch.bfloat16)
        mm_inputs = {feature_key: pixel_tensor, grid_key: grid}
        if second_per_grids:
            mm_inputs["second_per_grid_ts"] = (
                second_per_grids[0]
                if len(second_per_grids) == 1
                else torch.cat(second_per_grids, dim=0)
            )
        if video_timestamps_all:
            mm_inputs["video_timestamps"] = video_timestamps_all
        if v41_items and not has_cache_hit:
            mm_inputs = self._v41_output_cls(mm_inputs, mm_items=v41_items)
        result = EncoderPreprocessResult(mm_inputs=mm_inputs, grid_thw=grid, token_counts=counts)
        if batch_rids:
            result._smg_batch_rids = tuple(batch_rids)
        if all_keys_valid and len(all_keys) == len(counts):
            result._smg_item_keys = all_keys
        if has_cache_hit:
            if self.rank == 0:
                if rank0_cache_error is None and (
                    not all_keys_valid or len(all_keys) != len(counts)
                ):
                    err = "cannot fuse cache-hit requests with items lacking valid keys"
                    if self.tp_size == 1:
                        raise ValueError(err)
                    rank0_cache_error = err
                if rank0_cache_error is not None:
                    result._smg_rank0_cache_error = rank0_cache_error
                else:
                    result._smg_pinned_embeddings = pinned_embs
            result._smg_has_cache_hit = True
            if has_pixels:
                result._smg_pixel_item_indices = pixel_item_indices
                if v41_items:
                    result._smg_pixel_mm_items = v41_items
                    result._smg_v41_output_cls = self._v41_output_cls
        return result, items_per_req


def native_host_cache_bytes(encoder):
    """Report per-rank native CPU cache capacities to the launcher."""
    prefix = 0
    if getattr(encoder, "transfer_backend", None) == "zmq_to_scheduler" and getattr(
        getattr(encoder, "server_args", None), "enable_prefix_mm_cache", False
    ):
        prefix = encoder.mm_cache.max_size
    global_cache = getattr(encoder, "mm_global_cache", None)
    pinned = getattr(global_cache, "total_pool_size_bytes", 0)
    return (prefix + pinned) * _resolve_encoder_tp_size(encoder)


def _compute_image_item_keys(encoder, ctx):
    """Compute per-item content keys from preprocessed pixel_values and grid_thw."""
    mm_inputs = ctx.preprocess_result.mm_inputs
    if getattr(mm_inputs, "mm_items", None) is not None:
        return None
    if not isinstance(mm_inputs, dict) or set(mm_inputs.keys()) != {
        "pixel_values",
        "image_grid_thw",
    }:
        return None
    pixel_values, grid_thw = mm_inputs["pixel_values"], mm_inputs["image_grid_thw"]
    if pixel_values is None or grid_thw is None:
        return None
    grid_rows = grid_thw.tolist() if hasattr(grid_thw, "tolist") else list(grid_thw)
    if len(grid_rows) != ctx.num_items:
        return None
    pixel_cpu = pixel_values.detach()
    if pixel_cpu.device.type != "cpu":
        pixel_cpu = pixel_cpu.cpu()
    ns = hashlib.sha256(
        (getattr(encoder, "cache_namespace", "") or "").encode("utf-8", errors="replace")
    ).digest()
    return _hash_batch_items(
        ns, ctx.modality, pixel_cpu.contiguous(), grid_rows, encoder.preprocessor.get_num_patches
    )


def _record_item_cache_metrics(ctx, cache, hit_count, hit_tokens, total_tokens, evictions=0):
    """Report per-item embedding cache hits, tokens, evictions, and size to SGLang metrics."""
    srv_mod = sys.modules.get("sglang.srt.disaggregation.encoder.server")
    metrics_collector = getattr(srv_mod, "encoder_metrics_collector", None) if srv_mod else None
    if metrics_collector is None or ctx.is_health_check:
        return
    if hasattr(metrics_collector, "record_cache_tokens"):
        metrics_collector.record_cache_tokens(hit_tokens, total_tokens, modality="image")
    if hasattr(metrics_collector, "record_cache_files"):
        metrics_collector.record_cache_files(hit_count, ctx.num_items, modality="image")
    if cache is not None and callable(getattr(cache, "drain_async_evictions", None)):
        evictions += cache.drain_async_evictions()
    if evictions > 0 and hasattr(metrics_collector, "inc_cache_evictions"):
        metrics_collector.inc_cache_evictions(modality="image", count=evictions)
    if cache is not None and hasattr(metrics_collector, "set_cache_state"):
        metrics_collector.set_cache_state(cache.current_bytes, len(cache))


def _resolve_encoder_tp_size(encoder) -> int:
    """Resolve the encoder's tensor-parallel size across SGLang runtime versions.

    SGLang v0.5.21 ``MMEncoder`` stores ``server_args`` (not ``self.tp_size``), so
    ``getattr(encoder, "tp_size", 1)`` always returns ``1`` even under ``--tp-size >= 2``.
    Check the cached ``_smg_tp_size`` first, then ``encoder.tp_size``, then
    ``encoder.server_args.tp_size``, falling back to ``1`` only when none is set.
    """
    server_args = getattr(encoder, "server_args", None)
    for candidate in (
        getattr(encoder, "_smg_tp_size", None),
        getattr(encoder, "tp_size", None),
        getattr(server_args, "tp_size", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 1:
            return candidate
    return 1


async def _sync_and_confirm(event, device_sync, confirmed_box=None, attempted_box=None):
    """Await device sync off-loop, updating ``confirmed_box[0]`` on completion even when re-raising."""
    event_sync = getattr(event, "synchronize", None) if event is not None else None
    sync_fn = (
        event_sync if callable(event_sync) else (device_sync if callable(device_sync) else None)
    )
    if sync_fn is None:
        return False, False
    ran, done = [False], [False]

    def _run():
        ran[0] = True
        if attempted_box is not None:
            attempted_box[0] = True
        sync_fn()
        done[0] = True
        if confirmed_box is not None:
            confirmed_box[0] = True

    try:
        await run_uninterruptible(None, _run)
    except asyncio.CancelledError:
        return done[0], True
    except RuntimeError:
        if not ran[0]:
            _run()
        raise
    return done[0], False


async def _assemble_embedding_slices(
    slices,
    target_device,
    *,
    staging_pool=None,
    req_id=None,
    items_per_req=None,
    owner=None,
    keepalive=None,
    encoder=None,
    batch_rids=(),
):
    """Assemble ``[t_i, ...]`` slices into one buffer or per-request Mooncake staging slots."""
    import torch

    first = slices[0]
    tail_shape, dtype = first.shape[1:], first.dtype
    row_bytes = math.prod(tail_shape) * int(first.element_size())
    event = stream = device_sync = None
    if target_device.type != "cpu":
        event, stream, device_sync = _prepare_device_sync(target_device)
    has_fence = target_device.type == "cpu" or event is not None or device_sync is not None
    pool_ok = (
        staging_pool is not None
        and staging_pool.device == target_device
        and has_fence
        and hasattr(owner, "__dict__")
    )
    groups = []
    if (
        pool_ok
        and items_per_req
        and len(items_per_req) > 1
        and len(batch_rids) == len(items_per_req)
    ):
        pos = 0
        for rid, count in zip(batch_rids, items_per_req):
            req_slices = slices[pos : pos + count]
            req_tokens = sum(int(t.shape[0]) for t in req_slices)
            if req_tokens * row_bytes <= 0:
                groups.clear()
                break
            groups.append((rid, req_slices, (req_tokens, *tail_shape), req_tokens * row_bytes))
            pos += count
    fused_prestage = bool(groups)
    if not fused_prestage:
        total_tokens = sum(int(t.shape[0]) for t in slices)
        total_nbytes = total_tokens * row_bytes
        single_ok = (
            pool_ok
            and (items_per_req is None or len(items_per_req) == 1)
            and total_nbytes > 0
            and isinstance(req_id, str)
            and bool(req_id)
        )
        groups = [
            (req_id if single_ok else None, slices, (total_tokens, *tail_shape), total_nbytes)
        ]

    allocs, outs, leases, retained = [], [], [], []
    alloc = lease = None
    copy_started = event_recorded = has_async_h2d = has_async_d2d = False
    confirmed_box, attempted_box = [target_device.type == "cpu"], [False]
    try:
        for rid, _, shape, nbytes in groups:
            alloc = staging_pool.try_alloc(nbytes) if rid is not None else None
            allocs.append(alloc)
            cur, alloc = alloc, None
            outs.append(
                cur[0].view(dtype).reshape(shape)
                if cur is not None
                else torch.empty(shape, dtype=dtype, device=target_device)
            )
        copy_started = True
        with torch.no_grad():
            for out, (_, req_slices, _, _) in zip(outs, groups):
                offset, single = 0, len(req_slices) == 1
                for t in req_slices:
                    rows = int(t.shape[0])
                    src = t if t.is_contiguous() else t.contiguous()
                    is_same = src.device == target_device
                    nb = (
                        target_device.type != "cpu"
                        and has_fence
                        and (is_same or (src.device.type == "cpu" and _tensor_is_pinned(src)))
                    )
                    if nb:
                        if src is not t:
                            retained.append(src)
                        has_async_d2d |= is_same
                        has_async_h2d |= not is_same
                    (out if single else out[offset : offset + rows]).copy_(src, non_blocking=nb)
                    offset += rows
        any_pool, any_fallback = any(allocs), any(a is None for a in allocs)
        # Wait off-loop after async H2D (so pinned slices stay alive through DMA),
        # fused fallback copies (skipping SGLang's full-device sync), non-CUDA async D2D
        # (including fused pooled slots since epd_plugin only awaits CUDA), and un-fenced slots.
        need_wait = target_device.type != "cpu" and (
            has_async_h2d
            or (any_fallback and fused_prestage)
            or (has_async_d2d and target_device.type != "cuda" and (any_fallback or fused_prestage))
            or (any_pool and event is None and device_sync is not None)
        )
        if event is not None and (any_pool or need_wait):
            event.record(stream)
            event_recorded = True
        if need_wait:
            done_ok, cancelled = await _sync_and_confirm(
                event, device_sync, confirmed_box, attempted_box
            )
            if cancelled:
                raise asyncio.CancelledError
            if not done_ok:
                raise RuntimeError("device synchronization did not confirm completion")
            event = None
        elif not event_recorded:
            event = None
        for out, cur, (rid, _, _, nbytes) in zip(outs, allocs, groups):
            if cur is not None:
                lease = staging_pool.acquire_lease(cur[2], event=event)
                leases.append(lease)
                cur_lease, lease = lease, None
                staging_pool.register_prestaged(
                    out, cur[1], nbytes, cur[2], cur_lease, req_id=rid, owner=owner, event=event
                )
        retained.clear()
        if not fused_prestage:
            return outs[0]
        total_shape = (sum(g[2][0] for g in groups), *tail_shape)
        return _PrestagedBatch(batch_rids, tuple(outs), target_device, total_shape, event)
    except BaseException:
        for cur_lease in (*leases, lease):
            if cur_lease is not None:
                cur_lease.disarm()
        if alloc is not None:
            _rollback_staging_slot(staging_pool, alloc[2], safe=True)
        rollback_event = None if attempted_box[0] or not event_recorded else event
        safe = not copy_started or confirmed_box[0]
        has_device_write = (
            has_async_h2d or has_async_d2d or (fused_prestage and target_device.type != "cpu")
        )
        if not safe and (any(allocs) or has_device_write):
            safe = _drain_device_copy(event=rollback_event, stream=stream, device_sync=device_sync)
        for cur in allocs:
            if cur is not None:
                _rollback_staging_slot(staging_pool, cur[2], safe=safe)
        if not safe and has_device_write:
            _pin_unconfirmed_copy_refs(
                ([o for o, a in zip(outs, allocs) if a is None], slices, retained, keepalive),
                encoder=encoder,
                batch_rids=batch_rids,
            )
        raise


def _prepare_d2h_copy_stream(encoder, device):
    """Return ``(device_mod, copy_stream, compute_done)`` for off-loop D2H, or ``None``."""
    mod = _get_device_module(device) if device.type != "cpu" else None
    if mod is None or not all(
        callable(getattr(mod, n, None)) for n in ("Stream", "stream", "Event", "current_stream")
    ):
        return None
    try:
        streams = vars(encoder).setdefault("_smg_d2h_copy_streams", {})
        key = (device.type, device.index)
        copy_stream = streams[key] if key in streams else mod.Stream(device)
        compute_done = mod.Event()
        if copy_stream is None or not (
            callable(getattr(copy_stream, "wait_event", None))
            or callable(getattr(compute_done, "synchronize", None))
        ):
            return None
        compute_done.record(mod.current_stream(device))
        streams[key] = copy_stream
        return mod, copy_stream, compute_done
    except Exception as exc:
        logger.warning("Async D2H stream fence failed; falling back to sync copy: %s", _err(exc))
        return None


def _schedule_miss_cache_inserts(encoder, cache, keys, miss_pairs, target_device, reserve_cpu):
    """Populate ``cache`` from miss slices synchronously on CPU or off-loop on accelerators."""
    import torch

    if cache is None or cache.max_bytes <= 0:
        return 0
    eligible, seen = [], set()
    for src, item_idx in miss_pairs:
        key, nbytes = keys[item_idx], int(src.nbytes)
        if key not in seen and 0 < nbytes <= cache.max_bytes and not cache.contains(key):
            seen.add(key)
            eligible.append((key, src, nbytes))
    if not eligible:
        return 0
    d2h = _prepare_d2h_copy_stream(encoder, target_device)
    if d2h is not None and callable(getattr(cache, "offload_misses", None)):
        cache.offload_misses(eligible, *d2h, target_device, reserve_cpu)
        return 0
    evictions = 0
    for key, src, nbytes in eligible:
        try:
            copy_mem = reserve_cpu(nbytes) if reserve_cpu is not None else None
        except MemoryError:
            continue
        host_copy = src.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        evictions += cache.put(key, host_copy)
        del host_copy, copy_mem
    return evictions


_TP_CACHE_FALLBACK = 0
_TP_CACHE_MANAGED = 1
_TP_CACHE_ERROR = 2
_TP_CPU_SYNC_UNSET = object()
_INFLIGHT_D2H_WAIT_SECONDS = 0.05


def _is_dist_initialized(torch_mod):
    """Return True when ``torch.distributed`` is initialized."""
    dist = getattr(torch_mod, "distributed", None)
    is_init = getattr(dist, "is_initialized", None)
    return bool(callable(is_init) and is_init())


def _is_uninitialized_tp_group_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates SGLang has not initialized or published ``tp_group``."""
    msg = str(exc).lower()
    if isinstance(exc, AssertionError):
        return "tensor model parallel group is not initialized" in msg
    if isinstance(exc, RuntimeError):
        return "tp_group" in msg and "has not been written" in msg
    return False


def _resolve_tp_cpu_sync(encoder, tp_size=None):
    """Return ``(cpu_group, src_rank)`` for TP > 1 CPU collective sync, or ``None``."""
    size = _resolve_encoder_tp_size(encoder) if tp_size is None else tp_size
    if size <= 1:
        return None
    cached = getattr(encoder, "_smg_tp_cpu_sync", _TP_CPU_SYNC_UNSET)
    if cached is not _TP_CPU_SYNC_UNSET:
        return cached
    try:
        import torch
    except ImportError:
        return None
    tp_group = getattr(encoder, "_smg_tp_group", None)
    if tp_group is None:
        import importlib

        for module_name, getter_name in (
            ("sglang.srt.runtime_context", "get_parallel"),
            ("sglang.srt.distributed.parallel_state", "get_tp_group"),
        ):
            try:
                mod = importlib.import_module(module_name)
            except ModuleNotFoundError as exc:
                if exc.name and (module_name == exc.name or module_name.startswith(f"{exc.name}.")):
                    continue
                raise
            getter = getattr(mod, getter_name, None)
            if not callable(getter):
                continue
            obj = getter() if getter_name == "get_parallel" else None
            try:
                tp_group = (
                    getattr(obj, "tp_group", None) if getter_name == "get_parallel" else getter()
                )
            except (AssertionError, RuntimeError) as exc:
                if not _is_uninitialized_tp_group_error(exc):
                    raise
                logger.debug("TP group lookup via %s.%s failed: %s", module_name, getter_name, exc)
                continue
            if tp_group is not None:
                break
    if tp_group is None:
        return None
    cpu_group = getattr(tp_group, "cpu_group", None)
    world_size = getattr(tp_group, "world_size", None)
    if cpu_group is None or (isinstance(world_size, int) and world_size != size):
        return None
    if not callable(getattr(getattr(torch, "distributed", None), "broadcast", None)):
        return None
    ranks = getattr(tp_group, "ranks", None)
    src_rank = int(ranks[0]) if ranks else 0
    return cpu_group, src_rank


def _resolve_tp_video_cpu_sync(encoder, tp_size=None):
    """Return ``(cpu_group, src_rank)`` for TP > 1 video dedup sync, or ``None``."""
    size = _resolve_encoder_tp_size(encoder) if tp_size is None else tp_size
    if size <= 1:
        return None
    cached = getattr(encoder, "_smg_tp_video_cpu_sync", _TP_CPU_SYNC_UNSET)
    if cached is not _TP_CPU_SYNC_UNSET:
        return cached
    return _resolve_tp_cpu_sync(encoder, size)


def _tp_sync_video_prep(torch_mod, tp_sync, err_flag: int, empty_flag: int):
    """All-reduce per-rank video prep status across all TP ranks before ViT forward."""
    status = torch_mod.tensor([err_flag, empty_flag], dtype=torch_mod.int64)
    torch_mod.distributed.all_reduce(status, group=tp_sync[0])
    return int(status[0].item()) != 0, int(status[1].item()) != 0


def _negotiate_tp_item_cache(encoder, rank, tp_size):
    """Agree across TP ranks at startup on collective availability and cache activation."""
    encoder._smg_tp_video_cpu_sync = None
    try:
        import torch
    except ImportError:
        return None, 0
    dist = getattr(torch, "distributed", None)
    all_gather_obj = getattr(dist, "all_gather_object", None)
    get_ws = getattr(dist, "get_world_size", None)
    dist_ready = (
        _is_dist_initialized(torch)
        and callable(all_gather_obj)
        and callable(get_ws)
        and get_ws() == tp_size
    )
    if not dist_ready:
        if rank == 0:
            logger.info(
                "Disabling managed per-item embedding cache and ephemeral GPU video reuse "
                "for tp_size=%d: distributed startup sync is unavailable",
                tp_size,
            )
        return None, 0

    get_backend = getattr(dist, "get_backend", None)
    default_is_gloo = callable(get_backend) and get_backend() == "gloo"
    new_group = getattr(dist, "new_group", None)
    is_gloo_avail = getattr(dist, "is_gloo_available", None)
    gloo_available = default_is_gloo or (
        callable(new_group) and (not callable(is_gloo_avail) or bool(is_gloo_avail()))
    )
    if not gloo_available:
        if rank == 0:
            logger.info(
                "Disabling managed per-item embedding cache and ephemeral GPU video reuse "
                "for tp_size=%d: Gloo backend is unavailable for TP startup sync",
                tp_size,
            )
        return None, 0

    tp_sync = None
    local_exc = None
    budget_bytes = 0
    try:
        try:
            tp_sync = _resolve_tp_cpu_sync(encoder, tp_size)
        except BaseException as exc:
            local_exc = exc
        has_sync = tp_sync is not None and local_exc is None
        if rank == 0 and has_sync:
            try:
                budget_bytes = _item_cache_budget_bytes()
            except BaseException as exc:
                local_exc = exc
        want_cache = budget_bytes > 0 and local_exc is None
        states = [None] * tp_size
        local_state = (int(rank), bool(has_sync), bool(want_cache), local_exc is not None)
        destroy_pg = getattr(dist, "destroy_process_group", None)
        startup_group = None if default_is_gloo else new_group(backend="gloo")
        try:
            if startup_group is not None:
                all_gather_obj(states, local_state, group=startup_group)
            else:
                all_gather_obj(states, local_state)
        finally:
            if startup_group is not None and callable(destroy_pg):
                try:
                    destroy_pg(startup_group)
                except Exception:
                    logger.debug("Failed to destroy temporary TP startup Gloo group", exc_info=True)
        if any(isinstance(s, tuple) and len(s) == 4 and s[3] for s in states):
            if local_exc is not None:
                raise local_exc
            raise RuntimeError("TP item cache initialization failed on peer rank")
        all_have_sync = all(isinstance(s, tuple) and len(s) == 4 and s[1] for s in states)
        any_have_sync = any(isinstance(s, tuple) and len(s) == 4 and s[1] for s in states)
        rank0_wants = any(
            isinstance(s, tuple) and len(s) == 4 and s[0] == 0 and s[2] for s in states
        )
        if not all_have_sync:
            if rank == 0:
                if any_have_sync:
                    logger.warning(
                        "Disabling managed per-item embedding cache and ephemeral GPU video reuse "
                        "for tp_size=%d: TP CPU sync group is not available on all ranks",
                        tp_size,
                    )
                else:
                    logger.info(
                        "Disabling managed per-item embedding cache and ephemeral GPU video reuse "
                        "for tp_size=%d: TP CPU sync group is unavailable",
                        tp_size,
                    )
            return None, 0
        encoder._smg_tp_video_cpu_sync = tp_sync
        if rank == 0:
            logger.info("Enabled ephemeral GPU video embedding reuse for tp_size=%d", tp_size)
        if not rank0_wants:
            return None, 0
        return tp_sync, budget_bytes
    finally:
        local_exc = None


def _resolve_prestage_target(encoder, ctx, preproc, item_count, keep_on_gpu):
    """Return ``(active_pool, fused_prestage, prestage_rids, batch_rids, req_id, items_per_req)``."""
    staging_pool = getattr(encoder, "_smg_mooncake_staging_pool", None)
    items_per_req = getattr(ctx, "items_per_req", None)
    req_id = getattr(ctx, "req_id", None)
    raw_batch_rids = getattr(preproc, "_smg_batch_rids", None)
    if raw_batch_rids:
        batch_rids = tuple(r for r in raw_batch_rids if isinstance(r, str) and r)
    elif isinstance(req_id, str) and req_id:
        batch_rids = (req_id,)
    else:
        batch_rids = ()
    cand = ()
    if (
        keep_on_gpu
        and staging_pool is not None
        and not getattr(ctx, "use_global_cache", False)
        and items_per_req
    ):
        if len(items_per_req) == 1 and isinstance(req_id, str) and req_id:
            cand = (req_id,)
        elif (
            getattr(encoder, "_smg_fused_prestaging_enabled", False)
            and len(items_per_req) > 1
            and len(batch_rids) == len(items_per_req) == len(set(batch_rids))
            and all(type(n) is int and n > 0 for n in items_per_req)
            and sum(items_per_req) == item_count
        ):
            cand = batch_rids
    prestage_rids = (
        cand if cand and not any(staging_pool.has_prestaged(rid) for rid in cand) else ()
    )
    return (
        staging_pool if prestage_rids else None,
        len(prestage_rids) > 1,
        prestage_rids,
        batch_rids,
        req_id,
        items_per_req,
    )


def _dedup_miss_indices(keys, token_counts, miss_indices):
    """Map each unique miss representative index to all batch indices sharing its identity."""
    groups = {}
    first_by_identity = {}
    for idx in miss_indices:
        identity = (keys[idx], token_counts[idx])
        rep = first_by_identity.get(identity)
        if rep is None:
            first_by_identity[identity] = idx
            groups[idx] = [idx]
        else:
            groups[rep].append(idx)
    return groups


async def _prepare_rank0_cache_plan(
    encoder, ctx, preproc, token_counts, smg_keys, pinned_embs, has_cache_hit, protected_keys
):
    """Resolve rank-0 hits and misses, returning ``(mode, cache, keys, items, miss_groups)``.

    ``miss_groups`` maps each unique miss's first index to all indices with its key and token count.
    """
    rank0_cache_error = getattr(preproc, "_smg_rank0_cache_error", None)
    if rank0_cache_error is not None:
        raise ValueError(rank0_cache_error)
    has_smg_keys = smg_keys is not None or has_cache_hit
    if getattr(encoder, "_has_native_item_cache", False) and not has_smg_keys:
        return _TP_CACHE_FALLBACK, None, None, None, None

    budget_bytes = _encoder_item_cache_budget_bytes(encoder)
    if budget_bytes <= 0 and pinned_embs is None:
        if has_cache_hit:
            raise ValueError("partial-pixel cache-hit batch is missing pinned embeddings")
        return _TP_CACHE_FALLBACK, None, None, None, None

    cache = None
    try:
        if budget_bytes > 0:
            cache = getattr(encoder, "_smg_item_cache", None)
            if cache is None or cache.max_bytes != budget_bytes:
                if callable(getattr(cache, "close", None)):
                    cache.close(wait=False)
                cache = encoder._smg_item_cache = PerItemEmbeddingCache(budget_bytes)

        keys = smg_keys if smg_keys is not None else _compute_image_item_keys(encoder, ctx)
        if keys is None or len(keys) != len(token_counts):
            if has_cache_hit:
                raise ValueError("partial-pixel cache-hit batch is missing valid per-item keys")
            return _TP_CACHE_FALLBACK, cache, None, None, None

        if pinned_embs is not None:
            if len(pinned_embs) != len(keys):
                raise ValueError("partial-pixel cache-hit batch pinned embeddings length mismatch")
            cached_items = list(pinned_embs)
        elif has_cache_hit:
            raise ValueError("partial-pixel cache-hit batch is missing pinned embeddings")
        elif cache is not None:
            cached_items = [None] * len(keys)
        else:
            return _TP_CACHE_FALLBACK, cache, None, None, None

        resolved_hits = {
            (keys[idx], token_counts[idx]): existing
            for idx, existing in enumerate(cached_items)
            if existing is not None
        }
        if resolved_hits:
            for idx, existing in enumerate(cached_items):
                if existing is None:
                    reused = resolved_hits.get((keys[idx], token_counts[idx]))
                    if reused is not None:
                        cached_items[idx] = reused

        if cache is not None:
            reserve_cpu = getattr(encoder, "_smg_reserve_cpu_bytes", None)
            can_pin = reserve_cpu is not None and callable(getattr(cache, "unpin_keys", None))

            def _probe_indices(indices):
                missed_identities = set()
                for idx in indices:
                    if cached_items[idx] is not None:
                        continue
                    identity = (keys[idx], token_counts[idx])
                    if identity in resolved_hits:
                        cached_items[idx] = resolved_hits[identity]
                        continue
                    if identity in missed_identities:
                        continue
                    val = _get_validated_cache_entry(
                        cache, keys[idx], can_pin=can_pin, expected_rows=token_counts[idx]
                    )
                    if val is not None:
                        if can_pin:
                            try:
                                protected_keys.append(keys[idx])
                            except BaseException:
                                cache.unpin_keys((keys[idx],))
                                raise
                        resolved_hits[identity] = val
                        cached_items[idx] = val
                    else:
                        missed_identities.add(identity)

            # Probe and protect resident hits first so an in-flight publish cannot evict a needed
            # LRU entry before lookup, then await any remaining in-flight D2H keys and re-probe.
            _probe_indices(range(len(cached_items)))
            pending_indices = [idx for idx, existing in enumerate(cached_items) if existing is None]
            wait_fn = getattr(cache, "wait_inflight", None)
            if pending_indices and callable(wait_fn):
                pending_keys = [keys[idx] for idx in pending_indices]
                if await wait_fn(pending_keys, timeout=_INFLIGHT_D2H_WAIT_SECONDS) is not False:
                    _probe_indices(pending_indices)

        miss_indices = [i for i, cached in enumerate(cached_items) if cached is None]
        pixel_item_indices = getattr(preproc, "_smg_pixel_item_indices", None)
        if miss_indices and (
            (pixel_item_indices is not None and not set(miss_indices).issubset(pixel_item_indices))
            or (pixel_item_indices is None and bool(getattr(preproc, "_smg_has_cache_hit", False)))
        ):
            raise ValueError("partial-pixel cache-hit batch is missing pixel slices for misses")
        miss_groups = _dedup_miss_indices(keys, token_counts, miss_indices)
        return _TP_CACHE_MANAGED, cache, keys, cached_items, miss_groups
    except BaseException:
        if protected_keys and cache is not None:
            cache.unpin_keys(protected_keys)
            protected_keys.clear()
        raise


async def _dedup_compute_video_embedding(original, encoder, ctx, *, keep_on_gpu=False):
    """Reuse ephemeral GPU video embeddings across overlapping bursts and intra-request dupes."""
    import torch

    preproc, tp_size = ctx.preprocess_result, _resolve_encoder_tp_size(encoder)
    rank = getattr(encoder, "rank", 0) if tp_size > 1 else 0
    store = _get_ephemeral_video_store(encoder) if rank == 0 else None
    rids = getattr(preproc, "_smg_batch_rids", None) or ((ctx.req_id,) if ctx.req_id else ())

    def _release_rids():
        nonlocal rids
        if store is not None and rids:
            store.release(*rids)
            rids = ()

    try:
        counts = [int(c) for c in preproc.token_counts]
        n = len(counts)
        tp_sync = _resolve_tp_video_cpu_sync(encoder, tp_size) if tp_size > 1 else None
        if not (0 < n == ctx.num_items) or (tp_size > 1 and tp_sync is None):
            _release_rids()
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

        keys = hit_items = miss_groups = bp = full_hit = None
        hit_keys: set[bytes] = set()
        use_store = False
        decision = torch.zeros(n + 1, dtype=torch.uint8) if tp_size > 1 else None

        def _plan_rank0():
            nonlocal keys, hit_items, hit_keys, miss_groups, bp, full_hit, use_store
            keys = getattr(preproc, "_smg_item_keys", None)
            if (
                len(getattr(ctx, "items_per_req", None) or ()) != 1
                or (not keep_on_gpu and n <= 1)
                or not (keys and len(keys) == n)
                or _slice_video_preproc_for_forward(preproc, None, n) is None
                or (not keep_on_gpu and _prefix_mm_cache_enabled(encoder))
            ):
                return _TP_CACHE_FALLBACK
            dev = _resolve_encoder_device(encoder) if keep_on_gpu else torch.device("cpu")
            use_store = store is not None and keep_on_gpu and dev.type != "cpu"
            hit_items = [
                store.get(keys[i], expected_rows=counts[i], device=dev) if use_store else None
                for i in range(n)
            ]
            hit_keys = {keys[i] for i, h in enumerate(hit_items) if h is not None}
            miss_groups = _dedup_miss_indices(
                keys, counts, [i for i, h in enumerate(hit_items) if h is None]
            )
            if not miss_groups:
                try:
                    with torch.no_grad():
                        full_hit = hit_items[0].clone() if n == 1 else torch.cat(hit_items, dim=0)
                    hit_items = None
                    return _TP_CACHE_MANAGED
                except BaseException as exc:
                    if not _is_allocation_oom(exc):
                        raise
                    logger.warning(
                        "Ephemeral GPU video hit copy failed (%s); recomputing", str(exc)
                    )
                    store.evict(*hit_keys)
                    hit_items, hit_keys = [None] * n, set()
                    miss_groups = _dedup_miss_indices(keys, counts, range(n))
            if not hit_keys and len(miss_groups) >= n and not use_store:
                return _TP_CACHE_FALLBACK
            bp = _slice_video_preproc_for_forward(preproc, list(miss_groups), n)
            return _TP_CACHE_FALLBACK if bp is None else _TP_CACHE_MANAGED

        if rank == 0:
            try:
                mode = _plan_rank0()
            except BaseException:
                hit_items = full_hit = bp = None
                if tp_size > 1:
                    decision[0] = _TP_CACHE_ERROR
                    torch.distributed.broadcast(decision, src=tp_sync[1], group=tp_sync[0])
                raise
        else:
            mode = _TP_CACHE_FALLBACK

        if tp_size > 1:
            if rank == 0:
                decision[0] = mode
                if mode == _TP_CACHE_MANAGED and miss_groups:
                    for idx in miss_groups:
                        decision[idx + 1] = 1
            torch.distributed.broadcast(decision, src=tp_sync[1], group=tp_sync[0])
            mode = int(decision[0].item())
            fwd = (
                [i for i in range(n) if int(decision[i + 1].item()) != 0]
                if mode == _TP_CACHE_MANAGED
                else ()
            )
        else:
            fwd = list(miss_groups) if mode == _TP_CACHE_MANAGED and miss_groups else ()

        if mode == _TP_CACHE_ERROR:
            raise ValueError("rank 0 video dedup preparation failed")
        if mode == _TP_CACHE_FALLBACK:
            hit_items = bp = None
            _release_rids()
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
        if not fwd:
            if rank != 0:
                return None
            hit_items = None
            _release_rids()
            return full_hit

        prep_exc = mm_items = None
        err_flag = empty_flag = 0
        try:
            try:
                if rank != 0:
                    bp = _slice_video_preproc_for_forward(preproc, fwd, n)
                    if bp is None:
                        raise ValueError("TP video dedup follower failed to slice video metadata")
                mm_items = encoder._build_model_mm_items(ctx.mm_feature, bp, fwd, ctx.modality)
                if not isinstance(mm_items, (list, tuple)) or not mm_items:
                    if tp_size == 1:
                        hit_items = mm_items = bp = None
                        _release_rids()
                        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
                    empty_flag = 1
            except BaseException as exc:
                if tp_size == 1:
                    raise
                prep_exc, err_flag = exc, 1

            if tp_size > 1:
                any_err, any_empty = _tp_sync_video_prep(torch, tp_sync, err_flag, empty_flag)
                if any_err:
                    hit_items = mm_items = bp = None
                    raise prep_exc or RuntimeError("TP video dedup preparation failed on peer rank")
                if any_empty:
                    hit_items = mm_items = bp = None
                    _release_rids()
                    return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
        finally:
            prep_exc = None

        fwd_tokens, t0 = [counts[i] for i in fwd], time.perf_counter()
        try:
            with torch.inference_mode():
                emb = _normalize_feature_output(
                    ctx.get_feature_fn(mm_items), expected_token_counts=fwd_tokens
                )
                if rank == 0 and not keep_on_gpu:
                    emb = emb.cpu()
        finally:
            mm_items = bp = None
        shape = getattr(emb, "shape", None)
        if not shape or int(shape[0]) != sum(fwd_tokens):
            got = int(shape[0]) if shape else "shapeless"
            msg = "Video dedup forward returned %s rows for %d tokens of %d/%d videos"
            if tp_size > 1:
                hit_items = emb = None
                raise ValueError(msg % (got, sum(fwd_tokens), len(fwd), n))
            logger.warning(msg + "; recomputing", got, sum(fwd_tokens), len(fwd), n)
            hit_items = emb = None
            _release_rids()
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
        if rank != 0:
            return None

        srv = sys.modules.get("sglang.srt.disaggregation.encoder.server")
        collector = getattr(srv, "encoder_metrics_collector", None) if srv else None
        if collector is not None and not ctx.is_health_check:
            collector.observe_model_forward(time.perf_counter() - t0, modality="video")

        emb = emb if emb.is_contiguous() else emb.contiguous()
        slices = (emb,) if len(fwd) == 1 else torch.split(emb, fwd_tokens, dim=0)
        for slc, rep_idx in zip(slices, fwd):
            for item_idx in miss_groups[rep_idx]:
                hit_items[item_idx] = slc

        # Allocate the current request's required output before admitting speculative peer clones.
        retry_original = False
        if not hit_keys and len(fwd) == n:
            result = emb
        else:
            try:
                with torch.no_grad():
                    result = torch.cat(hit_items, dim=0)
            except BaseException as exc:
                if not _is_allocation_oom(exc):
                    raise
                if store is not None and hit_keys:
                    store.evict(*hit_keys)
                if tp_size > 1:
                    raise
                logger.warning("Ephemeral GPU video concat failed (%s); recomputing", str(exc))
                _release_rids()
                retry_original = True
        if retry_original:
            # Exit the except block first so exc.__traceback__ drops hit_items/emb frames before retry.
            hit_items = slices = slc = emb = None
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
        # Drop consumed hits and release this request's interest before reserving peer clones.
        hit_items = None
        _release_rids()
        if use_store and emb.device.type != "cpu":
            await _retain_ephemeral_video_slices(store, keys, slices, fwd, (), emb.device)
        return result
    finally:
        _release_rids()


async def cached_compute_direct_embedding(original, encoder, ctx, *, keep_on_gpu=False):
    """Cache per-item image embeddings across turns and fused multi-request batches."""
    import torch

    preproc = ctx.preprocess_result
    smg_keys = getattr(preproc, "_smg_item_keys", None)
    pinned_embs = getattr(preproc, "_smg_pinned_embeddings", None)
    has_cache_hit = bool(getattr(preproc, "_smg_has_cache_hit", False)) or pinned_embs is not None
    tp_size = _resolve_encoder_tp_size(encoder)

    if ctx.is_health_check or ctx.num_items <= 0:
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
    modality_name = getattr(ctx.modality, "name", "")
    if modality_name == "VIDEO":
        return await _dedup_compute_video_embedding(original, encoder, ctx, keep_on_gpu=keep_on_gpu)
    if modality_name != "IMAGE":
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    token_counts = [int(c) for c in preproc.token_counts]
    n_items = len(token_counts)
    if n_items <= 0:
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    tp_sync = None
    if tp_size > 1:
        tp_sync = _resolve_tp_cpu_sync(encoder, tp_size)
        if tp_sync is None:
            if has_cache_hit:
                raise ValueError("partial-pixel cache-hit batch requires TP CPU sync group")
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    rank = getattr(encoder, "rank", 0) if tp_size > 1 else 0
    cache = None
    keys = None
    cached_items = None
    protected_keys = []
    decision = torch.zeros(n_items + 1, dtype=torch.uint8) if tp_size > 1 else None

    try:
        if rank == 0:
            try:
                mode, cache, keys, cached_items, miss_groups = await _prepare_rank0_cache_plan(
                    encoder,
                    ctx,
                    preproc,
                    token_counts,
                    smg_keys,
                    pinned_embs,
                    has_cache_hit,
                    protected_keys,
                )
            except BaseException:
                if tp_size > 1:
                    decision[0] = _TP_CACHE_ERROR
                    torch.distributed.broadcast(decision, src=tp_sync[1], group=tp_sync[0])
                raise
        else:
            mode, miss_groups = _TP_CACHE_FALLBACK, None

        if tp_size > 1:
            if rank == 0:
                decision[0] = mode
                if mode == _TP_CACHE_MANAGED:
                    for idx in miss_groups:
                        decision[idx + 1] = 1
            torch.distributed.broadcast(decision, src=tp_sync[1], group=tp_sync[0])
            mode = int(decision[0].item())
            if mode == _TP_CACHE_MANAGED:
                forward_indices = [i for i in range(n_items) if int(decision[i + 1].item()) != 0]
            else:
                forward_indices = ()
        else:
            forward_indices = list(miss_groups) if miss_groups else ()

        if mode == _TP_CACHE_ERROR:
            raise ValueError("rank 0 item cache preparation failed")
        if mode == _TP_CACHE_FALLBACK:
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

        if not forward_indices:
            if rank != 0:
                return None
            hit_count = len(keys)
            total_tokens = sum(token_counts)
            active_pool, fused_prestage, prestage_rids, batch_rids, req_id, items_per_req = (
                _resolve_prestage_target(encoder, ctx, preproc, len(cached_items), keep_on_gpu)
            )
            target_device = _resolve_encoder_device(encoder) if keep_on_gpu else torch.device("cpu")
            result = await _assemble_embedding_slices(
                cached_items,
                target_device,
                staging_pool=active_pool,
                req_id=req_id,
                items_per_req=items_per_req if fused_prestage else None,
                owner=preproc,
                encoder=encoder,
                batch_rids=batch_rids,
            )
            try:
                _record_item_cache_metrics(ctx, cache, hit_count, total_tokens, total_tokens)
            except BaseException:
                for rid in prestage_rids:
                    active_pool.discard_prestaged(rid)
                raise
            return result

        pixel_item_indices = getattr(preproc, "_smg_pixel_item_indices", None)
        if pixel_item_indices is not None:
            index_pos = {orig_idx: pos for pos, orig_idx in enumerate(pixel_item_indices)}
            remapped_forward_indices = [index_pos[i] for i in forward_indices]
            compact_grid = preproc.grid_thw[pixel_item_indices]
            compact_mm_inputs = dict(preproc.mm_inputs)
            compact_mm_inputs["image_grid_thw"] = compact_grid
            pixel_mm_items = getattr(preproc, "_smg_pixel_mm_items", None)
            if pixel_mm_items is None:
                pixel_mm_items = getattr(preproc.mm_inputs, "mm_items", None)
            if pixel_mm_items is not None:
                if len(pixel_mm_items) != len(compact_grid):
                    raise ValueError(
                        "partial-pixel cache-hit batch per-item metadata length mismatch"
                    )
                output_cls = (
                    getattr(preproc, "_smg_v41_output_cls", None)
                    or getattr(getattr(encoder, "preprocessor", None), "_v41_output_cls", None)
                    or _import_encoder_preprocess_output()
                )
                compact_mm_inputs = output_cls(compact_mm_inputs, mm_items=pixel_mm_items)
            build_preproc = SimpleNamespace(
                mm_inputs=compact_mm_inputs,
                grid_thw=compact_grid,
                token_counts=[token_counts[i] for i in pixel_item_indices],
            )
            build_indices = remapped_forward_indices
        else:
            build_preproc = preproc
            build_indices = forward_indices

        mm_items = encoder._build_model_mm_items(
            ctx.mm_feature, build_preproc, build_indices, ctx.modality
        )
        forward_token_counts = [token_counts[i] for i in forward_indices]
        forward_start = time.perf_counter()
        with torch.inference_mode():
            miss_embedding = _normalize_feature_output(
                ctx.get_feature_fn(mm_items), expected_token_counts=forward_token_counts
            )
            if rank == 0 and not keep_on_gpu:
                miss_embedding = miss_embedding.cpu()
        if miss_embedding.shape[0] != sum(forward_token_counts):
            if has_cache_hit:
                raise ValueError(
                    "partial-pixel cache-hit batch miss embedding token count mismatch"
                )
            if tp_size > 1:
                raise ValueError("TP miss embedding token count mismatch")
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)
        if rank != 0:
            return None

        miss_count = sum(len(indices) for indices in miss_groups.values())
        hit_count = len(keys) - miss_count
        hit_tokens = sum(
            token_counts[i] for i, cached in enumerate(cached_items) if cached is not None
        )
        total_tokens = sum(token_counts)
        active_pool, fused_prestage, _, batch_rids, req_id, items_per_req = (
            _resolve_prestage_target(encoder, ctx, preproc, len(cached_items), keep_on_gpu)
        )

        srv_mod = sys.modules.get("sglang.srt.disaggregation.encoder.server")
        metrics_collector = getattr(srv_mod, "encoder_metrics_collector", None) if srv_mod else None
        if metrics_collector is not None and not ctx.is_health_check:
            metrics_collector.observe_model_forward(
                time.perf_counter() - forward_start, modality="image"
            )

        target_device = miss_embedding.device
        reserve_cpu = getattr(encoder, "_smg_reserve_cpu_bytes", None)
        evictions = 0
        cache_for_insert = cache
        _cache_hits_memory = None
        if reserve_cpu is not None and cache is not None and hit_count:
            # ID hits pinned by NativeEntry already have an owner reservation.
            pinned_ids = {id(t) for t in pinned_embs or ()}
            hit_bytes = _distinct_host_tensor_bytes(
                t for t in cached_items if id(t) not in pinned_ids
            )
            if hit_bytes:
                try:
                    # Keep the charge through assembly even after a later put evicts the hit.
                    _cache_hits_memory = reserve_cpu(hit_bytes)
                    if protected_keys:
                        cache.unpin_keys(protected_keys)
                        protected_keys.clear()
                except MemoryError:
                    # Serve from the resident cache while keeping active hit keys pinned from eviction.
                    cache_for_insert = None
            elif protected_keys:
                cache.unpin_keys(protected_keys)
                protected_keys.clear()
        miss_pairs = list(
            zip(torch.split(miss_embedding, forward_token_counts, dim=0), forward_indices)
        )
        for slice_tensor, rep_idx in miss_pairs:
            for item_idx in miss_groups[rep_idx]:
                cached_items[item_idx] = slice_tensor
        evictions = _schedule_miss_cache_inserts(
            encoder, cache_for_insert, keys, miss_pairs, target_device, reserve_cpu
        )

        _record_item_cache_metrics(
            ctx, cache, hit_count, hit_tokens, total_tokens, evictions=evictions
        )

        if not hit_count and not fused_prestage and len(forward_indices) == miss_count:
            return miss_embedding if miss_embedding.is_contiguous() else miss_embedding.contiguous()
        return await _assemble_embedding_slices(
            cached_items,
            target_device,
            staging_pool=active_pool,
            req_id=req_id,
            items_per_req=items_per_req if fused_prestage else None,
            owner=preproc,
            keepalive=_cache_hits_memory,
            encoder=encoder,
            batch_rids=batch_rids,
        )
    finally:
        if protected_keys and cache is not None:
            cache.unpin_keys(protected_keys)


def _tensor_from_buffer(source_buf, dtype_name, shape, *, offset=0, nbytes=None, copy=True):
    """Materialize a CPU tensor from raw bytes or mmap, validating dtype and byte length."""
    import torch

    dtypes = {
        "float32": (torch.float32, 4),
        "float16": (torch.float16, 2),
        "bfloat16": (torch.bfloat16, 2),
        "int64": (torch.int64, 8),
    }
    if dtype_name not in dtypes:
        raise ValueError("unsupported managed artifact dtype")
    dtype, width = dtypes[dtype_name]
    numel = math.prod(shape) if shape else 0
    expected = numel * width
    if not shape or expected <= 0:
        raise ValueError("invalid managed artifact shape")
    if nbytes is None:
        nbytes = len(source_buf) - offset
    if expected != nbytes or offset < 0 or offset + nbytes > len(source_buf):
        raise ValueError("invalid managed artifact byte length")
    if copy:
        buf = bytearray(memoryview(source_buf)[offset : offset + nbytes])
        return torch.frombuffer(buf, dtype=dtype, count=numel).reshape(list(shape))
    return torch.frombuffer(source_buf, dtype=dtype, count=numel, offset=offset).reshape(
        list(shape)
    )


def _tensor(value, *, copy=True):
    """Materialize an E-local CPU view, validating dtype and byte length."""
    return _tensor_from_buffer(value.data, value.dtype, value.shape, copy=copy)


def install_bridge(encoder, processor_contract, max_artifact_bytes):
    """Install before serving on every rank; preserve native forward, TP, cache and sends."""
    if any(
        not callable(getattr(encoder.preprocessor, name, None))
        for name in ("process_batch_mm_items", "get_num_patches", "supports_modality")
    ) or not callable(
        getattr(getattr(encoder.preprocessor, "preproc_executor", None), "submit", None)
    ):
        raise ValueError("native encoder preprocessor component contract changed")
    if not processor_contract or max_artifact_bytes <= 0:
        raise ValueError("managed Rust processor requires a contract and byte limit")
    tp_size = _resolve_encoder_tp_size(encoder)
    rank = getattr(encoder, "rank", 0)
    encoder._smg_tp_size = tp_size
    tp_sync = None
    budget_bytes = 0
    if tp_size == 1:
        # Unify per-item embedding cache with Rust pre-decode index so SGLang's native cache
        # never allocates a second buffer or re-hashes unpacked pixel tensors.
        if getattr(encoder, "_item_embedding_cache", None) is not None:
            encoder._item_embedding_cache = None
        if rank == 0:
            budget_bytes = _item_cache_budget_bytes()
            if budget_bytes > 0 and getattr(encoder, "_smg_item_cache", None) is None:
                encoder._smg_item_cache = PerItemEmbeddingCache(budget_bytes)
    else:
        tp_sync, budget_bytes = _negotiate_tp_item_cache(encoder, rank, tp_size)
        if tp_sync is not None:
            if getattr(encoder, "_item_embedding_cache", None) is not None:
                encoder._item_embedding_cache = None
            if rank == 0 and budget_bytes > 0 and getattr(encoder, "_smg_item_cache", None) is None:
                encoder._smg_item_cache = PerItemEmbeddingCache(budget_bytes)
    encoder._smg_item_cache_budget_bytes = budget_bytes
    if tp_size > 1:
        encoder._smg_tp_cpu_sync = tp_sync
    sink = {} if rank == 0 else None
    pinned_source = {} if rank == 0 else None
    if rank == 0:
        encoder._smg_req_item_identities = sink
        encoder._smg_req_pinned_embeddings = pinned_source
        if not hasattr(encoder, "_smg_unconfirmed_all"):
            encoder._smg_unconfirmed_all = False
        if not hasattr(encoder, "_smg_unconfirmed_fallback_rids"):
            encoder._smg_unconfirmed_fallback_rids = None
        if not isinstance(getattr(encoder, "_smg_unconfirmed_rids", None), set):
            encoder._smg_unconfirmed_rids = set()
    hf_config = getattr(getattr(encoder, "model_config", None), "hf_config", None)
    model_type = getattr(encoder, "model_type", None) or getattr(hf_config, "model_type", None)
    from .config_view import v41_vision

    vision_geom = v41_vision(hf_config) if hf_config is not None else None
    v41_output_cls = None
    if model_type == "deepseek_v41":
        if vision_geom is None:
            raise ValueError(
                "managed DeepSeek-V4.1 encoder requires positive vision_patch_size and "
                "vision_downsample_ratio on the served model config"
            )
        v41_output_cls = _import_encoder_preprocess_output()
    encoder.preprocessor = RustPreprocessorBridge(
        encoder.preprocessor,
        max_artifact_bytes,
        stable_identity_ns=_build_stable_identity_namespace(encoder, processor_contract),
        identity_sink=sink,
        pinned_embeddings_source=pinned_source,
        rank=rank,
        tp_size=tp_size,
        item_cache_enabled=budget_bytes > 0,
        model_type=model_type,
        v41_vision=vision_geom,
        v41_output_cls=v41_output_cls,
    )
    if tp_size > 1 and encoder.rank != 0:
        _release_follower_inputs(encoder)
    if rank == 0:
        _get_ephemeral_video_store(encoder, create=True)
    _install_mooncake_staging_pool(encoder)
    if hasattr(encoder, "cache_namespace"):
        encoder.cache_namespace = (
            "sha256:"
            + hashlib.sha256(
                ((encoder.cache_namespace or "") + "\0smg-rust\0" + processor_contract).encode()
            ).hexdigest()
        )


def _release_follower_inputs(encoder):
    """Drop inline pixels after a follower finishes using its last received request."""
    batch_encode, encode_request = encoder.batch_encode, encoder.encode_request

    async def finish_batch(requests, *args, **kwargs):
        try:
            return await batch_encode(requests, *args, **kwargs)
        finally:
            for request in requests:
                if isinstance(request, dict):
                    request.pop("mm_items", None)

    async def finish_one(request, *args, **kwargs):
        try:
            return await encode_request(request, *args, **kwargs)
        finally:
            if isinstance(request, dict):
                request.pop("mm_items", None)

    encoder.batch_encode = finish_batch
    encoder.encode_request = finish_one


def launch_managed_rank(server_args, schedule_path, dist_init_method, rank):
    """Load SMG plugins inside a spawned TP follower rank before launching SGLang's encoder."""
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.disaggregation.encoder.server import launch_encoder

    launch_encoder(server_args, schedule_path, dist_init_method, rank)


def _configure_meta_registry_sweep_timeout(min_ttl=ABANDONED_TTL_SECONDS):
    """Ensure SGLang's metadata sweep TTL stays >= min_ttl without altering send_timeout.

    SMG defaults SGLANG_ENCODER_SEND_TIMEOUT=15 for Mooncake to keep ZMQ/ACK send
    blocking under Rust's 30s CANCEL_RECEIPT_GRACE, while SGLang's MMEncoder.__init__
    copies send_timeout into meta_registry.sweep_timeout. Raising sweep_timeout here
    to at least ABANDONED_TTL_SECONDS (125s, covering Router's 120s prepared-layout
    window) prevents premature metadata eviction when Prefill stalls >15s while
    leaving encoder.send_timeout untouched at 15s.
    """
    try:
        from sglang.srt.disaggregation.encoder.server import meta_registry
    except ImportError:
        return None
    if meta_registry is None or not hasattr(meta_registry, "sweep_timeout"):
        return None
    current = meta_registry.sweep_timeout
    if isinstance(current, bool) or not isinstance(current, (int, float)) or math.isnan(current):
        target = float(min_ttl)
    else:
        target = max(float(current), float(min_ttl))
    meta_registry.sweep_timeout = target
    return target


def launch_runtime(server_args, max_active):
    """Launch SGLang's local encoder runtime with SMG's plugin rank loader and bounded queue."""
    from sglang.srt.disaggregation.encoder import runtime
    from sglang.srt.runtime_context import publish

    if server_args.dp_size != 1 or server_args.nnodes != 1:
        raise ValueError("managed E currently requires one host and one native DP unit")
    if max_active <= 0:
        raise ValueError("managed E requires a finite native queue")
    _item_cache_budget_bytes()
    publish(server_args, role="encoder")
    original_target = runtime.launch_encoder
    runtime.launch_encoder = launch_managed_rank
    try:
        backend = runtime.launch_local_runtime(server_args)
    finally:
        runtime.launch_encoder = original_target
    _configure_meta_registry_sweep_timeout()
    backend.scheduler.pending_queue = asyncio.Queue(maxsize=max_active)
    return backend


class OwnedBatchSubmitter:
    """Enqueue once and await real batch completion; never cancel the shared batch future."""

    def __init__(self, scheduler):
        """Bind the submitter to SGLang's encoder batch scheduler."""
        self.scheduler = scheduler

    async def submit(self, request, *, observe_queue_wait=None):
        """Enqueue ``request`` onto ``pending_queue`` and shield its completion future."""
        from sglang.srt.disaggregation.encoder.runtime import PendingRequest

        loop = asyncio.get_running_loop()
        if observe_queue_wait is None:
            pending = PendingRequest(request, loop)
        else:
            try:
                pending = PendingRequest(request, loop, observe_queue_wait=observe_queue_wait)
            except TypeError:
                pending = PendingRequest(request, loop)
        self.scheduler.pending_queue.put_nowait(pending)
        return await _await_owner(pending.future)


def _warmup_rid():
    """Return a health-check-prefixed request id so encoder warmup bypasses caches and metrics."""
    try:
        from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
    except ImportError:
        prefix = "HEALTH_CHECK"
    else:
        prefix = HEALTH_CHECK_RID_PREFIX
    return f"{prefix}_smg_warmup_0"


def _release_prepared_warmup(prepared):
    """Best-effort immediate release of a Rust-prepared warmup artifact's SHM and CPU budget."""
    release = getattr(prepared, "release", None)
    if callable(release):
        release()


async def _release_rank0_request(
    encoder,
    rid,
    *,
    after_abandon=None,
    require_hooks=True,
    ignore_abandon_error=False,
    clear_abandoned_on_error=False,
):
    """Release rank-0 staged encoder state and pop recorded per-request item identities.

    Shared by ``NativeEncoder._finish`` and warmup teardown so both follow the same
    ``abandon_request`` -> ``release_request`` -> ``clear_abandoned_request`` -> identity
    pop sequence. Live callers require every release hook to be present so a missing hook
    cannot falsely confirm safe release.
    """
    req_identities = None
    try:
        abandon = getattr(encoder, "abandon_request", None)
        if not callable(abandon):
            if require_hooks:
                raise AttributeError("encoder missing abandon_request hook")
        elif ignore_abandon_error:
            try:
                await abandon(rid)
            except Exception as error:
                logger.warning("Warm-up abandon_request failed for %s: %s", rid, error)
        else:
            await abandon(rid)
        if after_abandon is not None:
            await after_abandon()
        release = getattr(encoder, "release_request", None)
        if not callable(release):
            if require_hooks:
                raise AttributeError("encoder missing release_request hook")
        else:
            await release(rid)
        staging_pool = getattr(encoder, "_smg_mooncake_staging_pool", None)
        if staging_pool is not None:
            staging_pool.discard_prestaged(rid)
        if not clear_abandoned_on_error:
            clear_abandoned = getattr(encoder, "clear_abandoned_request", None)
            if not callable(clear_abandoned):
                if require_hooks:
                    raise AttributeError("encoder missing clear_abandoned_request hook")
            else:
                clear_abandoned(rid)
    finally:
        if clear_abandoned_on_error:
            clear_abandoned = getattr(encoder, "clear_abandoned_request", None)
            if callable(clear_abandoned):
                clear_abandoned(rid)
        identities_map = getattr(encoder, "_smg_req_item_identities", None)
        if isinstance(identities_map, dict):
            req_identities = identities_map.pop(rid, None)
        pinned_map = getattr(encoder, "_smg_req_pinned_embeddings", None)
        if isinstance(pinned_map, dict):
            pinned_map.pop(rid, None)
    return req_identities


async def _cleanup_warmup_request(encoder, rid):
    """Release rank-0 staged state and metadata left by a warmup encode without touching caches."""
    await _release_rank0_request(
        encoder,
        rid,
        require_hooks=False,
        ignore_abandon_error=True,
        clear_abandoned_on_error=True,
    )


def _build_warmup_native_request(rid, prepared):
    """Assemble the native encoder request dict from a Rust-prepared warmup image artifact."""
    artifact_v2_json = getattr(prepared, "artifact_v2_json", None)
    if artifact_v2_json is not None:
        artifact_v2 = json.loads(artifact_v2_json)
        if artifact_v2.get("shm_name") is None:
            inline = getattr(prepared, "inline_pixels", None)
            artifact_v2 = {**artifact_v2, "inline_pixels": inline if inline is not None else b""}
        first_item = {ARTIFACT_V2_KEY: artifact_v2}
    else:
        legacy = getattr(prepared, "legacy_proto", None)
        if not legacy:
            raise ValueError("warmup preprocessing produced an empty artifact")
        first_item = {ARTIFACT_KEY: legacy}
    return {
        "req_id": rid,
        "num_parts": 1,
        "part_idx": 0,
        "modality": "image",
        "mm_items": [first_item],
    }


async def warmup_encoder(backend, server, setting, pending_tasks=None):
    """Run one dummy image through Rust preprocessing and the encoder forward before readiness.

    Uses ``HEALTH_CHECK``-prefixed request ids (with ``observe_queue_wait=False`` when
    supported) so SGLang bypasses embedding caches, global caches, Mooncake MR staging, and
    Prometheus metrics, while still exercising Rust media preprocessing, TP broadcast, and
    GPU vision kernels on every rank. The budget bounds async waits around preprocessing and
    scheduling (synchronous forward work on SGLang's event-loop scheduler finishes before
    control returns). Warmup failures or budget expirations are logged and never block startup.
    """
    from smg_grpc_servicer.sglang.warmup import WARMUP_ENV, WARMUP_IMAGE_PNG_BASE64

    if not setting.enabled:
        logger.info("Planned warm-up off (%s=off)", WARMUP_ENV)
        return False

    prepare = getattr(server, "prepare_warmup_image", None)
    if not callable(prepare):
        logger.info(
            "Planned warm-up skipped: ManagedEncoderServer does not expose prepare_warmup_image"
        )
        return False

    try:
        from sglang.srt.managers.req_types import Modality
    except ImportError:
        try:
            from sglang.srt.managers.schedule_batch import Modality
        except ImportError:
            Modality = None
    supports = getattr(backend.encoder, "supports_modality", None)
    if Modality is not None and callable(supports) and not supports(Modality.IMAGE):
        logger.info("Planned warm-up: none for this encoder (image modality is not supported)")
        return False

    started = time.monotonic()
    deadline = started + setting.budget_secs
    logger.info(
        "Planned warm-up starts (managed encoder: 1 image item; level %s; budget %.0f s): "
        "readiness is held until it ran",
        setting.level,
        setting.budget_secs,
    )

    image_url = f"data:image/png;base64,{WARMUP_IMAGE_PNG_BASE64}"

    def _run_prepare():
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("warmup preprocessing budget exhausted before executor start")
        return prepare(image_url, rem)

    def _release_late_prepare(task):
        if not task.cancelled():
            exc = task.exception()
            if exc is None:
                _release_prepared_warmup(task.result())

    prepare_task = asyncio.create_task(asyncio.to_thread(_run_prepare))
    try:
        done_prep, _ = await asyncio.wait(
            (prepare_task,), timeout=max(deadline - time.monotonic(), 0.0)
        )
    except asyncio.CancelledError:
        prepare_task.add_done_callback(_release_late_prepare)
        prepare_task.cancel()
        raise

    if prepare_task not in done_prep:
        prepare_task.add_done_callback(_release_late_prepare)
        elapsed = time.monotonic() - started
        logger.warning(
            "Warm-up step 1/1 managed encoder image: timed out after %.0f ms (preprocessing)",
            elapsed * 1000,
        )
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (1 failed requests); "
            "the budget ended the pass",
            elapsed,
        )
        return False

    try:
        prepared = prepare_task.result()
    except Exception as error:
        elapsed = time.monotonic() - started
        logger.warning(
            "Warm-up step 1/1 managed encoder image: failed in %.0f ms (preprocessing: %s)",
            elapsed * 1000,
            error,
        )
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (1 failed requests)",
            elapsed,
        )
        return False

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        _release_prepared_warmup(prepared)
        elapsed = time.monotonic() - started
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (0 failed requests); "
            "the budget ended the pass before managed encoder image",
            elapsed,
        )
        return False

    rid = _warmup_rid()
    try:
        native = _build_warmup_native_request(rid, prepared)
    except Exception as error:
        _release_prepared_warmup(prepared)
        elapsed = time.monotonic() - started
        logger.warning(
            "Warm-up step 1/1 managed encoder image: failed in %.0f ms (%s)",
            elapsed * 1000,
            error,
        )
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (1 failed requests)",
            elapsed,
        )
        return False

    submitter = OwnedBatchSubmitter(backend.scheduler)

    async def run_encode():
        try:
            result = await submitter.submit(native, observe_queue_wait=False)
            if isinstance(result, tuple) and len(result) >= 4 and result[3]:
                raise RuntimeError(str(result[3]))
        finally:
            native.pop("mm_items", None)
            try:
                cleanup = asyncio.create_task(_cleanup_warmup_request(backend.encoder, rid))
                await _await_owner(cleanup)
            except Exception as cleanup_error:
                logger.warning("Warm-up cleanup failed for %s: %s", rid, cleanup_error)
            finally:
                _release_prepared_warmup(prepared)

    detached = False
    encode_task = asyncio.create_task(run_encode())
    if pending_tasks is not None:
        pending_tasks.add(encode_task)

    def on_done(task):
        if pending_tasks is not None:
            pending_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None and detached:
                logger.warning("Detached warm-up forward finished with error: %s", exc)

    encode_task.add_done_callback(on_done)
    try:
        done, _ = await asyncio.wait((encode_task,), timeout=remaining)
    except asyncio.CancelledError:
        encode_task.cancel()
        raise

    elapsed = time.monotonic() - started
    if encode_task not in done:
        detached = True
        logger.warning(
            "Warm-up step 1/1 managed encoder image: timed out after %.0f ms; "
            "releasing when in-flight forward finishes",
            elapsed * 1000,
        )
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (1 failed requests); "
            "the budget ended the pass",
            elapsed,
        )
        return False

    error = None
    if encode_task.cancelled():
        error = RuntimeError("warmup encode task was cancelled")
    else:
        error = encode_task.exception()
    if error is not None:
        logger.warning(
            "Warm-up step 1/1 managed encoder image: failed in %.0f ms (%s)",
            elapsed * 1000,
            error,
        )
        logger.info(
            "Planned warm-up over: 0 of 1 steps covered in %.1f s (1 failed requests)",
            elapsed,
        )
        return False

    logger.info("Warm-up step 1/1 managed encoder image: %.0f ms", elapsed * 1000)
    logger.info(
        "Planned warm-up over: 1 of 1 steps covered in %.1f s (0 failed requests)",
        elapsed,
    )
    return True


class Rejected(Exception):
    """Typed control-plane error carrying a gRPC status code mapped to an HTTP status."""

    def __init__(self, code, message):
        """Store gRPC status ``code`` alongside the human-readable error ``message``."""
        super().__init__(message)
        self.code = code


def require(condition, message, code=grpc.StatusCode.INVALID_ARGUMENT):
    """Raise :class:`Rejected` with ``code`` when ``condition`` is falsy."""
    if not condition:
        raise Rejected(code, message)


@dataclass
class NativeEntry:
    deadline: float
    rid: str
    prefill_host: str
    part_idx: int = 0
    shm_name: str | None = None
    abort_requested: bool = False
    closing: asyncio.Future = field(default_factory=asyncio.Future)
    delivered: asyncio.Event = field(default_factory=asyncio.Event)
    active: int = 0
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    sends: dict = field(default_factory=dict)
    receivers: int | None = None
    destinations: set = field(default_factory=set)
    cleanup: asyncio.Task | None = None
    staging_memory: object | None = None

    @contextmanager
    def retain(self, *, cancelling=False):
        """Track an active receiver/cleanup reference so release waits until all users drain."""
        if self.closing.done() and not cancelling:
            raise Rejected(grpc.StatusCode.CANCELLED, "managed part no longer accepts work")
        self.active += 1
        self.idle.clear()
        try:
            yield
        finally:
            self.active -= 1
            if not self.active:
                self.idle.set()


class NativeEncoder:
    """Owns native GPU batches, HTTP receiver calls, and explicit release receipts."""

    def __init__(self, config, backend, reserve_cpu=None):
        """Initialize ownership and byte admission for one managed encoder runtime."""
        self.config, self.backend = config, backend
        self.reserve_cpu = reserve_cpu
        self.entries = {}
        self.waiters = {}
        self.abandoned = {}
        self.closed = False
        self.submitter = OwnedBatchSubmitter(backend.scheduler)
        if reserve_cpu is not None:
            encoder = backend.encoder
            encoder._smg_reserve_cpu_bytes = reserve_cpu
            if encoder.transfer_backend == "zmq_to_scheduler":
                encoder._stage_embedding_batch = self._owned_cpu_staging(
                    encoder._stage_embedding_batch
                )

    def _owned_cpu_staging(self, stage_batch):
        """Give each ZMQ send its own contiguous storage and retain its byte reservation."""
        import torch

        def stage(embeddings):
            for item in embeddings:
                entry = self.entries.get(item.req_id)
                if entry is None or entry.staging_memory is None:
                    continue
                tensor = item.embedding
                if (
                    len(embeddings) > 1
                    or not tensor.is_contiguous()
                    or tensor.untyped_storage().nbytes() > tensor.nbytes
                ):
                    tensor = item.embedding = tensor.clone(memory_format=torch.contiguous_format)
                # TensorWrapper's memoryview keeps the tensor alive until ZMQ releases it.
                tensor._smg_staging_memory = entry.staging_memory
            return stage_batch(embeddings)

        return stage

    def _wake_waiters(self, rid, reason):
        """Resolve all pending early-arrival receiver waiters for ``rid`` with ``reason``."""
        for waiter in self.waiters.pop(rid, ()):
            if not waiter.done():
                waiter.set_result(reason)

    def _mark_abandoned(self, rid):
        """Record a bounded-TTL tombstone so late receiver HTTP calls fail fast with CANCELLED."""
        if not isinstance(rid, str) or not 0 < len(rid) <= 512:
            return
        now = time.monotonic()
        for key in list(self.abandoned):
            if self.abandoned[key] <= now:
                del self.abandoned[key]
            else:
                break
        self.abandoned.pop(rid, None)
        while len(self.abandoned) >= MAX_ABANDONED_RIDS:
            self.abandoned.pop(next(iter(self.abandoned)))
        self.abandoned[rid] = now + ABANDONED_TTL_SECONDS
        self._wake_waiters(rid, "abandoned")

    def _require_not_abandoned(self, rid):
        """Reject ``rid`` with CANCELLED if a non-expired abandoned tombstone exists."""
        expiry = self.abandoned.get(rid)
        if expiry is not None and expiry <= time.monotonic():
            self.abandoned.pop(rid, None)
            expiry = None
        require(
            expiry is None,
            "native operation aborted before execution",
            grpc.StatusCode.CANCELLED,
        )

    async def _receiver_control(self, entry, operation):
        """Race a receiver coroutine against ``entry.closing`` so cancellation aborts waits promptly."""
        work = asyncio.create_task(operation)
        try:
            done, _ = await asyncio.wait((work, entry.closing), return_when=asyncio.FIRST_COMPLETED)
            require(
                work in done and not entry.abort_requested,
                "native receiver control cancelled",
                grpc.StatusCode.CANCELLED,
            )
            return await work
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    async def _wait_entry(self, rid, timeout=120.0):
        """Resolve an active entry by `rid`, waiting boundedly if P's HTTP call arrives before execute."""
        require(isinstance(rid, str) and 0 < len(rid) <= 512, "missing receiver request id")
        entry = self.entries.get(rid)
        if entry is None:
            require(not self.closed, "encoder shutting down", grpc.StatusCode.CANCELLED)
            self._require_not_abandoned(rid)
            waiter = asyncio.get_running_loop().create_future()
            self.waiters.setdefault(rid, []).append(waiter)
            try:
                reason = await asyncio.wait_for(waiter, timeout)
            except asyncio.TimeoutError as exc:  # noqa: UP041 - Python 3.10
                raise Rejected(
                    grpc.StatusCode.DEADLINE_EXCEEDED, "early native receiver expired"
                ) from exc
            finally:
                if (pending := self.waiters.get(rid)) and waiter in pending:
                    pending.remove(waiter)
                    if not pending:
                        del self.waiters[rid]
            require(reason != "closed", "encoder shutting down", grpc.StatusCode.CANCELLED)
            require(
                reason != "abandoned",
                "native operation aborted before execution",
                grpc.StatusCode.CANCELLED,
            )
            entry = self.entries.get(rid)
            if entry is None:
                self._require_not_abandoned(rid)
        require(entry is not None, "native operation is not registered")
        require(not entry.abort_requested, "native part closed", grpc.StatusCode.CANCELLED)
        require(
            time.monotonic() < entry.deadline,
            "native facade deadline expired",
            grpc.StatusCode.DEADLINE_EXCEEDED,
        )
        return entry

    def _validate_destination(self, kind, request, expected_host):
        """Verify that a receiver's ZMQ or Mooncake destination matches the frozen Prefill host."""
        if kind == "register":
            require(
                self.backend.encoder.transfer_backend == "zmq_to_scheduler",
                "unexpected ZMQ receiver",
            )
            destination = request.get("receive_url")
            require(isinstance(destination, str) and bool(destination), "invalid receiver address")
            addr = urlsplit("//" + destination)
            require(
                (addr.hostname or "").lower() == expected_host.lower()
                and bool(addr.port)
                and not (
                    addr.username or addr.password or addr.path or addr.query or addr.fragment
                ),
                "receiver differs from frozen P host",
            )
            return destination
        require(self.backend.encoder.transfer_backend == "mooncake", "unexpected Mooncake receiver")
        destination = (request.get("prefill_host"), request.get("embedding_port"))
        require(
            isinstance(destination[0], str)
            and destination[0].lower() == expected_host.lower()
            and type(destination[1]) is int
            and 0 < destination[1] <= 65535,
            "receiver differs from frozen P host",
        )
        return destination

    async def facade(self, kind, request):
        """Handle one P->E HTTP facade request (``metadata``, ``register``, or ``send``)."""
        entry = await self._wait_entry(request.get("req_id"))
        from sglang.srt.disaggregation.encoder import server as native
        from sglang.srt.disaggregation.encoder.runtime import send_staged_embedding

        if kind == "metadata":
            require(request.get("part_idx") == entry.part_idx, "invalid part index")
            with entry.retain():
                try:
                    metadata = await self._receiver_control(
                        entry,
                        asyncio.wait_for(
                            native.meta_registry.wait(entry.rid),
                            max(0, entry.deadline - time.monotonic()),
                        ),
                    )
                except asyncio.TimeoutError as exc:  # noqa: UP041 - Python 3.10
                    raise Rejected(
                        grpc.StatusCode.DEADLINE_EXCEEDED,
                        f"native metadata expired for {entry.rid}",
                    ) from exc
            require(
                metadata and not metadata.get("error"),
                "native preprocessing failed",
                grpc.StatusCode.INTERNAL,
            )
            response = {"req_id": entry.rid, "part_idx": entry.part_idx, **metadata}
            identities_map = getattr(self.backend.encoder, "_smg_req_item_identities", None)
            if isinstance(identities_map, dict) and entry.rid in identities_map:
                response["item_identities"] = identities_map[entry.rid]
            return response

        count = request.get("receive_count")
        require(
            type(count) is int and 0 < count <= self.config["max_receivers"],
            "invalid native receive count",
        )
        require(entry.receivers in (None, count), "native receive count changed")
        destination = self._validate_destination(kind, request, entry.prefill_host)
        key = (kind, destination)
        if key in entry.sends:
            old_request, task = entry.sends[key]
            require(
                request == old_request,
                "conflicting duplicate native receive call",
                grpc.StatusCode.ALREADY_EXISTS,
            )
            return await asyncio.shield(task)
        require(
            len(entry.sends) < count,
            "too many native destinations",
            grpc.StatusCode.RESOURCE_EXHAUSTED,
        )
        entry.receivers = count

        async def run():
            with entry.retain():
                if kind == "register":
                    await self._receiver_control(
                        entry,
                        self.backend.encoder.register_embedding_destinations(
                            entry.rid, count, [destination]
                        ),
                    )
                else:
                    sent = await send_staged_embedding(
                        self.backend.encoder, request, release_without_count=False
                    )
                    require(sent, "native embedding unavailable", grpc.StatusCode.INTERNAL)
                    entry.destinations.add(destination)
                    if len(entry.destinations) == entry.receivers:
                        entry.delivered.set()
            return None

        task = asyncio.create_task(run())
        entry.sends[key] = (dict(request), task)
        return await asyncio.shield(task)

    def forget(self, rid):
        """Wake early receiver waiters when Rust fails a request before dispatching execute."""
        if rid not in self.entries:
            self._mark_abandoned(rid)

    def _wake_abandoned_sends(self, rid):
        """Break _wait_for_embedding stalls if a request is abandoned before encoding stages."""
        req_states = getattr(self.backend.encoder, "req_states", None)
        state = req_states.get(rid) if isinstance(req_states, dict) else None
        if state is not None and getattr(state, "active_encodes", 0) == 0:
            ready = getattr(state, "embedding_ready", None)
            if ready is not None and not ready.is_set():
                ready.set()

    async def cancel(self, rid):
        """Cancel an active or not-yet-arrived encoder request and wake abandoned send waiters."""
        entry = self.entries.get(rid)
        if entry is None:
            self._mark_abandoned(rid)
            return
        entry.abort_requested = True
        entry.closing.cancel()
        self._wake_abandoned_sends(rid)
        if entry.cleanup is None:
            with entry.retain(cancelling=True):
                await self.backend.encoder.abandon_request(rid)

    def _reserve_cpu_staging(self, modality, tokens, artifact, pinned=None):
        """Account for host staging output; Mooncake's GPU allocation stays native."""
        encoder = self.backend.encoder
        if self.reserve_cpu is None:
            return None
        if pinned is None and isinstance(artifact, dict):
            pinned = artifact.get("pinned_embeddings", ())
        # A pinned host cache hit can outlive eviction of its entry.
        host_bytes = _distinct_host_tensor_bytes(pinned or ())
        if encoder.transfer_backend != "mooncake":
            size = tokens * encoder._embedding_dims[modality] * encoder._element_size
            # One fused tensor per TP rank plus an independently held rank-zero slice.
            host_bytes += size * (_resolve_encoder_tp_size(encoder) + 1)
        try:
            return self.reserve_cpu(host_bytes) if host_bytes else None
        except (MemoryError, OverflowError) as exc:
            raise Rejected(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc)) from exc

    async def execute(self, command, artifact):
        """Run one Rust-dispatched encode command through SGLang's encoder pipeline and await delivery."""
        from sglang.srt.disaggregation.encoder.runtime import execute_encode_pipeline

        try:
            from sglang.srt.managers.req_types import Modality
        except ImportError:
            from sglang.srt.managers.schedule_batch import Modality

        rid = command["rid"]
        require(rid and rid not in self.entries, "duplicate or empty native operation")
        remaining = command["remaining_ms"] / 1000
        require(0 < remaining <= 122, "invalid native deadline")
        modality_str = command.get("modality", "image")
        num_parts, part_idx = command.get("num_parts", 1), command.get("part_idx", 0)
        item_count = command.get("item_count", command.get("image_count", 0))
        max_parts = max(2, int(self.config.get("max_images", 1024)))
        require(type(num_parts) is int and 1 <= num_parts <= max_parts, "invalid native part count")
        require(type(part_idx) is int and 0 <= part_idx < num_parts, "invalid native part index")
        require(
            isinstance(modality_str, str) and modality_str.lower() in ("image", "video"),
            "unsupported native modality",
        )
        modality = (
            Modality.from_str(modality_str)
            if hasattr(Modality, "from_str")
            else getattr(Modality, modality_str.upper())
        )

        artifact_v2 = command.get("artifact_v2")
        shm_name = None
        encoder = self.backend.encoder
        use_side_pinned = _resolve_encoder_tp_size(encoder) > 1
        pinned_map = getattr(encoder, "_smg_req_pinned_embeddings", None)
        if use_side_pinned and not isinstance(pinned_map, dict):
            pinned_map = {}
            encoder._smg_req_pinned_embeddings = pinned_map
        native_pin_keys = []
        native_pin_cache = _active_item_cache(encoder)
        pinned = None
        first_item = None

        def _release_native_pins(*, drop_refs=False, clear_list=False):
            nonlocal artifact_v2, pinned, first_item
            if (drop_refs or clear_list) and use_side_pinned and isinstance(pinned_map, dict):
                pinned_map.pop(rid, None)
            if clear_list:
                if isinstance(artifact_v2, dict):
                    artifact_v2.pop("pinned_embeddings", None)
                if isinstance(pinned, list):
                    pinned.clear()
            if drop_refs or clear_list:
                artifact_v2 = None
                pinned = None
                first_item = None
            if native_pin_keys and native_pin_cache is not None:
                native_pin_cache.unpin_keys(native_pin_keys)
                native_pin_keys.clear()

        try:
            if isinstance(artifact_v2, dict):
                kind = artifact_v2.get("kind")
                pin_out = native_pin_keys if self.reserve_cpu is not None else None
                if kind == "cache_hit":
                    item_keys_hex = artifact_v2.get("item_keys") or []
                    if item_count <= 0 or len(item_keys_hex) != item_count:
                        pinned, evicted = (
                            None,
                            _evicted_with_cache(encoder, item_keys_hex),
                        )
                    else:
                        pinned, evicted = _pin_cached_embeddings(
                            encoder,
                            item_keys_hex,
                            pin_keys=pin_out,
                            expected_token_counts=artifact_v2.get("token_counts"),
                        )
                    if pinned is None:
                        return {"released": True, "cache_miss": True, "cache_evicted": evicted}
                    if not use_side_pinned:
                        artifact_v2 = {**artifact_v2, "pinned_embeddings": pinned}
                    elif "pinned_embeddings" in artifact_v2:
                        artifact_v2 = {
                            k: v for k, v in artifact_v2.items() if k != "pinned_embeddings"
                        }
                elif kind == "partial_cache_hit":
                    shm_name = artifact_v2.get("shm_name")
                    if modality_str.lower() != "image":
                        if shm_name is not None:
                            _unlink_shm_best_effort(shm_name)
                        raise Rejected(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "partial_cache_hit artifact is supported for images only",
                        )
                    hit_indices = artifact_v2.get("hit_indices")
                    miss_indices = artifact_v2.get("miss_indices")
                    item_keys_hex = artifact_v2.get("item_keys") or []
                    try:
                        _validate_partial_indices(hit_indices, miss_indices, item_count)
                    except ValueError as exc:
                        if shm_name is not None:
                            _unlink_shm_best_effort(shm_name)
                        raise Rejected(grpc.StatusCode.INVALID_ARGUMENT, str(exc)) from exc
                    if len(item_keys_hex) != len(hit_indices):
                        if shm_name is not None:
                            _unlink_shm_best_effort(shm_name)
                        raise Rejected(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "invalid managed partial_cache_hit item_keys",
                        )
                    pinned, evicted = _pin_cached_embeddings(
                        encoder,
                        item_keys_hex,
                        pin_keys=pin_out,
                        expected_token_counts=artifact_v2.get("token_counts"),
                    )
                    if pinned is None:
                        if shm_name is not None:
                            _unlink_shm_best_effort(shm_name)
                        return {"released": True, "cache_miss": True, "cache_evicted": evicted}
                    if not use_side_pinned:
                        artifact_v2 = {**artifact_v2, "pinned_embeddings": pinned}
                        if shm_name is None:
                            artifact_v2["inline_pixels"] = artifact
                    else:
                        if "pinned_embeddings" in artifact_v2:
                            artifact_v2 = {
                                k: v for k, v in artifact_v2.items() if k != "pinned_embeddings"
                            }
                        if shm_name is None:
                            artifact_v2 = {**artifact_v2, "inline_pixels": artifact}
                elif kind == "compact":
                    shm_name = artifact_v2.get("shm_name")
                    if shm_name is None:
                        artifact_v2 = {**artifact_v2, "inline_pixels": artifact}

            entry = NativeEntry(
                time.monotonic() + remaining,
                rid,
                prefill_host=command["prefill_host"],
                part_idx=part_idx,
                shm_name=shm_name,
            )
            self.abandoned.pop(rid, None)
            self.entries[rid] = entry
        except BaseException as exc:
            _release_native_pins(clear_list=True)
            if shm_name is not None and rid not in self.entries:
                _unlink_shm_best_effort(shm_name)
            if (
                isinstance(exc, Exception)
                and not isinstance(exc, Rejected)
                and rid not in self.entries
            ):
                try:
                    self._mark_abandoned(rid)
                except MemoryError:
                    self._wake_waiters(rid, "abandoned")
                receipt = {"released": True, "error": _err(exc)}
                if isinstance(exc, MemoryError):
                    receipt["resource_exhausted"] = True
                return receipt
            raise
        error = None
        resource_exhausted = False
        try:
            try:
                self._wake_waiters(rid, "registered")
                with _encoder_trace_span(rid, modality_str, command.get("trace_headers")):
                    try:
                        tokens = command["embedding_tokens"]
                        require(type(tokens) is int and tokens > 0, "invalid embedding token count")
                        require(
                            type(item_count) is int and item_count > 0, "invalid native item count"
                        )
                        entry.staging_memory = self._reserve_cpu_staging(
                            modality, tokens, artifact_v2, pinned=pinned
                        )
                        _release_native_pins()
                    except BaseException:
                        _release_native_pins(clear_list=True)
                        raise
                    first_item = (
                        {ARTIFACT_V2_KEY: artifact_v2}
                        if isinstance(artifact_v2, dict)
                        else {ARTIFACT_KEY: artifact}
                    )
                    native = {
                        "req_id": rid,
                        "num_parts": num_parts,
                        "part_idx": part_idx,
                        "modality": modality_str,
                        "mm_items": [first_item, *([None] * (item_count - 1))],
                    }
                    send_sockets = getattr(self.backend, "send_sockets", None)
                    pipeline_kwargs = (
                        {"send_sockets": send_sockets} if send_sockets is not None else {}
                    )
                    with entry.retain():
                        video_store = video_rid = None
                        try:
                            if modality_str.lower() == "video":
                                mod_name = getattr(modality, "name", modality_str.upper())
                                video_store, video_rid = _register_ephemeral_video_interest(
                                    encoder, mod_name, artifact_v2, item_count, rid
                                )
                            if use_side_pinned and pinned is not None:
                                pinned_map[rid] = pinned
                            await execute_encode_pipeline(
                                encoder, self.submitter, native, **pipeline_kwargs
                            )
                        finally:
                            if video_store is not None and video_rid is not None:
                                video_store.release(video_rid)
                            # A native scheduler may retain its last PendingRequest while idle.
                            native.pop("mm_items", None)
                            if use_side_pinned and isinstance(pinned_map, dict):
                                pinned_map.pop(rid, None)
                    if self.backend.encoder.transfer_backend == "mooncake":
                        try:
                            await self._receiver_control(
                                entry,
                                asyncio.wait_for(
                                    entry.delivered.wait(),
                                    max(0, entry.deadline - time.monotonic()),
                                ),
                            )
                        except asyncio.TimeoutError as exc:  # noqa: UP041 - Python 3.10
                            raise Rejected(
                                grpc.StatusCode.DEADLINE_EXCEEDED,
                                f"native embedding delivery expired for {rid}",
                            ) from exc
                    require(not entry.abort_requested, "native operation cancelled")
            except BaseException:
                if native_pin_keys:
                    _release_native_pins(clear_list=True)
                raise
        except (Exception, asyncio.CancelledError) as exc:
            resource_exhausted = (
                isinstance(exc, Rejected) and exc.code == grpc.StatusCode.RESOURCE_EXHAUSTED
            )
            error = _err(exc)
        _release_native_pins(drop_refs=True)
        receipt = await self._finish(entry, error)
        if resource_exhausted and receipt["released"]:
            receipt["resource_exhausted"] = True
        return receipt

    async def _finish(self, entry, error):
        """Drain active facade users, release native staged memory, and emit a release receipt."""
        from sglang.srt.disaggregation.encoder.server import meta_registry

        rid = entry.rid
        entry.cleanup = asyncio.current_task()
        entry.closing.cancel()
        if error:
            try:
                await meta_registry.publish(rid, 0, 0, 0, error=error)
            except Exception as exc:
                error = _err(exc)
        cache_resident = None
        cache_evicted = None
        req_identities = None

        async def _wait_idle():
            if entry.active:
                await entry.idle.wait()

        try:
            self._wake_abandoned_sends(rid)
            req_identities = await _release_rank0_request(
                self.backend.encoder,
                rid,
                after_abandon=_wait_idle,
            )
        except Exception as exc:
            return {"released": False, "error": _err(exc)}
        finally:
            if entry.shm_name is not None:
                _unlink_shm_best_effort(entry.shm_name)
                entry.shm_name = None
        encoder = self.backend.encoder
        unconfirmed_all = getattr(encoder, "_smg_unconfirmed_all", False)
        unconfirmed_rids = getattr(encoder, "_smg_unconfirmed_rids", None)
        fallback_rids = getattr(encoder, "_smg_unconfirmed_fallback_rids", None)
        in_fallback = (
            rid == fallback_rids
            if isinstance(fallback_rids, str)
            else (fallback_rids is not None and rid in fallback_rids)
        )
        if (
            unconfirmed_all
            or (isinstance(unconfirmed_rids, set) and rid in unconfirmed_rids)
            or in_fallback
        ):
            if isinstance(unconfirmed_rids, set):
                unconfirmed_rids.discard(rid)
            if entry.staging_memory is not None:
                _pin_unconfirmed_copy_refs(
                    entry.staging_memory, reason="unconfirmed request release"
                )
            entry.sends.clear()
            entry.staging_memory = None
            del self.entries[rid]
            return {
                "released": False,
                "error": error or "unconfirmed device copy during embedding assembly",
            }
        entry.sends.clear()
        entry.staging_memory = None
        cache = getattr(encoder, "_smg_item_cache", None)
        try:
            if cache is not None:
                track = error is None and bool(req_identities) and cache.max_bytes > 0
                req_key_bytes = [bytes.fromhex(k) for k in req_identities] if track else None
                if track:
                    wait_fn = getattr(cache, "wait_inflight", None)
                    if callable(wait_fn):
                        deadline = getattr(entry, "deadline", None)
                        budget = (
                            0.25
                            if deadline is None
                            else min(0.25, deadline - time.monotonic() - 0.25)
                        )
                        if budget > 0:
                            await wait_fn(req_key_bytes, timeout=budget)
                snapshot_fn = getattr(cache, "snapshot_feedback", None)
                if callable(snapshot_fn):
                    evicted, res_flags = snapshot_fn(req_key_bytes)
                    cache_evicted = evicted or None
                    if res_flags and any(res_flags):
                        cache_resident = [
                            k if ok else None for k, ok in zip(req_identities, res_flags)
                        ]
                else:
                    cache_evicted = cache.drain_evictions() or None
                    if track:
                        resident = [
                            k if cache.contains(kb) else None
                            for k, kb in zip(req_identities, req_key_bytes)
                        ]
                        if any(resident):
                            cache_resident = resident
        finally:
            self.entries.pop(rid, None)
        receipt = {"released": True, "error": error}
        if cache_resident is not None:
            receipt["cache_resident"] = cache_resident
        if cache_evicted is not None:
            receipt["cache_evicted"] = cache_evicted
        return receipt

    def close(self):
        """Mark the encoder shutting down and wake all pending receiver waiters."""
        self.closed = True
        if (
            store := _get_ephemeral_video_store(getattr(self.backend, "encoder", None))
        ) is not None:
            store.clear()
        for rid in list(self.waiters):
            self._wake_waiters(rid, "closed")
        self.waiters.clear()

    async def dispatch(self, command, artifact):
        """Route one IPC command from Rust (`execute`, `cancel`, `forget`, or `ping`)."""
        operation = command["operation"]
        if operation == "execute":
            return await self.execute(command, artifact)
        if operation == "cancel":
            await self.cancel(command["rid"])
            return None
        if operation == "forget":
            self.forget(command["rid"])
            return None
        if operation == "ping":
            return {"pong": True}
        raise ValueError("unknown native encoder operation")


def _encoder_metrics_enabled(config):
    """Return True when native encoder metrics were initialized or enabled in config."""
    explicit = config.get("enable_metrics")
    if explicit is not None:
        return bool(explicit)
    srv_mod = sys.modules.get("sglang.srt.disaggregation.encoder.server")
    return getattr(srv_mod, "encoder_metrics_collector", None) is not None


def _render_encoder_metrics():
    """Serialize encoder Prometheus metrics off the asyncio event loop.

    Lazy-imports ``prometheus_client`` so importing this module never pins
    Prometheus storage mode before SGLang sets ``PROMETHEUS_MULTIPROC_DIR``.
    """
    try:
        from prometheus_client import (
            CONTENT_TYPE_LATEST,
            REGISTRY,
            CollectorRegistry,
            generate_latest,
            multiprocess,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "prometheus_client":
            return None, None
        raise

    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR") or os.environ.get(
        "prometheus_multiproc_dir"
    )
    if multiproc_dir:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    else:
        registry = REGISTRY
    return generate_latest(registry), CONTENT_TYPE_LATEST


async def _start_http_facade(owner, config):
    """Serve P->E receiver HTTP routes and optional Prometheus ``/metrics`` on the native loop."""
    from aiohttp import web

    host, port_str = config["http_listen"].rsplit(":", 1)
    host = host.strip("[]")
    max_body = min(
        config.get("max_http_body_bytes", MAX_RECEIVER_HTTP_BODY_BYTES),
        MAX_RECEIVER_HTTP_BODY_BYTES,
    )
    slots = asyncio.Semaphore(config.get("max_http_connections", 2320))

    async def handle_route(request):
        kind = _ROUTES.get(request.match_info["route"])
        if kind is None:
            return web.json_response(
                {"message": "unsupported native receiver operation"}, status=404
            )
        if slots.locked():
            return web.json_response({"message": "native HTTP capacity full"}, status=429)
        async with slots:
            try:
                raw = await asyncio.wait_for(request.read(), 10.0)
            except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
                return web.json_response({"message": "control request body timeout"}, status=408)
            if len(raw) > max_body:
                return web.json_response({"message": "control request too large"}, status=413)
            try:
                payload = json.loads(raw)
                require(isinstance(payload, dict), "invalid receiver request payload")
                result = await owner.facade(kind, payload)
                return web.json_response({"status": "ok"} if result is None else result)
            except Rejected as err:
                return web.json_response(
                    {"message": str(err)},
                    status=int(_HTTP_STATUS.get(err.code, HTTPStatus.BAD_REQUEST)),
                )
            except (json.JSONDecodeError, ValueError) as err:
                return web.json_response({"message": _err(err)}, status=400)
            except Exception as err:
                return web.json_response({"message": _err(err)}, status=500)

    app = web.Application(client_max_size=max_body + 1024)
    app.router.add_post("/{route}", handle_route)
    if _encoder_metrics_enabled(config):
        metrics_slots = threading.BoundedSemaphore(_MAX_CONCURRENT_METRICS_SCRAPES)

        def _finish_scrape(fut):
            try:
                if not fut.cancelled():
                    fut.exception()
            finally:
                metrics_slots.release()

        async def handle_metrics(_request):
            if not metrics_slots.acquire(blocking=False):
                return web.Response(
                    text="metrics scrape capacity full\n",
                    status=429,
                    headers={"Retry-After": "1"},
                )
            loop = asyncio.get_running_loop()
            loop_thread = threading.get_ident()
            gate = threading.Event()
            aborted = False

            def _run_scrape():
                if threading.get_ident() != loop_thread:
                    gate.wait()
                if aborted:
                    return (500, None, None)
                try:
                    body, content_type = _render_encoder_metrics()
                except (ValueError, OSError) as exc:
                    logger.warning("Failed to collect encoder metrics: %s", str(exc))
                    return (503, None, None)
                except Exception as exc:
                    logger.warning("Failed to render encoder metrics: %s", exc, exc_info=exc)
                    return (500, None, None)
                if body is None:
                    return (501, None, None)
                return (200, body, content_type)

            try:
                scrape_future = loop.run_in_executor(None, _run_scrape)
            except BaseException:
                aborted = True
                gate.set()
                metrics_slots.release()
                raise
            scrape_future.add_done_callback(_finish_scrape)
            gate.set()
            status, body, content_type = await asyncio.shield(scrape_future)
            if status == 200:
                return web.Response(body=body, headers={"Content-Type": content_type})
            if status == 501:
                return web.Response(text="prometheus_client is not installed\n", status=501)
            if status == 503:
                return web.Response(text="encoder metrics unavailable\n", status=503)
            return web.Response(text="failed to render encoder metrics\n", status=500)

        app.router.add_get("/metrics", handle_metrics)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, int(port_str)).start()
    return runner


async def serve_native(config, backend, reserve_cpu=None):
    """Run Python HTTP receiver facade and Rust execute/cancel IPC loop together."""
    import zmq
    import zmq.asyncio

    owner = NativeEncoder(config, backend, reserve_cpu)
    runner = await _start_http_facade(owner, config) if config.get("http_listen") else None
    context = zmq.asyncio.Context()
    commands, events = context.socket(zmq.PULL), context.socket(zmq.PUSH)
    commands.setsockopt(zmq.LINGER, 0)
    events.setsockopt(zmq.LINGER, 0)
    commands.connect(config["native_commands"])
    events.connect(config["native_events"])
    tasks = set()
    stopping = asyncio.get_running_loop().create_future()

    async def publish(reply):
        if stopping.done():
            return
        sending = events.send_json(reply)
        if sending.done():
            await sending
            return
        try:
            await asyncio.wait((sending, stopping), return_when=asyncio.FIRST_COMPLETED)
            if sending.done():
                await sending
        finally:
            sending.cancel()

    async def handle(frames):
        if stopping.done():
            frames.clear()
            return
        command = json.loads(frames[0])
        sequence = command.get("sequence")
        reply = {"sequence": sequence} if sequence is not None else None
        try:
            result = await owner.dispatch(command, frames[1] if len(frames) == 2 else b"")
            if reply is not None:
                reply["result"] = result
        except (Exception, asyncio.CancelledError) as error:
            if reply is not None:
                reply["error"] = _err(error)
                if isinstance(error, Rejected):
                    reply["error_code"] = error.code.value[0]
                elif isinstance(error, asyncio.CancelledError):
                    reply["error_code"] = 1
                elif isinstance(error, (TimeoutError, asyncio.TimeoutError)):
                    reply["error_code"] = 4
        frames.clear()
        if reply is not None:
            await publish(reply)

    try:
        # Signal Rust readiness only after HTTP facade is listening and both IPC sockets are connected.
        await publish({"ready": True, "heartbeat": True})
        while True:
            frames = await commands.recv_multipart()
            if not 1 <= len(frames) <= 2 or len(frames[0]) > config["max_control_bytes"]:
                raise ValueError("invalid native encoder control frames")
            if len(frames) == 2 and len(frames[1]) > config["max_artifact_bytes"]:
                raise ValueError("native encoder artifact too large")
            task = asyncio.create_task(handle(frames))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        stopping.set_result(None)
        owner.close()
        deadline = asyncio.get_running_loop().time() + config.get("shutdown_timeout_seconds", 30)

        def remaining():
            return max(0.0, deadline - asyncio.get_running_loop().time())

        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(owner.cancel(rid) for rid in list(owner.entries)), return_exceptions=True
                ),
                timeout=remaining(),
            )
            if tasks:
                await asyncio.wait_for(
                    asyncio.shield(asyncio.gather(*tasks, return_exceptions=True)),
                    timeout=remaining(),
                )
        except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout=0.5)
        finally:
            if runner is not None:
                try:
                    await asyncio.wait_for(runner.cleanup(), timeout=max(0.05, remaining()))
                except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
                    pass
            item_cache = getattr(backend.encoder, "_smg_item_cache", None)
            staging_pool = getattr(backend.encoder, "_smg_mooncake_staging_pool", None)
            try:
                if (store := _get_ephemeral_video_store(backend.encoder)) is not None:
                    store.clear()
                if callable(getattr(item_cache, "close", None)):
                    try:
                        closed_ok = item_cache.close(wait=True, timeout=min(0.25, remaining()))
                    except TypeError:
                        closed_ok = item_cache.close(wait=False)
                    if closed_ok is False:
                        logger.warning(
                            "Item-cache D2H worker did not finish within shutdown timeout"
                        )
            finally:
                try:
                    if staging_pool is not None:
                        staging_pool.close()
                finally:
                    commands.close()
                    events.close()
                    context.term()
