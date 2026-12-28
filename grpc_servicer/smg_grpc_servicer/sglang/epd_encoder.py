"""Native encoder batch, HTTP receiver facade, and ownership behind Rust E control."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import mmap
import os
import struct
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import urlsplit

import grpc

logger = logging.getLogger(__name__)

ARTIFACT_KEY = "__smg_rust_encoder_artifact_v1"
ARTIFACT_V2_KEY = "__smg_rust_encoder_artifact_v2"
_EPD_SHM_PREFIX = "smg-epd-"
_EPD_SHM_DIR = "/dev/shm"
MAX_RECEIVER_HTTP_BODY_BYTES = 256 * 1024
_MAX_CONCURRENT_METRICS_SCRAPES = 2
MAX_ABANDONED_RIDS = 4096
ABANDONED_TTL_SECONDS = 125.0
_DEFAULT_ITEM_CACHE_MB = 16384
_D2H_BOUNCE_BYTES = 32 * 1024 * 1024
ITEM_CACHE_MB_ENV = "SMG_SGLANG_ENCODER_ITEM_CACHE_MB"
_DEFAULT_MOONCAKE_POOL_MB = 2048
_MIN_AUTO_MOONCAKE_POOL_FREE_BYTES = 256 * 1024 * 1024
_STAGING_POOL_WARN_INTERVAL_SECONDS = 60.0
_STAGING_POOL_POLL_INTERVAL_SECONDS = 0.005
_STAGING_POOL_MAX_QUERY_RETRIES = 3
_STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS = 0.05
MOONCAKE_POOL_MB_ENV = "SMG_SGLANG_ENCODER_MOONCAKE_POOL_MB"
_PINNED_FAILED_SLABS_LOCK = threading.RLock()
_PINNED_FAILED_SLABS = []
_PINNED_UNCONFIRMED_COPY_REFS_LOCK = threading.RLock()
_PINNED_UNCONFIRMED_COPY_REFS = []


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


_UNCONFIRMED_RID_TYPES = (str, tuple)


def _pin_unconfirmed_copy_refs(refs, *, encoder=None, batch_rids=(), reason="device sync failure"):
    """Retain buffers/reservations whose device copy or MR release could not be confirmed."""
    pin_err = id_err = None
    try:
        with _PINNED_UNCONFIRMED_COPY_REFS_LOCK:
            _PINNED_UNCONFIRMED_COPY_REFS.append(refs)
    except BaseException as err:
        pin_err = err
    if encoder is not None and batch_rids:
        try:
            unconfirmed_rids = getattr(encoder, "_smg_unconfirmed_rids", None)
            if not isinstance(unconfirmed_rids, set):
                unconfirmed_rids = set()
                encoder._smg_unconfirmed_rids = unconfirmed_rids
            for rid in batch_rids:
                if isinstance(rid, str) and rid:
                    unconfirmed_rids.add(rid)
        except BaseException as err:
            id_err = err
            try:
                cur = getattr(encoder, "_smg_unconfirmed_fallback_rids", None)
                if cur is None and isinstance(batch_rids, _UNCONFIRMED_RID_TYPES):
                    encoder._smg_unconfirmed_fallback_rids = batch_rids
                elif cur is not batch_rids and cur != batch_rids:
                    encoder._smg_unconfirmed_all = True
            except Exception:
                try:
                    encoder._smg_unconfirmed_all = True
                except Exception:
                    pass
    if pin_err is not None:
        raise pin_err
    if id_err is not None:
        raise id_err
    logger.warning("Pinned unconfirmed encoder copy buffers/reservations after %s", reason)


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
    """Return the active TP=1 per-item embedding cache for ``encoder``, or ``None``."""
    budget_bytes = _encoder_item_cache_budget_bytes(encoder)
    if budget_bytes <= 0 or _resolve_encoder_tp_size(encoder) != 1:
        return None
    return getattr(encoder, "_smg_item_cache", None)


def _evicted_with_cache(encoder, missing_keys):
    """Combine missing key strings with any pending evictions drained from the active cache."""
    evicted = [k for k in missing_keys if isinstance(k, str)]
    cache = _active_item_cache(encoder)
    if cache is not None:
        evicted.extend(cache.drain_evictions())
    return evicted


def _pin_cached_embeddings(encoder, item_keys_hex, *, pin_keys=None):
    """Pin cached host embeddings for ``item_keys_hex``, or return evicted keys on any miss."""
    cache = _active_item_cache(encoder)
    if cache is None or not item_keys_hex:
        return None, _evicted_with_cache(encoder, item_keys_hex)
    can_pin = pin_keys is not None and callable(getattr(cache, "unpin_keys", None))
    pinned = []
    missing = []
    acquired = []
    try:
        for key_hex in item_keys_hex:
            if not isinstance(key_hex, str):
                missing.append(key_hex)
                continue
            try:
                key_bytes = bytes.fromhex(key_hex)
            except ValueError:
                missing.append(key_hex)
                continue
            tensor = cache.get(key_bytes, pin=True) if can_pin else cache.get(key_bytes)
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
            return None, evicted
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
            else (self.tp_size == 1 and _item_cache_budget_bytes() > 0)
        )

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
                    req_pinned = art_v2.get("pinned_embeddings") or []
                    item_count = len(grid_rows)
                    if (
                        item_count != len(request["mm_items"])
                        or len(item_keys_hex) != item_count
                        or len(token_counts) != item_count
                        or len(req_pinned) != item_count
                    ):
                        raise ValueError("invalid managed cache_hit artifact layout")
                    grid = torch.tensor(grid_rows, dtype=torch.int64)
                    if grid.ndim != 2 or grid.shape[1] != 3:
                        raise ValueError("invalid Rust media grid")
                    req_keys = [bytes.fromhex(k) for k in item_keys_hex]
                    grids.append(grid)
                    counts.extend(int(c) for c in token_counts)
                    pinned_embs.extend(req_pinned)
                    items_per_req.append(item_count)
                    req_id = request.get("req_id")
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
                    hit_pinned = art_v2.get("pinned_embeddings") or []
                    hit_count = len(hit_indices)
                    if (
                        len(hit_keys_hex) != hit_count
                        or len(hit_grid_rows) != hit_count
                        or len(hit_token_counts) != hit_count
                        or len(hit_pinned) != hit_count
                        or any(not isinstance(k, str) for k in hit_keys_hex)
                        or any(type(c) is not int or c <= 0 for c in hit_token_counts)
                        or any(
                            not isinstance(row, (list, tuple)) or len(row) != 3
                            for row in hit_grid_rows
                        )
                    ):
                        raise ValueError("invalid managed partial_cache_hit artifact layout")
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
                        for row_idx, (rust_hash, row) in enumerate(zip(item_hashes, grid_rows)):
                            item_spg = None
                            if spg_tensor is not None:
                                item_spg = (
                                    spg_tensor[row_idx : row_idx + 1]
                                    if len(spg_tensor) == len(grid_rows)
                                    else spg_tensor
                                )
                            item_ts = (
                                batch_video_timestamps[row_idx]
                                if batch_video_timestamps is not None
                                else None
                            )
                            req_keys.append(
                                _derive_item_key_from_rust_hash(
                                    self.stable_identity_ns,
                                    modality.name,
                                    rust_hash,
                                    row,
                                    item_spg,
                                    item_ts,
                                    batch_video_timestamps is not None,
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
                    full_pinned = [None] * expected_items
                    full_keys = (
                        [None] * expected_items
                        if (req_keys_valid and len(req_keys) == item_count)
                        else None
                    )
                    for pos, orig_idx in enumerate(hit_indices):
                        full_grid_rows[orig_idx] = hit_grid_rows[pos]
                        full_counts[orig_idx] = int(hit_token_counts[pos])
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
                    pinned_embs.extend(full_pinned)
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
            if not all_keys_valid or len(all_keys) != len(counts):
                raise ValueError("cannot fuse cache-hit requests with items lacking valid keys")
            result._smg_pinned_embeddings = pinned_embs
            if has_pixels:
                result._smg_pixel_item_indices = pixel_item_indices
                if v41_items:
                    result._smg_pixel_mm_items = v41_items
                    result._smg_v41_output_cls = self._v41_output_cls
        return result, items_per_req


_SGLANG_CACHE_MB_ENV = "SGLANG_VLM_CACHE_SIZE_MB"


def _parse_non_negative_int_env(env_name, raw):
    """Parse a non-negative integer MB env var, rejecting negative or non-integer values."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{env_name} must be a non-negative integer, got {raw!r}")
    return value


def _item_cache_budget_bytes():
    """Return configured per-item encoder cache budget in bytes, or 0 when disabled.

    Validates ``SMG_SGLANG_ENCODER_ITEM_CACHE_MB`` strictly when set; when unset, honors
    ``SGLANG_VLM_CACHE_SIZE_MB`` if set, or derives a container-safe default bounded by
    1/16 of available container/host RAM (1/8 of the 50% encoder context budget, capped at
    ``_DEFAULT_ITEM_CACHE_MB``).
    """
    raw = os.environ.get(ITEM_CACHE_MB_ENV)
    if raw is not None:
        return _parse_non_negative_int_env(ITEM_CACHE_MB_ENV, raw.strip()) * 1024 * 1024
    sglang_raw = os.environ.get(_SGLANG_CACHE_MB_ENV)
    if sglang_raw is not None and sglang_raw.strip() != "":
        return _parse_non_negative_int_env(_SGLANG_CACHE_MB_ENV, sglang_raw.strip()) * 1024 * 1024
    default_bytes = _DEFAULT_ITEM_CACHE_MB * 1024 * 1024
    from .epd_launcher import available_memory_bytes

    mem_bytes = available_memory_bytes()
    if mem_bytes is not None and mem_bytes > 0:
        return min(default_bytes, mem_bytes // 16)
    return default_bytes


def _encoder_item_cache_budget_bytes(encoder):
    """Return the startup-resolved per-item cache budget cached on ``encoder``."""
    cached = getattr(encoder, "_smg_item_cache_budget_bytes", None)
    if cached is not None:
        return cached
    budget = _item_cache_budget_bytes()
    encoder._smg_item_cache_budget_bytes = budget
    return budget


def _distinct_host_tensor_bytes(tensors):
    """Count each live CPU tensor once when a request can retain it past eviction."""
    unique = {id(t): t for t in tensors if t is not None and t.device.type == "cpu"}
    return sum(t.nbytes for t in unique.values())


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


def _resolve_inflight_future(fut):
    if not fut.done():
        fut.set_result(None)


def _wake_inflight_waiters(waiters):
    for loop, fut in waiters:
        try:
            loop.call_soon_threadsafe(_resolve_inflight_future, fut)
        except Exception:
            pass


class PerItemEmbeddingCache:
    """Thread-safe LRU cache keyed by per-item preprocessed image features."""

    def __init__(self, max_bytes, *, max_inflight_batches=4):
        """Initialize the LRU embedding cache with a byte capacity cap."""
        self.max_bytes = max(0, int(max_bytes))
        self.current_bytes = 0
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self._d2h_cond = threading.Condition(self._lock)
        self._d2h_queue = deque()
        self._d2h_thread = None
        self._pending_evictions = []
        self._pinned_keys = {}
        self._inflight = {}
        self._inflight_waiters = {}
        self._inflight_batches = self._generation = self._async_evictions = 0
        self._max_inflight_batches = max(1, int(max_inflight_batches))
        self._closed = self._d2h_bounce_failed = self._d2h_quarantined = False
        self._d2h_bounce = self._d2h_bounce_mem = None
        self.hits = 0
        self.misses = 0
        self.dropped_inserts = 0

    def __len__(self):
        """Return the number of cached item embeddings."""
        with self._lock:
            return len(self._entries)

    def _inflight_bytes_locked(self):
        return sum(dict(self._inflight.values()).values())

    @property
    def inflight_bytes(self):
        """Return bytes currently reserved for in-flight off-loop D2H copies."""
        with self._lock:
            return self._inflight_bytes_locked()

    def contains(self, key):
        """Return whether `key` is resident in the cache."""
        with self._lock:
            return key in self._entries

    def snapshot_feedback(self, keys=None):
        """Atomically drain pending evictions and check residency for ``keys`` under one lock."""
        with self._lock:
            resident = [k in self._entries for k in keys] if keys else None
            evicted, self._pending_evictions = self._pending_evictions, []
            return evicted, resident

    async def wait_inflight(self, keys, timeout=None):
        """Await completion of any in-flight D2H copies for ``keys`` up to ``timeout`` seconds."""
        if not keys or (timeout is not None and timeout <= 0):
            return
        loop = asyncio.get_running_loop()
        pending = []
        try:
            with self._lock:
                if self._closed:
                    return
                seen = set()
                for key in keys:
                    if key not in seen and key in self._inflight:
                        seen.add(key)
                        fut = loop.create_future()
                        pending.append((key, fut))
                        self._inflight_waiters.setdefault(key, []).append((loop, fut))
            if not pending:
                return
            await asyncio.wait_for(
                asyncio.gather(*(fut for _, fut in pending)),
                timeout=timeout,
            )
        except (asyncio.TimeoutError, MemoryError):  # noqa: UP041 - Python 3.10
            return
        finally:
            if pending:
                with self._lock:
                    for key, fut in pending:
                        waiters = self._inflight_waiters.get(key)
                        if waiters:
                            for idx in range(len(waiters) - 1, -1, -1):
                                if waiters[idx][1] is fut:
                                    del waiters[idx]
                            if not waiters:
                                self._inflight_waiters.pop(key, None)

    def get(self, key, *, pin=False):
        """Look up a cached item embedding, mark MRU, and optionally pin against eviction."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            if pin:
                self._pinned_keys[key] = self._pinned_keys.get(key, 0) + 1
            self.hits += 1
            return entry

    def unpin_keys(self, keys):
        """Release eviction pins acquired via ``get(..., pin=True)``."""
        if not keys:
            return
        with self._lock:
            for key in keys:
                n = self._pinned_keys.get(key, 0)
                if n <= 1:
                    self._pinned_keys.pop(key, None)
                else:
                    self._pinned_keys[key] = n - 1

    def _put_locked(self, key, tensor):
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if self._closed or nbytes <= 0 or nbytes > self.max_bytes or key in self._pinned_keys:
            return 0
        prev = self._entries.get(key)
        prev_bytes = int(prev.numel()) * int(prev.element_size()) if prev is not None else 0
        needed = self.current_bytes - prev_bytes + nbytes - self.max_bytes
        to_evict = []
        if needed > 0:
            reclaim = 0
            for k, entry in self._entries.items():
                if k == key or k in self._pinned_keys:
                    continue
                entry_bytes = int(entry.numel()) * int(entry.element_size())
                hex_k = k.hex() if isinstance(k, (bytes, bytearray)) else None
                reclaim += entry_bytes
                to_evict.append((k, entry_bytes, hex_k))
                if reclaim >= needed:
                    break
            if reclaim < needed:
                return 0
        for k, entry_bytes, hex_k in to_evict:
            new_bytes = max(0, self.current_bytes - entry_bytes)
            if hex_k is not None:
                self._pending_evictions.append(hex_k)
            self._entries.pop(k)
            self.current_bytes = new_bytes
        if prev is not None:
            new_bytes = max(0, self.current_bytes - prev_bytes) + nbytes
            self._entries[key] = tensor
            self._entries.move_to_end(key)
            self.current_bytes = new_bytes
        else:
            new_bytes = self.current_bytes + nbytes
            self._entries[key] = tensor
            self.current_bytes = new_bytes
        return len(to_evict)

    def put(self, key, tensor):
        """Insert a tensor into the cache, evicting LRU entries as needed, and return eviction count."""
        with self._lock:
            return self._put_locked(key, tensor)

    def _d2h_worker_loop(self):
        me = threading.current_thread()
        try:
            while True:
                with self._d2h_cond:
                    while not self._d2h_queue and not self._closed and self._d2h_thread is me:
                        if not self._d2h_cond.wait(timeout=30.0):
                            break
                    if self._closed or self._d2h_thread is not me or not self._d2h_queue:
                        if self._d2h_thread is me:
                            self._d2h_thread = None
                        return
                    job = self._d2h_queue.popleft()
                try:
                    job()
                except Exception as exc:
                    logger.warning("Async item-cache D2H worker job failed: %s", _err(exc))
        finally:
            with self._d2h_cond:
                if self._d2h_thread is me:
                    self._d2h_thread = None

    def _copy_to_cpu(self, src, mod, copy_stream, reserve_cpu):
        """Copy one slice to contiguous CPU via reusable pinned bounce or pageable fallback."""
        import torch

        can_sync = callable(getattr(copy_stream, "synchronize", None))
        with self._lock:
            bounce = self._d2h_bounce if can_sync and not self._closed else None
            bounce_mem = self._d2h_bounce_mem if bounce is not None else None
            alloc = can_sync and bounce is None and not (self._closed or self._d2h_bounce_failed)
        if alloc and self.max_bytes > 0:
            mem = None
            try:
                size = min(_D2H_BOUNCE_BYTES, self.max_bytes)
                mem = reserve_cpu(size) if reserve_cpu is not None else None
                buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                if not _tensor_is_pinned(buf):
                    raise RuntimeError("bounce buffer is not page-locked")
                with self._lock:
                    if not self._closed:
                        bounce = self._d2h_bounce = buf
                        bounce_mem = self._d2h_bounce_mem = mem
                        mem = None
            except MemoryError:
                pass
            except Exception as exc:
                logger.warning("Pinned D2H bounce alloc failed; using pageable D2H: %s", _err(exc))
                self._d2h_bounce_failed = True
            finally:
                mem = None
        if bounce is None:
            if self._closed:
                return None
            return src.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        src_c = src if src.is_contiguous() else src.contiguous()
        nbytes, bounce_n = int(src_c.numel()) * int(src_c.element_size()), int(bounce.numel())
        try:
            src_u8 = src_c.reshape(-1).view(torch.uint8)
            dst = torch.empty(src_c.shape, dtype=src_c.dtype, device="cpu")
            dst_u8 = dst.reshape(-1).view(torch.uint8)
            if bounce_n <= 0 or not (int(src_u8.numel()) == nbytes == int(dst_u8.numel())):
                raise ValueError("bounce view mismatch")
        except Exception:
            return src.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        for off in range(0, nbytes, bounce_n):
            if self._closed:
                return None
            chunk = bounce[: min(bounce_n, nbytes - off)]
            end = off + int(chunk.numel())
            try:
                chunk.copy_(src_u8[off:end], non_blocking=True)
                copy_stream.synchronize()
            except BaseException:
                with self._lock:
                    self._d2h_bounce = self._d2h_bounce_mem = None
                    self._d2h_bounce_failed = True
                if not _drain_device_copy(
                    stream=copy_stream, device_sync=getattr(mod, "synchronize", None)
                ):
                    with self._lock:
                        self._d2h_quarantined = True
                    _pin_unconfirmed_copy_refs((bounce, bounce_mem, src_c))
                raise
            dst_u8[off:end].copy_(chunk)
        return dst

    def offload_misses(self, eligible, mod, copy_stream, compute_done, target_device, reserve_cpu):
        """Offload ``(key, tensor, nbytes)`` miss slices onto the dedicated D2H worker."""
        import torch

        remaining, work_items = [], []
        submitted = batch_reserved = False

        def _release_key(key, *, tensor=None, generation=None):
            waiters = None
            try:
                with self._lock:
                    try:
                        if (
                            tensor is not None
                            and not self._closed
                            and generation == self._generation
                        ):
                            if key not in self._entries:
                                self._async_evictions += self._put_locked(key, tensor)
                    finally:
                        self._inflight.pop(key, None)
                        waiters = self._inflight_waiters.pop(key, None)
            finally:
                if waiters:
                    _wake_inflight_waiters(waiters)

        def _end_batch():
            with self._lock:
                if self._inflight_batches > 0:
                    self._inflight_batches -= 1

        try:
            with self._lock:
                cap = self.max_bytes
                if cap <= 0 or self._closed or self._d2h_quarantined:
                    return False
                if self._inflight_batches >= self._max_inflight_batches:
                    self.dropped_inserts += len(eligible)
                    logger.debug(
                        "Skipping async item-cache D2H offload: max in-flight batches (%d) reached",
                        self._max_inflight_batches,
                    )
                    return False
                used = self._inflight_bytes_locked()
                candidates, skipped_cap, seen = [], 0, set()
                for key, src, nbytes in eligible:
                    if key in seen or not (0 < nbytes <= cap):
                        continue
                    if key in self._entries or key in self._inflight:
                        continue
                    if used + nbytes > cap:
                        skipped_cap += 1
                        continue
                    seen.add(key)
                    used += nbytes
                    candidates.append((key, src, nbytes, _tensor_storage_info(src)))
                if skipped_cap:
                    self.dropped_inserts += skipped_cap
                    logger.debug(
                        "Skipping async item-cache D2H offload: in-flight byte cap (%d) reached",
                        cap,
                    )
                if not candidates:
                    return False

                by_ptr = {}
                for _, _, nb, info in candidates:
                    if info is not None:
                        st_bytes, ptr = info
                        prev_nb, prev_st = by_ptr.get(ptr, (0, st_bytes))
                        by_ptr[ptr] = (prev_nb + nb, max(prev_st, st_bytes, nb))

                shared_tokens, admitted = {}, []
                for key, src, nb, info in candidates:
                    if info is not None:
                        _, ptr = info
                        admitted_nb, total_st = by_ptr[ptr]
                        if total_st <= admitted_nb:
                            token = shared_tokens.get(ptr)
                            if token is None:
                                token = (object(), total_st)
                                shared_tokens[ptr] = token
                            admitted.append((key, src, nb, token, False))
                            continue
                    admitted.append((key, src, nb, (object(), nb), True))

                try:
                    for key, _, _, token, _ in admitted:
                        self._inflight[key] = token
                        remaining.append(key)
                except BaseException:
                    for key, _, _, token, _ in admitted:
                        if self._inflight.get(key) is token:
                            self._inflight.pop(key, None)
                    remaining.clear()
                    raise
                self._inflight_batches += 1
                batch_reserved = True
                generation = self._generation

            compacted = False
            for key, src, nbytes, _, needs_clone in admitted:
                cpu_mem = detached = None
                try:
                    cpu_mem = reserve_cpu(nbytes) if reserve_cpu is not None else None
                    detached = src.detach()
                    if needs_clone:
                        clone_fn = getattr(detached, "clone", None)
                        if not callable(clone_fn):
                            raise RuntimeError("cannot compact unverified or shared tensor storage")
                        detached = clone_fn()
                        compacted = True
                    if callable(getattr(detached, "record_stream", None)):
                        detached.record_stream(copy_stream)
                    work_items.append((key, detached, cpu_mem))
                except Exception as exc:
                    if not isinstance(exc, MemoryError):
                        logger.warning("Async D2H prep failed; skipping item: %s", _err(exc))
                    detached = cpu_mem = None
                    remaining.remove(key)
                    _release_key(key)
            admitted.clear()
            src = cpu_mem = detached = None
            if not work_items:
                return False
            if compacted:
                compute_done.record(mod.current_stream(target_device))

            active = [None]

            def _copy_batch():
                try:
                    set_device = getattr(mod, "set_device", None)
                    if callable(set_device) and target_device.index is not None:
                        set_device(target_device.index)
                    wait_ev = getattr(copy_stream, "wait_event", None)
                    if callable(wait_ev):
                        try:
                            wait_ev(compute_done)
                        except Exception:
                            compute_done.synchronize()
                    else:
                        compute_done.synchronize()
                    with mod.stream(copy_stream), torch.no_grad():
                        while work_items and not self._closed and not self._d2h_quarantined:
                            key, src, cpu_mem = work_items.pop(0)
                            active[0] = cpu_mem
                            del cpu_mem
                            cpu_tensor = None
                            try:
                                cpu_tensor = self._copy_to_cpu(src, mod, copy_stream, reserve_cpu)
                            except Exception as exc:
                                logger.warning("Async item-cache D2H offload failed: %s", _err(exc))
                            finally:
                                del src
                                try:
                                    _release_key(key, tensor=cpu_tensor, generation=generation)
                                finally:
                                    del cpu_tensor
                            active[0] = None
                except Exception as exc:
                    logger.warning("Async item-cache D2H batch failed: %s", _err(exc))
                finally:
                    active[0] = None
                    while work_items:
                        key, _, _ = work_items.pop()
                        _release_key(key)
                    _end_batch()

            with self._d2h_cond:
                if not self._closed and not self._d2h_quarantined:
                    try:
                        if self._d2h_thread is None or not self._d2h_thread.is_alive():
                            t = threading.Thread(
                                target=self._d2h_worker_loop, name="smg-epd-d2h", daemon=True
                            )
                            self._d2h_thread = t
                            try:
                                t.start()
                            except BaseException:
                                if self._d2h_thread is t:
                                    self._d2h_thread = None
                                self._d2h_cond.notify_all()
                                raise
                        self._d2h_queue.append(_copy_batch)
                        submitted = True
                        self._d2h_cond.notify()
                    except Exception as exc:
                        logger.warning("Async item-cache D2H worker submit failed: %s", _err(exc))
            return submitted
        except MemoryError:
            return False
        except Exception as exc:
            logger.warning("Async item-cache D2H schedule failed: %s", _err(exc))
            return False
        finally:
            if not submitted:
                work_items.clear()
                while remaining:
                    _release_key(remaining.pop())
                if batch_reserved:
                    _end_batch()

    def drain_async_evictions(self):
        """Return and reset eviction count produced by off-loop D2H publishes."""
        with self._lock:
            count, self._async_evictions = self._async_evictions, 0
            return count

    def drain_evictions(self):
        """Return and clear hex-encoded keys evicted since the last drain."""
        with self._lock:
            if not self._pending_evictions:
                return []
            drained = self._pending_evictions
            self._pending_evictions = []
            return drained

    def clear(self):
        """Evict all cached entries and queue their keys for Rust pre-decode cache feedback."""
        with self._lock:
            self._generation += 1
            for evicted_key in self._entries:
                if isinstance(evicted_key, (bytes, bytearray)):
                    self._pending_evictions.append(evicted_key.hex())
            self._entries.clear()
            self.current_bytes = 0
            waiters_dict, self._inflight_waiters = self._inflight_waiters, {}
        for ws in waiters_dict.values():
            _wake_inflight_waiters(ws)

    def close(self, *, wait=False, timeout=None):
        """Stop off-loop D2H, cancel queued batches, free bounce buffer, and optionally join."""
        with self._d2h_cond:
            self._closed = True
            self._d2h_bounce = self._d2h_bounce_mem = None
            queued = list(self._d2h_queue)
            self._d2h_queue.clear()
            self._inflight.clear()
            self._inflight_batches = 0
            waiters_dict, self._inflight_waiters = self._inflight_waiters, {}
            thread = self._d2h_thread
            self._d2h_cond.notify_all()
        queued.clear()
        for ws in waiters_dict.values():
            _wake_inflight_waiters(ws)
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if not thread.is_alive():
                with self._d2h_cond:
                    if self._d2h_thread is thread:
                        self._d2h_thread = None
        return thread is None or not thread.is_alive()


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


def _tensor_is_pinned(tensor):
    """Return whether ``tensor`` is backed by page-locked host memory."""
    is_pinned = getattr(tensor, "is_pinned", None)
    try:
        return bool(is_pinned()) if callable(is_pinned) else False
    except Exception:
        return False


def _drain_device_copy(*, event=None, stream=None, device_sync=None):
    """Synchronize an in-flight device copy, falling back across available fences."""
    fences = []
    for target in (event, stream):
        if target is not None:
            try:
                fn = getattr(target, "synchronize", None)
            except Exception as lookup_err:
                logger.warning(
                    "Encoder device fence lookup failed during rollback: %s", str(lookup_err)
                )
                continue
            if callable(fn):
                fences.append(fn)
    if callable(device_sync):
        fences.append(device_sync)
    for fence in fences:
        try:
            fence()
            return True
        except Exception as sync_err:
            logger.warning("Encoder device copy sync failed during rollback: %s", str(sync_err))
    return False


def _rollback_staging_slot(pool, slot_id, *, safe, event=None, stream=None, device_sync=None):
    """Release ``slot_id`` if copy completion is confirmed; otherwise quarantine it."""
    if not safe:
        safe = _drain_device_copy(event=event, stream=stream, device_sync=device_sync)
    if safe:
        pool.release(slot_id)
    else:
        pool.pin_unconfirmed(slot_id)
        logger.warning(
            "Mooncake staging slot %d quarantined after unconfirmed device copy", slot_id
        )
    return safe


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


class _PrestagedBatch:
    """Per-request pre-staged embeddings carried to ``_stage_embeddings``."""

    __slots__ = ("rids", "slots", "device", "shape", "event")

    def __init__(self, rids, slots, device, shape, event):
        self.rids, self.slots, self.device = rids, slots, device
        self.shape, self.event = shape, event

    @property
    def is_cuda(self):
        # Read by epd_plugin.await_encoder_forward: True only while a CUDA copy event is pending.
        return getattr(self.device, "type", None) == "cuda" and self.event is not None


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


def _tensor_storage_info(tensor):
    """Return ``(storage_nbytes, storage_id)`` when verifiable, or ``None``."""
    for attr in ("untyped_storage", "storage"):
        fn = getattr(tensor, attr, None)
        if callable(fn):
            try:
                st = fn()
                nbytes, ptr = int(st.nbytes()), int(st.data_ptr())
                if nbytes > 0 and ptr != 0:
                    return nbytes, ptr
            except Exception:
                pass
    return None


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


async def cached_compute_direct_embedding(original, encoder, ctx, *, keep_on_gpu=False):
    """Cache per-item image embeddings across turns and fused multi-request batches."""
    import torch

    preproc = ctx.preprocess_result
    smg_keys = getattr(preproc, "_smg_item_keys", None)
    pinned_embs = getattr(preproc, "_smg_pinned_embeddings", None)
    has_smg_keys = smg_keys is not None or pinned_embs is not None

    if (
        (getattr(encoder, "_has_native_item_cache", False) and not has_smg_keys)
        or ctx.is_health_check
        or getattr(ctx.modality, "name", "") != "IMAGE"
        or _resolve_encoder_tp_size(encoder) != 1
        or ctx.num_items <= 0
    ):
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    budget_bytes = _encoder_item_cache_budget_bytes(encoder)
    if budget_bytes <= 0 and pinned_embs is None:
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    cache = None
    if budget_bytes > 0:
        cache = getattr(encoder, "_smg_item_cache", None)
        if cache is None or cache.max_bytes != budget_bytes:
            if callable(getattr(cache, "close", None)):
                cache.close(wait=False)
            cache = encoder._smg_item_cache = PerItemEmbeddingCache(budget_bytes)

    keys = smg_keys if smg_keys is not None else _compute_image_item_keys(encoder, ctx)
    if keys is None or len(keys) != len(preproc.token_counts):
        if pinned_embs is not None:
            raise ValueError("partial-pixel cache-hit batch is missing valid per-item keys")
        return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

    token_counts = [int(c) for c in preproc.token_counts]
    reserve_cpu = getattr(encoder, "_smg_reserve_cpu_bytes", None)
    can_pin = (
        reserve_cpu is not None
        and cache is not None
        and callable(getattr(cache, "unpin_keys", None))
    )
    protected_keys = []

    def _lookup_cached(key):
        val = cache.get(key, pin=True) if can_pin else cache.get(key)
        if val is not None and can_pin:
            try:
                protected_keys.append(key)
            except BaseException:
                cache.unpin_keys((key,))
                raise
        return val

    try:
        if pinned_embs is not None:
            if len(pinned_embs) != len(keys):
                raise ValueError("partial-pixel cache-hit batch pinned embeddings length mismatch")
            cached_items = list(pinned_embs)
            if cache is not None:
                for idx, existing in enumerate(cached_items):
                    if existing is None:
                        cached_items[idx] = _lookup_cached(keys[idx])
        elif cache is not None:
            cached_items = [_lookup_cached(key) for key in keys]
        else:
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

        miss_indices = [i for i, cached in enumerate(cached_items) if cached is None]
        hit_count = len(keys) - len(miss_indices)
        hit_tokens = sum(
            token_counts[i] for i, cached in enumerate(cached_items) if cached is not None
        )
        total_tokens = sum(token_counts)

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
                and sum(items_per_req) == len(cached_items)
            ):
                cand = batch_rids
        prestage_rids = (
            cand if cand and not any(staging_pool.has_prestaged(rid) for rid in cand) else ()
        )
        fused_prestage = len(prestage_rids) > 1
        active_pool = staging_pool if prestage_rids else None

        if not miss_indices:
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
                _record_item_cache_metrics(ctx, cache, hit_count, hit_tokens, total_tokens)
            except BaseException:
                for rid in prestage_rids:
                    active_pool.discard_prestaged(rid)
                raise
            return result

        pixel_item_indices = getattr(preproc, "_smg_pixel_item_indices", None)
        if pixel_item_indices is not None:
            index_pos = {orig_idx: pos for pos, orig_idx in enumerate(pixel_item_indices)}
            remapped_miss_indices = [index_pos[i] for i in miss_indices]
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
            build_indices = remapped_miss_indices
        else:
            build_preproc = preproc
            build_indices = miss_indices

        mm_items = encoder._build_model_mm_items(
            ctx.mm_feature, build_preproc, build_indices, ctx.modality
        )
        miss_token_counts = [token_counts[i] for i in miss_indices]
        forward_start = time.perf_counter()
        with torch.inference_mode():
            miss_embedding = _normalize_feature_output(
                ctx.get_feature_fn(mm_items), expected_token_counts=miss_token_counts
            )
            if not keep_on_gpu:
                miss_embedding = miss_embedding.cpu()
        if miss_embedding.shape[0] != sum(miss_token_counts):
            if pinned_embs is not None:
                raise ValueError(
                    "partial-pixel cache-hit batch miss embedding token count mismatch"
                )
            return await original(encoder, ctx, keep_on_gpu=keep_on_gpu)

        srv_mod = sys.modules.get("sglang.srt.disaggregation.encoder.server")
        metrics_collector = getattr(srv_mod, "encoder_metrics_collector", None) if srv_mod else None
        if metrics_collector is not None and not ctx.is_health_check:
            metrics_collector.observe_model_forward(
                time.perf_counter() - forward_start, modality="image"
            )

        target_device = miss_embedding.device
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
        miss_pairs = list(zip(torch.split(miss_embedding, miss_token_counts, dim=0), miss_indices))
        for slice_tensor, item_idx in miss_pairs:
            cached_items[item_idx] = slice_tensor
        evictions = _schedule_miss_cache_inserts(
            encoder, cache_for_insert, keys, miss_pairs, target_device, reserve_cpu
        )

        _record_item_cache_metrics(
            ctx, cache, hit_count, hit_tokens, total_tokens, evictions=evictions
        )

        if not hit_count and not fused_prestage:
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


def _resolve_encoder_device(encoder):
    """Resolve the concrete torch device (including index) for rank-0 GPU staging."""
    import torch

    raw_device = getattr(encoder, "device", None)
    gpu_id = getattr(encoder, "gpu_id", None)
    valid_gpu_id = isinstance(gpu_id, int) and not isinstance(gpu_id, bool) and gpu_id >= 0
    if raw_device is not None:
        dev = torch.device(raw_device)
        if dev.index is None and dev.type != "cpu":
            if valid_gpu_id:
                return torch.device(dev.type, gpu_id)
            try:
                return torch.device(dev.type, torch.get_device_module(dev.type).current_device())
            except Exception:
                return torch.device(dev.type, 0)
        return dev
    model = getattr(encoder, "model", None)
    if model is not None and callable(getattr(model, "parameters", None)):
        param = next(model.parameters(), None)
        if param is not None:
            return param.device
    return torch.device("cuda", gpu_id if valid_gpu_id else 0)


def _available_device_memory_bytes(device):
    """Return free bytes on an accelerator device via ``mem_get_info``, or None if unavailable."""
    import torch

    if device.type == "cpu":
        return None
    try:
        device_mod = torch.get_device_module(device.type)
    except (AttributeError, RuntimeError):
        return None
    mem_get_info = getattr(device_mod, "mem_get_info", None)
    if not callable(mem_get_info):
        return None
    try:
        free_bytes, _total_bytes = (
            mem_get_info(device.index) if device.index is not None else mem_get_info()
        )
    except Exception:
        return None
    return int(free_bytes) if isinstance(free_bytes, int) and free_bytes >= 0 else None


def _mooncake_staging_pool_bytes(device, *, explicit_mb=None):
    """Return the Mooncake encoder staging pool size in bytes, or 0 when disabled."""
    if explicit_mb is not None:
        return explicit_mb * 1024 * 1024
    default_bytes = _DEFAULT_MOONCAKE_POOL_MB * 1024 * 1024
    free_bytes = _available_device_memory_bytes(device)
    if free_bytes is not None:
        if free_bytes < _MIN_AUTO_MOONCAKE_POOL_FREE_BYTES:
            return 0
        quarter_mib = (free_bytes // 4) // (1024 * 1024)
        return min(default_bytes, quarter_mib * 1024 * 1024)
    return default_bytes


def _get_device_module(device):
    """Return the PyTorch accelerator module for ``device``, or ``None`` for CPU."""
    import torch

    if device.type == "cpu":
        return None
    try:
        return torch.get_device_module(device.type)
    except (AttributeError, RuntimeError):
        return getattr(torch, device.type, None)


def _prepare_device_sync(device):
    """Prepare ``(event, stream, device_sync)`` before an async copy on ``device``."""
    device_mod = _get_device_module(device)
    if device_mod is None:
        return None, None, None
    synchronize = getattr(device_mod, "synchronize", None)
    device_sync = (lambda: synchronize(device)) if callable(synchronize) else None
    event_cls = getattr(device_mod, "Event", None)
    current_stream = getattr(device_mod, "current_stream", None)
    if callable(event_cls) and callable(current_stream):
        event = event_cls()
        stream = current_stream(device)
        if callable(getattr(event, "record", None)) and callable(
            getattr(event, "synchronize", None)
        ):
            return event, stream, device_sync
        return None, stream, device_sync
    return None, None, device_sync


def _query_device_event(event):
    """Poll a recorded device event non-blockingly, returning ``(complete, error)``."""
    query = getattr(event, "query", None)
    if not callable(query):
        return False, None
    try:
        return bool(query()), None
    except Exception as err:
        return False, err


class _StagingSlotLease:
    """At-most-once ownership handle for one ``MooncakeStagingPool`` slot.

    Explicit ``release_now()`` detaches the GC backstop and releases synchronously once
    device copy completion is confirmed. If an unexpected exception drops ``EmbeddingData``
    without calling ``_deregister_shared_mr``, the finalizer queues ``slot_id`` via
    ``pool.release_deferred`` with any pending device event still attached so GC never blocks
    on ``pool._lock``, never recycles a slot whose copy is still pending, and still reclaims
    completed orphaned slots.
    """

    def __init__(self, pool, slot_id, *, event=None):
        """Bind a non-blocking GC backstop for ``slot_id``, gated on ``event`` until ``mark_ready()``."""
        self._pool = pool
        self._slot_id = slot_id
        self._event_box = [event]
        self._finalizer = weakref.finalize(self, pool.release_deferred, slot_id, self._event_box)

    def mark_ready(self):
        """Clear the pending device event reference once the slot's copy has synchronized."""
        self._event_box[0] = None

    def disarm(self):
        """Detach GC reclamation without releasing the slot (used before quarantining)."""
        self._event_box[0] = None
        self._finalizer.detach()

    def release_now(self):
        """Release the slot synchronously once copy completion is confirmed (idempotent)."""
        self._event_box[0] = None
        self._finalizer.detach()
        self._pool.release(self._slot_id)

    def release_or_defer(self):
        """Release synchronously if copy is confirmed, otherwise defer on the pending event."""
        if self._event_box[0] is None:
            self.release_now()
        else:
            self._finalizer()


class _PrestagedLeaseHolder:
    """Weakref-able lease holder shared by an encode request and its pre-staged tensor."""

    __slots__ = ("lease", "__weakref__")

    def __init__(self, lease):
        """Retain ``lease`` until claimed, discarded, or collected with its owners."""
        self.lease = lease


class MooncakeStagingPool:
    """Pre-registered contiguous device slab for Mooncake encoder-to-prefill RDMA sends.

    Allocates one byte tensor on the encoder's rank-0 device and registers it once with the
    Mooncake transfer engine so per-request staging avoids serial ``ibv_reg_mr`` /
    ``ibv_dereg_mr`` calls under ``encode_dispatch_lock``. Allocation is strictly non-blocking
    so callers on rank 0's asyncio event loop never deadlock waiting for ``/send`` releases.
    """

    _ALIGN = 256

    def __init__(self, *, device, size_bytes, engine):
        """Allocate ``size_bytes`` on ``device`` and register the slab once with ``engine``."""
        import torch

        if type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("MooncakeStagingPool size_bytes must be a positive integer")
        self.device = torch.device(device)
        self.size_bytes = size_bytes
        self.engine = engine
        self._buffer = torch.empty(size_bytes, dtype=torch.uint8, device=self.device)
        self.base = int(self._buffer.data_ptr())
        try:
            engine.register(self.base, size_bytes)
        except BaseException:
            self._buffer = None
            raise
        self._segments_free = [(0, size_bytes)]
        self._inflight = {}
        self._prestaged = {}
        self._prestaged_by_slot = {}
        self._deferred_releases = deque()
        self._pending_event_releases = []
        self._pinned_failed_slots = set()
        self._next_slot_id = 0
        self._total_inflight = 0
        self._closing = False
        self._deregister_started = False
        self._deregistered = False
        self._deregister_failed = False
        self._slab_pinned_globally = False
        self._lock = threading.Lock()
        self._last_fallback_warn = -math.inf
        self.hits = 0
        self.direct_hits = 0
        self.fallbacks = 0
        logger.info(
            "Mooncake encoder staging pool allocated: device=%s, size=%.1f MiB, base=0x%x",
            self.device,
            size_bytes / (1024 * 1024),
            self.base,
        )

    @property
    def in_flight_bytes(self):
        """Return aligned bytes currently leased from the staging slab."""
        with self._lock:
            query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
            total = self._total_inflight
            teardown_base = self._check_teardown_locked()
        self._log_drain_events(query_errors, parked, pinned, pinned_slab)
        if teardown_base is not None:
            self._teardown_registered_buffer(teardown_base)
        self._drain_deferred_nonblocking()
        return total

    @property
    def in_flight_slots(self):
        """Return the number of currently leased staging slots."""
        with self._lock:
            query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
            count = len(self._inflight)
            teardown_base = self._check_teardown_locked()
        self._log_drain_events(query_errors, parked, pinned, pinned_slab)
        if teardown_base is not None:
            self._teardown_registered_buffer(teardown_base)
        self._drain_deferred_nonblocking()
        return count

    def contains_ptr(self, ptr):
        """Return whether ``ptr`` falls within the currently registered slab address range."""
        with self._lock:
            deregistered = self._deregistered
        self._drain_deferred_nonblocking()
        if deregistered:
            return False
        return self.base <= ptr < self.base + self.size_bytes

    def try_alloc(self, nbytes):
        """Non-blocking first-fit allocation returning ``(raw_view, ptr, slot_id)`` or ``None``."""
        if type(nbytes) is not int or nbytes <= 0:
            return None
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        if aligned > self.size_bytes:
            return None
        result = None
        teardown_base = None
        query_errors = []
        parked = []
        pinned = []
        pinned_slab = None
        try:
            with self._lock:
                query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
                if self._closing or self._buffer is None:
                    teardown_base = self._check_teardown_locked()
                else:
                    for _attempt in range(2):
                        for idx, (off, length) in enumerate(self._segments_free):
                            if length >= aligned:
                                raw_view = self._buffer[off : off + nbytes]
                                if length == aligned:
                                    self._segments_free.pop(idx)
                                else:
                                    self._segments_free[idx] = (off + aligned, length - aligned)
                                slot_id = self._next_slot_id
                                self._next_slot_id += 1
                                self._inflight[slot_id] = (off, aligned)
                                self._total_inflight += aligned
                                self.hits += 1
                                result = (raw_view, self.base + off, slot_id)
                                break
                        if result is not None or not self._deferred_releases:
                            break
                        more_errors, more_parked, more_pinned, more_slab = (
                            self._drain_deferred_locked()
                        )
                        query_errors.extend(more_errors)
                        parked.extend(more_parked)
                        pinned.extend(more_pinned)
                        if more_slab is not None:
                            pinned_slab = more_slab
        finally:
            self._log_drain_events(query_errors, parked, pinned, pinned_slab)
            if teardown_base is not None:
                self._teardown_registered_buffer(teardown_base)
            self._drain_deferred_nonblocking()
        return result

    def acquire_lease(self, slot_id, *, event=None):
        """Create an at-most-once lease for ``slot_id``, gating GC reclamation on ``event`` until ``mark_ready()``."""
        return _StagingSlotLease(self, slot_id, event=event)

    def has_prestaged(self, req_id):
        """Return whether ``req_id`` currently owns an unclaimed pre-staged slot."""
        if not isinstance(req_id, str) or not req_id:
            return False
        with self._lock:
            entry = self._prestaged.get(req_id)
            if entry is None:
                return False
            slot_id = entry[0]
            lease_ref = entry[3]
            if slot_id in self._inflight and lease_ref() is not None:
                return True
            self._prestaged.pop(req_id, None)
            self._prestaged_by_slot.pop(slot_id, None)
            return False

    def register_prestaged(self, tensor, ptr, nbytes, slot_id, lease, *, req_id, owner, event=None):
        """Bind a pre-staged slot to ``req_id`` and ``owner`` until registration or abort."""
        holder = _PrestagedLeaseHolder(lease)
        if getattr(owner, "_smg_prestaged_lease", None) is None:
            owner._smg_prestaged_lease = holder
        else:
            owner.__dict__.setdefault("_smg_prestaged_leases", []).append(holder)
        tensor._smg_prestaged_lease = holder
        tensor._smg_prestaged_slot_id = slot_id
        with self._lock:
            if slot_id in self._inflight:
                self._prestaged[req_id] = (
                    slot_id,
                    ptr,
                    nbytes,
                    weakref.ref(lease),
                    weakref.ref(holder),
                    event,
                )
                self._prestaged_by_slot[slot_id] = req_id

    def claim_prestaged(self, ptr, nbytes, *, req_id, tensor=None):
        """Claim ``req_id``'s pre-staged slot after validating allocation identity, or return ``None``."""
        if not isinstance(req_id, str) or not req_id:
            return None
        holder = None
        with self._lock:
            entry = self._prestaged.get(req_id)
            if entry is None:
                return None
            slot_id, expected_ptr, expected_nbytes, lease_ref, holder_ref, event = entry
            seg = self._inflight.get(slot_id)
            tensor_slot = (
                getattr(tensor, "_smg_prestaged_slot_id", None) if tensor is not None else None
            )
            if (
                seg is None
                or expected_ptr != ptr
                or self.base + seg[0] != ptr
                or expected_nbytes != nbytes
                or (tensor_slot is not None and tensor_slot != slot_id)
            ):
                return None
            lease = lease_ref()
            if lease is None:
                self._prestaged.pop(req_id, None)
                self._prestaged_by_slot.pop(slot_id, None)
                return None
            del self._prestaged[req_id]
            self._prestaged_by_slot.pop(slot_id, None)
            self.direct_hits += 1
            holder = holder_ref()
        if holder is not None and holder.lease is lease:
            holder.lease = None
        return slot_id, lease, event

    def discard_prestaged(self, req_id):
        """Release any unclaimed pre-staged slot held for ``req_id``."""
        if not isinstance(req_id, str) or not req_id:
            return
        holder = None
        lease = None
        with self._lock:
            entry = self._prestaged.pop(req_id, None)
            if entry is None:
                return
            slot_id = entry[0]
            lease_ref = entry[3]
            holder_ref = entry[4]
            self._prestaged_by_slot.pop(slot_id, None)
            lease = lease_ref()
            holder = holder_ref()
        if holder is not None and holder.lease is lease:
            holder.lease = None
        if lease is not None:
            lease.release_or_defer()

    def _coalesce_free_locked(self, off, length):
        """Insert ``(off, length)`` into the sorted free list and merge adjacent segments."""
        self._segments_free.append((off, length))
        self._segments_free.sort()
        merged = []
        for s_off, s_len in self._segments_free:
            if merged and merged[-1][0] + merged[-1][1] == s_off:
                p_off, p_len = merged[-1]
                merged[-1] = (p_off, p_len + s_len)
            else:
                merged.append((s_off, s_len))
        self._segments_free = merged

    def _pop_prestaged_slot_locked(self, slot_id):
        req_id = self._prestaged_by_slot.pop(slot_id, None)
        prestaged = self._prestaged.get(req_id) if req_id is not None else None
        if prestaged is not None and prestaged[0] == slot_id:
            return self._prestaged.pop(req_id)
        return None

    def _release_slot_locked(self, slot_id):
        """Return one in-flight slot to the free list while holding ``self._lock``."""
        seg = self._inflight.pop(slot_id, None)
        if seg is None:
            return
        self._pinned_failed_slots.discard(slot_id)
        self._pop_prestaged_slot_locked(slot_id)
        self._total_inflight -= seg[1]
        self._coalesce_free_locked(seg[0], seg[1])

    def pin_unconfirmed(self, slot_id):
        """Keep a slot whose device copy cannot be confirmed out of the free list and shutdown waits."""
        pinned_buffer = lease = holder = None
        with self._lock:
            if slot_id in self._inflight:
                if (prestaged := self._pop_prestaged_slot_locked(slot_id)) is not None:
                    lease, holder = prestaged[3](), prestaged[4]()
                self._pinned_failed_slots.add(slot_id)
                pinned_buffer = self._slab_to_quarantine_locked()
        if holder is not None and holder.lease is lease:
            holder.lease = None
        if lease is not None:
            lease.disarm()
        self._quarantine_slab(pinned_buffer)
        self._drain_deferred_nonblocking()

    def _drain_deferred_locked(self):
        """Drain GC-deferred slot releases whose device copies have completed."""
        pending = self._pending_event_releases
        self._pending_event_releases = []
        still_pending = []
        query_errors = []
        newly_parked = []
        permanently_pinned = []
        pinned_slab = None
        next_idx = 0
        try:
            for idx, (slot_id, event, fail_count, first_fail_time, next_retry_at) in enumerate(
                pending
            ):
                if slot_id not in self._inflight:
                    next_idx = idx + 1
                    continue
                if not self._closing and next_retry_at > 0.0 and time.monotonic() < next_retry_at:
                    still_pending.append(
                        (slot_id, event, fail_count, first_fail_time, next_retry_at)
                    )
                    next_idx = idx + 1
                    continue
                complete, err = _query_device_event(event)
                if complete:
                    self._release_slot_locked(slot_id)
                elif err is not None:
                    failed_at = time.monotonic()
                    next_fails = fail_count + 1
                    if first_fail_time is None:
                        first_fail_time = failed_at
                    if fail_count == 0:
                        query_errors.append((slot_id, err))
                    if next_fails >= _STAGING_POOL_MAX_QUERY_RETRIES and (
                        self._closing
                        or (failed_at - first_fail_time) >= _STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS
                    ):
                        self._pinned_failed_slots.add(slot_id)
                        permanently_pinned.append((slot_id, next_fails, err))
                        if pinned_slab is None:
                            pinned_slab = self._slab_to_quarantine_locked()
                    else:
                        retry_at = (
                            min(
                                first_fail_time + _STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS,
                                failed_at + _STAGING_POOL_POLL_INTERVAL_SECONDS,
                            )
                            if next_fails >= _STAGING_POOL_MAX_QUERY_RETRIES
                            else 0.0
                        )
                        still_pending.append(
                            (slot_id, event, next_fails, first_fail_time, retry_at)
                        )
                else:
                    still_pending.append((slot_id, event, fail_count, first_fail_time, 0.0))
                next_idx = idx + 1
            while True:
                try:
                    slot_id, event = self._deferred_releases.popleft()
                except IndexError:
                    break
                if slot_id not in self._inflight:
                    continue
                if event is None:
                    self._release_slot_locked(slot_id)
                    continue
                complete, err = _query_device_event(event)
                if complete:
                    self._release_slot_locked(slot_id)
                elif err is not None:
                    failed_at = time.monotonic()
                    query_errors.append((slot_id, err))
                    if _STAGING_POOL_MAX_QUERY_RETRIES <= 1 and self._closing:
                        self._pinned_failed_slots.add(slot_id)
                        permanently_pinned.append((slot_id, 1, err))
                        if pinned_slab is None:
                            pinned_slab = self._slab_to_quarantine_locked()
                    else:
                        retry_at = (
                            failed_at + _STAGING_POOL_POLL_INTERVAL_SECONDS
                            if _STAGING_POOL_MAX_QUERY_RETRIES <= 1
                            else 0.0
                        )
                        still_pending.append((slot_id, event, 1, failed_at, retry_at))
                else:
                    still_pending.append((slot_id, event, 0, None, 0.0))
                    newly_parked.append(slot_id)
        finally:
            if next_idx < len(pending):
                still_pending.extend(pending[next_idx:])
            self._pending_event_releases = still_pending
        return query_errors, newly_parked, permanently_pinned, pinned_slab

    def _log_drain_events(self, query_errors, newly_parked, permanently_pinned, pinned_slab=None):
        """Log parked orphans and query faults and quarantine failed slabs outside ``self._lock``."""
        self._quarantine_slab(pinned_slab)
        for slot_id in newly_parked:
            logger.warning(
                "Mooncake staging slot %d on %s was dropped before its device copy completed; "
                "deferring reclamation until completion",
                slot_id,
                self.device,
            )
        for slot_id, err in query_errors:
            logger.warning(
                "Mooncake staging copy event.query() failed for slot %d on %s; "
                "keeping slot pinned while retrying: %s",
                slot_id,
                self.device,
                err,
            )
        for slot_id, fail_count, err in permanently_pinned:
            logger.warning(
                "Mooncake staging slot %d on %s permanently pinned after %d event.query() "
                "failure(s); slab will stay registered until process exit: %s",
                slot_id,
                self.device,
                fail_count,
                err,
            )

    def _check_teardown_locked(self):
        """Claim teardown ownership and return the slab base address when teardown can proceed."""
        if self._closing and not self._inflight and not self._deregister_started:
            self._deregister_started = True
            return self.base
        return None

    def _drain_deferred_nonblocking(self):
        """Drain GC-deferred releases without blocking if ``self._lock`` is already held."""
        while self._deferred_releases:
            if not self._lock.acquire(blocking=False):
                return
            teardown_base = None
            query_errors = []
            parked = []
            pinned = []
            pinned_slab = None
            try:
                query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
                teardown_base = self._check_teardown_locked()
            finally:
                self._lock.release()
            self._log_drain_events(query_errors, parked, pinned, pinned_slab)
            if teardown_base is not None:
                self._teardown_registered_buffer(teardown_base)

    def _slab_to_quarantine_locked(self):
        """Return ``self._buffer`` when it still needs process-lifetime quarantine."""
        if not self._slab_pinned_globally and self._buffer is not None:
            return self._buffer
        return None

    def _quarantine_slab(self, slab):
        """Insert ``slab`` into process-lifetime quarantine once, strictly outside ``self._lock``."""
        if slab is None:
            return
        with _PINNED_FAILED_SLABS_LOCK:
            if not any(existing is slab for existing in _PINNED_FAILED_SLABS):
                _PINNED_FAILED_SLABS.append(slab)
        self._slab_pinned_globally = True

    def _teardown_registered_buffer(self, base):
        """Deregister the pre-registered slab outside the pool lock and drop the tensor on success."""
        succeeded = False
        try:
            if base is None or self.engine is None:
                succeeded = True
            else:
                rc = self.engine.deregister(base)
                if isinstance(rc, int) and not isinstance(rc, bool) and rc < 0:
                    logger.warning(
                        "Mooncake encoder staging pool deregister returned error status %d; "
                        "keeping slab pinned until process exit",
                        rc,
                    )
                else:
                    succeeded = True
        except Exception as err:
            logger.warning(
                "Mooncake encoder staging pool deregister failed; "
                "keeping slab pinned until process exit: %s",
                err,
                exc_info=True,
            )
        finally:
            released_buffer = None
            pinned_buffer = None
            with self._lock:
                if succeeded:
                    self._deregistered = True
                    released_buffer = self._buffer
                    self._buffer = None
                else:
                    self._deregister_failed = True
                    pinned_buffer = self._slab_to_quarantine_locked()
            self._quarantine_slab(pinned_buffer)
            del released_buffer
            self._drain_deferred_nonblocking()

    def release_deferred(self, slot_id, event_box=None):
        """Reclaim ``slot_id`` from a GC finalizer without blocking on ``self._lock``."""
        event = event_box[0] if event_box is not None else None
        self._deferred_releases.append((slot_id, event))
        self._drain_deferred_nonblocking()

    def release(self, slot_id):
        """Return a leased slot to the free list (idempotent) and finish deferred teardown."""
        with self._lock:
            self._release_slot_locked(slot_id)
            query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
            teardown_base = self._check_teardown_locked()
        self._log_drain_events(query_errors, parked, pinned, pinned_slab)
        if teardown_base is not None:
            self._teardown_registered_buffer(teardown_base)
        self._drain_deferred_nonblocking()

    def record_fallback(self, requested_bytes):
        """Record a fallback to per-request MR registration with a rate-limited warning."""
        now = time.monotonic()
        should_warn = False
        with self._lock:
            self.fallbacks += 1
            if now - self._last_fallback_warn >= _STAGING_POOL_WARN_INTERVAL_SECONDS:
                self._last_fallback_warn = now
                should_warn = True
                inflight_bytes = self._total_inflight
                inflight_slots = len(self._inflight)
                closing = self._closing
        self._drain_deferred_nonblocking()
        if should_warn and not closing:
            logger.warning(
                "Mooncake encoder staging pool fell back to per-request MR registration "
                "(requested=%.1f MiB, inflight=%.1f/%.1f MiB across %d slot(s)); "
                "raise %s if this happens frequently",
                requested_bytes / (1024 * 1024),
                inflight_bytes / (1024 * 1024),
                self.size_bytes / (1024 * 1024),
                inflight_slots,
                MOONCAKE_POOL_MB_ENV,
            )

    def close(self):
        """Stop accepting allocations and deregister once all in-flight slots drain (non-blocking)."""
        with self._lock:
            self._closing = True
            query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
            teardown_base = self._check_teardown_locked()
            if (
                pinned_slab is None
                and teardown_base is None
                and (self._pinned_failed_slots & set(self._inflight))
            ):
                pinned_slab = self._slab_to_quarantine_locked()
        self._log_drain_events(query_errors, parked, pinned, pinned_slab)
        if teardown_base is not None:
            self._teardown_registered_buffer(teardown_base)
        self._drain_deferred_nonblocking()

    async def aclose(self, *, timeout=0.0):
        """Close the pool and poll live/pending slots asynchronously within ``timeout`` seconds."""
        budget = max(0.0, float(timeout))
        deadline = time.monotonic() + budget
        while True:
            with self._lock:
                self._closing = True
                query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
                teardown_base = self._check_teardown_locked()
                active_reclaimable = set(self._inflight) - self._pinned_failed_slots
                pinned_remaining = len(self._pinned_failed_slots & set(self._inflight))
                teardown_in_flight = (
                    teardown_base is None
                    and self._deregister_started
                    and not self._deregistered
                    and not self._deregister_failed
                )
                deregister_failed = self._deregister_failed
                done = (
                    self._deregistered
                    or self._deregister_failed
                    or (
                        not active_reclaimable
                        and not self._deferred_releases
                        and not teardown_in_flight
                    )
                )
                if pinned_slab is None and teardown_base is None and pinned_remaining:
                    pinned_slab = self._slab_to_quarantine_locked()
            self._log_drain_events(query_errors, parked, pinned, pinned_slab)
            if teardown_base is not None:
                self._teardown_registered_buffer(teardown_base)
                with self._lock:
                    deregister_failed = self._deregister_failed
                    done = self._deregistered or self._deregister_failed
            self._drain_deferred_nonblocking()
            if done:
                if teardown_base is None and deregister_failed:
                    logger.warning(
                        "Mooncake encoder staging pool closing after failed deregistration; "
                        "slab will stay pinned until process exit"
                    )
                elif teardown_base is None and pinned_remaining:
                    logger.warning(
                        "Mooncake encoder staging pool closing with %d permanently pinned "
                        "slot(s); slab will stay registered until process exit",
                        pinned_remaining,
                    )
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                with self._lock:
                    pending_count = len(self._pending_event_releases)
                    inflight_count = len(self._inflight)
                    still_tearing_down = (
                        self._deregister_started
                        and not self._deregistered
                        and not self._deregister_failed
                    )
                    deregister_failed = self._deregister_failed
                self._drain_deferred_nonblocking()
                if still_tearing_down:
                    logger.warning(
                        "Mooncake encoder staging pool close timed out after %.3fs while "
                        "deregistration was still in flight; keeping slab pinned",
                        budget,
                    )
                elif deregister_failed:
                    logger.warning(
                        "Mooncake encoder staging pool closing after failed deregistration; "
                        "slab will stay pinned until process exit"
                    )
                elif inflight_count:
                    logger.warning(
                        "Mooncake encoder staging pool close timed out after %.3fs with "
                        "%d slot(s) still in flight (%d pending orphan event(s)); "
                        "keeping slab pinned",
                        budget,
                        inflight_count,
                        pending_count,
                    )
                break
            await asyncio.sleep(min(_STAGING_POOL_POLL_INTERVAL_SECONDS, rem))


def _install_mooncake_staging_pool(encoder):
    """Install a pre-registered Mooncake staging slab on rank-0 ``encoder`` when supported."""
    raw = os.environ.get(MOONCAKE_POOL_MB_ENV)
    explicit_mb = (
        _parse_non_negative_int_env(MOONCAKE_POOL_MB_ENV, raw.strip()) if raw is not None else None
    )
    existing = getattr(encoder, "_smg_mooncake_staging_pool", None)
    if existing is not None:
        return existing
    if (
        getattr(encoder, "rank", 0) != 0
        or getattr(encoder, "transfer_backend", None) != "mooncake"
        or getattr(encoder, "embedding_pool", None) is not None
        or getattr(encoder, "mm_global_cache", None) is not None
        or callable(getattr(encoder, "_pin_stalled_transfer", None))
    ):
        return None
    engine = getattr(encoder, "engine", None)
    orig_register = getattr(encoder, "_register_shared_mr", None)
    orig_deregister = getattr(encoder, "_deregister_shared_mr", None)
    if (
        engine is None
        or not callable(getattr(engine, "register", None))
        or not callable(getattr(engine, "deregister", None))
        or not callable(orig_register)
        or not callable(orig_deregister)
    ):
        return None

    if explicit_mb == 0:
        return None
    device = _resolve_encoder_device(encoder)
    pool_bytes = _mooncake_staging_pool_bytes(device, explicit_mb=explicit_mb)
    if pool_bytes <= 0:
        logger.warning(
            "Mooncake encoder staging pool disabled: too little free memory on %s; "
            "set %s to force a size",
            device,
            MOONCAKE_POOL_MB_ENV,
        )
        return None
    if not hasattr(encoder, "_smg_quarantine_head"):
        encoder._smg_quarantine_head = None
    if not hasattr(encoder, "_smg_unconfirmed_all"):
        encoder._smg_unconfirmed_all = False
    if not hasattr(encoder, "_smg_unconfirmed_fallback_rids"):
        encoder._smg_unconfirmed_fallback_rids = None
    if not isinstance(getattr(encoder, "_smg_unconfirmed_rids", None), set):
        encoder._smg_unconfirmed_rids = set()
    if not hasattr(encoder, "_smg_fused_prestaging_enabled"):
        encoder._smg_fused_prestaging_enabled = False
    enc_dict = getattr(encoder, "__dict__", None)
    pool = None

    import torch

    orig_stage_batch = getattr(encoder, "_stage_embedding_batch", None)
    has_stage_batch = callable(orig_stage_batch)

    def register_shared_mr(mm_data, embedding):
        if embedding is not None and embedding.nbytes > 0 and embedding.device == pool.device:
            data_ptr_fn = getattr(embedding, "data_ptr", None)
            ptr = int(data_ptr_fn()) if callable(data_ptr_fn) else None
            if ptr is not None and embedding.is_contiguous():
                claimed = pool.claim_prestaged(
                    ptr,
                    embedding.nbytes,
                    req_id=getattr(mm_data, "req_id", None),
                    tensor=embedding,
                )
                if claimed is not None:
                    slot_id, lease, event = claimed
                    if event is not None and not has_stage_batch:
                        try:
                            event.synchronize()
                            event = None
                            lease.mark_ready()
                        except BaseException:
                            lease.disarm()
                            pool.pin_unconfirmed(slot_id)
                            raise
                    mm_data.embedding, mm_data._mr_ptr = embedding, ptr
                    # Event before lease: rollback release_now()s any lease it can see.
                    mm_data._smg_staging_event, mm_data._smg_pool_lease = event, lease
                    return
            if ptr is not None and pool.contains_ptr(ptr):
                raise ValueError(
                    "unmatched Mooncake staging slab view cannot register without a verified lease"
                )
            event = None
            stream = None
            device_sync = None
            if pool.device.type != "cpu":
                event, stream, device_sync = _prepare_device_sync(pool.device)
            has_fence = pool.device.type == "cpu" or event is not None or device_sync is not None
            alloc = pool.try_alloc(embedding.nbytes) if has_fence else None
            if alloc is not None:
                raw_view, ptr, slot_id = alloc
                copy_started = False
                event_recorded = False
                copy_confirmed = pool.device.type == "cpu"
                event_sync_attempted = False
                device_sync_attempted = False
                try:
                    src = embedding if embedding.is_contiguous() else embedding.contiguous()
                    staged = raw_view.view(embedding.dtype).reshape(embedding.shape)
                    with torch.no_grad():
                        copy_started = True
                        staged.copy_(src, non_blocking=True)
                    if event is not None:
                        event.record(stream)
                        event_recorded = True
                        if not has_stage_batch:
                            event_sync_attempted = True
                            event.synchronize()
                            event = None
                            copy_confirmed = True
                    elif device_sync is not None:
                        device_sync_attempted = True
                        device_sync()
                        copy_confirmed = True
                    lease = pool.acquire_lease(slot_id, event=event)
                except BaseException:
                    _rollback_staging_slot(
                        pool,
                        slot_id,
                        safe=not copy_started or copy_confirmed,
                        event=None if event_sync_attempted or not event_recorded else event,
                        stream=None if event_sync_attempted else stream,
                        device_sync=(
                            None if event_sync_attempted or device_sync_attempted else device_sync
                        ),
                    )
                    raise
                mm_data.embedding = staged
                mm_data._mr_ptr = ptr
                # Event before lease: rollback release_now()s any lease it can see.
                mm_data._smg_staging_event = event
                mm_data._smg_pool_lease = lease
                return
            pool.record_fallback(embedding.nbytes)
        return orig_register(mm_data, embedding)

    def deregister_shared_mr(mm_data):
        lease = getattr(mm_data, "_smg_pool_lease", None)
        event = getattr(mm_data, "_smg_staging_event", None)
        if event is not None:
            event.synchronize()
            mm_data._smg_staging_event = None
        if lease is not None:
            mm_data._smg_pool_lease = None
            mm_data._mr_ptr = None
            mm_data.embedding = None
            lease.release_now()
            return
        mr_ptr = getattr(mm_data, "_mr_ptr", None)
        if isinstance(mr_ptr, int) and pool.contains_ptr(mr_ptr):
            mm_data._mr_ptr = None
            return
        return orig_deregister(mm_data)

    stage_embedding_batch = None
    if has_stage_batch:

        def stage_embedding_batch(embeddings):
            # SGLang's _stage_embeddings currently synchronizes the device stream before
            # calling _stage_embedding_batch; keep a self-contained fence on each staged
            # slot so RDMA cannot race an async copy if stream ordering changes.
            synced_events = set()
            for mm_data in embeddings:
                event = getattr(mm_data, "_smg_staging_event", None)
                if event is not None:
                    if id(event) not in synced_events:
                        event.synchronize()
                        synced_events.add(id(event))
                    mm_data._smg_staging_event = None
                lease = getattr(mm_data, "_smg_pool_lease", None)
                if lease is not None:
                    lease.mark_ready()
            return orig_stage_batch(embeddings)

    orig_stage_embeddings = getattr(encoder, "_stage_embeddings", None)
    stage_embeddings = None
    fused_prestaging_enabled = False
    if callable(orig_stage_embeddings):
        emb_data_cls = getattr(encoder, "_smg_embedding_data_cls", None)
        if emb_data_cls is None and has_stage_batch:
            for mod_name in (
                type(encoder).__module__,
                "sglang.srt.disaggregation.encoder.receiver",
                "sglang.srt.disaggregation.encoder.server",
            ):
                emb_data_cls = getattr(sys.modules.get(mod_name), "EmbeddingData", None)
                if emb_data_cls is not None:
                    break
        fused_prestaging_enabled = has_stage_batch and emb_data_cls is not None

        def _discard_batch_prestaged(ctx, args, kwargs):
            reqs = args[0] if args else kwargs.get("requests")
            mm_emb = args[1] if len(args) > 1 else kwargs.get("mm_embedding")
            preproc = getattr(ctx, "preprocess_result", None)
            rids = {getattr(ctx, "req_id", None)}
            rids.update(mm_emb.rids if isinstance(mm_emb, _PrestagedBatch) else ())
            rids.update(getattr(preproc, "_smg_batch_rids", ()) or ())
            if isinstance(reqs, (list, tuple)):
                rids.update(r.get("req_id") for r in reqs if isinstance(r, dict))
            for rid in rids:
                pool.discard_prestaged(rid)

        _UNLINKED = object()

        def _rollback_staged_item(mm_data, quarantine_chain, slot_idx):
            rid = getattr(mm_data, "req_id", None)
            emb = getattr(mm_data, "embedding", None)
            had_mr_ptr = getattr(mm_data, "_mr_ptr", None) is not None
            try:
                encoder._deregister_shared_mr(mm_data)
                return False
            except Exception:
                try:
                    logger.warning(
                        "Failed to deregister staged MR during fused rollback for %s",
                        rid,
                        exc_info=True,
                    )
                except Exception:
                    pass
                lease = getattr(mm_data, "_smg_pool_lease", None)
                has_event = getattr(mm_data, "_smg_staging_event", None) is not None
                if lease is not None:
                    slot_id = lease._slot_id
                    mm_data._smg_pool_lease = mm_data._mr_ptr = mm_data.embedding = None
                    try:
                        lease.disarm()
                        pool.pin_unconfirmed(slot_id)
                    except Exception:
                        try:
                            logger.warning(
                                "Failed to quarantine pool slot %s during fused rollback for %s",
                                slot_id,
                                rid,
                                exc_info=True,
                            )
                        except Exception:
                            pass
                        slab = getattr(pool, "_buffer", None)
                        if slab is not None:
                            quarantine_chain[-2] = slab
                            if quarantine_chain[-1] is _UNLINKED:
                                quarantine_chain[-1] = encoder._smg_quarantine_head
                                encoder._smg_quarantine_head = quarantine_chain
                            try:
                                pool._quarantine_slab(slab)
                            except Exception:
                                pass
                    return True
                if has_event:
                    return True
                if had_mr_ptr or getattr(mm_data, "_mr_ptr", None) is not None:
                    if isinstance(rid, str) and rid:
                        try:
                            encoder._smg_unconfirmed_rids.add(rid)
                        except Exception:
                            try:
                                cur = getattr(encoder, "_smg_unconfirmed_fallback_rids", None)
                                if cur is None:
                                    encoder._smg_unconfirmed_fallback_rids = rid
                                elif cur is not rid and cur != rid:
                                    encoder._smg_unconfirmed_all = True
                            except Exception:
                                try:
                                    encoder._smg_unconfirmed_all = True
                                except Exception:
                                    pass
                    try:
                        _pin_unconfirmed_copy_refs(
                            (mm_data, emb),
                            encoder=encoder,
                            batch_rids=(),
                            reason="MR deregistration failure",
                        )
                    except Exception:
                        quarantine_chain[slot_idx] = emb
                        if quarantine_chain[-1] is _UNLINKED:
                            quarantine_chain[-1] = encoder._smg_quarantine_head
                            encoder._smg_quarantine_head = quarantine_chain
                return False

        def _stage_prestaged_batch(ctx, reqs, batch):
            n_reqs = len(reqs)
            results = [None] * n_reqs
            staged = [None] * n_reqs
            quarantine_chain = [None] * (n_reqs + 3)
            quarantine_chain[-1] = _UNLINKED
            off, count, pending = 0, 0, None
            aux = getattr(ctx, "aux_data", None) or {}
            orig_sizes = aux.get("original_image_sizes")
            grid = getattr(getattr(ctx, "preprocess_result", None), "grid_thw", None)
            try:
                for req, n, emb in zip(reqs, ctx.items_per_req, batch.slots):
                    end = off + n
                    req_aux = dict(aux)
                    if orig_sizes is not None:
                        req_aux["original_image_sizes"] = orig_sizes[off:end]
                    mm_data = emb_data_cls(
                        req["req_id"],
                        req["num_parts"],
                        req["part_idx"],
                        grid[off:end] if grid is not None else None,
                        ctx.modality,
                        emb,
                        **req_aux,
                    )
                    results[count] = (emb.nbytes, emb.shape[0], emb.shape[1], None, None)
                    pending = mm_data
                    encoder._register_shared_mr(mm_data, emb)
                    staged[count] = mm_data
                    count += 1
                    # After `count += 1`: until then only `pending` lets rollback reach this MR.
                    pending = None
                    off = end
                encoder._stage_embedding_batch(staged)
                return results
            except BaseException:
                pinned_slots = False
                if pending is not None and (
                    getattr(pending, "_smg_pool_lease", None) is not None
                    or getattr(pending, "_mr_ptr", None) is not None
                    or getattr(pending, "_smg_staging_event", None) is not None
                ):
                    try:
                        pinned_slots |= _rollback_staged_item(pending, quarantine_chain, count)
                    except Exception:
                        pinned_slots = True
                        try:
                            logger.warning(
                                "Unexpected error rolling back pending staged MR", exc_info=True
                            )
                        except Exception:
                            pass
                idx = count - 1
                while idx >= 0:
                    try:
                        pinned_slots |= _rollback_staged_item(staged[idx], quarantine_chain, idx)
                    except Exception:
                        pinned_slots = True
                        try:
                            logger.warning("Unexpected error rolling back staged MR", exc_info=True)
                        except Exception:
                            pass
                    idx -= 1
                if pinned_slots:
                    slab = getattr(pool, "_buffer", None)
                    try:
                        _pin_unconfirmed_copy_refs((batch.slots, slab))
                    except Exception:
                        quarantine_chain[n_reqs] = batch.slots
                        if slab is not None:
                            quarantine_chain[-2] = slab
                        if quarantine_chain[-1] is _UNLINKED:
                            quarantine_chain[-1] = encoder._smg_quarantine_head
                            encoder._smg_quarantine_head = quarantine_chain
                        if slab is not None:
                            try:
                                pool._quarantine_slab(slab)
                            except Exception:
                                pass
                    try:
                        unconfirmed_rids = encoder._smg_unconfirmed_rids
                        rids = batch.rids
                        r_idx = 0
                        n_rids = len(rids)
                        while r_idx < n_rids:
                            rid = rids[r_idx]
                            if isinstance(rid, str) and rid:
                                unconfirmed_rids.add(rid)
                            r_idx += 1
                    except Exception:
                        try:
                            cur = getattr(encoder, "_smg_unconfirmed_fallback_rids", None)
                            if cur is None and isinstance(batch.rids, _UNCONFIRMED_RID_TYPES):
                                encoder._smg_unconfirmed_fallback_rids = batch.rids
                            elif cur is not batch.rids and cur != batch.rids:
                                encoder._smg_unconfirmed_all = True
                        except Exception:
                            try:
                                encoder._smg_unconfirmed_all = True
                            except Exception:
                                pass
                raise

        def _stage_or_delegate(ctx, args, kwargs):
            reqs = args[0] if args else kwargs.get("requests")
            mm_emb = args[1] if len(args) > 1 else kwargs.get("mm_embedding")
            keep_on_gpu = args[2] if len(args) > 2 else kwargs.get("keep_on_gpu", False)
            if not isinstance(mm_emb, _PrestagedBatch):
                return orig_stage_embeddings(ctx, *args, **kwargs)
            reqs_match = (
                isinstance(reqs, (list, tuple))
                and len(getattr(ctx, "items_per_req", ())) == len(mm_emb.slots)
                and tuple(r.get("req_id") if isinstance(r, dict) else None for r in reqs)
                == mm_emb.rids
            )
            if not reqs_match:
                raise ValueError("pre-staged batch requests do not match assembled request IDs")
            if (
                keep_on_gpu
                and fused_prestaging_enabled
                and getattr(encoder, "rank", 0) == 0
                and not getattr(ctx, "use_global_cache", False)
            ):
                return _stage_prestaged_batch(ctx, reqs, mm_emb)
            if mm_emb.event is not None:
                mm_emb.event.synchronize()
            fb_event = st = dev_sync = None
            if mm_emb.device.type != "cpu":
                fb_event, st, dev_sync = _prepare_device_sync(mm_emb.device)
                if fb_event is None and st is None and dev_sync is None:
                    raise RuntimeError("device sync unavailable during fused staging fallback")
            fused = None
            cat_started = drain_failed = False
            try:
                cat_started = True
                fused = torch.cat(mm_emb.slots, dim=0)
                if mm_emb.device.type != "cpu":
                    if fb_event is not None:
                        fb_event.record(st)
                    if not _drain_device_copy(event=fb_event, stream=st, device_sync=dev_sync):
                        drain_failed = True
                        raise RuntimeError("device sync failed during fused staging fallback")
            except BaseException:
                if cat_started and mm_emb.device.type != "cpu":
                    if drain_failed or not _drain_device_copy(stream=st, device_sync=dev_sync):
                        for s in mm_emb.slots:
                            if (sid := getattr(s, "_smg_prestaged_slot_id", None)) is not None:
                                pool.pin_unconfirmed(sid)
                        _pin_unconfirmed_copy_refs(
                            (mm_emb.slots, fused), encoder=encoder, batch_rids=mm_emb.rids
                        )
                raise
            for rid in mm_emb.rids:
                pool.discard_prestaged(rid)
            if len(args) > 1:
                return orig_stage_embeddings(ctx, args[0], fused, *args[2:], **kwargs)
            return orig_stage_embeddings(ctx, *args, **{**kwargs, "mm_embedding": fused})

        if inspect.iscoroutinefunction(orig_stage_embeddings):

            async def stage_embeddings(ctx, *args, **kwargs):
                try:
                    res = _stage_or_delegate(ctx, args, kwargs)
                    return await res if inspect.isawaitable(res) else res
                finally:
                    _discard_batch_prestaged(ctx, args, kwargs)

        else:

            def stage_embeddings(ctx, *args, **kwargs):
                try:
                    return _stage_or_delegate(ctx, args, kwargs)
                finally:
                    _discard_batch_prestaged(ctx, args, kwargs)

    pool_sentinel = object()
    updates = [
        ("_register_shared_mr", register_shared_mr),
        ("_deregister_shared_mr", deregister_shared_mr),
        ("_smg_mooncake_staging_pool", pool_sentinel),
        ("_smg_fused_prestaging_enabled", fused_prestaging_enabled),
    ]
    if stage_embedding_batch is not None:
        updates.insert(0, ("_stage_embedding_batch", stage_embedding_batch))
    if stage_embeddings is not None:
        updates.insert(0, ("_stage_embeddings", stage_embeddings))
    prior = [
        (attr, enc_dict is not None and attr in enc_dict, getattr(encoder, attr, None))
        for attr, _ in updates
    ]
    n_updates = len(updates)
    try:
        pool = MooncakeStagingPool(device=device, size_bytes=pool_bytes, engine=engine)
    except Exception:
        logger.warning(
            "Failed to initialize Mooncake encoder staging pool (%d MiB); "
            "falling back to per-request MR registration",
            pool_bytes // (1024 * 1024),
            exc_info=True,
        )
        return None
    applied = 0
    try:
        while applied < n_updates:
            attr, val = updates[applied]
            setattr(encoder, attr, pool if val is pool_sentinel else val)
            applied += 1
    except BaseException:
        try:
            while applied > 0:
                applied -= 1
                attr, had_local, old_val = prior[applied]
                try:
                    if had_local:
                        setattr(encoder, attr, old_val)
                    elif enc_dict is not None and attr in enc_dict:
                        delattr(encoder, attr)
                except Exception:
                    pass
        finally:
            pool.close()
        raise
    return pool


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
    encoder._smg_tp_size = tp_size
    budget_bytes = 0
    if tp_size == 1:
        # Unify per-item embedding cache with Rust pre-decode index so SGLang's native cache
        # never allocates a second buffer or re-hashes unpacked pixel tensors.
        if getattr(encoder, "_item_embedding_cache", None) is not None:
            encoder._item_embedding_cache = None
        budget_bytes = _item_cache_budget_bytes()
        if budget_bytes > 0 and getattr(encoder, "_smg_item_cache", None) is None:
            encoder._smg_item_cache = PerItemEmbeddingCache(budget_bytes)
    encoder._smg_item_cache_budget_bytes = budget_bytes
    sink = {} if getattr(encoder, "rank", 0) == 0 else None
    if sink is not None:
        encoder._smg_req_item_identities = sink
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
        tp_size=tp_size,
        item_cache_enabled=budget_bytes > 0,
        model_type=model_type,
        v41_vision=vision_geom,
        v41_output_cls=v41_output_cls,
    )
    if tp_size > 1 and encoder.rank != 0:
        _release_follower_inputs(encoder)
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

    def _reserve_cpu_staging(self, modality, tokens, artifact):
        """Account for host staging output; Mooncake's GPU allocation stays native."""
        encoder = self.backend.encoder
        if self.reserve_cpu is None:
            return None
        pinned = artifact.get("pinned_embeddings", ()) if isinstance(artifact, dict) else ()
        # A pinned host cache hit can outlive eviction of its entry.
        host_bytes = _distinct_host_tensor_bytes(pinned)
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
        native_pin_keys = []
        native_pin_cache = _active_item_cache(self.backend.encoder)
        pinned = None
        first_item = None

        def _release_native_pins(*, drop_refs=False, clear_list=False):
            nonlocal artifact_v2, pinned, first_item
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
                            _evicted_with_cache(self.backend.encoder, item_keys_hex),
                        )
                    else:
                        pinned, evicted = _pin_cached_embeddings(
                            self.backend.encoder, item_keys_hex, pin_keys=pin_out
                        )
                    if pinned is None:
                        return {"released": True, "cache_miss": True, "cache_evicted": evicted}
                    artifact_v2 = {**artifact_v2, "pinned_embeddings": pinned}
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
                        self.backend.encoder, item_keys_hex, pin_keys=pin_out
                    )
                    if pinned is None:
                        if shm_name is not None:
                            _unlink_shm_best_effort(shm_name)
                        return {"released": True, "cache_miss": True, "cache_evicted": evicted}
                    artifact_v2 = {**artifact_v2, "pinned_embeddings": pinned}
                    if shm_name is None:
                        artifact_v2["inline_pixels"] = artifact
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
        except MemoryError as exc:
            _release_native_pins(clear_list=True)
            if shm_name is not None and rid not in self.entries:
                _unlink_shm_best_effort(shm_name)
            if rid not in self.entries:
                try:
                    self._mark_abandoned(rid)
                except MemoryError:
                    self._wake_waiters(rid, "abandoned")
            return {"released": True, "error": _err(exc), "resource_exhausted": True}
        except BaseException:
            _release_native_pins(clear_list=True)
            if shm_name is not None and rid not in self.entries:
                _unlink_shm_best_effort(shm_name)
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
                            modality, tokens, artifact_v2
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
                        try:
                            await execute_encode_pipeline(
                                self.backend.encoder, self.submitter, native, **pipeline_kwargs
                            )
                        finally:
                            # A native scheduler may retain its last PendingRequest while idle.
                            native.pop("mm_items", None)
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
