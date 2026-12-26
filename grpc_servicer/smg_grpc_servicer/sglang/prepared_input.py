"""Version-sensitive native image/video layout boundary, without a media fallback."""

from __future__ import annotations

import hashlib
import inspect
import logging
import sys
from array import array

LAYOUT = "sglang_native_manifest_v1"
LAYOUT_COMPACT = "sglang_native_manifest_v2"
SUPPORTED_LAYOUTS = (LAYOUT, LAYOUT_COMPACT)
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_TOKENS = 1_048_576
MAX_IMAGES = 1024
_MROPE_RUN_BYTES = 56  # 7 little-endian int64 fields: [len, t0, h0, w0, dt, dh, dw]
_ITEM_FIELDS = {
    "hash",
    "pad_value",
    "offsets",
    "format",
    "feature",
    "precomputed_embeddings",
    "model_specific_data",
}
_OUTPUT_FIELDS = {
    "mm_items",
    "input_ids",
    "padded_input_ids",
    "im_token_id",
    "im_start_id",
    "im_end_id",
    "mrope_positions",
    "mrope_position_delta",
    "token_type_ids",
}


def _import_mm_item_types():
    """Import SGLang multimodal item/output types across v0.5.21 and newer layouts."""
    try:
        from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
    except ImportError:
        from sglang.srt.managers.schedule_batch import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
    return MultimodalDataItem, MultimodalProcessorOutput


def _import_mm_types():
    """Import SGLang multimodal item, output, modality, and format enums across releases."""
    MultimodalDataItem, MultimodalProcessorOutput = _import_mm_item_types()
    try:
        from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
    except ImportError:
        from sglang.srt.managers.schedule_batch import Modality, MultimodalInputFormat
    return MultimodalDataItem, MultimodalProcessorOutput, Modality, MultimodalInputFormat


def supports_routing_labels():
    """Return whether the installed SGLang MultimodalDataItem exposes ``routing_label``."""
    MultimodalDataItem, _ = _import_mm_item_types()
    return "routing_label" in MultimodalDataItem.__struct_fields__


def _has_vision_model(hf_config) -> bool:
    """Return whether ``hf_config`` declares a vision encoder (nested or flattened)."""
    if getattr(hf_config, "vision_config", None) is not None:
        return True
    if getattr(hf_config, "model_type", None) == "deepseek_v41":
        layers = getattr(hf_config, "vision_n_layers", 0)
        return type(layers) is int and layers > 0
    return False


def verify_contract(scheduler):
    """Require a native vision configuration and the layout export hooks."""
    MultimodalDataItem, MultimodalProcessorOutput = _import_mm_item_types()

    if not _has_vision_model(scheduler.model_config.hf_config):
        raise ValueError("managed EPD requires a vision model")
    scheduler_type = type(scheduler)
    for cls, fields in (
        (MultimodalDataItem, _ITEM_FIELDS),
        (MultimodalProcessorOutput, _OUTPUT_FIELDS),
    ):
        missing = fields - set(cls.__struct_fields__)
        if missing:
            raise ValueError(f"managed EPD missing {cls.__name__} fields: {sorted(missing)}")
    for method in (
        "handle_generate_request",
        "_add_request_to_queue",
        "_get_multimodal_inputs",
        "_maybe_compute_mrope_positions",
    ):
        if not callable(getattr(scheduler_type, method, None)):
            raise ValueError(f"managed EPD missing Scheduler.{method}")
    if "req" not in inspect.signature(scheduler_type._add_request_to_queue).parameters:
        raise ValueError("managed EPD queue hook signature changed")
    handle_params = inspect.signature(scheduler_type.handle_generate_request).parameters
    if "mm_input_error" not in handle_params and not any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in handle_params.values()
    ):
        raise ValueError("managed EPD requires handle_generate_request(mm_input_error=...)")


def _proto():
    """Import the generated ``sglang_epd_pb2`` protobuf module lazily."""
    from smg_grpc_proto.generated import sglang_epd_pb2

    return sglang_epd_pb2


def _integers(value, max_elements):
    """Serialize a bounded int32/int64 tensor into a proto IntegerArray."""
    import torch

    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.int32, torch.int64):
        raise ValueError("native position metadata must be an integer tensor")
    if value.numel() > max_elements or value.ndim > 3:
        raise ValueError("native integer metadata exceeds its bound")
    return _proto().IntegerArray(
        shape=list(value.shape), values=value.detach().cpu().reshape(-1).tolist()
    )


def _normalize_grid(grid):
    """Normalize an image/video ``grid_thw`` tensor or list into a 0- or 3-int list."""
    if hasattr(grid, "tolist"):
        grid = grid.tolist()
    if isinstance(grid, list) and len(grid) == 1 and isinstance(grid[0], list):
        grid = grid[0]
    if (
        not isinstance(grid, list)
        or len(grid) not in (0, 3)
        or any(type(v) is not int or v <= 0 for v in grid)
    ):
        raise ValueError("missing managed media grid")
    return grid


def _validate_positive_grid_scalar(value, name):
    """Validate a positive integer scalar or 0-d integer tensor (DeepSeek-V4.1 grid dim)."""
    if type(value) is int:
        if value <= 0:
            raise ValueError(f"invalid managed media {name}: {value!r}")
        return value
    if hasattr(value, "ndim") and hasattr(value, "item"):
        if value.ndim != 0:
            raise ValueError(f"invalid managed media {name} shape: {tuple(value.shape)}")
        if (
            getattr(value, "is_floating_point", lambda: False)()
            or getattr(value, "is_complex", lambda: False)()
        ):
            raise ValueError(f"invalid managed media {name} dtype: {getattr(value, 'dtype', None)}")
        scalar = value.item()
        if type(scalar) is int and scalar > 0:
            return scalar
    raise ValueError(f"invalid managed media {name}: {value!r}")


def _extract_export_grid(data, is_video):
    """Validate per-item ``model_specific_data`` and return its proto ``grid_thw`` list."""
    keys = set(data)
    if is_video:
        if keys - {"video_grid_thw", "second_per_grid_ts"}:
            raise ValueError(f"unsupported managed media metadata: {sorted(data)}")
        return _normalize_grid(data.get("video_grid_thw", []))
    if not keys:
        return []
    if keys == {"image_grid_thw"}:
        return _normalize_grid(data["image_grid_thw"])
    if keys == {"n_vit_h", "n_vit_w"}:
        _validate_positive_grid_scalar(data["n_vit_h"], "n_vit_h")
        _validate_positive_grid_scalar(data["n_vit_w"], "n_vit_w")
        # DeepSeek-V4.1 does not use image_grid_thw or M-RoPE on Decode; omit grid_thw
        # so decode_input never fabricates an unrelated image_grid_thw tensor.
        return []
    raise ValueError(f"unsupported managed media metadata: {sorted(data)}")


def _flatten_floats(raw):
    """Flatten optional video ``second_per_grid_ts`` metadata into a list of floats."""
    if raw is None:
        return []
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, list):
        out = []
        for entry in raw:
            if isinstance(entry, list):
                out.extend(float(v) for v in entry)
            else:
                out.append(float(entry))
        return out
    raise ValueError("invalid managed video timing metadata")


def _supports_compact_proto(pb) -> bool:
    """Return True when the generated PreparedDecodeInput schema includes compact v2 fields."""
    desc = getattr(pb.PreparedDecodeInput, "DESCRIPTOR", None)
    fields = getattr(desc, "fields_by_name", None)
    return (
        fields is not None
        and "unpadded_ids_le" in fields
        and "derive_padded_ids" in fields
        and "mrope_runs_le" in fields
    )


def supports_compact_layout() -> bool:
    """Return True when installed ``smg-grpc-proto`` stubs support compact v2 manifests."""
    try:
        return _supports_compact_proto(_proto())
    except Exception:
        return False


def _pack_u32_le(values) -> tuple[array, bytes]:
    """Pack uint32 token IDs into a little-endian byte buffer using C array storage."""
    arr = values if (isinstance(values, array) and values.typecode == "I") else array("I", values)
    if arr.itemsize != 4:
        raise ValueError("platform array('I') is not 4-byte uint32")
    if sys.byteorder == "little":
        return arr, arr.tobytes()
    swapped = array("I", arr)
    swapped.byteswap()
    return arr, swapped.tobytes()


def extract_unpadded_ids(manifest) -> list[int]:
    """Extract unpadded token IDs from either compact ``unpadded_ids_le`` or legacy ``unpadded_ids``."""
    raw_le = getattr(manifest, "unpadded_ids_le", b"")
    if raw_le:
        if getattr(manifest, "unpadded_ids", None):
            raise ValueError("ambiguous managed unpadded_ids encoding")
        if len(raw_le) % 4 != 0:
            raise ValueError("invalid managed unpadded_ids_le byte length")
        if len(raw_le) > MAX_TOKENS * 4:
            raise ValueError("managed unpadded_ids_le exceeds token bound")
        arr = array("I")
        if arr.itemsize != 4:
            raise ValueError("platform array('I') is not 4-byte uint32")
        arr.frombytes(raw_le)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tolist()
    ids = list(manifest.unpadded_ids)
    if not ids:
        raise ValueError("managed manifest carries no unpadded ids")
    if len(ids) > MAX_TOKENS:
        raise ValueError("managed unpadded_ids exceeds token bound")
    return ids


def _padding_sequence(pad_values: list[int], length: int) -> list[int]:
    """Match SGLang ``MultimodalDataItem.padding_sequence`` deterministically."""
    n_vals = len(pad_values)
    if n_vals == 1:
        return pad_values * length
    repeats, remainder = divmod(length, n_vals)
    return pad_values * repeats + pad_values[:remainder]


def _derive_padded_ids_from_manifest(unpadded_ids: list[int], images) -> list[int]:
    """Reconstruct ``padded_input_ids`` from ``unpadded_ids`` and per-item ``offsets`` / ``pad_values``."""
    padded = list(unpadded_ids)
    count = len(padded)
    last_end = -1
    for item in images:
        vals = list(item.pad_values)
        if not vals:
            raise ValueError("managed D media item lacks pad_values")
        for offset in item.offsets:
            start, end = int(offset.start), int(offset.end)
            if start > end or end >= count or start <= last_end:
                raise ValueError("invalid managed media offset")
            padded[start : end + 1] = _padding_sequence(vals, end - start + 1)
            last_end = end
    return padded


def _matches_derived_padded_ids(arr_u32: array, raw_padded, item_spans) -> bool:
    """Verify in C memory that ``raw_padded`` equals ``unpadded`` with ``item_spans`` substituted."""
    expected = array("q", arr_u32)
    count = len(expected)
    last_end = -1
    for offsets, pad_values in item_spans:
        for start, end in offsets:
            if start < 0 or start > end or end >= count or start <= last_end:
                return False
            expected[start : end + 1] = array("q", _padding_sequence(pad_values, end - start + 1))
            last_end = end
    if isinstance(raw_padded, array) and raw_padded.typecode == "q":
        return raw_padded == expected
    try:
        return array("q", raw_padded) == expected
    except (OverflowError, TypeError):
        return False


def _dense_sint64_bytes(p, seq_len: int, lo: int, hi: int) -> int:
    """Exact encoded payload byte length of ``p`` as packed protobuf ZigZag ``sint64`` values."""
    # ZigZag z(x) = 2*x (x >= 0) or -2*x - 1 (x < 0); z(x) >= 2^(7k) iff x >= 2^(7k-1) or x < -2^(7k-1).
    total = 3 * seq_len
    for shift in (6, 13, 20, 27, 34, 41, 48, 55, 62):
        bound = 1 << shift
        if hi < bound and lo >= -bound:
            break
        total += int(((p >= bound) | (p < -bound)).sum().item())
    return total


def _encode_mrope_runs(value, seq_len: int, *, force: bool = False) -> bytes | None:
    """Compress a ``(3, seq_len)`` integer M-RoPE position tensor into piecewise-affine LE i64 runs."""
    import torch

    if not hasattr(torch, "repeat_interleave"):
        return None
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.int32, torch.int64):
        raise ValueError("native position metadata must be an integer tensor")
    if seq_len <= 0 or seq_len > MAX_TOKENS:
        raise ValueError("native integer metadata exceeds its bound")
    if value.ndim != 2 or tuple(value.shape) != (3, seq_len):
        if force:
            raise ValueError("native position metadata shape must be (3, seq_len)")
        return None
    p = value.detach().cpu().to(dtype=torch.int64)
    lo = int(p.min().item())
    hi = int(p.max().item())
    if seq_len == 1:
        if not force:
            return None
        runs = torch.tensor(
            [[1, int(p[0, 0]), int(p[1, 0]), int(p[2, 0]), 0, 0, 0]], dtype=torch.int64
        )
    else:
        # Guard signed int64 subtraction overflow on extreme values by falling back to dense.
        if lo < -(1 << 62) or hi >= (1 << 62):
            if not force:
                return None
            raise ValueError("native M-RoPE position value exceeds affine diff range")
        diffs = p[:, 1:] - p[:, :-1]
        if seq_len == 2:
            starts_idx = torch.zeros(1, dtype=torch.int64)
        else:
            changed = (diffs[:, 1:] != diffs[:, :-1]).any(dim=0)
            breaks = torch.nonzero(changed, as_tuple=False).flatten() + 1
            starts_idx = torch.cat((torch.zeros(1, dtype=torch.int64), breaks))
        ends_idx = torch.empty_like(starts_idx)
        ends_idx[:-1] = starts_idx[1:]
        ends_idx[-1] = seq_len
        lengths = ends_idx - starts_idx
        # A break at k means diffs[k] != diffs[k-1], so token k still lies on the preceding run's
        # affine line when that run has length >= 2; fold singleton transition runs into it.
        if int(starts_idx.numel()) > 1:
            fold = (lengths[1:] == 1) & (lengths[:-1] >= 2)
            if bool(fold.any()):
                keep = torch.ones(int(starts_idx.numel()), dtype=torch.bool)
                keep[1:] = ~fold
                starts_idx = starts_idx[keep]
                ends_idx = torch.empty_like(starts_idx)
                ends_idx[:-1] = starts_idx[1:]
                ends_idx[-1] = seq_len
                lengths = ends_idx - starts_idx
        runs_bytes = int(starts_idx.numel()) * _MROPE_RUN_BYTES
        if not force and runs_bytes >= 3 * seq_len:
            if runs_bytes >= _dense_sint64_bytes(p, seq_len, lo, hi):
                return None
        start_vals = p[:, starts_idx].T
        clamped = starts_idx.clamp(max=seq_len - 2)
        step_vals = diffs[:, clamped].T.clone()
        step_vals[lengths == 1] = 0
        runs = torch.cat((lengths.unsqueeze(1), start_vals, step_vals), dim=1).contiguous()
    arr = array("q", runs.reshape(-1).tolist())
    if arr.itemsize != 8:
        raise ValueError("platform array('q') is not 8-byte int64")
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def _decode_mrope_runs(raw_le: bytes, seq_len: int):
    """Expand piecewise-affine LE i64 M-RoPE runs back into an exact ``(3, seq_len)`` int64 tensor."""
    import torch

    if seq_len <= 0 or seq_len > MAX_TOKENS:
        raise ValueError("invalid native position shape")
    if not raw_le or len(raw_le) % _MROPE_RUN_BYTES != 0:
        raise ValueError("invalid native M-RoPE run bytes")
    num_runs = len(raw_le) // _MROPE_RUN_BYTES
    if num_runs > seq_len:
        raise ValueError("native M-RoPE run count exceeds prompt length")
    arr = array("q")
    if arr.itemsize != 8:
        raise ValueError("platform array('q') is not 8-byte int64")
    arr.frombytes(raw_le)
    if sys.byteorder != "little":
        arr.byteswap()
    min_i64 = -(1 << 63)
    max_i64 = (1 << 63) - 1
    for base in range(0, len(arr), 7):
        run_len = arr[base]
        if run_len <= 0 or run_len > seq_len:
            raise ValueError("invalid native position shape")
        last_step = run_len - 1
        for axis in range(3):
            end_pos = arr[base + 1 + axis] + arr[base + 4 + axis] * last_step
            if end_pos < min_i64 or end_pos > max_i64:
                raise ValueError("native M-RoPE run position overflow")
    runs = torch.tensor(arr, dtype=torch.int64).reshape(num_runs, 7)
    lengths = runs[:, 0]
    if int(lengths.sum().item()) != seq_len:
        raise ValueError("invalid native position shape")
    starts = runs[:, 1:4].T
    steps = runs[:, 4:7].T
    run_ids = torch.repeat_interleave(torch.arange(num_runs, dtype=torch.int64), lengths)
    run_starts = lengths.cumsum(0) - lengths
    offsets = torch.arange(seq_len, dtype=torch.int64) - run_starts[run_ids]
    return (starts[:, run_ids] + steps[:, run_ids] * offsets.unsqueeze(0)).contiguous()


def export_layout(req, binding, *, require_mrope=True):
    """Observe finalized P input before bootstrap; copy metadata, not embedding storage."""
    pb = _proto()
    mm = req.multimodal_inputs
    if req.to_finish is not None or mm is None or req.rid != binding.prefill_rid:
        raise ValueError("managed P has no successful final multimodal layout")
    raw_unpadded = req.origin_input_ids_unpadded
    raw_padded = req.origin_input_ids
    seq_len = len(raw_unpadded) if raw_unpadded is not None else 0
    padded_len = len(raw_padded) if raw_padded is not None else 0
    if not seq_len or seq_len != padded_len:
        raise ValueError(
            f"managed P native prompt lengths are invalid: unpadded={seq_len}, padded={padded_len}"
        )
    if padded_len > MAX_TOKENS:
        raise ValueError(
            f"managed P native prompt length ({padded_len}) exceeds limit ({MAX_TOKENS})"
        )
    if not 0 < len(mm.mm_items) <= MAX_IMAGES:
        raise ValueError("managed P media count exceeds capability")
    layout_contract = getattr(binding, "layout_contract", "")
    if layout_contract and layout_contract not in SUPPORTED_LAYOUTS:
        raise ValueError(f"unsupported managed layout contract: {layout_contract!r}")
    compact = layout_contract == LAYOUT_COMPACT
    if compact and not _supports_compact_proto(pb):
        raise ValueError("compact managed layout requires updated smg-grpc-proto")
    legacy_ids = (
        {}
        if compact
        else {
            "unpadded_ids": list(raw_unpadded),
            "padded_ids": list(raw_padded),
        }
    )
    output = pb.PreparedDecodeInput(
        version=1,
        binding=binding,
        image_token_id=mm.im_token_id or 0,
        image_start_id=mm.im_start_id or 0,
        image_end_id=mm.im_end_id or 0,
        video_token_id=getattr(mm, "video_token_id", None) or 0,
        **legacy_ids,
    )
    item_spans = []
    for index, item in enumerate(mm.mm_items):
        if item.modality.name not in ("IMAGE", "VIDEO"):
            raise ValueError("managed EPD only supports image and video media")
        is_video = item.modality.name == "VIDEO"
        data = item.model_specific_data
        grid_thw = _extract_export_grid(data, is_video)
        raw_identity = getattr(item, "identity", None)
        if isinstance(raw_identity, (bytes, bytearray)) and len(raw_identity) == 32:
            full_identity = bytes(raw_identity)
        else:
            if item.hash is None or item.pad_value is None:
                raise ValueError("managed P media item lacks identity and hash/pad_value")
            full_identity = hashlib.sha256(
                f"smg-epd-v0521-item:{item.modality.name}:{item.hash}:{item.pad_value}".encode()
            ).digest()
        raw_pad_values = getattr(item, "pad_values", None)
        if raw_pad_values:
            pad_values = list(raw_pad_values)
        elif item.pad_value is not None:
            pad_values = [item.pad_value]
        else:
            raise ValueError("managed P media item lacks pad_value")
        offsets = list(item.offsets)
        item_spans.append((offsets, pad_values))
        output.images.add(
            occurrence=index,
            full_identity=full_identity,
            pad_values=pad_values,
            processor_fingerprint=getattr(item, "processor_fingerprint", None),
            offsets=[pb.Offset(start=start, end=end) for start, end in offsets],
            native_format=item.format.value,
            grid_thw=grid_thw,
            routing_label=getattr(item, "routing_label", None),
            native_hash=item.hash,
            modality=2 if is_video else 1,
            second_per_grid_ts=_flatten_floats(
                data.get("second_per_grid_ts") if is_video else None
            ),
        )
    if compact:
        arr_u32, output.unpadded_ids_le = _pack_u32_le(raw_unpadded)
        if _matches_derived_padded_ids(arr_u32, raw_padded, item_spans):
            output.derive_padded_ids = True
        else:
            logging.getLogger(__name__).debug(
                "managed P derived padded_ids mismatch rid=%s; falling back to explicit padded_ids",
                req.rid,
            )
            output.padded_ids.extend(raw_padded)
    has_mrope = (
        require_mrope or mm.mrope_positions is not None or mm.mrope_position_delta is not None
    )
    if has_mrope:
        runs_le = _encode_mrope_runs(mm.mrope_positions, seq_len) if compact else None
        if runs_le is not None:
            output.mrope_runs_le = runs_le
        else:
            output.mrope_positions.CopyFrom(_integers(mm.mrope_positions, MAX_TOKENS * 3))
        output.mrope_delta.CopyFrom(_integers(mm.mrope_position_delta, 1))
    token_types = getattr(mm, "token_type_ids", None)
    if token_types is None:
        token_types = getattr(req, "token_type_ids", None)
    if token_types is not None:
        output.token_types.CopyFrom(_integers(token_types, MAX_TOKENS))
    byte_size_fn = getattr(output, "ByteSize", None)
    if callable(byte_size_fn) and byte_size_fn() > MAX_MANIFEST_BYTES:
        if has_mrope and getattr(output, "mrope_runs_le", b""):
            output.mrope_runs_le = b""
            output.mrope_positions.CopyFrom(_integers(mm.mrope_positions, MAX_TOKENS * 3))
        if byte_size_fn() > MAX_MANIFEST_BYTES:
            raise ValueError("managed P manifest exceeds byte limit")
    return output


def decode_input(manifest, *, require_mrope=True):
    """Construct metadata-only native input; no media IO or processor is reachable."""
    import torch

    MultimodalDataItem, MultimodalProcessorOutput, Modality, MultimodalInputFormat = (
        _import_mm_types()
    )
    raw_item_fields = getattr(MultimodalDataItem, "__struct_fields__", None)
    item_fields = set(raw_item_fields) if raw_item_fields is not None else None

    if not supports_routing_labels() and any(
        item.HasField("routing_label") for item in manifest.images
    ):
        raise ValueError("native engine does not support media routing labels")
    items = []
    for item in manifest.images:
        is_video = getattr(item, "modality", 1) == 2
        grid_key = "video_grid_thw" if is_video else "image_grid_thw"
        model_specific_data = (
            {grid_key: torch.tensor([list(item.grid_thw)], dtype=torch.int64)}
            if item.grid_thw
            else {}
        )
        if is_video and getattr(item, "second_per_grid_ts", None):
            model_specific_data["second_per_grid_ts"] = torch.tensor(
                list(item.second_per_grid_ts), dtype=torch.float32
            )
        extra_item = {}
        if item_fields is None or "identity" in item_fields:
            extra_item["identity"] = bytes(item.full_identity)
        if item_fields is None or "pad_values" in item_fields:
            extra_item["pad_values"] = tuple(item.pad_values)
        if item_fields is None or "processor_fingerprint" in item_fields:
            extra_item["processor_fingerprint"] = (
                item.processor_fingerprint if item.HasField("processor_fingerprint") else None
            )
        if item.HasField("routing_label"):
            extra_item["routing_label"] = item.routing_label
        items.append(
            MultimodalDataItem(
                modality=Modality.VIDEO if is_video else Modality.IMAGE,
                hash=item.native_hash,
                pad_value=item.pad_values[0],
                offsets=[(o.start, o.end) for o in item.offsets],
                format=MultimodalInputFormat(item.native_format),
                feature=None,
                precomputed_embeddings=None,
                keep_device_embedding=False,
                model_specific_data=model_specific_data,
                **extra_item,
            )
        )

    def tensor(array):
        return torch.tensor(array.values, dtype=torch.int64).reshape(tuple(array.shape))

    extra_output = (
        {"video_token_id": getattr(manifest, "video_token_id", 0) or None}
        if "video_token_id" in MultimodalProcessorOutput.__struct_fields__
        else {}
    )
    binding = getattr(manifest, "binding", None)
    layout_contract = getattr(binding, "layout_contract", "") if binding is not None else ""
    if layout_contract:
        if layout_contract not in SUPPORTED_LAYOUTS:
            raise ValueError(f"unsupported managed layout contract: {layout_contract!r}")
        if layout_contract == LAYOUT and (
            getattr(manifest, "unpadded_ids_le", b"")
            or getattr(manifest, "derive_padded_ids", False)
            or getattr(manifest, "mrope_runs_le", b"")
        ):
            raise ValueError("compact managed manifest fields require layout contract v2")
    unpadded_ids = extract_unpadded_ids(manifest)
    if getattr(manifest, "derive_padded_ids", False):
        if getattr(manifest, "padded_ids", None):
            raise ValueError("ambiguous managed padded_ids encoding")
        padded_ids = _derive_padded_ids_from_manifest(unpadded_ids, manifest.images)
    else:
        padded_ids = list(manifest.padded_ids)
        if len(padded_ids) != len(unpadded_ids):
            raise ValueError("incomplete managed media layout")
    output = MultimodalProcessorOutput(
        mm_items=items,
        input_ids=unpadded_ids,
        padded_input_ids=padded_ids,
        im_token_id=manifest.image_token_id or None,
        im_start_id=manifest.image_start_id or None,
        im_end_id=manifest.image_end_id or None,
        **extra_output,
    )
    raw_runs = getattr(manifest, "mrope_runs_le", b"")
    has_positions = manifest.HasField("mrope_positions")
    if has_positions and raw_runs:
        raise ValueError("ambiguous native M-RoPE positions")
    if has_positions:
        output.mrope_positions = tensor(manifest.mrope_positions)
        output.mrope_position_delta = tensor(manifest.mrope_delta)
    elif raw_runs:
        if not manifest.HasField("mrope_delta"):
            raise ValueError("incomplete native M-RoPE positions")
        output.mrope_positions = _decode_mrope_runs(raw_runs, len(unpadded_ids))
        output.mrope_position_delta = tensor(manifest.mrope_delta)
    elif require_mrope:
        raise ValueError("managed model requires native M-RoPE positions")
    if manifest.HasField("token_types"):
        output.token_type_ids = tensor(manifest.token_types)
    return output
