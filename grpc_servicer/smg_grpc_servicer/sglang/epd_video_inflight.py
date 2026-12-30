"""Ephemeral GPU-resident in-flight video embedding store and readiness-gated publication."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import sys
import threading
from collections import OrderedDict
from types import SimpleNamespace

from .epd_staging_pool import _get_device_module, _prepare_device_sync

logger = logging.getLogger(__name__)
_MAX_ENTRIES, _MIN_FREE_VRAM_BYTES = 4, 4 << 30
_KNOWN_MM_KEYS = frozenset(
    ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts", "video_timestamps")
)
_PUBLISH_SCOPE = contextvars.ContextVar("_EPHEMERAL_VIDEO_PUBLISH_SCOPE", default=None)


class _EphemeralVideoEmbeddingStore:
    """Refcounted GPU-only video store that evicts each entry as soon as its last peer ends."""

    def __init__(self, *, max_entries: int = _MAX_ENTRIES):
        self._lock, self._max_entries = threading.Lock(), max(1, int(max_entries))
        self._interest: dict[bytes, int] = {}
        self._entries: OrderedDict[bytes, tuple[object, int]] = OrderedDict()
        self._rids: dict[str, frozenset[bytes]] = {}
        self._reserved: dict[int, tuple[bytes, int]] = {}
        self._next_res_id = self.total_bytes = self._reserved_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _dec_key_locked(self, k: bytes) -> None:
        if (rem := self._interest.get(k, 0) - 1) <= 0:
            self._interest.pop(k, None)
            if (d := self._entries.pop(k, None)) is not None:
                self.total_bytes = max(0, self.total_bytes - d[1])
        else:
            self._interest[k] = rem

    def _drop_rid_locked(self, rid: str) -> None:
        for k in self._rids.pop(rid, ()):
            self._dec_key_locked(k)

    def _has_peers_locked(self, key: bytes, rids) -> bool:
        own = sum(1 for r in set(rids or ()) if key in self._rids.get(r, ()))
        return self._interest.get(key, 0) > own

    def _admit_locked(self, key: bytes, nb: int, rids, cap: int) -> str:
        if nb <= 0 or nb > cap or not self._has_peers_locked(key, rids):
            return "reject"
        if key in self._entries:
            self._entries.move_to_end(key)
            return "present"
        rc, rnb = len(self._reserved), self._reserved_bytes
        if rc + 1 > self._max_entries or rnb + nb > cap:
            return "reject"
        while self._entries and (
            len(self._entries) + rc + 1 > self._max_entries or self.total_bytes + rnb + nb > cap
        ):
            self.total_bytes = max(0, self.total_bytes - self._entries.popitem(last=False)[1][1])
        return "ok"

    def register(self, keys, *, rid: str) -> str | None:
        unique = frozenset(bytes(k) for k in keys if isinstance(k, (bytes, bytearray)))
        ordered = tuple(unique)
        with self._lock:
            self._drop_rid_locked(rid)
            if not unique:
                return None
            last_done = None
            try:
                for k in ordered:
                    self._interest[k] = self._interest.get(k, 0) + 1
                    last_done = k
                self._rids[rid] = unique
            except BaseException:
                self._rids.pop(rid, None)
                if last_done is not None:
                    for k in ordered:
                        self._dec_key_locked(k)
                        if k is last_done:
                            break
                raise
        return rid

    def release(self, *rids: str) -> None:
        with self._lock:
            for rid in rids:
                if rid is not None:
                    self._drop_rid_locked(rid)

    def has_waiting_peers(self, key: bytes, *, active_rids=()) -> bool:
        with self._lock:
            return self._has_peers_locked(key, active_rids)

    def get(self, key: bytes, *, expected_rows: int, device):
        with self._lock:
            if (entry := self._entries.get(key)) is None:
                return None
            t, shp = entry[0], getattr(entry[0], "shape", None)
            if getattr(t, "device", None) != device or not shp or int(shp[0]) != expected_rows:
                return None
            self._entries.move_to_end(key)
            return t

    def reserve_if_awaited(self, key: bytes, nb: int, *, rids=(), max_store: int) -> int | None:
        with self._lock:
            if self._admit_locked(key, nb, rids, max_store) != "ok":
                return None
            self._next_res_id += 1
            self._reserved[self._next_res_id] = (key, nb)
            self._reserved_bytes += nb
            return self._next_res_id

    def release_reservation(self, res_id: int | None) -> None:
        with self._lock:
            if (cur := self._reserved.pop(res_id, None)) is not None:
                self._reserved_bytes = max(0, self._reserved_bytes - cur[1])

    def commit_reservation(self, res_id: int, tensor, *, rids=(), max_store: int) -> bool:
        try:
            nb = _tensor_nbytes(tensor)
        except BaseException:
            self.release_reservation(res_id)
            raise
        with self._lock:
            if (cur := self._reserved.pop(res_id, None)) is None:
                return False
            self._reserved_bytes = max(0, self._reserved_bytes - cur[1])
            if (state := self._admit_locked(cur[0], nb, rids, max_store)) == "ok":
                self._entries[cur[0]] = (tensor, nb)
                self.total_bytes += nb
            return state != "reject"

    def evict(self, *keys: bytes) -> None:
        with self._lock:
            for k in keys:
                if (d := self._entries.pop(k, None)) is not None:
                    self.total_bytes = max(0, self.total_bytes - d[1])

    def clear(self) -> None:
        with self._lock:
            for d in (self._rids, self._interest, self._entries, self._reserved):
                d.clear()
            self.total_bytes = self._reserved_bytes = 0


class _EphemeralVideoPublishScope:
    """Hold freshly cloned GPU video slices provisional until the readiness fence succeeds."""

    __slots__ = ("_pending", "_token")

    def __init__(self):
        self._pending, self._token = [], None

    def __bool__(self) -> bool:
        return bool(self._pending)

    def __enter__(self):
        self._token = _PUBLISH_SCOPE.set(self)
        return self

    def __exit__(self, *exc):
        try:
            self.discard()
        finally:
            _PUBLISH_SCOPE.reset(self._token)

    def add(self, store, res_id: int, tensor, cap: int, rids=()) -> None:
        self._pending.append((store, res_id, tensor, cap, rids))

    def commit(self) -> None:
        try:
            while self._pending:
                store, res_id, entry_t, cap, rids = self._pending.pop(0)
                try:
                    store.commit_reservation(res_id, entry_t, rids=rids, max_store=cap)
                finally:
                    store.release_reservation(res_id)
        finally:
            self.discard()

    def discard(self) -> None:
        while self._pending:
            store, res_id, *_ = self._pending.pop(0)
            store.release_reservation(res_id)


async def _confirm_device_ready(device) -> bool:
    if getattr(device, "type", "cpu") == "cpu":
        return True
    event, stream, sync = _prepare_device_sync(device)
    if event is None and sync is None:
        return False
    if event is not None:
        event.record(stream)
    from .epd_encoder import _sync_and_confirm

    ok, cancelled = await _sync_and_confirm(event, sync)
    if cancelled:
        raise asyncio.CancelledError
    return bool(ok)


def _is_allocation_oom(exc: BaseException) -> bool:
    if exc.__context__ is not None or exc.__cause__ is not None:
        return False
    oom = getattr(sys.modules.get("torch"), "OutOfMemoryError", None)
    if isinstance(oom, type) and isinstance(exc, oom):
        return True
    msg = str(exc).lower() if isinstance(exc, RuntimeError) else ""
    return "out of memory" in msg or bool(re.search(r"\boom\b", msg))


def _tensor_nbytes(t, *, include_storage: bool = True) -> int:
    try:
        raw = getattr(t, "nbytes", None)
        logical = raw if isinstance(raw, int) else int(t.numel()) * int(t.element_size())
    except Exception:
        logical = 0
    if include_storage:
        try:
            sb = t.untyped_storage().nbytes()
            return sb if isinstance(sb, int) and sb > logical else logical
        except Exception:
            pass
    return logical


def _ephemeral_video_store_budget_bytes(device, nbytes: int) -> int | None:
    """Return bounded store cap when device VRAM headroom allows retaining ``nbytes``."""
    if getattr(device, "type", "cpu") == "cpu" or nbytes <= 0:
        return None
    mod, idx = _get_device_module(device), getattr(device, "index", None)
    args = (idx,) if idx is not None else ()
    try:
        free, total = mod.mem_get_info(*args)
    except Exception:
        free, total = -1, 0
    if not (isinstance(free, int) and isinstance(total, int) and free >= 0 and total > 0):
        logger.debug("Ephemeral video refused: mem_get_info unavailable on %s", device)
        return None
    try:
        r, a = mod.memory_reserved(*args), mod.memory_allocated(*args)
        reclaim = r - a if isinstance(r, int) and isinstance(a, int) and r > a >= 0 else 0
    except Exception:
        reclaim = 0
    avail = min(total, free + reclaim)
    cap = min(avail // 2, total // 4)
    if avail < max(_MIN_FREE_VRAM_BYTES, total // 4) or avail < 3 * nbytes or nbytes > cap:
        msg = "Ephemeral video refused on %s: free=%d reclaimable=%d total=%d nbytes=%d"
        logger.debug(msg, device, free, reclaim, total, nbytes)
        return None
    return cap


def _prefix_mm_cache_enabled(encoder) -> bool:
    if getattr(getattr(encoder, "server_args", None), "enable_prefix_mm_cache", False):
        return True
    rt_ctx = sys.modules.get("sglang.srt.runtime_context")
    if rt_ctx is None:
        try:
            import sglang.srt.runtime_context as rt_ctx
        except ModuleNotFoundError as exc:
            if (exc.name or "") in ("sglang", "sglang.srt", "sglang.srt.runtime_context"):
                return False
            logger.warning(
                "Failed to import sglang.srt.runtime_context (%s); using original", str(exc)
            )
            return True
        except Exception as exc:
            logger.warning(
                "Failed to import sglang.srt.runtime_context (%s); using original", str(exc)
            )
            return True
    get_mm = getattr(rt_ctx, "get_mm", None)
    if not callable(get_mm):
        return False
    try:
        return bool(getattr(get_mm(), "enable_prefix_mm_cache", False))
    except Exception as exc:
        logger.warning("Failed to query prefix MM cache config (%s); using original", str(exc))
        return True


def _ephemeral_video_tp_supported(encoder) -> bool:
    from .epd_encoder import _resolve_encoder_tp_size, _resolve_tp_video_cpu_sync

    tp_size = _resolve_encoder_tp_size(encoder)
    return tp_size == 1 or _resolve_tp_video_cpu_sync(encoder, tp_size) is not None


def _get_ephemeral_video_store(encoder, *, create: bool = False):
    if encoder is None or getattr(encoder, "rank", 0) != 0:
        return None
    if not _ephemeral_video_tp_supported(encoder):
        return None
    if (store := getattr(encoder, "_smg_ephemeral_video_store", None)) is None and create:
        store = encoder._smg_ephemeral_video_store = _EphemeralVideoEmbeddingStore()
    return store


def _derive_compact_video_item_keys(encoder, modality_name, artifact_v2):
    """Pre-derive compact video item keys on arrival to track overlapping bursts."""
    if not isinstance(artifact_v2, dict) or artifact_v2.get("kind") != "compact":
        return ()
    ns = getattr(getattr(encoder, "preprocessor", None), "stable_identity_ns", None)
    if ns is None or not (batches := artifact_v2.get("batches") or ()):
        return ()
    import torch

    from .epd_encoder import _derive_compact_batch_keys, _validate_video_timestamps

    keys = []
    for b in batches:
        grids, hashes = b.get("grid_thw") or (), b.get("item_hashes") or ()
        raw_spg, raw_vts = b.get("second_per_grid_ts"), b.get("video_timestamps")
        if not grids or len(hashes) != len(grids) or (raw_spg is not None and raw_vts is not None):
            return ()
        try:
            spg = None
            if raw_spg is not None:
                shp = b.get("second_per_grid_shape") or [len(raw_spg)]
                spg = torch.tensor(raw_spg, dtype=torch.float32).reshape(shp)
            vts = _validate_video_timestamps(raw_vts, grids) if raw_vts is not None else None
            keys.extend(_derive_compact_batch_keys(ns, modality_name, hashes, grids, spg, vts))
        except Exception:
            return ()
    return keys


def _register_ephemeral_video_interest(encoder, modality_name, artifact_v2, item_count, rid):
    if getattr(
        encoder, "transfer_backend", None
    ) != "mooncake" or not _ephemeral_video_tp_supported(encoder):
        return None, None
    keys = _derive_compact_video_item_keys(encoder, modality_name, artifact_v2)
    if not keys or len(keys) != item_count:
        return None, None
    store = _get_ephemeral_video_store(encoder, create=True)
    return (store, store.register(keys, rid=rid)) if store is not None else (None, None)


def _slice_video_preproc_for_forward(preproc, fwd, n_items):
    mm = getattr(preproc, "mm_inputs", None)
    if not isinstance(mm, dict) or hasattr(mm, "mm_items") or not set(mm).issubset(_KNOWN_MM_KEYS):
        return None
    if fwd is None or len(fwd) == n_items:
        return preproc
    sliced = dict(mm)
    for k in ("second_per_grid_ts", "video_timestamps"):
        if (val := mm.get(k)) is not None:
            try:
                if len(val) != n_items:
                    return None
                sliced[k] = [val[i] for i in fwd] if isinstance(val, (list, tuple)) else val[fwd]
            except (TypeError, IndexError, KeyError, RuntimeError):
                return None
    return SimpleNamespace(
        mm_inputs=sliced, grid_thw=preproc.grid_thw, token_counts=preproc.token_counts
    )


async def _retain_ephemeral_video_slices(store, keys, slices, fwd, rids, device):
    """Clone awaited GPU video slices into compact storage and publish after device sync."""
    import torch

    outer = _PUBLISH_SCOPE.get()
    scope = outer if outer is not None else _EphemeralVideoPublishScope()
    try:
        for slc, rep_idx in zip(slices, fwd):
            key = keys[rep_idx]
            if not store.has_waiting_peers(key, active_rids=rids):
                continue
            nb = _tensor_nbytes(slc, include_storage=False)
            cap = _ephemeral_video_store_budget_bytes(slc.device, nb)
            res_id = store.reserve_if_awaited(key, nb, rids=rids, max_store=cap) if cap else None
            if res_id is None:
                continue
            try:
                with torch.no_grad():
                    entry_t = slc.detach().clone()
            except BaseException as exc:
                if not _is_allocation_oom(exc):
                    raise
                logger.warning("Skipping ephemeral GPU video clone after OOM (%d B)", nb)
            else:
                if _tensor_nbytes(entry_t) <= cap:
                    scope.add(store, res_id, entry_t, cap, rids)
                    res_id = None
            finally:
                store.release_reservation(res_id)
        if outer is None and scope:
            if await _confirm_device_ready(device):
                scope.commit()
            else:
                logger.debug(
                    "Skipping ephemeral GPU video publish: fence unavailable on %s", device
                )
    finally:
        if outer is None:
            scope.discard()
