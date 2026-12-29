"""Per-item encoder embedding LRU cache and off-loop chunked D2H worker."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from collections import OrderedDict, deque

_EPD_ENCODER_MODULE = f"{__package__}.epd_encoder" if __package__ else "epd_encoder"
logger = logging.getLogger(_EPD_ENCODER_MODULE)

_DEFAULT_ITEM_CACHE_MB = 16384
_D2H_BOUNCE_BYTES = 32 * 1024 * 1024
ITEM_CACHE_MB_ENV = "SMG_SGLANG_ENCODER_ITEM_CACHE_MB"
_SGLANG_CACHE_MB_ENV = "SGLANG_VLM_CACHE_SIZE_MB"
_DEFAULTS = {
    "_DEFAULT_ITEM_CACHE_MB": _DEFAULT_ITEM_CACHE_MB,
    "_D2H_BOUNCE_BYTES": _D2H_BOUNCE_BYTES,
    "ITEM_CACHE_MB_ENV": ITEM_CACHE_MB_ENV,
    "_SGLANG_CACHE_MB_ENV": _SGLANG_CACHE_MB_ENV,
}


def _epd_encoder_module():
    """Return the parent ``epd_encoder`` module, importing it lazily on standalone use."""
    mod = sys.modules.get(_EPD_ENCODER_MODULE)
    if mod is None:
        from . import epd_encoder as mod
    return mod


def _epd_global(name):
    """Resolve a module constant from ``_DEFAULTS``, honoring patches on either module.

    Covers ``_DEFAULT_ITEM_CACHE_MB``, ``_D2H_BOUNCE_BYTES``, ``ITEM_CACHE_MB_ENV``,
    and ``_SGLANG_CACHE_MB_ENV`` on ``epd_item_cache`` or re-exporting ``epd_encoder``.
    """
    val = globals()[name]
    default = _DEFAULTS[name]
    if val is not default and val != default:
        return val
    mod = sys.modules.get(_EPD_ENCODER_MODULE)
    return getattr(mod, name, val) if mod is not None else val


def _err(exc):
    """Delegate error formatting to ``epd_encoder._err``."""
    return _epd_encoder_module()._err(exc)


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
    item_env = _epd_global("ITEM_CACHE_MB_ENV")
    raw = os.environ.get(item_env)
    if raw is not None:
        return _parse_non_negative_int_env(item_env, raw.strip()) * 1024 * 1024
    sglang_env = _epd_global("_SGLANG_CACHE_MB_ENV")
    sglang_raw = os.environ.get(sglang_env)
    if sglang_raw is not None and sglang_raw.strip() != "":
        return _parse_non_negative_int_env(sglang_env, sglang_raw.strip()) * 1024 * 1024
    default_bytes = _epd_global("_DEFAULT_ITEM_CACHE_MB") * 1024 * 1024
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


def _resolve_inflight_future(fut):
    if not fut.done():
        fut.set_result(None)


def _wake_inflight_waiters(waiters):
    for loop, fut in waiters:
        try:
            loop.call_soon_threadsafe(_resolve_inflight_future, fut)
        except Exception:
            pass


def _tensor_is_pinned(tensor):
    """Return whether ``tensor`` is backed by page-locked host memory."""
    is_pinned = getattr(tensor, "is_pinned", None)
    try:
        return bool(is_pinned()) if callable(is_pinned) else False
    except Exception:
        return False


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
        """Await active off-loop D2H copies for ``keys`` up to ``timeout`` seconds.

        Returns True when at least one key was waited on or already became resident,
        and False when no key was in-flight or resident (or the cache is closed).
        """
        if not keys or (timeout is not None and timeout <= 0):
            return False
        loop = asyncio.get_running_loop()
        pending = []
        any_resident = False
        try:
            with self._lock:
                if self._closed:
                    return False
                if not self._inflight:
                    return any(key in self._entries for key in keys)
                seen = set()
                for key in keys:
                    if key in seen:
                        continue
                    seen.add(key)
                    if key in self._inflight:
                        fut = loop.create_future()
                        pending.append((key, fut))
                        self._inflight_waiters.setdefault(key, []).append((loop, fut))
                    elif key in self._entries:
                        any_resident = True
            if not pending:
                return any_resident
            await asyncio.wait_for(
                asyncio.gather(*(fut for _, fut in pending)),
                timeout=timeout,
            )
            return True
        except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
            logger.debug(
                "Item-cache in-flight D2H wait timed out after %.0f ms (%d keys)",
                (timeout or 0.0) * 1000.0,
                len(pending),
            )
            return True
        except MemoryError:
            return True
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

    def get(self, key, *, pin=False, expected_rows=None):
        """Look up a cached item embedding, mark MRU, and optionally pin against eviction.

        When ``expected_rows`` is set, entries without a matching leading dimension are dropped
        (if unpinned) and rejected before updating LRU order or acquiring an eviction pin.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            if expected_rows is not None:
                shape = getattr(entry, "shape", None)
                if not shape or int(shape[0]) != expected_rows:
                    can_drop = key not in self._pinned_keys
                    logger.warning(
                        "Item-cache entry %s has %s rows but the item needs %d; %s",
                        key.hex()[:16] if isinstance(key, (bytes, bytearray)) else key,
                        (shape[0] if shape else 0) if shape is not None else None,
                        expected_rows,
                        "dropping hit" if can_drop else "ignoring pinned hit",
                    )
                    if can_drop:
                        nbytes = int(entry.numel()) * int(entry.element_size())
                        new_bytes = max(0, self.current_bytes - nbytes)
                        if isinstance(key, (bytes, bytearray)):
                            self._pending_evictions.append(key.hex())
                        self._entries.pop(key)
                        self.current_bytes = new_bytes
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
                size = min(_epd_global("_D2H_BOUNCE_BYTES"), self.max_bytes)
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
                epd_mod = _epd_encoder_module()
                if not epd_mod._drain_device_copy(
                    stream=copy_stream, device_sync=getattr(mod, "synchronize", None)
                ):
                    with self._lock:
                        self._d2h_quarantined = True
                    epd_mod._pin_unconfirmed_copy_refs((bounce, bounce_mem, src_c))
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
