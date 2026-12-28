"""Mooncake pre-registered staging slab, fused pre-staging, and device-sync helpers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import os
import sys
import threading
import time
import weakref
from collections import deque

from .epd_item_cache import _parse_non_negative_int_env

_EPD_ENCODER_MODULE = f"{__package__}.epd_encoder" if __package__ else "epd_encoder"
logger = logging.getLogger(_EPD_ENCODER_MODULE)


def _epd_global(name):
    """Resolve a patchable object from ``_DEFAULTS``, honoring patches on either module.

    Covers ``_PINNED_FAILED_SLABS``, ``_available_device_memory_bytes``,
    ``_mooncake_staging_pool_bytes``, ``_resolve_encoder_device``, and
    ``_pin_unconfirmed_copy_refs`` on ``epd_staging_pool`` or re-exporting ``epd_encoder``.
    """
    val = globals()[name]
    if val is not _DEFAULTS[name]:
        return val
    mod = sys.modules.get(_EPD_ENCODER_MODULE)
    return getattr(mod, name, val) if mod is not None else val


_DEFAULT_MOONCAKE_POOL_MB = 2048
_MIN_AUTO_MOONCAKE_POOL_FREE_BYTES = 256 * 1024 * 1024
_STAGING_POOL_WARN_INTERVAL_SECONDS = 60.0
_STAGING_POOL_POLL_INTERVAL_SECONDS = 0.005
_STAGING_POOL_MAX_QUERY_RETRIES = 3
_STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS = 0.05
MOONCAKE_POOL_MB_ENV = "SMG_SGLANG_ENCODER_MOONCAKE_POOL_MB"
_PINNED_FAILED_SLABS_LOCK = threading.RLock()
_PINNED_FAILED_SLABS = []
_PINNED_FAILED_SLABS_FALLBACK_HEAD = None
_QUARANTINE_LOCK_OWNER = None
_DEFERRED_TEARDOWN_HEAD = None
_PINNED_UNCONFIRMED_COPY_REFS_LOCK = threading.RLock()
_PINNED_UNCONFIRMED_COPY_REFS = []


def _concat_deferred_teardowns(head1, head2):
    """Concatenate two intrusive deferred-teardown lists without allocating."""
    if head1 is None:
        return head2
    if head2 is None:
        return head1
    tail = head1
    while tail[2] is not None:
        tail = tail[2]
    tail[2] = head2
    return head1


def _release_teardown_claims(head):
    """Restore retryability for unstarted claims in intrusive list ``head`` without allocating."""
    cur = head
    while cur is not None:
        nxt = cur[2]
        pool = cur[0]
        cur[0] = None
        cur[1] = None
        cur[2] = None
        pool._release_own_teardown_claim()
        cur = nxt


def _finish_deferred_teardowns(head):
    """Complete claimed teardowns from intrusive list ``head`` outside quarantine locks."""
    cur = head
    while cur is not None:
        nxt = cur[2]
        pool = cur[0]
        base = cur[1]
        cur[0] = None
        cur[1] = None
        cur[2] = None
        try:
            pool._teardown_registered_buffer(base)
        except BaseException:
            _release_teardown_claims(nxt)
            raise
        cur = nxt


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
    free_bytes = _epd_global("_available_device_memory_bytes")(device)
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
    try:
        query = getattr(event, "query", None)
        if not callable(query):
            return False, None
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
        self._quarantine_node = [None, None]
        self._teardown_node = [None, None, None]
        self._lock = threading.Lock()
        self._last_fallback_warn = -math.inf
        self.hits = 0
        self.direct_hits = 0
        self.fallbacks = 0
        self._buffer = torch.empty(size_bytes, dtype=torch.uint8, device=self.device)
        self.base = int(self._buffer.data_ptr())
        try:
            engine.register(self.base, size_bytes)
        except BaseException:
            self._buffer = None
            raise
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
        active_deferred = None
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
                    entry = self._deferred_releases.popleft()
                except IndexError:
                    break
                active_deferred = entry
                slot_id, event = entry
                if slot_id not in self._inflight:
                    active_deferred = None
                    continue
                if event is None:
                    self._release_slot_locked(slot_id)
                    active_deferred = None
                    continue
                complete, err = _query_device_event(event)
                if complete:
                    self._release_slot_locked(slot_id)
                    active_deferred = None
                elif err is not None:
                    failed_at = time.monotonic()
                    query_errors.append((slot_id, err))
                    if _STAGING_POOL_MAX_QUERY_RETRIES <= 1 and self._closing:
                        self._pinned_failed_slots.add(slot_id)
                        active_deferred = None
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
                        active_deferred = None
                else:
                    still_pending.append((slot_id, event, 0, None, 0.0))
                    active_deferred = None
                    newly_parked.append(slot_id)
        finally:
            if active_deferred is not None:
                self._deferred_releases.appendleft(active_deferred)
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
                str(err),
            )
        for slot_id, fail_count, err in permanently_pinned:
            logger.warning(
                "Mooncake staging slot %d on %s permanently pinned after %d event.query() "
                "failure(s); slab will stay registered until process exit: %s",
                slot_id,
                self.device,
                fail_count,
                str(err),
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
            try:
                self._log_drain_events(query_errors, parked, pinned, pinned_slab)
            except BaseException:
                if teardown_base is not None:
                    self._release_own_teardown_claim()
                raise
            if teardown_base is not None:
                if _QUARANTINE_LOCK_OWNER is threading.current_thread():
                    global _DEFERRED_TEARDOWN_HEAD
                    node = self._teardown_node
                    node[0] = self
                    node[1] = teardown_base
                    node[2] = _DEFERRED_TEARDOWN_HEAD
                    _DEFERRED_TEARDOWN_HEAD = node
                else:
                    self._teardown_registered_buffer(teardown_base)

    def _release_own_teardown_claim(self):
        """Restore retryability for an unstarted teardown claim and retain the slab."""
        with self._lock:
            if not self._deregistered and not self._deregister_failed:
                self._deregister_started = False
            pinned_slab = self._slab_to_quarantine_locked() if not self._deregistered else None
        if pinned_slab is not None:
            self._quarantine_slab_fallback(pinned_slab)

    def _slab_to_quarantine_locked(self):
        """Return ``self._buffer`` when it still needs global quarantine."""
        if not self._slab_pinned_globally and self._buffer is not None:
            return self._buffer
        return None

    def _link_fallback_slab_locked(self, slab):
        """Retain ``slab`` without allocating under ``_PINNED_FAILED_SLABS_LOCK``."""
        global _PINNED_FAILED_SLABS_FALLBACK_HEAD
        node = self._quarantine_node
        if node[0] is None:
            node[0] = slab
            node[1] = _PINNED_FAILED_SLABS_FALLBACK_HEAD
            _PINNED_FAILED_SLABS_FALLBACK_HEAD = node

    def _unlink_fallback_slab_locked(self):
        """Unlink ``self._quarantine_node`` under ``_PINNED_FAILED_SLABS_LOCK``."""
        global _PINNED_FAILED_SLABS_FALLBACK_HEAD
        node = self._quarantine_node
        if node[0] is None:
            return
        prev = None
        cur = _PINNED_FAILED_SLABS_FALLBACK_HEAD
        while cur is not None:
            nxt = cur[1]
            if cur is node:
                if prev is None:
                    _PINNED_FAILED_SLABS_FALLBACK_HEAD = nxt
                else:
                    prev[1] = nxt
                break
            prev = cur
            cur = nxt
        node[0] = None
        node[1] = None

    def _quarantine_slab_fallback(self, slab):
        """Pin ``slab`` into the allocation-free fallback chain while deferring re-entrant teardown."""
        global _QUARANTINE_LOCK_OWNER, _DEFERRED_TEARDOWN_HEAD
        cur_thread = threading.current_thread()
        deferred_head = None
        with _PINNED_FAILED_SLABS_LOCK:
            prev_owner = _QUARANTINE_LOCK_OWNER
            _QUARANTINE_LOCK_OWNER = cur_thread
            try:
                self._link_fallback_slab_locked(slab)
            finally:
                if prev_owner is None:
                    deferred_head = _DEFERRED_TEARDOWN_HEAD
                    _DEFERRED_TEARDOWN_HEAD = None
                _QUARANTINE_LOCK_OWNER = prev_owner
        with self._lock:
            if self._deregistered:
                should_unpin = True
            else:
                self._slab_pinned_globally = True
                should_unpin = False
        if should_unpin:
            with _PINNED_FAILED_SLABS_LOCK:
                prev_owner = _QUARANTINE_LOCK_OWNER
                _QUARANTINE_LOCK_OWNER = cur_thread
                try:
                    self._unlink_fallback_slab_locked()
                finally:
                    if prev_owner is None:
                        more_head = _DEFERRED_TEARDOWN_HEAD
                        _DEFERRED_TEARDOWN_HEAD = None
                        deferred_head = _concat_deferred_teardowns(deferred_head, more_head)
                    _QUARANTINE_LOCK_OWNER = prev_owner
        if deferred_head is not None:
            _finish_deferred_teardowns(deferred_head)

    def _quarantine_slab(self, slab, *, defer_finish=False):
        """Insert ``slab`` into global quarantine once; callers must not hold ``self._lock``.

        With ``defer_finish=True``, any claimed teardowns deferred during this call are returned
        as an intrusive list head for the caller to finish outside the lock.
        """
        if slab is None:
            return None
        global _QUARANTINE_LOCK_OWNER, _DEFERRED_TEARDOWN_HEAD
        cur_thread = threading.current_thread()
        append_err = None
        deferred_head = None
        with _PINNED_FAILED_SLABS_LOCK:
            prev_owner = _QUARANTINE_LOCK_OWNER
            _QUARANTINE_LOCK_OWNER = cur_thread
            try:
                slabs = _epd_global("_PINNED_FAILED_SLABS")
                try:
                    present = False
                    for existing in slabs:
                        if existing is slab:
                            present = True
                            break
                    if not present:
                        slabs.append(slab)
                except BaseException as err:
                    self._link_fallback_slab_locked(slab)
                    append_err = err
            finally:
                if prev_owner is None:
                    deferred_head = _DEFERRED_TEARDOWN_HEAD
                    _DEFERRED_TEARDOWN_HEAD = None
                _QUARANTINE_LOCK_OWNER = prev_owner
        try:
            with self._lock:
                if self._deregistered:
                    should_unpin = True
                else:
                    self._slab_pinned_globally = True
                    should_unpin = False
            if should_unpin:
                more_head = self._unpin_quarantined_slab(slab, defer_finish=defer_finish)
                deferred_head = _concat_deferred_teardowns(deferred_head, more_head)
        except BaseException:
            if deferred_head is not None:
                _release_teardown_claims(deferred_head)
            raise
        if deferred_head is not None and not defer_finish:
            _finish_deferred_teardowns(deferred_head)
            deferred_head = None
        if append_err is not None:
            if deferred_head is not None:
                _release_teardown_claims(deferred_head)
            raise append_err
        return deferred_head

    def _remove_from_global_quarantine_locked(self, slab):
        """Unlink fallback node and remove ``slab`` from ``_PINNED_FAILED_SLABS`` without allocating."""
        self._unlink_fallback_slab_locked()
        slabs = _epd_global("_PINNED_FAILED_SLABS")
        idx = len(slabs) - 1
        while idx >= 0:
            if idx < len(slabs) and slabs[idx] is slab:
                del slabs[idx]
            idx -= 1

    def _unpin_quarantined_slab(self, slab, *, defer_finish=False):
        """Remove ``slab`` from global quarantine once ``engine.deregister(base)`` succeeds.

        With ``defer_finish=True``, any claimed teardowns deferred during this call are returned
        as an intrusive list head for the caller to finish outside the lock.
        """
        if slab is None:
            return None
        global _QUARANTINE_LOCK_OWNER, _DEFERRED_TEARDOWN_HEAD
        cur_thread = threading.current_thread()
        deferred_head = None
        with _PINNED_FAILED_SLABS_LOCK:
            prev_owner = _QUARANTINE_LOCK_OWNER
            _QUARANTINE_LOCK_OWNER = cur_thread
            try:
                self._remove_from_global_quarantine_locked(slab)
            finally:
                if prev_owner is None:
                    deferred_head = _DEFERRED_TEARDOWN_HEAD
                    _DEFERRED_TEARDOWN_HEAD = None
                _QUARANTINE_LOCK_OWNER = prev_owner
        if deferred_head is not None and not defer_finish:
            _finish_deferred_teardowns(deferred_head)
            return None
        return deferred_head

    def _quarantine_if_unreleased(self, *, defer_finish=False):
        """Retain the slab outside the pool when close exits before deregistration succeeds."""
        with self._lock:
            pinned_slab = self._slab_to_quarantine_locked() if not self._deregistered else None
        return self._quarantine_slab(pinned_slab, defer_finish=defer_finish)

    def _dispatch_deferred_cleanup_async(self, deferred_head=None, *, drain_self=False):
        """Finish claimed teardowns and queued deferred releases off the asyncio event loop."""
        if deferred_head is None and not drain_self:
            return
        owner_lock = None
        claimed_by_worker = None
        try:
            owner_lock = threading.Lock()
            claimed_by_worker = [False]

            def _finish():
                with owner_lock:
                    if claimed_by_worker[0]:
                        return
                    claimed_by_worker[0] = True
                cur = deferred_head
                while cur is not None:
                    nxt = cur[2]
                    pool = cur[0]
                    base = cur[1]
                    cur[0] = None
                    cur[1] = None
                    cur[2] = None
                    try:
                        pool._teardown_registered_buffer(base)
                    except Exception as err:
                        logger.warning(
                            "Mooncake encoder staging pool deferred teardown failed; "
                            "slab remains pinned: %s",
                            str(err),
                        )
                    except BaseException:
                        _release_teardown_claims(nxt)
                        raise
                    cur = nxt
                if drain_self:
                    teardown_base = None
                    try:
                        with self._lock:
                            query_errors, parked, pinned, pinned_slab = (
                                self._drain_deferred_locked()
                            )
                            teardown_base = self._check_teardown_locked()
                        self._log_drain_events(query_errors, parked, pinned, pinned_slab)
                        if teardown_base is not None:
                            base = teardown_base
                            teardown_base = None
                            self._teardown_registered_buffer(base)
                        self._drain_deferred_nonblocking()
                    except Exception as err:
                        if teardown_base is not None:
                            self._release_own_teardown_claim()
                        logger.warning(
                            "Mooncake encoder staging pool deferred cleanup failed; "
                            "slab remains pinned: %s",
                            str(err),
                        )
                    except BaseException:
                        if teardown_base is not None:
                            self._release_own_teardown_claim()
                        raise

            threading.Thread(
                target=_finish,
                name="smg-mooncake-staging-teardown",
                daemon=True,
            ).start()
        except BaseException as err:
            if owner_lock is not None and claimed_by_worker is not None:
                with owner_lock:
                    should_release = not claimed_by_worker[0]
                    claimed_by_worker[0] = True
            else:
                should_release = True
            if should_release:
                _release_teardown_claims(deferred_head)
            if isinstance(err, RuntimeError):
                logger.warning(
                    "Failed to start Mooncake encoder staging pool deferred teardown thread; "
                    "slab remains pinned: %s",
                    str(err),
                )
            else:
                raise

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
            unpin_buffer = None
            with self._lock:
                if succeeded:
                    self._deregistered = True
                    released_buffer = self._buffer
                    self._buffer = None
                    if self._slab_pinned_globally:
                        self._slab_pinned_globally = False
                        unpin_buffer = released_buffer
                else:
                    self._deregister_failed = True
                    pinned_buffer = self._slab_to_quarantine_locked()
            self._unpin_quarantined_slab(unpin_buffer)
            self._quarantine_slab(pinned_buffer)
            del released_buffer
            del unpin_buffer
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
        exc_raised = False
        teardown_base = None
        try:
            with self._lock:
                self._closing = True
                query_errors, parked, pinned, pinned_slab = self._drain_deferred_locked()
                teardown_base = self._check_teardown_locked()
                if pinned_slab is None and teardown_base is None and not self._deregistered:
                    pinned_slab = self._slab_to_quarantine_locked()
            self._log_drain_events(query_errors, parked, pinned, pinned_slab)
            if teardown_base is not None:
                base = teardown_base
                teardown_base = None
                self._teardown_registered_buffer(base)
        except BaseException:
            exc_raised = True
            if teardown_base is not None:
                self._release_own_teardown_claim()
            raise
        finally:
            self._quarantine_if_unreleased()
            if exc_raised:
                try:
                    self._drain_deferred_nonblocking()
                except Exception as err:
                    logger.warning(
                        "Mooncake encoder staging pool post-error drain failed; "
                        "preserving original close error: %s",
                        str(err),
                    )
            else:
                self._drain_deferred_nonblocking()

    async def aclose(self, *, timeout=0.0):
        """Close the pool and poll live/pending slots asynchronously within ``timeout`` seconds."""
        budget = max(0.0, float(timeout))
        deadline = time.monotonic() + budget
        try:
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
        finally:
            deferred_head = self._quarantine_if_unreleased(defer_finish=True)
            if deferred_head is not None or self._deferred_releases:
                self._dispatch_deferred_cleanup_async(
                    deferred_head, drain_self=bool(self._deferred_releases)
                )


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
    device = _epd_global("_resolve_encoder_device")(encoder)
    pool_bytes = _epd_global("_mooncake_staging_pool_bytes")(device, explicit_mb=explicit_mb)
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
                        _epd_global("_pin_unconfirmed_copy_refs")(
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
                        _epd_global("_pin_unconfirmed_copy_refs")((batch.slots, slab))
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
                        _epd_global("_pin_unconfirmed_copy_refs")(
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


_DEFAULTS = {
    "_PINNED_FAILED_SLABS": _PINNED_FAILED_SLABS,
    "_available_device_memory_bytes": _available_device_memory_bytes,
    "_mooncake_staging_pool_bytes": _mooncake_staging_pool_bytes,
    "_resolve_encoder_device": _resolve_encoder_device,
    "_pin_unconfirmed_copy_refs": _pin_unconfirmed_copy_refs,
}
