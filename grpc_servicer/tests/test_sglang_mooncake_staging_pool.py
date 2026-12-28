"""Tests for the pre-registered Mooncake encoder staging pool."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import inspect
import logging
import sys
import threading
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_encoder


@pytest.fixture(autouse=True)
def _clear_mooncake_pool_env(monkeypatch):
    """Isolate tests from inherited pool env vars and process-lifetime slab quarantine."""
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    yield
    with epd_encoder._PINNED_FAILED_SLABS_LOCK:
        epd_encoder._PINNED_FAILED_SLABS.clear()


class _FakeMooncakeEngine:
    """In-memory Mooncake transfer engine recording registrations and RDMA writes."""

    def __init__(self, *, fail_register_on=None):
        self.registered = {}
        self.register_calls = []
        self.deregister_calls = []
        self.transfers = []
        self._fail_register_on = fail_register_on
        self._lock = threading.Lock()

    def register(self, ptr, length):
        with self._lock:
            call_idx = len(self.register_calls)
            if self._fail_register_on is not None and call_idx in self._fail_register_on:
                raise RuntimeError(f"injected register failure at call {call_idx}")
            self.register_calls.append((ptr, length))
            self.registered[ptr] = length

    def deregister(self, ptr):
        with self._lock:
            self.deregister_calls.append(ptr)
            if ptr not in self.registered:
                raise RuntimeError(f"attempted to deregister unknown ptr 0x{ptr:x}")
            del self.registered[ptr]

    def is_covered(self, ptr, nbytes):
        with self._lock:
            return any(
                base <= ptr and ptr + nbytes <= base + length
                for base, length in self.registered.items()
            )

    def transfer_sync(self, session_id, src_ptr, dst_ptr, length):
        assert self.is_covered(src_ptr, length), (
            f"transfer source [0x{src_ptr:x}, +{length}) is not inside any registered MR"
        )
        raw = bytes((ctypes.c_ubyte * length).from_address(src_ptr))
        with self._lock:
            self.transfers.append((session_id, src_ptr, dst_ptr, length, raw))
        return 0


class _FakeDevice:
    """Minimal stand-in for ``torch.device`` when ``torch`` is absent in unit-test CI."""

    def __init__(self, spec, index=None):
        if isinstance(spec, _FakeDevice):
            self.type, self.index = spec.type, spec.index
            return
        if ":" in str(spec):
            kind, idx = str(spec).split(":", 1)
            self.type, self.index = kind, int(idx)
        else:
            self.type, self.index = str(spec), index

    def __eq__(self, other):
        return (
            isinstance(other, _FakeDevice) and self.type == other.type and self.index == other.index
        )

    def __repr__(self):
        return f"device(type={self.type!r}, index={self.index!r})"


class _FakeByteTensor:
    """Minimal contiguous byte-slab stand-in for ``torch.Tensor`` in torch-less CI."""

    def __init__(self, buf, offset, nbytes, device, dtype="uint8", shape=None):
        self._buf = buf
        self._offset = offset
        self.nbytes = nbytes
        self.device = device
        self.dtype = dtype
        self.shape = (nbytes,) if shape is None else shape
        self._base_addr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))

    def data_ptr(self):
        return self._base_addr + self._offset

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def __getitem__(self, slc):
        assert isinstance(slc, slice)
        start = 0 if slc.start is None else slc.start
        stop = self.nbytes if slc.stop is None else slc.stop
        return _FakeByteTensor(self._buf, self._offset + start, stop - start, self.device)

    def view(self, dtype):
        return _FakeByteTensor(self._buf, self._offset, self.nbytes, self.device, dtype=dtype)

    def reshape(self, shape):
        return _FakeByteTensor(
            self._buf, self._offset, self.nbytes, self.device, dtype=self.dtype, shape=shape
        )

    def copy_(self, src, non_blocking=False):
        del non_blocking
        self._buf[self._offset : self._offset + self.nbytes] = src._buf[
            src._offset : src._offset + src.nbytes
        ]
        return self

    def raw_bytes(self):
        return bytes(self._buf[self._offset : self._offset + self.nbytes])


def _install_fake_torch(monkeypatch):
    """Install a minimal fake ``torch`` module so core pool tests run without PyTorch."""
    fake_torch = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _FakeByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda _t: SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return fake_torch


def _make_fake_encoder(
    engine,
    *,
    rank=0,
    transfer_backend="mooncake",
    device="cpu",
    gpu_id=0,
    with_shared_mr=True,
    embedding_pool=None,
    mm_global_cache=None,
    pin_stalled_transfer=None,
):
    encoder = SimpleNamespace(
        rank=rank,
        transfer_backend=transfer_backend,
        device=device,
        gpu_id=gpu_id,
        engine=engine,
        embedding_pool=embedding_pool,
        mm_global_cache=mm_global_cache,
        preprocessor=SimpleNamespace(
            process_batch_mm_items=lambda *a, **k: None,
            get_num_patches=lambda *a, **k: 1,
            supports_modality=lambda *a, **k: True,
            preproc_executor=SimpleNamespace(submit=lambda *a, **k: None),
        ),
    )
    if pin_stalled_transfer is not None:
        encoder._pin_stalled_transfer = pin_stalled_transfer
    if with_shared_mr:

        def _orig_register(mm_data, embedding):
            engine.register(embedding.data_ptr(), embedding.nbytes)
            mm_data._mr_ptr = embedding.data_ptr()

        def _orig_deregister(mm_data):
            if mm_data._mr_ptr is None:
                return
            engine.deregister(mm_data._mr_ptr)
            mm_data._mr_ptr = None

        encoder._register_shared_mr = _orig_register
        encoder._deregister_shared_mr = _orig_deregister
    return encoder


def test_pool_lifecycle_alignment_coalescing_gc_and_deferred_close_without_torch(monkeypatch):
    """Core allocator, GC backstop, deferred close, and rollback run even without PyTorch."""
    fake_torch = _install_fake_torch(monkeypatch)
    engine = _FakeMooncakeEngine()
    pool = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=2048, engine=engine)
    assert engine.register_calls == [(pool.base, 2048)], "slab must register once at init"

    # Invalid pool sizes and invalid/oversize alloc requests are rejected cleanly.
    for bad in (0, -256, True, "1024"):
        with pytest.raises(ValueError, match="positive integer"):
            epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=bad, engine=engine)
    for bad_req in (0, -1, True, 2049):
        assert pool.try_alloc(bad_req) is None, f"expected None for invalid request {bad_req!r}"

    # 256-byte aligned offsets with exact view byte lengths.
    v1, p1, s1 = pool.try_alloc(100)
    v2, p2, s2 = pool.try_alloc(300)
    v3, p3, s3 = pool.try_alloc(512)
    assert (v1.nbytes, v2.nbytes, v3.nbytes) == (100, 300, 512)
    assert (p1 - pool.base, p2 - pool.base, p3 - pool.base) == (0, 256, 768)
    assert pool.in_flight_slots == 3
    assert pool.in_flight_bytes == 256 + 512 + 512

    # Out-of-order release coalesces back to full slab.
    pool.release(s2)
    pool.release(s1)
    pool.release(s3)
    assert pool.in_flight_slots == 0
    full = pool.try_alloc(2048)
    assert full is not None and full[1] == pool.base

    # Dropping lease without explicit release_now reclaims via weakref.finalize on GC.
    holder = SimpleNamespace(_smg_pool_lease=pool.acquire_lease(full[2]))
    assert pool.try_alloc(64) is None
    del holder
    gc.collect()
    assert pool.in_flight_slots == 0

    # Deferred close retains buffer and delays deregister until final slot releases.
    _, a1, id1 = pool.try_alloc(256)
    _, a2, id2 = pool.try_alloc(256)
    buffer_alive_at_deregister = []
    orig_dereg = engine.deregister

    def _track_dereg(ptr):
        buffer_alive_at_deregister.append(pool._buffer is not None)
        return orig_dereg(ptr)

    engine.deregister = _track_dereg
    pool.close()
    assert pool.try_alloc(64) is None, "closing pool must reject new allocations"
    assert engine.deregister_calls == [], "must not deregister while slots are live"
    assert pool._buffer is not None and pool.contains_ptr(a1) and pool.contains_ptr(a2)

    pool.release(id1)
    assert engine.deregister_calls == []
    pool.release(id2)
    assert engine.deregister_calls == [pool.base]
    assert buffer_alive_at_deregister == [True]
    assert pool._buffer is None and not pool.contains_ptr(a1)

    # Verify wrapped _register_shared_mr / _deregister_shared_mr copy, fallback, and rollback.
    engine2 = _FakeMooncakeEngine()
    enc = _make_fake_encoder(engine2)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 512)
    pool2 = epd_encoder._install_mooncake_staging_pool(enc)
    assert pool2 is not None

    src0 = _FakeByteTensor(bytearray(b"A" * 256), 0, 256, fake_torch.device("cpu"), dtype="f32")
    src1 = _FakeByteTensor(bytearray(b"B" * 256), 0, 256, fake_torch.device("cpu"), dtype="f32")
    src2 = _FakeByteTensor(bytearray(b"C" * 256), 0, 256, fake_torch.device("cpu"), dtype="f32")
    m0 = SimpleNamespace(req_id="r0", embedding=src0, _mr_ptr=None)
    m1 = SimpleNamespace(req_id="r1", embedding=src1, _mr_ptr=None)
    m2 = SimpleNamespace(req_id="r2", embedding=src2, _mr_ptr=None)

    enc._register_shared_mr(m0, src0)
    enc._register_shared_mr(m1, src1)
    enc._register_shared_mr(m2, src2)  # pool full -> fallback
    assert pool2.hits == 2 and pool2.fallbacks == 1
    assert m0.embedding.raw_bytes() == b"A" * 256
    assert m1.embedding.raw_bytes() == b"B" * 256
    assert m2._mr_ptr == src2.data_ptr()
    assert len(engine2.register_calls) == 2

    enc._deregister_shared_mr(m0)
    enc._deregister_shared_mr(m1)
    enc._deregister_shared_mr(m2)
    assert pool2.in_flight_slots == 0
    assert engine2.deregister_calls == [src2.data_ptr()]

    # Copy failure inside wrapped _register_shared_mr releases slot and leaves metadata clean.
    class _Exploding:
        nbytes = 256
        device = fake_torch.device("cpu")
        dtype = "f32"
        shape = (64,)

        def is_contiguous(self):
            return False

        def contiguous(self):
            raise RuntimeError("injected contiguous failure")

    bad_mm = SimpleNamespace(req_id="bad", embedding=None, _mr_ptr=None)
    with pytest.raises(RuntimeError, match="injected contiguous failure"):
        enc._register_shared_mr(bad_mm, _Exploding())
    assert pool2.in_flight_slots == 0
    assert bad_mm._mr_ptr is None and not hasattr(bad_mm, "_smg_pool_lease")
    pool2.close()

    # Failed engine.register at init drops buffer and leaves deregister uncalled.
    bad_engine = _FakeMooncakeEngine(fail_register_on={0})
    with pytest.raises(RuntimeError, match="injected register failure"):
        epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=bad_engine)
    assert bad_engine.register_calls == [] and bad_engine.deregister_calls == []


def test_gc_reentrancy_under_aggressive_threshold_never_deadlocks(monkeypatch):
    """Cyclic leases collected during locked allocator work defer instead of self-deadlocking."""
    _install_fake_torch(monkeypatch)
    engine = _FakeMooncakeEngine()
    pool = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=2048, engine=engine)

    done = threading.Event()
    errors = []

    def _stress():
        prev_threshold = gc.get_threshold()
        try:
            gc.set_threshold(1, 1, 1)
            for _ in range(64):
                alloc = pool.try_alloc(256)
                if alloc is not None:
                    lease = pool.acquire_lease(alloc[2])
                    # Leak inside a reference cycle so only cyclic GC reclaims the lease.
                    cycle = [lease]
                    cycle.append(cycle)
                    del lease, cycle
                # Interleave normal alloc+release to trigger gen-0 GC inside locked regions.
                normal = pool.try_alloc(256)
                if normal is not None:
                    pool.release(normal[2])
            pool.close()
            gc.collect()
        except BaseException as exc:
            errors.append(exc)
        finally:
            gc.set_threshold(*prev_threshold)
            done.set()

    worker = threading.Thread(target=_stress, daemon=True)
    worker.start()
    assert done.wait(timeout=5.0), "cyclic GC finalizer deadlocked MooncakeStagingPool._lock"
    worker.join(timeout=1.0)
    assert not errors, f"reentrant GC stress worker failed: {errors[0]!r}"
    assert pool.in_flight_slots == 0
    assert engine.deregister_calls == [pool.base]
    assert pool._buffer is None
    assert pool._segments_free == [(0, pool.size_bytes)]

    # A final deferred release colliding with contains_ptr() still drains and tears down the slab.
    engine2 = _FakeMooncakeEngine()
    pool2 = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=512, engine=engine2)
    _, ptr0, slot0 = pool2.try_alloc(256)
    pool2.close()
    assert engine2.deregister_calls == []

    orig_lock = pool2._lock

    class _ContendingLock:
        def __enter__(self):
            orig_lock.acquire()
            # Simulate finalizer firing on another thread while contains_ptr holds _lock.
            pool2.release_deferred(slot0)
            return self

        def __exit__(self, *exc):
            orig_lock.release()

        def acquire(self, *args, **kwargs):
            return orig_lock.acquire(*args, **kwargs)

        def release(self):
            return orig_lock.release()

    pool2._lock = _ContendingLock()
    pool2.contains_ptr(ptr0)
    assert engine2.deregister_calls == [pool2.base], (
        "contains_ptr must drain deferred releases after unlocking so teardown never strands"
    )
    assert pool2._buffer is None


def test_async_device_copy_event_fences_reused_slot_before_rdma(monkeypatch, caplog):
    """Delayed async device copies finish before batch publication, direct RDMA, or rollback."""
    pending_copies = []
    synced_events = []

    class _DelayedEvent:
        def __init__(self):
            self._ops = []
            self.synced = False

        def record(self, stream):
            del stream
            self._ops = list(pending_copies)
            pending_copies.clear()

        def query(self):
            return not self._ops

        def synchronize(self):
            for op in self._ops:
                op()
            self._ops.clear()
            self.synced = True
            synced_events.append(self)

    class _AsyncByteTensor(_FakeByteTensor):
        def copy_(self, src, non_blocking=False):
            payload = bytes(src._buf[src._offset : src._offset + src.nbytes])

            def _apply():
                self._buf[self._offset : self._offset + self.nbytes] = payload

            if non_blocking and self.device.type != "cpu":
                pending_copies.append(_apply)
            else:
                _apply()
            return self

        def __getitem__(self, slc):
            start = 0 if slc.start is None else slc.start
            stop = self.nbytes if slc.stop is None else slc.stop
            return _AsyncByteTensor(self._buf, self._offset + start, stop - start, self.device)

        def view(self, dtype):
            return _AsyncByteTensor(self._buf, self._offset, self.nbytes, self.device, dtype=dtype)

        def reshape(self, shape):
            return _AsyncByteTensor(
                self._buf, self._offset, self.nbytes, self.device, dtype=self.dtype, shape=shape
            )

    cuda_mod = SimpleNamespace(
        Event=_DelayedEvent,
        current_stream=lambda dev: ("stream", dev),
    )
    fake_torch = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _AsyncByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda kind: cuda_mod if kind == "cuda" else SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 256)

    # 1. With _stage_embedding_batch: reused slot stays async during loop and fences before publish.
    engine = _FakeMooncakeEngine()
    enc = _make_fake_encoder(engine, device="cuda:0")
    published = []
    enc._stage_embedding_batch = lambda batch: published.extend(batch)
    pool = epd_encoder._install_mooncake_staging_pool(enc)
    assert pool is not None

    dev = _FakeDevice("cuda", 0)
    src_a = _AsyncByteTensor(bytearray(b"A" * 256), 0, 256, dev, dtype="f32")
    mm_a = SimpleNamespace(req_id="a", embedding=src_a, _mr_ptr=None)
    enc._register_shared_mr(mm_a, src_a)
    enc._stage_embedding_batch([mm_a])
    assert engine.transfer_sync("p0", mm_a._mr_ptr, 0x1000, 256) == 0
    assert engine.transfers[-1][4] == b"A" * 256
    enc._deregister_shared_mr(mm_a)

    # Reuse the same slot for B: before _stage_embedding_batch, the async copy has not landed yet.
    src_b = _AsyncByteTensor(bytearray(b"B" * 256), 0, 256, dev, dtype="f32")
    mm_b = SimpleNamespace(req_id="b", embedding=src_b, _mr_ptr=None)
    enc._register_shared_mr(mm_b, src_b)
    assert mm_b._mr_ptr == pool.base, "second request should reuse slot 0"
    assert getattr(mm_b, "_smg_staging_event", None) is not None
    assert mm_b.embedding.raw_bytes() == b"A" * 256, "copy should remain async until publish fence"

    # Publishing through _stage_embedding_batch must sync the event before RDMA reads the slot.
    enc._stage_embedding_batch([mm_b])
    assert mm_b._smg_staging_event is None
    assert engine.transfer_sync("p0", mm_b._mr_ptr, 0x2000, 256) == 0
    assert engine.transfers[-1][4] == b"B" * 256
    enc._deregister_shared_mr(mm_b)

    # 2. Post-publication confirmed GPU slot clears its event via mark_ready() and reclaims on GC.
    src_gc = _AsyncByteTensor(bytearray(b"G" * 256), 0, 256, dev, dtype="f32")
    mm_gc = SimpleNamespace(req_id="gc-after-publish", embedding=src_gc, _mr_ptr=None)
    enc._register_shared_mr(mm_gc, src_gc)
    enc._stage_embedding_batch([mm_gc])
    assert pool.in_flight_slots == 1
    published.clear()
    del mm_gc
    gc.collect()
    assert pool.in_flight_slots == 0, "confirmed GPU slot must still reclaim via GC backstop"

    # 3. Rollback before _stage_embedding_batch syncs the pending copy before freeing the slot.
    src_r = _AsyncByteTensor(bytearray(b"R" * 256), 0, 256, dev, dtype="f32")
    mm_r = SimpleNamespace(req_id="rollback", embedding=src_r, _mr_ptr=None)
    enc._register_shared_mr(mm_r, src_r)
    rollback_event = mm_r._smg_staging_event
    assert rollback_event is not None and not rollback_event.synced
    enc._deregister_shared_mr(mm_r)
    assert rollback_event.synced and mm_r._smg_staging_event is None
    assert pool.in_flight_slots == 0
    pool.close()

    # 3. Without _stage_embedding_batch: _register_shared_mr synchronizes before publishing _mr_ptr.
    engine2 = _FakeMooncakeEngine()
    enc2 = _make_fake_encoder(engine2, device="cuda:0")
    pool2 = epd_encoder._install_mooncake_staging_pool(enc2)
    assert pool2 is not None
    src_c = _AsyncByteTensor(bytearray(b"C" * 256), 0, 256, dev, dtype="f32")
    mm_c = SimpleNamespace(req_id="c", embedding=src_c, _mr_ptr=None)
    enc2._register_shared_mr(mm_c, src_c)
    assert mm_c._smg_staging_event is None
    assert engine2.transfer_sync("p0", mm_c._mr_ptr, 0x3000, 256) == 0
    assert engine2.transfers[-1][4] == b"C" * 256
    enc2._deregister_shared_mr(mm_c)
    pool2.close()

    # 4. Event-record failure synchronizes the issuing stream before freeing the slot;
    #    unconfirmable stream/event sync failures quarantine the slot and propagate errors.
    class _FailingStream:
        def __init__(self, *, fail_sync=False):
            self.fail_sync = fail_sync
            self.synced = False

        def synchronize(self):
            if self.fail_sync:
                raise RuntimeError("injected stream sync failure")
            for op in list(pending_copies):
                op()
            pending_copies.clear()
            self.synced = True

    record_mode = {"fail_record": True, "fail_sync": False}

    class _ControllableEvent(_DelayedEvent):
        def record(self, stream):
            if record_mode["fail_record"]:
                raise RuntimeError("injected event.record failure")
            super().record(stream)

        def query(self):
            if record_mode["fail_sync"]:
                return False
            return super().query()

        def synchronize(self):
            if record_mode["fail_sync"]:
                raise RuntimeError("injected event.synchronize failure")
            super().synchronize()

    active_stream = _FailingStream(fail_sync=False)
    cuda_mod2 = SimpleNamespace(
        Event=_ControllableEvent,
        current_stream=lambda _dev: active_stream,
    )
    fake_torch2 = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _AsyncByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda kind: cuda_mod2 if kind == "cuda" else SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch2)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 512)

    engine3 = _FakeMooncakeEngine()
    enc3 = _make_fake_encoder(engine3, device="cuda:0")
    enc3._stage_embedding_batch = lambda batch: batch
    pool3 = epd_encoder._install_mooncake_staging_pool(enc3)
    assert pool3 is not None

    # 4a. event.record fails, stream.synchronize succeeds -> pending copy drains, slot freed.
    src_f1 = _AsyncByteTensor(bytearray(b"F" * 256), 0, 256, dev, dtype="f32")
    mm_f1 = SimpleNamespace(req_id="f1", embedding=src_f1, _mr_ptr=None)
    with pytest.raises(RuntimeError, match="injected event.record failure"):
        enc3._register_shared_mr(mm_f1, src_f1)
    assert active_stream.synced and not pending_copies
    assert pool3.in_flight_slots == 0

    # 4b. Both event.record and stream.synchronize fail -> slot is quarantined from reuse and
    #     marked permanently pinned so aclose() returns immediately without burning the budget.
    active_stream = _FailingStream(fail_sync=True)
    src_f2 = _AsyncByteTensor(bytearray(b"Q" * 256), 0, 256, dev, dtype="f32")
    mm_f2 = SimpleNamespace(req_id="f2", embedding=src_f2, _mr_ptr=None)
    with pytest.raises(RuntimeError, match="injected event.record failure"):
        enc3._register_shared_mr(mm_f2, src_f2)
    assert pool3.in_flight_slots == 1, "unconfirmed slot must stay quarantined"
    pending_copies.clear()

    # Dedicated pool confirms rollback quarantine does not stall aclose(timeout=0.3).
    engine_rb_close = _FakeMooncakeEngine()
    enc_rb_close = _make_fake_encoder(engine_rb_close, device="cuda:0")
    enc_rb_close._stage_embedding_batch = lambda batch: batch
    pool_rb_close = epd_encoder._install_mooncake_staging_pool(enc_rb_close)
    assert pool_rb_close is not None
    src_rb_c = _AsyncByteTensor(bytearray(b"K" * 256), 0, 256, dev, dtype="f32")
    mm_rb_c = SimpleNamespace(req_id="rb-close", embedding=src_rb_c, _mr_ptr=None)
    with pytest.raises(RuntimeError, match="injected event.record failure"):
        enc_rb_close._register_shared_mr(mm_rb_c, src_rb_c)
    pending_copies.clear()

    async def _run_rb_aclose():
        start = asyncio.get_running_loop().time()
        await pool_rb_close.aclose(timeout=0.3)
        return asyncio.get_running_loop().time() - start

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        rb_elapsed = asyncio.run(_run_rb_aclose())
    assert rb_elapsed < 0.08, (
        f"aclose() waited on permanently quarantined rollback slot ({rb_elapsed:.3f}s)"
    )
    assert engine_rb_close.deregister_calls == []
    assert "permanently pinned" in caplog.text

    # 4c. Separate publication-only and deregistration-only sync failures each keep their
    #     unconfirmed slot quarantined across GC (including unvisited rollback siblings), while
    #     a transient sync failure that succeeds on cleanup releases every slot cleanly.
    record_mode["fail_record"] = False
    record_mode["fail_sync"] = True

    # Publication-only failure: dropping mm_pub without calling _deregister_shared_mr must not
    # let GC recycle the unconfirmed slot.
    src_pub = _AsyncByteTensor(bytearray(b"P" * 256), 0, 256, dev, dtype="f32")
    mm_pub = SimpleNamespace(req_id="pub-fail", embedding=src_pub, _mr_ptr=None)
    enc3._register_shared_mr(mm_pub, src_pub)
    assert mm_pub._mr_ptr == pool3.base + 256, "allocation must skip quarantined slot 0"
    with pytest.raises(RuntimeError, match="injected event.synchronize failure"):
        enc3._stage_embedding_batch([mm_pub])
    assert mm_pub._smg_staging_event is not None, "event must remain set after failed sync"
    del mm_pub
    gc.collect()
    assert pool3.in_flight_slots == 2, "unconfirmed slot from failed publish must stay quarantined"
    pending_copies.clear()

    # Separate pool for deregistration-only failure, interrupted rollback, and transient recovery.
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 1024)
    engine4 = _FakeMooncakeEngine()
    enc4 = _make_fake_encoder(engine4, device="cuda:0")
    enc4._stage_embedding_batch = lambda batch: batch
    pool4 = epd_encoder._install_mooncake_staging_pool(enc4)
    assert pool4 is not None

    # Transient one-shot sync failure on batch [t0, t1, t2]: t0 syncs and clears its event,
    # t1 fails once during publish, then all three succeed during rollback -> zero slots remain
    # in flight and close() deregisters the slab cleanly.
    sync_calls = {"count": 0}

    class _FailSecondOnceEvent(_DelayedEvent):
        def synchronize(self):
            sync_calls["count"] += 1
            if sync_calls["count"] == 2:
                raise RuntimeError("transient event.synchronize failure")
            super().synchronize()

    cuda_mod2.Event = _FailSecondOnceEvent
    batch_t = []
    batch_t_events = []
    for idx in range(3):
        src_t = _AsyncByteTensor(bytearray(bytes([65 + idx]) * 256), 0, 256, dev, dtype="f32")
        mm_t = SimpleNamespace(req_id=f"t{idx}", embedding=src_t, _mr_ptr=None)
        enc4._register_shared_mr(mm_t, src_t)
        batch_t.append(mm_t)
        batch_t_events.append(mm_t._smg_staging_event)
    with pytest.raises(RuntimeError, match="transient event.synchronize failure"):
        enc4._stage_embedding_batch(batch_t)
    assert (
        batch_t_events[0].synced and not batch_t_events[1].synced and not batch_t_events[2].synced
    )
    for mm_t, ev in zip(batch_t, batch_t_events):
        enc4._deregister_shared_mr(mm_t)
        assert ev.synced, "each rollback deregistration must synchronize its pending event"
        assert mm_t._smg_staging_event is None
    assert pool4.in_flight_slots == 0, (
        "confirmed rollback must release all slots after transient err"
    )
    assert pool4._segments_free == [(0, pool4.size_bytes)]
    pool4.close()
    assert engine4.deregister_calls == [pool4.base]

    # Interrupted rollback where an orphaned sibling's GPU copy HAS completed (query() == True):
    # GC reclaims the completed sibling immediately and close() deregisters the slab.
    engine_done = _FakeMooncakeEngine()
    enc_done = _make_fake_encoder(engine_done, device="cuda:0")
    enc_done._stage_embedding_batch = lambda batch: batch
    pool_done = epd_encoder._install_mooncake_staging_pool(enc_done)
    assert pool_done is not None

    class _CompletedOnQueryEvent(_DelayedEvent):
        def query(self):
            return True

    cuda_mod2.Event = _CompletedOnQueryEvent
    src_orphan = _AsyncByteTensor(bytearray(b"O" * 256), 0, 256, dev, dtype="f32")
    mm_orphan = SimpleNamespace(req_id="orphan-completed", embedding=src_orphan, _mr_ptr=None)
    enc_done._register_shared_mr(mm_orphan, src_orphan)
    assert pool_done.in_flight_slots == 1
    del mm_orphan
    gc.collect()
    assert pool_done.in_flight_slots == 0, "orphaned slot with completed event must reclaim on GC"
    pool_done.close()
    assert engine_done.deregister_calls == [pool_done.base]

    # Interrupted rollback where an orphaned sibling's GPU copy is still pending (query() == False)
    # during GC, then completes later -> stays pinned while pending and reclaims once completed.
    engine_later = _FakeMooncakeEngine()
    enc_later = _make_fake_encoder(engine_later, device="cuda:0")
    enc_later._stage_embedding_batch = lambda batch: batch
    pool_later = epd_encoder._install_mooncake_staging_pool(enc_later)
    assert pool_later is not None

    later_done = {"ready": False}

    class _EventuallyDoneEvent(_DelayedEvent):
        def query(self):
            return later_done["ready"]

    cuda_mod2.Event = _EventuallyDoneEvent
    src_lat = _AsyncByteTensor(bytearray(b"L" * 256), 0, 256, dev, dtype="f32")
    mm_lat = SimpleNamespace(req_id="orphan-later", embedding=src_lat, _mr_ptr=None)
    enc_later._register_shared_mr(mm_lat, src_lat)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        del mm_lat
        gc.collect()
    assert pool_later.in_flight_slots == 1, (
        "pending orphaned slot must stay pinned while query=False"
    )
    assert "dropped before its device copy completed" in caplog.text
    later_done["ready"] = True
    assert pool_later.in_flight_slots == 0, "orphaned slot must reclaim once event.query() is True"
    pool_later.close()
    assert engine_later.deregister_calls == [pool_later.base]

    # aclose() polls live and pending orphaned slots asynchronously within the shutdown budget:
    # 1) completes within budget -> deregisters BEFORE reading pool stats;
    # 2) stalls past budget -> returns promptly within budget and keeps slab pinned;
    # 3) aclose() started BEFORE last lease is collected -> continues polling within budget and
    #    deregisters once late-GC'd copy completes, without reading pool stats;
    # 4) transient event.query() failure logs once and recovers on subsequent poll, whereas
    #    persistent query failures pin the slot after bounded retries with a single warning.
    engine_aclose = _FakeMooncakeEngine()
    enc_aclose = _make_fake_encoder(engine_aclose, device="cuda:0")
    enc_aclose._stage_embedding_batch = lambda batch: batch
    pool_aclose = epd_encoder._install_mooncake_staging_pool(enc_aclose)
    assert pool_aclose is not None

    aclose_ready = {"done": False}

    class _TimedAsyncEvent(_DelayedEvent):
        def query(self):
            return aclose_ready["done"]

    cuda_mod2.Event = _TimedAsyncEvent
    src_ac = _AsyncByteTensor(bytearray(b"Z" * 256), 0, 256, dev, dtype="f32")
    mm_ac = SimpleNamespace(req_id="orphan-aclose", embedding=src_ac, _mr_ptr=None)
    enc_aclose._register_shared_mr(mm_ac, src_ac)
    del mm_ac
    gc.collect()

    async def _run_aclose_completes():
        async def _finish_soon():
            await asyncio.sleep(0.015)
            aclose_ready["done"] = True

        completer = asyncio.create_task(_finish_soon())
        try:
            await pool_aclose.aclose(timeout=0.5)
        finally:
            await completer

    asyncio.run(_run_aclose_completes())
    assert engine_aclose.deregister_calls == [pool_aclose.base], (
        "aclose() itself must deregister before any caller reads pool stats"
    )
    assert pool_aclose.in_flight_slots == 0

    # Stalled event exceeding aclose(timeout=0.03) must return promptly instead of blocking 200 ms.
    pinned_before_st = len(epd_encoder._PINNED_FAILED_SLABS)
    engine_stalled = _FakeMooncakeEngine()
    enc_stalled = _make_fake_encoder(engine_stalled, device="cuda:0")
    enc_stalled._stage_embedding_batch = lambda batch: batch
    pool_stalled = epd_encoder._install_mooncake_staging_pool(enc_stalled)
    assert pool_stalled is not None

    class _NeverReadyEvent(_DelayedEvent):
        def query(self):
            return False

        def synchronize(self):
            raise AssertionError("aclose must not call blocking event.synchronize()")

    cuda_mod2.Event = _NeverReadyEvent
    src_st = _AsyncByteTensor(bytearray(b"S" * 256), 0, 256, dev, dtype="f32")
    mm_st = SimpleNamespace(req_id="orphan-stalled", embedding=src_st, _mr_ptr=None)
    enc_stalled._register_shared_mr(mm_st, src_st)
    del mm_st
    gc.collect()

    base_st = pool_stalled.base
    slab_ref_st = weakref.ref(pool_stalled._buffer)
    pool_ref_st = weakref.ref(pool_stalled)

    async def _run_aclose_timeout(pool):
        start = asyncio.get_running_loop().time()
        await pool.aclose(timeout=0.03)
        return asyncio.get_running_loop().time() - start

    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            elapsed = asyncio.run(_run_aclose_timeout(pool_stalled))
        assert elapsed < 0.15, f"aclose(timeout=0.03) overran shutdown budget ({elapsed:.3f}s)"
        assert engine_stalled.deregister_calls == [], "timed-out aclose must keep slab pinned"
        assert "timed out" in caplog.text
        assert base_st in engine_stalled.registered
        assert any(s is slab_ref_st() for s in epd_encoder._PINNED_FAILED_SLABS), (
            "timed-out aclose must retain registered slab in global quarantine"
        )
        del enc_stalled, pool_stalled
        gc.collect()
        assert pool_ref_st() is None
        assert slab_ref_st() is not None, (
            "registered slab must survive encoder+pool GC after timed-out aclose"
        )
        assert base_st in engine_stalled.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before_st:]
    gc.collect()
    assert slab_ref_st() is None

    # aclose() started BEFORE the last lease is collected: keeps polling within timeout and
    # deregisters automatically once the late-GC'd copy completes, without reading pool stats.
    engine_late_gc = _FakeMooncakeEngine()
    enc_late_gc = _make_fake_encoder(engine_late_gc, device="cuda:0")
    enc_late_gc._stage_embedding_batch = lambda batch: batch
    pool_late_gc = epd_encoder._install_mooncake_staging_pool(enc_late_gc)
    assert pool_late_gc is not None

    late_gc_ready = {"done": False}

    class _LateGcEvent(_DelayedEvent):
        def query(self):
            return late_gc_ready["done"]

    cuda_mod2.Event = _LateGcEvent
    src_lg = _AsyncByteTensor(bytearray(b"L" * 256), 0, 256, dev, dtype="f32")
    holder_lg = [SimpleNamespace(req_id="late-gc-orphan", embedding=src_lg, _mr_ptr=None)]
    enc_late_gc._register_shared_mr(holder_lg[0], src_lg)

    async def _run_late_gc_during_aclose():
        async def _drop_and_finish():
            await asyncio.sleep(0)
            # Dropping the last reference finalizes this acyclic lease on CPython.
            # A full heap collection can block the event loop past the close deadline.
            lease_ref = weakref.ref(holder_lg[0]._smg_pool_lease)
            holder_lg.clear()
            assert lease_ref() is None
            await asyncio.sleep(0.015)
            assert engine_late_gc.deregister_calls == [], (
                "slab must not deregister before late-GC'd copy completes"
            )
            late_gc_ready["done"] = True

        dropper = asyncio.create_task(_drop_and_finish())
        try:
            await pool_late_gc.aclose(timeout=0.5)
            assert late_gc_ready["done"] is True
            assert engine_late_gc.deregister_calls == [pool_late_gc.base], (
                "aclose() must deregister late-GC'd slot within budget without reading pool stats"
            )
        finally:
            await dropper

    asyncio.run(_run_late_gc_during_aclose())

    # Transient event.query() failure logs once and recovers when a subsequent query returns True.
    engine_qtrans = _FakeMooncakeEngine()
    enc_qtrans = _make_fake_encoder(engine_qtrans, device="cuda:0")
    enc_qtrans._stage_embedding_batch = lambda batch: batch
    pool_qtrans = epd_encoder._install_mooncake_staging_pool(enc_qtrans)
    assert pool_qtrans is not None
    trans_calls = {"count": 0}

    class _TransientQueryEvent(_DelayedEvent):
        def query(self):
            trans_calls["count"] += 1
            if trans_calls["count"] == 1:
                raise RuntimeError("one-shot query error")
            return True

    cuda_mod2.Event = _TransientQueryEvent
    src_qt = _AsyncByteTensor(bytearray(b"T" * 256), 0, 256, dev, dtype="f32")
    mm_qt = SimpleNamespace(req_id="query-transient", embedding=src_qt, _mr_ptr=None)
    enc_qtrans._register_shared_mr(mm_qt, src_qt)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        del mm_qt
        gc.collect()
        # Second poll (via try_alloc or close) recovers the slot and deregisters the slab.
        pool_qtrans.close()
    assert engine_qtrans.deregister_calls == [pool_qtrans.base], (
        "transient query failure must recover on retry and deregister slab"
    )
    assert trans_calls["count"] == 2
    assert len([r for r in caplog.records if "event.query() failed" in r.message]) == 1

    # Rapid back-to-back transient query errors within the retry window do not prematurely pin,
    # alternating query errors + pending False do not reset fail_count or re-log the warning,
    # slow queries on one slot do not backdate another slot's window, bulk persistent faults
    # back off in O(N) instead of O(N^2), and steady-state failures past the window pin cleanly.
    real_monotonic = epd_encoder.time.monotonic
    prev_pool_bytes = epd_encoder._mooncake_staging_pool_bytes
    fake_now = [1000.0]
    monkeypatch.setattr(epd_encoder.time, "monotonic", lambda: fake_now[0])
    try:
        engine_qalt = _FakeMooncakeEngine()
        enc_qalt = _make_fake_encoder(engine_qalt, device="cuda:0")
        enc_qalt._stage_embedding_batch = lambda batch: batch
        pool_qalt = epd_encoder._install_mooncake_staging_pool(enc_qalt)
        assert pool_qalt is not None
        alt_seq = iter(
            [
                RuntimeError("intermittent fault 1"),
                False,
                RuntimeError("intermittent fault 2"),
                False,
                RuntimeError("intermittent fault 3"),
                RuntimeError("intermittent fault 4"),
                True,
            ]
        )
        alt_calls = {"count": 0}

        class _AlternatingQueryEvent(_DelayedEvent):
            def query(self):
                alt_calls["count"] += 1
                item = next(alt_seq)
                if isinstance(item, Exception):
                    raise item
                return item

        cuda_mod2.Event = _AlternatingQueryEvent
        src_qa = _AsyncByteTensor(bytearray(b"M" * 256), 0, 256, dev, dtype="f32")
        mm_qa = SimpleNamespace(req_id="query-alt", embedding=src_qa, _mr_ptr=None)
        enc_qalt._register_shared_mr(mm_qa, src_qa)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            del mm_qa
            gc.collect()  # poll 1: fault 1 at t=1000.0
            for _ in range(4):  # polls 2..5: False, fault 2, False, fault 3 (sets 5 ms backoff)
                fake_now[0] += 0.002
                assert pool_qalt.in_flight_slots == 1
            assert alt_calls["count"] == 5
            # Poll inside backoff window skips query() instead of spinning on every drain.
            fake_now[0] += 0.002
            assert pool_qalt.in_flight_slots == 1
            assert alt_calls["count"] == 5
            # Past 5 ms backoff (still < 50 ms window): fault 4, then past next backoff: True.
            fake_now[0] += epd_encoder._STAGING_POOL_POLL_INTERVAL_SECONDS
            assert pool_qalt.in_flight_slots == 1
            assert alt_calls["count"] == 6
            fake_now[0] += epd_encoder._STAGING_POOL_POLL_INTERVAL_SECONDS
            assert pool_qalt.in_flight_slots == 0, "rapid burst within retry window must recover"
        assert len([r for r in caplog.records if "event.query() failed" in r.message]) == 1
        pool_qalt.close()
        assert engine_qalt.deregister_calls == [pool_qalt.base]

        # Closing bypasses per-slot retry backoff so shutdown immediately polls backed-off slots.
        engine_qclose_bo = _FakeMooncakeEngine()
        enc_qclose_bo = _make_fake_encoder(engine_qclose_bo, device="cuda:0")
        enc_qclose_bo._stage_embedding_batch = lambda batch: batch
        pool_qclose_bo = epd_encoder._install_mooncake_staging_pool(enc_qclose_bo)
        assert pool_qclose_bo is not None
        bo_seq = iter(
            [
                RuntimeError("bo fault 1"),
                RuntimeError("bo fault 2"),
                RuntimeError("bo fault 3"),
                True,
            ]
        )

        class _BackoffCloseEvent(_DelayedEvent):
            def query(self):
                item = next(bo_seq)
                if isinstance(item, Exception):
                    raise item
                return item

        cuda_mod2.Event = _BackoffCloseEvent
        src_qbo = _AsyncByteTensor(bytearray(b"Z" * 256), 0, 256, dev, dtype="f32")
        mm_qbo = SimpleNamespace(req_id="query-bo-close", embedding=src_qbo, _mr_ptr=None)
        enc_qclose_bo._register_shared_mr(mm_qbo, src_qbo)
        del mm_qbo
        gc.collect()  # fault 1
        assert pool_qclose_bo.in_flight_slots == 1  # fault 2
        assert pool_qclose_bo.in_flight_slots == 1  # fault 3 -> enters 5 ms backoff
        assert pool_qclose_bo.in_flight_slots == 1  # skipped by backoff (fake_now unchanged)
        pool_qclose_bo.close()  # bypasses backoff -> consumes True and deregisters immediately
        assert engine_qclose_bo.deregister_calls == [pool_qclose_bo.base]

        # Multi-slot isolation (both pending and deferred queues): a slow query (> 50 ms) on
        # slot 0 must not backdate slot 1 (pending queue) or slot 2 (deferred queue) and
        # prematurely pin either before its own 50 ms retry window elapses.
        monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 768)
        engine_qtwo = _FakeMooncakeEngine()
        enc_qtwo = _make_fake_encoder(engine_qtwo, device="cuda:0")
        enc_qtwo._stage_embedding_batch = lambda batch: batch
        pool_qtwo = epd_encoder._install_mooncake_staging_pool(enc_qtwo)
        assert pool_qtwo is not None
        two_idx = {"n": 0}
        slot0_state = {"done": False, "slow_once": False}
        slot_seqs = {
            1: iter(
                [
                    False,
                    RuntimeError("slot1 fault 1"),
                    False,
                    RuntimeError("slot1 fault 2"),
                    RuntimeError("slot1 fault 3"),
                    True,
                ]
            ),
            2: iter(
                [
                    RuntimeError("slot2 fault 1"),
                    False,
                    RuntimeError("slot2 fault 2"),
                    RuntimeError("slot2 fault 3"),
                    True,
                ]
            ),
        }

        class _TwoSlotEvent(_DelayedEvent):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self._which = two_idx["n"]
                two_idx["n"] += 1

            def query(self):
                if self._which == 0:
                    if slot0_state["slow_once"]:
                        slot0_state["slow_once"] = False
                        fake_now[0] += epd_encoder._STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS + 0.01
                    return slot0_state["done"]
                item = next(slot_seqs[self._which])
                if isinstance(item, Exception):
                    raise item
                return item

        cuda_mod2.Event = _TwoSlotEvent
        src_t0 = _AsyncByteTensor(bytearray(b"0" * 256), 0, 256, dev, dtype="f32")
        src_t1 = _AsyncByteTensor(bytearray(b"1" * 256), 0, 256, dev, dtype="f32")
        src_t2 = _AsyncByteTensor(bytearray(b"2" * 256), 0, 256, dev, dtype="f32")
        mm_t0 = SimpleNamespace(req_id="two-0", embedding=src_t0, _mr_ptr=None)
        mm_t1 = SimpleNamespace(req_id="two-1", embedding=src_t1, _mr_ptr=None)
        mm_t2 = SimpleNamespace(req_id="two-2", embedding=src_t2, _mr_ptr=None)
        enc_qtwo._register_shared_mr(mm_t0, src_t0)
        enc_qtwo._register_shared_mr(mm_t1, src_t1)
        enc_qtwo._register_shared_mr(mm_t2, src_t2)
        lease0, event0 = mm_t0._smg_pool_lease, mm_t0._smg_staging_event
        lease1, event1 = mm_t1._smg_pool_lease, mm_t1._smg_staging_event
        lease2, event2 = mm_t2._smg_pool_lease, mm_t2._smg_staging_event
        lease0._finalizer.detach()
        lease1._finalizer.detach()
        lease2._finalizer.detach()
        # Drain 1: park slot 0 and slot 1 in _pending_event_releases (fail_count=0).
        pool_qtwo._deferred_releases.append((lease0._slot_id, event0))
        pool_qtwo._deferred_releases.append((lease1._slot_id, event1))
        assert pool_qtwo.in_flight_slots == 3
        # Drain 2: slot 0 stalls 60 ms in _pending_event_releases, followed by slot 1's first
        # failure in _pending_event_releases and slot 2's first failure in _deferred_releases.
        slot0_state["slow_once"] = True
        pool_qtwo._deferred_releases.append((lease2._slot_id, event2))
        del mm_t0, mm_t1, mm_t2, lease0, lease1, lease2
        assert pool_qtwo.in_flight_slots == 3
        for _ in range(3):  # slots 1 & 2: False, fault 2, fault 3 within ~6 ms of first error
            fake_now[0] += 0.002
            assert pool_qtwo.in_flight_slots == 3
        # Past backoff (still well inside each slot's own 50 ms window): both recover.
        fake_now[0] += epd_encoder._STAGING_POOL_POLL_INTERVAL_SECONDS
        assert pool_qtwo.in_flight_slots == 1, (
            "slow query on slot 0 must not backdate other slots into premature quarantine"
        )
        slot0_state["done"] = True
        pool_qtwo.close()
        assert engine_qtwo.deregister_calls == [pool_qtwo.base]

        # Bulk persistent faults (256 dropped leases): per-slot retry backoff keeps total
        # queries linear O(N) instead of quadratic O(N^2) during the grace window.
        bulk_n = 256
        monkeypatch.setattr(
            epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: bulk_n * 256
        )
        engine_qbulk = _FakeMooncakeEngine()
        enc_qbulk = _make_fake_encoder(engine_qbulk, device="cuda:0")
        enc_qbulk._stage_embedding_batch = lambda batch: batch
        pool_qbulk = epd_encoder._install_mooncake_staging_pool(enc_qbulk)
        assert pool_qbulk is not None
        bulk_calls = {"count": 0}

        class _BulkFailingEvent(_DelayedEvent):
            def query(self):
                bulk_calls["count"] += 1
                raise RuntimeError("bulk query fault")

        cuda_mod2.Event = _BulkFailingEvent
        bulk_items = []
        for idx in range(bulk_n):
            src_bi = _AsyncByteTensor(bytearray(b"B" * 256), 0, 256, dev, dtype="f32")
            mm_bi = SimpleNamespace(req_id=f"bulk-{idx}", embedding=src_bi, _mr_ptr=None)
            enc_qbulk._register_shared_mr(mm_bi, src_bi)
            bulk_items.append(mm_bi)
        del mm_bi
        bulk_items.clear()
        gc.collect()
        assert bulk_calls["count"] <= bulk_n * epd_encoder._STAGING_POOL_MAX_QUERY_RETRIES, (
            f"bulk failing leases caused super-linear queries ({bulk_calls['count']} for {bulk_n})"
        )
        # Advance past retry window: remaining retries finish pinning all 256 slots, then 0 queries.
        fake_now[0] += epd_encoder._STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS + 0.01
        for _ in range(epd_encoder._STAGING_POOL_MAX_QUERY_RETRIES):
            assert pool_qbulk.in_flight_slots == bulk_n
        assert len(pool_qbulk._pinned_failed_slots) == bulk_n
        pinned_calls = bulk_calls["count"]
        for _ in range(3):
            fake_now[0] += 0.01
            assert pool_qbulk.in_flight_slots == bulk_n
        assert bulk_calls["count"] == pinned_calls
        pool_qbulk.close()
        assert engine_qbulk.deregister_calls == []

        # Steady-state expiry (not closing): once elapsed >= retry window and >= max retries,
        # slot pins permanently, logs once, and stops polling.
        monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", prev_pool_bytes)
        engine_qexp = _FakeMooncakeEngine()
        enc_qexp = _make_fake_encoder(engine_qexp, device="cuda:0")
        enc_qexp._stage_embedding_batch = lambda batch: batch
        pool_qexp = epd_encoder._install_mooncake_staging_pool(enc_qexp)
        assert pool_qexp is not None
        exp_calls = {"count": 0}

        class _SteadyFailingEvent(_DelayedEvent):
            def query(self):
                exp_calls["count"] += 1
                raise RuntimeError("steady query fault")

        cuda_mod2.Event = _SteadyFailingEvent
        src_qx = _AsyncByteTensor(bytearray(b"X" * 256), 0, 256, dev, dtype="f32")
        mm_qx = SimpleNamespace(req_id="query-exp", embedding=src_qx, _mr_ptr=None)
        enc_qexp._register_shared_mr(mm_qx, src_qx)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            del mm_qx
            gc.collect()  # fail 1
            fake_now[0] += 0.005
            assert pool_qexp.in_flight_slots == 1  # fail 2 (< 50 ms)
            fake_now[0] += epd_encoder._STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS + 0.01
            assert pool_qexp.in_flight_slots == 1  # fail 3 (>= 50 ms -> permanently pinned)
            for _ in range(3):
                fake_now[0] += 0.01
                assert pool_qexp.in_flight_slots == 1
        assert exp_calls["count"] == epd_encoder._STAGING_POOL_MAX_QUERY_RETRIES
        assert len([r for r in caplog.records if "event.query() failed" in r.message]) == 1
        assert len([r for r in caplog.records if "permanently pinned after" in r.message]) == 1
        pool_qexp.close()
        assert engine_qexp.deregister_calls == []
    finally:
        monkeypatch.setattr(epd_encoder.time, "monotonic", real_monotonic)
        monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", prev_pool_bytes)

    # Persistent event.query() failures log once on first failure and once when permanently
    # pinned after bounded retries during close/expiry, then stop polling.
    engine_qerr = _FakeMooncakeEngine()
    enc_qerr = _make_fake_encoder(engine_qerr, device="cuda:0")
    enc_qerr._stage_embedding_batch = lambda batch: batch
    pool_qerr = epd_encoder._install_mooncake_staging_pool(enc_qerr)
    assert pool_qerr is not None
    query_calls = {"count": 0}

    class _RaisingQueryEvent(_DelayedEvent):
        def query(self):
            query_calls["count"] += 1
            raise RuntimeError("injected device query fault")

    cuda_mod2.Event = _RaisingQueryEvent
    src_qe = _AsyncByteTensor(bytearray(b"E" * 256), 0, 256, dev, dtype="f32")
    mm_qe = SimpleNamespace(req_id="query-err", embedding=src_qe, _mr_ptr=None)
    enc_qerr._register_shared_mr(mm_qe, src_qe)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        del mm_qe
        gc.collect()
        asyncio.run(pool_qerr.aclose(timeout=0.05))
        assert query_calls["count"] == epd_encoder._STAGING_POOL_MAX_QUERY_RETRIES, (
            "aclose() must pin persistent query failures before returning"
        )
        qerr_logs = [r.message for r in caplog.records if "event.query() failed" in r.message]
        assert len(qerr_logs) == 1
        assert "slot 0" in qerr_logs[0] and str(pool_qerr.device) in qerr_logs[0]
        assert "injected device query fault" in qerr_logs[0]
        assert any("permanently pinned after" in r.message for r in caplog.records), (
            "aclose() must emit permanent-pin warning before returning"
        )
        assert engine_qerr.deregister_calls == []
        for _ in range(3):
            assert pool_qerr.in_flight_slots == 1
    assert query_calls["count"] == epd_encoder._STAGING_POOL_MAX_QUERY_RETRIES, (
        "subsequent pool reads must not re-poll permanently pinned slots"
    )

    # Deregistration-only failure on [a, b]: a's sync raises and interrupts the rollback loop
    # before visiting b; neither a nor unvisited b may be recycled by GC while unconfirmed,
    # and close() must keep both pinned when synchronize() keeps failing.
    engine5 = _FakeMooncakeEngine()
    enc5 = _make_fake_encoder(engine5, device="cuda:0")
    enc5._stage_embedding_batch = lambda batch: batch
    pool5 = epd_encoder._install_mooncake_staging_pool(enc5)
    assert pool5 is not None
    cuda_mod2.Event = _ControllableEvent
    record_mode["fail_sync"] = True
    src_a2 = _AsyncByteTensor(bytearray(b"A" * 256), 0, 256, dev, dtype="f32")
    src_b2 = _AsyncByteTensor(bytearray(b"B" * 256), 0, 256, dev, dtype="f32")
    mm_a2 = SimpleNamespace(req_id="dereg-a", embedding=src_a2, _mr_ptr=None)
    mm_b2 = SimpleNamespace(req_id="dereg-b", embedding=src_b2, _mr_ptr=None)
    enc5._register_shared_mr(mm_a2, src_a2)
    enc5._register_shared_mr(mm_b2, src_b2)
    with pytest.raises(RuntimeError, match="injected event.synchronize failure"):
        enc5._deregister_shared_mr(mm_a2)
    del mm_a2, mm_b2
    gc.collect()
    assert pool5.in_flight_slots == 2, (
        "neither failed deregister slot nor unvisited rollback sibling may be recycled by GC"
    )
    pool5.close()
    assert engine5.deregister_calls == [], "close() must not deregister slab with unconfirmed copy"
    pending_copies.clear()


def test_deregister_concurrency_and_failure_retains_slab(monkeypatch, caplog):
    """aclose() waits on in-flight teardown within budget and failed deregister keeps the slab owned."""
    _install_fake_torch(monkeypatch)

    # 1. Worker-thread finalizer owns teardown: aclose() must wait until deregister completes.
    engine1 = _FakeMooncakeEngine()
    pool1 = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine1)
    _, _, slot1 = pool1.try_alloc(256)
    holder1 = [pool1.acquire_lease(slot1)]

    entered1 = threading.Event()
    proceed1 = threading.Event()
    finished1 = threading.Event()
    orig_dereg1 = engine1.deregister

    def _blocking_dereg1(ptr):
        entered1.set()
        assert proceed1.wait(timeout=2.0)
        orig_dereg1(ptr)
        finished1.set()

    engine1.deregister = _blocking_dereg1
    pool1.close()

    worker1 = threading.Thread(target=lambda: (holder1.clear(), gc.collect()))
    worker1.start()
    assert entered1.wait(timeout=2.0)
    assert pool1._deregister_started is True
    assert pool1._deregistered is False
    assert pool1._buffer is not None
    assert pool1.contains_ptr(pool1.base) is True

    async def _race_aclose_success():
        task = asyncio.create_task(pool1.aclose(timeout=1.0))
        await asyncio.sleep(0.02)
        assert not task.done(), "aclose() returned early while deregister was still running"
        proceed1.set()
        await task

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        asyncio.run(_race_aclose_success())
    worker1.join(timeout=2.0)
    assert not worker1.is_alive()
    assert finished1.is_set()
    assert pool1._deregistered is True and pool1._deregister_failed is False
    assert pool1._buffer is None and not pool1.contains_ptr(pool1.base)
    assert engine1.deregister_calls == [pool1.base]
    assert caplog.records == []

    # 2. Worker-thread teardown stalling past timeout: aclose() bounds wait and logs a warning.
    engine2 = _FakeMooncakeEngine()
    pool2 = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine2)
    _, _, slot2 = pool2.try_alloc(256)
    holder2 = [pool2.acquire_lease(slot2)]

    entered2 = threading.Event()
    proceed2 = threading.Event()
    orig_dereg2 = engine2.deregister

    def _stalling_dereg2(ptr):
        entered2.set()
        assert proceed2.wait(timeout=2.0)
        orig_dereg2(ptr)

    engine2.deregister = _stalling_dereg2
    pool2.close()

    worker2 = threading.Thread(target=lambda: (holder2.clear(), gc.collect()))
    worker2.start()
    assert entered2.wait(timeout=2.0)

    async def _race_aclose_timeout():
        start = asyncio.get_running_loop().time()
        await pool2.aclose(timeout=0.03)
        return asyncio.get_running_loop().time() - start

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        elapsed2 = asyncio.run(_race_aclose_timeout())
    assert elapsed2 < 0.25
    assert "deregistration was still in flight" in caplog.text
    assert pool2._buffer is not None and pool2._deregistered is False
    proceed2.set()
    worker2.join(timeout=2.0)
    assert not worker2.is_alive()
    assert pool2._deregistered is True and pool2._buffer is None

    # 3. deregister() raising keeps _buffer pinned across encoder+pool GC and preserves the
    #    chained __cause__ in logs via exc_info=True; subsequent aclose() warns without retry.
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 1024)
    engine3 = _FakeMooncakeEngine()
    enc3 = _make_fake_encoder(engine3)
    pool3 = epd_encoder._install_mooncake_staging_pool(enc3)
    assert pool3 is not None

    def _raising_dereg3(ptr):
        engine3.deregister_calls.append(ptr)
        try:
            raise ValueError("ibv_dereg_mr failed on mlx5_3: Device or resource busy")
        except ValueError as cause:
            raise RuntimeError("Mooncake memory deregistration failed") from cause

    @contextmanager
    def _isolate_epd_logger():
        epd_logger = epd_encoder.logger
        orig_handlers = list(epd_logger.handlers)
        orig_propagate = epd_logger.propagate
        epd_logger.handlers = [caplog.handler]
        epd_logger.propagate = False
        try:
            yield epd_logger
        finally:
            epd_logger.handlers = orig_handlers
            epd_logger.propagate = orig_propagate

    engine3.deregister = _raising_dereg3
    slab_ref3 = weakref.ref(pool3._buffer)
    pool_ref3 = weakref.ref(pool3)
    try:
        with _isolate_epd_logger() as epd_logger:
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=epd_logger.name):
                asyncio.run(pool3.aclose(timeout=0.1))
            assert engine3.deregister_calls == [pool3.base]
            assert pool3._buffer is not None and pool3.contains_ptr(pool3.base) is True
            assert pool3._deregistered is False and pool3._deregister_failed is True
            assert "keeping slab pinned" in caplog.text
            assert "ibv_dereg_mr failed on mlx5_3" in caplog.text

            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=epd_logger.name):
                asyncio.run(pool3.aclose(timeout=0.1))
            assert engine3.deregister_calls == [pool3.base], (
                "failed deregister must not retry blindly"
            )
            assert pool3._buffer is not None
            assert "closing after failed deregistration" in caplog.text

            caplog.clear()
        del enc3, pool3
        gc.collect()
        assert pool_ref3() is None, "pool and encoder should still be collectible"
        assert slab_ref3() is not None, "failed slab tensor must survive encoder+pool GC"
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
    gc.collect()
    assert slab_ref3() is None

    # 4. deregister() returning a negative integer error status also keeps _buffer pinned across
    #    encoder+pool GC, while returning 0 succeeds and frees _buffer.
    engine4 = _FakeMooncakeEngine()
    enc4 = _make_fake_encoder(engine4)
    pool4 = epd_encoder._install_mooncake_staging_pool(enc4)
    assert pool4 is not None

    def _neg_rc_dereg4(ptr):
        engine4.deregister_calls.append(ptr)
        return -1

    engine4.deregister = _neg_rc_dereg4
    slab_ref4 = weakref.ref(pool4._buffer)
    pool_ref4 = weakref.ref(pool4)
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            asyncio.run(pool4.aclose(timeout=0.1))
        assert engine4.deregister_calls == [pool4.base]
        assert pool4._buffer is not None and pool4.contains_ptr(pool4.base) is True
        assert pool4._deregistered is False and pool4._deregister_failed is True
        assert "error status -1" in caplog.text and "keeping slab pinned" in caplog.text
        del enc4, pool4
        gc.collect()
        assert pool_ref4() is None
        assert slab_ref4() is not None, "negative-status failed slab must survive encoder+pool GC"
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
    gc.collect()
    assert slab_ref4() is None

    engine5_ok = _FakeMooncakeEngine()
    pool5_ok = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine5_ok)
    orig_dereg5 = engine5_ok.deregister
    engine5_ok.deregister = lambda ptr: (orig_dereg5(ptr), 0)[1]
    asyncio.run(pool5_ok.aclose(timeout=0.1))
    assert pool5_ok._deregistered is True and pool5_ok._deregister_failed is False
    assert pool5_ok._buffer is None and not pool5_ok.contains_ptr(pool5_ok.base)

    # 5. Slow tensor __del__ during worker teardown must run outside pool._lock so aclose() and
    #    event-loop timers are not blocked past the shutdown deadline.
    del_entered = threading.Event()
    del_release = threading.Event()

    class _SlowDelByteTensor(_FakeByteTensor):
        def __del__(self):
            del_entered.set()
            del_release.wait(timeout=2.0)

    slow_torch = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _SlowDelByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda _t: SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", slow_torch)
    engine6 = _FakeMooncakeEngine()
    pool6 = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine6)
    _, _, slot6 = pool6.try_alloc(256)
    holder6 = [pool6.acquire_lease(slot6)]
    pool6.close()

    worker6 = threading.Thread(target=lambda: (holder6.clear(), gc.collect()))
    worker6.start()
    try:
        assert del_entered.wait(timeout=2.0), "worker teardown must invoke buffer __del__"

        async def _aclose_while_del_blocked():
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            timer_elapsed = {}

            async def _timer():
                await asyncio.sleep(0.01)
                timer_elapsed["sec"] = loop.time() - t0

            timer_task = asyncio.create_task(_timer())
            await pool6.aclose(timeout=0.03)
            close_elapsed = loop.time() - t0
            await timer_task
            return close_elapsed, timer_elapsed["sec"]

        close_sec, timer_sec = asyncio.run(_aclose_while_del_blocked())
        assert close_sec < 0.05, (
            f"aclose() blocked on _lock during buffer __del__ ({close_sec:.3f}s)"
        )
        assert timer_sec < 0.05, (
            f"event loop timer delayed during buffer __del__ ({timer_sec:.3f}s)"
        )
        assert pool6._deregistered is True and pool6._buffer is None
    finally:
        del_release.set()
        worker6.join(timeout=2.0)
    assert not worker6.is_alive()

    # 6. Mixed-slot shutdown timeout: slot 0 hits persistent query failure during aclose() while
    #    slot 1 stays live past timeout (done=False); releasing slot 1 and collecting encoder+pool
    #    must still keep the still-registered slab alive until process-lifetime quarantine clears.
    class _FailingQueryEvent7:
        def record(self, _stream):
            pass

        def query(self):
            raise RuntimeError("persistent query failure during mixed timeout")

        def synchronize(self):
            pass

    cuda_mod7 = SimpleNamespace(
        Event=_FailingQueryEvent7,
        current_stream=lambda dev: ("stream", dev),
    )
    torch7 = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _FakeByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda kind: cuda_mod7 if kind == "cuda" else SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch7)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 512)
    engine7 = _FakeMooncakeEngine()
    enc7 = _make_fake_encoder(engine7, device="cuda:0")
    enc7._stage_embedding_batch = lambda batch: batch
    pool7 = epd_encoder._install_mooncake_staging_pool(enc7)
    assert pool7 is not None
    dev7 = _FakeDevice("cuda", 0)
    src7_0 = _FakeByteTensor(bytearray(b"0" * 256), 0, 256, dev7, dtype="f32")
    src7_1 = _FakeByteTensor(bytearray(b"1" * 256), 0, 256, dev7, dtype="f32")
    mm7_0 = SimpleNamespace(req_id="mixed-0", embedding=src7_0, _mr_ptr=None)
    mm7_1 = SimpleNamespace(req_id="mixed-1", embedding=src7_1, _mr_ptr=None)
    enc7._register_shared_mr(mm7_0, src7_0)
    enc7._register_shared_mr(mm7_1, src7_1)
    slab_ref7 = weakref.ref(pool7._buffer)
    pool_ref7 = weakref.ref(pool7)
    try:
        with _isolate_epd_logger() as epd_logger:
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger=epd_logger.name):
                del mm7_0
                gc.collect()
                asyncio.run(pool7.aclose(timeout=0.03))
            assert "close timed out after" in caplog.text
            assert "2 slot(s) still in flight" in caplog.text
            assert len(pool7._pinned_failed_slots) == 1
            assert pool7.in_flight_slots == 2
            assert engine7.deregister_calls == []
            enc7._deregister_shared_mr(mm7_1)
            caplog.clear()
        del mm7_1, enc7, pool7
        gc.collect()
        assert pool_ref7() is None, "pool and encoder should still be collectible"
        assert slab_ref7() is not None, (
            "slab with permanently pinned slot must survive encoder+pool GC after aclose timeout"
        )
        assert engine7.deregister_calls == []
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
    gc.collect()
    assert slab_ref7() is None

    # 7. Late post-aclose permanent pin: three leases outlast aclose() with nothing pinned yet;
    #    after timeout, dropping the first and explicitly releasing the other two triggers the
    #    third retry and pin-time quarantine inside release() before any pool stat read.
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 768)
    engine8 = _FakeMooncakeEngine()
    enc8 = _make_fake_encoder(engine8, device="cuda:0")
    enc8._stage_embedding_batch = lambda batch: batch
    pool8 = epd_encoder._install_mooncake_staging_pool(enc8)
    assert pool8 is not None
    src8_0 = _FakeByteTensor(bytearray(b"0" * 256), 0, 256, dev7, dtype="f32")
    src8_1 = _FakeByteTensor(bytearray(b"1" * 256), 0, 256, dev7, dtype="f32")
    src8_2 = _FakeByteTensor(bytearray(b"2" * 256), 0, 256, dev7, dtype="f32")
    mm8_0 = SimpleNamespace(req_id="late-pin-0", embedding=src8_0, _mr_ptr=None)
    mm8_1 = SimpleNamespace(req_id="late-pin-1", embedding=src8_1, _mr_ptr=None)
    mm8_2 = SimpleNamespace(req_id="late-pin-2", embedding=src8_2, _mr_ptr=None)
    enc8._register_shared_mr(mm8_0, src8_0)
    enc8._register_shared_mr(mm8_1, src8_1)
    enc8._register_shared_mr(mm8_2, src8_2)
    slab_ref8 = weakref.ref(pool8._buffer)
    pool_ref8 = weakref.ref(pool8)
    try:
        with _isolate_epd_logger():
            asyncio.run(pool8.aclose(timeout=0.02))
            assert len(pool8._pinned_failed_slots) == 0
            del mm8_0
            gc.collect()  # poll 1 (via _drain_deferred_nonblocking)
            enc8._deregister_shared_mr(mm8_1)  # poll 2 (via release)
            enc8._deregister_shared_mr(mm8_2)  # poll 3 (via release -> pins + quarantines)
            assert len(pool8._pinned_failed_slots) == 1
            assert any(s is slab_ref8() for s in epd_encoder._PINNED_FAILED_SLABS), (
                "final release() must quarantine slab before reading pool statistics"
            )
            assert pool8.in_flight_slots == 1
            caplog.clear()
        del mm8_1, mm8_2, enc8, pool8
        gc.collect()
        assert pool_ref8() is None
        assert slab_ref8() is not None, (
            "slab pinned via post-aclose release() must survive encoder+pool GC"
        )
        assert engine8.deregister_calls == []
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
    gc.collect()
    assert slab_ref8() is None

    # 8. Exception during try_alloc() tensor slicing after a slot permanently pins must still
    #    quarantine the slab and never leave _slab_pinned_globally set without inserting it.
    slice_gate = {"fail": False}

    class _ExplodingSliceByteTensor(_FakeByteTensor):
        def __getitem__(self, slc):
            if slice_gate["fail"]:
                raise RuntimeError("injected slice error during try_alloc")
            return super().__getitem__(slc)

    torch9 = SimpleNamespace(
        uint8="uint8",
        float32="float32",
        device=_FakeDevice,
        no_grad=nullcontext,
        empty=lambda size, dtype="uint8", device="cpu": _ExplodingSliceByteTensor(
            bytearray(size), 0, size, _FakeDevice(device), dtype=dtype
        ),
        get_device_module=lambda kind: cuda_mod7 if kind == "cuda" else SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch9)
    real_monotonic9 = epd_encoder.time.monotonic
    fake_now9 = [5000.0]
    monkeypatch.setattr(epd_encoder.time, "monotonic", lambda: fake_now9[0])
    engine9 = _FakeMooncakeEngine()
    enc9 = _make_fake_encoder(engine9, device="cuda:0")
    enc9._stage_embedding_batch = lambda batch: batch
    pool9 = epd_encoder._install_mooncake_staging_pool(enc9)
    assert pool9 is not None
    src9 = _FakeByteTensor(bytearray(b"9" * 256), 0, 256, dev7, dtype="f32")
    mm9 = SimpleNamespace(req_id="slice-fail-0", embedding=src9, _mr_ptr=None)
    enc9._register_shared_mr(mm9, src9)
    slab_ref9 = weakref.ref(pool9._buffer)
    pool_ref9 = weakref.ref(pool9)
    try:
        with _isolate_epd_logger():
            del mm9
            gc.collect()  # fail 1 at t=5000.0
            fake_now9[0] += 0.005
            assert pool9.in_flight_slots == 1  # fail 2
            fake_now9[0] += epd_encoder._STAGING_POOL_QUERY_RETRY_WINDOW_SECONDS + 0.01
            slice_gate["fail"] = True
            with pytest.raises(RuntimeError, match="injected slice error during try_alloc"):
                pool9.try_alloc(256)  # fail 3 pins slot 0, then slicing raises
            monkeypatch.setattr(epd_encoder.time, "monotonic", real_monotonic9)
            assert any(s is slab_ref9() for s in epd_encoder._PINNED_FAILED_SLABS), (
                "slab must be quarantined even when try_alloc() raises during slicing"
            )
            pool9.close()
            asyncio.run(pool9.aclose(timeout=0.02))
            caplog.clear()
        del enc9, pool9
        gc.collect()
        assert pool_ref9() is None
        assert slab_ref9() is not None, (
            "slab must survive close()/aclose()+GC after try_alloc() slicing exception"
        )
        assert engine9.deregister_calls == []
    finally:
        monkeypatch.setattr(epd_encoder.time, "monotonic", real_monotonic9)
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            epd_encoder._PINNED_FAILED_SLABS.clear()
    gc.collect()
    assert slab_ref9() is None

    # 9. Re-entrant GC during _quarantine_slab(): cyclic GC triggered while scanning
    #    _PINNED_FAILED_SLABS finalizes a third lease whose drain pins a second failing slot
    #    and re-enters _quarantine_slab(); RLock avoids deadlock and quarantines the slab once.
    monkeypatch.setitem(sys.modules, "torch", torch7)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 768)
    engine10 = _FakeMooncakeEngine()
    enc10 = _make_fake_encoder(engine10, device="cuda:0")
    enc10._stage_embedding_batch = lambda batch: batch
    pool10 = epd_encoder._install_mooncake_staging_pool(enc10)
    assert pool10 is not None
    src10_a = _FakeByteTensor(bytearray(b"A" * 256), 0, 256, dev7, dtype="f32")
    src10_b = _FakeByteTensor(bytearray(b"B" * 256), 0, 256, dev7, dtype="f32")
    src10_c = _FakeByteTensor(bytearray(b"C" * 256), 0, 256, dev7, dtype="f32")
    mm10_a = SimpleNamespace(req_id="reent-a", embedding=src10_a, _mr_ptr=None)
    mm10_b = SimpleNamespace(req_id="reent-b", embedding=src10_b, _mr_ptr=None)
    mm10_c = SimpleNamespace(req_id="reent-c", embedding=src10_c, _mr_ptr=None)
    enc10._register_shared_mr(mm10_a, src10_a)
    enc10._register_shared_mr(mm10_b, src10_b)
    enc10._register_shared_mr(mm10_c, src10_c)
    slab10 = pool10._buffer
    gc_fired = {"count": 0}

    class _GCOnLenList(list):
        def __len__(self):
            if gc_fired["count"] == 0:
                gc_fired["count"] += 1
                gc.collect()
            return super().__len__()

    reentrant_slabs = _GCOnLenList()
    monkeypatch.setattr(epd_encoder, "_PINNED_FAILED_SLABS", reentrant_slabs)
    was_gc_enabled = gc.isenabled()
    close_err = []
    try:
        del mm10_a
        gc.collect()  # slot A fail 1
        del mm10_b
        gc.collect()  # slot A fail 2, slot B fail 1
        gc.disable()
        cyc = [mm10_c]
        cyc.append(cyc)
        del mm10_c, cyc

        def _run_close():
            try:
                pool10.close()
            except BaseException as exc:
                close_err.append(exc)

        close_thread = threading.Thread(target=_run_close, daemon=True)
        close_thread.start()
        close_thread.join(timeout=2.0)
        assert not close_thread.is_alive(), (
            "re-entrant GC during _quarantine_slab() deadlocked pool.close()"
        )
        assert close_err == []
        assert gc_fired["count"] == 1
        assert len(pool10._pinned_failed_slots) >= 2
        assert sum(s is slab10 for s in reentrant_slabs) == 1
    finally:
        if was_gc_enabled:
            gc.enable()
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            reentrant_slabs.clear()


def test_epd_launcher_serve_closes_staging_pool_when_startup_skips_serve_native(
    monkeypatch, tmp_path
):
    """Outer launcher cleanup closes the staging pool before backend.stop() on early exit."""
    from smg_grpc_servicer.sglang import epd_launcher, model_artifacts

    _install_fake_torch(monkeypatch)
    engine = _FakeMooncakeEngine()
    pool = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine)
    order = []

    orig_aclose = pool.aclose
    aclose_timeouts = []

    async def _track_aclose(*, timeout=0.0):
        aclose_timeouts.append(timeout)
        order.append("pool.close")
        return await orig_aclose(timeout=timeout)

    pool.aclose = _track_aclose

    class _FakeServer:
        def __init__(self, *_a, **_k):
            pass

        def reserve_cpu_bytes(self, _size):
            raise AssertionError("unused")

        def drain(self):
            pass

        def active(self):
            return 0

        def running(self):
            return True

        def last_error(self):
            return None

        def stop(self, _timeout):
            pass

    async def _stop_backend():
        order.append("backend.stop")

    async def _fail_http_bind(*_a, **_k):
        raise OSError("address already in use")

    backend = SimpleNamespace(
        encoder=SimpleNamespace(
            _smg_item_cache_budget_bytes=0,
            _smg_mooncake_staging_pool=pool,
            preprocessor=SimpleNamespace(max_artifact_bytes=epd_launcher.MAX_CONTEXT_BYTES),
            model_config=SimpleNamespace(
                hidden_size=4096,
                hf_config=SimpleNamespace(
                    model_type="qwen3_vl",
                    vision_config={
                        "patch_size": 16,
                        "temporal_patch_size": 2,
                        "spatial_merge_size": 2,
                        "in_chans": 3,
                    },
                ),
            ),
            model=SimpleNamespace(visual=SimpleNamespace(dtype="bfloat16")),
        ),
        scheduler=SimpleNamespace(max_batch_size=8),
        tp_processes=[],
        start=lambda: None,
        stop=_stop_backend,
    )

    monkeypatch.setitem(
        sys.modules, "smg.smg_rs", SimpleNamespace(ManagedEncoderServer=_FakeServer)
    )
    monkeypatch.setattr(model_artifacts, "encoder_artifact_dirs", lambda _args: ("/m", "/t"))
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _args, _max_active: backend)
    monkeypatch.setattr(epd_encoder, "serve_native", _fail_http_bind)
    monkeypatch.setenv("SMG_ZMQ_SOCKET_DIR", str(tmp_path / "epd-sockets"))
    monkeypatch.setenv(epd_launcher.WARMUP_ENV, "off")

    args = SimpleNamespace(model_path="m", served_model_name=None, host="127.0.0.1", port=30000)
    config = dict(
        max_active=32,
        max_context_bytes=epd_launcher.MAX_CONTEXT_BYTES,
        max_control_bytes=256 * 1024**2,
        max_artifact_bytes=388 * 1024**2,
        max_receivers=8,
        embedding_dtype="bfloat16",
        embedding_backend="mooncake",
        processor_options={"model_id": "m"},
        shutdown_timeout_seconds=1.0,
    )

    with pytest.raises(OSError, match="address already in use"):
        asyncio.run(epd_launcher.serve(config, args))

    assert order == ["pool.close", "backend.stop"]
    assert len(aclose_timeouts) == 1 and 0.0 <= aclose_timeouts[0] <= 1.0
    assert engine.deregister_calls == [pool.base]
    assert pool._buffer is None


def test_env_var_parsing_rejects_invalid_values_and_honors_zero_and_auto_vram_cap(monkeypatch):
    # Invalid values must fail fast even when the encoder would otherwise skip installation.
    for bad in ("-1", "abc", "1.5", ""):
        monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, bad)
        zmq_encoder = _make_fake_encoder(None, transfer_backend="zmq_to_scheduler")
        with pytest.raises(ValueError, match=epd_encoder.MOONCAKE_POOL_MB_ENV):
            epd_encoder._install_mooncake_staging_pool(zmq_encoder)

    # Zero explicitly disables the pool.
    monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, "0")
    engine = _FakeMooncakeEngine()
    encoder = _make_fake_encoder(engine)
    assert epd_encoder._install_mooncake_staging_pool(encoder) is None
    assert engine.register_calls == []

    # Auto VRAM cap: min(2048 MiB, free // 4) and disabled below 256 MiB free.
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    fake_gpu = _FakeDevice("cuda", 0)
    monkeypatch.setattr(epd_encoder, "_available_device_memory_bytes", lambda _dev: 138 * 1024**3)
    assert epd_encoder._mooncake_staging_pool_bytes(fake_gpu) == 2048 * 1024 * 1024

    monkeypatch.setattr(epd_encoder, "_available_device_memory_bytes", lambda _dev: 2 * 1024**3)
    assert epd_encoder._mooncake_staging_pool_bytes(fake_gpu) == 512 * 1024 * 1024

    monkeypatch.setattr(
        epd_encoder, "_available_device_memory_bytes", lambda _dev: 200 * 1024 * 1024
    )
    assert epd_encoder._mooncake_staging_pool_bytes(fake_gpu) == 0


def test_install_preconditions_skip_zmq_followers_older_sglang_and_native_pool(monkeypatch):
    _install_fake_torch(monkeypatch)
    monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, "1")

    cases = [
        _make_fake_encoder(_FakeMooncakeEngine(), transfer_backend="zmq_to_scheduler"),
        _make_fake_encoder(_FakeMooncakeEngine(), rank=1),
        _make_fake_encoder(_FakeMooncakeEngine(), with_shared_mr=False),
        _make_fake_encoder(SimpleNamespace(register=lambda *a: None)),
        _make_fake_encoder(None),
        _make_fake_encoder(_FakeMooncakeEngine(), embedding_pool=object()),
        _make_fake_encoder(_FakeMooncakeEngine(), mm_global_cache=object()),
        _make_fake_encoder(_FakeMooncakeEngine(), pin_stalled_transfer=lambda *a, **k: None),
    ]
    for enc in cases:
        orig_reg = getattr(enc, "_register_shared_mr", None)
        assert epd_encoder._install_mooncake_staging_pool(enc) is None
        assert getattr(enc, "_register_shared_mr", None) is orig_reg
        if isinstance(enc.engine, _FakeMooncakeEngine):
            assert enc.engine.register_calls == []

    # Installing twice is idempotent and registers only one slab.
    engine = _FakeMooncakeEngine()
    enc = _make_fake_encoder(engine)
    pool1 = epd_encoder._install_mooncake_staging_pool(enc)
    pool2 = epd_encoder._install_mooncake_staging_pool(enc)
    assert pool1 is not None and pool1 is pool2
    assert len(engine.register_calls) == 1
    pool1.close()


def test_install_falls_back_cleanly_on_startup_register_error(monkeypatch, caplog):
    _install_fake_torch(monkeypatch)
    monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, "1")
    engine = _FakeMooncakeEngine(fail_register_on={0})
    enc = _make_fake_encoder(engine)
    orig_reg = enc._register_shared_mr
    orig_dereg = enc._deregister_shared_mr

    with caplog.at_level(logging.WARNING):
        pool = epd_encoder._install_mooncake_staging_pool(enc)

    assert pool is None
    assert enc._register_shared_mr is orig_reg
    assert enc._deregister_shared_mr is orig_dereg
    assert "falling back to per-request MR registration" in caplog.text

    # Auto-sizing disable under low free VRAM logs an actionable warning naming the env var.
    caplog.clear()
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    monkeypatch.setattr(
        epd_encoder, "_available_device_memory_bytes", lambda _dev: 128 * 1024 * 1024
    )
    low_vram_enc = _make_fake_encoder(_FakeMooncakeEngine(), device="cuda:0")
    with caplog.at_level(logging.WARNING):
        assert epd_encoder._install_mooncake_staging_pool(low_vram_enc) is None
    assert "too little free memory" in caplog.text
    assert epd_encoder.MOONCAKE_POOL_MB_ENV in caplog.text


def test_pool_concurrent_threads_alloc_and_release_never_overlap_or_leak():
    pytest.importorskip("torch")
    engine = _FakeMooncakeEngine()
    pool = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=64 * 1024, engine=engine)
    active_ranges = {}
    ranges_lock = threading.Lock()
    errors = []

    def worker(tid):
        try:
            for step in range(150):
                nbytes = 128 + ((tid * 73 + step * 37) % 1500)
                alloc = pool.try_alloc(nbytes)
                if alloc is None:
                    continue
                raw_view, ptr, slot_id = alloc
                try:
                    with ranges_lock:
                        for other_start, other_end in active_ranges.values():
                            assert ptr + nbytes <= other_start or other_end <= ptr, (
                                f"overlapping live slots: [{ptr:#x}, +{nbytes}) vs "
                                f"[{other_start:#x}, {other_end:#x})"
                            )
                        active_ranges[slot_id] = (ptr, ptr + nbytes)
                    fill = (tid * 31 + step) & 0xFF
                    raw_view.fill_(fill)
                    assert bool((raw_view == fill).all()), "concurrent write corrupted live slot"
                finally:
                    with ranges_lock:
                        active_ranges.pop(slot_id, None)
                    pool.release(slot_id)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"concurrent pool worker failed: {errors[0]!r}"
    assert pool.in_flight_slots == 0
    assert pool.in_flight_bytes == 0
    full = pool.try_alloc(64 * 1024)
    assert full is not None, "all freed concurrent slots must coalesce back to full slab"
    pool.release(full[2])
    pool.close()


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16", "float32"])
def test_staged_embeddings_copy_exact_data_without_per_request_mr(monkeypatch, dtype_name):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, "1")
    engine = _FakeMooncakeEngine()
    enc = _make_fake_encoder(engine)
    epd_encoder.install_bridge(enc, "smg-image-grid-v1", 1024 * 1024)
    pool = enc._smg_mooncake_staging_pool
    assert pool is not None
    assert len(engine.register_calls) == 1

    # Non-contiguous slice with requires_grad=True verifies contiguous copy under no_grad.
    base_tensor = torch.arange(64 * 16, dtype=dtype).reshape(64, 16)
    non_contig = base_tensor[:, ::2].detach().requires_grad_(True)
    assert not non_contig.is_contiguous()
    expected = non_contig.detach().clone()

    mm_data = SimpleNamespace(req_id="req-1", embedding=non_contig, _mr_ptr=None)
    enc._register_shared_mr(mm_data, non_contig)

    assert len(engine.register_calls) == 1, "pooled staging must perform zero per-request register"
    assert mm_data.embedding is not non_contig
    assert mm_data.embedding.is_contiguous()
    assert mm_data.embedding.shape == expected.shape
    assert mm_data.embedding.dtype == dtype
    assert mm_data.embedding.nbytes == expected.nbytes
    assert mm_data._mr_ptr == mm_data.embedding.data_ptr()
    assert not mm_data.embedding.requires_grad
    assert torch.equal(mm_data.embedding, expected)
    assert engine.is_covered(mm_data._mr_ptr, mm_data.embedding.nbytes)
    assert pool.in_flight_slots == 1

    # Release clears metadata and returns the slot without touching engine.deregister.
    enc._deregister_shared_mr(mm_data)
    assert mm_data._mr_ptr is None
    assert mm_data.embedding is None
    assert mm_data._smg_pool_lease is None
    assert pool.in_flight_slots == 0
    assert engine.deregister_calls == []

    # Repeat deregister and interior-ptr defensive guard never deregister the slab.
    enc._deregister_shared_mr(mm_data)
    stray = SimpleNamespace(req_id="stray", _mr_ptr=pool.base + 256)
    enc._deregister_shared_mr(stray)
    assert stray._mr_ptr is None
    assert engine.deregister_calls == []

    pool.close()
    assert engine.deregister_calls == [pool.base]


def test_full_and_oversize_fallback_and_mixed_batch_rollback(monkeypatch, caplog):
    torch = pytest.importorskip("torch")
    engine = _FakeMooncakeEngine()
    enc = _make_fake_encoder(engine)

    # Use a small 1024-byte pool (fits two 512-byte embeddings) to test exhaustion & oversize.
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 1024)
    pool = epd_encoder._install_mooncake_staging_pool(enc)
    assert pool is not None
    assert len(engine.register_calls) == 1

    items = []
    for idx in range(4):
        emb = torch.full((8, 16), float(idx), dtype=torch.float32)  # 512 bytes each
        mm = SimpleNamespace(req_id=f"r-{idx}", embedding=emb, _mr_ptr=None)
        items.append((mm, emb))

    with caplog.at_level(logging.WARNING):
        for mm, emb in items:
            enc._register_shared_mr(mm, emb)

    # First two land in pool; next two fall back to per-request engine.register.
    assert pool.hits == 2
    assert pool.fallbacks == 2
    assert pool.in_flight_slots == 2
    assert len(engine.register_calls) == 3, "slab + 2 fallback per-request registrations"
    assert getattr(items[0][0], "_smg_pool_lease", None) is not None
    assert getattr(items[1][0], "_smg_pool_lease", None) is not None
    assert getattr(items[2][0], "_smg_pool_lease", None) is None
    assert getattr(items[3][0], "_smg_pool_lease", None) is None
    assert items[2][0]._mr_ptr == items[2][1].data_ptr()
    assert items[3][0]._mr_ptr == items[3][1].data_ptr()

    # Rate-limited warning fires once across the burst.
    warn_records = [r for r in caplog.records if "fell back to per-request MR" in r.message]
    assert len(warn_records) == 1, "fallback warning must be rate-limited"

    # Mixed rollback releases pool slots and deregisters fallback MRs independently.
    for mm, _ in items:
        enc._deregister_shared_mr(mm)
    assert pool.in_flight_slots == 0
    assert sorted(engine.deregister_calls) == sorted(
        [items[2][1].data_ptr(), items[3][1].data_ptr()]
    )

    # Single oversize embedding falls back cleanly.
    big = torch.zeros((32, 16), dtype=torch.float32)  # 2048 bytes > 1024 pool
    big_mm = SimpleNamespace(req_id="big", embedding=big, _mr_ptr=None)
    enc._register_shared_mr(big_mm, big)
    assert big_mm._mr_ptr == big.data_ptr()
    assert getattr(big_mm, "_smg_pool_lease", None) is None
    enc._deregister_shared_mr(big_mm)
    assert big.data_ptr() in engine.deregister_calls

    pool.close()
    assert pool.base in engine.deregister_calls


def test_resolve_encoder_device_combines_unindexed_device_with_gpu_id():
    torch = pytest.importorskip("torch")
    assert epd_encoder._resolve_encoder_device(
        SimpleNamespace(device="cuda", gpu_id=3)
    ) == torch.device("cuda", 3)
    assert epd_encoder._resolve_encoder_device(
        SimpleNamespace(device="cuda:2", gpu_id=0)
    ) == torch.device("cuda", 2)
    assert epd_encoder._resolve_encoder_device(
        SimpleNamespace(device="cpu", gpu_id=0)
    ) == torch.device("cpu")
    param = torch.nn.Parameter(torch.zeros(1))
    assert epd_encoder._resolve_encoder_device(
        SimpleNamespace(
            device=None, gpu_id=None, model=SimpleNamespace(parameters=lambda: iter([param]))
        )
    ) == torch.device("cpu")


def test_serve_native_closes_mooncake_staging_pool_on_shutdown(tmp_path, monkeypatch):
    _install_fake_torch(monkeypatch)
    zmq = pytest.importorskip("zmq")
    zmq_asyncio = pytest.importorskip("zmq.asyncio")

    async def _run():
        engine = _FakeMooncakeEngine()
        pool = epd_encoder.MooncakeStagingPool(device="cpu", size_bytes=1024, engine=engine)
        backend = SimpleNamespace(
            encoder=SimpleNamespace(
                transfer_backend="mooncake",
                _smg_mooncake_staging_pool=pool,
            ),
            scheduler=SimpleNamespace(),
        )
        ctx = zmq_asyncio.Context()
        cmd_url = f"ipc://{tmp_path}/cmd.sock"
        evt_url = f"ipc://{tmp_path}/evt.sock"
        cmd_sock = ctx.socket(zmq.PUSH)
        evt_sock = ctx.socket(zmq.PULL)
        cmd_sock.bind(cmd_url)
        evt_sock.bind(evt_url)

        config = {
            "native_commands": cmd_url,
            "native_events": evt_url,
            "max_control_bytes": 1024,
            "max_artifact_bytes": 1024,
            "max_receivers": 2,
            "shutdown_timeout_seconds": 1.0,
        }
        task = asyncio.create_task(epd_encoder.serve_native(config, backend))
        try:
            ready = await asyncio.wait_for(evt_sock.recv_json(), timeout=2.0)
            assert ready == {"ready": True, "heartbeat": True}
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            cmd_sock.close(linger=0)
            evt_sock.close(linger=0)
            ctx.term()

        assert engine.deregister_calls == [pool.base], (
            "serve_native shutdown must close staging pool"
        )
        assert pool._buffer is None

    asyncio.run(_run())


def test_real_sglang_stage_send_multirank_and_release_uses_zero_per_request_mr(monkeypatch):
    """Exercise real SGLang MMEncoder._stage_embeddings, _send, and MooncakeDelivery.release."""
    torch = pytest.importorskip("torch")
    server_mod = pytest.importorskip("sglang.srt.disaggregation.encoder.server")
    preproc_mod = pytest.importorskip("sglang.srt.disaggregation.encoder.preprocessor")
    try:
        from sglang.srt.managers.req_types import Modality
    except ImportError:
        from sglang.srt.managers.schedule_batch import Modality

    MMEncoder = server_mod.MMEncoder
    MooncakeDelivery = server_mod.MooncakeDelivery
    EncodeContext = server_mod.EncodeContext
    SendDestination = server_mod.SendDestination
    EncoderPreprocessResult = preproc_mod.EncoderPreprocessResult

    async def _run():
        engine = _FakeMooncakeEngine()
        encoder = MMEncoder.__new__(MMEncoder)
        encoder.rank = 0
        encoder.transfer_backend = "mooncake"
        encoder.use_mooncake = True
        encoder.device = "cpu"
        encoder.gpu_id = 0
        encoder.engine = engine
        encoder.req_states = {}
        encoder.abandoned_req_ids = set()
        encoder._embedding_dtype = torch.bfloat16
        encoder._element_size = 2
        encoder.delivery = MooncakeDelivery(encoder)
        encoder.preprocessor = SimpleNamespace(
            process_batch_mm_items=lambda *a, **k: None,
            get_num_patches=lambda *a, **k: 1,
            supports_modality=lambda *a, **k: True,
            preproc_executor=SimpleNamespace(submit=lambda *a, **k: None),
        )

        # Pool holds 2 of the 3 requests (4 tokens x 32 dims x 2B = 256B each) so one
        # fused batch exercises both pooled and fallback requests through real SGLang code.
        monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 512)
        epd_encoder.install_bridge(encoder, "smg-image-grid-v1", 1024 * 1024)
        pool = encoder._smg_mooncake_staging_pool
        assert pool is not None
        assert len(engine.register_calls) == 1

        requests = [{"req_id": f"rid-{i}", "num_parts": 1, "part_idx": 0} for i in range(3)]
        states = [encoder._acquire_encode_ref(r["req_id"]) for r in requests]
        grid = torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]], dtype=torch.int64)
        ctx = EncodeContext(
            req_id="rid-0",
            modality=Modality.IMAGE,
            preprocess_result=EncoderPreprocessResult(
                mm_inputs={}, grid_thw=grid, token_counts=[4, 4, 4]
            ),
            get_feature_fn=lambda _items: None,
            mm_feature=None,
            num_items=3,
            items_per_req=[1, 1, 1],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )
        fused = torch.stack(
            [torch.full((4, 32), float(i + 1), dtype=torch.bfloat16) for i in range(3)],
            dim=0,
        ).reshape(12, 32)

        results = encoder._stage_embeddings(ctx, requests, fused, keep_on_gpu=True)
        if inspect.isawaitable(results):
            results = await results
        for st in states:
            await encoder._release_encode_ref(st)

        assert len(results) == 3
        assert all(r == (256, 4, 32, None, None) for r in results)
        assert pool.hits == 2 and pool.fallbacks == 1 and pool.in_flight_slots == 2
        assert len(engine.register_calls) == 2, "only slab + 1 fallback MR should register"

        # Wire copy_without_embedding must strip _mr_ptr and _smg_pool_lease.
        wire = encoder.req_states["rid-0"].embedding_data.copy_without_embedding()
        assert wire.embedding is None
        assert wire._mr_ptr is None
        assert not hasattr(wire, "_smg_pool_lease")

        # Simulate 2 concurrent Prefill TP ranks sending rid-0 while release_request waits.
        send_entered = asyncio.Event()
        allow_finish = asyncio.Event()
        in_transfer = 0

        async def _gated_transfer(session_id, src_ptr, dst_ptr, size, **_kwargs):
            nonlocal in_transfer
            in_transfer += 1
            if in_transfer == 2:
                send_entered.set()
            await allow_finish.wait()
            return engine.transfer_sync(session_id, src_ptr, dst_ptr, size)

        class _StubTracker:
            def wait(self, timeout=None):
                return None

        class _StubSocket:
            def setsockopt(self, *a, **k):
                pass

            def connect(self, *a, **k):
                pass

            def send_multipart(self, *a, **k):
                return _StubTracker()

            def close(self, *a, **k):
                pass

        monkeypatch.setattr(
            server_mod,
            "get_disagg",
            lambda: SimpleNamespace(encoder_transfer_backend="mooncake"),
        )
        monkeypatch.setattr(server_mod, "config_socket", lambda *a, **k: None)
        encoder.sync_context = SimpleNamespace(socket=lambda _t: _StubSocket())
        encoder.executor = None
        encoder.send_timeout = 5.0
        monkeypatch.setattr(encoder, "_run_mooncake_transfer", _gated_transfer)

        st0 = encoder.req_states["rid-0"]
        dst0 = SendDestination.from_host_port(
            "127.0.0.1", 40001, session_id="p0", buffer_address=0x1000
        )
        dst1 = SendDestination.from_host_port(
            "127.0.0.1", 40002, session_id="p1", buffer_address=0x2000
        )

        t0 = asyncio.create_task(encoder.send_to_destination(st0, dst0))
        t1 = asyncio.create_task(encoder.send_to_destination(st0, dst1))
        await asyncio.wait_for(send_entered.wait(), timeout=2.0)

        # Release initiated while both sends are active must wait and keep the slot pinned.
        rel0 = asyncio.create_task(encoder.release_request("rid-0"))
        await asyncio.sleep(0.02)
        assert not rel0.done(), "release_request must wait until all active sends finish"
        assert pool.in_flight_slots == 2, "pool slot must stay pinned while sends are active"

        allow_finish.set()
        send0_res, send1_res, rel0_res = await asyncio.gather(t0, t1, rel0, return_exceptions=True)
        assert rel0_res is None, f"release_request failed: {rel0_res!r}"
        for send_res in (send0_res, send1_res):
            assert send_res is None or "cancelled after RDMA completion" in str(send_res), (
                f"unexpected send failure: {send_res!r}"
            )

        assert pool.in_flight_slots == 1, "rid-0 slot must release once all sends finish"
        assert len(engine.transfers) == 2
        expected_bytes = bytes(fused[:4].contiguous().view(torch.uint8).numpy().tobytes())
        assert all(raw == expected_bytes for _, _, _, _, raw in engine.transfers)
        assert len(engine.register_calls) == 2, "zero per-send MR registrations on pooled rid-0"
        assert engine.deregister_calls == [], "pooled rid-0 release must not call engine.deregister"

        # Release remaining pooled (rid-1) and fallback (rid-2) requests.
        await encoder.release_request("rid-1")
        fallback_ptr = encoder.req_states["rid-2"].embedding_data._mr_ptr
        await encoder.release_request("rid-2")
        assert pool.in_flight_slots == 0
        assert engine.deregister_calls == [fallback_ptr], "only fallback MR deregisters"

        pool.close()
        assert engine.deregister_calls == [fallback_ptr, pool.base]

    asyncio.run(_run())


def test_mooncake_staging_pool_aclose_quarantine_and_unpin(monkeypatch):
    """Timed-out/cancelled shutdown pins registered slabs across GC and unpins after deregister."""
    import time

    fake_torch = _install_fake_torch(monkeypatch)
    dev = _FakeDevice("cuda:0")
    ready_state = {"done": False}

    class _ToggleEvent:
        def record(self, _stream=None):
            pass

        def query(self):
            return ready_state["done"]

        def synchronize(self):
            raise AssertionError("non-blocking close/aclose must not call synchronize()")

    cuda_mod = SimpleNamespace(
        Event=_ToggleEvent,
        current_stream=lambda _dev=None: object(),
    )
    fake_torch.cuda = cuda_mod
    fake_torch.get_device_module = lambda _t: cuda_mod
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _dev, **_k: 512)

    # 1. Timed-out aclose() retains pending orphan slab across timeout; late completion deregisters & unpins.
    ready_state["done"] = False
    pinned_before1 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine1 = _FakeMooncakeEngine()
    enc1 = _make_fake_encoder(engine1, device="cuda:0")
    enc1._stage_embedding_batch = lambda batch: batch
    pool1 = epd_encoder._install_mooncake_staging_pool(enc1)
    assert pool1 is not None
    src1 = _FakeByteTensor(bytearray(b"A" * 256), 0, 256, dev, dtype="f32")
    mm1 = SimpleNamespace(req_id="late-unpin", embedding=src1, _mr_ptr=None)
    enc1._register_shared_mr(mm1, src1)
    del mm1
    gc.collect()

    base1 = pool1.base
    slab_ref1 = weakref.ref(pool1._buffer)
    asyncio.run(pool1.aclose(timeout=0.02))
    assert engine1.deregister_calls == []
    assert any(s is slab_ref1() for s in epd_encoder._PINNED_FAILED_SLABS)

    ready_state["done"] = True
    asyncio.run(pool1.aclose(timeout=0.05))
    assert engine1.deregister_calls == [base1]
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before1
    del enc1, pool1
    gc.collect()
    assert slab_ref1() is None, "slab must collect once late deregistration succeeds"

    # 2. Cancelled aclose() keeps slab pinned across GC and never stalls the event loop (even with
    #    a queued release or another thread holding pool._lock during a slow call).
    ready_state["done"] = False
    pinned_before2 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine2 = _FakeMooncakeEngine()
    enc2 = _make_fake_encoder(engine2, device="cuda:0")
    enc2._stage_embedding_batch = lambda batch: batch
    pool2 = epd_encoder._install_mooncake_staging_pool(enc2)
    assert pool2 is not None
    src2 = _FakeByteTensor(bytearray(b"B" * 256), 0, 256, dev, dtype="f32")
    mm2 = SimpleNamespace(req_id="cancel-orphan", embedding=src2, _mr_ptr=None)
    enc2._register_shared_mr(mm2, src2)
    del mm2
    gc.collect()

    base2 = pool2.base
    slab_ref2 = weakref.ref(pool2._buffer)
    pool_ref2 = weakref.ref(pool2)

    async def _cancel_aclose(pool):
        task = asyncio.create_task(pool.aclose(timeout=1.0))
        await asyncio.sleep(0.015)
        start = asyncio.get_running_loop().time()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return asyncio.get_running_loop().time() - start

    try:
        cancel_elapsed = asyncio.run(_cancel_aclose(pool2))
        assert cancel_elapsed < 0.08
        assert engine2.deregister_calls == []
        del enc2, pool2
        gc.collect()
        assert pool_ref2() is None
        assert slab_ref2() is not None, "cancelled aclose must retain pending registered slab"
        assert base2 in engine2.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before2:]
    gc.collect()
    assert slab_ref2() is None

    pinned_before2b = len(epd_encoder._PINNED_FAILED_SLABS)
    engine2b = _FakeMooncakeEngine()
    orig_dereg2b = engine2b.deregister

    def _slow_dereg2b(ptr):
        time.sleep(0.15)
        return orig_dereg2b(ptr)

    engine2b.deregister = _slow_dereg2b
    pool2b = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine2b)
    _, _, slot2b = pool2b.try_alloc(256)
    base2b = pool2b.base
    slab_ref2b = weakref.ref(pool2b._buffer)
    pool_ref2b = weakref.ref(pool2b)

    async def _cancel_with_queued_and_contended_lock(pool, slot_id):
        task = asyncio.create_task(pool.aclose(timeout=1.0))
        await asyncio.sleep(0.015)
        pool._deferred_releases.append((slot_id, None))
        lock_held = threading.Event()
        release_lock = threading.Event()

        def _hold_lock():
            with pool._lock:
                lock_held.set()
                release_lock.wait(timeout=2.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert lock_held.wait(timeout=2.0)
        loop = asyncio.get_running_loop()
        timer_lag = []

        async def _timer():
            t0 = loop.time()
            await asyncio.sleep(0.01)
            timer_lag.append(loop.time() - t0)

        try:
            timer_task = asyncio.create_task(_timer())
            t0 = loop.time()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            cancel_dt = loop.time() - t0
            await timer_task
            return cancel_dt, timer_lag[0]
        finally:
            release_lock.set()
            holder.join(timeout=2.0)

    try:
        cancel_dt, timer_dt = asyncio.run(_cancel_with_queued_and_contended_lock(pool2b, slot2b))
        assert cancel_dt < 0.05, f"aclose cancellation stalled event loop ({cancel_dt:.3f}s)"
        assert timer_dt < 0.08, f"sibling event-loop timer stalled ({timer_dt:.3f}s)"
        assert engine2b.deregister_calls == []
        assert any(s is slab_ref2b() for s in epd_encoder._PINNED_FAILED_SLABS), (
            "cancelled aclose must retain registered slab in global pin storage"
        )
        del pool2b
        gc.collect()
        assert pool_ref2b() is None
        assert slab_ref2b() is not None, (
            "cancelled aclose with queued release must keep registered slab alive across GC"
        )
        assert base2b in engine2b.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before2b:]
    gc.collect()
    assert slab_ref2b() is None

    # 3. Synchronous close() retains slab across GC for pending orphans, contended releases,
    #    raw try_alloc() slots, and raising event.query descriptors; late release unpins cleanly.
    ready_state["done"] = False
    pinned_before3_o = len(epd_encoder._PINNED_FAILED_SLABS)
    engine3_orphan = _FakeMooncakeEngine()
    enc3_orphan = _make_fake_encoder(engine3_orphan, device="cuda:0")
    enc3_orphan._stage_embedding_batch = lambda batch: batch
    pool3_orphan = epd_encoder._install_mooncake_staging_pool(enc3_orphan)
    assert pool3_orphan is not None
    src3_o = _FakeByteTensor(bytearray(b"O" * 256), 0, 256, dev, dtype="f32")
    mm3_o = SimpleNamespace(req_id="close-pending-orphan", embedding=src3_o, _mr_ptr=None)
    enc3_orphan._register_shared_mr(mm3_o, src3_o)
    del mm3_o
    gc.collect()
    base3_o = pool3_orphan.base
    slab_ref3_o = weakref.ref(pool3_orphan._buffer)
    pool_ref3_o = weakref.ref(pool3_orphan)
    try:
        pool3_orphan.close()
        assert any(s is slab_ref3_o() for s in epd_encoder._PINNED_FAILED_SLABS)
        del enc3_orphan, pool3_orphan
        gc.collect()
        assert pool_ref3_o() is None
        assert slab_ref3_o() is not None, (
            "synchronous close() must retain slab with a pending orphan across GC"
        )
        assert base3_o in engine3_orphan.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before3_o:]
    gc.collect()
    assert slab_ref3_o() is None

    pinned_before3 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine3 = _FakeMooncakeEngine()
    pool3 = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine3)
    _, _, slot3_a = pool3.try_alloc(256)
    _, _, slot3_b = pool3.try_alloc(256)
    lease3_a = pool3.acquire_lease(slot3_a, event=_ToggleEvent())
    lease3_b = pool3.acquire_lease(slot3_b, event=None)
    base3 = pool3.base
    slab_ref3 = weakref.ref(pool3._buffer)
    pool_ref3 = weakref.ref(pool3)
    try:
        pool3.close()
        with pool3._lock:
            del lease3_a
            gc.collect()
        lease3_b.release_now()
        del lease3_b, pool3
        gc.collect()
        assert pool_ref3() is None
        assert slab_ref3() is not None, (
            "pending orphan drained via release() after close() must retain slab across GC"
        )
        assert base3 in engine3.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before3:]
    gc.collect()
    assert slab_ref3() is None

    pinned_before3b = len(epd_encoder._PINNED_FAILED_SLABS)
    engine3b = _FakeMooncakeEngine()
    pool3b = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine3b)
    view3b, _, slot3b = pool3b.try_alloc(256)
    base3b = pool3b.base
    slab_ref3b = weakref.ref(pool3b._buffer)
    asyncio.run(pool3b.aclose(timeout=0.02))
    assert any(s is slab_ref3b() for s in epd_encoder._PINNED_FAILED_SLABS)
    del view3b
    pool3b.release(slot3b)
    assert engine3b.deregister_calls == [base3b]
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before3b
    del pool3b
    gc.collect()
    assert slab_ref3b() is None

    class _BadDescriptorEvent:
        @property
        def query(self):
            raise RuntimeError("injected query descriptor lookup failure")

    pinned_before3c = len(epd_encoder._PINNED_FAILED_SLABS)
    engine3c = _FakeMooncakeEngine()
    pool3c = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine3c)
    _, _, slot3c = pool3c.try_alloc(256)
    pool3c._pending_event_releases.append((slot3c, _BadDescriptorEvent(), 0, None, 0.0))
    base3c = pool3c.base
    slab_ref3c = weakref.ref(pool3c._buffer)
    pool_ref3c = weakref.ref(pool3c)
    try:
        with pytest.raises(RuntimeError, match="injected query descriptor lookup failure"):
            pool3c.close()
        del pool3c
        gc.collect()
        assert pool_ref3c() is None
        assert slab_ref3c() is not None, (
            "registered slab must survive GC even when close() raises during initial drain"
        )
        assert base3c in engine3c.registered
    finally:
        with epd_encoder._PINNED_FAILED_SLABS_LOCK:
            del epd_encoder._PINNED_FAILED_SLABS[pinned_before3c:]
    gc.collect()
    assert slab_ref3c() is None

    # 4. A late _quarantine_slab() call after deregistration+unpin finished re-appends the slab
    #    during its scan and must remove it via the _deregistered should_unpin re-check.
    pinned_before4 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine4 = _FakeMooncakeEngine()
    pool4 = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine4)
    _, _, slot4 = pool4.try_alloc(256)
    pool4.close()
    base4 = pool4.base
    slab4 = pool4._buffer
    slab_ref4 = weakref.ref(slab4)
    pool4.release(slot4)
    assert engine4.deregister_calls == [base4]
    assert not any(s is slab4 for s in epd_encoder._PINNED_FAILED_SLABS)
    pool4._quarantine_slab(slab4)
    assert not any(s is slab4 for s in epd_encoder._PINNED_FAILED_SLABS), (
        "late _quarantine_slab() after deregistration must unpin via should_unpin re-check"
    )
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before4
    del slab4, pool4
    gc.collect()
    assert slab_ref4() is None

    # 5. Concurrent aclose(timeout=0.01) during slow deregister does not wait on quarantine lock,
    #    and _quarantine_slab() / _unpin_registered_slab() do not trigger GC under the lock.
    pinned_before5 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine5 = _FakeMooncakeEngine()
    dereg_entered = threading.Event()
    dereg_release = threading.Event()
    orig_dereg5 = engine5.deregister

    def _blocked_dereg5(ptr):
        dereg_entered.set()
        dereg_release.wait(timeout=2.0)
        return orig_dereg5(ptr)

    engine5.deregister = _blocked_dereg5
    pool5 = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine5)
    t_close = threading.Thread(target=pool5.close, daemon=True)
    t_close.start()
    assert dereg_entered.wait(timeout=2.0)
    try:
        t0 = time.monotonic()
        asyncio.run(pool5.aclose(timeout=0.01))
        dt = time.monotonic() - t0
        assert dt < 0.08, f"aclose(timeout=0.01) blocked behind slow deregister ({dt:.3f}s)"
    finally:
        dereg_release.set()
        t_close.join(timeout=2.0)
    assert engine5.deregister_calls == [pool5.base]
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before5

    pinned_before5b = len(epd_encoder._PINNED_FAILED_SLABS)
    engine5b = _FakeMooncakeEngine()
    pool5b = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine5b)
    _, _, slot5b = pool5b.try_alloc(256)
    lease5b = pool5b.acquire_lease(slot5b, event=None)
    pool5b.close()
    cyc5b = [lease5b]
    cyc5b.append(cyc5b)
    del lease5b, cyc5b
    old_thresh = gc.get_threshold()
    held_during_gc = []

    def _gc_cb(phase, info):
        if phase == "start" and epd_encoder._PINNED_FAILED_SLABS_LOCK._is_owned():
            held_during_gc.append(info["generation"])

    gc.callbacks.append(_gc_cb)
    try:
        gc.set_threshold(1, 1, 1)
        pool5b._quarantine_slab(pool5b._buffer)
    finally:
        gc.set_threshold(*old_thresh)
        gc.callbacks.remove(_gc_cb)
    assert held_during_gc == [], (
        f"_quarantine_slab() must not trigger GC under quarantine lock ({held_during_gc})"
    )
    gc.collect()
    assert engine5b.deregister_calls == [pool5b.base]
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before5b

    # 6. Startup safety: register failure unpins slab immediately, append OOM prevents register,
    #    and healthy multi-poll aclose() never appends to _PINNED_FAILED_SLABS during polling.
    pinned_before6a = len(epd_encoder._PINNED_FAILED_SLABS)
    engine6a = _FakeMooncakeEngine(fail_register_on={0})
    with pytest.raises(RuntimeError, match="injected register failure"):
        epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine6a)
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before6a

    append_attempts = []

    class _FailAppendList(list):
        def append(self, item):
            append_attempts.append(type(item).__name__)
            raise MemoryError("injected pin-list append OOM")

    engine6b = _FakeMooncakeEngine()
    with monkeypatch.context() as mp:
        mp.setattr(epd_encoder, "_PINNED_FAILED_SLABS", _FailAppendList())
        with pytest.raises(MemoryError, match="injected pin-list append OOM"):
            epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine6b)
    assert engine6b.register_calls == [], "append OOM must abort before engine.register()"

    append_attempts.clear()
    poll_seq = iter([False, False, True])

    class _ThreePollEvent:
        def record(self, _stream=None):
            pass

        def query(self):
            return next(poll_seq, True)

        def synchronize(self):
            raise AssertionError("aclose must not call synchronize()")

    cuda_mod.Event = _ThreePollEvent
    pinned_before6c = len(epd_encoder._PINNED_FAILED_SLABS)
    engine6c = _FakeMooncakeEngine()
    enc6c = _make_fake_encoder(engine6c, device="cuda:0")
    enc6c._stage_embedding_batch = lambda batch: batch
    pool6c = epd_encoder._install_mooncake_staging_pool(enc6c)
    assert pool6c is not None
    src6c = _FakeByteTensor(bytearray(b"F" * 256), 0, 256, dev, dtype="f32")
    mm6c = SimpleNamespace(req_id="three-poll-ok", embedding=src6c, _mr_ptr=None)
    enc6c._register_shared_mr(mm6c, src6c)
    del mm6c
    gc.collect()
    with monkeypatch.context() as mp:
        mp.setattr(epd_encoder, "_PINNED_FAILED_SLABS", _FailAppendList())
        asyncio.run(pool6c.aclose(timeout=0.05))
    assert engine6c.deregister_calls == [pool6c.base]
    assert append_attempts == [], "healthy aclose() polls must not append to _PINNED_FAILED_SLABS"
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before6c

    # 7. Post-registration __init__ failure (e.g. OOM in logger.info) rolls back by deregistering
    #    and unpinning the unused slab before propagating the original error.
    pinned_before7 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine7 = _FakeMooncakeEngine()
    with monkeypatch.context() as mp:
        mp.setattr(
            epd_encoder.logger,
            "info",
            lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("injected allocation log OOM")),
        )
        with pytest.raises(MemoryError, match="injected allocation log OOM"):
            epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine7)
    assert len(engine7.register_calls) == 1
    assert engine7.deregister_calls == [engine7.register_calls[0][0]]
    assert engine7.registered == {}
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before7

    # 8. Reentrant unpinning across three pools (simulating line-trace GC between check and del)
    #    defers nested removals so another pool's slab is never shifted and unpinned by mistake,
    #    and finalizer-claimed teardowns run strictly after _PINNED_FAILED_SLABS_LOCK is released.
    pinned_before8 = len(epd_encoder._PINNED_FAILED_SLABS)
    engine8_a = _FakeMooncakeEngine()
    engine8_b = _FakeMooncakeEngine()
    engine8_c = _FakeMooncakeEngine()
    dereg_lock_owned = []
    orig_dereg8_a = engine8_a.deregister

    def _check_dereg8_a(ptr):
        dereg_lock_owned.append(epd_encoder._PINNED_FAILED_SLABS_LOCK._is_owned())
        return orig_dereg8_a(ptr)

    engine8_a.deregister = _check_dereg8_a
    pool8_a = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine8_a)
    pool8_b = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine8_b)
    pool8_c = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=512, engine=engine8_c)
    _, _, slot8_a = pool8_a.try_alloc(256)
    lease8_a = pool8_a.acquire_lease(slot8_a, event=None)
    pool8_a.close()
    was_gc_enabled8 = gc.isenabled()
    gc.disable()
    try:
        cyc8_a = [lease8_a]
        cyc8_a.append(cyc8_a)
        del lease8_a, cyc8_a
        slab_ref8_a = weakref.ref(pool8_a._buffer)
        slab_ref8_b = weakref.ref(pool8_b._buffer)
        slab_ref8_c = weakref.ref(pool8_c._buffer)
        base8_a, base8_b, base8_c = pool8_a.base, pool8_b.base, pool8_c.base
        reenter_unpin = [pool8_a._unpin_registered_slab]
        reentered_unpin = {"done": False}
        target_idx = pinned_before8 + 1

        def _trace_reenter(frame, event, _arg):
            if (
                event == "line"
                and frame.f_code.co_name == "_unpin_registered_slab"
                and not reentered_unpin["done"]
                and frame.f_locals.get("idx") == target_idx
                and epd_encoder._PINNED_FAILED_SLABS_LOCK._is_owned()
            ):
                line_src = inspect.getsourcelines(frame.f_code)
                rel_idx = frame.f_lineno - line_src[1]
                if 0 <= rel_idx < len(line_src[0]) and "del reg_slabs[idx]" in line_src[0][rel_idx]:
                    reentered_unpin["done"] = True
                    gc.collect()
                    reenter_unpin.pop()(slab_ref8_a())
            return _trace_reenter

        try:
            sys.settrace(_trace_reenter)
            pool8_b.close()
        finally:
            sys.settrace(None)
    finally:
        if was_gc_enabled8:
            gc.enable()
    assert reentered_unpin["done"]
    assert dereg_lock_owned == [False], (
        "finalizer teardown triggered under quarantine lock must run after lock release"
    )
    assert engine8_a.deregister_calls == [base8_a]
    assert engine8_b.deregister_calls == [base8_b]
    assert engine8_c.deregister_calls == []
    del pool8_a, pool8_b, pool8_c
    gc.collect()
    assert slab_ref8_a() is None
    assert slab_ref8_b() is None
    assert slab_ref8_c() is not None, (
        "reentrant unpin must not shift and delete pool8_c's registered slab"
    )
    assert base8_c in engine8_c.registered
    with epd_encoder._PINNED_FAILED_SLABS_LOCK:
        del epd_encoder._PINNED_FAILED_SLABS[pinned_before8:]
    gc.collect()
    assert slab_ref8_c() is None

    # 9. Batch teardown isolation: collecting 350 pools in one pass drains iteratively without
    #    RecursionError, an exception in one deferred teardown does not abort pool construction
    #    or strand remaining deferred pools, and an unrelated thread's aclose() never drains
    #    another thread's queued slow teardown.
    from smg_grpc_servicer.sglang import epd_staging_pool

    pinned_before9 = len(epd_encoder._PINNED_FAILED_SLABS)
    bulk_engines = []
    bulk_pools = []
    for _ in range(350):
        eng_i = _FakeMooncakeEngine()
        pool_i = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_i)
        _, _, sid_i = pool_i.try_alloc(256)
        pool_i.close()
        pool_i._deferred_releases.append((sid_i, None))
        bulk_engines.append(eng_i)
        bulk_pools.append(pool_i)
    anchor_eng = _FakeMooncakeEngine()
    anchor_pool = epd_encoder.MooncakeStagingPool(
        device="cuda:0", size_bytes=256, engine=anchor_eng
    )
    bulk_fired = {"done": False}

    class _EnqueueAllOnLen(list):
        def __len__(self):
            if not bulk_fired["done"]:
                bulk_fired["done"] = True
                for bp in bulk_pools:
                    bp._drain_deferred_nonblocking()
            return super().__len__()

    with monkeypatch.context() as mp:
        mp.setattr(epd_encoder, "_PINNED_FAILED_SLABS", _EnqueueAllOnLen())
        anchor_pool._quarantine_slab(anchor_pool._buffer)
    anchor_pool.close()
    assert bulk_fired["done"]
    assert all(len(e.deregister_calls) == 1 for e in bulk_engines)
    assert len(epd_encoder._PINNED_FAILED_SLABS) == pinned_before9

    # Error isolation during __init__ deferred teardown drain: pool_err failure neither aborts
    # pool_ok's teardown nor fails new pool_new construction.
    pinned_before9b = len(epd_encoder._PINNED_FAILED_SLABS)
    eng_err = _FakeMooncakeEngine()
    pool_err = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_err)
    _, _, sid_err = pool_err.try_alloc(256)
    pool_err.close()
    pool_err._unpin_registered_slab = lambda _s: (_ for _ in ()).throw(
        MemoryError("injected deferred unpin OOM")
    )
    eng_ok = _FakeMooncakeEngine()
    pool_ok = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_ok)
    _, _, sid_ok = pool_ok.try_alloc(256)
    pool_ok.close()
    eng_new = _FakeMooncakeEngine()
    err_batch_fired = {"done": False}

    class _TriggerTwoOnAppend(list):
        def append(self, item):
            super().append(item)
            if not err_batch_fired["done"]:
                err_batch_fired["done"] = True
                pool_err.release_deferred(sid_err)
                pool_ok.release_deferred(sid_ok)

    init_slabs = _TriggerTwoOnAppend()
    with monkeypatch.context() as mp:
        mp.setattr(epd_encoder, "_PINNED_FAILED_SLABS", init_slabs)
        pool_new = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_new)
    assert err_batch_fired["done"]
    assert eng_ok.deregister_calls == [pool_ok.base], "second deferred pool must still deregister"
    assert len(eng_new.register_calls) == 1
    pool_new.close()
    assert eng_new.deregister_calls == [pool_new.base]
    assert len(init_slabs) == 0
    with epd_encoder._PINNED_FAILED_SLABS_LOCK:
        del epd_encoder._PINNED_FAILED_SLABS[pinned_before9b:]

    # Cross-thread isolation: another thread's aclose(timeout=0.01) never drains a worker's batch.
    eng_slow = _FakeMooncakeEngine()
    orig_slow_dereg = eng_slow.deregister

    def _slow_dereg9(ptr):
        time.sleep(0.15)
        return orig_slow_dereg(ptr)

    eng_slow.deregister = _slow_dereg9
    pool_slow = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_slow)
    _, _, sid_slow = pool_slow.try_alloc(256)
    pool_slow.close()
    worker_holding = threading.Event()
    worker_release = threading.Event()

    def _worker_enqueue():
        epd_staging_pool._PINNED_FAILED_SLABS_LOCK.acquire()
        epd_staging_pool._PINNED_LOCK_ACTIVE = True
        try:
            pool_slow.release_deferred(sid_slow)
            worker_holding.set()
            worker_release.wait(timeout=2.0)
            batch = epd_staging_pool._detach_deferred_teardowns_locked()
        finally:
            epd_staging_pool._PINNED_LOCK_ACTIVE = False
            epd_staging_pool._PINNED_FAILED_SLABS_LOCK.release()
        if batch is not None:
            epd_staging_pool._drain_deferred_teardowns(batch)

    eng_fast = _FakeMooncakeEngine()
    pool_fast = epd_encoder.MooncakeStagingPool(device="cuda:0", size_bytes=256, engine=eng_fast)
    _, _, sid_fast = pool_fast.try_alloc(256)
    worker_t = threading.Thread(target=_worker_enqueue, daemon=True)
    worker_t.start()
    assert worker_holding.wait(timeout=2.0)
    try:
        t0 = time.monotonic()
        asyncio.run(pool_fast.aclose(timeout=0.01))
        dt = time.monotonic() - t0
        assert dt < 0.08, f"unrelated aclose() drained worker's slow teardown ({dt:.3f}s)"
    finally:
        worker_release.set()
        worker_t.join(timeout=2.0)
    pool_fast.release(sid_fast)
    assert eng_slow.deregister_calls == [pool_slow.base]
    assert eng_fast.deregister_calls == [pool_fast.base]
