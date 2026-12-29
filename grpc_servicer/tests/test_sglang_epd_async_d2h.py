"""Tests for publish-on-complete off-loop EPD item-cache miss D2H offload."""

import asyncio
import gc
import sys
import threading
import time
import weakref
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
from smg_grpc_servicer.sglang import epd_encoder
from smg_grpc_servicer.sglang.epd_encoder import PerItemEmbeddingCache as _Cache

_Dev = namedtuple("_Dev", ("type", "index"), defaults=(0,))


def _k(n):
    return bytes([n]) * 8


def _boom(*_a, **_kw):
    raise RuntimeError("boom")


def _noop(*_a, **_kw):
    pass


class _Tensor:
    def __init__(self, rows, device, on_to=None, rec_err=False, rec_streams=None, **kw):
        raw = isinstance(rows, bytearray)
        self.rows, self.device = rows if (raw or kw.get("view")) else list(rows), device
        self._on_to, self._rec_err = on_to, rec_err
        self._s, self._e, self._on_copy = kw.get("s", 0), kw.get("e", len(rows)), kw.get("on_copy")
        self._pinned, self.dtype = kw.get("pinned", False), "uint8" if raw else "float16"
        self.nbytes = (self._e - self._s) if raw else len(self.rows) * 8
        self.shape = (self.nbytes,) if raw else (len(self.rows), 4)
        self._st_nbytes = kw.get("st_nbytes", self.nbytes)
        self._st_ptr = kw.get("st_ptr", id(self))
        self.recorded_streams = [] if rec_streams is None else rec_streams
        self.numel = (lambda: self.nbytes) if raw else (lambda: len(self.rows) * 4)
        self.element_size = (lambda: 1) if raw else (lambda: 2)
        self.is_contiguous, self.is_pinned = lambda: True, lambda: self._pinned
        self.contiguous = self.reshape = self.view = lambda *_: self
        self.cpu = lambda: self.to("cpu")
        if kw.get("with_storage", True):
            self.untyped_storage = lambda: NS(
                nbytes=lambda: self._st_nbytes, data_ptr=lambda: self._st_ptr
            )
        self.detach = lambda: _Tensor(
            self.rows,
            device,
            on_to,
            rec_err,
            self.recorded_streams,
            s=self._s,
            e=self._e,
            pinned=self._pinned,
            on_copy=self._on_copy,
            st_nbytes=self._st_nbytes,
            st_ptr=self._st_ptr,
            with_storage=kw.get("with_storage", True),
        )

    def clone(self):
        r = (
            bytearray(self.rows[self._s : self._e])
            if isinstance(self.rows, bytearray)
            else list(self.rows)
        )
        return _Tensor(
            r,
            self.device,
            self._on_to,
            self._rec_err,
            [],
            pinned=self._pinned,
            on_copy=self._on_copy,
        )

    def __getitem__(self, sl):
        limit = self.nbytes if isinstance(self.rows, bytearray) else len(self.rows)
        s, e = self._s + (sl.start or 0), self._s + (limit if sl.stop is None else sl.stop)
        return _Tensor(
            self.rows,
            self.device,
            pinned=self._pinned,
            s=s,
            e=e,
            view=True,
            on_copy=self._on_copy,
            st_nbytes=self._st_nbytes,
            st_ptr=self._st_ptr,
        )

    def record_stream(self, stream):
        _boom() if self._rec_err else self.recorded_streams.append(stream)

    def copy_(self, src, non_blocking=False):
        if self._on_copy:
            self._on_copy(src, non_blocking)
        self.rows[self._s : self._e] = src.rows[src._s : src._e]
        return self

    def to(self, device="cpu", copy=False, memory_format=None):
        if self._on_to is not None:
            self._on_to(self, device, copy, memory_format)
        r = (
            bytearray(self.rows[self._s : self._e])
            if isinstance(self.rows, bytearray)
            else self.rows
        )
        return _Tensor(r, _Dev(str(device), None))


def _install_torch(monkeypatch, dev_type="cuda", *, no_stream_api=False, **opts):
    local, compute = threading.local(), NS(device=_Dev(dev_type, 0))
    created, set_devs, events = [], [], []

    def _new_stream(device):
        if opts.get("fail_stream"):
            _boom()
        if opts.get("stream_none"):
            return None
        waited = []
        wf = None if opts.get("omit_wait") else (_boom if opts.get("wait_err") else waited.append)
        s = NS(device=device, waited=waited, wait_event=wf, synchronize=opts.get("sync_cb"))
        created.append(s)
        return s

    def _new_event():
        ev = NS(recorded=[], synced=0)
        ev.record = _boom if opts.get("rec_err") else ev.recorded.append
        ev.synchronize = lambda: setattr(ev, "synced", ev.synced + 1)
        events.append(ev)
        return ev

    @contextmanager
    def _use_stream(s):
        prev, local.stream = getattr(local, "stream", None), s
        try:
            yield
        finally:
            local.stream = prev

    def _split(t, counts, dim=0):
        out, pos, rs = [], 0, t.recorded_streams
        for c in counts:
            out.append(
                _Tensor(
                    t.rows[pos : pos + c],
                    t.device,
                    t._on_to,
                    t._rec_err,
                    rs,
                    st_nbytes=t._st_nbytes,
                    st_ptr=t._st_ptr,
                )
            )
            pos += c
        return out

    mod = NS()
    if not no_stream_api:
        mod = NS(compute=compute, streams=created, devices=set_devs, events=events)
        mod.active = lambda: getattr(local, "stream", None)
        mod.current_stream, mod.set_device = lambda _d: compute, set_devs.append
        mod.Stream, mod.Event, mod.stream = _new_stream, _new_event, _use_stream
    ft = NS(inference_mode=nullcontext, no_grad=nullcontext, contiguous_format="contiguous")
    ft.device, ft.split = lambda s: _Dev(s, None if s == "cpu" else 0), _split
    ft.empty = lambda shape, dtype=None, device=None: _Tensor([0] * shape[0], device)
    if dev_type != "cpu":
        setattr(ft, dev_type, mod)
    monkeypatch.setitem(sys.modules, "torch", ft)
    return mod


async def _run_miss(
    keys, miss, *, counts=None, budget=256, cache=None, reserve_cpu=None, encoder=None, gpu=True
):
    enc = encoder or NS(_smg_tp_size=1, _smg_item_cache=cache, _smg_reserve_cpu_bytes=reserve_cpu)
    if encoder is None:
        enc._build_model_mm_items = lambda _f, _p, idxs, _m: idxs
    enc._smg_item_cache_budget_bytes = budget
    pre = NS(_smg_item_keys=list(keys), token_counts=list(counts or [1] * len(keys)))
    ctx = NS(preprocess_result=pre, is_health_check=False, modality=NS(name="IMAGE"))
    ctx.num_items, ctx.mm_feature, ctx.get_feature_fn = len(keys), None, lambda _mm: miss
    return enc, await epd_encoder.cached_compute_direct_embedding(None, enc, ctx, keep_on_gpu=gpu)


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pred()


def _gc_eq(live, expected):
    gc.collect()
    return live[0] == expected


def _cpu_tracker():
    live, fail_next = [0], []

    def _reserve(nbytes):
        if fail_next and fail_next.pop(0):
            raise MemoryError("host budget exhausted")
        lease = set()
        live[0] += nbytes
        weakref.finalize(lease, lambda nb=nbytes: live.__setitem__(0, live[0] - nb))
        return lease

    return _reserve, live, fail_next


@pytest.mark.asyncio
@pytest.mark.parametrize("dev_type,dev_idx", [("cuda", 0), ("npu", 1), ("xpu", 0), ("musa", 0)])
async def test_async_miss_offload_across_accelerators(monkeypatch, dev_type, dev_idx):
    """Miss path returns before D2H finishes and publishes contiguous CPU slices on completion."""
    mod = _install_torch(monkeypatch, dev_type)
    entered, release, seen = threading.Event(), threading.Event(), []

    def _on_to(_t, dev, copy, fmt):
        seen.append((threading.current_thread().name, mod.active(), dev, copy, fmt))
        entered.set()
        assert release.wait(2.0)

    dev, k0, k1, k2 = _Dev(dev_type, dev_idx), _k(1), _k(2), _k(3)
    miss = _Tensor([1, 2, 3], dev, on_to=_on_to)
    enc, out = await _run_miss([k0, k1], miss, counts=[2, 1])
    cache = enc._smg_item_cache
    try:
        assert out is miss and entered.wait(2.0)
        assert not cache.contains(k0) and not cache.contains(k1)
        assert cache.inflight_bytes == miss.nbytes and len(mod.streams) == 1
        cs = mod.streams[0]
        assert miss.recorded_streams == [cs, cs] and mod.events[0].recorded == [mod.compute]
        assert cs.waited == [mod.events[0]] and mod.devices == [dev_idx]
        assert seen[0][0].startswith("smg-epd-d2h") and seen[0][1] is cs
        assert seen[0][2:] == ("cpu", True, "contiguous")

        release.set()
        _wait_until(lambda: cache.inflight_bytes == 0 and cache.contains(k1))
        assert cache.get(k0).device.type == "cpu" and cache.get(k0).rows == [1, 2]
        assert cache.get(k1).rows == [3]

        await _run_miss([k2], _Tensor([9], dev), encoder=enc)
        _wait_until(lambda: cache.contains(k2) and cache.inflight_bytes == 0)
        assert len(mod.streams) == 1 and cache.get(k2).rows == [9]
    finally:
        release.set()
        cache.close(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["omit_wait", "wait_err"])
async def test_wait_event_fallback_to_event_synchronize(monkeypatch, mode):
    """Worker falls back to compute_done.synchronize() when wait_event is missing or fails."""
    mod = _install_torch(monkeypatch, "cuda", **{mode: True})
    enc, _ = await _run_miss([_k(10)], _Tensor([7, 8], _Dev("cuda", 0)), counts=[2])
    cache = enc._smg_item_cache
    try:
        _wait_until(lambda: cache.contains(_k(10)) and cache.inflight_bytes == 0)
        assert mod.events[0].synced == 1 and cache.get(_k(10)).rows == [7, 8]
    finally:
        cache.close(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["cpu", "no_stream_api", "fail_stream", "rec_err", "stream_none"])
async def test_sync_fallback_on_cpu_or_unavailable_streams(monkeypatch, case):
    """CPU tensors or unavailable stream/event APIs fall back synchronously with zero threads."""
    dev_type = "cpu" if case == "cpu" else "cuda"
    _install_torch(monkeypatch, dev_type, **{case: True} if case != "cpu" else {})
    enc, _ = await _run_miss([_k(20)], _Tensor([4, 5], _Dev(dev_type, 0)), counts=[2])
    cache = enc._smg_item_cache
    assert cache.contains(_k(20)) and cache.get(_k(20)).rows == [4, 5]
    assert cache._d2h_thread is None and cache.inflight_bytes == 0


@pytest.mark.asyncio
async def test_dedup_inflight_caps_and_clear_generation_guard(monkeypatch):
    """Dedup, inflight_bytes/batch caps, and clear() generation guard all hold deterministically."""
    _install_torch(monkeypatch, "cuda")
    entered, release, to_calls = threading.Event(), threading.Event(), []
    dev, k0, k1, k2, k3 = _Dev("cuda", 0), _k(30), _k(31), _k(32), _k(33)
    cache = _Cache(max_bytes=16, max_inflight_batches=2)
    try:
        miss1 = _Tensor(
            [1], dev, lambda t, *_: (to_calls.append(t.rows[:]), entered.set(), release.wait(2))
        )
        enc, out1 = await _run_miss([k0, k0], miss1, budget=16, cache=cache)
        assert out1.rows == [1, 1] and entered.wait(2.0) and cache.inflight_bytes == 8
        await _run_miss([k0, k1, k2], _Tensor([1, 2, 3], dev), budget=16, encoder=enc)
        assert cache.inflight_bytes == 16 and cache.dropped_inserts == 1
        await _run_miss([k3], _Tensor([4], dev), budget=16, encoder=enc)
        assert cache.dropped_inserts == 2

        cache.clear()
        release.set()
        _wait_until(lambda: cache.inflight_bytes == 0 and cache._inflight_batches == 0)
        assert to_calls == [[1]]
        assert not (cache.contains(k0) or cache.contains(k1) or cache.contains(k3))

        await _run_miss([k3], _Tensor([9], dev), budget=16, encoder=enc)
        _wait_until(lambda: cache.contains(k3) and cache.inflight_bytes == 0)
        assert cache.get(k3).rows == [9]
    finally:
        release.set()
        cache.close(wait=True)


@pytest.mark.asyncio
async def test_reserve_cpu_lifetime_eviction_metrics_and_error_recovery(monkeypatch):
    """reserve_cpu stays held until publish, async evictions report metrics, and errors recover."""
    _install_torch(monkeypatch, "cuda")
    reserve_cpu, live, fail_next = _cpu_tracker()
    evict_metric, dev = [], _Dev("cuda", 0)
    collector = NS(observe_model_forward=_noop)
    collector.inc_cache_evictions = lambda **kw: evict_metric.append(kw)
    srv = NS(encoder_metrics_collector=collector)
    monkeypatch.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", srv)
    entered, release, k_old, k_new = threading.Event(), threading.Event(), _k(40), _k(41)
    cache = _Cache(max_bytes=8)
    cache.put(k_old, _Tensor([0], _Dev("cpu", None)))
    try:
        miss = _Tensor([5], dev, lambda *_: (entered.set(), release.wait(2.0)))
        enc, _ = await _run_miss([k_new], miss, budget=8, cache=cache, reserve_cpu=reserve_cpu)
        assert entered.wait(2.0) and live[0] == 8 and cache.contains(k_old)
        release.set()
        _wait_until(lambda: cache.contains(k_new) and cache.inflight_bytes == 0 and _gc_eq(live, 0))
        assert live[0] == 0 and cache.drain_evictions() == [k_old.hex()]
        await _run_miss([k_new], _Tensor([5], dev), budget=8, encoder=enc, gpu=False)
        assert evict_metric == [{"modality": "image", "count": 1}]
    finally:
        release.set()
        cache.close(wait=True)

    cache2 = _Cache(max_bytes=64)
    try:
        k_oom, k_rec, k_d2h, k_ok = _k(50), _k(51), _k(52), _k(53)
        fail_next[:] = [True, False, False, False]
        d2h = epd_encoder._prepare_d2h_copy_stream(NS(), dev)
        eligible = [
            (k_oom, _Tensor([1], dev), 8),
            (k_rec, _Tensor([2], dev, rec_err=True), 8),
            (k_d2h, _Tensor([3], dev, on_to=_boom), 8),
            (k_ok, _Tensor([4], dev), 8),
        ]
        assert cache2.offload_misses(eligible, *d2h, dev, reserve_cpu) is True
        _wait_until(
            lambda: cache2.contains(k_ok) and cache2._inflight_batches == 0 and _gc_eq(live, 0)
        )
        assert cache2.inflight_bytes == 0 and live[0] == 0
        assert not (cache2.contains(k_oom) or cache2.contains(k_rec) or cache2.contains(k_d2h))
    finally:
        cache2.close(wait=True)

    # Worker thread start failure rolls back cleanly and never runs job; retry succeeds.
    orig_thread = epd_encoder.threading.Thread
    monkeypatch.setattr(epd_encoder.threading, "Thread", lambda **_kw: NS(start=_boom))
    cache3, miss_sub = _Cache(64), _Tensor([6], dev)
    _, out = await _run_miss([_k(54)], miss_sub, budget=64, cache=cache3, reserve_cpu=reserve_cpu)
    gc.collect()
    assert out is miss_sub and cache3.inflight_bytes == 0 and cache3._inflight_batches == 0
    assert cache3._d2h_thread is None and live[0] == 0
    monkeypatch.setattr(epd_encoder.threading, "Thread", orig_thread)
    try:
        await _run_miss([_k(54)], miss_sub, budget=64, cache=cache3, reserve_cpu=reserve_cpu)
        _wait_until(lambda: cache3.contains(_k(54)) and _gc_eq(live, 0))
    finally:
        cache3.close(wait=True)


@pytest.mark.asyncio
async def test_close_on_budget_change_queued_cancel_and_serve_native_teardown(monkeypatch):
    """Budget change, close(wait=False) queued cancel, and serve_native teardown clean up."""
    _install_torch(monkeypatch, "cuda")
    reserve_cpu, live, _ = _cpu_tracker()
    entered, release, dev = threading.Event(), threading.Event(), _Dev("cuda", 0)
    k0, k1, k2 = _k(60), _k(61), _k(62)

    old_cache = _Cache(64)
    miss0 = _Tensor([1], dev, lambda *_: (entered.set(), release.wait(2.0)))
    enc, _ = await _run_miss([k0], miss0, budget=64, cache=old_cache, reserve_cpu=reserve_cpu)
    assert entered.wait(2.0)
    await _run_miss([k1], _Tensor([2], dev), budget=64, encoder=enc)
    assert live[0] == 16

    await _run_miss([k2], _Tensor([3], dev), budget=128, encoder=enc)
    new_cache = enc._smg_item_cache
    try:
        assert new_cache is not old_cache and old_cache._closed and old_cache.inflight_bytes == 0
        assert old_cache._d2h_thread is not None and old_cache._d2h_thread.daemon
        # Bounded close(wait=True, timeout=...) returns False while worker is stalled, then True.
        assert old_cache.close(wait=True, timeout=0.02) is False
        release.set()
        _wait_until(lambda: new_cache.contains(k2) and new_cache.inflight_bytes == 0)
        assert old_cache.close(wait=True, timeout=2.0) is True
        assert old_cache.close(wait=False) is True
        _wait_until(lambda: _gc_eq(live, 0))
        assert not (old_cache.contains(k0) or old_cache.contains(k1)) and live[0] == 0
    finally:
        release.set()
        old_cache.close(wait=True)
        new_cache.close(wait=True)

    closed = []

    async def _cancel():
        raise asyncio.CancelledError

    sock = NS(setsockopt=_noop, connect=_noop, recv_multipart=_cancel)
    sock.send_json = lambda _: asyncio.create_task(asyncio.sleep(0))
    sock.close = lambda: closed.append("sock")
    zma = NS(Context=lambda: NS(socket=lambda *_: sock, term=lambda: closed.append("ctx")))
    zmq_mod = NS(PULL=1, PUSH=2, LINGER=3, asyncio=zma)
    monkeypatch.setitem(sys.modules, "zmq", zmq_mod)
    monkeypatch.setitem(sys.modules, "zmq.asyncio", zma)
    enc_ns = NS(
        _smg_item_cache=NS(
            close=lambda *, wait=False, timeout=None: closed.append(
                ("cache", wait, timeout is not None)
            )
        )
    )
    enc_ns._smg_mooncake_staging_pool = NS(close=lambda: closed.append("pool"))
    cfg = dict(native_commands="c", native_events="e", max_control_bytes=9, max_artifact_bytes=9)
    with pytest.raises(asyncio.CancelledError):
        await epd_encoder.serve_native(cfg, NS(scheduler=NS(), encoder=enc_ns))
    assert closed == [("cache", True, True), "pool", "sock", "sock", "ctx"]


@pytest.mark.asyncio
async def test_pinned_bounce_chunked_copy_fallback_and_close_release(monkeypatch):
    """Chunked pinned bounce copies bit-exact, reuses buffer, falls back, and frees on close."""
    monkeypatch.setattr(epd_encoder, "_D2H_BOUNCE_BYTES", 8)
    ops, allocs, fail_pin, fail_sync, fail_copy, syncs = [], [0], [False], [False], [False], [0]
    reserve_cpu, live, fail_res = _cpu_tracker()

    def _on_copy(src, nb):
        if fail_copy[0] and src.device.type != "cpu":
            _boom()
        ops.append(("d2h" if src.device.type != "cpu" else "h2h", src.nbytes, nb))

    def _sync():
        if fail_sync[0]:
            _boom()
        syncs[0] += 1
        ops.append(("sync", syncs[0]))

    def _empty(shape, dtype=None, device=None, pin_memory=False):
        n = shape if isinstance(shape, int) else shape[0]
        if pin_memory:
            allocs[0] += 1
        if pin_memory and fail_pin[0]:
            _boom()
        return _Tensor(bytearray(n), _Dev("cpu", None), pinned=pin_memory, on_copy=_on_copy)

    _install_torch(monkeypatch, "cuda", sync_cb=_sync)
    ft, dev = sys.modules["torch"], _Dev("cuda", 0)
    ft.uint8, ft.empty = "uint8", _empty
    d2h = epd_encoder._prepare_d2h_copy_stream(NS(), dev)

    c1, c2, c3, c4 = caches = [_Cache(128), _Cache(128), _Cache(128), _Cache(128)]
    try:
        # 1. Multi-chunk copy charges bounce via reserve_cpu, reuses bounce, frees on close().
        raw1, raw2 = bytearray(range(1, 21)), bytearray(range(30, 42))
        assert c1.offload_misses([(_k(70), _Tensor(raw1, dev), 20)], *d2h, dev, reserve_cpu)
        _wait_until(lambda: c1.contains(_k(70)) and c1.inflight_bytes == 0 and _gc_eq(live, 8))
        exp = []
        for i, n in enumerate((8, 8, 4), 1):
            exp += [("d2h", n, True), ("sync", i), ("h2h", n, False)]
        assert c1.get(_k(70)).rows == raw1 and allocs[0] == 1 and ops == exp
        assert c1.offload_misses([(_k(71), _Tensor(raw2, dev), 12)], *d2h, dev, reserve_cpu)
        _wait_until(lambda: c1.contains(_k(71)) and c1.inflight_bytes == 0 and _gc_eq(live, 8))
        assert c1.get(_k(71)).rows == raw2 and allocs[0] == 1 and c1._d2h_bounce is not None
        c1.close(wait=True)
        gc.collect()
        assert c1._d2h_bounce is None and live[0] == 0

        # 2. Bounce reserve_cpu MemoryError falls back transiently; pin_memory failure disables permanently.
        fail_res[:] = [False, True]
        to_calls = []
        src_oom = _Tensor(bytearray(b"wxyz"), dev, lambda *a: to_calls.append(a))
        assert c2.offload_misses([(_k(72), src_oom, 4)], *d2h, dev, reserve_cpu)
        _wait_until(lambda: c2.contains(_k(72)) and _gc_eq(live, 0))
        assert not c2._d2h_bounce_failed and len(to_calls) == 1
        fail_pin[0], allocs[0] = True, 0
        for k, b in ((_k(73), bytearray(b"abcd")), (_k(74), bytearray(b"efgh"))):
            src = _Tensor(b, dev, lambda *a: to_calls.append(a))
            assert c2.offload_misses([(k, src, 4)], *d2h, dev, reserve_cpu)
            _wait_until(lambda kk=k: c2.contains(kk) and _gc_eq(live, 0))
        assert (
            allocs[0] == 1
            and c2._d2h_bounce_failed
            and c2._d2h_bounce is None
            and len(to_calls) == 3
        )

        # 3. Mid-DMA copy launch OR synchronize failure quarantines (bounce, bounce_mem, src).
        fail_pin[0], fail_sync[0], pinned_refs = False, True, []
        monkeypatch.setattr(epd_encoder, "_pin_unconfirmed_copy_refs", pinned_refs.append)
        assert c3.offload_misses([(_k(75), _Tensor(bytearray(8), dev), 8)], *d2h, dev, reserve_cpu)
        _wait_until(lambda: c3._inflight_batches == 0)
        assert (
            c3._d2h_bounce is None
            and c3._d2h_bounce_failed
            and c3._d2h_quarantined
            and len(pinned_refs) == 1
            and live[0] == 8
        )
        assert (
            c3.offload_misses([(_k(77), _Tensor(bytearray(8), dev), 8)], *d2h, dev, None) is False
        )
        fail_copy[0] = True
        assert c4.offload_misses([(_k(76), _Tensor(bytearray(8), dev), 8)], *d2h, dev, reserve_cpu)
        _wait_until(lambda: c4._inflight_batches == 0)
        assert (
            c4._d2h_bounce is None
            and c4._d2h_bounce_failed
            and c4._d2h_quarantined
            and len(pinned_refs) == 2
            and live[0] == 16
        )
        pinned_refs.clear()
    finally:
        for c in caches:
            c.close(wait=True)


@pytest.mark.asyncio
async def test_storage_compaction_and_unreserved_hit_eviction_protection(monkeypatch):
    """Disproportionate split slices compact before fence; unreserved hits stay protected during assembly."""
    mod = _install_torch(monkeypatch, "cuda")
    dev = _Dev("cuda", 0)
    clones = []
    shared_st = NS(nbytes=lambda: 4096, data_ptr=lambda: 0xBEEF)
    small = _Tensor([1], dev)
    small.untyped_storage = lambda: shared_st
    small.detach = lambda: small

    def _clone():
        clones.append(True)
        out = _Tensor([1], dev)
        out.untyped_storage = lambda: NS(nbytes=lambda: 8, data_ptr=lambda: 0xCAFE)
        return out

    small.clone = _clone
    d2h = epd_encoder._prepare_d2h_copy_stream(NS(), dev)
    cache = _Cache(16)
    try:
        assert cache.offload_misses([(_k(80), small, 8)], *d2h, dev, None)
        _wait_until(lambda: cache.contains(_k(80)) and cache.inflight_bytes == 0)
        assert clones == [True] and len(mod.events[0].recorded) == 2
    finally:
        cache.close(wait=True)

    # NativeEncoder._finish awaits in-flight keys within deadline and never advertises unready keys.
    k_a, k_b = _k(84), _k(87)
    b_enter, b_rel = threading.Event(), threading.Event()
    cache_rcpt = _Cache(32)
    try:
        batch = [
            (k_a, _Tensor([1], dev), 8),
            (k_b, _Tensor([2], dev, lambda *_: (b_enter.set(), b_rel.wait(2.0))), 8),
        ]
        assert cache_rcpt.offload_misses(batch, *d2h, dev, None)
        assert b_enter.wait(2.0)

        async def _fake_release(_enc, _rid, *, after_abandon=None):
            return [k_a.hex(), k_b.hex()]

        for mod_name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.disaggregation",
            "sglang.srt.disaggregation.encoder",
        ):
            monkeypatch.setitem(sys.modules, mod_name, NS())
        monkeypatch.setitem(
            sys.modules, "sglang.srt.disaggregation.encoder.server", NS(meta_registry=NS())
        )
        monkeypatch.setattr(epd_encoder, "_release_rank0_request", _fake_release)
        enc_obj = NS(_smg_item_cache=cache_rcpt)
        owner = epd_encoder.NativeEncoder({}, NS(encoder=enc_obj, scheduler=NS()))
        # While k_b stays blocked with <250ms deadline headroom, _finish skips wait immediately.
        e1 = NS(
            rid="r1",
            active=0,
            shm_name=None,
            sends={},
            staging_memory=None,
            closing=NS(cancel=_noop),
            deadline=time.monotonic() + 0.09,
        )
        owner.entries["r1"] = e1
        t0 = time.monotonic()
        rcpt1 = await owner._finish(e1, None)
        assert (time.monotonic() - t0) < 0.05
        assert rcpt1["released"] is True and rcpt1["cache_resident"] == [k_a.hex(), None]
        # When k_b completes within deadline, _finish waits and advertises both keys.
        e2 = NS(
            rid="r2",
            active=0,
            shm_name=None,
            sends={},
            staging_memory=None,
            closing=NS(cancel=_noop),
            deadline=time.monotonic() + 2.0,
        )
        owner.entries["r2"] = e2
        t_fin = asyncio.create_task(owner._finish(e2, None))
        await asyncio.sleep(0.02)
        b_rel.set()
        rcpt2 = await t_fin
        assert rcpt2["released"] is True and rcpt2["cache_resident"] == [k_a.hex(), k_b.hex()]
        assert cache_rcpt.drain_evictions() == []
    finally:
        b_rel.set()
        cache_rcpt.close(wait=True)

    # Admission MemoryError rolls back partial _inflight mutations without stranding capacity.
    class _OomDict(dict):
        def __setitem__(self, k, v):
            if len(self) >= 1:
                raise MemoryError("oom during admission")
            super().__setitem__(k, v)

    cache_oom = _Cache(32)
    cache_oom._inflight = _OomDict()
    try:
        items = [(_k(85), _Tensor([1], dev), 8), (_k(86), _Tensor([2], dev), 8)]
        assert cache_oom.offload_misses(items, *d2h, dev, None) is False
        assert cache_oom.inflight_bytes == 0 and cache_oom._inflight_batches == 0
        assert not cache_oom._inflight
    finally:
        cache_oom.close(wait=True)

    # Unreserved hit protection: background publish cannot evict active hit during MemoryError fallback.
    reserve_cpu, _, fail_res = _cpu_tracker()
    cache2 = _Cache(8)
    k_hit, k_bg, k_miss = _k(81), _k(82), _k(83)
    cache2.put(k_hit, _Tensor([1], _Dev("cpu", None)))
    bg_entered, bg_release = threading.Event(), threading.Event()
    asm_entered, asm_release = asyncio.Event(), asyncio.Event()
    orig_asm = epd_encoder._assemble_embedding_slices

    async def _gated_asm(*a, **kw):
        asm_entered.set()
        await asm_release.wait()
        return await orig_asm(*a, **kw)

    monkeypatch.setattr(epd_encoder, "_assemble_embedding_slices", _gated_asm)
    try:
        bg_src = _Tensor([9], dev, lambda *_: (bg_entered.set(), bg_release.wait(2.0)))
        assert cache2.offload_misses([(k_bg, bg_src, 8)], *d2h, dev, None)
        assert bg_entered.wait(2.0)
        fail_res[:] = [True]  # reserve_cpu(hit_bytes) fails -> hits stay pinned through assembly.
        task = asyncio.create_task(
            _run_miss(
                [k_hit, k_miss],
                _Tensor([2], dev),
                budget=8,
                cache=cache2,
                reserve_cpu=reserve_cpu,
                gpu=False,
            )
        )
        await asyncio.wait_for(asm_entered.wait(), timeout=2.0)
        bg_release.set()
        _wait_until(lambda: cache2._inflight_batches == 0)
        assert cache2.contains(k_hit) and not cache2.contains(k_bg) and cache2.current_bytes == 8
        asm_release.set()
        await task
        # After assembly finishes, pin is released so new puts can evict k_hit normally.
        assert cache2.put(k_bg, _Tensor([9], _Dev("cpu", None))) == 1 and cache2.contains(k_bg)
    finally:
        bg_release.set()
        asm_release.set()
        cache2.close(wait=True)


@pytest.mark.asyncio
async def test_shared_storage_unverified_worker_identity_and_native_hit_pins(monkeypatch):
    """Shared storage stays charged until last view finishes; worker/eviction/native pins stay exact."""
    _install_torch(monkeypatch, "cuda")
    dev = _Dev("cuda", 0)
    d2h = epd_encoder._prepare_d2h_copy_stream(NS(), dev)

    # 1. Shared 128B storage (120B + 8B): after 120B finishes, blocked 8B still charges 128B.
    enter8, rel8 = threading.Event(), threading.Event()
    c_sh = _Cache(128)
    try:
        big = _Tensor(bytearray(120), dev, st_nbytes=128, st_ptr=0x1111)
        tiny = _Tensor(
            bytearray(8),
            dev,
            on_to=lambda *_: (enter8.set(), rel8.wait(2.0)),
            st_nbytes=128,
            st_ptr=0x1111,
        )
        assert c_sh.offload_misses([(_k(90), big, 120), (_k(91), tiny, 8)], *d2h, dev, None)
        assert enter8.wait(2.0)
        _wait_until(lambda: c_sh.contains(_k(90)))
        assert c_sh.inflight_bytes == 128
        assert (
            c_sh.offload_misses([(_k(92), _Tensor(bytearray(120), dev), 120)], *d2h, dev, None)
            is False
        )
        rel8.set()
        _wait_until(lambda: c_sh.contains(_k(91)) and c_sh.inflight_bytes == 0)
    finally:
        rel8.set()
        c_sh.close(wait=True)

    # 2. Rejected 96B sibling (record_stream fails) leaves surviving 32B view charged for full 128B.
    enter32, rel32 = threading.Event(), threading.Event()
    c_sib = _Cache(128)
    try:
        s32 = _Tensor(
            bytearray(32),
            dev,
            on_to=lambda *_: (enter32.set(), rel32.wait(2.0)),
            st_nbytes=128,
            st_ptr=0x2222,
        )
        s96 = _Tensor(bytearray(96), dev, rec_err=True, st_nbytes=128, st_ptr=0x2222)
        assert c_sib.offload_misses([(_k(93), s32, 32), (_k(94), s96, 96)], *d2h, dev, None)
        assert enter32.wait(2.0) and c_sib.inflight_bytes == 128
        assert (
            c_sib.offload_misses([(_k(95), _Tensor(bytearray(96), dev), 96)], *d2h, dev, None)
            is False
        )
        rel32.set()
        _wait_until(lambda: c_sib.contains(_k(93)) and c_sib.inflight_bytes == 0)
    finally:
        rel32.set()
        c_sib.close(wait=True)

    # 3. Unverified storage compacts via clone(), or skips cleanly if clone() is unavailable.
    c_unv = _Cache(64)
    try:
        cloned = []
        t_unv = _Tensor([1], dev, with_storage=False)
        orig_clone = t_unv.clone

        def _track_clone():
            cloned.append(True)
            return orig_clone()

        t_unv.detach = lambda: NS(clone=_track_clone, record_stream=_noop, to=t_unv.to)
        assert c_unv.offload_misses([(_k(96), t_unv, 8)], *d2h, dev, None)
        _wait_until(
            lambda: (
                c_unv.contains(_k(96))
                and c_unv.inflight_bytes == 0
                and c_unv._inflight_batches == 0
            )
        )
        assert cloned == [True]

        t_noclone = _Tensor([1], dev, with_storage=False)
        t_noclone.detach = lambda: NS(record_stream=_noop)
        assert c_unv.offload_misses([(_k(97), t_noclone, 8)], *d2h, dev, None) is False
        assert c_unv.inflight_bytes == 0 and c_unv._inflight_batches == 0
    finally:
        c_unv.close(wait=True)

    # 4. Orphan worker after Thread.start() MemoryError exits immediately without touching queue.
    orig_thread = epd_encoder.threading.Thread
    started_orphans = []

    class _FailAfterStartThread(orig_thread):
        def start(self):
            super().start()
            started_orphans.append(self)
            raise MemoryError("simulated start wait oom")

    c_th = _Cache(64)
    try:
        monkeypatch.setattr(epd_encoder.threading, "Thread", _FailAfterStartThread)
        assert c_th.offload_misses([(_k(98), _Tensor([1], dev), 8)], *d2h, dev, None) is False
        assert len(started_orphans) == 1
        started_orphans[0].join(timeout=2.0)
        assert not started_orphans[0].is_alive() and c_th._d2h_thread is None
        monkeypatch.setattr(epd_encoder.threading, "Thread", orig_thread)
        assert c_th.offload_misses([(_k(98), _Tensor([1], dev), 8)], *d2h, dev, None) is True
        _wait_until(lambda: c_th.contains(_k(98)) and c_th.inflight_bytes == 0)
    finally:
        monkeypatch.setattr(epd_encoder.threading, "Thread", orig_thread)
        c_th.close(wait=True)

    # 5. Exception escaping a queued job does not kill the worker; subsequent jobs still run.
    c_iso = _Cache(64)
    try:
        ran = threading.Event()
        with c_iso._d2h_cond:
            t = orig_thread(target=c_iso._d2h_worker_loop, name="smg-epd-d2h", daemon=True)
            c_iso._d2h_thread = t
            t.start()
            c_iso._d2h_queue.append(lambda: (_ for _ in ()).throw(MemoryError("job oom")))
            c_iso._d2h_queue.append(ran.set)
            c_iso._d2h_cond.notify()
        assert ran.wait(2.0)
    finally:
        c_iso.close(wait=True)

    # 6. Eviction planner retains planned sizes and never leaves an empty cache charged at capacity.
    c_ev = _Cache(8)
    calls = [0]
    flaky = _Tensor([1], _Dev("cpu", None))

    def _flaky_numel():
        calls[0] += 1
        if calls[0] > 2:
            raise RuntimeError("second numel read must not happen during eviction")
        return 4

    flaky.numel = _flaky_numel
    assert c_ev.put(_k(99), flaky) == 0 and c_ev.current_bytes == 8
    assert c_ev.put(_k(100), _Tensor([2], _Dev("cpu", None))) == 1
    assert c_ev.current_bytes == 8 and c_ev.contains(_k(100))

    # 7. Native ID-only cache_hit pins through _reserve_cpu_staging and unpins/drops refs on OOM.
    reserve_cpu, live, fail_res = _cpu_tracker()
    c_nat = _Cache(8)
    k_hit = _k(101)
    c_nat.put(k_hit, _Tensor([7], _Dev("cpu", None)))
    enc_nat = NS(
        _smg_item_cache=c_nat,
        _smg_item_cache_budget_bytes=8,
        _smg_tp_size=1,
        transfer_backend="mooncake",
    )
    owner_nat = epd_encoder.NativeEncoder(
        {}, NS(encoder=enc_nat, scheduler=NS()), reserve_cpu=reserve_cpu
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.disaggregation.encoder.runtime", NS(execute_encode_pipeline=_noop)
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers.req_types", NS(Modality=NS(from_str=lambda s: s))
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        NS(meta_registry=NS(publish=lambda *_a, **_kw: asyncio.sleep(0))),
    )

    async def _rel_none(_e, _r, *, after_abandon=None):
        return None

    monkeypatch.setattr(epd_encoder, "_release_rank0_request", _rel_none)
    # Fail _reserve_cpu_staging with MemoryError -> pin must be released so eviction works.
    fail_res[:] = [True]
    cmd = {
        "rid": "r-nat-oom",
        "remaining_ms": 5000,
        "item_count": 1,
        "embedding_tokens": 1,
        "prefill_host": "p0",
        "artifact_v2": {"kind": "cache_hit", "item_keys": [k_hit.hex()]},
    }
    rcpt = await owner_nat.execute(cmd, None)
    assert rcpt["released"] is True and rcpt.get("resource_exhausted") is True
    assert not c_nat._pinned_keys and live[0] == 0
    assert c_nat.put(_k(102), _Tensor([8], _Dev("cpu", None))) == 1

    # 7b. Successful execute drops pinned hit tensor refs before _finish waits on in-flight misses.
    hit_t = _Tensor([9], _Dev("cpu", None))
    hit_ref = weakref.ref(hit_t)
    c_nat.put(_k(106), hit_t)
    del hit_t
    seen_dead_in_wait = []
    orig_wait = c_nat.wait_inflight

    async def _check_wait(keys, timeout=None):
        c_nat.put(_k(107), _Tensor([1], _Dev("cpu", None)))
        gc.collect()
        seen_dead_in_wait.append(hit_ref() is None)
        return await orig_wait(keys, timeout=timeout)

    monkeypatch.setattr(c_nat, "wait_inflight", _check_wait)

    async def _fake_exec_ok(_enc, _sub, _nat, **_kw):
        owner_nat.entries["r-nat-ok"].delivered.set()

    async def _rel_k(_e, _r, *, after_abandon=None):
        return [_k(106).hex()]

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.runtime",
        NS(execute_encode_pipeline=_fake_exec_ok),
    )
    monkeypatch.setattr(epd_encoder, "_release_rank0_request", _rel_k)
    cmd_ok = {
        "rid": "r-nat-ok",
        "remaining_ms": 5000,
        "item_count": 1,
        "embedding_tokens": 1,
        "prefill_host": "p0",
        "artifact_v2": {"kind": "cache_hit", "item_keys": [_k(106).hex()]},
    }
    rcpt_ok = await owner_nat.execute(cmd_ok, None)
    assert rcpt_ok["released"] is True and seen_dead_in_wait == [True] and live[0] == 0
    assert "cache_resident" not in rcpt_ok and _k(106).hex() in rcpt_ok.get("cache_evicted", [])

    # 8. Pin-allocation MemoryError before registration returns explicit released resource_exhausted.
    class _OomPinDict(dict):
        def __setitem__(self, k, v):
            raise MemoryError("pin dict oom")

    c_nat._pinned_keys = _OomPinDict()
    cmd_pin_oom = {
        "rid": "r-pin-oom",
        "remaining_ms": 5000,
        "item_count": 1,
        "embedding_tokens": 1,
        "prefill_host": "p0",
        "artifact_v2": {"kind": "cache_hit", "item_keys": [_k(107).hex()]},
    }
    rcpt_oom = await owner_nat.execute(cmd_pin_oom, None)
    assert rcpt_oom["released"] is True and rcpt_oom.get("resource_exhausted") is True
    assert "r-pin-oom" not in owner_nat.entries and "r-pin-oom" in owner_nat.abandoned
    c_nat.close(wait=True)

    # 9. Atomic snapshot_feedback detaches empty list; failed insert keeps evictions & stops batch.
    c_snap = _Cache(8)
    k_s1, k_s2 = _k(103), _k(104)
    c_snap.put(k_s1, _Tensor([1], _Dev("cpu", None)))
    ev0, res0 = c_snap.snapshot_feedback([k_s1])
    assert ev0 == [] and res0 == [True] and ev0 is not c_snap._pending_evictions
    c_snap.put(k_s2, _Tensor([2], _Dev("cpu", None)))
    assert ev0 == []
    ev, res = c_snap.snapshot_feedback([k_s1, k_s2])
    assert ev == [k_s1.hex()] and res == [False, True]
    assert not (set(ev) & {k.hex() for k, ok in zip((k_s1, k_s2), res) if ok})

    class _FailInsertOD(epd_encoder.OrderedDict):
        def __setitem__(self, k, v):
            if k == _k(105):
                raise MemoryError("insert oom")
            super().__setitem__(k, v)

    c_snap._entries = _FailInsertOD(c_snap._entries)
    with pytest.raises(MemoryError):
        c_snap.put(_k(105), _Tensor([3], _Dev("cpu", None)))
    assert c_snap.drain_evictions() == [k_s2.hex()] and c_snap.current_bytes == 0

    c_snap.max_bytes = 16
    c_snap.put(_k(109), _Tensor([5], _Dev("cpu", None)))
    w_enter, w_rel = threading.Event(), threading.Event()
    res_snap, live_snap, _ = _cpu_tracker()
    orig_warn = epd_encoder.logger.warning
    seen_reserved_on_warn = []
    monkeypatch.setattr(
        epd_encoder.logger,
        "warning",
        lambda *a, **kw: (seen_reserved_on_warn.append(live_snap[0]), orig_warn(*a, **kw)),
    )
    try:
        assert c_snap.offload_misses(
            [
                (_k(105), _Tensor([3], dev, lambda *_: (w_enter.set(), w_rel.wait(2.0))), 8),
                (_k(108), _Tensor([4], dev), 8),
            ],
            *d2h,
            dev,
            res_snap,
        )
        assert w_enter.wait(2.0)
        waiter = asyncio.create_task(c_snap.wait_inflight([_k(105)]))
        reg_deadline = time.monotonic() + 1.0
        while _k(105) not in c_snap._inflight_waiters:
            assert not waiter.done(), "wait_inflight returned before registering a waiter"
            assert time.monotonic() < reg_deadline, "timed out waiting for waiter registration"
            await asyncio.sleep(0.005)
        w_rel.set()
        await asyncio.wait_for(waiter, timeout=2.0)
        _wait_until(lambda: c_snap._inflight_batches == 0 and _gc_eq(live_snap, 0))
        assert c_snap.inflight_bytes == 0 and not c_snap._inflight_waiters
        assert c_snap.contains(_k(109)) and not c_snap.contains(_k(108))
        assert seen_reserved_on_warn and seen_reserved_on_warn[-1] == 16
    finally:
        w_rel.set()
        c_snap.close(wait=True)
