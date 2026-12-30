"""Unit tests for TP=1 ephemeral GPU video embedding reuse and intra-request dedup."""

import asyncio
import logging
import struct
import sys
import weakref
from collections import namedtuple
from contextlib import nullcontext
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
from smg_grpc_servicer.sglang import epd_encoder as enc_mod
from smg_grpc_servicer.sglang import epd_plugin as plugin_mod
from smg_grpc_servicer.sglang import epd_video_inflight as video_mod

_Dev = namedtuple("_Dev", ("type", "index"), defaults=(0,))
_CPU, _CUDA0, _VID, _G = _Dev("cpu", None), _Dev("cuda", 0), NS(name="VIDEO"), 1 << 30


class _T:
    is_contiguous = staticmethod(lambda: True)

    def __init__(self, data, dtype="float32", dev=_CPU, shape=None, **meta):
        self._d, self.dtype, self.device, self._meta = data, dtype, dev, meta
        r0 = data[0] if data else None
        self.shape = shape or ((len(data), len(r0)) if isinstance(r0, list) else (len(data),))
        self.is_cuda, self.ndim = dev.type == "cuda", len(self.shape)

    @property
    def nbytes(self):
        if (nb := self._meta.get("nb")) is not None:
            return nb
        w = 8 if self.dtype == "int64" else (1 if self.dtype == "uint8" else 4)
        return len(self._d) * (self.shape[1] if len(self.shape) > 1 else 1) * w

    def __len__(self):
        return len(self._d)

    def __bool__(self):
        numel = len(self._d) * (self.shape[1] if len(self.shape) > 1 else 1)
        if numel != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return bool(self._d[0][0] if isinstance(self._d[0], list) else self._d[0])

    def numpy(self):
        return bytes(self._d)

    def tolist(self):
        return [list(r) if isinstance(r, list) else r for r in self._d]

    def detach(self):
        return _T(self._d, self.dtype, self.device, self.shape, **self._meta)

    contiguous = detach

    def untyped_storage(self):
        return NS(nbytes=lambda: self._meta.get("snb") or self.nbytes)

    def clone(self):
        if (err := self._meta.get("err")) is not None:
            raise err
        if (cb := self._meta.get("on_clone")) is not None:
            cb(self)
        return _T(self.tolist(), self.dtype, self.device, self.shape, nb=self._meta.get("nb"))

    def reshape(self, *s):
        d = s[0] if len(s) == 1 and isinstance(s[0], (list, tuple)) else s
        return _T(self._d, self.dtype, self.device, tuple(d))

    def view(self, dtype):
        if dtype != "uint8" or self.dtype != "float32":
            return self
        return _T(list(struct.pack(f"<{len(self._d)}f", *self._d)), "uint8", self.device)

    def __getitem__(self, idx):
        sub, nb = self._d[idx], self._meta.get("nb")
        snb = (nb * len(sub) // len(self._d)) if (nb is not None and self._d) else None
        meta = {**self._meta, "nb": snb, "snb": self._meta.get("snb") or nb}
        return _T(sub, self.dtype, self.device, (len(sub), *self.shape[1:]), **meta)


def _gt(rows, **kw):
    return _T(rows, dev=_CUDA0, **kw)


def _fake_torch(mp, *, mem=(120 * _G, 141 * _G)):
    st = {"info": mem, "reserved": 0, "allocated": 0, "sync_err": None, "on_cat": None}
    m = ModuleType("torch")
    m.Tensor, m.device = _T, lambda d, i=None: d if isinstance(d, _Dev) else _Dev(d, i)
    for dt in ("float32", "float16", "bfloat16", "int64", "uint8"):
        setattr(m, dt, dt)
    m.no_grad = m.inference_mode = nullcontext
    m.tensor = lambda d, dtype="float32", device=None: _T(d, dtype, device or _CPU)

    def _cat(seq, dim=0):
        out = _T([r for t in seq for r in t._d], seq[0].dtype, seq[0].device)
        if st["on_cat"]:
            st["on_cat"](seq, out)
        return out

    def _sync(i=None):
        if st["sync_err"] is not None:
            raise st["sync_err"]

    def _mgi(i=None):
        if isinstance(v := st["info"], BaseException):
            raise v
        return v(i) if callable(v) else v

    cuda = NS(current_device=lambda: 0, current_stream=lambda d=None: None, synchronize=_sync)
    cuda.Event = lambda: NS(record=lambda s=None: None, synchronize=_sync)
    cuda.memory_reserved, cuda.mem_get_info = (lambda i=None: st["reserved"]), _mgi
    cuda.memory_allocated = lambda i=None: st["allocated"]
    m.frombuffer = lambda b, dtype="float32", count=-1, offset=0: _T([1.0] * max(1, count), dtype)
    m.cat, m.cuda = _cat, cuda
    m.split = lambda t, sz, dim=0: tuple(t[sum(sz[:i]) : sum(sz[: i + 1])] for i in range(len(sz)))
    m.get_device_module = lambda k: cuda if k == "cuda" else None
    mp.setitem(sys.modules, "torch", m)
    pkgs = (
        "sglang sglang.srt sglang.srt.managers sglang.srt.managers.schedule_batch "
        "sglang.srt.disaggregation sglang.srt.disaggregation.encoder "
        "sglang.srt.disaggregation.encoder.server sglang.srt.disaggregation.encoder.runtime "
        "sglang.srt.disaggregation.encoder.preprocessor"
    ).split()
    extras = {
        pkgs[3]: {"Modality": NS(IMAGE=NS(name="IMAGE"), VIDEO=_VID)},
        pkgs[6]: {"meta_registry": NS(publish=lambda *a, **kw: asyncio.sleep(0))},
        pkgs[8]: {"EncoderPreprocessResult": NS},
    }
    for name in pkgs:
        mod = ModuleType(name)
        mod.__path__ = []
        mod.__dict__.update(extras.get(name, {}))
        mp.setitem(sys.modules, name, mod)
    return st


def _enc(tp=1, dev=_CUDA0, store=None, backend="mooncake", prefix=False, cache=None):
    e = NS(rank=0, gpu_id=0, device=dev, _smg_tp_size=tp, transfer_backend=backend)
    e._smg_ephemeral_video_store, e._smg_item_cache = store, cache
    e.server_args = NS(enable_prefix_mm_cache=prefix)
    e._build_model_mm_items = lambda f, pp, idx, m: [
        NS(
            indices=list(idx),
            video_timestamps=pp.mm_inputs.get("video_timestamps"),
            packed=_gt([[0.0]], nb=_G),
        )
    ]
    e.abandon_request = e.release_request = lambda r: asyncio.sleep(0)
    e.clear_abandoned_request = lambda r: None
    return e


def _vctx(counts, keys, fn, mm=None, rid="r0", ipr=None, pp=None):
    if pp is None:
        g = _T([[c, 1, 1] for c in counts], "int64")
        mm = mm or {"pixel_values_videos": _T([[0.0, 0.0]] * sum(counts)), "video_grid_thw": g}
        pp = NS(mm_inputs=mm, grid_thw=g, token_counts=list(counts), _smg_item_keys=list(keys))
    c = NS(modality=_VID, num_items=len(counts), is_health_check=False, req_id=rid)
    c.items_per_req, c.mm_feature = ([len(counts)] if ipr is None else ipr), NS()
    c.preprocess_result, c.get_feature_fn = pp, fn
    return c


def _art(h, vts=None, spg=None):
    b = {"pixel_dtype": "float32", "pixel_shape": [2, 2], "pixel_offset": 0, "pixel_nbytes": 16}
    b.update(grid_thw=[[2, 1, 1]], placeholder_lengths=[2], item_hashes=[h])
    if vts is not None:
        b["video_timestamps"] = vts
    if spg is not None:
        b["second_per_grid_ts"], b["second_per_grid_shape"] = spg, [len(spg)]
    return {"kind": "compact", "batches": [b]}, b"\x00" * 16


async def _forbid(*a, **kw):
    raise AssertionError("unexpected original fallback")


def _fwd(orig=_forbid, gpu=True):
    return lambda e, c: enc_mod.cached_compute_direct_embedding(orig, e, c, keep_on_gpu=gpu)


def _go(enc, ctx, *, orig=_forbid, gpu=True, scoped=False):
    fn = _fwd(orig, gpu)
    return asyncio.run(plugin_mod.await_encoder_forward(fn, enc, ctx) if scoped else fn(enc, ctx))


def _put(store, key, t, *, rids=(), cap=_G):
    rid = store.reserve_if_awaited(key, t.nbytes, rids=rids, max_store=cap)
    return rid is not None and store.commit_reservation(rid, t, rids=rids, max_store=cap)


def _bridge(ns: bytes):
    base = NS(supports_modality=lambda m: True, process_batch_mm_items=lambda *a, **kw: None)
    base.get_num_patches = lambda g, m: int(g[0]) * int(g[1]) * int(g[2])
    base.preproc_executor = NS(submit=lambda fn, *a: fn(*a))
    return enc_mod.RustPreprocessorBridge(base, 1 << 20, stable_identity_ns=ns)


@pytest.mark.asyncio
async def test_overlapping_single_video_burst_and_lifecycle(monkeypatch):
    """c=4 burst via await_encoder_forward -> 1 ViT + 4 clones + len==0 at ITEM_CACHE_MB=0,
    plus uncontended c=1, cancel before forward, ZMQ skip, and close()."""
    _fake_torch(monkeypatch)
    monkeypatch.setenv(enc_mod.ITEM_CACHE_MB_ENV, "0")
    store, br = video_mod._EphemeralVideoEmbeddingStore(), _bridge(b"video-ns")
    enc = _enc(store=store, cache=NS(max_bytes=0, snapshot_feedback=lambda k: ([], None)))
    enc.preprocessor = br
    vit, outs, lock, gate, st = [], {}, asyncio.Lock(), asyncio.Event(), {"n": 0, "t": 1}

    def _feat(mm):
        assert len(mm) == 1
        vit.append(mm[0].indices)
        return _gt([[10.0, 11.0], [12.0, 13.0]], nb=128 << 20)

    async def _pipe(e, sub, native, **kw):
        st["n"] += 1
        if st["n"] >= st["t"]:
            gate.set()
        if native["req_id"] == "cw":
            raise asyncio.CancelledError
        await gate.wait()
        async with lock:
            pp, ipr = br._materialize_batch([native], _VID)
            rid = native["req_id"]
            ctx = _vctx(pp.token_counts, pp._smg_item_keys, _feat, rid=rid, ipr=ipr, pp=pp)
            outs[rid] = await plugin_mod.await_encoder_forward(_fwd(), e, ctx)

    rt = sys.modules["sglang.srt.disaggregation.encoder.runtime"]
    rt.execute_encode_pipeline = _pipe
    owner = enc_mod.NativeEncoder({"max_images": 16}, NS(encoder=enc, scheduler=NS()))
    art, raw = _art("a" * 64, vts=[[0.5, 1.5]])
    cmd = {"modality": "video", "embedding_tokens": 2, "item_count": 1, "num_parts": 1}
    cmd.update(part_idx=0, remaining_ms=5000, prefill_host="127.0.0.1")
    cmd["artifact_v2"] = {**art, "inline_pixels": raw}

    async def _run(rids, ok=None):
        ok = rids if ok is None else ok
        st["n"], st["t"] = 0, len(rids)
        gate.clear()
        outs.clear()
        tasks = {r: asyncio.create_task(owner.execute({**cmd, "rid": r}, raw)) for r in rids}
        try:
            dl = asyncio.get_running_loop().time() + 5.0
            while len(outs) < len(ok):
                for r in ok:
                    if tasks[r].done():
                        raise AssertionError(f"request {r} exited early: {tasks[r].result()!r}")
                assert asyncio.get_running_loop().time() <= dl
                await asyncio.sleep(0.005)
            assert (
                not store and store.total_bytes == 0 and not store._reserved and not store._interest
            )
            for r in ok:
                owner.entries[r].delivered.set()
            return [await tasks[r] for r in rids]
        finally:
            for r in ok:
                if (ent := owner.entries.get(r)) is not None:
                    ent.delivered.set()
            for t in tasks.values():
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)

    res4 = await _run([f"b-{i}" for i in range(4)])
    assert all(r["released"] and r.get("error") is None for r in res4)
    assert vit == [[0]] and len({id(outs[f"b-{i}"]) for i in range(4)}) == 4
    assert all(outs[f"b-{i}"]._d == [[10.0, 11.0], [12.0, 13.0]] for i in range(4))

    vit.clear()
    assert (await _run(["s-0"]))[0].get("error") is None
    ref = weakref.ref(outs.pop("s-0"))
    assert ref() is None and vit == [[0]]

    r_cp, r_cw = await _run(["cp", "cw"], ok=["cp"])
    assert r_cp.get("error") is None and r_cw["error"] is not None

    enc.transfer_backend, zseen = "zmq_to_scheduler", []
    rt.execute_encode_pipeline = lambda e, s, n, **kw: asyncio.sleep(
        0, result=zseen.append(bool(store._interest))
    )
    assert (await owner.execute({**cmd, "rid": "z0"}, raw)).get("error") is None
    assert zseen == [False]

    enc_tp2 = _enc(tp=2)
    enc_tp2.preprocessor = br
    owner_tp2 = enc_mod.NativeEncoder({"max_images": 16}, NS(encoder=enc_tp2, scheduler=NS()))
    tp2_seen = []

    async def _tp2_pipe(e, sub, native, **kw):
        tp2_seen.append(getattr(e, "_smg_ephemeral_video_store", None))
        owner_tp2.entries[native["req_id"]].delivered.set()

    rt.execute_encode_pipeline = _tp2_pipe
    assert (await owner_tp2.execute({**cmd, "rid": "tp2-0"}, raw)).get("error") is None
    assert tp2_seen == [None] and video_mod._get_ephemeral_video_store(enc_tp2, create=True) is None

    store.register([b"kc"], rid="c1")
    store.register([b"kc"], rid="c2")
    assert _put(store, b"kc", _gt([[1.0]], nb=64 << 20), rids=("c1",))
    store.release("c1")
    assert len(store) == 1
    owner.close()
    assert not store and store.total_bytes == 0 and not store._interest
    store.release("c2")


def test_vram_guard_reservations_and_provisional_publish(monkeypatch, caplog):
    """VRAM guard, compact clones, provisional publish readiness & errors, reservation caps/
    non-eviction/MemoryError cleanup, output-before-clone order, and OOM retry."""
    mem = _fake_torch(monkeypatch, mem=(3 * _G, 24 * _G))
    store = video_mod._EphemeralVideoEmbeddingStore(max_entries=4)
    enc, ka, kb, kp = _enc(store=store), b"a" * 32, b"b" * 32, b"p" * 32

    def _mk(rows, **kw):
        return lambda mm: _gt(rows, **kw)

    def _run(e, counts, keys, fn, rid, scoped=False):
        return _go(e, _vctx(counts, keys, fn, rid=rid), scoped=scoped)

    def _reg(keys, *rids):
        for r in rids:
            store.register(keys, rid=r)

    _reg([ka], "t1", "t2")
    with caplog.at_level(logging.DEBUG, logger=video_mod.__name__):
        _run(enc, [1], [ka], _mk([[1.0]], nb=_G), "t1")
    assert not store and "t1" not in store._rids
    assert any("reclaimable=" in r.message for r in caplog.records)
    store.release("t2")
    mem["reserved"], mem["allocated"] = 10 * _G, 2 * _G
    assert video_mod._ephemeral_video_store_budget_bytes(_CUDA0, _G) == (11 * _G) // 2
    mem["reserved"], mem["allocated"], mem["info"] = 0, 0, RuntimeError("no driver")
    assert video_mod._ephemeral_video_store_budget_bytes(_CUDA0, 64 << 20) is None
    mem["info"] = (120 * _G, 141 * _G)

    buf = [[1.0, 1.0]]
    _reg([ka], "rb1")
    _reg([ka, kb], "rb2")
    _run(enc, [1], [ka], _mk(buf, nb=8, snb=4096), "rb1")
    assert len(store) == 1 and store.total_bytes == 8
    buf[0] = [9.0, 9.0]
    assert _run(enc, [1, 1], [ka, kb], _mk(buf), "rb2")._d == [[1.0, 1.0], [9.0, 9.0]]

    scalls = []
    _reg([kp], "s1", "s2", "u1", "u2")
    mem["sync_err"] = RuntimeError("CUDA sync fail")
    with pytest.raises(RuntimeError, match="CUDA sync fail"):
        _run(enc, [1], [kp], lambda mm: scalls.append("f") or _gt([[2.0]]), "s1", True)
    with pytest.raises(RuntimeError, match="CUDA sync fail"):
        _run(enc, [1], [kp], _mk([[4.0]]), "u1")
    assert not store and not store._reserved
    mem["sync_err"] = None
    store.release("u2")
    _reg([kp], "s3")
    _run(enc, [1], [kp], lambda mm: scalls.append("ok") or _gt([[3.0]]), "s2", True)
    assert _run(enc, [1], [kp], lambda mm: scalls.append("x"), "s3")._d == [[3.0]]
    assert scalls == ["f", "ok"]

    _reg([ka, kb], "ce1", "ce2")

    def _err_cb(t):
        if t._d == [[2.0]]:
            raise RuntimeError("invalid device pointer")

    with pytest.raises(RuntimeError, match="invalid device pointer"):
        _run(enc, [1, 1], [ka, kb], _mk([[1.0], [2.0]], nb=2 << 20, on_clone=_err_cb), "ce1", True)
    store.release("ce2")
    assert not store and not store._reserved

    rows10 = [[float(i)] for i in range(10)]
    mem["info"] = (18 * _G, 32 * _G)
    for cap_n, exp, fail in ((4, 4, True), (16, 8, False)):
        cs = video_mod._EphemeralVideoEmbeddingStore(max_entries=cap_n)
        ck = [f"c{cap_n}-{i}".encode().ljust(32, b"0") for i in range(10)]
        cs.register(ck, rid="w")
        cs.register(ck, rid="p")
        cl, mem["sync_err"] = [], RuntimeError("pf") if fail else None
        fn = _mk(rows10, nb=10 * _G, on_clone=lambda t, c=cl: c.append(t.nbytes))
        with pytest.raises(RuntimeError, match="pf") if fail else nullcontext():
            _run(_enc(store=cs), [1] * 10, ck, fn, "p", True)
        assert cl == [_G] * exp and len(cs) == (0 if fail else exp) and not cs._reserved
        cs.release("w")
    mem["sync_err"], mem["info"] = None, (120 * _G, 141 * _G)

    ev = video_mod._EphemeralVideoEmbeddingStore(max_entries=4)
    ev.register([ka, kb, kp], rid="ew")
    assert _put(ev, ka, _gt([[1.0]], nb=_G), cap=6 * _G)
    rh = ev.reserve_if_awaited(kb, 4 * _G, max_store=6 * _G)
    assert rh is not None and ev.reserve_if_awaited(kp, 3 * _G, max_store=6 * _G) is None
    assert len(ev) == 1 and ev.total_bytes == _G
    ev.release_reservation(rh)
    ev.commit_reservation = lambda *a, **kw: (_ for _ in ()).throw(MemoryError("insert OOM"))
    with pytest.raises(MemoryError, match="insert OOM"):
        with video_mod._EphemeralVideoPublishScope() as sc:
            for k in (kb, kp):
                sc.add(
                    ev, ev.reserve_if_awaited(k, _G, max_store=8 * _G), _gt([[1.0]], nb=_G), 8 * _G
                )
            sc.commit()
    assert ev._reserved_bytes == 0 and not ev._reserved
    ev.release("ew")

    vleft, charges = [int(4.5 * _G)], []
    mem["info"] = lambda i=None: (vleft[0], 16 * _G)
    mem["on_cat"] = lambda seq, out: vleft.__setitem__(0, vleft[0] - len(seq) * _G)
    _reg([ka], "o2")
    _reg([ka, kb], "o1", "o3")
    mk_o = _mk([[1.0], [2.0]], nb=2 * _G, on_clone=lambda t: charges.append(t.nbytes))
    assert _run(enc, [1, 1, 1, 1], [ka, ka, ka, kb], mk_o, "o1")._d == [[1.0], [1.0], [1.0], [2.0]]
    assert not charges
    vleft[0] = 12 * _G
    _run(enc, [1, 1, 1, 1], [ka, ka, ka, kb], mk_o, "o3")
    mem["on_cat"], mem["info"] = None, (120 * _G, 141 * _G)
    assert charges == [_G] and len(store) == 1
    store.release("o2")

    chained = RuntimeError("CUDA out of memory")
    chained.__context__ = ValueError("cleanup")
    caused = RuntimeError("CUDA out of memory")
    caused.__cause__ = ValueError("cause")
    assert not video_mod._is_allocation_oom(MemoryError("host"))
    assert not video_mod._is_allocation_oom(chained) and not video_mod._is_allocation_oom(caused)

    oc = []
    cases = (
        ("o", RuntimeError("CUDA out of memory"), True),
        ("n", RuntimeError("CUDA error: illegal address"), False),
    )
    for tag, err, retry in cases:
        _reg([kp], f"{tag}p", f"{tag}h")
        assert _put(store, kp, _gt([[7.0]], nb=128 << 20, err=err), rids=(f"{tag}p",))
        store.release(f"{tag}p")
        with nullcontext() if retry else pytest.raises(RuntimeError, match="illegal address"):
            got_h = _run(enc, [1], [kp], lambda mm: oc.append(0) or _gt([[9.0]]), f"{tag}h")
            assert got_h._d == [[9.0]]
        assert oc == [0]

    # Partial-hit concat OOM evicts hits (even with peer ph2), drops mm_items/emb, and retries once.
    _reg([ka], "ph0", "ph1", "ph2")
    assert _put(store, ka, _gt([[5.0]], nb=_G), rids=("ph0",))
    store.release("ph0")
    hit_ref, miss_refs, mm_refs = weakref.ref(store._entries[ka][0]), [], []
    mem["on_cat"] = lambda seq, out: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    orig_seen = []

    def _mk_miss(mm):
        mm_refs.append(weakref.ref(mm[0].packed))
        t = _gt([[6.0]], nb=_G)
        miss_refs.append(weakref.ref(t))
        return t

    async def _orig_retry(e, c, *, keep_on_gpu=False):
        orig_seen.append(
            (
                len(store),
                hit_ref() is None,
                miss_refs[0]() is None,
                mm_refs[0]() is None,
                c.req_id in store._rids,
            )
        )
        return _gt([[5.0], [6.0]])

    ctx_ph = _vctx([1, 1], [ka, kb], _mk_miss, rid="ph1")
    assert _go(enc, ctx_ph, orig=_orig_retry)._d == [[5.0], [6.0]] and orig_seen == [
        (0, True, True, True, False)
    ]
    store.release("ph2")
    bad_cat = RuntimeError("CUDA error: illegal address")
    mem["on_cat"] = lambda seq, out: (_ for _ in ()).throw(bad_cat)
    with pytest.raises(RuntimeError, match="illegal address"):
        _go(enc, _vctx([1, 1], [kb, kb], _mk_miss, rid="ph3"), orig=_orig_retry)
    assert len(orig_seen) == 1
    mem["on_cat"] = None

    # Consumed hit is evicted and GC-eligible before speculative peer clone admission runs.
    _reg([ka], "ch0")
    _reg([ka, kb], "ch1")
    _reg([kb], "ch2")
    assert _put(store, ka, _gt([[5.0]], nb=_G), rids=("ch0",))
    store.release("ch0")
    ch_ref = weakref.ref(store._entries[ka][0])
    seen_before_clone = []
    mk_ch = _mk(
        [[6.0]], nb=_G, on_clone=lambda t: seen_before_clone.append((len(store), ch_ref() is None))
    )
    assert _run(enc, [1, 1], [ka, kb], mk_ch, "ch1")._d == [[5.0], [6.0]]
    assert seen_before_clone == [(0, True)] and len(store) == 1
    store.release("ch2")

    # Failed interest registration rolls back >256 prior key increments cleanly.
    class _FailAtDict(dict):
        def __setitem__(self, k, v):
            if len(self) >= 257 and k not in self:
                raise MemoryError("interest OOM")
            super().__setitem__(k, v)

    fs = video_mod._EphemeralVideoEmbeddingStore()
    fs._interest = _FailAtDict()
    many_keys = [f"k{i:04d}".encode().ljust(32, b"0") for i in range(260)]
    with pytest.raises(MemoryError, match="interest OOM"):
        fs.register(many_keys, rid="fail-reg")
    assert not fs._interest and not fs._rids

    # Commit-time peer re-check rejects orphaned clones if the last peer leaves before commit.
    pc = video_mod._EphemeralVideoEmbeddingStore(max_entries=2)
    pc.register([ka], rid="pa")
    pc.register([ka], rid="pb")
    pc_res = pc.reserve_if_awaited(ka, 400, rids=("pa",), max_store=1000)
    assert pc_res is not None
    pc.release("pa", "pb")
    assert not pc.commit_reservation(pc_res, _gt([[1.0]], nb=400), rids=("pa",), max_store=1000)
    assert not pc and not pc._reserved

    # LRU eviction enforces both max_entries and byte caps on resident entries.
    pc.register([ka, kb, kp], rid="pw")
    assert _put(pc, ka, _gt([[1.0]], nb=100), cap=1000)
    assert _put(pc, kb, _gt([[2.0]], nb=100), cap=1000)
    assert pc.get(ka, expected_rows=1, device=_CUDA0) is not None
    assert _put(pc, kp, _gt([[3.0]], nb=100), cap=1000)
    assert list(pc._entries) == [ka, kp]
    pc.release("pw")
    bc = video_mod._EphemeralVideoEmbeddingStore(max_entries=4)
    bc.register([ka, kb, kp], rid="bw")
    for k, val in ((ka, 1.0), (kb, 2.0), (kp, 3.0)):
        assert _put(bc, k, _gt([[val]], nb=400), cap=1000)
    assert list(bc._entries) == [kb, kp] and bc.total_bytes == 800
    bc.release("bw")


def test_intra_request_video_dedup_timing_and_fallbacks(monkeypatch, caplog, tmp_path):
    """Packed 1-item [V1, V1, V2] timing slicing without mutating mm_inputs, Rust key parity,
    and clean passthrough on prefix cache, unknown keys, fused batches, and TP > 1."""
    _fake_torch(monkeypatch)
    orig_calls = []

    async def _orig(enc, ctx, *, keep_on_gpu=False):
        orig_calls.append(ctx.req_id)
        return "original"

    kv1, kv2 = b"v1".ljust(32, b"0"), b"v2".ljust(32, b"0")
    vts = [[0.25, 1.25], [0.25, 1.25], [0.5, 1.5, 2.5]]
    mm_n = {"pixel_values_videos": _T([[0.0, 0.0]] * 7), "video_timestamps": list(vts)}
    mm_n["video_grid_thw"] = _T([[2, 1, 1], [2, 1, 1], [3, 1, 1]], "int64")
    seen_i, seen_v = [], []

    def _feat(mm):
        assert len(mm) == 1
        seen_i.append(mm[0].indices)
        seen_v.append(mm[0].video_timestamps)
        return _gt([[1.0], [1.1], [2.0], [2.1], [2.2]])

    enc_np, ctx_np = _enc(), _vctx([2, 2, 3], [kv1, kv1, kv2], _feat, mm=mm_n, rid="np")
    assert _go(enc_np, ctx_np, orig=_orig)._d == [[1.0], [1.1], [1.0], [1.1], [2.0], [2.1], [2.2]]
    assert seen_i == [[0, 2]] and seen_v == [[[0.25, 1.25], [0.5, 1.5, 2.5]]]
    assert ctx_np.preprocess_result.mm_inputs is mm_n and mm_n["video_timestamps"] == vts

    bad_mm = {
        "pixel_values_videos": _T([[0.0, 0.0]] * 4),
        "video_grid_thw": _T([[2, 1, 1], [2, 1, 1]], "int64"),
        "video_audio": _T([[0.0]]),
    }
    for e_fb, c_fb, gpu in (
        (_enc(tp=2), _vctx([2, 2], [kv1, kv1], None, rid="tp2"), True),
        (_enc(), _vctx([1, 1], [kv1, kv1], None, rid="fused", ipr=[1, 1]), True),
        (_enc(dev=_CPU, prefix=True), _vctx([2, 2], [kv1, kv1], None, rid="pref"), False),
        (_enc(), _vctx([2, 2], [kv1, kv1], None, mm=bad_mm, rid="unk"), True),
    ):
        assert _go(e_fb, c_fb, orig=_orig, gpu=gpu) == "original"
    rt_ctx = ModuleType("sglang.srt.runtime_context")
    rt_ctx.get_mm = lambda: NS(enable_prefix_mm_cache=True)
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", rt_ctx)
    enc_rt = _enc(dev=_CPU)
    enc_rt.server_args = None
    assert (
        _go(enc_rt, _vctx([2, 2], [kv1, kv1], None, rid="rtpref"), orig=_orig, gpu=False)
        == "original"
    )
    rt_ctx.get_mm = lambda: (_ for _ in ()).throw(RuntimeError("mm ctx broken"))
    assert (
        _go(enc_rt, _vctx([2, 2], [kv1, kv1], None, rid="rterr"), orig=_orig, gpu=False)
        == "original"
    )
    monkeypatch.delitem(sys.modules, "sglang.srt.runtime_context")
    assert not video_mod._prefix_mm_cache_enabled(NS(server_args=None))
    (tmp_path / "runtime_context.py").write_text('raise RuntimeError("broken rt_ctx")\n')
    monkeypatch.setattr(sys.modules["sglang.srt"], "__path__", [str(tmp_path)])
    with caplog.at_level(logging.WARNING, logger=video_mod.__name__):
        assert video_mod._prefix_mm_cache_enabled(NS(server_args=None)) is True
    assert any("broken rt_ctx" in r.message for r in caplog.records)
    sys.modules.pop("sglang.srt.runtime_context", None)
    enc_e = _enc()
    enc_e._build_model_mm_items = lambda *a: []
    assert _go(enc_e, ctx_np, orig=_orig) == "original"
    with caplog.at_level(logging.WARNING, logger=enc_mod.__name__):
        ctx_bad = _vctx([2, 2], [kv1, kv1], lambda mm: _gt([[1.0]]), rid="bad")
        assert _go(enc_np, ctx_bad, orig=_orig) == "original"
    assert any("1 rows for 2 tokens of 1/2 videos" in r.message for r in caplog.records)
    assert orig_calls == ["tp2", "fused", "pref", "unk", "rtpref", "rterr", "np", "bad"]

    br = _bridge(b"key-parity-ns")
    ek = NS(preprocessor=br)
    a1, r1 = _art("b" * 64, vts=[[0.5, 1.5]])
    a2, _ = _art("b" * 64, vts=[[0.5, 2.5]])
    a3, r3 = _art("b" * 64, spg=[1.0])
    ka, kb, kc = (video_mod._derive_compact_video_item_keys(ek, "VIDEO", x) for x in (a1, a2, a3))
    m1 = {"req_id": "ra", "mm_items": [{enc_mod.ARTIFACT_V2_KEY: {**a1, "inline_pixels": r1}}]}
    m3 = {"req_id": "rc", "mm_items": [{enc_mod.ARTIFACT_V2_KEY: {**a3, "inline_pixels": r3}}]}
    assert ka == br._materialize_batch([m1], _VID)[0]._smg_item_keys
    assert kc == br._materialize_batch([m3], _VID)[0]._smg_item_keys and ka != kb and ka != kc
