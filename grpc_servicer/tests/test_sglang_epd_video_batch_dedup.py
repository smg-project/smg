"""Unit tests for zero-cache ephemeral same-batch video ViT deduplication."""

from __future__ import annotations

import gc
import struct
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
from smg_grpc_servicer.sglang import epd_encoder


class _Dev:
    def __init__(self, kind="cpu", index=None):
        self.type, self.index = kind, index

    def __eq__(self, other):
        return isinstance(other, _Dev) and (self.type, self.index) == (
            other.type,
            self.index if self.type != "cpu" else self.index,
        )


class _Tensor:
    def __init__(self, data, *, dtype="bf16", dev="cpu", view=None):
        self._data, self._off, self._len = (
            view
            if view is not None
            else ([list(r) if isinstance(r, list) else r for r in data], 0, len(data))
        )
        self.dtype, self.device = dtype, dev if isinstance(dev, _Dev) else _Dev(dev)
        self.is_cuda = self.device.type == "cuda"
        first = self._data[self._off] if self._len else None
        self.ndim = 2 if isinstance(first, list) else 1
        self.shape = (self._len, len(first)) if self.ndim == 2 else (self._len,)
        self.nbytes = self.numel() * self.element_size()

    def _cur(self):
        return self._data[self._off : self._off + self._len]

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return _Tensor(
                [self._data[self._off + i] for i in idx], dtype=self.dtype, dev=self.device
            )
        if isinstance(idx, slice):
            s, e, _ = idx.indices(self._len)
            return _Tensor(
                None,
                dtype=self.dtype,
                dev=self.device,
                view=(self._data, self._off + s, max(0, e - s)),
            )
        return self._data[self._off + idx]

    def numel(self):
        return self.shape[0] * (self.shape[1] if self.ndim == 2 else 1)

    def element_size(self):
        return 2 if self.ndim == 2 else 4

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self

    def reshape(self, *shape):
        sh = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        cur = self._cur()
        if sh == (-1,):
            flat = [x for r in cur for x in (r if isinstance(r, list) else [r])]
            return _Tensor(flat, dtype=self.dtype, dev=self.device)
        if len(sh) == 2 and self.ndim == 1:
            rows = [cur[i : i + sh[1]] for i in range(0, len(cur), sh[1])]
            return _Tensor(rows, dtype=self.dtype, dev=self.device)
        return self

    def view(self, dtype):
        return _Tensor(None, dtype=dtype, dev=self.device, view=(self._data, self._off, self._len))

    def numpy(self):
        cur = self._cur()
        return bytearray(struct.pack(f"<{len(cur)}f", *cur)) if self.dtype == "u8" else cur

    def cpu(self):
        return _Tensor(self._cur(), dtype=self.dtype, dev=_Dev("cpu"))

    def copy_(self, src, non_blocking=False):
        self._data[self._off : self._off + self._len] = [
            list(r) if isinstance(r, list) else r for r in src._cur()
        ]
        return self

    def rows(self):
        return [list(r) for r in self._cur()]


class _Dec(list):
    def __getitem__(self, idx):
        val = super().__getitem__(idx)
        return NS(item=lambda v=val: v) if isinstance(idx, int) else val


def _install_torch(monkeypatch, *, broadcast=None):
    def _empty(shape, dtype="bf16", device="cpu", **_kw):
        dev = device if isinstance(device, _Dev) else _Dev(device)
        if isinstance(shape, int) or len(shape) == 1:
            return _Tensor(
                [0.0] * (shape if isinstance(shape, int) else shape[0]), dtype=dtype, dev=dev
            )
        return _Tensor([[0.0] * shape[1] for _ in range(shape[0])], dtype=dtype, dev=dev)

    def _split(t, sizes, dim=0):
        out, off, data = [], 0, t._cur()
        for sz in sizes:
            out.append(_Tensor(data[off : off + sz], dtype=t.dtype, dev=t.device))
            off += sz
        return tuple(out)

    def _frombuf(buf, dtype="f32", count=-1, offset=0):
        v = memoryview(buf)[offset:]
        n = len(v) // 4 if count < 0 else count
        return _Tensor(list(struct.unpack(f"<{n}f", v[: n * 4])), dtype=dtype, dev="cpu")

    def _cat(ts, dim=0):
        return _Tensor([r for t in ts for r in t._cur()], dtype=ts[0].dtype, dev=ts[0].device)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            uint8="u8",
            int64="i64",
            float32="f32",
            float16="f16",
            bfloat16="bf16",
            device=lambda d: d if isinstance(d, _Dev) else _Dev(str(d).split(":")[0]),
            zeros=lambda n, dtype="u8": _Dec([0] * n),
            empty=_empty,
            split=_split,
            cat=_cat,
            tensor=lambda data, dtype="i64": _Tensor(list(data), dtype=dtype, dev="cpu"),
            frombuffer=_frombuf,
            no_grad=nullcontext,
            inference_mode=nullcontext,
            distributed=NS(broadcast=broadcast) if broadcast is not None else NS(),
        ),
    )


def _fake_pool(dev=_Dev("cuda", 0)):
    pool, nxt = NS(device=dev, prestaged={}), [0]

    def _alloc(_nbytes):
        sid = nxt[0]
        nxt[0] += 1

        def _reshape(sh, dt):
            return _Tensor([[0.0] * sh[1] for _ in range(sh[0])], dtype=dt, dev=dev)

        return (
            NS(view=lambda dt: NS(reshape=lambda sh: _reshape(sh, dt))),
            0x2000 + sid * 0x100,
            sid,
        )

    def _reg(t, _p, _nb, _s, _l, *, req_id, owner, event=None):
        pool.prestaged[req_id] = t

    pool.has_prestaged = lambda rid: rid in pool.prestaged
    pool.try_alloc = _alloc
    pool.acquire_lease = lambda sid, event=None: NS(disarm=lambda: None, slot_id=sid)
    pool.register_prestaged = _reg
    pool.discard_prestaged = lambda rid: pool.prestaged.pop(rid, None)
    pool.release = lambda _sid: None
    return pool


def _key(n):
    return bytes([n]) * 32


def _enc(*, rank=0, tp=1, sync=None, pool=None, fused=False, cache=None, budget=0):
    enc = NS(
        rank=rank,
        device=_Dev("cuda", rank),
        _smg_tp_size=tp,
        _smg_item_cache_budget_bytes=budget,
        _smg_mooncake_staging_pool=pool,
        _smg_fused_prestaging_enabled=fused,
        _build_model_mm_items=lambda _f, pre, idx, _m: (list(idx), pre.mm_inputs),
    )
    if cache is not None:
        enc._smg_item_cache = cache
    if tp > 1:
        enc._smg_tp_cpu_sync = sync
    return enc


def _vctx(tokens, keys, fn, *, mm=None, rid="v0", rids=None, ipr=None, uniform=False, health=False):
    n = len(tokens)
    grid = [[2, 2, 2]] * n
    if mm is None:
        mm = {"pixel_values_videos": _Tensor([[1.0] * 4] * n), "video_grid_thw": _Tensor(grid)}
    pre = NS(mm_inputs=mm, grid_thw=_Tensor(grid), token_counts=list(tokens))
    if keys is not None:
        pre._smg_item_keys = list(keys)
    if uniform:
        pre._smg_rank_uniform_keys = True
    if rids is not None:
        pre._smg_batch_rids = tuple(rids)
    return NS(
        is_health_check=health,
        modality=NS(name="VIDEO"),
        num_items=n,
        preprocess_result=pre,
        mm_feature=None,
        get_feature_fn=fn,
        req_id=rid,
        items_per_req=[n] if ipr is None else list(ipr),
        use_global_cache=False,
    )


def _feat(seen, row_map, *, dev=_Dev("cuda", 0), seen_mm=None):
    def _fn(built):
        idx, mm = built
        seen.append(list(idx))
        if seen_mm is not None:
            seen_mm.append(dict(mm) if isinstance(mm, dict) else mm)
        return _Tensor([row for i in idx for row in row_map[i]], dev=dev)

    return _fn


def _compact_req(rid, *, item_hash="a" * 64, vts=None, spg=None, with_hash=True):
    batch = {
        "pixel_dtype": "float32",
        "pixel_shape": [8, 1],
        "pixel_offset": 0,
        "pixel_nbytes": 32,
        "grid_thw": [[2, 2, 2]],
        "placeholder_lengths": [1, 1],
    }
    if with_hash:
        batch["item_hashes"] = [item_hash]
    if vts is not None:
        batch["video_timestamps"] = vts
    if spg is not None:
        batch["second_per_grid_ts"], batch["second_per_grid_shape"] = spg, [len(spg)]
    art = {
        "kind": "compact",
        "shm_name": None,
        "shm_nbytes": 0,
        "inline_pixels": struct.pack("<8f", *range(8)),
        "batches": [batch],
    }
    return {"req_id": rid, "mm_items": [{}], epd_encoder.ARTIFACT_V2_KEY: art}


def _bridge_ctx(reqs, fn, *, rank=0, tp=1, sink=None):
    orig = NS(
        get_num_patches=lambda r, _m: int(r[0]) * int(r[1]) * int(r[2]),
        get_num_tokens=lambda r, _m: (int(r[0]) * int(r[1]) * int(r[2])) // 4,
        supports_modality=lambda _m: True,
    )
    bridge = epd_encoder.RustPreprocessorBridge(
        orig, 1024 * 1024, identity_sink=sink, rank=rank, tp_size=tp, item_cache_enabled=False
    )
    res, ipr = bridge._materialize_batch(reqs, NS(name="VIDEO"))
    ctx = NS(
        is_health_check=False,
        modality=NS(name="VIDEO"),
        num_items=len(res.token_counts),
        preprocess_result=res,
        mm_feature=None,
        get_feature_fn=fn,
        req_id=reqs[0]["req_id"],
        items_per_req=ipr,
        use_global_cache=False,
    )
    return res, ctx


def _forbid(*_a, **_kw):
    raise AssertionError("forbidden call")


@pytest.mark.asyncio
async def test_video_same_request_and_mixed_duplicates_dedup_without_touching_cache(monkeypatch):
    """Duplicate videos run ViT once, slice timing metadata, and never touch the image cache."""
    _install_torch(monkeypatch)
    metrics = {"forward": [], "cache": []}
    col = NS(
        observe_model_forward=lambda _dt, *, modality="": metrics["forward"].append(modality),
        record_cache_files=lambda *a, **kw: metrics["cache"].append(a),
        record_cache_tokens=lambda *a, **kw: metrics["cache"].append(a),
    )
    srv = "sglang.srt.disaggregation.encoder.server"
    monkeypatch.setitem(sys.modules, srv, NS(encoder_metrics_collector=col))
    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))
    orig_calls = []

    async def _orig(_e, _c, *, keep_on_gpu=False):
        orig_calls.append(keep_on_gpu)
        return "original"

    async def _go(enc, ctx, gpu=True):
        return await epd_encoder.cached_compute_direct_embedding(_orig, enc, ctx, keep_on_gpu=gpu)

    kv1, kv2 = _key(1), _key(2)
    rv1, rv2 = [[1.0] * 4, [2.0] * 4], [[3.0] * 4, [4.0] * 4, [5.0] * 4]

    # 1. [V, V] with ITEM_CACHE_MB=0 + single-request Mooncake pre-staging; unique tensor drops.
    pool, seen, refs = _fake_pool(), [], []

    def _track(built):
        t = _feat(seen, {0: rv1})(built)
        refs.append(weakref.ref(t))
        return t

    out_gpu = await _go(_enc(pool=pool), _vctx([2, 2], [kv1, kv1], _track, rid="v-gpu"))
    gc.collect()
    assert seen == [[0]] and out_gpu.rows() == rv1 + rv1 and pool.prestaged["v-gpu"] is out_gpu
    assert refs[0]() is None and metrics == {"forward": ["video"], "cache": []}

    # 2. CPU (ZMQ) path with [V, V] never touches an attached PerItemEmbeddingCache or D2H.
    img_cache = epd_encoder.PerItemEmbeddingCache(1024)
    img_cache.put(_key(99), _Tensor([[9.0] * 4], dev="cpu"))
    for name in ("get", "put", "wait_inflight", "offload_misses"):
        monkeypatch.setattr(img_cache, name, _forbid)
    seen_cpu = []
    ctx_cpu = _vctx([2, 2], [kv1, kv1], _feat(seen_cpu, {0: rv1}))
    out_cpu = await _go(_enc(cache=img_cache, budget=1024), ctx_cpu, gpu=False)
    assert seen_cpu == [[0]] and out_cpu.device.type == "cpu" and out_cpu.rows() == rv1 + rv1
    assert img_cache.hits == img_cache.misses == img_cache.inflight_bytes == 0
    assert len(img_cache) == 1

    # 3. Mixed [V1, V2, V1] slices video_timestamps & second_per_grid_ts without mutating inputs.
    base = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 3),
        "video_grid_thw": _Tensor([[2, 2, 2], [3, 2, 2], [2, 2, 2]]),
    }
    vts = [[0.25, 1.25], [0.5, 1.5, 2.5], [0.25, 1.25]]
    mm_vts = {**base, "video_timestamps": list(vts)}
    seen_v, v_in = [], []
    fn_v = _feat(seen_v, {0: rv1, 1: rv2}, seen_mm=v_in)
    out_v = await _go(_enc(), _vctx([2, 3, 2], [kv1, kv2, kv1], fn_v, mm=mm_vts))
    assert seen_v == [[0, 1]] and out_v.rows() == rv1 + rv2 + rv1
    assert v_in[0]["video_timestamps"] == [[0.25, 1.25], [0.5, 1.5, 2.5]]
    assert mm_vts["video_timestamps"] == vts

    mm_spg = {**base, "second_per_grid_ts": _Tensor([1.0, 2.0, 1.0], dtype="f32")}
    seen_s, s_in = [], []
    fn_s = _feat(seen_s, {0: rv1, 1: rv2}, seen_mm=s_in)
    out_s = await _go(_enc(), _vctx([2, 3, 2], [kv1, kv2, kv1], fn_s, mm=mm_spg))
    assert seen_s == [[0, 1]] and out_s.rows() == rv1 + rv2 + rv1
    assert s_in[0]["second_per_grid_ts"]._data == [1.0, 2.0]
    assert mm_spg["second_per_grid_ts"]._data == [1.0, 2.0, 1.0] and not orig_calls


@pytest.mark.asyncio
async def test_video_fused_burst_prestaging_and_distinct_metadata_fallbacks(monkeypatch):
    """Fused duplicate video bursts pre-stage per request; distinct timing or bad layouts fallback."""
    _install_torch(monkeypatch)
    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))
    pre_mod = "sglang.srt.disaggregation.encoder.preprocessor"
    monkeypatch.setitem(sys.modules, pre_mod, NS(EncoderPreprocessResult=NS))
    orig_calls = []

    async def _orig(_e, _c, *, keep_on_gpu=False):
        orig_calls.append(keep_on_gpu)
        return "original"

    async def _go(enc, ctx):
        return await epd_encoder.cached_compute_direct_embedding(_orig, enc, ctx, keep_on_gpu=True)

    kv, rv = _key(10), [[1.0] * 4, [2.0] * 4]

    # 1. Fused [V]+[V]+[V]+[V] runs ViT once and pre-stages 4 independent Mooncake slots.
    pool, seen = _fake_pool(), []
    rids = ("v1", "v2", "v3", "v4")
    ctx_f = _vctx([2] * 4, [kv] * 4, _feat(seen, {0: rv}), rid="v1", rids=rids, ipr=[1] * 4)
    out = await _go(_enc(pool=pool, fused=True), ctx_f)
    assert seen == [[0]] and isinstance(out, epd_encoder._PrestagedBatch)
    assert out.rids == rids and [s.rows() for s in out.slots] == [rv] * 4
    assert set(pool.prestaged) == set(rids) and not orig_calls

    # 2. RustPreprocessorBridge -> dedup on identical timing; no dedup on distinct timing.
    eq_reqs = [_compact_req("e1", vts=[[0.25, 1.25]]), _compact_req("e2", vts=[[0.25, 1.25]])]
    seen_eq = []
    res_eq, ctx_eq = _bridge_ctx(eq_reqs, _feat(seen_eq, {0: rv}))
    assert getattr(res_eq, "_smg_rank_uniform_keys", False) is True
    assert (await _go(_enc(), ctx_eq)).rows() == rv + rv and seen_eq == [[0]]

    distinct_pairs = (
        [_compact_req("d1", vts=[[0.25, 1.25]]), _compact_req("d2", vts=[[0.5, 1.5]])],
        [_compact_req("s1", vts=[[0.0, 1.0]]), _compact_req("s2", vts=[None])],
        [_compact_req("g1", spg=[1.0]), _compact_req("g2", spg=[2.0])],
    )
    for pair in distinct_pairs:
        _, c = _bridge_ctx(pair, _forbid)
        assert await _go(_enc(), c) == "original"

    # 3. Matching mm_items deduplicates; mismatched mm_items & bad layouts fall back cleanly.
    seen_mm = []
    mm_ok = NS(mm_items=[object(), object()])
    out_mm = await _go(_enc(), _vctx([2, 2], [kv, kv], _feat(seen_mm, {0: rv}), mm=mm_ok))
    assert seen_mm == [[0]] and out_mm.rows() == rv + rv

    base = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 2),
        "video_grid_thw": _Tensor([[2, 2, 2]] * 2),
    }
    fallbacks = [
        _vctx([2], [kv], _forbid),
        _vctx([2, 2], [kv, kv], _forbid, health=True),
        _vctx([2, 2], None, _forbid),
        _vctx([2, 2], [kv, kv], _forbid, mm=NS(mm_items=[object()])),
        _vctx(
            [2, 2], [kv, kv], _forbid, mm={**base, "local_video_grid_thw": _Tensor([[2, 2, 2]] * 2)}
        ),
        _vctx(
            [2, 2],
            [kv, kv],
            _forbid,
            mm={**base, "second_per_grid_ts": _Tensor([1.0], dtype="f32")},
        ),
        _vctx([2, 2], [kv, kv], lambda _b: _Tensor([[1.0] * 4], dev=_Dev("cuda", 0))),
    ]
    for c in fallbacks:
        assert await _go(_enc(), c) == "original"
    with monkeypatch.context() as mp:
        mp.setattr(epd_encoder, "_normalize_feature_output", lambda out, **_kw: out)
        c_empty = _vctx([2, 2], [kv, kv], lambda _b: NS(shape=(), device=_Dev("cuda", 0)))
        assert await _go(_enc(), c_empty) == "original"
    assert len(orig_calls) == 4 + len(fallbacks)


@pytest.mark.asyncio
async def test_video_tp2_lockstep_with_and_without_item_cache_sync(monkeypatch):
    """TP=2 ranks execute identical unique video indices with Gloo sync or rank-uniform keys."""
    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))
    pre_mod = "sglang.srt.disaggregation.encoder.preprocessor"
    monkeypatch.setitem(sys.modules, pre_mod, NS(EncoderPreprocessResult=NS))
    kv1, kv2 = _key(20), _key(21)
    rv1, rv2, orig_ranks = [[1.0] * 4, [2.0] * 4], [[3.0] * 4], []

    async def _orig(enc, _c, *, keep_on_gpu=False):
        orig_ranks.append(enc.rank)
        return f"orig-{enc.rank}"

    async def _go(enc, ctx):
        return await epd_encoder.cached_compute_direct_embedding(_orig, enc, ctx, keep_on_gpu=True)

    # 1. TP=2 with Gloo sync (ITEM_CACHE_MB > 0): dedup mask, fallback, error, empty-mask guard.
    cpu_g, bcast_buf, hist = object(), [None], []

    def _bcast_fn(rank):
        def _bcast(tensor, src=0, group=None):
            assert group is cpu_g and src == 0
            if rank == 0:
                bcast_buf[0] = list(tensor)
                hist.append(list(tensor))
            else:
                tensor[:] = bcast_buf[0]

        return _bcast

    sync, pool, vit = (cpu_g, 0), _fake_pool(), {0: [], 1: []}
    e0 = _enc(rank=0, tp=2, sync=sync, pool=pool, fused=True, budget=1024)
    e1 = _enc(rank=1, tp=2, sync=sync)

    async def _pair(c0, c1):
        _install_torch(monkeypatch, broadcast=_bcast_fn(0))
        o0 = await _go(e0, c0)
        _install_torch(monkeypatch, broadcast=_bcast_fn(1))
        return o0, await _go(e1, c1)

    rids = ("tv1", "tv2", "tv3", "tv4")
    c0 = _vctx(
        [2] * 4,
        [kv1] * 4,
        _feat(vit[0], {0: rv1}, dev=_Dev("cuda", 0)),
        rid="tv1",
        rids=rids,
        ipr=[1] * 4,
    )
    c1 = _vctx(
        [2] * 4,
        None,
        _feat(vit[1], {0: rv1}, dev=_Dev("cuda", 1)),
        rid="tv1",
        rids=rids,
        ipr=[1] * 4,
    )
    o0, o1 = await _pair(c0, c1)
    assert o1 is None and isinstance(o0, epd_encoder._PrestagedBatch)
    assert [s.rows() for s in o0.slots] == [rv1] * 4
    assert vit == {0: [[0]], 1: [[0]]} and hist[-1] == [1, 1, 0, 0, 0]

    fb = await _pair(_vctx([2, 1], [kv1, kv2], _forbid), _vctx([2, 1], None, _forbid))
    assert fb == ("orig-0", "orig-1") and hist[-1] == [0, 0, 0] and orig_ranks == [0, 1]

    class _Explode(list):
        def __getitem__(self, _i):
            raise RuntimeError("key access failed")

    bad = _vctx([2, 2], [kv1, kv1], _forbid)
    bad.preprocess_result._smg_item_keys = _Explode([kv1, kv1])
    _install_torch(monkeypatch, broadcast=_bcast_fn(0))
    with pytest.raises(RuntimeError, match="key access failed"):
        await _go(e0, bad)
    assert hist[-1] == [2, 0, 0]
    _install_torch(monkeypatch, broadcast=_bcast_fn(1))
    with pytest.raises(ValueError, match="rank 0 video batch dedup preparation failed"):
        await _go(e1, _vctx([2, 2], None, _forbid))

    bcast_buf[0] = [1, 0, 0]
    with pytest.raises(ValueError, match="empty forward indices"):
        await _go(e1, _vctx([2, 2], None, _forbid))

    # 2. TP=2 with ITEM_CACHE_MB=0 (tp_sync is None): rank-uniform keys dedup without Gloo;
    # hashless batches (rank 0 identity_sink={} vs rank 1 None) keep rank_uniform False -> fallback.
    _install_torch(monkeypatch)
    e0_off, e1_off = _enc(rank=0, tp=2, sync=None), _enc(rank=1, tp=2, sync=None)
    vit_off = {0: [], 1: []}
    u0_ctx = _vctx(
        [2, 1, 2],
        [kv1, kv2, kv1],
        _feat(vit_off[0], {0: rv1, 1: rv2}, dev=_Dev("cuda", 0)),
        uniform=True,
    )
    u1_ctx = _vctx(
        [2, 1, 2],
        [kv1, kv2, kv1],
        _feat(vit_off[1], {0: rv1, 1: rv2}, dev=_Dev("cuda", 1)),
        uniform=True,
    )
    u0, u1 = await _go(e0_off, u0_ctx), await _go(e1_off, u1_ctx)
    assert u1 is None and u0.rows() == rv1 + rv2 + rv1 and vit_off == {0: [[0, 1]], 1: [[0, 1]]}

    orig_ranks.clear()
    nh = [
        _compact_req("nh1", vts=[[0.25, 1.25]], with_hash=False),
        _compact_req("nh2", vts=[[0.25, 1.25]], with_hash=False),
    ]
    r0, c_nh0 = _bridge_ctx(nh, _forbid, rank=0, tp=2, sink={})
    r1, c_nh1 = _bridge_ctx(nh, _forbid, rank=1, tp=2, sink=None)
    assert (
        getattr(r0, "_smg_item_keys", None) is not None
        and getattr(r1, "_smg_item_keys", None) is None
    )
    assert not getattr(r0, "_smg_rank_uniform_keys", False) and not getattr(
        r1, "_smg_rank_uniform_keys", False
    )
    assert (await _go(e0_off, c_nh0), await _go(e1_off, c_nh1)) == ("orig-0", "orig-1")
    assert orig_ranks == [0, 1]

    # Mismatched / shapeless embedding output raises symmetrically on both TP ranks.
    for enc_r in (e0_off, e1_off):
        c_mis = _vctx(
            [2, 2], [kv1, kv1], lambda _b: _Tensor([[0.0] * 4], dev=_Dev("cuda", 0)), uniform=True
        )
        with pytest.raises(ValueError, match="TP video embedding token count mismatch"):
            await _go(enc_r, c_mis)
        with (
            monkeypatch.context() as mp,
            pytest.raises(ValueError, match="TP video embedding token count mismatch"),
        ):
            mp.setattr(epd_encoder, "_normalize_feature_output", lambda out, **_kw: out)
            c_sh = _vctx(
                [2, 2], [kv1, kv1], lambda _b: NS(shape=(), device=_Dev("cuda", 0)), uniform=True
            )
            await _go(enc_r, c_sh)
