"""Unit tests for zero-cache ephemeral same-batch video ViT deduplication."""

from __future__ import annotations

import asyncio
import gc
import struct
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_staging_pool


class _Dev:
    def __init__(self, kind="cpu", index=None):
        self.type, self.index = kind, index

    def __eq__(self, other):
        return (
            isinstance(other, _Dev)
            and self.type == other.type
            and (self.type == "cpu" or self.index == other.index)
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
        vals = [list(r) if isinstance(r, list) else r for r in src._cur()]
        self._data[self._off : self._off + self._len] = vals
        return self

    def rows(self):
        return [list(r) for r in self._cur()]


class _Dec(list):
    def __getitem__(self, idx):
        val = super().__getitem__(idx)
        return NS(item=lambda v=val: v) if isinstance(idx, int) else val


def _install_torch(monkeypatch, *, dist=None):
    def _empty(shape, dtype="bf16", device="cpu", **_kw):
        dev = device if isinstance(device, _Dev) else _Dev(device)
        if isinstance(shape, int) or len(shape) == 1:
            n = shape if isinstance(shape, int) else shape[0]
            return _Tensor([0.0] * n, dtype=dtype, dev=dev)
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
            distributed=dist if dist is not None else NS(),
        ),
    )


def _fake_pool(dev=_Dev("cuda", 0)):
    pool, nxt = NS(device=dev, prestaged={}, _buffer=object()), [0]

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

    def _reg(t, ptr, _nb, sid, lease, *, req_id, owner, event=None):
        t.data_ptr = lambda p=ptr: p
        pool.prestaged[req_id] = t
        pool._claims[req_id] = (sid, lease, event)

    pool._claims = {}
    pool.has_prestaged = lambda rid: rid in pool.prestaged
    pool.try_alloc = _alloc
    pool.acquire_lease = lambda sid, event=None: NS(
        disarm=lambda: None, mark_ready=lambda: None, _slot_id=sid
    )
    pool.register_prestaged = _reg
    pool.claim_prestaged = lambda _ptr, _nb, *, req_id=None, tensor=None: pool._claims.pop(
        req_id, None
    )
    pool.contains_ptr = lambda _p: False
    pool.discard_prestaged = lambda rid: pool.prestaged.pop(rid, None)
    pool.release = lambda _sid: None
    return pool


def _key(n):
    return bytes([n]) * 32


def _enc(
    *,
    rank=0,
    tp=1,
    sync=None,
    video_sync=epd_encoder._TP_CPU_SYNC_UNSET,
    pool=None,
    fused=False,
    cache=None,
    budget=0,
    prefix_cache=False,
    build_items=None,
):
    enc = NS(
        rank=rank,
        device=_Dev("cuda", rank),
        server_args=NS(enable_prefix_mm_cache=prefix_cache),
        _smg_tp_size=tp,
        _smg_item_cache_budget_bytes=budget,
        _smg_mooncake_staging_pool=pool,
        _smg_fused_prestaging_enabled=fused,
        _build_model_mm_items=(
            build_items
            if build_items is not None
            else (lambda _f, pre, idx, _m: (list(idx), pre.mm_inputs))
        ),
    )
    if cache is not None:
        enc._smg_item_cache = cache
    if tp > 1:
        enc._smg_tp_cpu_sync = sync
        if video_sync is not epd_encoder._TP_CPU_SYNC_UNSET:
            enc._smg_tp_video_cpu_sync = video_sync
    return enc


def _vctx(
    tokens,
    keys,
    fn,
    *,
    mm=None,
    grid=None,
    rid="v0",
    rids=None,
    ipr=None,
    aux=None,
    health=False,
):
    n = len(tokens)
    grid_rows = [[2, 2, 2]] * n if grid is None else grid
    if mm is None:
        mm = {
            "pixel_values_videos": _Tensor([[1.0] * 4] * n),
            "video_grid_thw": _Tensor(grid_rows),
        }
    pre = NS(mm_inputs=mm, grid_thw=_Tensor(grid_rows), token_counts=list(tokens))
    if keys is not None:
        pre._smg_item_keys = list(keys)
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
        aux_data=aux or {},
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


def _compact_req(rid, *, item_hash="a" * 64, vts=None, spg=None):
    batch = {
        "pixel_dtype": "float32",
        "pixel_shape": [8, 1],
        "pixel_offset": 0,
        "pixel_nbytes": 32,
        "grid_thw": [[2, 2, 2]],
        "placeholder_lengths": [1, 1],
        "item_hashes": [item_hash],
    }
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


def _bridge_ctx(reqs, fn):
    orig = NS(
        get_num_patches=lambda r, _m: int(r[0]) * int(r[1]) * int(r[2]),
        get_num_tokens=lambda r, _m: (int(r[0]) * int(r[1]) * int(r[2])) // 4,
        supports_modality=lambda _m: True,
    )
    bridge = epd_encoder.RustPreprocessorBridge(orig, 1024 * 1024, item_cache_enabled=False)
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
        aux_data={},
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
    pool, seen, refs = _fake_pool(_Dev("cuda", 0)), [], []

    def _track(built):
        t = _feat(seen, {0: rv1})(built)
        refs.append(weakref.ref(t))
        return t

    out_gpu = await _go(_enc(pool=pool), _vctx([2, 2], [kv1, kv1], _track, rid="v-gpu"))
    gc.collect()
    assert seen == [[0]] and out_gpu.rows() == rv1 + rv1 and pool.prestaged["v-gpu"] is out_gpu
    assert refs[0]() is None and metrics == {"forward": ["video"], "cache": []}

    # Cross-device staging pool (cuda:0 pool vs cuda:1 embedding) must be skipped cleanly.
    seen_xd = []
    fn_xd = _feat(seen_xd, {0: rv1}, dev=_Dev("cuda", 1))
    out_xd = await _go(_enc(pool=pool), _vctx([2, 2], [kv1, kv1], fn_xd, rid="v-xd"))
    assert seen_xd == [[0]] and out_xd.device == _Dev("cuda", 1) and "v-xd" not in pool.prestaged

    # 2. CPU (ZMQ) path with [V, V] never touches an attached PerItemEmbeddingCache or D2H,
    # while prefix-MM-cached single-request CPU batches delegate back to original.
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
    assert (
        await _go(_enc(prefix_cache=True), _vctx([2, 2], [kv1, kv1], _forbid), gpu=False)
        == "original"
    )
    assert orig_calls == [False]
    orig_calls.clear()

    # 3. Non-prefix [V1, V1, V2] -> [0, 2] slices video_timestamps & second_per_grid_ts by index
    # (not prefix [:k]) without mutating or rebinding preproc.mm_inputs.
    base = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 3),
        "video_grid_thw": _Tensor([[2, 2, 2], [2, 2, 2], [3, 2, 2]]),
    }
    vts = [[0.25, 1.25], [0.25, 1.25], [0.5, 1.5, 2.5]]
    mm_vts = {**base, "video_timestamps": list(vts)}
    seen_v, v_in = [], []
    fn_v = _feat(seen_v, {0: rv1, 2: rv2}, seen_mm=v_in)
    ctx_v = _vctx([2, 2, 3], [kv1, kv1, kv2], fn_v, mm=mm_vts)
    out_v = await _go(_enc(), ctx_v)
    assert seen_v == [[0, 2]] and out_v.rows() == rv1 + rv1 + rv2
    assert v_in[0]["video_timestamps"] == [[0.25, 1.25], [0.5, 1.5, 2.5]]
    assert ctx_v.preprocess_result.mm_inputs is mm_vts and mm_vts["video_timestamps"] == vts

    mm_spg = {**base, "second_per_grid_ts": _Tensor([1.0, 1.0, 2.0], dtype="f32")}
    seen_s, s_in = [], []
    fn_s = _feat(seen_s, {0: rv1, 2: rv2}, seen_mm=s_in)
    ctx_s = _vctx([2, 2, 3], [kv1, kv1, kv2], fn_s, mm=mm_spg)
    out_s = await _go(_enc(), ctx_s)
    assert seen_s == [[0, 2]] and out_s.rows() == rv1 + rv1 + rv2
    assert s_in[0]["second_per_grid_ts"]._data == [1.0, 2.0]
    assert ctx_s.preprocess_result.mm_inputs is mm_spg
    assert mm_spg["second_per_grid_ts"]._data == [1.0, 1.0, 2.0] and not orig_calls


@pytest.mark.asyncio
async def test_video_fused_staging_slices_timing_metadata_and_handles_fallbacks(monkeypatch):
    """Fused video pre-staging slices timing metadata per request; bad/distinct inputs fallback."""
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

    ka, kb = _key(10), _key(11)
    ra, rb = [[1.0] * 4, [2.0] * 4], [[3.0] * 4, [4.0] * 4, [5.0] * 4]

    # 1. Fused [A], [A], [B] with video_timestamps + second_per_grid_ts -> real _stage_embeddings
    # slices grid_thw and timing metadata onto each request's EmbeddingData.
    staged_batches = []
    pool = _fake_pool()
    pool.record_fallback = _forbid
    monkeypatch.setenv(epd_staging_pool.MOONCAKE_POOL_MB_ENV, "1")
    monkeypatch.setattr(epd_staging_pool, "MooncakeStagingPool", lambda **_: pool)
    enc_stage = _enc()
    enc_stage.transfer_backend = "mooncake"
    enc_stage.engine = NS(register=lambda *_: None, deregister=lambda *_: None)
    enc_stage._register_shared_mr = lambda mm_data, emb: setattr(mm_data, "_mr_ptr", id(emb))
    enc_stage._deregister_shared_mr = lambda _m: None
    enc_stage._stage_embedding_batch = staged_batches.append
    enc_stage._stage_embeddings = _forbid
    enc_stage._smg_embedding_data_cls = lambda rid, np_, pi, grid, mod, emb, **kw: NS(
        req_id=rid, grid=grid.rows(), modality=mod, embedding=emb, aux=kw
    )
    assert epd_staging_pool._install_mooncake_staging_pool(enc_stage) is pool
    assert enc_stage._smg_fused_prestaging_enabled is True

    vts = [[0.25, 1.25], [0.25, 1.25], [2.0, 3.0, 4.0]]
    spg = _Tensor([1.0, 1.0, 2.0], dtype="f32")
    grid = [[2, 2, 2], [2, 2, 2], [3, 2, 2]]
    seen = []
    rids = ("va1", "va2", "vb")
    ctx_f = _vctx(
        [2, 2, 3],
        [ka, ka, kb],
        _feat(seen, {0: ra, 2: rb}),
        grid=grid,
        rid="va1",
        rids=rids,
        ipr=[1, 1, 1],
        aux={"video_timestamps": list(vts), "second_per_grid_ts": spg},
    )
    out = await _go(enc_stage, ctx_f)
    assert seen == [[0, 2]] and isinstance(out, epd_encoder._PrestagedBatch)
    reqs = [{"req_id": r, "num_parts": 1, "part_idx": 0} for r in rids]
    enc_stage._stage_embeddings(ctx_f, reqs, out, keep_on_gpu=True)
    assert len(staged_batches) == 1
    ea1, ea2, eb = staged_batches[0]
    assert ea1.grid == [[2, 2, 2]] and ea1.embedding.rows() == ra
    assert ea1.aux["video_timestamps"] == [[0.25, 1.25]]
    assert ea1.aux["second_per_grid_ts"]._cur() == [1.0]
    assert ea2.grid == [[2, 2, 2]] and ea2.embedding.rows() == ra
    assert eb.grid == [[3, 2, 2]] and eb.embedding.rows() == rb
    assert eb.aux["video_timestamps"] == [[2.0, 3.0, 4.0]]
    assert eb.aux["second_per_grid_ts"]._cur() == [2.0]

    # Unknown non-None aux metadata (e.g. MiMo audio-in-video) disables fused pre-staging safely.
    pool_mimo, seen_mimo = _fake_pool(), []
    ctx_mimo = _vctx(
        [2, 2],
        [ka, ka],
        _feat(seen_mimo, {0: ra}),
        rid="m1",
        rids=("m1", "m2"),
        ipr=[1, 1],
        aux={"video_audio_embedding": object()},
    )
    out_mimo = await _go(_enc(pool=pool_mimo, fused=True), ctx_mimo)
    assert seen_mimo == [[0]] and not isinstance(out_mimo, epd_encoder._PrestagedBatch)
    assert out_mimo.rows() == ra + ra and not pool_mimo.prestaged and not orig_calls

    # 2. RustPreprocessorBridge -> dedup on identical timing; no dedup on distinct timing.
    eq_reqs = [_compact_req("e1", vts=[[0.25, 1.25]]), _compact_req("e2", vts=[[0.25, 1.25]])]
    seen_eq = []
    _, ctx_eq = _bridge_ctx(eq_reqs, _feat(seen_eq, {0: ra}))
    assert (await _go(_enc(), ctx_eq)).rows() == ra + ra and seen_eq == [[0]]

    distinct_pairs = (
        [_compact_req("d1", vts=[[0.25, 1.25]]), _compact_req("d2", vts=[[0.5, 1.5]])],
        [_compact_req("s1", vts=[[0.0, 1.0]]), _compact_req("s2", vts=[None])],
        [_compact_req("g1", spg=[1.0]), _compact_req("g2", spg=[2.0])],
    )
    for pair in distinct_pairs:
        _, c = _bridge_ctx(pair, _forbid)
        assert await _go(_enc(), c) == "original"

    # 3. Matching mm_items deduplicates; mismatched mm_items & bad layouts fall back;
    # real _normalize_feature_output raises ValueError on 0-D scalar output.
    seen_mm = []
    mm_ok = NS(mm_items=[object(), object()])
    out_mm = await _go(_enc(), _vctx([2, 2], [ka, ka], _feat(seen_mm, {0: ra}), mm=mm_ok))
    assert seen_mm == [[0]] and out_mm.rows() == ra + ra

    base = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 2),
        "video_grid_thw": _Tensor([[2, 2, 2]] * 2),
    }
    fallbacks = [
        _vctx([2], [ka], _forbid),
        _vctx([2, 2], [ka, ka], _forbid, health=True),
        _vctx([2, 2], None, _forbid),
        _vctx([2, 2], [ka, ka], _forbid, mm=NS(mm_items=[object()])),
        _vctx(
            [2, 2], [ka, ka], _forbid, mm={**base, "local_video_grid_thw": _Tensor([[2, 2, 2]] * 2)}
        ),
        _vctx(
            [2, 2],
            [ka, ka],
            _forbid,
            mm={**base, "second_per_grid_ts": _Tensor([1.0], dtype="f32")},
        ),
        _vctx([2, 2], [ka, ka], lambda _b: _Tensor([[1.0] * 4], dev=_Dev("cuda", 0))),
    ]
    for c in fallbacks:
        assert await _go(_enc(), c) == "original"
    assert len(orig_calls) == 3 + len(fallbacks)
    with pytest.raises(ValueError, match="non-scalar"):
        await _go(_enc(), _vctx([2, 2], [ka, ka], lambda _b: NS(shape=(), device=_Dev("cuda", 0))))


@pytest.mark.asyncio
async def test_video_tp2_lockstep_barrier_and_item_cache_zero_coordination(monkeypatch):
    """TP=2 coordinates decisions and prep barriers so follower failures never strand collectives."""
    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))
    kv1, kv2 = _key(20), _key(21)
    rv1, orig_ranks = [[1.0] * 4, [2.0] * 4], []

    async def _orig(enc, _c, *, keep_on_gpu=False):
        orig_ranks.append(enc.rank)
        return f"orig-{enc.rank}"

    async def _go(enc, ctx):
        return await epd_encoder.cached_compute_direct_embedding(_orig, enc, ctx, keep_on_gpu=True)

    # 1. Startup negotiation at ITEM_CACHE_MB=0 keeps _smg_tp_cpu_sync=None while preserving
    # _smg_tp_video_cpu_sync for Gloo-coordinated video dedup.
    cpu_g = object()
    tp_g = NS(cpu_group=cpu_g, world_size=2, ranks=[0, 1])
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    _install_torch(
        monkeypatch,
        dist=NS(
            is_initialized=lambda: True,
            get_world_size=lambda: 2,
            get_backend=lambda: "gloo",
            broadcast=lambda *_a, **_kw: None,
            all_reduce=lambda *_a, **_kw: None,
            all_gather_object=lambda out, local, **_kw: out.__setitem__(
                slice(None), [(0, True, False, False), (1, True, False, False)]
            ),
        ),
    )
    e_init0 = NS(
        rank=0,
        tp_size=2,
        _smg_tp_group=tp_g,
        preprocessor=NS(
            process_batch_mm_items=lambda *_: None,
            get_num_patches=lambda *_: 1,
            supports_modality=lambda *_: True,
            preproc_executor=NS(submit=lambda *_: None),
        ),
    )
    epd_encoder.install_bridge(e_init0, "smg-image-grid-v1", 64 << 20)
    assert e_init0._smg_item_cache_budget_bytes == 0
    assert e_init0._smg_tp_cpu_sync is None
    assert e_init0._smg_tp_video_cpu_sync == (cpu_g, 0)

    # 2. Coordinated TP=2 execution with broadcast + all_reduce pre-forward barrier.
    import threading

    hist = []
    sync, pool, vit = (cpu_g, 0), _fake_pool(), {0: [], 1: []}
    # Simulate ITEM_CACHE_MB=0 where _smg_tp_cpu_sync is None and _smg_tp_video_cpu_sync is active.
    e0 = _enc(rank=0, tp=2, sync=None, video_sync=sync, pool=pool, fused=True, budget=0)
    e1 = _enc(rank=1, tp=2, sync=None, video_sync=sync, budget=0)

    async def _run_pair(enc0, ctx0, enc1, ctx1):
        b_bar, r_bar = threading.Barrier(2), threading.Barrier(2)
        b_shared, r_shared, rank_tls = [None], [0, 0], threading.local()

        def _dispatch_bcast(tensor, src=0, group=None):
            assert group is cpu_g and src == 0
            if rank_tls.rank == 0:
                b_shared[0] = list(tensor)
                hist.append(list(tensor))
            b_bar.wait(timeout=2.0)
            if rank_tls.rank != 0:
                tensor[:] = b_shared[0]

        def _dispatch_reduce(tensor, group=None):
            assert group is cpu_g
            r_shared[rank_tls.rank] = int(tensor[0].item())
            r_bar.wait(timeout=2.0)
            tensor[0] = r_shared[0] + r_shared[1]

        _install_torch(monkeypatch, dist=NS(broadcast=_dispatch_bcast, all_reduce=_dispatch_reduce))

        def _worker(rank, enc, ctx):
            rank_tls.rank = rank
            try:
                return ("ok", asyncio.run(_go(enc, ctx)))
            except BaseException as exc:
                return ("err", exc)

        return await asyncio.gather(
            asyncio.to_thread(_worker, 0, enc0, ctx0),
            asyncio.to_thread(_worker, 1, enc1, ctx1),
        )

    # Non-prefix fused [V1, V1, V2] with video_timestamps on both ranks exercises follower re-slice.
    rv2 = [[3.0] * 4]
    tp_vts = [[0.25, 1.25], [0.25, 1.25], [0.5]]
    tp_mm0 = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 3),
        "video_grid_thw": _Tensor([[2, 2, 2], [2, 2, 2], [1, 2, 2]]),
        "video_timestamps": list(tp_vts),
    }
    tp_mm1 = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 3),
        "video_grid_thw": _Tensor([[2, 2, 2], [2, 2, 2], [1, 2, 2]]),
        "video_timestamps": list(tp_vts),
    }
    rids, r1_in = ("tv1", "tv2", "tv3"), []
    c0 = _vctx(
        [2, 2, 1],
        [kv1, kv1, kv2],
        _feat(vit[0], {0: rv1, 2: rv2}, dev=_Dev("cuda", 0)),
        mm=tp_mm0,
        rid="tv1",
        rids=rids,
        ipr=[1, 1, 1],
        aux={"video_timestamps": list(tp_vts)},
    )
    c1 = _vctx(
        [2, 2, 1],
        None,
        _feat(vit[1], {0: rv1, 2: rv2}, dev=_Dev("cuda", 1), seen_mm=r1_in),
        mm=tp_mm1,
        rid="tv1",
        rids=rids,
        ipr=[1, 1, 1],
        aux={"video_timestamps": list(tp_vts)},
    )
    (s0, o0), (s1, o1) = await _run_pair(e0, c0, e1, c1)
    assert s0 == "ok" and s1 == "ok" and o1 is None and isinstance(o0, epd_encoder._PrestagedBatch)
    assert [s.rows() for s in o0.slots] == [rv1, rv1, rv2]
    assert vit == {0: [[0, 2]], 1: [[0, 2]]} and hist[-1] == [1, 1, 0, 1]
    assert (
        r1_in[0]["video_timestamps"] == [[0.25, 1.25], [0.5]]
        and tp_mm1["video_timestamps"] == tp_vts
    )

    # Distinct videos broadcast FALLBACK so both ranks run original.
    res_fb = await _run_pair(
        e0, _vctx([2, 1], [kv1, kv2], _forbid), e1, _vctx([2, 1], None, _forbid)
    )
    assert res_fb == [("ok", "orig-0"), ("ok", "orig-1")] and hist[-1] == [0, 0, 0]

    # Follower timing-slice OOM (MemoryError) fails BOTH ranks at the pre-forward barrier
    # so rank 0 NEVER enters get_feature_fn (zero stranded NCCL collectives).
    class _OomSpg(_Tensor):
        def __getitem__(self, idx):
            if isinstance(idx, list):
                raise MemoryError("rank-1 timing slice oom")
            return super().__getitem__(idx)

    mm_r0 = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 2),
        "video_grid_thw": _Tensor([[2, 2, 2]] * 2),
        "second_per_grid_ts": _Tensor([1.0, 1.0], dtype="f32"),
    }
    mm_r1 = {
        "pixel_values_videos": _Tensor([[1.0] * 4] * 2),
        "video_grid_thw": _Tensor([[2, 2, 2]] * 2),
        "second_per_grid_ts": _OomSpg([1.0, 1.0], dtype="f32"),
    }
    (s_r0, err_r0), (s_r1, err_r1) = await _run_pair(
        e0,
        _vctx([2, 2], [kv1, kv1], _forbid, mm=mm_r0),
        e1,
        _vctx([2, 2], None, _forbid, mm=mm_r1),
    )
    assert s_r0 == "err" and isinstance(err_r0, ValueError) and "peer rank" in str(err_r0)
    assert s_r1 == "err" and isinstance(err_r1, MemoryError) and "timing slice oom" in str(err_r1)

    # Rank-0 prep failure broadcasts _TP_CACHE_ERROR so follower raises instead of hanging.
    class _Explode(list):
        def __getitem__(self, _i):
            raise RuntimeError("key access failed")

    bad0 = _vctx([2, 2], [kv1, kv1], _forbid)
    bad0.preprocess_result._smg_item_keys = _Explode([kv1, kv1])
    (sr0, er0), (sr1, er1) = await _run_pair(e0, bad0, e1, _vctx([2, 2], None, _forbid))
    assert sr0 == "err" and isinstance(er0, RuntimeError) and hist[-1] == [2, 0, 0]
    assert sr1 == "err" and isinstance(er1, ValueError) and "preparation failed" in str(er1)

    # Without CPU sync (Gloo unavailable), TP > 1 falls back symmetrically to original.
    _install_torch(monkeypatch)
    orig_ranks.clear()
    e0_no = _enc(rank=0, tp=2, sync=None, video_sync=None)
    e1_no = _enc(rank=1, tp=2, sync=None, video_sync=None)
    assert await _go(e0_no, _vctx([2, 2], [kv1, kv1], _forbid)) == "orig-0"
    assert await _go(e1_no, _vctx([2, 2], None, _forbid)) == "orig-1"
    assert orig_ranks == [0, 1]

    # Feature token-count mismatch at TP=2 raises symmetrically on both ranks.
    bad_feat = lambda _b: _Tensor([[0.0] * 4], dev=_Dev("cuda", 0))  # noqa: E731
    (sm0, em0), (sm1, em1) = await _run_pair(
        e0, _vctx([2, 2], [kv1, kv1], bad_feat), e1, _vctx([2, 2], None, bad_feat)
    )
    assert sm0 == sm1 == "err" and isinstance(em0, ValueError) and isinstance(em1, ValueError)
    assert "TP video embedding token count mismatch" in str(em0) and "mismatch" in str(em1)
