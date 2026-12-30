"""Tests for rank-0-only per-item embedding caching and lockstep sync on TP > 1 encoders."""

import gc
import sys
import threading
import weakref
from collections import namedtuple
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_encoder

_Dev = namedtuple("_Dev", ("type", "index"))


def _dev(arg="cuda:0"):
    if isinstance(arg, _Dev):
        return arg
    if isinstance(arg, str):
        parts = arg.split(":")
        return _Dev(parts[0], int(parts[1]) if len(parts) > 1 else None)
    return _Dev("cpu", None)


class _U8:
    def __init__(self, n):
        self._v = [0] * n
        self.dtype, self.shape = "uint8", (n,)

    def __getitem__(self, i):
        return SimpleNamespace(item=lambda v=self._v[i]: v)

    def __setitem__(self, i, v):
        self._v[i] = int(v) & 0xFF


class _Tensor:
    """Minimal 2D embedding / 1D pixel stand-in supporting copy_, cpu, reshape, and numpy."""

    def __init__(self, rows=None, *, dev="cuda:0", dtype="bfloat16", cols=4, shape=None, nb=None):
        self._rows = [list(r) for r in rows] if rows is not None else None
        self.device, self.dtype = _dev(dev), dtype
        self.shape = tuple(shape) if shape is not None else (len(self._rows), cols)
        self.ndim, self._nb, self.cpu_calls = len(self.shape), nb, 0

    def element_size(self):
        return 4 if self.dtype == "float32" else 2

    def numel(self):
        return (
            self.shape[0] * self.shape[1]
            if self._rows is not None
            else self._nb // self.element_size()
        )

    @property
    def nbytes(self):
        return self._nb if self._nb is not None else self.numel() * self.element_size()

    def is_contiguous(self):
        return True

    def is_pinned(self):
        return False

    def contiguous(self):
        return self

    def detach(self):
        return self

    def view(self, *_a):
        return self

    def numpy(self):
        return bytearray(self.nbytes)

    def reshape(self, *sh):
        if len(sh) == 1 and isinstance(sh[0], (list, tuple)):
            ns = tuple(sh[0])
        elif sh == (-1,):
            ns = (self.nbytes // self.element_size(),)
        else:
            ns = tuple(sh)
        return _Tensor(self._rows, dev=self.device, dtype=self.dtype, shape=ns, nb=self._nb)

    def cpu(self):
        self.cpu_calls += 1
        return _Tensor(self._rows, dev=_Dev("cpu", None), dtype=self.dtype, cols=self.shape[1])

    def to(self, device="cpu", **_kw):
        return (
            self.cpu()
            if device == "cpu" or getattr(device, "type", None) == "cpu"
            else _Tensor(self._rows, dev=device, dtype=self.dtype, cols=self.shape[1])
        )

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return self._rows[key]
        s, e, _ = key.indices(self.shape[0])
        if self._rows is not None:

            def _copy(src, non_blocking=False):
                self._rows[s:e] = [list(r) for r in src._rows]
                return self

            return SimpleNamespace(copy_=_copy)
        rows = max(0, e - s)
        nb = rows * (self.nbytes // max(1, self.shape[0]))
        return _Tensor(dev=self.device, dtype=self.dtype, shape=(rows, *self.shape[1:]), nb=nb)

    def copy_(self, src, non_blocking=False):
        self._rows[:] = [list(r) for r in src._rows]
        return self


class _Grid:
    def __init__(self, rows):
        self._rows = [list(r) for r in rows]
        self.dtype, self.ndim, self.shape = "int64", 2, (len(self._rows), 3)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, idx):
        return _Grid([self._rows[i] for i in idx]) if isinstance(idx, list) else self._rows[idx]

    def tolist(self):
        return [list(r) for r in self._rows]


def _fake_torch(
    monkeypatch,
    *,
    broadcast=None,
    all_gather_object=None,
    is_initialized=False,
    world_size=2,
    backend="nccl",
    new_group=None,
    destroy_process_group=None,
    gloo_available=True,
):
    def _split(t, sizes, dim=0):
        out, off = [], 0
        for sz in sizes:
            out.append(_Tensor(t._rows[off : off + sz], dev=t.device, cols=t.shape[1]))
            off += sz
        return tuple(out)

    def _empty(shape, dtype="bfloat16", device=None):
        d = device or _Dev("cpu", None)
        if isinstance(shape, int):
            return _Tensor([[0.0] * 4 for _ in range(shape)], dev=d)
        if len(shape) == 1:
            return _Tensor(dev=d, dtype=dtype, shape=shape, nb=0)
        return _Tensor([[0.0] * shape[1] for _ in range(shape[0])], dev=d, cols=shape[1])

    def _cat(ts, dim=0):
        t0 = ts[0]
        if isinstance(t0, _Grid):
            return _Grid([r for t in ts for r in t._rows])
        if t0._rows is None:
            sh = (sum(t.shape[0] for t in ts), *t0.shape[1:])
            return _Tensor(dev=t0.device, dtype=t0.dtype, shape=sh, nb=sum(t.nbytes for t in ts))
        return _Tensor([r for t in ts for r in t._rows], dev=t0.device, cols=t0.shape[1])

    def _require_init(val):
        def _fn():
            if not is_initialized:
                raise ValueError("Default process group has not been initialized")
            return val

        return _fn

    dist_ns = SimpleNamespace(
        is_initialized=lambda: bool(is_initialized),
        get_world_size=_require_init(world_size),
        get_backend=_require_init(backend),
        is_gloo_available=lambda: bool(gloo_available),
    )
    if broadcast is not None:
        dist_ns.broadcast = broadcast
    if all_gather_object is not None:
        dist_ns.all_gather_object = all_gather_object
    if new_group is not None:
        dist_ns.new_group = new_group
    if destroy_process_group is not None:
        dist_ns.destroy_process_group = destroy_process_group
    fake = SimpleNamespace(
        Tensor=(_Tensor, _Grid, _U8),
        uint8="uint8",
        int64="int64",
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        contiguous_format="contiguous",
        distributed=dist_ns,
        zeros=lambda n, dtype="uint8": _U8(n),
        tensor=lambda rows, dtype=None: _Grid(rows),
        empty=_empty,
        cat=_cat,
        split=_split,
        frombuffer=lambda _b, dtype="float32", count=0, offset=0: _Tensor(
            dev="cpu", dtype=dtype, shape=(count,), nb=count * (4 if dtype == "float32" else 2)
        ),
        device=_dev,
        inference_mode=nullcontext,
        no_grad=nullcontext,
        get_device_module=lambda _t: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


class _TpBroadcastSim:
    """Two-rank Gloo CPU broadcast simulator verifying group, source, and lockstep length."""

    def __init__(self, group, src=0):
        self.group, self.src, self._buf, self.history = group, src, None, []

    def fn(self, rank):
        def _bcast(tensor, src=0, group=None):
            assert group is self.group and src == self.src
            if rank == 0:
                self._buf = list(tensor._v)
                self.history.append(list(tensor._v))
            else:
                assert self._buf is not None and len(tensor._v) == len(self._buf)
                tensor._v[:] = self._buf

        return _bcast


def _fake_pool():
    prestaged, dev = {}, _Dev("cuda", 0)

    def _alloc(_nb):
        def _sh(sh):
            return _Tensor([[0.0] * sh[1] for _ in range(sh[0])], dev=dev, cols=sh[1])

        view = SimpleNamespace(view=lambda _d: SimpleNamespace(reshape=_sh))
        return (view, 0x1000 + len(prestaged) * 0x100, len(prestaged))

    return SimpleNamespace(
        device=dev,
        prestaged=prestaged,
        has_prestaged=lambda rid: rid in prestaged,
        discard_prestaged=lambda rid: prestaged.pop(rid, None),
        release=lambda _sid: None,
        try_alloc=_alloc,
        acquire_lease=lambda sid, event=None: SimpleNamespace(
            _slot_id=sid, disarm=lambda: None, release_now=lambda: None
        ),
        register_prestaged=lambda out, *_a, req_id, **_kw: prestaged.__setitem__(req_id, out),
    )


def _tp_enc(rank, *, group=None, sync=None, budget=0, cache=None, pool=None, native=None):
    pre = SimpleNamespace(
        process_batch_mm_items=lambda *a, **kw: None,
        get_num_patches=lambda r, _m: int(r[0]) * int(r[1]) * int(r[2]),
        supports_modality=lambda _m: True,
        preproc_executor=SimpleNamespace(submit=lambda *a, **kw: None),
    )
    return SimpleNamespace(
        rank=rank,
        tp_size=2,
        server_args=SimpleNamespace(tp_size=2),
        device=_Dev("cuda", rank),
        gpu_id=rank,
        _smg_tp_size=2,
        _smg_tp_group=group,
        _smg_tp_cpu_sync=sync,
        _smg_item_cache_budget_bytes=budget if rank == 0 else 0,
        _smg_item_cache=cache if rank == 0 else None,
        _smg_mooncake_staging_pool=pool if rank == 0 else None,
        _smg_fused_prestaging_enabled=(rank == 0 and pool is not None),
        _item_embedding_cache=native,
        cache_namespace="sha256:" + "a" * 64,
        batch_encode=lambda *a, **kw: None,
        encode_request=lambda *a, **kw: None,
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
        preprocessor=pre,
    )


def _batch(tokens, h=None):
    b = {
        "pixel_dtype": "float32",
        "pixel_shape": [4, 1],
        "pixel_offset": 0,
        "pixel_nbytes": 16,
        "grid_thw": [[1, 2, 2]],
        "placeholder_lengths": [tokens],
    }
    return {**b, "item_hashes": [h]} if h is not None else b


def _hit_art(keys, tokens, **extra):
    g = [[1, 2, 2]] * len(keys)
    return {"kind": "cache_hit", "item_keys": keys, "grid_thw": g, "token_counts": tokens, **extra}


def _part_art(keys, tokens, batches, **extra):
    base = {"kind": "partial_cache_hit", "hit_indices": [0], "miss_indices": [1]}
    meta = {"item_keys": keys, "grid_thw": [[1, 2, 2]] * len(keys), "token_counts": tokens}
    return {**base, **meta, "shm_name": None, "shm_nbytes": 0, "batches": batches, **extra}


def _v2_req(rid, art, n=1):
    return {"req_id": rid, "mm_items": [{epd_encoder.ARTIFACT_V2_KEY: art}, *([None] * (n - 1))]}


def _preproc(tokens, *, keys=None, pinned=None, pix_idx=None, rids=None, has_hit=False):
    mm_grid = _Grid([[1, 2, 2]] * len(pix_idx)) if pix_idx is not None else None
    mm = {"pixel_values": None, "image_grid_thw": mm_grid}
    ns = SimpleNamespace(
        token_counts=list(tokens), grid_thw=_Grid([[1, 2, 2]] * len(tokens)), mm_inputs=mm
    )
    for k, v in (
        ("_smg_item_keys", keys),
        ("_smg_pinned_embeddings", pinned),
        ("_smg_pixel_item_indices", pix_idx),
        ("_smg_batch_rids", rids),
    ):
        if v is not None:
            setattr(ns, k, v)
    if has_hit:
        ns._smg_has_cache_hit = True
    return ns


def _ctx(pre, *, rid="r", num_items=None, ipr=None, feat=None):
    n = len(pre.token_counts) if num_items is None else num_items
    return SimpleNamespace(
        req_id=rid,
        is_health_check=False,
        modality=SimpleNamespace(name="IMAGE"),
        num_items=n,
        items_per_req=ipr or [n],
        mm_feature=None,
        preprocess_result=pre,
        get_feature_fn=feat or (lambda _items: pytest.fail("unexpected ViT call")),
    )


async def _run_pair(monkeypatch, ch, orig, e0, c0, e1, c1, *, keep_on_gpu=True):
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    o0 = await epd_encoder.cached_compute_direct_embedding(orig, e0, c0, keep_on_gpu=keep_on_gpu)
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    o1 = await epd_encoder.cached_compute_direct_embedding(orig, e1, c1, keep_on_gpu=keep_on_gpu)
    return o0, o1


def _run_concurrent_install(enc0, enc1, *, timeout=5.0):
    """Run ``install_bridge`` concurrently on two ranks; return ``(err0, err1)``."""
    errs = [None, None]

    def _worker(idx, enc):
        try:
            epd_encoder.install_bridge(enc, "smg-image-grid-v1", 64 << 20)
        except BaseException as exc:
            errs[idx] = exc

    threads = [
        threading.Thread(target=_worker, args=(0, enc0), daemon=True),
        threading.Thread(target=_worker, args=(1, enc1), daemon=True),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
        assert not t.is_alive(), "TP install_bridge deadlocked across ranks"
    return errs[0], errs[1]


def _make_all_gather_barrier(world_size=2, *, seen_groups=None):
    """Return a real barrier-synchronized ``all_gather_object`` stand-in."""
    barrier = threading.Barrier(world_size, timeout=5.0)
    slots = [None] * world_size

    def _all_gather_object(out, obj, group=None):
        if seen_groups is not None:
            seen_groups.append(group)
        slots[obj[0]] = obj
        barrier.wait()
        out[:] = list(slots)
        barrier.wait()

    return _all_gather_object


def test_tp2_install_bridge_allocates_item_cache_only_on_rank0_and_zero_on_followers(monkeypatch):
    """Rank 0 allocates the configured cache on TP=2; followers allocate 0 bytes and agree at startup."""
    cpu_g = object()
    tp_g = SimpleNamespace(cpu_group=cpu_g, world_size=2, ranks=[0, 1])
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "32")

    def _install_pair(e0, e1, *, backend="nccl", track_gloo=False, gloo_available=True):
        del e0._smg_tp_cpu_sync, e1._smg_tp_cpu_sync
        gloo_groups, destroyed, seen_groups = [], [], []

        def _new_group(*, backend):
            assert backend == "gloo"
            g = object()
            gloo_groups.append(g)
            return g

        _fake_torch(
            monkeypatch,
            broadcast=lambda *_a, **_kw: pytest.fail("startup must use all_gather_object"),
            all_gather_object=_make_all_gather_barrier(2, seen_groups=seen_groups),
            is_initialized=True,
            world_size=2,
            backend=backend,
            new_group=_new_group,
            destroy_process_group=destroyed.append,
            gloo_available=gloo_available,
        )
        errs = _run_concurrent_install(e0, e1)
        if track_gloo and backend != "gloo" and gloo_available:
            assert len(gloo_groups) == 2 and len(destroyed) == 2
            assert set(seen_groups) == set(gloo_groups) and set(destroyed) == set(gloo_groups)
        elif backend == "gloo":
            assert gloo_groups == [] and destroyed == [] and seen_groups == [None, None]
        elif not gloo_available:
            assert gloo_groups == [] and destroyed == [] and seen_groups == []
        return errs

    # 1. Primary runtime_context.get_parallel().tp_group resolution uses a temporary Gloo group.
    rt_ctx = SimpleNamespace(get_parallel=lambda: SimpleNamespace(tp_group=tp_g))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", rt_ctx)
    e0, e1 = _tp_enc(0, native=object()), _tp_enc(1, native=object())
    assert _install_pair(e0, e1, track_gloo=True) == (None, None)

    assert e0._smg_item_cache_budget_bytes == 32 << 20 and e0._smg_tp_cpu_sync == (cpu_g, 0)
    assert isinstance(e0._smg_item_cache, epd_encoder.PerItemEmbeddingCache)
    assert e0._smg_req_pinned_embeddings == {} and e0._item_embedding_cache is None
    assert e0.preprocessor.rank == 0 and epd_encoder._active_item_cache(e0) is e0._smg_item_cache
    assert e0.preprocessor.pinned_embeddings_source is e0._smg_req_pinned_embeddings

    assert e1._smg_item_cache_budget_bytes == 0 and getattr(e1, "_smg_item_cache", None) is None
    assert e1._smg_tp_cpu_sync == (cpu_g, 0) and e1._item_embedding_cache is None
    assert e1.preprocessor.rank == 1 and e1.preprocessor.pinned_embeddings_source is None
    assert e1.preprocessor.identity_sink is None and epd_encoder._active_item_cache(e1) is None

    # 2. Legacy parallel_state.get_tp_group() fallback and default Gloo WORLD reuse (no new_group).
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.distributed.parallel_state",
        SimpleNamespace(get_tp_group=lambda: tp_g),
    )
    e_old0, e_old1 = _tp_enc(0), _tp_enc(1)
    assert _install_pair(e_old0, e_old1, backend="gloo") == (None, None)
    assert e_old0._smg_item_cache_budget_bytes == 32 << 20 and e_old0._smg_tp_cpu_sync == (cpu_g, 0)
    assert e_old1._smg_item_cache_budget_bytes == 0 and e_old1._smg_tp_cpu_sync == (cpu_g, 0)

    # 3. Budget=0 agrees at startup to disable per-batch sync; followers never read budget env.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    off0, off1 = _tp_enc(0, group=tp_g, native=object()), _tp_enc(1, group=tp_g, native=object())
    assert _install_pair(off0, off1, track_gloo=True) == (None, None)
    assert off0._smg_item_cache_budget_bytes == off1._smg_item_cache_budget_bytes == 0
    assert off0._smg_tp_cpu_sync is None and off1._smg_tp_cpu_sync is None
    assert off0._item_embedding_cache is not None and off1._item_embedding_cache is not None
    # Follower alone never reads the budget env even when it holds an invalid value.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "invalid-never-read-on-follower")
    f_only = _tp_enc(1, group=tp_g)
    del f_only._smg_tp_cpu_sync
    _fake_torch(monkeypatch, broadcast=lambda *_a, **_kw: pytest.fail("no broadcast"))
    epd_encoder.install_bridge(f_only, "smg-image-grid-v1", 64 << 20)
    assert f_only._smg_item_cache_budget_bytes == 0 and f_only._smg_tp_cpu_sync is None

    # 4. Mismatched TP group world_size latches cached None and preserves native cache.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "32")
    native, bad_g = object(), SimpleNamespace(cpu_group=cpu_g, world_size=4, ranks=[0, 1, 2, 3])
    e_bad0, e_bad1 = _tp_enc(0, group=bad_g, native=native), _tp_enc(1, group=bad_g)
    assert _install_pair(e_bad0, e_bad1) == (None, None)
    assert e_bad0._smg_item_cache_budget_bytes == 0 and e_bad0._smg_tp_cpu_sync is None
    assert (
        getattr(e_bad0, "_smg_item_cache", None) is None and e_bad0._item_embedding_cache is native
    )
    e_bad0._smg_tp_group = tp_g
    assert epd_encoder._resolve_tp_cpu_sync(e_bad0, 2) is None, "cached None must not re-probe"

    # 5. Asymmetric TP group availability agrees cleanly with all_gather_object, and disables
    # uniformly without blocking or broadcasting when no independent collective is available.
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", SimpleNamespace())
    for g0, g1 in ((tp_g, None), (None, tp_g)):
        n0, n1 = object(), object()
        a0, a1 = _tp_enc(0, group=g0, native=n0), _tp_enc(1, group=g1, native=n1)
        assert _install_pair(a0, a1, track_gloo=True) == (None, None)
        assert a0._smg_tp_cpu_sync is None and a1._smg_tp_cpu_sync is None
        assert a0._smg_item_cache_budget_bytes == a1._smg_item_cache_budget_bytes == 0
        assert a0._item_embedding_cache is n0 and a1._item_embedding_cache is n1

    for is_init, gather_fn, budgets in (
        (
            False,
            lambda *_a, **_kw: pytest.fail("must not gather when uninitialized"),
            ("64", "0", "not-a-number"),
        ),
        (True, None, ("64", "0")),
    ):
        for budget_str in budgets:
            monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", budget_str)
            _fake_torch(
                monkeypatch,
                broadcast=lambda *_a, **_kw: pytest.fail(
                    "must not broadcast when startup sync is unavailable"
                ),
                all_gather_object=gather_fn,
                is_initialized=is_init,
                new_group=lambda *, backend: pytest.fail(
                    "must not create group when startup sync is unavailable"
                ),
            )
            n0, n1 = object(), object()
            u0, u1 = _tp_enc(0, group=tp_g, native=n0), _tp_enc(1, group=None, native=n1)
            del u0._smg_tp_cpu_sync, u1._smg_tp_cpu_sync
            assert _run_concurrent_install(u0, u1) == (None, None)
            assert u0._smg_tp_cpu_sync is None and u1._smg_tp_cpu_sync is None
            assert u0._smg_item_cache_budget_bytes == u1._smg_item_cache_budget_bytes == 0
            assert u0._item_embedding_cache is n0 and u1._item_embedding_cache is n1

    # 5b. NCCL WORLD with is_gloo_available()=False uniformly skips TP group lookup and disables cache.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "0")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(
            get_parallel=lambda: (_ for _ in ()).throw(RuntimeError("rank0 getter failure"))
        ),
    )
    ng_n0, ng_n1 = object(), object()
    ng0, ng1 = _tp_enc(0, native=ng_n0), _tp_enc(1, group=tp_g, native=ng_n1)
    assert _install_pair(ng0, ng1, backend="nccl", gloo_available=False) == (None, None)
    assert ng0._smg_tp_cpu_sync is None and ng1._smg_tp_cpu_sync is None
    assert ng0._item_embedding_cache is ng_n0 and ng1._item_embedding_cache is ng_n1

    # 6. Rank-local getter exceptions and invalid rank-0 budget propagate across ranks cleanly.
    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "32")

    def _broken_parallel():
        raise RuntimeError("rank-local tp_group lookup failure")

    monkeypatch.setitem(
        sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=_broken_parallel)
    )
    b0, b1 = _tp_enc(0, group=tp_g), _tp_enc(1)
    err0, err1 = _install_pair(b0, b1, track_gloo=True)
    assert isinstance(err1, RuntimeError) and "lookup failure" in str(err1)
    assert isinstance(err0, RuntimeError) and "peer rank" in str(err0)

    monkeypatch.setenv("SMG_SGLANG_ENCODER_ITEM_CACHE_MB", "not-a-number")
    c0, c1 = _tp_enc(0, group=tp_g), _tp_enc(1, group=tp_g)
    err0, err1 = _install_pair(c0, c1, track_gloo=True)
    assert isinstance(err0, ValueError) and "SMG_SGLANG_ENCODER_ITEM_CACHE_MB" in str(err0)
    assert (
        isinstance(err1, RuntimeError)
        and not isinstance(err1, threading.BrokenBarrierError)
        and "peer rank" in str(err1)
    )

    # launch_runtime validates the shared budget before spawning follower processes, even when
    # torch.distributed is uninitialized and no startup gather collective is available.
    spawned = []
    _fake_torch(monkeypatch, is_initialized=False)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder",
        SimpleNamespace(
            runtime=SimpleNamespace(
                launch_encoder=lambda *_a, **_kw: None,
                launch_local_runtime=lambda *_a, **_kw: spawned.append(1),
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(publish=lambda *_a, **_kw: spawned.append(2)),
    )
    with pytest.raises(ValueError, match="SMG_SGLANG_ENCODER_ITEM_CACHE_MB"):
        epd_encoder.launch_runtime(SimpleNamespace(dp_size=1, nnodes=1, tp_size=2), max_active=4)
    assert spawned == [], "invalid budget must fail before spawning TP followers"


@pytest.mark.asyncio
async def test_tp2_native_execute_keeps_pinned_embeddings_off_zmq_artifact_and_accounts_cpu_staging(
    monkeypatch,
):
    """TP > 1 stores pinned hit tensors in a rank-0 side map so ZMQ never pickles embeddings."""
    cpu_g = object()
    tp_g = SimpleNamespace(cpu_group=cpu_g, world_size=2, ranks=[0, 1])
    _fake_torch(monkeypatch, broadcast=lambda *_a, **_kw: None)

    key0, key2 = b"\x11" * 32, b"\x33" * 32
    emb0, emb2 = _Tensor([[1.0] * 4] * 2, dev="cpu"), _Tensor([[3.0] * 4] * 3, dev="cpu")
    cache = epd_encoder.PerItemEmbeddingCache(4 << 20)
    cache.put(key0, emb0)
    cache.put(key2, emb2)
    dispatched, side_seen = [], []

    async def _fake_exec(enc, _sub, native, **_kw):
        rid = native["req_id"]
        dispatched.append(dict(native["mm_items"][0][epd_encoder.ARTIFACT_V2_KEY]))
        side_seen.append(list(enc._smg_req_pinned_embeddings.get(rid, ())))
        if rid == "r-fail":
            raise RuntimeError("injected pipeline error")
        enc._smg_req_item_identities[rid] = [key0.hex()]

    async def _noop(*_a, **_kw):
        return None

    for name, mod in (
        (
            "sglang.srt.disaggregation.encoder.runtime",
            SimpleNamespace(execute_encode_pipeline=_fake_exec),
        ),
        (
            "sglang.srt.disaggregation.encoder.server",
            SimpleNamespace(meta_registry=SimpleNamespace(publish=_noop)),
        ),
        (
            "sglang.srt.managers.req_types",
            SimpleNamespace(Modality=SimpleNamespace(from_str=str.lower)),
        ),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    enc = _tp_enc(0, group=tp_g, sync=(cpu_g, 0), budget=cache.max_bytes, cache=cache)
    enc.transfer_backend, enc._embedding_dims, enc._element_size = "zmq", {"image": 4}, 2
    enc._smg_req_item_identities, enc._smg_req_pinned_embeddings = {}, {}
    enc.abandon_request = enc.release_request = _noop
    enc.clear_abandoned_request = lambda _rid: None

    reserved = []
    backend = SimpleNamespace(encoder=enc, scheduler=SimpleNamespace())
    owner = epd_encoder.NativeEncoder(
        {"max_receivers": 2}, backend, reserve_cpu=lambda n: reserved.append(n) or object()
    )

    def _cmd(rid, art, tok=5, cnt=2):
        base = {"rid": rid, "prefill_host": "10.0.0.1", "remaining_ms": 5000, "modality": "image"}
        return {**base, "embedding_tokens": tok, "item_count": cnt, "artifact_v2": art}

    hit_art = _hit_art([key0.hex(), key2.hex()], [2, 3], pinned_embeddings=["must-not-leak"])
    rec_hit = await owner.execute(_cmd("r-hit", hit_art), b"")
    assert rec_hit["released"] is True and rec_hit["error"] is None
    assert rec_hit["cache_resident"] == [key0.hex()]
    assert "pinned_embeddings" not in dispatched[0] and side_seen[0] == [emb0, emb2]
    assert enc._smg_req_pinned_embeddings == {} and reserved == [160]

    part_art = _part_art([key0.hex()], [2], [{"grid_thw": [[1, 2, 2]]}])
    rec_part = await owner.execute(_cmd("r-part", part_art), b"miss-only")
    assert rec_part["released"] is True and "pinned_embeddings" not in dispatched[1]
    assert dispatched[1]["inline_pixels"] == b"miss-only" and side_seen[1] == [emb0]
    assert enc._smg_req_pinned_embeddings == {}

    rec_err = await owner.execute(_cmd("r-fail", _hit_art([key0.hex()], [2]), 2, 1), b"")
    assert rec_err["released"] is True and "injected pipeline error" in rec_err["error"]
    assert enc._smg_req_pinned_embeddings == {}
    enc._smg_req_pinned_embeddings["stale"] = [emb0]
    await epd_encoder._release_rank0_request(enc, "stale")
    assert "stale" not in enc._smg_req_pinned_embeddings


def test_tp2_materialize_batch_layout_parity_between_rank0_and_follower(monkeypatch):
    """Rank 0 and follower produce identical layout metadata without sending embeddings over ZMQ."""
    _fake_torch(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.preprocessor",
        SimpleNamespace(
            EncoderPreprocessResult=lambda mm_inputs, grid_thw, token_counts: SimpleNamespace(
                mm_inputs=mm_inputs, grid_thw=grid_thw, token_counts=token_counts
            )
        ),
    )

    emb0, emb1 = _Tensor([[1.0] * 4] * 2, dev="cpu"), _Tensor([[3.0] * 4] * 2, dev="cpu")
    key_a, key_b = "11" * 32, "22" * 32
    pinned_src, id_sink = {"r-hit": [emb0], "r-part": [emb1]}, {}
    orig = SimpleNamespace(
        get_num_patches=lambda r, _m: int(r[0]) * int(r[1]) * int(r[2]),
        get_num_tokens=lambda _r, _m: 2,
    )

    def _bridge(rank, **kw):
        return epd_encoder.RustPreprocessorBridge(
            orig, 1 << 20, stable_identity_ns=b"ns", rank=rank, tp_size=2, **kw
        )

    b0 = _bridge(
        0, identity_sink=id_sink, pinned_embeddings_source=pinned_src, item_cache_enabled=True
    )
    b1 = _bridge(1, item_cache_enabled=False)

    req_hit = _v2_req("r-hit", _hit_art([key_a], [2]))
    req_part = _v2_req(
        "r-part", _part_art([key_b], [2], [_batch(3, "cc" * 32)], inline_pixels=bytes(16)), n=2
    )
    comp = {"kind": "compact", "shm_name": None, "shm_nbytes": 0, "inline_pixels": bytes(16)}
    req_comp = _v2_req("r-comp", {**comp, "batches": [_batch(4)]})
    mod = SimpleNamespace(name="IMAGE")
    r0, ipr0 = b0._materialize_batch([req_hit, req_part, req_comp], mod)
    r1, ipr1 = b1._materialize_batch([req_hit, req_part, req_comp], mod)

    assert ipr0 == ipr1 == [1, 2, 1] and r0.token_counts == r1.token_counts == [2, 2, 3, 4]
    assert r0.grid_thw.tolist() == r1.grid_thw.tolist() == [[1, 2, 2]] * 4
    assert r0._smg_pixel_item_indices == r1._smg_pixel_item_indices == [2, 3]
    assert r0._smg_has_cache_hit is True and r1._smg_has_cache_hit is True
    assert r0._smg_pinned_embeddings == [emb0, emb1, None, None]
    assert not hasattr(r1, "_smg_pinned_embeddings") and set(id_sink) == {
        "r-hit",
        "r-part",
        "r-comp",
    }

    # Missing side-map entry defers error on TP=2 (broadcast later) and raises immediately on TP=1.
    pinned_src.clear()
    err_r0, err_ipr0 = b0._materialize_batch([req_hit], mod)
    err_r1, err_ipr1 = b1._materialize_batch([req_hit], mod)
    assert err_ipr0 == err_ipr1 == [1] and err_r0.token_counts == err_r1.token_counts == [2]
    assert err_r0._smg_rank0_cache_error == "invalid managed cache_hit artifact layout"
    assert not hasattr(err_r0, "_smg_pinned_embeddings") and err_r1._smg_has_cache_hit is True
    tp1_bridge = epd_encoder.RustPreprocessorBridge(
        orig,
        1 << 20,
        stable_identity_ns=b"ns",
        rank=0,
        tp_size=1,
        pinned_embeddings_source=pinned_src,
        item_cache_enabled=True,
    )
    with pytest.raises(ValueError, match="invalid managed cache_hit artifact layout"):
        tp1_bridge._materialize_batch([req_hit], mod)

    # Fused cache-hit + keyless item also defers rank-0 validation on TP=2 for broadcast sync.
    b0_nokey = _bridge(0, pinned_embeddings_source={"r-hit": [emb0]}, item_cache_enabled=False)
    fk_r0, fk_ipr0 = b0_nokey._materialize_batch([req_hit, req_comp], mod)
    fk_r1, fk_ipr1 = b1._materialize_batch([req_hit, req_comp], mod)
    assert fk_ipr0 == fk_ipr1 == [1, 1] and fk_r0.token_counts == fk_r1.token_counts == [2, 4]
    assert "items lacking valid keys" in fk_r0._smg_rank0_cache_error and fk_r1._smg_has_cache_hit

    req_in = _v2_req("r-in", _hit_art([key_a], [2], pinned_embeddings=[emb0]))
    assert b0._materialize_batch([req_in], mod)[0]._smg_pinned_embeddings == [emb0]

    # DeepSeek-V4.1 partial_cache_hit materializes identical per-item mm_items on both ranks.
    class _V41Out(dict):
        def __init__(self, data, *, mm_items):
            super().__init__(data)
            self.mm_items = mm_items

    monkeypatch.setattr(epd_encoder, "_validate_deepseek_v41_batch", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        epd_encoder,
        "_build_deepseek_v41_mm_items",
        lambda px, g, tc, m, _v: [SimpleNamespace(mod=m, data=(list(r), t)) for r, t in zip(g, tc)],
    )
    vkw = dict(model_type="deepseek_v41", v41_vision=(14, 2), v41_output_cls=_V41Out)
    v0 = _bridge(
        0,
        identity_sink={},
        pinned_embeddings_source={"r-part": [emb0]},
        item_cache_enabled=True,
        **vkw,
    )
    v1 = _bridge(1, item_cache_enabled=False, **vkw)
    vr0, vipr0 = v0._materialize_batch([req_part], mod)
    vr1, vipr1 = v1._materialize_batch([req_part], mod)
    assert vipr0 == vipr1 == [2] and vr0._smg_pixel_item_indices == vr1._smg_pixel_item_indices == [
        1
    ]
    assert vr0._smg_pixel_mm_items[0].data == vr1._smg_pixel_mm_items[0].data == ([1, 2, 2], 3)
    assert vr0._smg_v41_output_cls is _V41Out and vr1._smg_v41_output_cls is _V41Out


@pytest.mark.asyncio
async def test_tp2_lockstep_full_hit_partial_hit_and_full_miss_with_async_d2h_and_prestaging(
    monkeypatch,
):
    """TP=2 ranks synchronize via CPU Gloo broadcast across full-miss, partial-hit, and full-hit."""
    cpu_g = object()
    tp_g = SimpleNamespace(cpu_group=cpu_g, world_size=2, ranks=[0, 1])
    ch, key0, key1 = _TpBroadcastSim(cpu_g), b"\x01" * 32, b"\x02" * 32
    cache, pool, offloaded = epd_encoder.PerItemEmbeddingCache(4 << 20), _fake_pool(), []
    cache.offload_misses = lambda elig, *_a: offloaded.append([k for k, _, _ in elig])

    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))
    d2h = (SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    monkeypatch.setattr(epd_encoder, "_prepare_d2h_copy_stream", lambda _e, _d: d2h)

    e0 = _tp_enc(0, group=tp_g, sync=(cpu_g, 0), budget=cache.max_bytes, cache=cache, pool=pool)
    e1, vit = _tp_enc(1, group=tp_g, sync=(cpu_g, 0)), {0: [], 1: []}

    async def _no_fb(*_a, **_kw):
        pytest.fail("managed TP=2 path must not fall back to original")

    def _feat(rank, rows_map, sink=None):
        def _fn(items):
            vit[rank].append(list(items))
            t = _Tensor([r for i in items for r in rows_map[i]], dev=_Dev("cuda", rank))
            if sink is not None:
                sink.append(t)
            return t

        return _fn

    async def _pair(c0, c1, *, keep_on_gpu=True):
        return await _run_pair(monkeypatch, ch, _no_fb, e0, c0, e1, c1, keep_on_gpu=keep_on_gpu)

    rows = {0: [[1.0] * 4, [2.0] * 4], 1: [[3.0] * 4, [4.0] * 4]}

    # 1. Full miss (Mooncake + ZMQ follower skip-.cpu()).
    p0, p1 = _preproc([2, 2], keys=[key0, key1], rids=("r-m",)), _preproc([2, 2], rids=("r-m",))
    o0, o1 = await _pair(
        _ctx(p0, rid="r-m", feat=_feat(0, rows)), _ctx(p1, rid="r-m", feat=_feat(1, rows))
    )
    assert o1 is None and o0._rows == [[1.0] * 4, [2.0] * 4, [3.0] * 4, [4.0] * 4]
    assert vit == {0: [[0, 1]], 1: [[0, 1]]} and ch.history[-1] == [1, 1, 1]
    assert offloaded == [[key0, key1]]

    ft = []
    oz0, oz1 = await _pair(
        _ctx(p0, rid="r-z", feat=_feat(0, rows)),
        _ctx(p1, rid="r-z", feat=_feat(1, rows, ft)),
        keep_on_gpu=False,
    )
    assert oz1 is None and oz0.device.type == "cpu" and ft[0].cpu_calls == 0

    # 2. Partial hit (hit=[0], miss=[1]): lockstep ViT on remapped miss [0]; rank 0 pre-stages.
    hit0 = _Tensor([[9.0] * 4, [8.0] * 4], dev="cpu")
    cache.put(key0, hit0)
    pp0 = _preproc(
        [2, 2], keys=[key0, key1], pinned=[hit0, None], pix_idx=[1], rids=("r-p",), has_hit=True
    )
    pp1 = _preproc([2, 2], pix_idx=[1], rids=("r-p",), has_hit=True)
    mr = {0: [[7.0] * 4, [6.0] * 4]}
    op0, op1 = await _pair(
        _ctx(pp0, rid="r-p", feat=_feat(0, mr)), _ctx(pp1, rid="r-p", feat=_feat(1, mr))
    )
    assert op1 is None and op0._rows == [[9.0] * 4, [8.0] * 4, [7.0] * 4, [6.0] * 4]
    assert (
        "r-p" in pool.prestaged and vit[0][-1] == vit[1][-1] == [0] and ch.history[-1] == [1, 0, 1]
    )

    # 3. Full hit fused multi-request batch: 0 ViT calls on both ranks, fused _PrestagedBatch on rank 0.
    hit1 = _Tensor([[5.0] * 4, [4.0] * 4], dev="cpu")
    cache.put(key1, hit1)
    vit_before = (len(vit[0]), len(vit[1]))
    ph0 = _preproc(
        [2, 2], keys=[key0, key1], pinned=[hit0, hit1], rids=("r-a", "r-b"), has_hit=True
    )
    ph1 = _preproc([2, 2], rids=("r-a", "r-b"), has_hit=True)
    oh0, oh1 = await _pair(_ctx(ph0, rid="r-a", ipr=[1, 1]), _ctx(ph1, rid="r-a", ipr=[1, 1]))
    assert (
        oh1 is None and isinstance(oh0, epd_encoder._PrestagedBatch) and oh0.rids == ("r-a", "r-b")
    )
    assert oh0.slots[0]._rows == hit0._rows and oh0.slots[1]._rows == hit1._rows
    assert (len(vit[0]), len(vit[1])) == vit_before and ch.history[-1] == [1, 0, 0]


@pytest.mark.asyncio
async def test_tp2_lockstep_fallback_and_rank0_error_never_deadlock_followers(monkeypatch):
    """Fallback, rank-0 lookup errors, sizing mismatches, and missing TP groups stay deadlock-free."""
    cpu_g = object()
    tp_g = SimpleNamespace(cpu_group=cpu_g, world_size=2, ranks=[0, 1])
    sync, ch, orig_ranks = (cpu_g, 0), _TpBroadcastSim(cpu_g), []

    async def _orig(enc, _c, *, keep_on_gpu=False):
        orig_ranks.append(enc.rank)
        return f"orig-{enc.rank}"

    e1 = _tp_enc(1, group=tp_g, sync=sync)

    # 1. Rank-0 budget=0 with active tp_sync broadcasts _TP_CACHE_FALLBACK (mode=0) to all ranks.
    c1 = _ctx(SimpleNamespace(token_counts=[2], mm_inputs={}, grid_thw=None))
    r0, r1 = await _run_pair(monkeypatch, ch, _orig, _tp_enc(0, group=tp_g, sync=sync), c1, e1, c1)
    assert (r0, r1) == ("orig-0", "orig-1") and orig_ranks == [0, 1] and ch.history[-1] == [0, 0]

    # 2. Rank-0 lookup OOM unpins keys, broadcasts _TP_CACHE_ERROR, and leaves no traceback cycle.
    unpinned = []

    class _OomSecond:
        max_bytes = 4096

        def __init__(self):
            self.n = 0

        def get(self, key, pin=False):
            self.n += 1
            if self.n == 1:
                return _Tensor([[1.0] * 4], dev="cpu")
            raise MemoryError("injected rank0 lookup OOM")

        def unpin_keys(self, keys):
            unpinned.extend(keys)

    e_err0 = _tp_enc(0, group=tp_g, sync=sync, budget=4096, cache=_OomSecond())
    e_err0._smg_reserve_cpu_bytes = lambda _n: object()
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        px = _Tensor([[0.0] * 4], dev="cpu")
        px_ref = weakref.ref(px)
        pre_oom = _preproc([1, 1], keys=[b"k0", b"k1"])
        pre_oom.mm_inputs["pixel_values"] = px
        del px
        c_oom = _ctx(pre_oom)
        del pre_oom
        with pytest.raises(MemoryError, match="injected rank0 lookup OOM"):
            await epd_encoder.cached_compute_direct_embedding(_orig, e_err0, c_oom)
        del c_oom
        assert px_ref() is None, "rank-0 preparation error must not retain preproc via frame cycle"
    finally:
        if gc_was_enabled:
            gc.enable()
    assert unpinned == [b"k0"] and ch.history[-1] == [2, 0, 0]
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    with pytest.raises(ValueError, match="rank 0 item cache preparation failed"):
        await epd_encoder.cached_compute_direct_embedding(_orig, e1, _ctx(_preproc([1, 1])))

    # 2b. Deferred rank-0 _materialize_batch validation error broadcasts _TP_CACHE_ERROR to follower.
    def_p0 = _preproc([2], has_hit=True)
    def_p0._smg_rank0_cache_error = "invalid managed cache_hit artifact layout"
    def_p1 = _preproc([2], has_hit=True)
    e_def0 = _tp_enc(
        0, group=tp_g, sync=sync, budget=4096, cache=epd_encoder.PerItemEmbeddingCache(4096)
    )
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    with pytest.raises(ValueError, match="invalid managed cache_hit artifact layout"):
        await epd_encoder.cached_compute_direct_embedding(_orig, e_def0, _ctx(def_p0))
    assert ch.history[-1] == [2, 0]
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    with pytest.raises(ValueError, match="rank 0 item cache preparation failed"):
        await epd_encoder.cached_compute_direct_embedding(_orig, e1, _ctx(def_p1))

    # 3. Missing TP CPU sync group: non-cache-hit falls back without collectives; partial-pixel raises.
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", SimpleNamespace())
    _fake_torch(monkeypatch, broadcast=lambda *_a, **_kw: pytest.fail("no broadcast"))
    e_ns = _tp_enc(0, budget=4096)
    assert await epd_encoder.cached_compute_direct_embedding(_orig, e_ns, c1) == "orig-0"
    with pytest.raises(ValueError, match="requires TP CPU sync group"):
        await epd_encoder.cached_compute_direct_embedding(
            _orig, e_ns, _ctx(_preproc([2], has_hit=True))
        )

    # 4. len(token_counts) > ctx.num_items sizes decision safely from len(token_counts).
    def ok_feat(items):
        return _Tensor([[1.0] * 4] * (2 * len(items)), dev="cuda:0")

    e_sz0 = _tp_enc(
        0, group=tp_g, sync=sync, budget=4096, cache=epd_encoder.PerItemEmbeddingCache(4096)
    )
    c_sz0 = _ctx(_preproc([2, 2], keys=[b"x" * 32, b"y" * 32]), num_items=1, feat=ok_feat)
    os0, os1 = await _run_pair(
        monkeypatch, ch, _orig, e_sz0, c_sz0, e1, _ctx(_preproc([2, 2]), num_items=1, feat=ok_feat)
    )
    assert os0.shape == (4, 4) and os1 is None and ch.history[-1] == [1, 1, 1]

    # 5. Post-ViT token count mismatch raises on TP > 1 without launching a one-sided original retry.
    hit_emb = _Tensor([[1.0] * 4] * 2, dev="cpu")
    pm0 = _preproc(
        [2, 4], keys=[b"a" * 32, b"b" * 32], pinned=[hit_emb, None], pix_idx=[1], has_hit=True
    )
    pm1 = _preproc([2, 4], pix_idx=[1], has_hit=True)

    def bad_feat(_items):
        return _Tensor([[0.0] * 4] * 3, dev="cuda:0")

    e_mm0 = _tp_enc(
        0, group=tp_g, sync=sync, budget=4096, cache=epd_encoder.PerItemEmbeddingCache(4096)
    )
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    with pytest.raises(ValueError, match="miss embedding token count mismatch"):
        await epd_encoder.cached_compute_direct_embedding(_orig, e_mm0, _ctx(pm0, feat=bad_feat))
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    with pytest.raises(ValueError, match="miss embedding token count mismatch"):
        await epd_encoder.cached_compute_direct_embedding(_orig, e1, _ctx(pm1, feat=bad_feat))

    # Asymmetric compact-batch mismatch in either direction never calls _orig on TP > 1.
    orig_before = len(orig_ranks)
    cm0, cm1 = _preproc([2], keys=[b"c" * 32]), _preproc([2])
    e_cm0 = _tp_enc(
        0, group=tp_g, sync=sync, budget=4096, cache=epd_encoder.PerItemEmbeddingCache(4096)
    )
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    out_cm0 = await epd_encoder.cached_compute_direct_embedding(
        _orig, e_cm0, _ctx(cm0, feat=lambda _it: _Tensor([[1.0] * 4] * 2, dev="cuda:0"))
    )
    assert out_cm0.shape == (2, 4)
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    with pytest.raises(ValueError, match="TP miss embedding token count mismatch"):
        await epd_encoder.cached_compute_direct_embedding(
            _orig, e1, _ctx(cm1, feat=lambda _it: _Tensor([[1.0] * 4], dev="cuda:1"))
        )
    _fake_torch(monkeypatch, broadcast=ch.fn(0))
    with pytest.raises(ValueError, match="TP miss embedding token count mismatch"):
        await epd_encoder.cached_compute_direct_embedding(
            _orig,
            e_cm0,
            _ctx(
                _preproc([2], keys=[b"d" * 32]), feat=lambda _it: _Tensor([[1.0] * 4], dev="cuda:0")
            ),
        )
    _fake_torch(monkeypatch, broadcast=ch.fn(1))
    assert (
        await epd_encoder.cached_compute_direct_embedding(
            _orig, e1, _ctx(cm1, feat=lambda _it: _Tensor([[1.0] * 4] * 2, dev="cuda:1"))
        )
        is None
    )
    assert len(orig_ranks) == orig_before, (
        "TP shape mismatch must never invoke local original retry"
    )
