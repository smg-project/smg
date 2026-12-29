"""Tests for same-batch image miss deduplication, pre-ViT in-flight D2H reuse, and TP lockstep."""

import asyncio
import logging
import sys
import threading
import time
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
from smg_grpc_servicer.sglang import epd_encoder
from smg_grpc_servicer.sglang.epd_item_cache import PerItemEmbeddingCache

_Dev = namedtuple("_Dev", ("type", "index"), defaults=(0,))


def _key(tag: int) -> bytes:
    return bytes([tag]) * 32


def _dev(spec) -> _Dev:
    if isinstance(spec, _Dev):
        return spec
    parts = str(spec).split(":")
    return _Dev(parts[0], int(parts[1]) if len(parts) > 1 else None)


class _U8(list):
    dtype = "uint8"

    def __init__(self, n: int):
        super().__init__([0] * n)

    def __getitem__(self, i):
        return NS(item=lambda v=list.__getitem__(self, i): v)

    def __setitem__(self, i, v):
        list.__setitem__(
            self, i, [int(x) & 0xFF for x in v] if isinstance(i, slice) else int(v) & 0xFF
        )


class _Grid(list):
    dtype, ndim = "int64", 2

    def __getitem__(self, idx):
        return (
            _Grid(list.__getitem__(self, i) for i in idx)
            if isinstance(idx, list)
            else list.__getitem__(self, idx)
        )


class _Tensor:
    """Minimal 2D embedding tensor supporting slice views, CPU transfer, and D2H callbacks."""

    dtype, ndim = "bfloat16", 2

    def __init__(self, rows, *, dev="cuda:0", on_to=None, s=0, e=None, view=False):
        self._rows = rows if view else [list(r) for r in rows]
        self._s, self._e = s, len(self._rows) if e is None else e
        self.device, self._on_to = _dev(dev), on_to
        self._cols = len(self._rows[0]) if self._rows else 4
        self.shape = (self._e - self._s, self._cols)
        self.nbytes = self.shape[0] * self.shape[1] * 2
        self.element_size, self.numel = (lambda: 2), (lambda: self.shape[0] * self.shape[1])
        self.is_contiguous, self.is_pinned = (lambda: True), (lambda: False)
        self.contiguous, self.record_stream = (lambda: self), (lambda _s: None)
        self.cpu = lambda: self.to("cpu", copy=True)
        self.clone = lambda: _Tensor(self.rows(), dev=self.device)
        self.detach = lambda: _Tensor(
            self._rows, dev=self.device, on_to=self._on_to, s=self._s, e=self._e, view=True
        )
        self.untyped_storage = lambda: NS(
            nbytes=lambda: len(self._rows) * self._cols * 2, data_ptr=lambda: id(self._rows)
        )

    def rows(self):
        return [list(r) for r in self._rows[self._s : self._e]]

    def to(self, device="cpu", copy=False, memory_format=None):
        if self._on_to is not None:
            self._on_to(self, device, copy, memory_format)
        return _Tensor(self.rows(), dev=device)

    def __getitem__(self, key):
        lo, hi, _ = key.indices(self.shape[0])
        return _Tensor(self._rows, dev=self.device, s=self._s + lo, e=self._s + hi, view=True)

    def copy_(self, src, non_blocking=False):
        self._rows[self._s : self._e] = src.rows()
        return self


def _install_torch(monkeypatch, *, broadcast=None):
    cuda = NS(
        Stream=lambda d: NS(device=d, wait_event=lambda _e: None, synchronize=None),
        Event=lambda: NS(record=lambda _s: None, synchronize=lambda: None),
        stream=lambda _s: nullcontext(),
        current_stream=lambda _d: NS(device=_Dev("cuda", 0)),
        set_device=lambda _i: None,
    )

    def _split(t, sizes, dim=0):
        out, off = [], t._s
        for sz in sizes:
            out.append(_Tensor(t._rows, dev=t.device, on_to=t._on_to, s=off, e=off + sz, view=True))
            off += sz
        return tuple(out)

    monkeypatch.setitem(
        sys.modules,
        "torch",
        NS(
            Tensor=(_Tensor, _Grid, _U8),
            uint8="uint8",
            int64="int64",
            bfloat16="bfloat16",
            contiguous_format="contiguous",
            cuda=cuda,
            distributed=NS(broadcast=broadcast) if broadcast is not None else NS(),
            zeros=lambda n, dtype="uint8": _U8(n),
            empty=lambda sh, dtype="bfloat16", device=None: _Tensor(
                [[0.0] * sh[1]] * sh[0], dev=device or "cpu"
            ),
            split=_split,
            device=lambda s, idx=None: (
                s if isinstance(s, _Dev) else _Dev(str(s).split(":")[0], idx)
            ),
            inference_mode=nullcontext,
            no_grad=nullcontext,
            get_device_module=lambda dt: cuda if dt == "cuda" else None,
        ),
    )


def _fake_pool(dev=_Dev("cuda", 0)):
    prestaged = {}

    def _alloc(_nb):
        v = NS(view=lambda _d: NS(reshape=lambda sh: _Tensor([[0.0] * sh[1]] * sh[0], dev=dev)))
        return v, 0x1000 + len(prestaged) * 0x100, len(prestaged)

    return NS(
        device=dev,
        prestaged=prestaged,
        has_prestaged=lambda rid: rid in prestaged,
        discard_prestaged=lambda rid: prestaged.pop(rid, None),
        release=lambda _sid: None,
        try_alloc=_alloc,
        acquire_lease=lambda sid, event=None: NS(_slot_id=sid, disarm=lambda: None),
        register_prestaged=lambda out, *_a, req_id, **_kw: prestaged.__setitem__(req_id, out),
    )


@contextmanager
def _open_cache(budget=4 << 20):
    cache, releases = PerItemEmbeddingCache(budget), []
    try:
        yield cache, releases
    finally:
        for rel in releases:
            rel.set()
        cache.close(wait=True)


def _enc(cache=None, *, rank=0, tp=1, sync=None, budget=4 << 20, pool=None, fused=False, res=None):
    return NS(
        rank=rank,
        tp_size=tp,
        server_args=NS(tp_size=tp),
        device=_Dev("cuda", rank),
        gpu_id=rank,
        _smg_tp_size=tp,
        _smg_tp_cpu_sync=sync,
        _smg_item_cache_budget_bytes=budget if rank == 0 else 0,
        _smg_item_cache=cache if rank == 0 else None,
        _smg_mooncake_staging_pool=pool if rank == 0 else None,
        _smg_fused_prestaging_enabled=bool(fused and rank == 0 and pool is not None),
        _smg_reserve_cpu_bytes=res,
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
    )


async def _no_fallback(*_a, **_kw):
    pytest.fail("managed cache path must not fall back to original")


async def _run(enc, tokens, keys=None, feat=None, *, gpu=True, rid="r0", ipr=None, **extra):
    grid = _Grid([[1, 2, 2]] * len(tokens))
    pix = extra.get("pix_idx")
    mm_grid = _Grid([[1, 2, 2]] * len(pix)) if pix is not None else grid
    pre = NS(
        token_counts=list(tokens),
        grid_thw=grid,
        mm_inputs={"pixel_values": None, "image_grid_thw": mm_grid},
    )
    for attr, val in (
        ("_smg_item_keys", keys),
        ("_smg_pinned_embeddings", extra.get("pinned")),
        ("_smg_pixel_item_indices", pix),
        ("_smg_batch_rids", tuple(extra["rids"]) if "rids" in extra else None),
    ):
        if val is not None:
            setattr(pre, attr, val if isinstance(val, tuple) else list(val))
    if extra.get("has_hit"):
        pre._smg_has_cache_hit = True
    ctx = NS(
        req_id=rid,
        is_health_check=False,
        modality=NS(name="IMAGE"),
        num_items=len(tokens),
        items_per_req=list(ipr) if ipr is not None else [len(tokens)],
        mm_feature=None,
        preprocess_result=pre,
        get_feature_fn=feat or (lambda _i: pytest.fail("unexpected ViT forward")),
    )
    return await epd_encoder.cached_compute_direct_embedding(
        _no_fallback, enc, ctx, keep_on_gpu=gpu
    )


def _feat(seen, rows_map, *, dev="cuda:0", on_to=None):
    def _fn(items):
        seen.append(list(items))
        rows = (
            [r for i in items for r in rows_map[i]]
            if isinstance(rows_map, dict)
            else rows_map * len(items)
        )
        return _Tensor(rows, dev=dev, on_to=on_to)

    return _fn


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pred(), "condition did not hold before timeout"


async def _run_while_blocked(cache, key, trigger, coro):
    task = asyncio.create_task(coro)
    deadline = time.monotonic() + 2.0
    while key not in cache._inflight_waiters:
        assert time.monotonic() < deadline, "timed out waiting for wait_inflight registration"
        await asyncio.sleep(0.005)
    trigger()
    return await asyncio.wait_for(task, timeout=2.0)


def _block_d2h(cache, releases, enc, key, rows):
    ent, rel, dev = threading.Event(), threading.Event(), _Dev("cuda", 0)
    releases.append(rel)
    d2h = epd_encoder._prepare_d2h_copy_stream(enc, dev)
    src = _Tensor(rows, dev=dev, on_to=lambda *_a: (ent.set(), rel.wait(2.0)))
    assert cache.offload_misses([(key, src, src.nbytes)], *d2h, dev, None) and ent.wait(2.0)
    return rel


class _TpBroadcastSim:
    def __init__(self, group, src=0):
        self.group, self.src, self._buf, self.history = group, src, None, []

    def fn(self, rank):
        def _bcast(tensor, src=0, group=None):
            assert group is self.group and src == self.src
            if rank == 0:
                self._buf = list(tensor)
                self.history.append(list(tensor))
            else:
                assert self._buf is not None and len(tensor) == len(self._buf)
                tensor[:] = self._buf

        return _bcast


@pytest.mark.asyncio
async def test_same_request_duplicate_image_misses_run_vit_once_and_fan_out(monkeypatch):
    """Duplicate cold-miss image keys run ViT once per unique key and fan out across all slots."""
    _install_torch(monkeypatch)
    metrics = {"files": [], "tokens": []}
    col = NS(
        observe_model_forward=lambda *_a, **_kw: None,
        record_cache_files=lambda h, t, **_kw: metrics["files"].append((h, t)),
        record_cache_tokens=lambda h, t, **_kw: metrics["tokens"].append((h, t)),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.disaggregation.encoder.server", NS(encoder_metrics_collector=col)
    )
    ka, kb = _key(1), _key(2)
    ra, rb = [[1.0] * 4, [2.0] * 4], [[3.0] * 4, [4.0] * 4, [5.0] * 4]

    # 1. Single request [A, B, A, A] with single-request Mooncake pre-staging.
    with _open_cache() as (cache, _):
        pool, seen = _fake_pool(), []
        out = await _run(
            _enc(cache, pool=pool),
            [2, 3, 2, 2],
            [ka, kb, ka, ka],
            _feat(seen, {0: ra, 1: rb}),
            rid="r1",
        )
        assert seen == [[0, 1]] and out.rows() == ra + rb + ra + ra and pool.prestaged["r1"] is out
        assert metrics == {"files": [(0, 4)], "tokens": [(0, 9)]}
        _wait_until(lambda: cache.contains(ka) and cache.contains(kb))

    # 2. CPU (ZMQ) path with [A, A] fans out instead of returning truncated unique output.
    with _open_cache() as (c_cpu, _):
        seen_cpu = []
        out_cpu = await _run(_enc(c_cpu), [2, 2], [ka, ka], _feat(seen_cpu, ra), gpu=False)
        assert seen_cpu == [[0]] and out_cpu.device.type == "cpu" and out_cpu.rows() == ra * 2

    # 3. Defensive identity guard: mismatched token counts never collapse (cold, cached, in-flight),
    # never promote wrong-sized LRU entries, never leak pins on shape error, and reject native pins.
    monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 1.0)
    with _open_cache() as (c_g, rels):
        seen_g, enc_g = [], _enc(c_g, res=lambda _n: object())
        out_g = await _run(enc_g, [2, 3], [ka, ka], _feat(seen_g, {0: ra, 1: rb}))
        assert seen_g == [[0, 1]] and out_g.shape == (5, 4) and not c_g._pinned_keys
        _wait_until(lambda: c_g.contains(ka))
        # Resident 2-row ka satisfies slot 0 only; slot 1 rejects shape mismatch and runs ViT.
        seen_res = []
        out_res = await _run(enc_g, [2, 3], [ka, ka], _feat(seen_res, {1: rb}))
        assert seen_res == [[1]] and out_res.rows() == ra + rb and not c_g._pinned_keys
        # Unpinned mismatch drops the stale 2-row entry on first probe so recompute replaces it.
        get_calls = []
        orig_get = c_g.get

        def _count_get(k, **kw):
            get_calls.append(k)
            return orig_get(k, **kw)

        monkeypatch.setattr(c_g, "get", _count_get)
        seen_rep = []
        out_rep = await _run(enc_g, [3], [ka], _feat(seen_rep, {0: rb}))
        assert seen_rep == [[0]] and out_rep.rows() == rb and get_calls == [ka]
        assert ka.hex() in c_g.drain_evictions()
        _wait_until(lambda: c_g.contains(ka) and c_g.get(ka).shape == (3, 4))
        monkeypatch.setattr(c_g, "get", orig_get)
        # Oversized entry (3 rows cached, item needs 2) is also dropped and recomputed.
        seen_big = []
        out_big = await _run(enc_g, [2], [ka], _feat(seen_big, {0: ra}))
        assert seen_big == [[0]] and out_big.rows() == ra and not c_g._pinned_keys
        # Shapeless entries are rejected by both PerItemEmbeddingCache.get and custom caches.
        ks = _key(4)
        shapeless = NS(shape=None, numel=lambda: 4, element_size=lambda: 2)
        c_g.put(ks, shapeless)
        assert c_g.get(ks, expected_rows=1) is None and not c_g.contains(ks)
        assert ks.hex() in c_g.drain_evictions()
        unpinned = []
        custom = NS(get=lambda _k, pin=False: shapeless, unpin_keys=unpinned.extend)
        assert epd_encoder._get_validated_cache_entry(
            custom, ks, can_pin=True, expected_rows=1
        ) is None and unpinned == [ks]
        # In-flight 2-row kc satisfies slot 0 after D2H only; slot 1 rejects mismatch and runs ViT.
        kc = _key(3)
        rel_c = _block_d2h(c_g, rels, enc_g, kc, ra)
        seen_inf = []
        out_inf = await _run_while_blocked(
            c_g, kc, rel_c.set, _run(enc_g, [2, 3], [kc, kc], _feat(seen_inf, {1: rb}))
        )
        assert seen_inf == [[1]] and out_inf.rows() == ra + rb and not c_g._pinned_keys

    # Shape access raising MemoryError never leaks an eviction pin on a full 1-entry cache.
    class _BrokenShape(_Tensor):
        fail_shape = False

        @property
        def shape(self):
            if self.fail_shape:
                raise MemoryError("shape access oom")
            return self._shape

        @shape.setter
        def shape(self, val):
            self._shape = val

    with _open_cache(8) as (c_oom, _):
        bad_t = _BrokenShape([[1.0] * 4], dev="cpu")
        bad_t.numel = lambda: 4
        c_oom.put(ka, bad_t)
        bad_t.fail_shape = True
        enc_oom = _enc(c_oom, budget=8, res=lambda _n: object())
        with pytest.raises(MemoryError, match="shape access oom"):
            await _run(enc_oom, [1], [ka])
        assert not c_oom._pinned_keys and c_oom.put(kb, _Tensor([[2.0] * 4], dev="cpu")) == 1


@pytest.mark.asyncio
async def test_fused_multi_request_duplicate_misses_and_partial_hit_prestage_each_request(
    monkeypatch,
):
    """Fused batches deduplicate shared misses across requests while pre-staging per-request slots."""
    _install_torch(monkeypatch)
    ka, kb, kh, kd = _key(10), _key(11), _key(12), _key(13)
    ra, rb, rh, rd = [[1.0] * 4, [2.0] * 4], [[3.0] * 4], [[9.0] * 4], [[7.0] * 4, [8.0] * 4]

    # 1. Fused [A, B] + [B, A] cold misses run ViT once for [A, B] and pre-stage both slots.
    with _open_cache() as (cache, _):
        pool, seen = _fake_pool(), []
        e = _enc(cache, pool=pool, fused=True)
        b = await _run(
            e,
            [2, 1, 1, 2],
            [ka, kb, kb, ka],
            _feat(seen, {0: ra, 1: rb}),
            rid="r1",
            rids=("r1", "r2"),
            ipr=[2, 2],
        )
        assert (
            seen == [[0, 1]]
            and isinstance(b, epd_encoder._PrestagedBatch)
            and b.rids == ("r1", "r2")
        )
        assert b.slots[0].rows() == ra + rb and b.slots[1].rows() == rb + ra
        assert pool.prestaged["r1"] is b.slots[0] and pool.prestaged["r2"] is b.slots[1]
        _wait_until(lambda: cache.contains(ka) and cache.contains(kb))

    # 2. Fused partial_cache_hit [Hit, Dup, Dup] + [Dup] remaps pixel indices and runs ViT once;
    # 3. Partial hit sharing a key with an already-pinned hit skips ViT on an open cache.
    with _open_cache() as (c2, _):
        p2, seen_p, emb_h = _fake_pool(), [], _Tensor(rh, dev="cpu")
        e2 = _enc(c2, pool=p2, fused=True)
        bp = await _run(
            e2,
            [1, 2, 2, 2],
            [kh, kd, kd, kd],
            _feat(seen_p, rd),
            rid="p1",
            rids=("p1", "p2"),
            ipr=[3, 1],
            pinned=[emb_h, None, None, None],
            pix_idx=[1, 2, 3],
            has_hit=True,
        )
        assert seen_p == [[0]] and isinstance(bp, epd_encoder._PrestagedBatch)
        assert bp.slots[0].rows() == rh + rd * 2 and bp.slots[1].rows() == rd
        _wait_until(lambda: c2.contains(kd))

        misses_before = c2.misses
        same = await _run(e2, [1, 1], [kh, kh], pinned=[emb_h, None], pix_idx=[1], has_hit=True)
        assert same.rows() == rh * 2 and c2.misses == misses_before


@pytest.mark.asyncio
async def test_inflight_d2h_reuse_skips_vit_and_promotes_partial_hits(monkeypatch):
    """Requests arriving during active off-loop D2H await publication and skip ViT forward."""
    _install_torch(monkeypatch)
    monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 1.0)
    ka, kb, kh, kp = _key(20), _key(21), _key(22), _key(23)
    ra, rb, rh = [[1.0] * 4, [2.0] * 4], [[3.0] * 4], [[8.0] * 4]

    with _open_cache() as (cache, rels):
        enc = _enc(cache, res=lambda _n: object())
        assert not cache._inflight
        ent, rel1 = threading.Event(), threading.Event()
        rels.append(rel1)
        await _run(enc, [2], [ka], _feat([], ra, on_to=lambda *_a: (ent.set(), rel1.wait(2.0))))
        assert ent.wait(2.0) and ka in cache._inflight

        # [ka, ka] arriving while ka is in-flight skips ViT with balanced eviction pins.
        reused = await _run_while_blocked(cache, ka, rel1.set, _run(enc, [2, 2], [ka, ka]))
        assert reused.rows() == ra * 2 and not cache._pinned_keys

        # Mixed in-flight hit + duplicate cold miss: awaits kh, runs ViT once for [kb, kb].
        r2 = _block_d2h(cache, rels, enc, kh, rh)
        seen_mix = []
        mixed = await _run_while_blocked(
            cache, kh, r2.set, _run(enc, [1, 1, 1], [kh, kb, kb], _feat(seen_mix, rb))
        )
        assert seen_mix == [[1]] and mixed.rows() == rh + rb * 2 and not cache._pinned_keys

        # Partial cache hit whose sole miss is in-flight promotes to full hit (0 ViT calls).
        r3 = _block_d2h(cache, rels, enc, kp, rb)
        coro = _run(
            enc, [1, 1], [kh, kp], pinned=[_Tensor(rh, dev="cpu"), None], pix_idx=[1], has_hit=True
        )
        assert (await _run_while_blocked(cache, kp, r3.set, coro)).rows() == rh + rb
        assert not cache._pinned_keys

    # Resident LRU hit is touched before waiting so an in-flight publish evicts older entries;
    # wrong-sized LRU head is NOT promoted, so pending publish evicts it instead of valid entries.
    with _open_cache(24) as (lru, rels):
        enc_lru = _enc(lru, budget=24)
        lru.put(ka, _Tensor(ra, dev="cpu"))  # 16 B (LRU head)
        lru.put(kb, _Tensor(rb, dev="cpu"))  # 8 B (MRU tail)
        r_lru = _block_d2h(lru, rels, enc_lru, kh, rh)  # 8 B pending
        both = await _run_while_blocked(lru, kh, r_lru.set, _run(enc_lru, [2, 1], [ka, kh]))
        assert both.rows() == ra + rh and lru.contains(ka) and lru.contains(kh)
        assert not lru.contains(kb)

    with _open_cache(24) as (lru2, rels):
        enc_lru2 = _enc(lru2, budget=24)
        lru2.put(kb, _Tensor(rb, dev="cpu"))  # 8 B wrong-sized (1 row, LRU head)
        lru2.put(ka, _Tensor(ra, dev="cpu"))  # 16 B valid (2 rows, MRU tail)
        r_lru2 = _block_d2h(lru2, rels, enc_lru2, kh, rh)  # 8 B pending
        seen_lru2, pre_vit_state = [], []

        def _feat_lru2(items):
            seen_lru2.append(list(items))
            pre_vit_state.append((lru2.contains(ka), lru2.contains(kb), lru2.contains(kh)))
            return _Tensor(ra)

        out_lru2 = await _run_while_blocked(
            lru2, kh, r_lru2.set, _run(enc_lru2, [2, 1], [kb, kh], _feat_lru2)
        )
        assert seen_lru2 == [[0]] and out_lru2.rows() == ra + rh
        assert pre_vit_state == [(True, False, True)]
        _wait_until(lambda: lru2.contains(kb) and lru2.inflight_bytes == 0)
        assert lru2.get(kb).rows() == ra and lru2.contains(kh)

    # Cancelling while awaiting in-flight D2H releases resident eviction pins and waiter entries.
    with _open_cache() as (c_can, rels):
        enc_can = _enc(c_can, res=lambda _n: object())
        c_can.put(ka, _Tensor(ra, dev="cpu"))
        _block_d2h(c_can, rels, enc_can, kp, rb)
        t_can = asyncio.create_task(_run(enc_can, [2, 1], [ka, kp]))
        deadline = time.monotonic() + 2.0
        while kp not in c_can._inflight_waiters:
            assert time.monotonic() < deadline
            await asyncio.sleep(0.005)
        assert c_can._pinned_keys == {ka: 1}
        t_can.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_can
        assert not c_can._pinned_keys and not c_can._inflight_waiters


@pytest.mark.asyncio
async def test_inflight_d2h_timeout_clear_and_eviction_fall_back_to_vit(monkeypatch, caplog):
    """Bounded D2H waits fall back cleanly to ViT on timeout, cache clear, or immediate eviction."""
    _install_torch(monkeypatch)
    monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 0.05)
    ka, kb, kc = _key(30), _key(31), _key(32)
    ra, rb, dev = [[1.0] * 4], [[2.0] * 4], _Dev("cuda", 0)

    # 1. Partial timeout: BOTH ka and kb start in flight; releasing only ka after waiter
    # registration exercises post-timeout re-probe (ka hits, kb times out and runs ViT).
    with _open_cache() as (cache, rels):
        enc = _enc(cache)
        a_ent, a_rel = threading.Event(), threading.Event()
        b_ent, b_rel = threading.Event(), threading.Event()
        rels.extend((a_rel, b_rel))
        d2h = epd_encoder._prepare_d2h_copy_stream(enc, dev)
        src_a = _Tensor(ra, dev=dev, on_to=lambda *_a: (a_ent.set(), a_rel.wait(2.0)))
        src_b = _Tensor(rb, dev=dev, on_to=lambda *_a: (b_ent.set(), b_rel.wait(2.0)))
        assert cache.offload_misses([(ka, src_a, 8), (kb, src_b, 8)], *d2h, dev, None)
        assert a_ent.wait(2.0)

        seen_to, t0 = [], time.monotonic()
        with caplog.at_level(logging.DEBUG, logger=epd_encoder.__name__):
            t_to = asyncio.create_task(_run(enc, [1, 1], [ka, kb], _feat(seen_to, rb)))
            deadline = time.monotonic() + 2.0
            while ka not in cache._inflight_waiters or kb not in cache._inflight_waiters:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.002)
            a_rel.set()
            assert b_ent.wait(2.0)
            out_to = await asyncio.wait_for(t_to, timeout=2.0)
        assert (time.monotonic() - t0) < 0.5 and seen_to == [[1]]
        assert out_to.rows() == ra + rb and not cache._inflight_waiters
        assert any("D2H wait timed out" in rec.message for rec in caplog.records)

        # 2. cache.clear() wakes waiter immediately well under 1.0 s timeout and falls back to ViT.
        monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 1.0)
        seen_clr, t_clr = [], time.monotonic()
        out_clr = await _run_while_blocked(
            cache, kb, cache.clear, _run(enc, [1], [kb], _feat(seen_clr, rb))
        )
        assert (time.monotonic() - t_clr) < 0.5 and out_clr.rows() == rb and seen_clr == [[0]]

    # 3. Post-publish eviction before probe falls back cleanly to ViT.
    monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 1.0)
    with _open_cache(8) as (tiny, rels):
        e_tiny = _enc(tiny, budget=8)
        ev_rel = _block_d2h(tiny, rels, e_tiny, ka, ra)
        orig_wait = tiny.wait_inflight

        async def _wait_then_evict(wait_keys, timeout=None):
            await orig_wait(wait_keys, timeout=timeout)
            assert tiny.put(kc, _Tensor(rb, dev="cpu")) == 1

        monkeypatch.setattr(tiny, "wait_inflight", _wait_then_evict)
        seen_ev = []
        out_ev = await _run_while_blocked(
            tiny, ka, ev_rel.set, _run(e_tiny, [1], [ka], _feat(seen_ev, ra))
        )
        assert out_ev.rows() == ra and seen_ev == [[0]]


@pytest.mark.asyncio
async def test_tp2_lockstep_dedup_inflight_d2h_and_rank0_wait_error(monkeypatch):
    """TP=2 ranks execute identical unique ViT indices and stay lockstep on D2H hits and errors."""
    cpu_g = object()
    sync, ch = (cpu_g, 0), _TpBroadcastSim(cpu_g)
    monkeypatch.setattr(epd_encoder, "_INFLIGHT_D2H_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(epd_encoder, "_prepare_device_sync", lambda _d: (None, None, lambda: None))

    ka, kb, kh, kc, kx = _key(40), _key(41), _key(42), _key(43), _key(44)
    ra, rb, rh = [[1.0] * 4, [2.0] * 4], [[3.0] * 4], [[9.0] * 4]
    with _open_cache() as (cache, rels):
        pool, vit = _fake_pool(), {0: [], 1: []}
        e0 = _enc(cache, rank=0, tp=2, sync=sync, pool=pool, fused=True)
        e1 = _enc(rank=1, tp=2, sync=sync)

        async def _pair(tokens, keys, f0, f1, **kw):
            _install_torch(monkeypatch, broadcast=ch.fn(0))
            o0 = await _run(e0, tokens, keys, f0, **kw)
            _install_torch(monkeypatch, broadcast=ch.fn(1))
            return o0, await _run(
                e1, tokens, None, f1, **{k: v for k, v in kw.items() if k != "pinned"}
            )

        # 1. Duplicate fused cold misses [A, B] + [A, B]: both ranks run ViT ONLY on [0, 1].
        ent, rel = threading.Event(), threading.Event()
        rels.append(rel)
        f0 = _feat(
            vit[0],
            {0: ra, 1: rb},
            dev=_Dev("cuda", 0),
            on_to=lambda *_a: (ent.set(), rel.wait(2.0)),
        )
        f1 = _feat(vit[1], {0: ra, 1: rb}, dev=_Dev("cuda", 1))
        o0, o1 = await _pair(
            [2, 1, 2, 1], [ka, kb, ka, kb], f0, f1, rid="t1", rids=("t1", "t2"), ipr=[2, 2]
        )
        assert o1 is None and isinstance(o0, epd_encoder._PrestagedBatch)
        assert o0.slots[0].rows() == ra + rb and o0.slots[1].rows() == ra + rb
        assert (
            vit == {0: [[0, 1]], 1: [[0, 1]]}
            and ch.history[-1] == [1, 1, 1, 0, 0]
            and ent.wait(2.0)
        )

        # 2. Next batch [A, B] hits in-flight D2H before broadcast -> 0 ViT calls on both ranks.
        _install_torch(monkeypatch, broadcast=ch.fn(0))
        oh0 = await _run_while_blocked(cache, ka, rel.set, _run(e0, [2, 1], [ka, kb]))
        _install_torch(monkeypatch, broadcast=ch.fn(1))
        assert await _run(e1, [2, 1]) is None and oh0.rows() == ra + rb
        assert ch.history[-1] == [1, 0, 0] and vit == {0: [[0, 1]], 1: [[0, 1]]}

        # 3. TP=2 partial_cache_hit with duplicate misses [Hit, C, C]: both ranks remap to [0].
        op0, op1 = await _pair(
            [1, 1, 1],
            [kh, kc, kc],
            _feat(vit[0], rb, dev=_Dev("cuda", 0)),
            _feat(vit[1], rb, dev=_Dev("cuda", 1)),
            pinned=[_Tensor(rh, dev="cpu"), None, None],
            pix_idx=[1, 2],
            has_hit=True,
        )
        assert op1 is None and op0.rows() == rh + rb * 2 and ch.history[-1] == [1, 0, 1, 0]
        assert vit[0][-1] == vit[1][-1] == [0]
        _wait_until(lambda: cache.contains(kc))

        # 4. Cancellation during rank-0 wait_inflight broadcasts _TP_CACHE_ERROR to followers.
        _block_d2h(cache, rels, e0, kx, rb)

        async def _cancel_wait(_keys, timeout=None):
            raise asyncio.CancelledError

        monkeypatch.setattr(cache, "wait_inflight", _cancel_wait)
        _install_torch(monkeypatch, broadcast=ch.fn(0))
        with pytest.raises(asyncio.CancelledError):
            await _run(e0, [1], [kx])
        assert ch.history[-1] == [2, 0]
        _install_torch(monkeypatch, broadcast=ch.fn(1))
        with pytest.raises(ValueError, match="rank 0 item cache preparation failed"):
            await _run(e1, [1])


@pytest.mark.asyncio
async def test_native_encoder_execute_row_mismatch_and_shape_fault_return_safe_receipts(
    monkeypatch,
):
    """NativeEncoder.execute rejects mismatched token_counts and returns released error on faults."""
    dispatched, unlinked = [], []

    async def _exec(_enc, _sub, native, **_kw):
        dispatched.append(native)

    async def _rel_none(_enc, _rid, *, after_abandon=None):
        return None

    monkeypatch.setitem(
        sys.modules, "sglang.srt.disaggregation.encoder.runtime", NS(execute_encode_pipeline=_exec)
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers.req_types", NS(Modality=NS(from_str=lambda s: s))
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.disaggregation.encoder.server",
        NS(meta_registry=NS(publish=lambda *_a, **_kw: asyncio.sleep(0))),
    )
    monkeypatch.setattr(epd_encoder, "_release_rank0_request", _rel_none)
    monkeypatch.setattr(epd_encoder, "_unlink_shm_best_effort", unlinked.append)

    class _FaultShape(_Tensor):
        fail = False

        def __init__(self, rows, err):
            self._err = err
            super().__init__(rows, dev="cpu")

        @property
        def shape(self):
            if self.fail:
                raise self._err
            return self._shape

        @shape.setter
        def shape(self, val):
            self._shape = val

    k_ok, k1, k2, k_rt, k_oom = _key(49), _key(50), _key(51), _key(52), _key(53)
    with _open_cache() as (cache, _):
        cache.put(k_ok, _Tensor([[0.5] * 4], dev="cpu"))
        cache.put(k1, _Tensor([[1.0] * 4], dev="cpu"))
        cache.put(k2, _Tensor([[2.0] * 4] * 3, dev="cpu"))
        t_rt = _FaultShape([[3.0] * 4], RuntimeError("corrupt shape"))
        t_oom = _FaultShape([[4.0] * 4], MemoryError("shape oom"))
        cache.put(k_rt, t_rt)
        cache.put(k_oom, t_oom)
        t_rt.fail = t_oom.fail = True

        enc = _enc(cache, res=lambda _n: object())
        enc.transfer_backend = "zmq"
        enc._embedding_dims = {"image": 4}
        enc._element_size = 2
        owner = epd_encoder.NativeEncoder(
            {"max_receivers": 2}, NS(encoder=enc, scheduler=NS()), reserve_cpu=lambda _n: object()
        )

        def _cmd(rid, items, tokens, art):
            return {
                "rid": rid,
                "prefill_host": "10.0.0.1",
                "remaining_ms": 5000,
                "embedding_tokens": tokens,
                "item_count": items,
                "modality": "image",
                "artifact_v2": art,
            }

        # 1. cache_hit with mismatched token_counts drops stale entry and returns cache_miss.
        r1 = await owner.execute(
            _cmd(
                "r-hit-bad-rows",
                1,
                2,
                {"kind": "cache_hit", "item_keys": [k1.hex()], "token_counts": [2]},
            ),
            None,
        )
        assert r1 == {"released": True, "cache_miss": True, "cache_evicted": [k1.hex()]}
        assert not cache.contains(k1) and not cache._pinned_keys

        # 2. partial_cache_hit with mismatched token_counts unlinks SHM and returns cache_miss.
        r2 = await owner.execute(
            _cmd(
                "r-part-bad-rows",
                2,
                3,
                {
                    "kind": "partial_cache_hit",
                    "hit_indices": [0],
                    "miss_indices": [1],
                    "item_keys": [k2.hex()],
                    "token_counts": [2],
                    "shm_name": "smg-epd-mismatch",
                    "shm_nbytes": 16,
                },
            ),
            b"",
        )
        assert r2 == {"released": True, "cache_miss": True, "cache_evicted": [k2.hex()]}
        assert (
            unlinked == ["smg-epd-mismatch"] and not cache.contains(k2) and not cache._pinned_keys
        )

        # 3. Non-OOM RuntimeError during shape validation releases prior pins, unlinks SHM,
        # marks abandoned, and returns an explicit released error receipt (no fatal drain).
        r3 = await owner.execute(
            _cmd(
                "r-shape-rt",
                3,
                3,
                {
                    "kind": "partial_cache_hit",
                    "hit_indices": [0, 1],
                    "miss_indices": [2],
                    "item_keys": [k_ok.hex(), k_rt.hex()],
                    "token_counts": [1, 1],
                    "shm_name": "smg-epd-shape-rt",
                    "shm_nbytes": 16,
                },
            ),
            b"",
        )
        assert r3["released"] is True and "corrupt shape" in r3["error"]
        assert "resource_exhausted" not in r3 and unlinked[-1] == "smg-epd-shape-rt"
        assert "r-shape-rt" in owner.abandoned and "r-shape-rt" not in owner.entries
        assert not cache._pinned_keys

        # 4. MemoryError during shape validation preserves resource_exhausted released receipt.
        r4 = await owner.execute(
            _cmd(
                "r-shape-oom",
                1,
                1,
                {"kind": "cache_hit", "item_keys": [k_oom.hex()], "token_counts": [1]},
            ),
            None,
        )
        assert r4["released"] is True and r4.get("resource_exhausted") is True
        assert "shape oom" in r4["error"] and "r-shape-oom" in owner.abandoned
        assert not cache._pinned_keys and not dispatched
