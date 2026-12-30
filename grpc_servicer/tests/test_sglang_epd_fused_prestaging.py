"""Tests for fused multi-request direct Mooncake pre-staging in epd_encoder."""

import asyncio
import gc
import inspect
import logging
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_plugin, epd_staging_pool


class _FakeDevice:
    def __init__(self, dev_type="cuda", index=0):
        self.type = dev_type
        self.index = index

    def __eq__(self, other):
        return (
            isinstance(other, _FakeDevice) and self.type == other.type and self.index == other.index
        )

    def __repr__(self):
        return f"device(type={self.type!r}, index={self.index!r})"


class _FakeEvent:
    def __init__(self, rec, *, fail_record=False, fail_sync=False, fail_query=False):
        self._rec = rec
        self._fail_record = fail_record
        self._fail_sync = fail_sync
        self._fail_query = fail_query
        self.recorded = False
        self.sync_calls = 0

    def record(self, stream=None):
        if self._fail_record:
            raise RuntimeError("injected event.record failure")
        self.recorded = True
        self._rec["event_records"].append(self)

    def synchronize(self):
        self.sync_calls += 1
        self._rec["event_syncs"].append(self)
        if self._fail_sync:
            raise RuntimeError("injected event.synchronize failure")

    def query(self):
        if self._fail_query:
            raise RuntimeError("injected event.query failure")
        return self.sync_calls > 0


class _FakeStream:
    def __init__(self, rec, *, fail_sync=False):
        self._rec = rec
        self._fail_sync = fail_sync
        self.sync_calls = 0

    def synchronize(self):
        self.sync_calls += 1
        self._rec["stream_syncs"].append(self)
        if self._fail_sync:
            raise RuntimeError("injected stream.synchronize failure")


class _FakeTensor:
    _DTYPE_WIDTH = {"uint8": 1, "float16": 2, "float32": 4}
    _NEXT_PTR = 0x1000_0000

    @classmethod
    def _alloc_ptr(cls, nbytes):
        ptr = cls._NEXT_PTR
        cls._NEXT_PTR += max(0x10000, (nbytes + 0xFFF) & ~0xFFF)
        return ptr

    def __init__(
        self,
        buf,
        *,
        offset=0,
        shape,
        dtype="float16",
        device,
        pinned=False,
        rec=None,
        base_ptr=None,
    ):
        self._buf = buf
        self._offset = offset
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._pinned = pinned
        self._rec = rec
        self._base_ptr = self._alloc_ptr(len(buf)) if base_ptr is None else base_ptr
        self._elem_size = self._DTYPE_WIDTH[dtype]
        self.nbytes = self.numel() * self._elem_size
        self.is_cuda = device.type == "cuda"

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self):
        return self._elem_size

    def data_ptr(self):
        return self._base_ptr + self._offset

    def is_contiguous(self):
        return True

    def is_pinned(self):
        return self._pinned

    def contiguous(self):
        return self

    def detach(self):
        return self

    def clone(self):
        if self._rec is not None:
            self._rec["clones"] += 1
        raw = bytearray(self.raw_bytes())
        return _FakeTensor(
            raw, shape=self.shape, dtype=self.dtype, device=self.device, rec=self._rec
        )

    def raw_bytes(self):
        return bytes(self._buf[self._offset : self._offset + self.nbytes])

    def view(self, dtype):
        width = self._DTYPE_WIDTH[dtype]
        return _FakeTensor(
            self._buf,
            offset=self._offset,
            shape=(self.nbytes // width,),
            dtype=dtype,
            device=self.device,
            pinned=self._pinned,
            rec=self._rec,
            base_ptr=self._base_ptr,
        )

    def reshape(self, shape):
        return _FakeTensor(
            self._buf,
            offset=self._offset,
            shape=tuple(shape),
            dtype=self.dtype,
            device=self.device,
            pinned=self._pinned,
            rec=self._rec,
            base_ptr=self._base_ptr,
        )

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("only slice indexing is supported")
        start = 0 if key.start is None else key.start
        stop = self.shape[0] if key.stop is None else key.stop
        row_bytes = (self.nbytes // self.shape[0]) if self.shape[0] else 0
        return _FakeTensor(
            self._buf,
            offset=self._offset + start * row_bytes,
            shape=(stop - start, *self.shape[1:]),
            dtype=self.dtype,
            device=self.device,
            pinned=self._pinned,
            rec=self._rec,
            base_ptr=self._base_ptr,
        )

    def copy_(self, src, non_blocking=False):
        if self._rec is not None:
            self._rec["copies"].append(
                (src.device.type, self.device.type, bool(non_blocking), src.nbytes)
            )
            if self._rec.get("fail_copy"):
                raise RuntimeError("injected copy_ failure")
        data = src.raw_bytes()
        assert len(data) == self.nbytes
        self._buf[self._offset : self._offset + self.nbytes] = data
        return self

    def to(self, device=None, copy=False, memory_format=None):
        dev = _FakeDevice(device) if isinstance(device, str) else device
        raw = bytearray(self.raw_bytes())
        return _FakeTensor(raw, shape=self.shape, dtype=self.dtype, device=dev, rec=self._rec)

    def cpu(self):
        return self.to(_FakeDevice("cpu", None))


def _make_tensor(fill_byte, rows, cols, device, *, dtype="float16", pinned=False, rec=None):
    dev = _FakeDevice(device, None if device == "cpu" else 0) if isinstance(device, str) else device
    width = _FakeTensor._DTYPE_WIDTH[dtype]
    buf = bytearray([fill_byte]) * (rows * cols * width)
    return _FakeTensor(buf, shape=(rows, cols), dtype=dtype, device=dev, pinned=pinned, rec=rec)


class _FakeEmbeddingData:
    def __init__(self, req_id, num_parts, part_idx, grid_dim, modality, embedding=None, **kwargs):
        self.req_id = req_id
        self.num_parts = num_parts
        self.part_idx = part_idx
        self.grid_dim = grid_dim
        self.modality = modality
        self.embedding = embedding
        self._mr_ptr = None
        for k, v in kwargs.items():
            setattr(self, k, v)


def _install_fake_torch(monkeypatch, *, device_type="cuda", mode=None):
    mode = {} if mode is None else mode
    rec = {
        "empty_calls": [],
        "copies": [],
        "cats": [],
        "clones": 0,
        "event_records": [],
        "event_syncs": [],
        "stream_syncs": [],
        "dev_syncs": 0,
    }
    if mode.get("fail_copy"):
        rec["fail_copy"] = True

    def _device(spec, idx=None):
        if isinstance(spec, _FakeDevice):
            return spec
        if isinstance(spec, str):
            if ":" in spec:
                t, i = spec.split(":", 1)
                return _FakeDevice(t, int(i))
            return _FakeDevice(spec, None if spec == "cpu" else (0 if idx is None else idx))
        return _FakeDevice(str(spec), idx)

    def _empty(shape, *, dtype="float16", device="cpu"):
        dev = _device(device)
        shp = (shape,) if isinstance(shape, int) else tuple(shape)
        width = _FakeTensor._DTYPE_WIDTH[dtype]
        nbytes = width
        for d in shp:
            nbytes *= d
        rec["empty_calls"].append((shp, dtype, dev))
        fail_after = mode.get("fail_empty_after")
        if fail_after is not None and len(rec["empty_calls"]) > fail_after:
            raise MemoryError("injected torch.empty OOM")
        return _FakeTensor(bytearray(nbytes), shape=shp, dtype=dtype, device=dev, rec=rec)

    def _cat(tensors, dim=0):
        assert dim == 0
        rec["cats"].append(len(tensors))
        raw = bytearray().join(t.raw_bytes() for t in tensors)
        total_rows = sum(t.shape[0] for t in tensors)
        return _FakeTensor(
            bytearray(raw),
            shape=(total_rows, *tensors[0].shape[1:]),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
            rec=rec,
        )

    def _split(tensor, split_sizes, dim=0):
        assert dim == 0
        out, off = [], 0
        for sz in split_sizes:
            out.append(tensor[off : off + sz])
            off += sz
        return out

    def _make_dev_mod():
        def _make_event():
            if mode.get("fail_event_init"):
                raise RuntimeError("injected Event() failure")
            return _FakeEvent(
                rec,
                fail_record=mode.get("fail_event_record", False),
                fail_sync=mode.get("fail_event_sync", False),
                fail_query=mode.get("fail_event_query", False),
            )

        def _sync(_dev=None):
            rec["dev_syncs"] += 1
            if mode.get("fail_dev_sync"):
                raise RuntimeError("injected device.synchronize failure")

        return SimpleNamespace(
            Event=_make_event,
            current_stream=lambda _dev=None: _FakeStream(
                rec, fail_sync=mode.get("fail_stream_sync", False)
            ),
            synchronize=_sync,
        )

    fake_torch = SimpleNamespace(
        device=_device,
        empty=_empty,
        cat=_cat,
        split=_split,
        uint8="uint8",
        float16="float16",
        float32="float32",
        contiguous_format="contiguous",
        no_grad=nullcontext,
        inference_mode=nullcontext,
    )
    setattr(fake_torch, device_type, _make_dev_mod())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    # Disable async D2H bounce worker in these tests unless explicitly testing it.
    monkeypatch.setattr(epd_encoder, "_prepare_d2h_copy_stream", lambda *_a, **_kw: None)
    return fake_torch, rec


def _make_encoder(
    monkeypatch,
    *,
    device_type="cuda",
    pool_bytes=4096,
    cache_bytes=16384,
    async_stage=False,
    emb_data_cls=_FakeEmbeddingData,
    orig_stage_fn=None,
    orig_register_fn=None,
    orig_deregister_fn=None,
    stage_batch_fn=None,
):
    registered, deregistered, staged_batches, orig_stage_calls = {}, [], [], []
    engine = SimpleNamespace(
        register=lambda ptr, n: registered.__setitem__(ptr, n),
        deregister=lambda ptr: (registered.pop(ptr, None), deregistered.append(ptr)),
    )

    def _default_reg(mm_data, emb):
        ptr = emb.data_ptr()
        engine.register(ptr, emb.nbytes)
        mm_data._mr_ptr = ptr

    def _default_dereg(mm_data):
        if mm_data._mr_ptr is not None:
            engine.deregister(mm_data._mr_ptr)
            mm_data._mr_ptr = None

    def _default_stage_sync(ctx, requests, mm_embedding, keep_on_gpu=False):
        orig_stage_calls.append((requests, mm_embedding, keep_on_gpu))
        return [("orig", r["req_id"], mm_embedding.shape) for r in requests]

    async def _default_stage_async(ctx, requests, mm_embedding, keep_on_gpu=False):
        return _default_stage_sync(ctx, requests, mm_embedding, keep_on_gpu=keep_on_gpu)

    cache = epd_encoder.PerItemEmbeddingCache(cache_bytes)
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device=device_type,
        gpu_id=0,
        engine=engine,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _smg_embedding_data_cls=emb_data_cls,
        _register_shared_mr=orig_register_fn or _default_reg,
        _deregister_shared_mr=orig_deregister_fn or _default_dereg,
        _stage_embedding_batch=stage_batch_fn or (lambda embs: staged_batches.extend(embs)),
        _stage_embeddings=(
            orig_stage_fn
            if orig_stage_fn is not None
            else (_default_stage_async if async_stage else _default_stage_sync)
        ),
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
    )
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: pool_bytes)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    state = SimpleNamespace(
        pool=pool,
        cache=cache,
        registered=registered,
        deregistered=deregistered,
        staged_batches=staged_batches,
        orig_stage_calls=orig_stage_calls,
    )
    return encoder, state


def _make_fused_ctx(
    keys,
    token_counts,
    items_per_req,
    batch_rids,
    *,
    miss_map=None,
    device,
    rec,
    grid_thw=None,
    aux_data=None,
    use_global_cache=False,
):
    miss_map = miss_map or {}
    preproc = SimpleNamespace(
        _smg_item_keys=list(keys),
        _smg_batch_rids=tuple(batch_rids) if batch_rids is not None else None,
        token_counts=list(token_counts),
        grid_thw=grid_thw if grid_thw is not None else [[1, 2, 2 + i] for i in range(len(keys))],
        mm_inputs={},
    )

    def _get_feature(indices):
        tensors = [miss_map[i] for i in indices]
        if len(tensors) == 1:
            return tensors[0]
        raw = bytearray().join(t.raw_bytes() for t in tensors)
        return _FakeTensor(
            bytearray(raw),
            shape=(sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]),
            dtype=tensors[0].dtype,
            device=device,
            rec=rec,
        )

    requests = [
        {"req_id": rid, "num_parts": 1, "part_idx": 0}
        for rid in (batch_rids or [f"req-{i}" for i in range(len(items_per_req))])
    ]
    ctx = SimpleNamespace(
        req_id=batch_rids[0] if batch_rids else "req-0",
        preprocess_result=preproc,
        items_per_req=list(items_per_req),
        num_items=len(keys),
        modality=SimpleNamespace(name="IMAGE"),
        is_health_check=False,
        use_global_cache=use_global_cache,
        mm_feature=None,
        get_feature_fn=_get_feature,
        aux_data={} if aux_data is None else aux_data,
    )
    return ctx, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("device_type", ["cuda", "npu"])
@pytest.mark.parametrize("async_stage", [False, True])
async def test_fused_hit_partial_and_miss_prestage_directly_into_pool(
    monkeypatch, device_type, async_stage
):
    """Fused full-hit, partial-hit, and full-miss batches pre-stage directly with zero clone."""
    _fake_torch, rec = _install_fake_torch(monkeypatch, device_type=device_type)
    dev = _FakeDevice(device_type, 0)
    encoder, st = _make_encoder(monkeypatch, device_type=device_type, async_stage=async_stage)
    assert st.pool is not None and encoder._smg_fused_prestaging_enabled is True
    assert inspect.iscoroutinefunction(encoder._stage_embeddings) is async_stage

    async def _fallback(*_a, **_kw):
        pytest.fail("item cache path must handle fused request")

    keys = [bytes([0x10 + i]) * 32 for i in range(6)]
    h0 = _make_tensor(0x41, 2, 4, "cpu", pinned=True, rec=rec)
    h1 = _make_tensor(0x42, 1, 4, "cpu", pinned=True, rec=rec)
    h2 = _make_tensor(0x43, 3, 4, "cpu", pinned=True, rec=rec)
    h3 = _make_tensor(0x44, 1, 4, "cpu", pinned=True, rec=rec)
    h4 = _make_tensor(0x45, 2, 4, "cpu", pinned=True, rec=rec)
    for k, t in zip(keys[:5], (h0, h1, h2, h3, h4)):
        st.cache.put(k, t)

    try:
        # 1. Full cache-hit fused batch: items_per_req=[2, 1, 2], 0 transient GPU allocs, 0 clones.
        rec["empty_calls"].clear()
        rec["copies"].clear()
        rec["event_syncs"].clear()
        ctx_hit, reqs_hit = _make_fused_ctx(
            keys[:5],
            [2, 1, 3, 1, 2],
            [2, 1, 2],
            ("r0", "r1", "r2"),
            device=dev,
            rec=rec,
            aux_data={
                "original_image_sizes": [(10, 10), (20, 20), (30, 30), (40, 40), (50, 50)],
                "tag": "ok",
            },
        )
        batch = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_hit, keep_on_gpu=True
        )
        assert isinstance(batch, epd_encoder._PrestagedBatch)
        assert batch.shape == (9, 4)
        assert batch.is_cuda is False, "completed pinned H2D skips redundant await_encoder_forward"
        assert rec["empty_calls"] == [], "all 3 requests must land in MooncakeStagingPool slots"
        assert rec["clones"] == 0 and st.pool.in_flight_slots == 3

        # await_encoder_forward passes completed _PrestagedBatch straight through with 0 extra syncs.
        syncs_before = len(rec["event_syncs"])
        forwarded = await epd_plugin.await_encoder_forward(
            lambda _e, _b: asyncio.sleep(0, result=batch), encoder, batch
        )
        assert forwarded is batch and len(rec["event_syncs"]) == syncs_before

        rec["copies"].clear()
        res = encoder._stage_embeddings(ctx_hit, reqs_hit, batch, keep_on_gpu=True)
        res = await res if async_stage else res
        assert st.orig_stage_calls == []
        assert rec["copies"] == [], "claiming pre-staged slots must perform zero copies"
        assert st.pool.direct_hits == 3 and st.pool.fallbacks == 0
        assert res == [(24, 3, 4, None, None), (24, 3, 4, None, None), (24, 3, 4, None, None)]
        assert [m.req_id for m in st.staged_batches] == ["r0", "r1", "r2"]
        assert st.staged_batches[0].embedding.raw_bytes() == h0.raw_bytes() + h1.raw_bytes()
        assert st.staged_batches[1].embedding.raw_bytes() == h2.raw_bytes()
        assert st.staged_batches[2].embedding.raw_bytes() == h3.raw_bytes() + h4.raw_bytes()
        assert st.staged_batches[0].grid_dim == [[1, 2, 2], [1, 2, 3]]
        assert st.staged_batches[1].grid_dim == [[1, 2, 4]]
        assert st.staged_batches[2].grid_dim == [[1, 2, 5], [1, 2, 6]]
        assert st.staged_batches[0].original_image_sizes == [(10, 10), (20, 20)]
        assert st.staged_batches[1].original_image_sizes == [(30, 30)]
        assert st.staged_batches[2].original_image_sizes == [(40, 40), (50, 50)]
        assert all(m.tag == "ok" for m in st.staged_batches)
        for m in st.staged_batches:
            encoder._deregister_shared_mr(m)
        st.staged_batches.clear()
        assert st.pool.in_flight_slots == 0

        # 2. Partial-hit (pageable CPU hit + GPU miss) deduplicates shared event sync in stage_batch.
        k_page, k_miss = b"p" * 32, b"m" * 32
        h_page = _make_tensor(0x51, 2, 4, "cpu", pinned=False, rec=rec)
        m_gpu = _make_tensor(0x52, 2, 4, dev, rec=rec)
        st.cache.put(k_page, h_page)
        rec["event_syncs"].clear()
        rec["empty_calls"].clear()
        ctx_part, reqs_part = _make_fused_ctx(
            [k_page, k_miss], [2, 2], [1, 1], ("p0", "p1"), miss_map={1: m_gpu}, device=dev, rec=rec
        )
        batch_p = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_part, keep_on_gpu=True
        )
        assert isinstance(batch_p, epd_encoder._PrestagedBatch)
        assert rec["empty_calls"] == [] and rec["clones"] == 0
        if device_type == "cuda":
            assert batch_p.event is not None and batch_p.is_cuda is True
            # Verify await_encoder_forward handles pending CUDA _PrestagedBatch cleanly.
            fwd_p = await epd_plugin.await_encoder_forward(
                lambda _e, _b: asyncio.sleep(0, result=batch_p), encoder, batch_p
            )
            assert fwd_p is batch_p
        else:
            # Non-CUDA fused pooled D2D waits off-loop during assembly so staging never blocks.
            assert batch_p.event is None and len(rec["event_syncs"]) == 1
        syncs_before_stage = len(rec["event_syncs"])
        res_p = encoder._stage_embeddings(ctx_part, reqs_part, batch_p, keep_on_gpu=True)
        res_p = await res_p if async_stage else res_p
        assert res_p == [(16, 2, 4, None, None), (16, 2, 4, None, None)]
        if device_type == "cuda":
            assert batch_p.event.sync_calls == 1, "shared batch event must synchronize only once"
        else:
            assert len(rec["event_syncs"]) == syncs_before_stage
        assert st.staged_batches[0].embedding.raw_bytes() == h_page.raw_bytes()
        assert st.staged_batches[1].embedding.raw_bytes() == m_gpu.raw_bytes()
        for m in st.staged_batches:
            encoder._deregister_shared_mr(m)
        st.staged_batches.clear()
        assert st.pool.in_flight_slots == 0

        # 3. 100% miss fused batch also pre-stages directly (1 D2D copy per req, 0 clones).
        m0 = _make_tensor(0x61, 2, 4, dev, rec=rec)
        m1 = _make_tensor(0x62, 1, 4, dev, rec=rec)
        m2 = _make_tensor(0x63, 2, 4, dev, rec=rec)
        rec["empty_calls"].clear()
        rec["copies"].clear()
        ctx_miss, reqs_miss = _make_fused_ctx(
            [b"x" * 32, b"y" * 32, b"z" * 32],
            [2, 1, 2],
            [1, 2],
            ("m0", "m1"),
            miss_map={0: m0, 1: m1, 2: m2},
            device=dev,
            rec=rec,
        )
        batch_m = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_miss, keep_on_gpu=True
        )
        assert isinstance(batch_m, epd_encoder._PrestagedBatch)
        assert rec["empty_calls"] == [] and rec["clones"] == 0
        rec["copies"].clear()
        res_m = encoder._stage_embeddings(ctx_miss, reqs_miss, batch_m, keep_on_gpu=True)
        res_m = await res_m if async_stage else res_m
        assert rec["copies"] == [], "staging claimed miss slots must not copy a second time"
        assert res_m == [(16, 2, 4, None, None), (24, 3, 4, None, None)]
        assert st.staged_batches[0].embedding.raw_bytes() == m0.raw_bytes()
        assert st.staged_batches[1].embedding.raw_bytes() == m1.raw_bytes() + m2.raw_bytes()
        for m in st.staged_batches:
            encoder._deregister_shared_mr(m)
        assert st.pool.in_flight_slots == 0 and st.pool.direct_hits == 7
    finally:
        st.pool.close()


@pytest.mark.asyncio
async def test_fused_partial_and_full_pool_exhaustion_falls_back_without_clone(monkeypatch):
    """Mixed pool + fallback slots stage with 0 clones and confirm fallback D2D off-loop."""
    _fake_torch, rec = _install_fake_torch(monkeypatch, device_type="cuda")
    dev = _FakeDevice("cuda", 0)
    # 512-byte pool holds at most 2 requests (256-byte alignment per slot).
    encoder, st = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=512)
    h0 = _make_tensor(0x31, 2, 4, "cpu", pinned=False, rec=rec)
    m1 = _make_tensor(0x32, 2, 4, dev, rec=rec)
    m2 = _make_tensor(0x33, 2, 4, dev, rec=rec)
    st.cache.put(b"a" * 32, h0)

    async def _fallback(*_a, **_kw):
        pytest.fail("item cache path must handle request")

    try:
        # 1. Partial exhaustion: 2 pool slots + 1 fallback GPU tensor; fallback D2D synced off-loop.
        ctx, reqs = _make_fused_ctx(
            [b"a" * 32, b"b" * 32, b"c" * 32],
            [2, 2, 2],
            [1, 1, 1],
            ("f0", "f1", "f2"),
            miss_map={1: m1, 2: m2},
            device=dev,
            rec=rec,
        )
        batch = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx, keep_on_gpu=True
        )
        assert isinstance(batch, epd_encoder._PrestagedBatch)
        assert batch.event is None, "fused batch with fallback GPU D2D must confirm off-loop"
        assert st.pool.in_flight_slots == 2 and rec["clones"] == 0
        res = encoder._stage_embeddings(ctx, reqs, batch, keep_on_gpu=True)
        assert res == [(16, 2, 4, None, None)] * 3
        assert st.pool.direct_hits == 2 and st.pool.fallbacks == 1
        assert [m.embedding.raw_bytes() for m in st.staged_batches] == [
            h0.raw_bytes(),
            m1.raw_bytes(),
            m2.raw_bytes(),
        ]
        fallback_ptr = st.staged_batches[2]._mr_ptr
        assert fallback_ptr in st.registered

        # 2. Complete exhaustion on pageable CPU hits: all 2 new reqs fall back, and off-loop
        #    event record + sync still completes the pageable H2D DMA before returning _PrestagedBatch.
        rec["event_records"].clear()
        rec["event_syncs"].clear()
        ctx2, reqs2 = _make_fused_ctx(
            [b"a" * 32, b"b" * 32],
            [2, 2],
            [1, 1],
            ("g0", "g1"),
            device=dev,
            rec=rec,
        )
        batch2 = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx2, keep_on_gpu=True
        )
        assert isinstance(batch2, epd_encoder._PrestagedBatch)
        assert batch2.event is None and batch2.is_cuda is False
        assert len(rec["event_records"]) == 1 and len(rec["event_syncs"]) == 1
        assert rec["clones"] == 0 and st.pool.in_flight_slots == 2
        encoder._stage_embeddings(ctx2, reqs2, batch2, keep_on_gpu=True)
        assert st.pool.direct_hits == 2 and st.pool.fallbacks == 3

        for m in st.staged_batches:
            encoder._deregister_shared_mr(m)
        assert st.pool.in_flight_slots == 0
        assert fallback_ptr in st.deregistered
    finally:
        st.pool.close()


@pytest.mark.asyncio
async def test_fused_lifecycle_gc_metrics_error_and_stage_rollback(monkeypatch, caplog):
    """Multi-holder GC, metrics error, mid-stage failure, and sync-fail quarantine stay leak-free."""
    mode = {}
    _fake_torch, rec = _install_fake_torch(monkeypatch, device_type="cuda", mode=mode)
    dev = _FakeDevice("cuda", 0)
    encoder, st = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=4096)
    k0, k1, k2 = b"1" * 32, b"2" * 32, b"3" * 32
    for k, b in ((k0, 0x11), (k1, 0x22), (k2, 0x33)):
        st.cache.put(k, _make_tensor(b, 2, 4, "cpu", pinned=True, rec=rec))

    async def _fallback(*_a, **_kw):
        pytest.fail("unexpected fallback")

    try:
        # 1. Unclaimed multi-request pre-staged batch reclaims all slots on GC.
        ctx_gc, _ = _make_fused_ctx(
            [k0, k1, k2], [2, 2, 2], [1, 1, 1], ("gc0", "gc1", "gc2"), device=dev, rec=rec
        )
        batch_gc = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_gc, keep_on_gpu=True
        )
        assert st.pool.in_flight_slots == 3
        assert hasattr(ctx_gc.preprocess_result, "_smg_prestaged_lease")
        assert len(ctx_gc.preprocess_result._smg_prestaged_leases) == 2
        del batch_gc, ctx_gc
        gc.collect()
        assert st.pool.in_flight_slots == 0

        # 2. _record_item_cache_metrics failure discards every pre-staged slot in the batch.
        ctx_m, _ = _make_fused_ctx([k0, k1], [2, 2], [1, 1], ("me0", "me1"), device=dev, rec=rec)
        orig_metrics = epd_encoder._record_item_cache_metrics
        monkeypatch.setattr(
            epd_encoder,
            "_record_item_cache_metrics",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("metrics fail")),
        )
        with pytest.raises(RuntimeError, match="metrics fail"):
            await epd_encoder.cached_compute_direct_embedding(
                _fallback, encoder, ctx_m, keep_on_gpu=True
            )
        monkeypatch.setattr(epd_encoder, "_record_item_cache_metrics", orig_metrics)
        assert st.pool.in_flight_slots == 0 and st.pool._prestaged == {}

        # 3. Mid-batch failure during _stage_embeddings releases claimed + discards unclaimed slots.
        ctx_mid, reqs_mid = _make_fused_ctx(
            [k0, k1, k2], [2, 2, 2], [1, 1, 1], ("mb0", "mb1", "mb2"), device=dev, rec=rec
        )
        reqs_mid[1].pop("part_idx")  # req 0 claimed, req 1 raises KeyError, req 2 unclaimed
        batch_mid = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_mid, keep_on_gpu=True
        )
        with pytest.raises(KeyError):
            encoder._stage_embeddings(ctx_mid, reqs_mid, batch_mid, keep_on_gpu=True)
        assert st.pool.in_flight_slots == 0 and st.pool._prestaged == {}

        # 4. _stage_embedding_batch failure deregisters every claimed slot.
        orig_sb = encoder._stage_embedding_batch
        encoder._stage_embedding_batch = lambda _e: (_ for _ in ()).throw(
            RuntimeError("stage fail")
        )
        ctx_sb, reqs_sb = _make_fused_ctx(
            [k0, k1], [2, 2], [1, 1], ("sb0", "sb1"), device=dev, rec=rec
        )
        batch_sb = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_sb, keep_on_gpu=True
        )
        with pytest.raises(RuntimeError, match="stage fail"):
            encoder._stage_embeddings(ctx_sb, reqs_sb, batch_sb, keep_on_gpu=True)
        encoder._stage_embedding_batch = orig_sb
        assert st.pool.in_flight_slots == 0 and st.pool._prestaged == {}

        # 5. Assembly rollback after mid-batch OOM frees previously allocated pool slots.
        # 256-byte pool lets req 0 allocate a pool slot, then req 1 hits injected torch.empty OOM.
        enc_oom, st_oom = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=256)
        st_oom.cache.put(k0, _make_tensor(0x11, 2, 4, "cpu", pinned=True, rec=rec))
        st_oom.cache.put(k1, _make_tensor(0x22, 2, 4, "cpu", pinned=True, rec=rec))
        rec["empty_calls"].clear()
        mode["fail_empty_after"] = 0
        ctx_oom, _ = _make_fused_ctx([k0, k1], [2, 2], [1, 1], ("o0", "o1"), device=dev, rec=rec)
        try:
            with pytest.raises(MemoryError, match="injected torch.empty OOM"):
                await epd_encoder.cached_compute_direct_embedding(
                    _fallback, enc_oom, ctx_oom, keep_on_gpu=True
                )
            assert st_oom.pool.in_flight_slots == 0
        finally:
            mode.pop("fail_empty_after", None)
            st_oom.pool.close()

        # 6. Event-sync failure during _assemble_embedding_slices quarantines all slots + refs.
        enc_asm, st_asm = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=512)
        st_asm.cache.put(k0, _make_tensor(0x11, 2, 4, "cpu", pinned=True, rec=rec))
        st_asm.cache.put(k1, _make_tensor(0x22, 2, 4, "cpu", pinned=True, rec=rec))
        st_asm.cache.put(k2, _make_tensor(0x33, 2, 4, "cpu", pinned=True, rec=rec))
        ctx_asm, _ = _make_fused_ctx(
            [k0, k1, k2], [2, 2, 2], [1, 1, 1], ("as0", "as1", "as2"), device=dev, rec=rec
        )
        mode["fail_event_sync"] = True
        mode["fail_stream_sync"] = True
        mode["fail_dev_sync"] = True
        pinned_asm = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
        try:
            with pytest.raises(RuntimeError, match="injected event.synchronize failure"):
                await epd_encoder.cached_compute_direct_embedding(
                    _fallback, enc_asm, ctx_asm, keep_on_gpu=True
                )
            assert st_asm.pool.in_flight_slots == 2
            assert len(st_asm.pool._pinned_failed_slots) == 2
            assert st_asm.pool._prestaged == {}
            assert len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS) > pinned_asm
        finally:
            mode.clear()
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_asm:]
            st_asm.pool.close()

        # 7. Event-sync failure during _stage_embeddings rollback quarantines slots + pins refs.
        enc_err, st_err = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=4096)
        m_a = _make_tensor(0x71, 2, 4, dev, rec=rec)
        m_b = _make_tensor(0x72, 2, 4, dev, rec=rec)
        ctx_err, reqs_err = _make_fused_ctx(
            [b"e1" * 16, b"e2" * 16],
            [2, 2],
            [1, 1],
            ("er0", "er1"),
            miss_map={0: m_a, 1: m_b},
            device=dev,
            rec=rec,
        )
        pinned_before = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
        try:
            batch_err = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_err, ctx_err, keep_on_gpu=True
            )
            assert batch_err.event is not None
            batch_err.event._fail_sync = True
            batch_err.event._fail_query = True
            with pytest.raises(RuntimeError, match="injected event.synchronize failure"):
                enc_err._stage_embeddings(ctx_err, reqs_err, batch_err, keep_on_gpu=True)
            del batch_err, ctx_err
            gc.collect()
            assert st_err.pool.in_flight_slots == 2
            assert len(st_err.pool._pinned_failed_slots) == 2
            assert len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS) > pinned_before
        finally:
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_before:]
            st_err.pool.close()

        # 8. Pending fallback MR registered right before a post-registration failure is rolled back.
        reg_ptrs = []
        dereg_ptrs = []

        def _reg_then_oom(mm_data, emb):
            ptr = emb.data_ptr()
            reg_ptrs.append(ptr)
            mm_data._mr_ptr = ptr
            raise MemoryError("post-register OOM")

        def _dereg_rec(mm_data):
            if mm_data._mr_ptr is not None:
                dereg_ptrs.append(mm_data._mr_ptr)
                mm_data._mr_ptr = None

        enc_pend, st_pend = _make_encoder(
            monkeypatch,
            device_type="cuda",
            pool_bytes=256,
            orig_register_fn=_reg_then_oom,
            orig_deregister_fn=_dereg_rec,
        )
        st_pend.cache.put(k0, _make_tensor(0x11, 2, 4, "cpu", pinned=True, rec=rec))
        st_pend.cache.put(k1, _make_tensor(0x22, 2, 4, "cpu", pinned=True, rec=rec))
        ctx_pend, reqs_pend = _make_fused_ctx(
            [k0, k1], [2, 2], [1, 1], ("pe0", "pe1"), device=dev, rec=rec
        )
        try:
            batch_pend = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_pend, ctx_pend, keep_on_gpu=True
            )
            with pytest.raises(MemoryError, match="post-register OOM"):
                enc_pend._stage_embeddings(ctx_pend, reqs_pend, batch_pend, keep_on_gpu=True)
            assert len(reg_ptrs) == 1 and dereg_ptrs == reg_ptrs
            assert st_pend.pool.in_flight_slots == 0
        finally:
            st_pend.pool.close()

        # 9. Fallback deregister error logs req_id + traceback with MR-deregistration reason,
        #    keeps the pre-captured tensor pinned even if deregister clears mm_data.embedding,
        #    and marks only the failed req_id unconfirmed (preserving sibling cleanup even if
        #    global pin-list append raises MemoryError).
        def _clear_emb_and_fail_dereg(mm_data):
            mm_data.embedding = None
            raise RuntimeError("dereg boom")

        enc_dereg, st_dereg = _make_encoder(
            monkeypatch,
            device_type="cuda",
            pool_bytes=256,
            orig_deregister_fn=_clear_emb_and_fail_dereg,
            stage_batch_fn=lambda _embs: (_ for _ in ()).throw(RuntimeError("publish boom")),
        )
        st_dereg.cache.put(k0, _make_tensor(0x11, 2, 4, "cpu", pinned=True, rec=rec))
        st_dereg.cache.put(k1, _make_tensor(0x22, 2, 4, "cpu", pinned=True, rec=rec))
        ctx_dereg, reqs_dereg = _make_fused_ctx(
            [k0, k1], [2, 2], [1, 1], ("dr0", "dr1"), device=dev, rec=rec
        )
        pinned_before_dereg = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)

        @contextmanager
        def _isolate_epd_logger():
            epd_logger = epd_encoder.logger
            orig_handlers, orig_propagate = list(epd_logger.handlers), epd_logger.propagate
            epd_logger.handlers = [caplog.handler]
            epd_logger.propagate = False
            try:
                yield epd_logger
            finally:
                epd_logger.handlers = orig_handlers
                epd_logger.propagate = orig_propagate

        try:
            batch_dereg = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_dereg, ctx_dereg, keep_on_gpu=True
            )
            import weakref

            dr1_ref = weakref.ref(batch_dereg.slots[1])
            with _isolate_epd_logger():
                caplog.clear()
                with caplog.at_level(logging.WARNING):
                    with pytest.raises(RuntimeError, match="publish boom"):
                        enc_dereg._stage_embeddings(
                            ctx_dereg, reqs_dereg, batch_dereg, keep_on_gpu=True
                        )
                log_text = caplog.text
                caplog.clear()
            assert "Failed to deregister staged MR during fused rollback for dr1" in log_text
            assert "dereg boom" in log_text
            assert "after MR deregistration failure" in log_text
            assert "after device sync failure" not in log_text
            del batch_dereg, ctx_dereg
            gc.collect()
            assert st_dereg.pool.in_flight_slots == 0
            assert enc_dereg._smg_unconfirmed_rids == {"dr1"}
            assert len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS) == pinned_before_dereg + 1
            assert (
                dr1_ref() is not None and dr1_ref() in epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[-1]
            )
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_before_dereg:]
            gc.collect()
            assert dr1_ref() is None, "only the quarantine pin should have retained the tensor"
        finally:
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_before_dereg:]
            st_dereg.pool.close()

        # 9b. Quarantine MemoryError on the first rolled-back fallback sibling still rolls back
        #     remaining siblings (deregistering q1 in the engine) and retains q2 via the chain.
        dereg_calls_9b = []
        enc_q_box = [None]

        def _dereg_fail_last(mm_data):
            dereg_calls_9b.append(mm_data.req_id)
            if mm_data.req_id == "q2":
                raise RuntimeError("q2 dereg fail")
            if mm_data._mr_ptr is not None:
                enc_q_box[0].engine.deregister(mm_data._mr_ptr)
                mm_data._mr_ptr = None

        enc_q, st_q = _make_encoder(
            monkeypatch,
            device_type="cuda",
            pool_bytes=256,
            orig_deregister_fn=_dereg_fail_last,
            stage_batch_fn=lambda _embs: (_ for _ in ()).throw(RuntimeError("stage q fail")),
        )
        enc_q_box[0] = enc_q
        for k_i, b_i in ((k0, 0x11), (k1, 0x22), (k2, 0x33)):
            st_q.cache.put(k_i, _make_tensor(b_i, 2, 4, "cpu", pinned=True, rec=rec))
        ctx_q, reqs_q = _make_fused_ctx(
            [k0, k1, k2], [2, 2, 2], [1, 1, 1], ("q0", "q1", "q2"), device=dev, rec=rec
        )
        orig_pin_fn = epd_encoder._pin_unconfirmed_copy_refs
        try:
            batch_q = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_q, ctx_q, keep_on_gpu=True
            )
            q2_ptr = batch_q.slots[2].data_ptr()
            q2_ref = weakref.ref(batch_q.slots[2])
            monkeypatch.setattr(
                epd_encoder,
                "_pin_unconfirmed_copy_refs",
                lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("pin list OOM")),
            )
            with _isolate_epd_logger():
                caplog.clear()
                with pytest.raises(RuntimeError, match="stage q fail"):
                    enc_q._stage_embeddings(ctx_q, reqs_q, batch_q, keep_on_gpu=True)
                caplog.clear()
            monkeypatch.setattr(epd_encoder, "_pin_unconfirmed_copy_refs", orig_pin_fn)
            del batch_q, ctx_q
            gc.collect()
            assert dereg_calls_9b == ["q2", "q1"], (
                "q1 must still deregister after q2 quarantine OOM"
            )
            assert st_q.pool.in_flight_slots == 0
            assert enc_q._smg_unconfirmed_rids == {"q2"}
            assert q2_ref() is not None, "pre-allocated quarantine chain must retain q2 across GC"
            st_q.pool.close()
            assert list(st_q.registered.keys()) == [q2_ptr], "only q2 should remain registered"
            enc_q._smg_quarantine_head = None
            gc.collect()
            assert q2_ref() is None
        finally:
            monkeypatch.setattr(epd_encoder, "_pin_unconfirmed_copy_refs", orig_pin_fn)
            st_q.pool.close()

        # 9c. A MemoryError inside pool.pin_unconfirmed on one sibling still deregisters earlier
        #     siblings, logs the secondary failure, retains the destination slab across pool
        #     closure and GC, and preserves the original exception.
        pinned_9c = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
        pinned_slabs_9c = len(epd_encoder._PINNED_FAILED_SLABS)

        async def _run_9c():
            enc_p9c, st_p9c = _make_encoder(
                monkeypatch,
                device_type="cuda",
                pool_bytes=256,
                stage_batch_fn=lambda _embs: (_ for _ in ()).throw(RuntimeError("publish 9c")),
            )
            m_9c0 = _make_tensor(0x91, 2, 4, dev, rec=rec)
            m_9c1 = _make_tensor(0x92, 2, 4, dev, rec=rec)
            ctx_9c, reqs_9c = _make_fused_ctx(
                [b"9c0" * 10 + b"00", b"9c1" * 10 + b"11"],
                [2, 2],
                [1, 1],
                ("p9c0", "p9c1"),
                miss_map={0: m_9c0, 1: m_9c1},
                device=dev,
                rec=rec,
            )
            slab_ref = weakref.ref(st_p9c.pool._buffer)
            pool_base, pool_size = st_p9c.pool.base, st_p9c.pool.size_bytes
            try:
                batch_9c = await epd_encoder.cached_compute_direct_embedding(
                    _fallback, enc_p9c, ctx_9c, keep_on_gpu=True
                )
                # Release slot 0 after assembly so req 0 registers as fallback MR and req 1
                # acquires a fresh pool slot whose pin_unconfirmed raises MemoryError.
                st_p9c.pool.discard_prestaged("p9c0")
                hold_alloc = st_p9c.pool.try_alloc(256)
                assert hold_alloc is not None
                orig_reg_9c = enc_p9c._register_shared_mr

                def _reg_9c(mm_data, emb):
                    if mm_data.req_id == "p9c1":
                        st_p9c.pool.release(hold_alloc[2])
                        mode["fail_event_sync"] = True
                    return orig_reg_9c(mm_data, emb)

                enc_p9c._register_shared_mr = _reg_9c
                with monkeypatch.context() as mp:
                    mp.setattr(
                        st_p9c.pool,
                        "pin_unconfirmed",
                        lambda _sid: (_ for _ in ()).throw(MemoryError("pin_unconfirmed OOM")),
                    )
                    with _isolate_epd_logger():
                        caplog.clear()
                        with caplog.at_level(logging.WARNING):
                            with pytest.raises(
                                RuntimeError, match="injected event.synchronize failure"
                            ):
                                enc_p9c._stage_embeddings(
                                    ctx_9c,
                                    reqs_9c,
                                    epd_encoder._PrestagedBatch(
                                        ("p9c0", "p9c1"),
                                        (m_9c0.clone(), batch_9c.slots[1]),
                                        dev,
                                        (4, 4),
                                        None,
                                    ),
                                    keep_on_gpu=True,
                                )
                        log_9c = caplog.text
                        caplog.clear()
                mode.clear()
                assert "Failed to quarantine pool slot" in log_9c
                assert "pin_unconfirmed OOM" in log_9c
                assert st_p9c.registered == {pool_base: pool_size}, (
                    "earlier fallback p9c0 must still deregister after p9c1 pin_unconfirmed OOM"
                )
                assert enc_p9c._smg_unconfirmed_rids == {"p9c0", "p9c1"}
                assert len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS) > pinned_9c
                return slab_ref, st_p9c.registered, pool_base, pool_size
            finally:
                mode.clear()
                st_p9c.pool.close()

        try:
            slab_ref_9c, reg_9c, base_9c, size_9c = await _run_9c()
            gc.collect()
            assert reg_9c == {base_9c: size_9c}
            assert slab_ref_9c() is not None, (
                "still-registered destination slab must stay retained across pool close and GC"
            )
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_9c:]
            del epd_encoder._PINNED_FAILED_SLABS[pinned_slabs_9c:]
            gc.collect()
            assert slab_ref_9c() is None, "only emergency quarantine pins should retain the slab"
        finally:
            mode.clear()
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_9c:]
            del epd_encoder._PINNED_FAILED_SLABS[pinned_slabs_9c:]

        # 9d. _pin_unconfirmed_copy_refs retains buffers independently even if ID tracking fails,
        #     records a zero-alloc fallback so NativeEncoder._finish keeps reservations charged
        #     for affected IDs (and fails closed on overflow) without breaking unaffected IDs.
        class _FailAddSet(set):
            def add(self, _v):
                raise MemoryError("unconfirmed_rids add OOM")

        enc_9d = SimpleNamespace(
            _smg_unconfirmed_rids=_FailAddSet(),
            _smg_unconfirmed_fallback_rids=None,
            _smg_unconfirmed_all=False,
        )
        buf_9d = _make_tensor(0x55, 2, 4, dev, rec=rec)
        ref_9d = weakref.ref(buf_9d)
        pinned_9d = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
        try:
            with pytest.raises(MemoryError, match="unconfirmed_rids add OOM"):
                epd_encoder._pin_unconfirmed_copy_refs(
                    buf_9d, encoder=enc_9d, batch_rids=("r9d-0", "r9d-1")
                )
            del buf_9d
            gc.collect()
            assert (
                ref_9d() is not None and epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[-1] is ref_9d()
            )
            assert enc_9d._smg_unconfirmed_fallback_rids == ("r9d-0", "r9d-1")
            assert enc_9d._smg_unconfirmed_all is False

            with monkeypatch.context() as mp:

                async def _noop_release(_enc, _rid, *, after_abandon=None):
                    return []

                for mod_name in (
                    "sglang",
                    "sglang.srt",
                    "sglang.srt.disaggregation",
                    "sglang.srt.disaggregation.encoder",
                ):
                    mp.setitem(sys.modules, mod_name, SimpleNamespace())
                mp.setitem(
                    sys.modules,
                    "sglang.srt.disaggregation.encoder.server",
                    SimpleNamespace(meta_registry=SimpleNamespace()),
                )
                mp.setattr(epd_encoder, "_release_rank0_request", _noop_release)
                owner_9d = epd_encoder.NativeEncoder(
                    {}, SimpleNamespace(encoder=enc_9d, scheduler=SimpleNamespace())
                )

                async def _run_finish(rid):
                    res_token = object()
                    entry = SimpleNamespace(
                        rid=rid,
                        active=0,
                        shm_name=None,
                        sends={},
                        staging_memory=res_token,
                        closing=SimpleNamespace(cancel=lambda: None),
                    )
                    owner_9d.entries[rid] = entry
                    return await owner_9d._finish(entry, None), res_token

                rcpt_0, tok_0 = await _run_finish("r9d-0")
                rcpt_1, tok_1 = await _run_finish("r9d-1")
                rcpt_ok, tok_ok = await _run_finish("r9d-ok")
                assert (
                    rcpt_0["released"] is False
                    and tok_0 in epd_encoder._PINNED_UNCONFIRMED_COPY_REFS
                )
                assert (
                    rcpt_1["released"] is False
                    and tok_1 in epd_encoder._PINNED_UNCONFIRMED_COPY_REFS
                )
                assert (
                    rcpt_ok["released"] is True
                    and tok_ok not in epd_encoder._PINNED_UNCONFIRMED_COPY_REFS
                )

                with pytest.raises(MemoryError, match="unconfirmed_rids add OOM"):
                    epd_encoder._pin_unconfirmed_copy_refs(
                        object(), encoder=enc_9d, batch_rids=("r9d-2",)
                    )
                assert enc_9d._smg_unconfirmed_all is True
                rcpt_after, tok_after = await _run_finish("r9d-after")
                assert (
                    rcpt_after["released"] is False
                    and tok_after in epd_encoder._PINNED_UNCONFIRMED_COPY_REFS
                )

                # Fallback recording itself latches _smg_unconfirmed_all if comparison/lookup fails.
                class _BadEqTuple(tuple):
                    def __ne__(self, _other):
                        raise MemoryError("fallback compare OOM")

                enc_9d_err = SimpleNamespace(
                    _smg_unconfirmed_rids=_FailAddSet(),
                    _smg_unconfirmed_fallback_rids=_BadEqTuple(("prev",)),
                    _smg_unconfirmed_all=False,
                )
                with pytest.raises(MemoryError, match="unconfirmed_rids add OOM"):
                    epd_encoder._pin_unconfirmed_copy_refs(
                        object(), encoder=enc_9d_err, batch_rids=("next",)
                    )
                assert enc_9d_err._smg_unconfirmed_all is True

                # Pin-list OOM across two batch rollbacks with working set bookkeeping must NOT
                # consume the fallback slot or latch _smg_unconfirmed_all for unrelated requests.
                enc_pin2, st_pin2 = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=2048)
                pinned_slabs_pin2 = len(epd_encoder._PINNED_FAILED_SLABS)
                try:
                    for b_idx, b_rids in enumerate((("p2-a0", "p2-a1"), ("p2-b0", "p2-b1"))):
                        m_a = _make_tensor(0x61 + b_idx * 2, 2, 4, dev, rec=rec)
                        m_b = _make_tensor(0x62 + b_idx * 2, 2, 4, dev, rec=rec)
                        ctx_p2, reqs_p2 = _make_fused_ctx(
                            [
                                f"p2a{b_idx}".encode().ljust(32, b"0"),
                                f"p2b{b_idx}".encode().ljust(32, b"1"),
                            ],
                            [2, 2],
                            [1, 1],
                            b_rids,
                            miss_map={0: m_a, 1: m_b},
                            device=dev,
                            rec=rec,
                        )
                        mode["fail_event_sync"] = True
                        batch_p2 = await epd_encoder.cached_compute_direct_embedding(
                            _fallback, enc_pin2, ctx_p2, keep_on_gpu=True
                        )
                        mp.setattr(
                            epd_encoder,
                            "_pin_unconfirmed_copy_refs",
                            lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("pin-only OOM")),
                        )
                        with _isolate_epd_logger():
                            caplog.clear()
                            with pytest.raises(
                                RuntimeError, match="injected event.synchronize failure"
                            ):
                                enc_pin2._stage_embeddings(
                                    ctx_p2, reqs_p2, batch_p2, keep_on_gpu=True
                                )
                            caplog.clear()
                        mode.clear()
                    mp.setattr(epd_encoder, "_pin_unconfirmed_copy_refs", orig_pin_fn)
                    assert enc_pin2._smg_unconfirmed_rids == {"p2-a0", "p2-a1", "p2-b0", "p2-b1"}
                    assert enc_pin2._smg_unconfirmed_fallback_rids is None
                    assert enc_pin2._smg_unconfirmed_all is False
                    owner_p2 = epd_encoder.NativeEncoder(
                        {}, SimpleNamespace(encoder=enc_pin2, scheduler=SimpleNamespace())
                    )
                    unrel_entry = SimpleNamespace(
                        rid="p2-unrelated",
                        active=0,
                        shm_name=None,
                        sends={},
                        staging_memory=object(),
                        closing=SimpleNamespace(cancel=lambda: None),
                    )
                    owner_p2.entries["p2-unrelated"] = unrel_entry
                    rcpt_unrel = await owner_p2._finish(unrel_entry, None)
                    assert rcpt_unrel["released"] is True
                finally:
                    mode.clear()
                    mp.setattr(epd_encoder, "_pin_unconfirmed_copy_refs", orig_pin_fn)
                    del epd_encoder._PINNED_FAILED_SLABS[pinned_slabs_pin2:]
                    st_pin2.pool.close()
        finally:
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_9d:]

        # 9e. Install-time attribute/dict/rollback OOM never leaves a registered slab leaked.
        for fail_attr in (
            "_smg_quarantine_head",
            "_smg_unconfirmed_rids",
            "_smg_unconfirmed_all",
            "_smg_unconfirmed_fallback_rids",
            "_smg_fused_prestaging_enabled",
            "__dict__",
            "_smg_mooncake_staging_pool",
            "_stage_embeddings",
        ):
            reg_9e, reg_calls_9e = {}, []
            engine_9e = SimpleNamespace(
                register=lambda ptr, n, _r=reg_9e, _c=reg_calls_9e: (
                    _c.append(ptr),
                    _r.__setitem__(ptr, n),
                ),
                deregister=lambda ptr, _r=reg_9e: _r.pop(ptr, None),
            )

            def orig_stage_9e(*_a, **_kw):
                return None

            class _FailInstallEncoder:
                def __init__(self):
                    object.__setattr__(self, "rank", 0)
                    object.__setattr__(self, "transfer_backend", "mooncake")
                    object.__setattr__(self, "device", "cuda")
                    object.__setattr__(self, "gpu_id", 0)
                    object.__setattr__(self, "engine", engine_9e)
                    object.__setattr__(self, "_smg_embedding_data_cls", _FakeEmbeddingData)
                    object.__setattr__(self, "_register_shared_mr", lambda *_a: None)
                    object.__setattr__(self, "_deregister_shared_mr", lambda *_a: None)
                    object.__setattr__(self, "_stage_embedding_batch", lambda *_a: None)
                    object.__setattr__(self, "_stage_embeddings", orig_stage_9e)

                def __getattribute__(self, name):
                    if name == "__dict__" and fail_attr == "__dict__":
                        raise MemoryError("injected __dict__ OOM")
                    return object.__getattribute__(self, name)

                def __setattr__(self, name, value):
                    if name == fail_attr:
                        raise MemoryError(f"injected {fail_attr} OOM")
                    object.__setattr__(self, name, value)

            enc_9e = _FailInstallEncoder()
            monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_k: 256)
            monkeypatch.setattr(epd_encoder, "_resolve_encoder_device", lambda _e: dev)
            with monkeypatch.context() as mp_9e:
                if fail_attr == "_smg_mooncake_staging_pool":
                    mp_9e.setattr(
                        epd_staging_pool,
                        "range",
                        lambda *_a: (_ for _ in ()).throw(MemoryError("range OOM")),
                        raising=False,
                    )
                with pytest.raises(MemoryError, match=f"injected {fail_attr} OOM"):
                    epd_encoder._install_mooncake_staging_pool(enc_9e)
            assert reg_9e == {}, f"slab registration leaked after {fail_attr} OOM"
            if fail_attr == "__dict__" or (
                fail_attr.startswith("_smg_") and fail_attr != "_smg_mooncake_staging_pool"
            ):
                assert reg_calls_9e == [], f"{fail_attr} must run before pool construction"
            assert enc_9e._stage_embeddings is orig_stage_9e

        # 10. Failure storing _smg_staging_event or _smg_pool_lease never recycles an incomplete
        #     slot copy during pending rollback (tested on both fresh-alloc and claim paths).
        for fail_attr in ("_smg_staging_event", "_smg_pool_lease"):

            class _FailAttrEmbeddingData(_FakeEmbeddingData):
                _fail_attr = fail_attr

                def __setattr__(self, name, value):
                    if name == self._fail_attr and value is not None:
                        raise RuntimeError(f"injected {self._fail_attr} failure")
                    super().__setattr__(name, value)

            enc_attr, st_attr = _make_encoder(
                monkeypatch,
                device_type="cuda",
                pool_bytes=256,
                emb_data_cls=_FailAttrEmbeddingData,
            )
            st_attr.cache.put(k0, _make_tensor(0x11, 2, 4, "cpu", pinned=True, rec=rec))
            st_attr.cache.put(k1, _make_tensor(0x22, 2, 4, "cpu", pinned=True, rec=rec))
            ctx_attr, reqs_attr = _make_fused_ctx(
                [k0, k1], [2, 2], [1, 1], ("at0", "at1"), device=dev, rec=rec
            )
            try:
                batch_attr = await epd_encoder.cached_compute_direct_embedding(
                    _fallback, enc_attr, ctx_attr, keep_on_gpu=True
                )
                # 10a. Fresh-allocation path inside register_shared_mr.
                st_attr.pool.discard_prestaged("at0")
                assert st_attr.pool.in_flight_slots == 0
                ctx_attr.items_per_req = [1]
                rec["event_records"].clear()
                rec["event_syncs"].clear()
                with pytest.raises(RuntimeError, match=f"injected {fail_attr} failure"):
                    enc_attr._stage_embeddings(
                        ctx_attr,
                        [reqs_attr[1]],
                        epd_encoder._PrestagedBatch(
                            ("at1",), (batch_attr.slots[1],), dev, (2, 4), None
                        ),
                        keep_on_gpu=True,
                    )
                gc.collect()
                if fail_attr == "_smg_staging_event":
                    # Lease was never exposed; GC deferred release until the recorded event completes.
                    assert st_attr.pool.in_flight_slots == 1
                    rec["event_records"][-1].synchronize()
                    assert st_attr.pool.in_flight_slots == 0
                else:
                    # Event was stored first, so pending rollback synced it before slot release.
                    assert len(rec["event_syncs"]) == 1
                    assert st_attr.pool.in_flight_slots == 0

                # 10b. Claim-prestaged path with a pending CUDA event.
                m_claim0 = _make_tensor(0x81, 2, 4, dev, rec=rec)
                m_claim1 = _make_tensor(0x82, 2, 4, dev, rec=rec)
                enc_cl, st_cl = _make_encoder(
                    monkeypatch,
                    device_type="cuda",
                    pool_bytes=512,
                    emb_data_cls=_FailAttrEmbeddingData,
                )
                ctx_cl, reqs_cl = _make_fused_ctx(
                    [b"cl0" * 10 + b"00", b"cl1" * 10 + b"11"],
                    [2, 2],
                    [1, 1],
                    ("cl0", "cl1"),
                    miss_map={0: m_claim0, 1: m_claim1},
                    device=dev,
                    rec=rec,
                )
                try:
                    batch_cl = await epd_encoder.cached_compute_direct_embedding(
                        _fallback, enc_cl, ctx_cl, keep_on_gpu=True
                    )
                    assert batch_cl.event is not None and st_cl.pool.in_flight_slots == 2
                    rec["event_syncs"].clear()
                    with pytest.raises(RuntimeError, match=f"injected {fail_attr} failure"):
                        enc_cl._stage_embeddings(ctx_cl, reqs_cl, batch_cl, keep_on_gpu=True)
                    gc.collect()
                    if fail_attr == "_smg_staging_event":
                        # Claimed cl0's lease was not exposed; both cl0 and unclaimed cl1 stay
                        # deferred until batch_cl.event completes.
                        assert st_cl.pool.in_flight_slots == 2
                        batch_cl.event.synchronize()
                        assert st_cl.pool.in_flight_slots == 0
                    else:
                        assert len(rec["event_syncs"]) == 1
                        assert st_cl.pool.in_flight_slots == 0
                finally:
                    st_cl.pool.close()
            finally:
                st_attr.pool.close()
    finally:
        st.pool.close()


@pytest.mark.asyncio
async def test_fused_defensive_guards_and_fallback_delegation(monkeypatch):
    """Mismatched staging falls back safely; sync failure quarantines slots across GC."""
    mode = {}
    _fake_torch, rec = _install_fake_torch(monkeypatch, device_type="cuda", mode=mode)
    dev = _FakeDevice("cuda", 0)
    encoder, st = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=4096)
    k0, k1 = b"d" * 32, b"e" * 32
    h0 = _make_tensor(0x21, 2, 4, "cpu", pinned=True, rec=rec)
    h1 = _make_tensor(0x22, 3, 4, "cpu", pinned=True, rec=rec)
    st.cache.put(k0, h0)
    st.cache.put(k1, h1)

    async def _fallback(*_a, **_kw):
        pytest.fail("unexpected fallback")

    try:
        # 1. Defensive guards bypass fused pre-staging and return a plain fused tensor.
        for bad_rids, bad_items in (
            (("dup", "dup"), [1, 1]),
            (("only-one",), [1, 1]),
            (("ok0", "ok1"), [True, 1]),
        ):
            ctx_bad, _ = _make_fused_ctx([k0, k1], [2, 3], bad_items, bad_rids, device=dev, rec=rec)
            plain = await epd_encoder.cached_compute_direct_embedding(
                _fallback, encoder, ctx_bad, keep_on_gpu=True
            )
            assert not isinstance(plain, epd_encoder._PrestagedBatch)
            assert plain.raw_bytes() == h0.raw_bytes() + h1.raw_bytes()
            assert st.pool.in_flight_slots == 0

        # 1b. Existing pre-staged collision on any req_id or missing EmbeddingData disables fused.
        ctx_hold, _ = _make_fused_ctx([k0], [2], [1], ("held",), device=dev, rec=rec)
        held_t = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_hold, keep_on_gpu=True
        )
        assert st.pool.has_prestaged("held")
        ctx_coll, _ = _make_fused_ctx(
            [k0, k1], [2, 3], [1, 1], ("held", "fresh"), device=dev, rec=rec
        )
        plain_coll = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_coll, keep_on_gpu=True
        )
        assert not isinstance(plain_coll, epd_encoder._PrestagedBatch)
        st.pool.discard_prestaged("held")
        del held_t, ctx_hold
        assert st.pool.in_flight_slots == 0

        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "sglang.srt.disaggregation.encoder.receiver", None)
            mp.setitem(sys.modules, "sglang.srt.disaggregation.encoder.server", None)
            enc_no_cls, st_no_cls = _make_encoder(
                monkeypatch, device_type="cuda", pool_bytes=4096, emb_data_cls=None
            )
            try:
                assert enc_no_cls._smg_fused_prestaging_enabled is False
            finally:
                st_no_cls.pool.close()

        # 1c. SMG_SGLANG_ENCODER_MOONCAKE_POOL_MB=0 disables the pool and fused pre-staging cleanly.
        monkeypatch.setenv(epd_encoder.MOONCAKE_POOL_MB_ENV, "0")
        enc_off = SimpleNamespace(
            rank=0,
            transfer_backend="mooncake",
            device="cuda",
            gpu_id=0,
            engine=encoder.engine,
            _register_shared_mr=lambda *_a: None,
            _deregister_shared_mr=lambda *_a: None,
            _stage_embedding_batch=lambda *_a: None,
            _stage_embeddings=lambda *_a, **_kw: None,
        )
        assert epd_encoder._install_mooncake_staging_pool(enc_off) is None
        assert getattr(enc_off, "_smg_fused_prestaging_enabled", False) is False
        monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)

        # 2. keep_on_gpu=False in _stage_embeddings materializes torch.cat,
        #    discards pre-staged slots, and delegates to orig_stage_embeddings.
        ctx_fb, reqs_fb = _make_fused_ctx(
            [k0, k1], [2, 3], [1, 1], ("fb0", "fb1"), device=dev, rec=rec
        )
        batch_fb = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_fb, keep_on_gpu=True
        )
        assert isinstance(batch_fb, epd_encoder._PrestagedBatch) and st.pool.in_flight_slots == 2
        res_fb = encoder._stage_embeddings(ctx_fb, reqs_fb, batch_fb, keep_on_gpu=False)
        assert res_fb == [("orig", "fb0", (5, 4)), ("orig", "fb1", (5, 4))]
        assert st.orig_stage_calls[-1][1].raw_bytes() == h0.raw_bytes() + h1.raw_bytes()
        assert st.pool.in_flight_slots == 0

        # 2b. Reversed/mismatched requests reject loudly without misassociating embeddings.
        ctx_mm, reqs_mm = _make_fused_ctx(
            [k0, k1], [2, 3], [1, 1], ("mm0", "mm1"), device=dev, rec=rec
        )
        batch_mm = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_mm, keep_on_gpu=True
        )
        orig_calls_before = len(st.orig_stage_calls)
        rec["cats"].clear()
        with pytest.raises(ValueError, match="do not match assembled request IDs"):
            encoder._stage_embeddings(ctx_mm, [reqs_mm[1], reqs_mm[0]], batch_mm, keep_on_gpu=True)
        assert len(st.orig_stage_calls) == orig_calls_before and rec["cats"] == []
        assert st.pool.in_flight_slots == 0

        # 3. Fallback drain failure pins slots and disarms holders so GC cannot recycle them.
        ctx_pin, reqs_pin = _make_fused_ctx(
            [k0, k1], [2, 3], [1, 1], ("pin0", "pin1"), device=dev, rec=rec
        )
        batch_pin = await epd_encoder.cached_compute_direct_embedding(
            _fallback, encoder, ctx_pin, keep_on_gpu=True
        )
        mode["fail_event_sync"] = True
        mode["fail_stream_sync"] = True
        mode["fail_dev_sync"] = True
        pinned_before = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
        try:
            with pytest.raises(
                RuntimeError, match="device sync failed during fused staging fallback"
            ):
                encoder._stage_embeddings(ctx_pin, reqs_pin, batch_pin, keep_on_gpu=False)
            del batch_pin, ctx_pin
            gc.collect()
            assert st.pool.in_flight_slots == 2
            assert len(st.pool._pinned_failed_slots) == 2
            assert st.pool._prestaged == {}
        finally:
            mode.clear()
            del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_before:]

        # 3b. Fence-prep failure aborts before torch.cat submits so slots release safely.
        enc_prep, st_prep = _make_encoder(monkeypatch, device_type="cuda", pool_bytes=4096)
        st_prep.cache.put(k0, h0)
        st_prep.cache.put(k1, h1)
        ctx_prep, reqs_prep = _make_fused_ctx(
            [k0, k1], [2, 3], [1, 1], ("pr0", "pr1"), device=dev, rec=rec
        )
        try:
            batch_prep = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_prep, ctx_prep, keep_on_gpu=True
            )
            rec["cats"].clear()
            mode["fail_event_init"] = True
            with pytest.raises(RuntimeError, match="injected Event\\(\\) failure"):
                enc_prep._stage_embeddings(ctx_prep, reqs_prep, batch_prep, keep_on_gpu=False)
            assert rec["cats"] == [] and st_prep.pool.in_flight_slots == 0
            assert len(st_prep.pool._pinned_failed_slots) == 0

            # 3c. Post-cat event.record failure with failed backup sync quarantines slots.
            mode.clear()
            batch_rec = await epd_encoder.cached_compute_direct_embedding(
                _fallback, enc_prep, ctx_prep, keep_on_gpu=True
            )
            mode["fail_event_record"] = True
            mode["fail_stream_sync"] = True
            mode["fail_dev_sync"] = True
            pinned_rec = len(epd_encoder._PINNED_UNCONFIRMED_COPY_REFS)
            try:
                with pytest.raises(RuntimeError, match="injected event.record failure"):
                    enc_prep._stage_embeddings(ctx_prep, reqs_prep, batch_rec, keep_on_gpu=False)
                del batch_rec, ctx_prep
                gc.collect()
                assert st_prep.pool.in_flight_slots == 2
                assert len(st_prep.pool._pinned_failed_slots) == 2
            finally:
                mode.clear()
                del epd_encoder._PINNED_UNCONFIRMED_COPY_REFS[pinned_rec:]
        finally:
            mode.clear()
            st_prep.pool.close()
    finally:
        st.pool.close()


@pytest.mark.asyncio
async def test_fused_prestaging_with_real_torch_tensors(monkeypatch):
    """Real PyTorch end-to-end check (CUDA when available, otherwise CPU)."""
    torch = pytest.importorskip("torch")
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    registered, staged_batches = {}, []
    engine = SimpleNamespace(
        register=lambda ptr, n: registered.__setitem__(ptr, n),
        deregister=lambda ptr: registered.pop(ptr, None),
    )
    cache = epd_encoder.PerItemEmbeddingCache(1024 * 1024)
    try:
        import sglang.srt.disaggregation.encoder.receiver as _sgl_receiver

        has_real_emb_cls = hasattr(_sgl_receiver, "EmbeddingData")
    except Exception:
        has_real_emb_cls = False
    encoder = SimpleNamespace(
        rank=0,
        tp_size=1,
        transfer_backend="mooncake",
        device=dev.type,
        gpu_id=0,
        engine=engine,
        _smg_item_cache_budget_bytes=cache.max_bytes,
        _smg_item_cache=cache,
        _register_shared_mr=lambda mm, emb: setattr(mm, "_mr_ptr", emb.data_ptr()),
        _deregister_shared_mr=lambda mm: setattr(mm, "_mr_ptr", None),
        _stage_embedding_batch=staged_batches.extend,
        _stage_embeddings=lambda *_a, **_kw: pytest.fail("fused pre-staging must bypass fallback"),
        _build_model_mm_items=lambda _f, _p, idxs, _m: list(idxs),
    )
    if not has_real_emb_cls:
        encoder._smg_embedding_data_cls = _FakeEmbeddingData
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_kw: 64 * 1024)
    monkeypatch.setattr(epd_encoder, "_resolve_encoder_device", lambda _e: dev)
    pool = epd_encoder._install_mooncake_staging_pool(encoder)
    assert pool is not None and encoder._smg_fused_prestaging_enabled

    t0 = torch.arange(24, dtype=torch.float16).reshape(3, 8)
    t1 = torch.arange(100, 116, dtype=torch.float16).reshape(2, 8)
    t2 = torch.arange(200, 232, dtype=torch.float16).reshape(4, 8)
    if dev.type == "cuda":
        t0, t1 = t0.pin_memory(), t1.pin_memory()
    k0, k1, k2 = b"r0" * 16, b"r1" * 16, b"r2" * 16
    cache.put(k0, t0)
    cache.put(k1, t1)

    preproc = SimpleNamespace(
        _smg_item_keys=[k0, k1, k2],
        _smg_batch_rids=("real-0", "real-1"),
        token_counts=[3, 2, 4],
        grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 4]]),
        mm_inputs={},
    )
    ctx = SimpleNamespace(
        req_id="real-0",
        preprocess_result=preproc,
        items_per_req=[2, 1],
        num_items=3,
        modality=SimpleNamespace(name="IMAGE"),
        is_health_check=False,
        use_global_cache=False,
        mm_feature=None,
        get_feature_fn=lambda _idxs: t2.to(dev),
        aux_data={},
    )
    reqs = [
        {"req_id": "real-0", "num_parts": 1, "part_idx": 0},
        {"req_id": "real-1", "num_parts": 1, "part_idx": 0},
    ]
    try:
        batch = await epd_encoder.cached_compute_direct_embedding(
            lambda *_a, **_kw: pytest.fail("unexpected fallback"),
            encoder,
            ctx,
            keep_on_gpu=True,
        )
        assert isinstance(batch, epd_encoder._PrestagedBatch)
        res = encoder._stage_embeddings(ctx, reqs, batch, keep_on_gpu=True)
        assert pool.direct_hits == 2
        assert res == [(80, 5, 8, None, None), (64, 4, 8, None, None)]
        assert torch.equal(staged_batches[0].embedding.cpu(), torch.cat([t0, t1], dim=0))
        assert torch.equal(staged_batches[1].embedding.cpu(), t2)
        for mm in staged_batches:
            encoder._deregister_shared_mr(mm)
        assert pool.in_flight_slots == 0
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_fused_prestaging_matches_real_sglang_stage_embeddings_parity(monkeypatch):
    """Compare real MMEncoder._stage_embeddings against the _PrestagedBatch fast path."""
    torch = pytest.importorskip("torch")
    server_mod = pytest.importorskip("sglang.srt.disaggregation.encoder.server")
    preproc_mod = pytest.importorskip("sglang.srt.disaggregation.encoder.preprocessor")
    try:
        from sglang.srt.managers.req_types import Modality
    except ImportError:
        from sglang.srt.managers.schedule_batch import Modality

    MMEncoder = server_mod.MMEncoder
    EncodeContext = server_mod.EncodeContext
    EncoderPreprocessResult = preproc_mod.EncoderPreprocessResult

    def _make_real_encoder():
        registered = {}
        engine = SimpleNamespace(
            register=lambda ptr, n: registered.__setitem__(ptr, n),
            deregister=lambda ptr: registered.pop(ptr, None),
        )
        enc = MMEncoder.__new__(MMEncoder)
        enc.rank = 0
        enc.transfer_backend = "mooncake"
        enc.use_mooncake = True
        enc.device = "cpu"
        enc.gpu_id = 0
        enc.engine = engine
        enc.req_states = {}
        enc.abandoned_req_ids = set()
        enc._embedding_dtype = torch.float16
        enc._element_size = 2
        return enc

    enc_ref, enc_fast = _make_real_encoder(), _make_real_encoder()
    monkeypatch.delenv(epd_encoder.MOONCAKE_POOL_MB_ENV, raising=False)
    monkeypatch.setattr(epd_encoder, "_mooncake_staging_pool_bytes", lambda _d, **_k: 64 * 1024)
    pool_fast = epd_encoder._install_mooncake_staging_pool(enc_fast)
    assert pool_fast is not None and enc_fast._smg_fused_prestaging_enabled

    requests = [
        {"req_id": "par-0", "num_parts": 2, "part_idx": 0},
        {"req_id": "par-1", "num_parts": 1, "part_idx": 0},
    ]
    grid = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 4, 4]], dtype=torch.int64)
    aux = {"original_image_sizes": [(16, 16), (32, 32), (64, 64)], "extra_tag": "parity"}
    t0 = torch.arange(24, dtype=torch.float16).reshape(3, 8)
    t1 = torch.arange(100, 116, dtype=torch.float16).reshape(2, 8)
    t2 = torch.arange(200, 232, dtype=torch.float16).reshape(4, 8)
    fused_ref = torch.cat([t0, t1, t2], dim=0)

    def _make_ctx():
        preproc = EncoderPreprocessResult(mm_inputs={}, grid_thw=grid, token_counts=[3, 2, 4])
        preproc._smg_batch_rids = ("par-0", "par-1")
        return EncodeContext(
            req_id="par-0",
            modality=Modality.IMAGE,
            preprocess_result=preproc,
            get_feature_fn=lambda _items: None,
            mm_feature=None,
            num_items=3,
            items_per_req=[2, 1],
            aux_data=dict(aux),
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=False,
        )

    ctx_ref, ctx_fast = _make_ctx(), _make_ctx()
    ref_states = [enc_ref._acquire_encode_ref(r["req_id"]) for r in requests]
    fast_states = [enc_fast._acquire_encode_ref(r["req_id"]) for r in requests]
    try:
        res_ref = enc_ref._stage_embeddings(ctx_ref, requests, fused_ref, keep_on_gpu=True)
        if inspect.isawaitable(res_ref):
            res_ref = await res_ref

        batch_fast = await epd_encoder._assemble_embedding_slices(
            [t0, t1, t2],
            torch.device("cpu"),
            staging_pool=pool_fast,
            req_id="par-0",
            items_per_req=[2, 1],
            owner=ctx_fast.preprocess_result,
            encoder=enc_fast,
            batch_rids=("par-0", "par-1"),
        )
        assert isinstance(batch_fast, epd_encoder._PrestagedBatch)
        res_fast = enc_fast._stage_embeddings(ctx_fast, requests, batch_fast, keep_on_gpu=True)
        if inspect.isawaitable(res_fast):
            res_fast = await res_fast

        assert res_fast == res_ref
        assert pool_fast.direct_hits == 2
        for req in requests:
            mm_ref = enc_ref.req_states[req["req_id"]].embedding_data
            mm_fast = enc_fast.req_states[req["req_id"]].embedding_data
            assert (mm_fast.req_id, mm_fast.num_parts, mm_fast.part_idx, mm_fast.modality) == (
                mm_ref.req_id,
                mm_ref.num_parts,
                mm_ref.part_idx,
                mm_ref.modality,
            )
            assert mm_fast.shape == mm_ref.shape and mm_fast.dtype == mm_ref.dtype
            assert torch.equal(mm_fast.grid_dim, mm_ref.grid_dim)
            assert mm_fast.original_image_sizes == mm_ref.original_image_sizes
            assert mm_fast.extra_tag == mm_ref.extra_tag
            assert torch.equal(mm_fast.embedding, mm_ref.embedding)
            enc_ref._deregister_shared_mr(mm_ref)
            enc_fast._deregister_shared_mr(mm_fast)
        assert pool_fast.in_flight_slots == 0
    finally:
        for s in ref_states:
            await enc_ref._release_encode_ref(s)
        for s in fast_states:
            await enc_fast._release_encode_ref(s)
        pool_fast.close()
