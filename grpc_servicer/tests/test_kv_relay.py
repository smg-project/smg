"""The KV-event relay: parity with the Rust normalizer on the engines' wire
shapes, lenient decoding, and multi-rank streaming with per-rank replay over
real ZMQ and gRPC (no engine needed)."""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import pytest_asyncio

pytest.importorskip("smg_grpc_proto")
grpc = pytest.importorskip("grpc")
zmq = pytest.importorskip("zmq")
msgspec = pytest.importorskip("msgspec")
import zmq.asyncio  # noqa: E402, F811
from smg_grpc_proto.generated import common_pb2  # noqa: E402
from smg_grpc_servicer import kv_relay  # noqa: E402

TIERS = {
    "device": common_pb2.KV_CACHE_TIER_DEVICE,
    "host": common_pb2.KV_CACHE_TIER_HOST,
    "disk": common_pb2.KV_CACHE_TIER_DISK,
    "external": common_pb2.KV_CACHE_TIER_EXTERNAL,
}
U64 = (1 << 64) - 1


def _optional(message, name):
    return getattr(message, name) if message.HasField(name) else None


def _key_shape(key):
    which = key.WhichOneof("key")
    if which == "blob":
        return {"blob_len": len(key.blob)}
    if which == "multimodal":
        return {"multimodal": [key.multimodal.identifier, key.multimodal.offset]}
    return {which: getattr(key, which)}


# ---------------------------------------------------------------------------
# Parity with the Rust relay
#
# The scenarios of ``crates/engine_servicer/tests/unit/kv_wire/tests/shapes.rs``, encoded
# here with msgspec through mirrors of the engines' own structs so the bytes
# are what the publishers put on the wire:
#
# - vLLM ``vllm/distributed/kv_events.py``: ``EventBatch`` is ``array_like``
#   (``[ts, events, data_parallel_rank]``), events are tagged maps (``type``)
#   with ``omit_defaults``; required fields are present even when nil.
# - SGLang ``python/sglang/srt/disaggregation/kv_events.py``: the same shape,
#   ``attn_dp_rank`` in the batch's third slot (nil when unset, SGLang's batch
#   does not omit defaults), ``medium``, ``cache_salt`` and ``session_id``
#   omitted when None, bigram pages as ``[t, t+1]`` cells.
# - The legacy layout both engines used before the map encoding: the same
#   structs with ``array_like=True``, tag first, every field in declaration
#   order and nil when unset (``omit_defaults`` does not thin an array).
#
# Each scenario is a sequence of batches (one ZMQ message each) with the
# normalizer's expected output: the forwarded events in order and the
# counters, keyed by the relay's ``DropReason`` names. The expectations are
# written by hand next to the events, as the rules in
# ``crates/engine_servicer/src/kv_wire.rs`` say; the Rust test asserts the
# same ones, which keeps the two relays in step.
# ---------------------------------------------------------------------------


def _vllm_structs(array_like):
    """vLLM's event structs; ``array_like`` selects the legacy layout."""

    class EventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
        ts: float
        events: list
        data_parallel_rank: int | None = None

    class KVCacheEvent(
        msgspec.Struct, array_like=array_like, omit_defaults=True, gc=False, tag=True
    ):
        pass

    class BlockStored(KVCacheEvent):
        block_hashes: list
        parent_block_hash: int | bytes | None
        token_ids: list
        block_size: int
        lora_id: int | None
        medium: str | None
        lora_name: str | None
        extra_keys: list | None = None
        group_idx: int | None = None
        kv_cache_spec_kind: str | None = None
        kv_cache_spec_sliding_window: int | None = None
        locality: str | None = None
        ownership: str | None = None
        session_id: str | None = None

    class BlockRemoved(KVCacheEvent):
        block_hashes: list
        medium: str | None
        group_idx: int | None = None
        locality: str | None = None
        ownership: str | None = None

    class AllBlocksCleared(KVCacheEvent):
        pass

    class BlockMigrated(KVCacheEvent):
        """An event type the relay does not know (stands in for a future one)."""

        block_hashes: list
        destination: str

    return EventBatch, BlockStored, BlockRemoved, AllBlocksCleared, BlockMigrated


def _sglang_structs(array_like):
    """SGLang's event structs; ``array_like`` selects the legacy layout."""

    class EventBatch(msgspec.Struct, array_like=True, gc=False):
        ts: float
        events: list
        attn_dp_rank: int | None = None

    class KVCacheEvent(
        msgspec.Struct, array_like=array_like, omit_defaults=True, gc=False, tag=True
    ):
        pass

    class BlockStored(KVCacheEvent):
        block_hashes: list
        parent_block_hash: int | None
        token_ids: list  # ints, or [t, t+1] pairs under bigram hashing
        block_size: int
        lora_id: int | None
        medium: str | None = None
        cache_salt: str | None = None
        session_id: str | None = None

    class BlockRemoved(KVCacheEvent):
        block_hashes: list
        medium: str | None = None

    class AllBlocksCleared(KVCacheEvent):
        pass

    class BlockMigrated(KVCacheEvent):
        block_hashes: list
        destination: str

    return EventBatch, BlockStored, BlockRemoved, AllBlocksCleared, BlockMigrated


def _digest(label):
    return hashlib.sha256(label.encode()).digest()


def _as_i64(value):
    value &= U64
    return value - (1 << 64) if value >= 1 << 63 else value


def _vllm_int(label):
    """vLLM's integer form: the low 64 bits of the digest, unsigned."""
    return int.from_bytes(_digest(label), "big") & U64


def _vllm_expected(label):
    """What the relay forwards for either form of a vLLM hash."""
    return _as_i64(_vllm_int(label))


def _sglang_int(label):
    """SGLang's integer form: the high 64 bits of the digest, signed."""
    return int.from_bytes(_digest(label)[:8], "big", signed=True)


def _stored_expect(
    hashes,
    tokens,
    *,
    dp_rank=0,
    parent=None,
    tier="device",
    cache_level=None,
    lora_name=None,
    cache_salt=None,
    group_idx=None,
    session_id=None,
    extra_keys=None,
):
    return {
        "kind": "stored",
        "dp_rank": dp_rank,
        "hashes": hashes,
        "parent": parent,
        "tier": tier,
        "cache_level": cache_level,
        "tokens": tokens,
        "lora_name": lora_name,
        "cache_salt": cache_salt,
        "group_idx": group_idx,
        "session_id": session_id,
        "extra_keys": extra_keys,
    }


def _removed_expect(hashes, *, dp_rank=0, tier="device", cache_level=None):
    return {
        "kind": "removed",
        "dp_rank": dp_rank,
        "hashes": hashes,
        "tier": tier,
        "cache_level": cache_level,
    }


def _cleared_expect(*, dp_rank=0):
    return {"kind": "cleared", "dp_rank": dp_rank}


def _vllm_scenario(array_like):
    """Both hash forms, a sliding-window group in both of its shapes, a second
    physical copy with per-copy removals, the offload tiers and every drop
    rule, a pool reset, a LoRA request with a multimodal item, a cache salt
    and a prompt embeddings digest whose child inherits the salt, and a
    second DP rank."""
    EventBatch, Stored, Removed, Cleared, Migrated = _vllm_structs(array_like)
    bs = 4
    h = {name: _vllm_int(f"vllm-{name}") for name in "abcdefghijk"}
    e = {name: _vllm_expected(f"vllm-{name}") for name in "abcdefghijk"}
    d1, d2 = _digest("vllm-digest-1"), _digest("vllm-digest-2")
    embeds = _digest("vllm-prompt-embeds")
    # The low 64 bits of a digest can exceed i64::MAX; make sure one does.
    assert any(v >= 1 << 63 for v in h.values()), "pick labels with a high bit set"

    def gpu_stored(hashes, parent, tokens, **kw):
        kw.setdefault("medium", "GPU")
        kw.setdefault("group_idx", 0)
        kw.setdefault("kv_cache_spec_kind", "full_attention")
        return Stored(
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=tokens,
            block_size=kw.pop("block_size", bs),
            lora_id=kw.pop("lora_id", None),
            lora_name=kw.pop("lora_name", None),
            **kw,
        )

    batches = []
    forwarded = []

    # Batch 0: a plain chain in both hash forms; the sliding-window group in
    # both of its shapes.
    batches.append(
        EventBatch(
            ts=1700000000.0,
            data_parallel_rank=0,
            events=[
                gpu_stored([h["a"], h["b"]], None, list(range(1, 9)), session_id="req-1"),
                # Sliding-window group: more tokens than hashes x block size,
                # no hashes at all. Dropped by the group gate.
                gpu_stored(
                    [],
                    None,
                    list(range(1, 9)),
                    group_idx=1,
                    kv_cache_spec_kind="sliding_window",
                    kv_cache_spec_sliding_window=128,
                ),
                # The same group's usual shape: token_ids span the whole
                # computed range and block_hashes name only the window's last
                # blocks. Dropped whole by the group gate, never sliced from
                # the head.
                gpu_stored(
                    [h["k"]],
                    None,
                    list(range(1, 25)),
                    group_idx=1,
                    kv_cache_spec_kind="sliding_window",
                    kv_cache_spec_sliding_window=128,
                ),
                # Raw digests (VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0), the
                # parent given as an int, no extra keys on either block.
                gpu_stored([d1, d2], h["b"], list(range(9, 17)), extra_keys=[None, None]),
            ],
        )
    )
    forwarded += [
        _stored_expect(
            [e["a"], e["b"]],
            [[1, 2, 3, 4], [5, 6, 7, 8]],
            group_idx=0,
            session_id="req-1",
        ),
        _stored_expect(
            [_as_i64(int.from_bytes(d1[-8:], "big")), _as_i64(int.from_bytes(d2[-8:], "big"))],
            [[9, 10, 11, 12], [13, 14, 15, 16]],
            parent=e["b"],
            group_idx=0,
        ),
    ]

    # Batch 1: a second physical copy, per-copy removals, offload tiers and
    # every other drop rule.
    batches.append(
        EventBatch(
            ts=1700000001.0,
            data_parallel_rank=0,
            events=[
                gpu_stored([h["a"], h["b"]], None, list(range(1, 9))),  # duplicate copy
                Removed(block_hashes=[h["a"]], medium="GPU", group_idx=0),
                Removed(block_hashes=[h["a"]], medium="GPU", group_idx=0),  # other copy
                # CPU offload placeholder: a chunk key, no tokens, block_size 0.
                gpu_stored([h["c"]], None, [], medium="CPU", block_size=0, kv_cache_spec_kind=None),
                Removed(block_hashes=[h["c"]], medium="CPU", group_idx=0),
                gpu_stored([h["d"]], None, [1, 2, 3, 4], medium="STORAGE", locality="REMOTE"),
                gpu_stored(
                    [h["d"]],
                    None,
                    [1, 2, 3, 4],
                    medium="STORAGE",
                    locality="LOCAL",
                    ownership="kvcr",
                ),
                gpu_stored([h["d"]], None, [1, 2, 3, 4], medium="STORAGE", locality="LOCAL"),
                gpu_stored([h["f"]], None, [1, 2, 3, 4], medium="MARS"),
                gpu_stored([h["g"]], None, [1, 2, 3, 4, 5, 6]),  # unaligned
                gpu_stored([h["i"]], h["i"], [1, 2, 3, 4]),  # parent is itself
                Migrated(block_hashes=[h["j"]], destination="peer"),
                # Malformed: hashes are not a list. Written out by hand
                # because no struct produces it.
                (
                    ["BlockStored", "nope", None, [1, 2, 3, 4], bs]
                    if array_like
                    else {
                        "type": "BlockStored",
                        "block_hashes": "nope",
                        "parent_block_hash": None,
                        "token_ids": [1, 2, 3, 4],
                        "block_size": bs,
                    }
                ),
            ],
        )
    )
    forwarded += [
        _stored_expect([e["a"], e["b"]], [[1, 2, 3, 4], [5, 6, 7, 8]], group_idx=0),
        _removed_expect([e["a"]]),
        _removed_expect([e["a"]]),
        _removed_expect([e["c"]], tier="host", cache_level=1),
        _stored_expect([e["d"]], [[1, 2, 3, 4]], tier="disk", cache_level=2, group_idx=0),
    ]

    # Batch 2: the pool reset, then the chain again (not a duplicate any more).
    batches.append(
        EventBatch(
            ts=1700000002.0,
            data_parallel_rank=0,
            events=[
                Cleared(),
                gpu_stored([h["a"], h["b"]], None, list(range(1, 9))),
            ],
        )
    )
    forwarded += [
        _cleared_expect(),
        _stored_expect([e["a"], e["b"]], [[1, 2, 3, 4], [5, 6, 7, 8]], group_idx=0),
    ]

    # Batch 3: a LoRA request with a multimodal item, a cache salt and prompt
    # embeddings; the salt rides in block 0's extra keys only and the child
    # inherits it.
    batches.append(
        EventBatch(
            ts=1700000003.0,
            data_parallel_rank=0,
            events=[
                gpu_stored(
                    [h["e"]],
                    None,
                    [1, 2, 3, 4],
                    lora_id=7,
                    lora_name="adapter",
                    extra_keys=[("adapter", ("mm-abc", 0), "salt-1", embeds)],
                    session_id="req-2",
                ),
                gpu_stored(
                    [h["h"]],
                    h["e"],
                    [5, 6, 7, 8],
                    lora_id=7,
                    lora_name="adapter",
                    extra_keys=[("adapter",)],
                    session_id="req-2",
                ),
            ],
        )
    )
    forwarded += [
        _stored_expect(
            [e["e"]],
            [[1, 2, 3, 4]],
            lora_name="adapter",
            cache_salt="salt-1",
            group_idx=0,
            session_id="req-2",
            extra_keys=[
                [
                    {"text": "adapter"},
                    {"multimodal": ["mm-abc", 0]},
                    {"text": "salt-1"},
                    {"blob_len": 32},
                ]
            ],
        ),
        _stored_expect(
            [e["h"]],
            [[5, 6, 7, 8]],
            parent=e["e"],
            lora_name="adapter",
            cache_salt="salt-1",
            group_idx=0,
            session_id="req-2",
            extra_keys=[[{"text": "adapter"}]],
        ),
    ]

    # Batch 4: another DP rank stores the same hashes; seen-sets are per rank.
    batches.append(
        EventBatch(
            ts=1700000004.0,
            data_parallel_rank=1,
            events=[gpu_stored([h["a"], h["b"]], None, list(range(1, 9)))],
        )
    )
    forwarded += [
        _stored_expect([e["a"], e["b"]], [[1, 2, 3, 4], [5, 6, 7, 8]], dp_rank=1, group_idx=0),
    ]

    counts = {
        "forwarded_stored": 8,
        "forwarded_removed": 3,
        "forwarded_cleared": 1,
        "duplicate_stores": 1,
        "bigram_stores": 0,
        "dropped": {
            "non_main_attention_group": 2,
            "placeholder": 1,
            "non_local_locality": 1,
            "unsupported_ownership": 1,
            "unknown_medium": 1,
            "unaligned_blocks": 1,
            "self_referencing_hashes": 1,
            "unknown_type": 1,
            "malformed": 1,
        },
    }
    return batches, {"forwarded": forwarded, "counts": counts}


def _sglang_scenario(array_like):
    """The startup clear, a chain with a coalesced two-page store, HiCache
    write-through, a salted chain, an Eagle bigram page, the DISK and
    EXTERNAL media, an unknown event type and a second attention DP rank."""
    EventBatch, Stored, Removed, Cleared, Migrated = _sglang_structs(array_like)
    bs = 4
    s = {name: _sglang_int(f"sglang-{name}") for name in "abcdefgh"}
    assert any(v < 0 for v in s.values()), "pick labels with a negative i64"

    def stored(hashes, parent, tokens, **kw):
        kw.setdefault("medium", "GPU")
        return Stored(
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=tokens,
            block_size=bs,
            lora_id=None,
            **kw,
        )

    batches = []
    forwarded = []

    # Batch 0: the first batch after startup clears.
    batches.append(EventBatch(ts=1700000000.0, attn_dp_rank=0, events=[Cleared()]))
    forwarded += [_cleared_expect()]

    # Batch 1: a chain; the second store is coalesced over two pages.
    batches.append(
        EventBatch(
            ts=1700000001.0,
            attn_dp_rank=0,
            events=[
                stored([s["a"]], None, [1, 2, 3, 4], session_id="req-1"),
                stored([s["b"], s["c"]], s["a"], list(range(5, 13)), session_id="req-1"),
            ],
        )
    )
    forwarded += [
        _stored_expect([s["a"]], [[1, 2, 3, 4]], session_id="req-1"),
        _stored_expect(
            [s["b"], s["c"]], [[5, 6, 7, 8], [9, 10, 11, 12]], parent=s["a"], session_id="req-1"
        ),
    ]

    # Batch 2: HiCache write-through: back up to host, demote (device copy
    # goes, host stays), load back, evict the host copy.
    batches.append(
        EventBatch(
            ts=1700000002.0,
            attn_dp_rank=0,
            events=[
                stored([s["a"]], None, [1, 2, 3, 4], medium="CPU_PINNED"),
                Removed(block_hashes=[s["a"]], medium="GPU"),
                stored([s["a"]], None, [1, 2, 3, 4]),
                Removed(block_hashes=[s["a"]], medium="CPU_PINNED"),
            ],
        )
    )
    forwarded += [
        _stored_expect([s["a"]], [[1, 2, 3, 4]], tier="host", cache_level=1),
        _removed_expect([s["a"]]),
        _stored_expect([s["a"]], [[1, 2, 3, 4]]),
        _removed_expect([s["a"]], tier="host", cache_level=1),
    ]

    # Batch 3: a salted request's chain (the legacy array layout has no
    # readable salt slot, so that variant stores the chain unsalted).
    salt = None if array_like else "tenant-a"
    batches.append(
        EventBatch(
            ts=1700000003.0,
            attn_dp_rank=0,
            events=[
                stored([s["d"]], None, [1, 2, 3, 4], cache_salt=salt),
                stored([s["e"]], s["d"], [5, 6, 7, 8], cache_salt=salt),
            ],
        )
    )
    forwarded += [
        _stored_expect([s["d"]], [[1, 2, 3, 4]], cache_salt=salt),
        _stored_expect([s["e"]], [[5, 6, 7, 8]], parent=s["d"], cache_salt=salt),
    ]

    # Batch 4: an Eagle bigram page, removed again in the same batch. (Its
    # tokens differ from the plain chain's: two engine hashes with the same
    # tokens at the same position share one index membership per worker.)
    batches.append(
        EventBatch(
            ts=1700000004.0,
            attn_dp_rank=0,
            events=[
                stored([s["f"]], None, [[21, 22], [22, 23], [23, 24], [24, 25]]),
                Removed(block_hashes=[s["f"]], medium="GPU"),
            ],
        )
    )
    forwarded += [
        _stored_expect([s["f"]], [[21, 22, 23, 24]]),
        _removed_expect([s["f"]]),
    ]

    # Batch 5: the tiers the default core never emits but defines; an event
    # type the relay does not know.
    batches.append(
        EventBatch(
            ts=1700000005.0,
            attn_dp_rank=0,
            events=[
                stored([s["g"]], None, [1, 2, 3, 4], medium="DISK"),
                stored([s["h"]], None, [1, 2, 3, 4], medium="EXTERNAL"),
                Migrated(block_hashes=[s["h"]], destination="peer"),
            ],
        )
    )
    forwarded += [
        _stored_expect([s["g"]], [[1, 2, 3, 4]], tier="disk", cache_level=2),
        _stored_expect([s["h"]], [[1, 2, 3, 4]], tier="external", cache_level=3),
    ]

    # Batch 6: another attention DP rank; its batch carries its rank.
    batches.append(
        EventBatch(
            ts=1700000006.0,
            attn_dp_rank=1,
            events=[stored([s["a"]], None, [1, 2, 3, 4])],
        )
    )
    forwarded += [_stored_expect([s["a"]], [[1, 2, 3, 4]], dp_rank=1)]

    if array_like:
        # SGLang's legacy arrays put session_id where vLLM has extra_keys; the
        # relay cannot read it there.
        for item in forwarded:
            if "session_id" in item:
                item["session_id"] = None

    counts = {
        "forwarded_stored": 10,
        "forwarded_removed": 3,
        "forwarded_cleared": 1,
        "duplicate_stores": 0,
        "bigram_stores": 1,
        "dropped": {"unknown_type": 1},
    }
    return batches, {"forwarded": forwarded, "counts": counts}


SCENARIOS = {"vllm": _vllm_scenario, "sglang": _sglang_scenario}


@pytest.mark.parametrize(
    "engine,layout",
    [("vllm", "map"), ("vllm", "array"), ("sglang", "map"), ("sglang", "array")],
)
def test_the_engines_wire_shapes_normalize_like_the_rust_relay(engine, layout):
    name = f"{engine}-{layout}"
    batches, expect = SCENARIOS[engine](layout == "array")
    encoder = msgspec.msgpack.Encoder()
    normalizer = kv_relay.Normalizer()
    normalized = [
        normalizer.normalize_batch(kv_relay.decode_batch(encoder.encode(batch)), seq)
        for seq, batch in enumerate(batches)
    ]
    forwarded = [
        (_optional(batch, "dp_rank"), event) for batch in normalized for event in batch.events
    ]
    assert len(forwarded) == len(expect["forwarded"]), name
    for index, ((rank, event), want) in enumerate(zip(forwarded, expect["forwarded"])):
        at = f"{name} forwarded event {index}"
        assert rank == want["dp_rank"], at
        kind = event.WhichOneof("data")
        assert kind == want["kind"], at
        if kind == "stored":
            stored = event.stored
            assert [b.block_hash for b in stored.blocks] == want["hashes"], at
            assert _optional(stored, "parent_block_hash") == want["parent"], at
            assert stored.tier == TIERS[want["tier"]], at
            assert [list(b.token_ids) for b in stored.blocks] == want["tokens"], at
            for block in stored.blocks:
                assert _optional(block, "cache_level") == want["cache_level"], at
                assert block.block_size == len(block.token_ids), at
            assert _optional(stored, "lora_name") == want["lora_name"], at
            assert _optional(stored, "cache_salt") == want["cache_salt"], at
            assert _optional(stored, "group_idx") == want["group_idx"], at
            assert _optional(stored, "session_id") == want.get("session_id"), at
            if want.get("extra_keys") is not None:
                got = [[_key_shape(key) for key in block.extra_keys] for block in stored.blocks]
                assert got == want["extra_keys"], at
        elif kind == "removed":
            removed = event.removed
            assert list(removed.block_hashes) == want["hashes"], at
            assert removed.tier == TIERS[want["tier"]], at
            assert _optional(removed, "cache_level") == want["cache_level"], at
    counts = normalizer.counts
    want = expect["counts"]
    assert counts.forwarded_stored == want["forwarded_stored"], name
    assert counts.forwarded_removed == want["forwarded_removed"], name
    assert counts.forwarded_cleared == want["forwarded_cleared"], name
    assert counts.duplicate_stores == want["duplicate_stores"], name
    assert counts.bigram_stores == want["bigram_stores"], name
    assert counts.dropped == want["dropped"], name


# ---------------------------------------------------------------------------
# Lenient decoding
# ---------------------------------------------------------------------------


def _store(hashes, tokens, **extra):
    event = {
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": None,
        "token_ids": tokens,
        "block_size": 4,
        "lora_id": None,
        "medium": "GPU",
        "lora_name": None,
    }
    event.update(extra)
    return event


def _batch(events, rank=0, ts=1.5):
    return msgspec.msgpack.encode([ts, events, rank])


def _normalize(payloads, rank=None):
    normalizer = kv_relay.Normalizer()
    batches = [
        normalizer.normalize_batch(kv_relay.decode_batch(payload), seq + 1, rank)
        for seq, payload in enumerate(payloads)
    ]
    return batches, normalizer.counts


def test_hashes_fold_like_the_engines_send_them():
    assert kv_relay.fold_hash(7) == 7
    assert kv_relay.fold_hash(2**63) == -(2**63)
    assert kv_relay.fold_hash(-3) == -3
    digest = bytes(range(32))
    assert kv_relay.fold_hash(digest) == int.from_bytes(digest[-8:], "big", signed=True)
    assert kv_relay.fold_hash("nope") is None


def test_unknown_keys_and_bigram_cells_decode_and_a_bad_event_costs_itself():
    payload = _batch(
        [
            _store([1], [[1, 2], [2, 3], [3, 4], [4, 5]], future_field={"nested": True}),
            {"type": "BlockStored", "block_hashes": "nope", "token_ids": [1], "block_size": 1},
            {"type": "BlockMigrated", "block_hashes": [1]},
            ["BlockRemoved", [1], "GPU"],
        ]
    )
    batches, counts = _normalize([payload])
    events = batches[0].events
    assert [event.WhichOneof("data") for event in events] == ["stored", "removed"]
    assert list(events[0].stored.blocks[0].token_ids) == [1, 2, 3, 4]
    assert events[1].event_id == 4, "ids advance for dropped events too"
    assert counts.bigram_stores == 1
    assert counts.dropped == {"malformed": 1, "unknown_type": 1}


def test_out_of_range_multimodal_offsets_stay_opaque_and_unverifiable():
    max_i64, min_i64 = (1 << 63) - 1, -(1 << 63)
    assert kv_relay._extra_key(["mm", max_i64]) == ("multimodal", "mm", max_i64)
    assert kv_relay._extra_key(["mm", min_i64]) == ("multimodal", "mm", min_i64)
    assert kv_relay._extra_key(["mm", max_i64 + 1]) is None
    assert kv_relay._extra_key(["mm", min_i64 - 1]) is None
    assert kv_relay._extra_key(["mm", (1 << 64) - 1]) is None
    assert kv_relay._extra_key(["mm", 1 << 64]) is None
    assert kv_relay._extra_key(["mm", -(1 << 64) - 1]) is None
    assert kv_relay._extra_keys([[["mm", 1 << 64]]]) == [[("opaque",)]]
    assert kv_relay._vllm_hash_keys([("opaque",)], 0) is kv_relay._UNVERIFIABLE

    max_digest = kv_relay.vllm_block(None, [1, 2, 3, 4], [("mm", "mm-max", max_i64)])
    max_hash = kv_relay.vllm_event_int(max_digest)
    normalizer = kv_relay.Normalizer(hash_check="vllm-sha256-cbor")
    batch = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([max_hash], [1, 2, 3, 4], extra_keys=[[["mm-max", max_i64]]]),
                    _store([max_hash + 1], [1, 2, 3, 4], extra_keys=[[["mm-max", max_i64 + 1]]]),
                    _store([max_hash + 2], [1, 2, 3, 4], extra_keys=[[["mm-max", (1 << 64) - 1]]]),
                ]
            )
        ),
        1,
    )
    assert len(batch.events) == 3
    assert [_key_shape(k) for k in batch.events[0].stored.blocks[0].extra_keys] == [
        {"multimodal": ["mm-max", max_i64]}
    ]
    assert list(batch.events[1].stored.blocks[0].extra_keys) == []
    assert list(batch.events[2].stored.blocks[0].extra_keys) == []
    assert _checked(normalizer) == (1, 0, 2)


def test_invalid_group_idx_is_rejected_and_preserves_main_blocks():
    max_valid, u32_max = (1 << 32) - 2, (1 << 32) - 1
    bad_values = [u32_max, -1, 1 << 32, "bad", True]
    events = [_store([100], [1, 2, 3, 4], group_idx=0, cache_salt="tenant-main")]
    for index, bad in enumerate(bad_values, start=1):
        events.append(_store([index], [1, 2, 3, 4], group_idx=bad))
        events.append(
            {"type": "BlockRemoved", "block_hashes": [100], "medium": "GPU", "group_idx": bad}
        )
        events.append(["BlockRemoved", [100], "GPU", bad, "LOCAL"])
    events.extend(
        [
            {
                "type": "BlockRemoved",
                "block_hashes": [100],
                "medium": "GPU",
                "group_idx": u32_max,
                "ownership": "kvcr",
            },
            _store([101], [5, 6, 7, 8], parent_block_hash=100, group_idx=0),
            _store([102], [1, 2, 3, 4], group_idx=max_valid, kv_cache_spec_kind="full_attention"),
            {
                "type": "BlockRemoved",
                "block_hashes": [102],
                "medium": "GPU",
                "group_idx": max_valid,
            },
            _store([103], [1, 2, 3, 4], group_idx=None),
        ]
    )
    batches, counts = _normalize([_batch(events)])
    forwarded = batches[0].events
    assert len(forwarded) == 5
    assert forwarded[1].stored.cache_salt == "tenant-main"
    assert forwarded[2].stored.group_idx == max_valid
    assert forwarded[3].removed.group_idx == max_valid
    assert not forwarded[4].stored.HasField("group_idx")
    assert counts.dropped == {"malformed": len(bad_values) * 3, "unsupported_ownership": 1}


def test_a_parent_record_outlives_all_but_its_last_copy():
    """vLLM keeps up to two physical copies of a hash and removes them one at
    a time. The record a child inherits its namespace from, and the digest the
    hash check chains on, stay until the last copy is removed and survive a
    repeat store, as the Rust normalizer keeps them; after the last removal a
    child is an orphan: no inherited salt, unverifiable."""
    seed = kv_relay.sglang_salt_seed("tenant-a")
    root = kv_relay.sglang_chain([1, 2, 3, 4], 4, seed)[0][1]
    child = kv_relay.sglang_chain([1, 2, 3, 4, 5, 6, 7, 8], 4, seed)[1][1]
    orphan = kv_relay.sglang_chain([1, 2, 3, 4, 13, 14, 15, 16], 4, seed)[1][1]
    normalizer = kv_relay.Normalizer(hash_check="sglang")

    def normalize(events, seq):
        return normalizer.normalize_batch(kv_relay.decode_batch(_batch(events)), seq)

    first = normalize(
        [
            _store([root], [1, 2, 3, 4], cache_salt="tenant-a"),
            _store([root], [1, 2, 3, 4], cache_salt="tenant-a"),  # the second physical copy
            {"type": "BlockRemoved", "block_hashes": [root], "medium": "GPU"},  # one copy goes
            _store([child], [5, 6, 7, 8], parent_block_hash=root),  # no salt of its own
        ],
        1,
    )
    stored = [event.stored for event in first.events if event.WhichOneof("data") == "stored"]
    assert stored[2].cache_salt == "tenant-a", "inherited from the copy still cached"
    counts = normalizer.counts
    assert (
        counts.hash_checked,
        counts.hash_mismatch,
        counts.hash_unverifiable,
        counts.duplicate_stores,
    ) == (3, 0, 0, 1)
    second = normalize(
        [
            {"type": "BlockRemoved", "block_hashes": [root], "medium": "GPU"},  # the last copy
            _store([orphan], [13, 14, 15, 16], parent_block_hash=root),
        ],
        2,
    )
    assert not second.events[1].stored.HasField("cache_salt")
    assert (counts.hash_checked, counts.hash_unverifiable) == (3, 1)
    assert counts.forwarded_removed == 2


def test_socket_rank_wins_over_the_payload_rank():
    batches, _ = _normalize([_batch([_store([1], [1, 2, 3, 4])], rank=0)], rank=3)
    assert batches[0].dp_rank == 3
    batches, _ = _normalize([msgspec.msgpack.encode([1.5, [_store([1], [1, 2, 3, 4])]])])
    assert not batches[0].HasField("dp_rank")


def test_a_non_batch_payload_is_an_error():
    with pytest.raises(ValueError):
        kv_relay.decode_batch(msgspec.msgpack.encode({"not": "a batch"}))


def test_boolean_values_in_integer_fields_are_rejected_as_malformed():
    i64_overflow = 1 << 63
    bad_events = [
        _store([1], [True, 2, 3, 4]),
        _store([2], [[True, 2], [2, 3], [3, 4], [4, 5]]),
        _store([3], [[1, False], [2, 3], [3, 4], [4, 5]]),
        _store([True], [1, 2, 3, 4]),
        {"type": "BlockRemoved", "block_hashes": [False], "medium": "GPU"},
        _store([5], [1, 2, 3, 4], block_size=True),
        _store([5], [1, 2, 3, 4], block_size=i64_overflow),
        _store([6], [1, 2, 3, 4], parent_block_hash=True),
        _store([6], [1, 2, 3, 4], parent_block_hash=False),
        _store([7], [1, 2, 3, 4], group_idx=True),
        {"type": "BlockRemoved", "block_hashes": [7], "medium": "GPU", "group_idx": False},
    ]
    decoded = kv_relay.decode_batch(_batch(bad_events))
    assert [(event.kind, event.missing) for event in decoded.events[:9]] == [
        ("malformed", "token_ids"),
        ("malformed", "token_ids"),
        ("malformed", "token_ids"),
        ("malformed", "block_hashes"),
        ("malformed", "block_hashes"),
        ("malformed", "block_size"),
        ("malformed", "block_size"),
        ("malformed", "parent_block_hash"),
        ("malformed", "parent_block_hash"),
    ]
    assert decoded.events[9].kind == "BlockStored"
    assert decoded.events[9].group_idx == kv_relay._INVALID_GROUP_IDX
    assert decoded.events[10].kind == "BlockRemoved"
    assert decoded.events[10].group_idx == kv_relay._INVALID_GROUP_IDX

    events = [
        *bad_events,
        _store(
            [8],
            [1, 2, 3, 4],
            lora_id=True,
            kv_cache_spec_sliding_window=True,
            extra_keys=[[True, ["mm", False]]],
        ),
        _store([9], [1, 2, 3, 4], lora_id=i64_overflow),
    ]
    batches, counts = _normalize([_batch(events)])
    forwarded = batches[0].events
    assert len(forwarded) == 2
    kept = forwarded[0].stored
    assert kept.blocks[0].block_hash == 8
    assert not kept.blocks[0].HasField("lora_id")
    assert not kept.HasField("kv_cache_spec_sliding_window")
    assert not kept.blocks[0].extra_keys
    overflow_lora = forwarded[1].stored
    assert overflow_lora.blocks[0].block_hash == 9
    assert not overflow_lora.blocks[0].HasField("lora_id")
    assert counts.dropped == {"malformed": 11}


def test_unreadable_parent_block_hash_is_malformed_not_root():
    payload = _batch(
        [
            _store([1], [1, 2, 3, 4], parent_block_hash="bad"),
            _store([2], [1, 2, 3, 4], parent_block_hash=True),
            _store([3], [1, 2, 3, 4], parent_block_hash=False),
            _store([4], [1, 2, 3, 4], parent_block_hash=1.5),
            _store([5], [1, 2, 3, 4], parent_block_hash=[1]),
            _store([6], [1, 2, 3, 4], parent_block_hash={"a": 1}),
            ["BlockStored", [7], "bad", [1, 2, 3, 4], 4, None, "GPU"],
            ["BlockStored", [8], True, [1, 2, 3, 4], 4, None, "GPU"],
            _store([10], [1, 2, 3, 4], parent_block_hash=None),
            {
                "type": "BlockStored",
                "block_hashes": [11],
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
                "medium": "GPU",
            },
            _store([12], [1, 2, 3, 4], parent_block_hash=0),
            _store([13], [1, 2, 3, 4], parent_block_hash=-3),
            _store([14], [1, 2, 3, 4], parent_block_hash=1 << 63),
            ["BlockStored", [15], None, [1, 2, 3, 4], 4, None, "GPU"],
            _store([16], [1, 2, 3, 4], parent_block_hash=b"\x00\x00\x00\x00\x00\x00\x00\x17"),
        ]
    )
    batches, counts = _normalize([payload])
    events = batches[0].events
    assert [e.stored.blocks[0].block_hash for e in events] == [10, 11, 12, 13, 14, 15, 16]
    assert _optional(events[0].stored, "parent_block_hash") is None
    assert _optional(events[1].stored, "parent_block_hash") is None
    assert _optional(events[2].stored, "parent_block_hash") == 0
    assert _optional(events[3].stored, "parent_block_hash") == -3
    assert _optional(events[4].stored, "parent_block_hash") == -(1 << 63)
    assert _optional(events[5].stored, "parent_block_hash") is None
    assert _optional(events[6].stored, "parent_block_hash") == 0x17
    assert counts.dropped == {"malformed": 8}


def test_unreadable_group_idx_is_malformed_on_stores_and_removals():
    max_valid = 2**32 - 2
    payload = _batch(
        [
            _store([1], [1, 2, 3, 4], group_idx=True),
            _store([2], [1, 2, 3, 4], group_idx=False),
            _store([3], [1, 2, 3, 4], group_idx="bad"),
            _store([4], [1, 2, 3, 4], group_idx=-1),
            _store([5], [1, 2, 3, 4], group_idx=2**32),
            _store([5], [1, 2, 3, 4], group_idx=2**32 - 1),
            _store([6], [1, 2, 3, 4], group_idx=1.5),
            _store([7], [1, 2, 3, 4], group_idx=[0]),
            _store([8], [1, 2, 3, 4], group_idx={"a": 1}),
            _store([9], [1, 2, 3, 4], group_idx=b"\x00"),
            {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": True},
            {"type": "BlockRemoved", "block_hashes": [2], "medium": "GPU", "group_idx": False},
            {"type": "BlockRemoved", "block_hashes": [3], "medium": "GPU", "group_idx": "bad"},
            {"type": "BlockRemoved", "block_hashes": [4], "medium": "GPU", "group_idx": -1},
            {"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU", "group_idx": 2**32},
            {"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU", "group_idx": 2**32 - 1},
            {"type": "BlockRemoved", "block_hashes": [6], "medium": "GPU", "group_idx": 1.5},
            {"type": "BlockRemoved", "block_hashes": [7], "medium": "GPU", "group_idx": [0]},
            {"type": "BlockRemoved", "block_hashes": [8], "medium": "GPU", "group_idx": {"a": 1}},
            {"type": "BlockRemoved", "block_hashes": [9], "medium": "GPU", "group_idx": b"\x00"},
            ["BlockStored", [9], None, [1, 2, 3, 4], 4, None, "GPU", None, None, "bad"],
            ["BlockStored", [9], None, [1, 2, 3, 4], 4, None, "GPU", None, None, -1],
            ["BlockRemoved", [9], "GPU", "bad"],
            ["BlockRemoved", [9], "GPU", True],
            _store([10], [1, 2, 3, 4], group_idx=None),
            {
                "type": "BlockStored",
                "block_hashes": [11],
                "token_ids": [1, 2, 3, 4],
                "block_size": 4,
                "medium": "GPU",
            },
            _store([12], [1, 2, 3, 4], group_idx=0),
            _store([13], [1, 2, 3, 4], group_idx=max_valid),
            {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU", "group_idx": None},
            {"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU"},
            {"type": "BlockRemoved", "block_hashes": [12], "medium": "GPU", "group_idx": 0},
            {
                "type": "BlockRemoved",
                "block_hashes": [13],
                "medium": "GPU",
                "group_idx": max_valid,
            },
            ["BlockStored", [14], None, [1, 2, 3, 4], 4, None, "GPU"],
            ["BlockRemoved", [14], "GPU"],
            ["BlockRemoved", [15], "GPU", None],
        ]
    )
    batches, counts = _normalize([payload])
    events = batches[0].events
    assert len(events) == 11
    assert _optional(events[0].stored, "group_idx") is None
    assert _optional(events[1].stored, "group_idx") is None
    assert _optional(events[2].stored, "group_idx") == 0
    assert _optional(events[3].stored, "group_idx") == max_valid
    assert _optional(events[4].removed, "group_idx") is None
    assert _optional(events[5].removed, "group_idx") is None
    assert _optional(events[6].removed, "group_idx") == 0
    assert _optional(events[7].removed, "group_idx") == max_valid
    assert _optional(events[8].stored, "group_idx") is None
    assert _optional(events[9].removed, "group_idx") is None
    assert _optional(events[10].removed, "group_idx") is None
    assert counts.dropped == {"malformed": 24}

    precedence = [
        _store([20], [1, 2, 3, 4], group_idx="bad", parent_block_hash="bad"),
        _store("bad", [1, 2, 3, 4], group_idx="bad"),
        _store([22], "bad", group_idx="bad"),
        _store([23], [1, 2, 3, 4], block_size="bad", group_idx="bad"),
        {"type": "BlockRemoved", "block_hashes": "bad", "medium": "GPU", "group_idx": "bad"},
        {"type": "BlockRemoved", "block_hashes": [25], "medium": "GPU", "group_idx": "bad"},
    ]
    decoded_prec = kv_relay.decode_batch(_batch(precedence)).events
    assert [(ev.kind, ev.missing) for ev in decoded_prec[:5]] == [
        ("malformed", "parent_block_hash"),
        ("malformed", "block_hashes"),
        ("malformed", "token_ids"),
        ("malformed", "block_size"),
        ("malformed", "block_hashes"),
    ]
    assert decoded_prec[5].kind == "BlockRemoved"
    assert decoded_prec[5].group_idx == kv_relay._INVALID_GROUP_IDX


def test_malformed_first_non_main_store_does_not_evict_main_block():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store(
                        [10],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    ),
                    _store(
                        [10],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU", "group_idx": 1},
                    _store(
                        [11],
                        [5, 6, 7, 8],
                        parent_block_hash=10,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU", "group_idx": 1},
                    _store(
                        [True],
                        [1, 2, 3, 4],
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU", "group_idx": 2},
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in batches[0].events] == ["stored", "stored"]
    assert _optional(batches[0].events[1].stored, "cache_salt") == "tenant-a"
    assert list(batches[1].events) == []
    assert counts.dropped == {"malformed": 2, "non_main_attention_group": 3}


def test_suppressed_group_drops_kindless_store_and_unlearned_kinded_removal():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store(
                        [10],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store([11], [1, 2, 3, 4], group_idx=2),
                    {"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU", "group_idx": 2},
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1],
                        "medium": "GPU",
                        "group_idx": 7,
                        "kv_cache_spec_kind": "sliding_window",
                    },
                ]
            )
        ]
    )
    assert list(batches[0].events) == []
    assert counts.dropped == {"malformed": 1, "non_main_attention_group": 3}


def test_rejected_non_main_store_does_not_suppress_earlier_kindless_main_copy():
    simple, simple_counts = _normalize(
        [
            _batch([_store([1], [1, 2, 3, 4], group_idx=2)]),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    )
                ]
            ),
            _batch(
                [{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2}]
            ),
        ]
    )
    assert len(simple[2].events) == 1
    assert list(simple[2].events[0].removed.block_hashes) == [1]
    assert _optional(simple[2].events[0].removed, "group_idx") == 2
    assert simple_counts.dropped == {"malformed": 1}

    mixed, mixed_counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store(
                        [9],
                        [5, 6, 7, 8],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    ),
                ]
            ),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    )
                ]
            ),
            _batch(
                [
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1, 9],
                        "medium": "GPU",
                        "group_idx": 2,
                    },
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [9], "medium": "GPU", "group_idx": 2},
                    _store(
                        [10],
                        [9, 10, 11, 12],
                        parent_block_hash=9,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in mixed[2].events] == ["removed", "removed", "stored"]
    assert list(mixed[2].events[0].removed.block_hashes) == [1]
    assert list(mixed[2].events[1].removed.block_hashes) == [1]
    assert _optional(mixed[2].events[2].stored, "cache_salt") == "tenant-a"
    assert mixed_counts.dropped == {"malformed": 1, "non_main_attention_group": 2}


def test_remote_non_main_stores_do_not_suppress_local_removals():
    valid_remote = _store(
        [9],
        [1, 2, 3, 4],
        group_idx=2,
        kv_cache_spec_kind="sliding_window",
        locality="REMOTE",
    )
    malformed_remote = _store(
        [9],
        [1, 2, 3, 4],
        parent_block_hash="bad",
        group_idx=2,
        kv_cache_spec_kind="sliding_window",
        locality="REMOTE",
    )
    for foreign, expected_drop in (
        (valid_remote, "non_local_locality"),
        (malformed_remote, "malformed"),
    ):
        batches, counts = _normalize(
            [
                _batch([_store([1], [1, 2, 3, 4]), foreign]),
                _batch(
                    [
                        {
                            "type": "BlockRemoved",
                            "block_hashes": [1],
                            "medium": "GPU",
                            "group_idx": 2,
                        }
                    ]
                ),
            ]
        )
        assert len(batches[0].events) == 1
        assert len(batches[1].events) == 1
        assert list(batches[1].events[0].removed.block_hashes) == [1]
        assert _optional(batches[1].events[0].removed, "group_idx") == 2
        assert counts.dropped == {expected_drop: 1}


def test_ungrouped_partial_eviction_reconciles_kindless_copy_counts():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                ]
            ),
            _batch(
                [
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    ),
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    _store(
                        [2],
                        [5, 6, 7, 8],
                        parent_block_hash=1,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in batches[2].events] == ["removed", "stored"]
    assert list(batches[2].events[0].removed.block_hashes) == [1]
    assert _optional(batches[2].events[1].stored, "cache_salt") == "tenant-a"
    assert counts.dropped == {"malformed": 1, "non_main_attention_group": 1}

    cleared, cleared_counts = _normalize(
        [
            _batch(
                [
                    _store([5], [1, 2, 3, 4], group_idx=2),
                    _store([5], [1, 2, 3, 4], group_idx=3),
                    {"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU"},
                ]
            ),
            _batch(
                [
                    _store([5], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
                    _store(
                        [5],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=3,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [{"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU", "group_idx": 3}]
            ),
        ]
    )
    assert list(cleared[2].events) == []
    assert cleared_counts.dropped == {"malformed": 1, "non_main_attention_group": 1}


def test_ungrouped_eviction_preserves_eligible_kindless_groups_against_shared_budget():
    for suppressed_group in (2, 3):
        batches, counts = _normalize(
            [
                _batch(
                    [
                        _store([1], [1, 2, 3, 4], group_idx=2),
                        _store([1], [1, 2, 3, 4], group_idx=3),
                        {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                    ]
                ),
                _batch(
                    [
                        _store(
                            [9],
                            [1, 2, 3, 4],
                            parent_block_hash="bad",
                            group_idx=suppressed_group,
                            kv_cache_spec_kind="sliding_window",
                        )
                    ]
                ),
                _batch(
                    [
                        {
                            "type": "BlockRemoved",
                            "block_hashes": [1],
                            "medium": "GPU",
                            "group_idx": suppressed_group,
                        }
                    ]
                ),
            ]
        )
        assert len(batches[2].events) == 1
        assert list(batches[2].events[0].removed.block_hashes) == [1]
        assert counts.dropped == {"malformed": 1}

    shared, shared_counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=3),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                ]
            ),
            _batch(
                [
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    ),
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=3,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 3},
                    _store(
                        [2],
                        [5, 6, 7, 8],
                        parent_block_hash=1,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in shared[2].events] == ["removed", "stored"]
    assert list(shared[2].events[0].removed.block_hashes) == [1]
    assert _optional(shared[2].events[1].stored, "cache_salt") == "tenant-a"
    assert shared_counts.dropped == {"malformed": 2, "non_main_attention_group": 1}

    capped, capped_counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=3),
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    ),
                ]
            ),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    )
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in capped[2].events] == ["removed"]
    assert capped_counts.dropped == {"malformed": 1, "non_main_attention_group": 1}


def test_new_kindless_store_does_not_replenish_older_groups_shared_budget():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=3),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                    _store([1], [1, 2, 3, 4], group_idx=4, cache_salt="tenant-a"),
                ]
            ),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=3,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 3},
                    _store([2], [5, 6, 7, 8], parent_block_hash=1, group_idx=4),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in batches[2].events] == ["removed", "stored"]
    assert _optional(batches[2].events[1].stored, "cache_salt") == "tenant-a"
    assert counts.dropped == {"malformed": 2, "non_main_attention_group": 1}

    nested, nested_counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=3),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                    _store([1], [1, 2, 3, 4], group_idx=4),
                    _store([1], [1, 2, 3, 4], group_idx=5),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                    _store([1], [1, 2, 3, 4], group_idx=6, cache_salt="tenant-b"),
                ]
            ),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=g,
                        kv_cache_spec_kind="sliding_window",
                    )
                    for g in (2, 4, 5)
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 4},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 5},
                    _store([2], [5, 6, 7, 8], parent_block_hash=1, group_idx=6),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in nested[2].events] == ["removed", "removed", "stored"]
    assert _optional(nested[2].events[2].stored, "cache_salt") == "tenant-b"
    assert nested_counts.dropped == {"malformed": 3, "non_main_attention_group": 1}

    newest, newest_counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=3),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                    _store([1], [1, 2, 3, 4], group_idx=2),
                ]
            ),
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=g,
                        kv_cache_spec_kind="sliding_window",
                    )
                    for g in (2, 3)
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 3},
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in newest[2].events] == ["removed", "removed"]
    assert newest_counts.dropped == {"malformed": 2}


def test_explicit_main_removal_prefers_explicit_copy_over_ambiguous_fallback():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], group_idx=0),
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"},
                ]
            ),
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 0},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in batches[2].events] == ["removed", "removed"]
    assert _optional(batches[2].events[0].removed, "group_idx") == 0
    assert _optional(batches[2].events[1].removed, "group_idx") == 2
    assert counts.dropped == {"malformed": 1, "non_main_attention_group": 1}


def test_window_store_then_main_group_preserves_explicit_copy_on_group_eviction():
    batches, counts = _normalize(
        [
            _batch([_store([1], [1, 2, 3, 4], group_idx=2)]),
            _batch([_store([2], [5, 6, 7, 8], group_idx=2, kv_cache_spec_kind="sliding_window")]),
            _batch(
                [
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                        cache_salt="tenant-a",
                    )
                ]
            ),
            _batch(
                [
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    {"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2},
                    _store(
                        [3],
                        [9, 10, 11, 12],
                        parent_block_hash=1,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
        ]
    )
    assert [e.WhichOneof("data") for e in batches[3].events] == ["removed", "stored"]
    assert _optional(batches[3].events[0].removed, "group_idx") == 2
    assert _optional(batches[3].events[1].stored, "cache_salt") == "tenant-a"
    assert counts.dropped == {"non_main_attention_group": 2}


def test_unresolved_kindless_group_tracking_is_bounded_by_cap():
    setup = [_store([1], [1, 2, 3, 4], group_idx=100)]
    for group in range(101, 151):
        setup.append(_store([1], [1, 2, 3, 4], group_idx=group))
        setup.append({"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"})
    norm = kv_relay.Normalizer()
    norm.normalize_batch(kv_relay.decode_batch(_batch(setup)), 0)
    eras = norm.ranks[0].kindless_copies[(common_pb2.KV_CACHE_TIER_DEVICE, 1)]
    assert sum(len(era[2]) for era in eras) == kv_relay.KINDLESS_GROUPS_CAP
    norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=100,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store(
                        [9],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=150,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            )
        ),
        1,
    )
    removed_batch = norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1],
                        "medium": "GPU",
                        "group_idx": 100,
                    },
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1],
                        "medium": "GPU",
                        "group_idx": 150,
                    },
                ]
            )
        ),
        2,
    )
    assert [e.WhichOneof("data") for e in removed_batch.events] == ["removed"]
    assert _optional(removed_batch.events[0].removed, "group_idx") == 150
    assert norm.counts.dropped == {"malformed": 2, "non_main_attention_group": 1}


def test_nameless_non_main_store_excluded_from_tier_accounting():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=2),
                    _store([1], [1, 2, 3, 4], kv_cache_spec_kind="sliding_window"),
                ]
            ),
            _batch([{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"}]),
            _batch(
                [
                    _store([1], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        parent_block_hash="bad",
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            ),
            _batch(
                [{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU", "group_idx": 2}]
            ),
        ]
    )
    assert len(batches[3].events) == 0
    assert counts.duplicate_stores == 0
    assert counts.dropped == {"malformed": 1, "non_main_attention_group": 1}


def test_nameless_non_main_parent_preserves_bounded_cache_salt_without_copies():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store(
                        [1],
                        [1, 2, 3, 4],
                        kv_cache_spec_kind="sliding_window",
                        extra_keys=[["tenant-a"]],
                    )
                ]
            ),
            _batch([_store([2], [5, 6, 7, 8], parent_block_hash=1)]),
            _batch([{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"}]),
            _batch([_store([3], [9, 10, 11, 12], parent_block_hash=1)]),
            _batch([_store([10], [1, 2, 3, 4], extra_keys=[["tenant-real"]])]),
            _batch(
                [
                    _store(
                        [10],
                        [1, 2, 3, 4],
                        kv_cache_spec_kind="sliding_window",
                        extra_keys=[["tenant-bogus"]],
                    )
                ]
            ),
            _batch([_store([11], [5, 6, 7, 8], parent_block_hash=10)]),
        ]
    )
    assert batches[1].events[0].stored.cache_salt == "tenant-a"
    assert not batches[3].events[0].stored.HasField("cache_salt")
    assert batches[6].events[0].stored.cache_salt == "tenant-real"
    assert counts.duplicate_stores == 0

    cap_events = [
        _store(
            [1000 + i],
            [1, 2, 3, 4],
            kv_cache_spec_kind="sliding_window",
            extra_keys=[[f"tenant-{i}"]],
        )
        for i in range(300)
    ]
    cap_batches, _ = _normalize(
        [
            _batch(cap_events),
            _batch(
                [
                    _store([5000], [5, 6, 7, 8], parent_block_hash=1000),
                    _store([5001], [5, 6, 7, 8], parent_block_hash=1299),
                ]
            ),
        ]
    )
    assert not cap_batches[1].events[0].stored.HasField("cache_salt")
    assert cap_batches[1].events[1].stored.cache_salt == "tenant-299"


def test_nameless_non_main_store_runs_hash_check_without_overwriting_resident_digest():
    chain = kv_relay.sglang_chain([1, 2, 3, 4, 5, 6, 7, 8], 4, None)
    root, child = chain[0][1], chain[1][1]
    normalizer = kv_relay.Normalizer(hash_check="sglang")
    batch = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([root], [1, 2, 3, 4]),
                    _store(
                        [child + 1],
                        [5, 6, 7, 8],
                        parent_block_hash=root,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store(
                        [root],
                        [9, 9, 9, 9],
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store([child], [5, 6, 7, 8], parent_block_hash=root),
                ]
            )
        ),
        1,
    )
    assert len(batch.events) == 4
    counts = normalizer.counts
    assert (counts.hash_checked, counts.hash_mismatch, counts.hash_unverifiable) == (4, 2, 0)
    tier_blocks = normalizer.ranks[0].tiers[kv_relay.common_pb2.KV_CACHE_TIER_DEVICE]
    assert tier_blocks[root][2] == 1
    assert (child + 1) not in tier_blocks


def test_nameless_non_main_hash_verification_preserves_namespaces_across_cap():
    tokens_a = list(range(258 * 4))
    chain_a = kv_relay.sglang_chain(tokens_a, 4, kv_relay.sglang_salt_seed("tenant-a"))
    hashes_a = [h for _, h in chain_a]

    tokens_b = list(range(10_000, 10_000 + 258 * 4))
    chain_b = kv_relay.sglang_chain(tokens_b, 4, kv_relay.sglang_salt_seed("tenant-b"))
    hashes_b = [h for _, h in chain_b]

    normalizer = kv_relay.Normalizer(hash_check="sglang")
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        hashes_a[:257],
                        tokens_a[: 257 * 4],
                        kv_cache_spec_kind="sliding_window",
                        cache_salt="tenant-a",
                    )
                ]
            )
        ),
        1,
    )
    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([hashes_a[257]], tokens_a[257 * 4 :], parent_block_hash=hashes_a[256])])
        ),
        2,
    )
    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [hashes_b[0]],
                        tokens_b[:4],
                        kv_cache_spec_kind="sliding_window",
                        cache_salt="tenant-b",
                    )
                ]
            )
        ),
        3,
    )
    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        hashes_b[1:257],
                        tokens_b[4 : 257 * 4],
                        parent_block_hash=hashes_b[0],
                        kv_cache_spec_kind="sliding_window",
                    )
                ]
            )
        ),
        4,
    )
    b4 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([hashes_b[257]], tokens_b[257 * 4 :], parent_block_hash=hashes_b[256])])
        ),
        5,
    )

    assert len(b0.events) == 1
    assert b1.events[0].stored.cache_salt == "tenant-a"
    assert len(b2.events) == 1
    assert b3.events[0].stored.cache_salt == "tenant-b"
    assert b4.events[0].stored.cache_salt == "tenant-b"
    counts = normalizer.counts
    assert (counts.hash_checked, counts.hash_mismatch, counts.hash_unverifiable) == (258 * 2, 0, 0)


def test_repeated_nameless_store_preserves_namespace_when_parent_gone():
    nameless_b = _store(
        [2],
        [5, 6, 7, 8],
        parent_block_hash=1,
        kv_cache_spec_kind="sliding_window",
    )
    nameless_lora_b = _store(
        [11],
        [5, 6, 7, 8],
        parent_block_hash=10,
        kv_cache_spec_kind="sliding_window",
        lora_name="lora-1",
    )
    batches, _ = _normalize(
        [
            _batch([_store([1], [1, 2, 3, 4], extra_keys=[["tenant-a"]])]),
            _batch([nameless_b]),
            _batch([{"type": "BlockRemoved", "block_hashes": [1], "medium": "GPU"}]),
            _batch([nameless_b]),
            _batch([_store([3], [9, 10, 11, 12], parent_block_hash=2)]),
            _batch([_store([10], [1, 2, 3, 4], lora_name="lora-1", cache_salt="tenant-b")]),
            _batch([nameless_lora_b]),
            _batch([{"type": "BlockRemoved", "block_hashes": [10], "medium": "GPU"}]),
            _batch([nameless_lora_b]),
            _batch([_store([12], [9, 10, 11, 12], parent_block_hash=11)]),
        ]
    )

    assert batches[4].events[0].stored.cache_salt == "tenant-a"
    child_lora = batches[9].events[0].stored
    assert child_lora.lora_name == "lora-1"
    assert child_lora.cache_salt == "tenant-b"


def test_rejected_main_store_does_not_flip_non_main_group_back_to_main():
    main_g0 = _store([1], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention")
    window_g2 = _store([9], [5, 6, 7, 8], group_idx=2, kv_cache_spec_kind="sliding_window")
    bad_self_ref_main_g2 = _store(
        [6],
        [1, 2, 3, 4],
        parent_block_hash=6,
        group_idx=2,
        kv_cache_spec_kind="full_attention",
    )
    bad_placeholder_main_g2 = _store([], [], group_idx=2, kv_cache_spec_kind="full_attention")
    bad_unaligned_main_g2 = _store([7], [1, 2, 3], group_idx=2, kv_cache_spec_kind="full_attention")
    kindless_g2_store = _store([1], [1, 2, 3, 4], group_idx=2)
    kindless_g2_remove = {
        "type": "BlockRemoved",
        "block_hashes": [1],
        "medium": "GPU",
        "group_idx": 2,
    }
    valid_main_g2 = _store([8], [1, 2, 3, 4], group_idx=2, kv_cache_spec_kind="full_attention")
    kindless_g2_after_valid = _store([10], [5, 6, 7, 8], group_idx=2)

    batches, counts = _normalize(
        [
            _batch([main_g0, window_g2]),
            _batch([bad_self_ref_main_g2, bad_placeholder_main_g2, bad_unaligned_main_g2]),
            _batch([kindless_g2_store, kindless_g2_remove]),
            _batch([valid_main_g2, kindless_g2_after_valid]),
        ]
    )

    assert len(batches[0].events) == 1
    assert batches[1].events == []
    assert batches[2].events == []
    assert len(batches[3].events) == 2
    assert batches[3].events[0].stored.blocks[0].block_hash == 8
    assert batches[3].events[1].stored.blocks[0].block_hash == 10
    assert counts.dropped["non_main_attention_group"] == 3
    assert counts.dropped["self_referencing_hashes"] == 1
    assert counts.dropped["placeholder"] == 1
    assert counts.dropped["unaligned_blocks"] == 1


def test_nameless_duplicate_merge_discards_contradicted_inferred_salt():
    inferred_first = _store(
        [2],
        [5, 6, 7, 8],
        parent_block_hash=1,
        lora_id=7,
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    inferred_replay = _store(
        [2],
        [5, 6, 7, 8],
        parent_block_hash=1,
        lora_id=7,
        lora_name="adapter",
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    explicit_first = _store(
        [12],
        [5, 6, 7, 8],
        parent_block_hash=11,
        cache_salt="adapter",
        kv_cache_spec_kind="sliding_window",
    )
    explicit_replay = _store(
        [12],
        [5, 6, 7, 8],
        parent_block_hash=11,
        lora_name="adapter",
        kv_cache_spec_kind="sliding_window",
    )
    other_salt_first = _store(
        [22],
        [5, 6, 7, 8],
        parent_block_hash=21,
        extra_keys=[["tenant-a"]],
        kv_cache_spec_kind="sliding_window",
    )
    other_salt_replay = _store(
        [22],
        [5, 6, 7, 8],
        parent_block_hash=21,
        lora_name="adapter",
        kv_cache_spec_kind="sliding_window",
    )
    reverse_lora_first = _store(
        [32],
        [5, 6, 7, 8],
        parent_block_hash=31,
        lora_name="adapter",
        kv_cache_spec_kind="sliding_window",
    )
    reverse_inferred_replay = _store(
        [32],
        [5, 6, 7, 8],
        parent_block_hash=31,
        lora_id=7,
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )

    batches, _ = _normalize(
        [
            _batch([inferred_first]),
            _batch([inferred_replay]),
            _batch([_store([3], [9, 10, 11, 12], parent_block_hash=2)]),
            _batch([explicit_first]),
            _batch([explicit_replay]),
            _batch([_store([13], [9, 10, 11, 12], parent_block_hash=12)]),
            _batch([other_salt_first]),
            _batch([other_salt_replay]),
            _batch([_store([23], [9, 10, 11, 12], parent_block_hash=22)]),
            _batch([reverse_lora_first]),
            _batch([reverse_inferred_replay]),
            _batch([_store([33], [9, 10, 11, 12], parent_block_hash=32)]),
        ]
    )

    child_inferred = batches[2].events[0].stored
    assert child_inferred.lora_name == "adapter"
    assert child_inferred.cache_salt == ""

    child_explicit = batches[5].events[0].stored
    assert child_explicit.lora_name == "adapter"
    assert child_explicit.cache_salt == "adapter"

    child_other = batches[8].events[0].stored
    assert child_other.lora_name == "adapter"
    assert child_other.cache_salt == "tenant-a"

    child_reverse = batches[11].events[0].stored
    assert child_reverse.lora_name == "adapter"
    assert child_reverse.cache_salt == ""


def test_rejected_non_main_and_main_stores_do_not_suppress_known_main_eviction():
    main_g2 = _store([1], [1, 2, 3, 4], group_idx=2, kv_cache_spec_kind="full_attention")
    bad_window_g2 = _store(
        [6],
        [1, 2, 3, 4],
        parent_block_hash=6,
        group_idx=2,
        kv_cache_spec_kind="sliding_window",
    )
    bad_main_g2 = _store(
        [7],
        [1, 2, 3, 4],
        parent_block_hash=7,
        group_idx=2,
        kv_cache_spec_kind="full_attention",
    )
    kindless_g2_remove = {
        "type": "BlockRemoved",
        "block_hashes": [1],
        "medium": "GPU",
        "group_idx": 2,
    }

    batches, counts = _normalize(
        [
            _batch([main_g2]),
            _batch([bad_window_g2, bad_main_g2]),
            _batch([kindless_g2_remove]),
        ]
    )

    assert len(batches[0].events) == 1
    assert batches[1].events == []
    assert len(batches[2].events) == 1
    assert list(batches[2].events[0].removed.block_hashes) == [1]
    assert counts.dropped["non_main_attention_group"] == 1
    assert counts.dropped["self_referencing_hashes"] == 1


def test_nameless_duplicate_preserves_explicit_salt_provenance():
    explicit_nameless = _store(
        [2],
        [5, 6, 7, 8],
        parent_block_hash=1,
        cache_salt="adapter",
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    inferred_repeat = _store(
        [2],
        [5, 6, 7, 8],
        parent_block_hash=1,
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    explicit_root = _store(
        [12],
        [5, 6, 7, 8],
        cache_salt="adapter",
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    inferred_root_repeat = _store(
        [12],
        [5, 6, 7, 8],
        extra_keys=[["adapter"]],
        kv_cache_spec_kind="sliding_window",
    )
    explicit_main = _store(
        [22],
        [5, 6, 7, 8],
        cache_salt="adapter",
        extra_keys=[["adapter"]],
    )
    inferred_main_repeat = _store(
        [22],
        [5, 6, 7, 8],
        extra_keys=[["adapter"]],
    )

    batches, _ = _normalize(
        [
            _batch([explicit_nameless]),
            _batch([inferred_repeat]),
            _batch([_store([3], [9, 10, 11, 12], parent_block_hash=2, lora_name="adapter")]),
            _batch([explicit_root]),
            _batch([inferred_root_repeat]),
            _batch([_store([13], [9, 10, 11, 12], parent_block_hash=12, lora_name="adapter")]),
            _batch([explicit_main]),
            _batch([inferred_main_repeat]),
            _batch([_store([23], [9, 10, 11, 12], parent_block_hash=22, lora_name="adapter")]),
        ]
    )

    for idx in (2, 5, 8):
        child = batches[idx].events[0].stored
        assert child.lora_name == "adapter"
        assert child.cache_salt == "adapter"


def test_late_lora_name_promotes_next_distinct_extra_key_as_salt():
    nameless_root = _store(
        [1],
        [1, 2, 3, 4],
        lora_id=7,
        extra_keys=[["adapter", "tenant-a"]],
        kv_cache_spec_kind="sliding_window",
    )
    multihop_root = _store(
        [11],
        [1, 2, 3, 4],
        lora_id=7,
        extra_keys=[["adapter", "adapter", "tenant-a"]],
        kv_cache_spec_kind="sliding_window",
    )
    dup_first = _store(
        [22],
        [1, 2, 3, 4],
        parent_block_hash=21,
        lora_id=7,
        extra_keys=[["adapter", "tenant-a"]],
        kv_cache_spec_kind="sliding_window",
    )
    dup_late_lora = _store(
        [22],
        [1, 2, 3, 4],
        parent_block_hash=21,
        lora_name="adapter",
        kv_cache_spec_kind="sliding_window",
    )
    main_root = _store(
        [31],
        [1, 2, 3, 4],
        lora_id=7,
        extra_keys=[["adapter", "tenant-a"]],
    )

    batches, _ = _normalize(
        [
            _batch([nameless_root]),
            _batch([_store([2], [5, 6, 7, 8], parent_block_hash=1, lora_name="adapter")]),
            _batch([multihop_root]),
            _batch([_store([12], [5, 6, 7, 8], parent_block_hash=11)]),
            _batch([_store([13], [9, 10, 11, 12], parent_block_hash=12, lora_name="adapter")]),
            _batch([dup_first]),
            _batch([dup_late_lora]),
            _batch([_store([23], [5, 6, 7, 8], parent_block_hash=22)]),
            _batch([main_root]),
            _batch([_store([32], [5, 6, 7, 8], parent_block_hash=31, lora_name="adapter")]),
        ]
    )

    for idx in (1, 4, 7, 9):
        child = batches[idx].events[0].stored
        assert child.lora_name == "adapter"
        assert child.cache_salt == "tenant-a"


# ---------------------------------------------------------------------------
# Streaming: ranks, cursors, replay
# ---------------------------------------------------------------------------


def _bind_consecutive(ctx, kind, count, attempts=20):
    """``count`` sockets of ``kind`` on consecutive ports, as the engines lay out ranks."""
    for _ in range(attempts):
        sockets = []
        try:
            first = ctx.socket(kind)
            if kind == zmq.XPUB:
                first.setsockopt(zmq.XPUB_VERBOSE, 1)
            base = first.bind_to_random_port("tcp://127.0.0.1")
            sockets.append(first)
            for offset in range(1, count):
                sock = ctx.socket(kind)
                if kind == zmq.XPUB:
                    sock.setsockopt(zmq.XPUB_VERBOSE, 1)
                sock.bind(f"tcp://127.0.0.1:{base + offset}")
                sockets.append(sock)
            return base, sockets
        except zmq.ZMQError:
            for sock in sockets:
                sock.close(linger=0)
    raise RuntimeError("no consecutive ports available")


@pytest_asyncio.fixture
async def bridge(request):
    ctx = zmq.asyncio.Context()
    base, pubs = _bind_consecutive(ctx, zmq.XPUB, 2)
    replay_base, routers = _bind_consecutive(ctx, zmq.ROUTER, 2)
    config = SimpleNamespace(
        endpoint=f"tcp://127.0.0.1:{base}",
        replay_endpoint=f"tcp://127.0.0.1:{replay_base}",
        topic="kv",
    )
    options = {"replay_timeout": 0.3, "recv_timeout": 0.1}
    # Indirect parametrization adds relay options (a load source, its intervals).
    options.update(getattr(request, "param", None) or {})

    async def handler(request, context):
        sources = kv_relay.rank_sources(config, range(len(pubs)))
        async for batch in kv_relay.relay(
            sources,
            kv_relay.Engine.SGLANG,
            request.start_sequence_number,
            context,
            topic=config.topic,
            zmq_context=ctx,
            load_records_before_first_batch=request.load_records_before_first_batch,
            requested_incarnation=getattr(request, "publisher_incarnation", 0),
            **options,
        ):
            yield batch

    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "test.KvEvents",
                {
                    "Subscribe": grpc.unary_stream_rpc_method_handler(
                        handler,
                        request_deserializer=common_pb2.SubscribeKvEventsRequest.FromString,
                        response_serializer=common_pb2.KvEventBatch.SerializeToString,
                    )
                },
            ),
        )
    )
    grpc_port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{grpc_port}")
    rpc = channel.unary_stream(
        "/test.KvEvents/Subscribe",
        request_serializer=common_pb2.SubscribeKvEventsRequest.SerializeToString,
        response_deserializer=common_pb2.KvEventBatch.FromString,
    )

    def subscribe(cursor=0, *, load_records_before_first_batch=False, publisher_incarnation=0):
        return rpc(
            common_pb2.SubscribeKvEventsRequest(
                start_sequence_number=cursor,
                load_records_before_first_batch=load_records_before_first_batch,
                publisher_incarnation=publisher_incarnation,
            )
        )

    async def subscribed():
        # XPUB acknowledges each actual subscription; no timing sleeps needed.
        for pub in pubs:
            while await asyncio.wait_for(pub.recv(), 3) != b"\x01kv":
                pass

    async def publish(rank, seq, payload=None):
        payload = (
            _batch([_store([seq + 1], [1, 2, 3, 4])], rank=None) if payload is None else payload
        )
        await pubs[rank].send_multipart([b"kv", seq.to_bytes(8, "big"), payload])

    async def replay_request(rank):
        frames = await asyncio.wait_for(routers[rank].recv_multipart(), 3)
        assert frames[1] == b""
        return frames[0], int.from_bytes(frames[2], "big")

    async def replay_send(rank, identity, seq, payload=None, framing="sglang"):
        payload = _batch([_store([seq + 1], [1, 2, 3, 4])]) if payload is None else payload
        seq_bytes = kv_relay._END_SEQ if seq == -1 else seq.to_bytes(8, "big")
        frames = [identity, b"", seq_bytes, payload if seq != -1 else b""]
        if framing == "vllm":
            frames.insert(2, b"kv" if seq != -1 else b"")
        await routers[rank].send_multipart(frames)

    try:
        yield SimpleNamespace(
            subscribe=subscribe,
            subscribed=subscribed,
            publish=publish,
            replay_request=replay_request,
            replay_send=replay_send,
            pubs=pubs,
            routers=routers,
            config=config,
            options=options,
        )
    finally:
        await channel.close()
        await server.stop(None)
        for sock in pubs + routers:
            sock.close(linger=0)
        await asyncio.to_thread(ctx.term)


async def read(call):
    return await asyncio.wait_for(call.read(), 3)


async def read_error(call, after_at_most=3):
    """The status the stream ends with, allowing a few batches before it."""
    with pytest.raises(grpc.aio.AioRpcError) as error:
        for _ in range(after_at_most + 1):
            await read(call)
    return error.value.code()


@pytest.mark.asyncio
async def test_ranks_are_tagged_from_their_socket_and_keep_their_own_sequence_numbers(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    await bridge.publish(0, 1)
    await bridge.publish(1, 0)  # rank 1 starts its own count; not stale
    await bridge.publish(1, 1)
    seen = [await read(call) for _ in range(4)]
    # The two sockets are polled together, so ranks interleave; each rank's
    # own order and numbering hold (the gateway keeps a cursor per rank) and
    # every batch carries its socket's rank.
    per_rank = {0: [], 1: []}
    for batch in seen:
        per_rank[batch.dp_rank].append(
            (batch.sequence_number, batch.events[0].stored.blocks[0].block_hash)
        )
    assert per_rank == {0: [(0, 1), (1, 2)], 1: [(0, 1), (1, 2)]}
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("framing", ["sglang", "vllm"])
async def test_a_gap_is_filled_from_that_ranks_replay_before_later_batches(bridge, framing):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(1, 0)
    assert (await read(call)).dp_rank == 1
    # Rank 1 skips 1 and 2; rank 0 keeps publishing meanwhile.
    await bridge.publish(1, 3)
    identity, start = await bridge.replay_request(1)
    assert start == 1
    await bridge.publish(0, 0)
    for seq in (1, 2, 3):  # the replay overlaps the live batch 3
        await bridge.replay_send(1, identity, seq, framing=framing)
    await bridge.replay_send(1, identity, -1, framing=framing)
    hashes = []
    for _ in range(4):
        batch = await read(call)
        hashes.append((batch.dp_rank, batch.events[0].stored.blocks[0].block_hash))
    # Replayed 1, 2, 3 for rank 1 in order, the live 3 deduplicated, then rank 0.
    assert hashes[:3] == [(1, 2), (1, 3), (1, 4)]
    assert hashes[3] == (0, 1)
    await bridge.publish(1, 4)
    assert (await read(call)).events[0].stored.blocks[0].block_hash == 5
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [{"publisher_incarnation": 77}], indirect=True)
async def test_the_batches_of_a_gap_replay_are_marked_replayed_and_live_ones_are_not(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(1, 0)
    assert (await read(call)).replayed is False
    await bridge.publish(1, 3)  # 1 and 2 skipped
    identity, start = await bridge.replay_request(1)
    assert start == 1
    await bridge.publish(0, 0)
    for seq in (1, 2, 3):  # the replay overlaps the live batch 3
        await bridge.replay_send(1, identity, seq)
    await bridge.replay_send(1, identity, -1)
    marks = []
    for _ in range(4):
        batch = await read(call)
        assert batch.publisher_incarnation == 77  # a marked batch keeps the relay's stamp
        marks.append((batch.dp_rank, batch.sequence_number, batch.replayed))
    # Rank 1's replay is marked; rank 0's live batch, forwarded after it, is not.
    assert marks == [(1, 1, True), (1, 2, True), (1, 3, True), (0, 0, False)]
    await bridge.publish(1, 4)
    batch = await read(call)
    assert (batch.sequence_number, batch.replayed) == (4, False)
    call.cancel()


@pytest.mark.asyncio
async def test_live_batches_the_replay_already_covered_are_duplicates_not_a_restart(bridge):
    """A gap's replay usually runs past the live batch that exposed it, and the
    live batches the publisher sent meanwhile are queued on the SUB socket:
    they arrive below the cursor the replay left. They are duplicates of what
    the replay forwarded, not a publisher restart, and the stream goes on; a
    sequence below what the replay covered is still a restart."""
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    assert (await read(call)).sequence_number == 0
    await bridge.publish(0, 3)  # 1 and 2 skipped
    identity, start = await bridge.replay_request(0)
    assert start == 1
    await bridge.publish(0, 4)  # published while the replay runs: queued behind it
    await bridge.publish(0, 5)
    for seq in (1, 2, 3, 4, 5):  # the replay fills the gap and runs past the live 3, 4 and 5
        await bridge.replay_send(0, identity, seq)
    await bridge.replay_send(0, identity, -1)
    hashes = [(await read(call)).events[0].stored.blocks[0].block_hash for _ in range(5)]
    assert hashes == [2, 3, 4, 5, 6], "replayed 1..5, each once"
    await bridge.publish(0, 6)  # the queued 4 and 5 were duplicates; live continues
    assert (await read(call)).events[0].stored.blocks[0].block_hash == 7
    await bridge.publish(0, 0)  # below everything the replay covered: a restart
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS


@pytest.mark.asyncio
async def test_the_replay_window_closes_once_the_live_stream_is_past_it(bridge):
    """The duplicates a replay leaves on the SUB queue can only arrive until
    the first live batch past the replay; after that a sequence inside the
    old window can only come from a restarted publisher, and it must end
    the stream like any other restart instead of being swallowed."""
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    assert (await read(call)).sequence_number == 0
    await bridge.publish(0, 3)  # 1 and 2 skipped
    identity, start = await bridge.replay_request(0)
    assert start == 1
    await bridge.publish(0, 4)  # queued behind the replay
    for seq in (1, 2, 3, 4):
        await bridge.replay_send(0, identity, seq)
    await bridge.replay_send(0, identity, -1)
    for _ in range(4):
        await read(call)
    await bridge.publish(0, 5)  # live catches up past the replay: the window closes
    assert (await read(call)).events[0].stored.blocks[0].block_hash == 6
    await bridge.publish(0, 2)  # inside the old window now: a restarted publisher
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["truncated", "empty", "timeout", "short", "malformed"])
async def test_an_unverifiable_replay_ends_the_stream_with_data_loss(bridge, fault):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    assert (await read(call)).sequence_number == 0
    await bridge.publish(0, 4)
    identity, start = await bridge.replay_request(0)
    assert start == 1
    if fault == "truncated":
        await bridge.replay_send(0, identity, 2)  # history no longer holds 1
    elif fault == "empty":
        await bridge.replay_send(0, identity, -1)
    elif fault == "short":
        await bridge.replay_send(0, identity, 1)
        await bridge.replay_send(0, identity, -1)  # ends before 3
    elif fault == "malformed":
        await bridge.routers[0].send_multipart([identity, b"", b"bad"])
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS


@pytest.mark.asyncio
async def test_a_gap_without_a_replay_endpoint_ends_the_stream(bridge):
    bridge.config.replay_endpoint = None
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    assert (await read(call)).sequence_number == 0
    await bridge.publish(0, 2)
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS


@pytest.mark.asyncio
async def test_a_publisher_restart_ends_the_stream_with_data_loss(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 5)
    assert (await read(call)).sequence_number == 5
    await bridge.publish(0, 0)
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS


@pytest.mark.asyncio
async def test_a_nonzero_cursor_is_refused_before_subscribing(bridge):
    call = bridge.subscribe(100)
    assert await read_error(call) == grpc.StatusCode.OUT_OF_RANGE
    assert not await bridge.pubs[0].poll(timeout=50)


@pytest.mark.asyncio
async def test_bad_payloads_relay_empty_and_duplicates_are_skipped_without_replay(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    await bridge.publish(0, 1, b"not msgpack")
    await bridge.publish(0, 1, b"not msgpack")
    await bridge.pubs[0].send_multipart([b"kv", b"short"])
    await bridge.publish(0, 2)
    await bridge.publish(0, 2)
    seen = [await read(call) for _ in range(3)]
    # The undecodable payload goes out as an empty batch under its sequence,
    # so the gateway sees no gap for it; its repeat and the repeat of 2 are
    # duplicates, the short frame is ignored.
    assert [(b.sequence_number, b.dp_rank, len(b.events)) for b in seen] == [
        (0, 0, 1),
        (1, 0, 0),
        (2, 0, 1),
    ]
    assert seen[2].events[0].stored.blocks[0].block_hash == 3
    assert not await bridge.routers[0].poll(timeout=50), "no replay for a consumed sequence"
    call.cancel()


@pytest.mark.asyncio
async def test_cancellation_releases_every_subscription(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    call.cancel()
    for pub in bridge.pubs:
        assert await asyncio.wait_for(pub.recv(), 3) == b"\x00kv"


# ---------------------------------------------------------------------------
# Engine-exact hashes and the opt-in check
# ---------------------------------------------------------------------------


def test_sglang_hashes_reproduce_the_published_vectors():
    def ints(tokens, page, prior=None):
        return [i for _, i in kv_relay.sglang_chain(tokens, page, prior)]

    assert ints([1, 2, 3, 4], 4) == [-3488128144981237669]
    assert ints([10, 20, 30, 40, 50, 60, 70, 80], 2) == [
        978178666101069530,
        -895308556211281782,
        -8033692805846017938,
        835415944263129316,
    ]
    assert kv_relay.sglang_event_int(hashlib.sha256(b"").digest()) == -2039914840885289964
    seed = kv_relay.sglang_salt_seed("tenant-a")
    assert seed.hex() == "f5d0f785efe6042a4e4b0297a4d712917e1763c850835e93df58b373fd47fd2c"
    assert ints([1, 2, 3, 4, 5, 6, 7, 8], 4, seed) == [3718046898735569995, 3308615664605479373]
    assert (
        kv_relay.sglang_event_int(kv_relay.sglang_page(None, [1, 2, 2, 3, 3, 4, 4, 5]))
        == -638950109823820341
    )
    assert ints([1, 2, 3], 4) == [], "only full pages"


def test_vllm_sha256_cbor_hashes_reproduce_the_reference_run():
    # hash_block_tokens with sha256_cbor from vLLM at 0c16eee3f1, PYTHONHASHSEED unset.
    assert (
        kv_relay.vllm_none_hash().hex()
        == "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0"
    )
    a = kv_relay.vllm_block(None, [1, 2, 3, 4])
    assert a.hex() == "58d0879dff3800f65f8c5fd449d73048c0f7699dd238a03b84b146b151d55111"
    assert kv_relay.vllm_event_int(a) == -8885242862429187823
    b = kv_relay.vllm_block(a, [5, 6, 7, 8])
    assert b.hex() == "e1bc29393a2da9fd798f35ff04d215f846aee6df4b803ce3d43b57df56b58fb1"
    assert [i for _, i in kv_relay.vllm_chain([1, 2, 3, 4, 5, 6, 7, 8], 4)] == [
        -8885242862429187823,
        -3153830497298837583,
    ]
    lora = ("lora", "adapter", "/adapters/adapter")
    c = kv_relay.vllm_block(
        None,
        [1, 2, 3, 4],
        [lora, ("mm", "mm-abc", 0), ("cache_salt", "salt-1"), ("prompt_embeds", bytes(range(32)))],
    )
    assert c.hex() == "280bce663478b44320e68be593605214c94f7648ac34b4b94274fdcd0f2a8a04"
    d = kv_relay.vllm_block(c, [5, 6, 7, 8], [lora, ("mm", "mm-abc", -4)])
    assert d.hex() == "33e7394e25b7be46c7bf0c090da02e903b4e9d9536b1c18eed4d6e57e7a3658a"
    e = kv_relay.vllm_block(
        None,
        [1, 2, 3, 4],
        [("mm", "mm-abc", 0), ("cache_salt", "salt-1"), ("prompt_embeds", bytes(range(32)))],
    )
    assert e.hex() == "0d7b0d8344b79ad5e183b117cacc04aeb415bfdfa968fd28f611bc6971f4abba"
    f = kv_relay.vllm_block(e, [5, 6, 7, 8], [("mm", "mm-abc", -4)])
    assert f.hex() == "b81a4631bec909b72bcd0081cc2d7c87bcce5652c48318f9615e4aa3370c1d69"
    g = kv_relay.vllm_block(f, [9, 10, 11, 12])
    assert g.hex() == "024cf74ecdb93c6049fe59a66321192aab04701a75ac3e86619395104df937c4"


def _checked(normalizer):
    c = normalizer.counts
    return c.hash_checked, c.hash_mismatch, c.hash_unverifiable


def test_hash_check_verifies_sglang_chains_and_counts_mismatches():
    chain = kv_relay.sglang_chain([1, 2, 3, 4, 5, 6, 7, 8], 4)
    first, second = chain[0][1], chain[1][1]
    normalizer = kv_relay.Normalizer(hash_check="sglang")
    batch = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([first], [1, 2, 3, 4]),
                    _store([second], [5, 6, 7, 8], parent_block_hash=first),
                    _store([second + 1], [5, 6, 7, 8], parent_block_hash=first),  # tampered
                    _store([99], [9, 10, 11, 12], parent_block_hash=12345),  # unknown parent
                ]
            )
        ),
        1,
    )
    assert len(batch.events) == 4, "a mismatch never drops"
    assert _checked(normalizer) == (3, 1, 1)

    seed = kv_relay.sglang_salt_seed("tenant-a")
    salted = kv_relay.sglang_chain([1, 2, 3, 4, 5, 6, 7, 8], 4, seed)
    normalizer = kv_relay.Normalizer(hash_check="SGLANG")
    normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([salted[0][1], salted[1][1]], list(range(1, 9)), cache_salt="tenant-a")])
        ),
        1,
    )
    assert _checked(normalizer) == (2, 0, 0)

    normalizer = kv_relay.Normalizer(hash_check="sglang")
    normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([-638950109823820341], [[1, 2], [2, 3], [3, 4], [4, 5]])])
        ),
        1,
    )
    assert _checked(normalizer) == (1, 0, 0)


def test_hash_check_verifies_vllm_sha256_cbor_chains():
    a, b = -8885242862429187823, -3153830497298837583
    normalizer = kv_relay.Normalizer(hash_check="vllm_sha256_cbor")
    batch = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([a, b], list(range(1, 9))),
                    _store([7], [9, 10, 11, 12], parent_block_hash=b, lora_name="adapter"),
                    _store(
                        [8], [9, 10, 11, 12, 13], parent_block_hash=b
                    ),  # unaligned, dropped first
                ]
            )
        ),
        1,
    )
    assert len(batch.events) == 2
    assert _checked(normalizer) == (2, 0, 1)

    embeds = bytes(range(32))
    e = kv_relay.vllm_block(
        None,
        [1, 2, 3, 4],
        [("mm", "mm-abc", 0), ("cache_salt", "salt-1"), ("prompt_embeds", embeds)],
    )
    f = kv_relay.vllm_block(e, [5, 6, 7, 8], [("mm", "mm-abc", -4)])
    g = kv_relay.vllm_block(f, [9, 10, 11, 12])
    ei, fi, gi = (kv_relay.vllm_event_int(x) for x in (e, f, g))
    normalizer = kv_relay.Normalizer(hash_check="vllm-sha256-cbor")
    batch = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([ei], [1, 2, 3, 4], extra_keys=[[["mm-abc", 0], "salt-1", embeds]]),
                    _store([fi], [5, 6, 7, 8], parent_block_hash=ei, extra_keys=[[["mm-abc", -4]]]),
                    _store([gi], [9, 10, 11, 12], parent_block_hash=fi),
                    _store(
                        [5], [13, 14, 15, 16], parent_block_hash=gi, extra_keys=[[3]]
                    ),  # unknown key shape
                ]
            )
        ),
        1,
    )
    assert len(batch.events) == 4
    assert _checked(normalizer) == (3, 0, 1)
    assert batch.events[0].stored.cache_salt == "salt-1"


def test_hash_check_is_off_unless_asked(caplog):
    assert kv_relay.Normalizer().hash_check is None
    assert kv_relay.Normalizer(hash_check="").hash_check is None
    with caplog.at_level("WARNING"):
        assert kv_relay.Normalizer(hash_check="xxhash").hash_check is None
    assert "names no known engine hash" in caplog.text
    normalizer = kv_relay.Normalizer()
    normalizer.normalize_batch(kv_relay.decode_batch(_batch([_store([1], [1, 2, 3, 4])])), 1)
    assert _checked(normalizer) == (0, 0, 0)


# ---------------------------------------------------------------------------
# Streaming: the load record on the stream
# ---------------------------------------------------------------------------


class _Loads:
    """A load source the tests move: the record for any rank."""

    def __init__(self):
        self.record = common_pb2.EngineLoad(
            running_requests=1, token_usage=0.25, cache_hit_rate=0.5, max_total_num_tokens=400
        )

    def __call__(self, rank):
        copy = common_pb2.EngineLoad()
        copy.CopyFrom(self.record)
        return copy


_LOADS = _Loads()
_WITH_LOADS = {
    "load_source": _LOADS,
    "load_tick": 0.02,
    "heartbeat_interval": 0.2,
    "heartbeat_backoff": 1.0,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_every_relayed_batch_carries_the_servicers_load_record(bridge):
    _LOADS.record.running_requests = 1
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    await bridge.publish(1, 0)
    seen = [await read(call) for _ in range(2)]
    assert sorted((batch.dp_rank, batch.sequence_number) for batch in seen) == [(0, 0), (1, 0)]
    assert [batch.load.sample for batch in seen] == [1, 2]
    assert all(not batch.load.load_only for batch in seen)
    assert all(batch.load.running_requests == 1 for batch in seen)
    # Each rank's first record carries its telemetry; a rank's follow-up batch
    # within the heartbeat interval carries the core only.
    for batch in seen:
        assert batch.load.cache_hit_rate == 0.5 and batch.load.max_total_num_tokens == 400
    await bridge.publish(0, 1)
    follow_up = await read(call)
    assert (follow_up.dp_rank, follow_up.sequence_number, follow_up.load.sample) == (0, 1, 3)
    assert not follow_up.load.HasField("cache_hit_rate")
    assert follow_up.load.token_usage == 0.25
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_an_idle_stream_heartbeats_a_load_only_batch_on_the_last_sequence(bridge):
    _LOADS.record.running_requests = 1
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(1, 0)
    first = await read(call)
    assert (first.sequence_number, first.dp_rank) == (0, 1)
    started = asyncio.get_running_loop().time()
    beat = await read(call)
    elapsed = asyncio.get_running_loop().time() - started
    assert beat.load.load_only and beat.sequence_number == 0 and beat.dp_rank == 1
    assert beat.events == [] and beat.load.sample == 2
    assert 0.1 < elapsed < 1.0, elapsed  # the heartbeat interval, not the backoff
    assert beat.load.cache_hit_rate == 0.5  # the telemetry rides the heartbeat
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_a_changed_record_is_pushed_within_the_tick_without_an_event(bridge):
    _LOADS.record.running_requests = 1
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    assert (await read(call)).sequence_number == 0
    _LOADS.record.running_requests = 5
    started = asyncio.get_running_loop().time()
    pushed = await read(call)
    elapsed = asyncio.get_running_loop().time() - started
    assert pushed.load.load_only and pushed.load.running_requests == 5
    assert pushed.sequence_number == 0
    assert elapsed < 0.15, elapsed  # the tick, not the heartbeat interval
    call.cancel()


@pytest.mark.asyncio
async def test_without_a_load_source_the_stream_carries_cache_events_only(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    batch = await read(call)
    assert not batch.HasField("load")
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(call.read(), 0.5)  # no heartbeat either
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_idle_reconnect_emits_pre_first_batch_load_records_when_requested(bridge):
    _LOADS.record.running_requests = 2
    call = bridge.subscribe(load_records_before_first_batch=True)
    await bridge.subscribed()
    seen = [await read(call) for _ in range(2)]
    assert sorted((b.dp_rank, b.sequence_number, list(b.events)) for b in seen) == [
        (0, 0, []),
        (1, 0, []),
    ]
    assert all(b.load.load_only and b.load.running_requests == 2 for b in seen)
    assert [b.load.sample for b in seen] == [1, 2]
    # A subsequent real batch still carries the record and advances the rank's sequence.
    await bridge.publish(0, 7)
    real = await read(call)
    assert (real.dp_rank, real.sequence_number, real.load.load_only) == (0, 7, False)
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_idle_stream_without_records_before_first_batch_waits_for_first_event(bridge):
    _LOADS.record.running_requests = 1
    call = bridge.subscribe(load_records_before_first_batch=False)
    await bridge.subscribed()
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(call.read(), 0.35)
    call.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_a_quiet_rank_keeps_its_own_heartbeat_while_another_publishes(bridge):
    _LOADS.record.running_requests = 1
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    await bridge.publish(1, 0)
    initial = [await read(call) for _ in range(2)]
    assert sorted((b.dp_rank, b.sequence_number) for b in initial) == [(0, 0), (1, 0)]

    stop = asyncio.Event()

    async def flood_rank_zero():
        seq = 1
        while not stop.is_set():
            await bridge.publish(0, seq)
            seq += 1
            await asyncio.sleep(0.005)

    publisher = asyncio.create_task(flood_rank_zero())
    quiet_beats = []
    rank_zero_batches = 0
    try:
        deadline = asyncio.get_running_loop().time() + 1.5
        while len(quiet_beats) < 2:
            remaining = deadline - asyncio.get_running_loop().time()
            assert remaining > 0, (
                f"timed out waiting for quiet rank 1 heartbeats after {rank_zero_batches} rank-0 batches"
            )
            batch = await asyncio.wait_for(call.read(), remaining)
            if batch.dp_rank == 1:
                assert batch.load.load_only
                assert batch.sequence_number == 0
                assert list(batch.events) == []
                quiet_beats.append(batch.load.sample)
            else:
                rank_zero_batches += 1
        assert not publisher.done()
    finally:
        stop.set()
        await publisher
        call.cancel()

    assert len(quiet_beats) >= 2
    assert rank_zero_batches >= 20


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [{"publisher_incarnation": 77}], indirect=True)
async def test_relay_stamps_publisher_incarnation_and_rejects_mismatch(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    batch = await read(call)
    inc = batch.publisher_incarnation
    assert inc == 77
    call.cancel()

    # Matching explicit incarnation with cursor 0 is accepted.
    same = bridge.subscribe(cursor=0, publisher_incarnation=inc)
    await bridge.subscribed()
    await bridge.publish(0, 1)
    second = await read(same)
    assert second.publisher_incarnation == inc
    same.cancel()

    # Stale non-zero incarnation is rejected with OUT_OF_RANGE.
    stale = bridge.subscribe(cursor=0, publisher_incarnation=inc ^ 1 or 2)
    with pytest.raises(grpc.aio.AioRpcError) as exc_info:
        await stale.read()
    assert exc_info.value.code() == grpc.StatusCode.OUT_OF_RANGE


@pytest.mark.asyncio
async def test_relay_rejects_tagged_resume_after_in_process_restart(bridge):
    call = bridge.subscribe()
    await bridge.subscribed()
    await bridge.publish(0, 0)
    first = await read(call)
    old_inc = first.publisher_incarnation
    assert old_inc != 0
    await bridge.publish(0, 1)
    await read(call)
    # In-process upstream publisher restart regresses the sequence and aborts the stream.
    await bridge.publish(0, 0)
    assert await read_error(call) == grpc.StatusCode.DATA_LOSS

    # Reconnecting with (0, old_inc) must be rejected with OUT_OF_RANGE so the subscriber clears.
    stale = bridge.subscribe(cursor=0, publisher_incarnation=old_inc)
    assert await read_error(stale) == grpc.StatusCode.OUT_OF_RANGE

    # Resubscribing from (0, 0) succeeds under a fresh incarnation.
    fresh = bridge.subscribe(cursor=0, publisher_incarnation=0)
    await bridge.subscribed()
    await bridge.publish(0, 1)
    second = await read(fresh)
    assert second.publisher_incarnation != 0
    assert second.publisher_incarnation != old_inc
    fresh.cancel()

    # Even without observing a mid-stream regression (disconnected at seq 0), a stateless
    # per-RPC relay cannot prove publisher continuity and rejects (0, last_inc).
    again = bridge.subscribe(cursor=0, publisher_incarnation=second.publisher_incarnation)
    assert await read_error(again) == grpc.StatusCode.OUT_OF_RANGE


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", [_WITH_LOADS], indirect=True)
async def test_relay_stamps_publisher_incarnation_on_load_only_heartbeats(bridge):
    _LOADS.record.running_requests = 2
    call = bridge.subscribe(load_records_before_first_batch=True)
    await bridge.subscribed()
    beats = [await read(call) for _ in range(2)]
    assert all(b.load.load_only for b in beats)
    incarnation = beats[0].publisher_incarnation
    assert incarnation != 0
    assert all(b.publisher_incarnation == incarnation for b in beats)
    await bridge.publish(0, 1)
    deadline = asyncio.get_running_loop().time() + 3.0
    real = None
    while real is None:
        remaining = deadline - asyncio.get_running_loop().time()
        assert remaining > 0, "timed out waiting for rank-0 sequence-1 data batch"
        batch = await asyncio.wait_for(call.read(), remaining)
        if batch.load.load_only:
            assert batch.publisher_incarnation == incarnation
            continue
        assert (batch.dp_rank, batch.sequence_number) == (0, 1)
        real = batch
    assert real.publisher_incarnation == incarnation
    call.cancel()


def test_dropped_parent_drops_narrow_descendants_transitively():
    wide_parent = _store([10, 11], [1, 2, 3, 1 << 40, 5, 6, 7, 8])
    child = _store([12], [101, 102, 103, 104], parent_block_hash=11)
    grandchild = _store([13], [201, 202, 203, 204], parent_block_hash=12)
    sibling = _store([14], [301, 302, 303, 304], parent_block_hash=10)
    batches, counts = _normalize([_batch([wide_parent, child]), _batch([grandchild, sibling])])
    assert [len(batch.events) for batch in batches] == [0, 0]
    assert counts.forwarded_stored == 0
    assert counts.dropped == {"malformed": 1, "dropped_parent": 3}


def test_dropped_unaligned_placeholder_self_referencing_and_malformed_size_drop_children():
    events = [
        _store([20], [1, 2, 3]),
        _store([21], []),
        _store([22], [1, 2, 3, 4], parent_block_hash=22),
        _store([23], [1, 2, 3, 4], block_size="bad"),
        _store([30], [11, 12, 13, 14], parent_block_hash=20),
        _store([31], [21, 22, 23, 24], parent_block_hash=21),
        _store([32], [31, 32, 33, 34], parent_block_hash=22),
        _store([33], [41, 42, 43, 44], parent_block_hash=23),
    ]
    batches, counts = _normalize([_batch(events)])
    assert batches[0].events == []
    assert counts.forwarded_stored == 0
    assert counts.dropped == {
        "unaligned_blocks": 1,
        "placeholder": 1,
        "self_referencing_hashes": 1,
        "malformed": 1,
        "dropped_parent": 4,
    }


def test_cold_start_and_valid_restore_preserve_valid_chains():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([50], [1, 2, 3, 4], parent_block_hash=999),
                    _store([70], [1, 2, 3, 1 << 40]),
                    _store([71], [5, 6, 7, 8], parent_block_hash=70),
                ]
            ),
            _batch(
                [
                    _store([70], [9, 10, 11, 12]),
                    _store([72], [13, 14, 15, 16], parent_block_hash=70),
                    _store([73], [17, 18, 19, 20], parent_block_hash=71),
                ]
            ),
        ]
    )
    assert [
        [b.block_hash for b in event.stored.blocks] for batch in batches for event in batch.events
    ] == [[50], [70], [72]]
    assert counts.forwarded_stored == 3
    assert counts.dropped == {"malformed": 1, "dropped_parent": 2}


def test_live_non_local_foreign_non_main_other_tier_and_other_rank_do_not_poison_omitted():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([80], [1, 2, 3, 4]),
                    _store([80, 81], [1, 2, 3, 1 << 40, 5, 6, 7, 8]),
                    _store([82], [1, 2, 3, 1 << 40], locality="REMOTE"),
                    _store([83], [1, 2, 3, 1 << 40], ownership="kvcr"),
                    _store([84], [1, 2, 3, 1 << 40], medium="MARS"),
                    _store(
                        [85],
                        [1, 2, 3, 1 << 40],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store([86], [], block_size=0, medium="CPU"),
                    _store([87], [1, 2, 3, 1 << 40]),
                ],
                rank=0,
            )
        ),
        0,
    )
    assert len(b0.events) == 1
    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([180], [5, 6, 7, 8], parent_block_hash=80),
                    _store([181], [9, 10, 11, 12], parent_block_hash=81),
                    _store([182], [13, 14, 15, 16], parent_block_hash=82),
                    _store([183], [17, 18, 19, 20], parent_block_hash=83),
                    _store([184], [21, 22, 23, 24], parent_block_hash=84),
                    _store([185], [25, 26, 27, 28], parent_block_hash=85),
                    _store([186], [29, 30, 31, 32], parent_block_hash=86),
                ],
                rank=0,
            )
        ),
        1,
    )
    assert [e.stored.blocks[0].block_hash for e in b1.events] == [180, 182, 183, 184, 185, 186]
    rank1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([187], [33, 34, 35, 36], parent_block_hash=87)], rank=1)
        ),
        2,
    )
    assert [e.stored.blocks[0].block_hash for e in rank1.events] == [187]
    assert normalizer.counts.dropped["dropped_parent"] == 1


def test_all_blocks_cleared_resets_omitted_per_rank_and_block_removed_keeps_it():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([90], [1, 2, 3, 1 << 40]),
                    {"type": "BlockRemoved", "block_hashes": [90], "medium": "GPU"},
                    _store([91], [1, 2, 3, 4], parent_block_hash=90),
                ],
                rank=0,
            )
        ),
        0,
    )
    assert [e.WhichOneof("data") for e in b0.events] == ["removed"]
    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(_batch([_store([90], [1, 2, 3, 1 << 40])], rank=1)),
        1,
    )
    assert list(b1.events) == []
    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    {"type": "AllBlocksCleared"},
                    _store([92], [5, 6, 7, 8], parent_block_hash=90),
                ],
                rank=0,
            )
        ),
        2,
    )
    assert [e.WhichOneof("data") for e in b2.events] == ["cleared", "stored"]
    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    {"type": "AllBlocksCleared", "ownership": "kvcr"},
                    _store([93], [9, 10, 11, 12], parent_block_hash=90),
                ],
                rank=1,
            )
        ),
        3,
    )
    assert list(b3.events) == []
    assert normalizer.counts.dropped["dropped_parent"] == 2


def test_omitted_blocks_eviction_is_lru_and_strictly_bounded_past_cap():
    small = kv_relay.Normalizer(omitted_cap=3)
    b0 = small.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1, 2, 3], "bad"),
                    _store([10], [1, 2, 3, 4], parent_block_hash=1),
                ]
            )
        ),
        0,
    )
    assert list(b0.events) == []
    # Touching 1 moved it to MRU and inserting child 10 evicted LRU 2.
    b1 = small.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([11], [1, 2, 3, 4], parent_block_hash=2),
                    _store([12], [5, 6, 7, 8], parent_block_hash=1),
                ]
            )
        ),
        1,
    )
    assert [e.stored.blocks[0].block_hash for e in b1.events] == [11]

    bounded = kv_relay.Normalizer()
    cap = kv_relay.OMITTED_BLOCKS_CAP
    over_cap = list(range(1, cap + 65))
    bounded.normalize_batch(
        kv_relay.decode_batch(_batch([_store(over_cap, "bad")])),
        0,
    )
    omitted = bounded.ranks[0].omitted[common_pb2.KV_CACHE_TIER_DEVICE]
    assert len(omitted) == cap
    b_evicted = bounded.normalize_batch(
        kv_relay.decode_batch(_batch([_store([999_999], [1, 2, 3, 4], parent_block_hash=1)])),
        1,
    )
    assert len(b_evicted.events) == 1
    b_retained = bounded.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([999_998], [5, 6, 7, 8], parent_block_hash=cap + 64)])
        ),
        2,
    )
    assert list(b_retained.events) == []


def test_omitted_blocks_uses_ordered_dict_for_constant_time_eviction():
    omitted = kv_relay._OmittedBlocks(cap=3)
    assert isinstance(omitted._entries, OrderedDict)
    for block_hash in (1, 2, 3):
        omitted.insert(block_hash)
    assert omitted.contains_and_touch(1)
    omitted.insert(4)
    assert list(omitted._entries.keys()) == [3, 1, 4]
    omitted.insert(3)
    assert list(omitted._entries.keys()) == [1, 4, 3]
    omitted.remove(4)
    assert list(omitted._entries.keys()) == [1, 3]


def test_restoring_suppressed_child_reconciles_first_removal():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([10], [1, 2, 3, 1 << 40]),
                    _store([11], [5, 6, 7, 8], parent_block_hash=10),
                ]
            )
        ),
        0,
    )
    assert list(b0.events) == []

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([10, 11], [1, 2, 3, 4, 5, 6, 7, 8]),
                    {"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU"},
                    _store([12], [9, 10, 11, 12], parent_block_hash=11),
                ]
            )
        ),
        1,
    )
    assert [e.WhichOneof("data") for e in b1.events] == ["stored", "stored"]
    assert 11 in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    assert normalizer.counts.dropped["dropped_parent"] == 1
    assert normalizer.counts.dropped["suppressed_copy"] == 1

    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([{"type": "BlockRemoved", "block_hashes": [11], "medium": "GPU"}])
        ),
        2,
    )
    assert [e.WhichOneof("data") for e in b2.events] == ["removed"]
    assert 11 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([20], [1, 2, 3, 1 << 40]),
                    _store([21], [25, 26, 27, 28], parent_block_hash=20),
                    _store([29], [29, 30, 31, 32]),
                    _store([20, 21], [21, 22, 23, 24, 25, 26, 27, 28]),
                    {"type": "BlockRemoved", "block_hashes": [21, 29], "medium": "GPU"},
                ]
            )
        ),
        3,
    )
    assert [e.WhichOneof("data") for e in b3.events] == ["stored", "stored", "removed"]
    assert list(b3.events[2].removed.block_hashes) == [29]
    assert 21 in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b4 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([30], [1, 2, 3, 1 << 40]),
                    _store([31], [35, 36, 37, 38], parent_block_hash=30),
                    {"type": "BlockRemoved", "block_hashes": [31], "medium": "GPU"},
                    _store([30, 31], [31, 32, 33, 34, 35, 36, 37, 38]),
                    {"type": "BlockRemoved", "block_hashes": [31], "medium": "GPU"},
                ]
            )
        ),
        4,
    )
    assert [e.WhichOneof("data") for e in b4.events][-1] == "removed"
    assert 31 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]


def test_malformed_store_persists_group_kind_for_later_kindless_events():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [400],
                        [1, 2, 3, 1 << 40],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            )
        ),
        0,
    )
    assert list(b0.events) == []

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([401], [5, 6, 7, 8], group_idx=1),
                    _store([402], [9, 10, 11, 12], parent_block_hash=400, group_idx=0),
                ]
            )
        ),
        1,
    )
    assert [e.stored.blocks[0].block_hash for e in b1.events] == [402]
    assert normalizer.counts.dropped["non_main_attention_group"] == 1

    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([403], [1, 2, 3, 4], group_idx=2),
                    _store(
                        [404],
                        [1, 2, 3, 1 << 40],
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            )
        ),
        2,
    )
    assert list(b2.events) == []
    assert normalizer.counts.dropped["non_main_attention_group"] == 2

    isolated = kv_relay.Normalizer()
    isolated.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [410],
                        [1, 2, 3, 1 << 40],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                        ownership="kvcr",
                    ),
                    _store(
                        [411],
                        [1, 2, 3, 1 << 40],
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                        locality="REMOTE",
                    ),
                    _store(
                        [412],
                        [1, 2, 3, 1 << 40],
                        group_idx=3,
                        kv_cache_spec_kind="sliding_window",
                        medium="MARS",
                    ),
                ]
            )
        ),
        0,
    )
    assert isolated.ranks == {}


def test_nameless_non_main_store_neither_records_nor_restores_omitted():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([500], [1, 2, 3, 1 << 40], kv_cache_spec_kind="sliding_window"),
                    _store(
                        [501],
                        [1, 2, 3, 4],
                        parent_block_hash=500,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
            _batch(
                [
                    _store(
                        [510],
                        [1, 2, 3, 1 << 40],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store([510], [1, 2, 3, 4], kv_cache_spec_kind="sliding_window"),
                    _store(
                        [511],
                        [9, 10, 11, 12],
                        parent_block_hash=510,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            ),
        ]
    )
    assert [
        [b.block_hash for b in event.stored.blocks] for batch in batches for event in batch.events
    ] == [[501], [510]]
    assert counts.dropped.get("non_main_attention_group", 0) == 0
    assert counts.dropped["dropped_parent"] == 1


def test_live_parent_on_other_indexed_tier_overrides_omission():
    batches, counts = _normalize(
        [
            _batch(
                [
                    _store([600], [1, 2, 3, 1 << 40], medium="GPU"),
                    _store([600], [1, 2, 3, 4], medium="CPU_PINNED"),
                    _store([601], [5, 6, 7, 8], parent_block_hash=600, medium="GPU"),
                ]
            ),
            _batch(
                [
                    _store([610], [1, 2, 3, 1 << 40], medium="CPU_PINNED"),
                    _store([610], [11, 12, 13, 14], medium="GPU"),
                    _store([611], [15, 16, 17, 18], parent_block_hash=610, medium="CPU_PINNED"),
                ]
            ),
            _batch(
                [
                    _store([620], [1, 2, 3, 1 << 40], medium="GPU"),
                    _store([620], [21, 22, 23, 24], medium="DISK"),
                    _store([621], [25, 26, 27, 28], parent_block_hash=620, medium="GPU"),
                ]
            ),
        ]
    )
    assert [
        [b.block_hash for b in event.stored.blocks] for batch in batches for event in batch.events
    ] == [[600], [601], [610], [611], [620]]
    assert counts.dropped["dropped_parent"] == 1


def test_cpu_offload_placeholder_leaves_omitted_set_empty():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(_batch([_store([700, 701], [], block_size=0, medium="CPU")])),
        0,
    )
    assert list(b0.events) == []
    assert normalizer.counts.dropped["placeholder"] == 1
    state = normalizer.ranks.get(0)
    host_omitted = state.omitted.get(common_pb2.KV_CACHE_TIER_HOST) if state is not None else None
    assert not host_omitted

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([702], [1, 2, 3, 4], parent_block_hash=700, medium="CPU_PINNED")])
        ),
        1,
    )
    assert [e.stored.blocks[0].block_hash for e in b1.events] == [702]
    assert normalizer.counts.dropped.get("dropped_parent", 0) == 0


def test_late_non_main_group_discovery_reconciles_previously_forwarded_copies():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(_batch([_store([840], [1, 2, 3, 4], group_idx=1)])),
        0,
    )
    assert [e.stored.blocks[0].block_hash for e in b0.events] == [840]
    assert 840 in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [841],
                        [1, 2, 3, 1 << 40],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [840],
                        "medium": "GPU",
                        "group_idx": 1,
                    },
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [840],
                        "medium": "GPU",
                        "group_idx": 1,
                    },
                ]
            )
        ),
        1,
    )
    assert [e.WhichOneof("data") for e in b1.events] == ["removed"]
    assert list(b1.events[0].removed.block_hashes) == [840]
    assert 840 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    assert normalizer.counts.dropped["non_main_attention_group"] == 1

    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([845], [5, 6, 7, 8], group_idx=2),
                    _store(
                        [845],
                        [5, 6, 7, 8],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        2,
    )
    assert len(b2.events) == 2
    assert normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE][845][2] == 2

    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [846],
                        [9, 10, 11, 12],
                        group_idx=2,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [845, 999],
                        "medium": "GPU",
                        "group_idx": 2,
                    },
                ]
            )
        ),
        3,
    )
    assert [e.WhichOneof("data") for e in b3.events] == ["removed"]
    assert list(b3.events[0].removed.block_hashes) == [845]
    assert normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE][845][2] == 1

    b4 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [{"type": "BlockRemoved", "block_hashes": [845], "medium": "GPU", "group_idx": 0}]
            )
        ),
        4,
    )
    assert [e.WhichOneof("data") for e in b4.events] == ["removed"]
    assert 845 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]


def test_cross_tier_parent_inherits_cache_salt_and_lora_name():
    batches, _ = _normalize(
        [
            _batch(
                [
                    _store([850], [1, 2, 3, 1 << 40], medium="GPU"),
                    _store(
                        [850],
                        [1, 2, 3, 4],
                        medium="CPU_PINNED",
                        cache_salt="tenant-a",
                        lora_name="adapter-a",
                    ),
                    _store([851], [5, 6, 7, 8], parent_block_hash=850, medium="GPU"),
                ]
            ),
            _batch(
                [
                    _store([852], [11, 12, 13, 14], medium="GPU", cache_salt="tenant-b"),
                    _store([853], [15, 16, 17, 18], parent_block_hash=852, medium="CPU_PINNED"),
                ]
            ),
            _batch(
                [
                    _store([854], [21, 22, 23, 24], medium="DISK", cache_salt="tenant-c"),
                    _store([855], [25, 26, 27, 28], parent_block_hash=854, medium="GPU"),
                ]
            ),
        ]
    )
    gpu_child = batches[0].events[1].stored
    assert gpu_child.cache_salt == "tenant-a"
    assert gpu_child.lora_name == "adapter-a"
    host_child = batches[1].events[1].stored
    assert host_child.cache_salt == "tenant-b"
    disk_child = batches[2].events[1].stored
    assert not disk_child.HasField("cache_salt")


def test_combined_forwarded_and_suppressed_copies_respect_copies_cap():
    cap = kv_relay.COPIES_CAP
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([860], [1, 2, 3, 1 << 40]),
                    _store([861], [5, 6, 7, 8], parent_block_hash=860),
                    *(_store([860, 861], [1, 2, 3, 4, 5, 6, 7, 8]) for _ in range(cap)),
                    *(
                        {"type": "BlockRemoved", "block_hashes": [861], "medium": "GPU"}
                        for _ in range(cap)
                    ),
                ]
            )
        ),
        0,
    )
    removed_861 = [e for e in b0.events if e.WhichOneof("data") == "removed"]
    assert len(removed_861) == cap
    assert 861 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    *(_store([862], [1, 2, 3, 4]) for _ in range(cap)),
                    _store([862], [1, 2, 3, 1 << 40]),
                    *(
                        {"type": "BlockRemoved", "block_hashes": [862], "medium": "GPU"}
                        for _ in range(cap)
                    ),
                ]
            )
        ),
        1,
    )
    assert len([e for e in b1.events if e.WhichOneof("data") == "removed"]) == cap
    assert 862 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    *(_store([863], [1, 2, 3, 4]) for _ in range(cap - 1)),
                    _store([863], [1, 2, 3, 1 << 40]),
                    *(
                        {"type": "BlockRemoved", "block_hashes": [863], "medium": "GPU"}
                        for _ in range(cap)
                    ),
                ]
            )
        ),
        2,
    )
    assert len([e for e in b2.events if e.WhichOneof("data") == "removed"]) == cap - 1
    assert 863 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    assert normalizer.counts.dropped["suppressed_copy"] == 1


def test_malformed_and_unaligned_stores_of_live_hash_reconcile_removal():
    normalizer = kv_relay.Normalizer()
    for seq, (root, extra, child, bad_store) in enumerate(
        [
            (870, 871, 872, _store([870, 871], [1, 2, 3, 1 << 40])),
            (880, 881, 882, _store([880, 881], [1, 2, 3], block_size=4)),
            (890, 891, 892, _store([890, 891], [1, 2, 3, 4], block_size=0)),
        ]
    ):
        b = normalizer.normalize_batch(
            kv_relay.decode_batch(
                _batch(
                    [
                        _store([root], [1, 2, 3, 4]),
                        bad_store,
                        {"type": "BlockRemoved", "block_hashes": [root], "medium": "GPU"},
                        _store([child], [5, 6, 7, 8], parent_block_hash=root),
                    ]
                )
            ),
            seq * 2,
        )
        assert [e.WhichOneof("data") for e in b.events] == ["stored", "stored"]
        assert root in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

        b_evict = normalizer.normalize_batch(
            kv_relay.decode_batch(
                _batch([{"type": "BlockRemoved", "block_hashes": [root], "medium": "GPU"}])
            ),
            seq * 2 + 1,
        )
        assert [e.WhichOneof("data") for e in b_evict.events] == ["removed"]
        assert root not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    assert normalizer.counts.dropped["suppressed_copy"] == 3
    assert normalizer.counts.dropped.get("dropped_parent", 0) == 0


def test_window_only_and_nameless_non_main_events_stay_isolated_from_main():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [900],
                        [1, 2, 3, 4],
                        medium="CPU_PINNED",
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    _store(
                        [901],
                        [1, 2, 3, 1 << 40],
                        medium="GPU",
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                ]
            )
        ),
        0,
    )
    assert list(b0.events) == []

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [900],
                        [1, 2, 3, 1 << 40],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [902],
                        [5, 6, 7, 8],
                        parent_block_hash=900,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [901],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store([901], [], kv_cache_spec_kind="sliding_window"),
                    _store([901], [1, 2, 3, 4], group_idx=1),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [901],
                        "medium": "GPU",
                        "group_idx": 1,
                    },
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [901],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        1,
    )
    assert [e.WhichOneof("data") for e in b1.events] == ["stored", "removed"]
    assert 901 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    assert normalizer.counts.dropped["dropped_parent"] == 1
    assert normalizer.counts.dropped.get("suppressed_copy", 0) == 0


def test_unknown_group_drop_does_not_record_omission_or_swallow_main_removal():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [960],
                        [1, 2, 3, 4],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store([960], [1, 2, 3, 1 << 40], group_idx=1),
                ]
            )
        ),
        0,
    )
    assert [e.WhichOneof("data") for e in b0.events] == ["stored"]

    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [961],
                        [5, 6, 7, 8],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    )
                ]
            )
        ),
        1,
    )
    assert list(b1.events) == []

    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [960],
                        "medium": "GPU",
                        "group_idx": 1,
                    },
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [960],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        2,
    )
    assert [e.WhichOneof("data") for e in b2.events] == ["removed"]
    assert list(b2.events[0].removed.block_hashes) == [960]
    assert 960 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    assert normalizer.counts.dropped.get("suppressed_copy", 0) == 0

    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([975], [1, 2, 3, 1 << 40], group_idx=4),
                    _store([976], [5, 6, 7, 8], parent_block_hash=975, group_idx=4),
                ]
            )
        ),
        3,
    )
    assert [e.WhichOneof("data") for e in b3.events] == ["stored"]
    assert normalizer.counts.dropped.get("dropped_parent", 0) == 0

    b4 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([985], [5, 6, 7, 8], group_idx=5),
                    _store(
                        [985],
                        [5, 6, 7, 8],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [985],
                        [1, 2, 3, 1 << 40],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        4,
    )
    assert [e.WhichOneof("data") for e in b4.events] == ["stored", "stored"]

    b5 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [986],
                        [1, 2, 3, 1 << 40],
                        group_idx=5,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [985],
                        "medium": "GPU",
                        "group_idx": 5,
                    },
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [985],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        5,
    )
    assert [e.WhichOneof("data") for e in b5.events] == ["removed"]
    assert _optional(b5.events[0].removed, "group_idx") == 5
    assert normalizer.counts.dropped["suppressed_copy"] == 1
    assert 985 in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    b6 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [985],
                        "medium": "GPU",
                        "group_idx": 0,
                    }
                ]
            )
        ),
        6,
    )
    assert [e.WhichOneof("data") for e in b6.events] == ["removed"]
    assert 985 not in normalizer.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]


def test_invalid_group_idx_explicit_main_store_tracks_transitive_omission():
    normalizer = kv_relay.Normalizer()
    b0 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [1001],
                        [1, 2, 3, 1 << 40],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        0,
    )
    b1 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [1002],
                        [5, 6, 7, 8],
                        parent_block_hash=1001,
                        group_idx=-1,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [1004],
                        [1, 2, 3, 1 << 40],
                        parent_block_hash=1001,
                        group_idx=-1,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        1,
    )
    b2 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [1003],
                        [9, 10, 11, 12],
                        parent_block_hash=1002,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [1005],
                        [13, 14, 15, 16],
                        parent_block_hash=1004,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        2,
    )
    assert list(b0.events) == []
    assert list(b1.events) == []
    assert list(b2.events) == [], (
        "children of invalid-group explicitly main stores must be dropped as dropped_parent"
    )
    assert normalizer.counts.dropped["malformed"] == 3
    assert normalizer.counts.dropped["dropped_parent"] == 2
    assert kv_relay._INVALID_GROUP_IDX not in normalizer.ranks[0].groups
    assert -1 not in normalizer.ranks[0].groups

    b3 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1002], [5, 6, 7, 8], group_idx=0, kv_cache_spec_kind="full_attention"),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1002],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        3,
    )
    assert [e.WhichOneof("data") for e in b3.events] == ["stored", "removed"]
    assert normalizer.counts.dropped.get("suppressed_copy", 0) == 0

    b4 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1010], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
                    _store([1010], [1, 2, 3, 4], group_idx=-1, kv_cache_spec_kind="full_attention"),
                    _store(
                        [1011],
                        [5, 6, 7, 8],
                        parent_block_hash=1010,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1010],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        4,
    )
    assert [e.WhichOneof("data") for e in b4.events] == ["stored", "stored", "removed"]
    assert normalizer.counts.dropped.get("suppressed_copy", 0) == 0

    b5 = normalizer.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1020], [1, 2, 3, 4], group_idx=-1, kv_cache_spec_kind="sliding_window"),
                    _store([1021], [1, 2, 3, 4], group_idx=-1, kv_cache_spec_kind=None),
                    _store(
                        [1022],
                        [5, 6, 7, 8],
                        parent_block_hash=1020,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [1023],
                        [9, 10, 11, 12],
                        parent_block_hash=1021,
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                ]
            )
        ),
        5,
    )
    assert [e.WhichOneof("data") for e in b5.events] == ["stored", "stored"]
    assert normalizer.counts.dropped["dropped_parent"] == 2


def test_malformed_group_removal_consumes_unambiguous_suppressed_only_copy():
    def run_single(malformed_ev, restore_ev, remove_ev, block_hash):
        norm = kv_relay.Normalizer()
        b0 = norm.normalize_batch(kv_relay.decode_batch(_batch([malformed_ev])), 0)
        b1 = norm.normalize_batch(
            kv_relay.decode_batch(
                _batch(
                    [
                        {
                            "type": "BlockRemoved",
                            "block_hashes": [block_hash],
                            "medium": "GPU",
                            "group_idx": -1,
                        }
                    ]
                )
            ),
            1,
        )
        b2 = norm.normalize_batch(kv_relay.decode_batch(_batch([restore_ev])), 2)
        b3 = norm.normalize_batch(kv_relay.decode_batch(_batch([remove_ev])), 3)
        assert list(b0.events) == []
        assert list(b1.events) == []
        assert [e.WhichOneof("data") for e in b2.events] == ["stored"]
        assert [e.WhichOneof("data") for e in b3.events] == ["removed"], (
            "final valid removal must be forwarded, not swallowed as suppressed_copy"
        )
        assert norm.counts.dropped.get("suppressed_copy", 0) == 0
        assert block_hash not in norm.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    run_single(
        _store([1101], [1, 2, 3, 1 << 40]),
        _store([1101], [1, 2, 3, 4]),
        {"type": "BlockRemoved", "block_hashes": [1101], "medium": "GPU"},
        1101,
    )
    run_single(
        _store([1102], [1, 2, 3, 1 << 40], group_idx=0, kv_cache_spec_kind="full_attention"),
        _store([1102], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
        {"type": "BlockRemoved", "block_hashes": [1102], "medium": "GPU", "group_idx": 0},
        1102,
    )
    known_norm = kv_relay.Normalizer()
    known_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch([_store([1100], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention")])
        ),
        0,
    )
    assert (
        list(
            known_norm.normalize_batch(
                kv_relay.decode_batch(_batch([_store([1103], [1, 2, 3, 1 << 40], group_idx=0)])),
                1,
            ).events
        )
        == []
    )
    assert (
        list(
            known_norm.normalize_batch(
                kv_relay.decode_batch(
                    _batch(
                        [
                            {
                                "type": "BlockRemoved",
                                "block_hashes": [1103],
                                "medium": "GPU",
                                "group_idx": -1,
                            }
                        ]
                    )
                ),
                2,
            ).events
        )
        == []
    )
    assert [
        e.WhichOneof("data")
        for e in known_norm.normalize_batch(
            kv_relay.decode_batch(_batch([_store([1103], [1, 2, 3, 4], group_idx=0)])),
            3,
        ).events
    ] == ["stored"]
    assert [
        e.WhichOneof("data")
        for e in known_norm.normalize_batch(
            kv_relay.decode_batch(
                _batch(
                    [
                        {
                            "type": "BlockRemoved",
                            "block_hashes": [1103],
                            "medium": "GPU",
                            "group_idx": 0,
                        }
                    ]
                )
            ),
            4,
        ).events
    ] == ["removed"]
    assert known_norm.counts.dropped.get("suppressed_copy", 0) == 0
    assert 1103 not in known_norm.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]

    live_norm = kv_relay.Normalizer()
    b_live = live_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1110], [1, 2, 3, 4]),
                    _store([1110], [1, 2, 3, 1 << 40]),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1110],
                        "medium": "GPU",
                        "group_idx": -1,
                    },
                    {"type": "BlockRemoved", "block_hashes": [1110], "medium": "GPU"},
                ]
            )
        ),
        0,
    )
    assert [e.WhichOneof("data") for e in b_live.events] == ["stored"]
    assert live_norm.counts.dropped["suppressed_copy"] == 1
    assert 1110 in live_norm.ranks[0].tiers[common_pb2.KV_CACHE_TIER_DEVICE]
    b_live_evict = live_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch([{"type": "BlockRemoved", "block_hashes": [1110], "medium": "GPU"}])
        ),
        1,
    )
    assert [e.WhichOneof("data") for e in b_live_evict.events] == ["removed"]

    hybrid_norm = kv_relay.Normalizer()
    hybrid_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store(
                        [1120],
                        [1, 2, 3, 1 << 40],
                        group_idx=0,
                        kv_cache_spec_kind="full_attention",
                    ),
                    _store(
                        [1121],
                        [5, 6, 7, 8],
                        group_idx=1,
                        kv_cache_spec_kind="sliding_window",
                    ),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1120],
                        "medium": "GPU",
                        "group_idx": -1,
                    },
                ]
            )
        ),
        0,
    )
    b_hyb = hybrid_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1120], [1, 2, 3, 4], group_idx=0, kv_cache_spec_kind="full_attention"),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1120],
                        "medium": "GPU",
                        "group_idx": 0,
                    },
                ]
            )
        ),
        1,
    )
    assert [e.WhichOneof("data") for e in b_hyb.events] == ["stored"]
    assert hybrid_norm.counts.dropped["suppressed_copy"] == 1
    b_hyb_evict = hybrid_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [{"type": "BlockRemoved", "block_hashes": [1120], "medium": "GPU", "group_idx": 0}]
            )
        ),
        2,
    )
    assert [e.WhichOneof("data") for e in b_hyb_evict.events] == ["removed"]

    child_norm = kv_relay.Normalizer()
    b_child = child_norm.normalize_batch(
        kv_relay.decode_batch(
            _batch(
                [
                    _store([1130], [1, 2, 3, 1 << 40]),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [1130],
                        "medium": "GPU",
                        "group_idx": -1,
                    },
                    _store([1131], [5, 6, 7, 8], parent_block_hash=1130),
                ]
            )
        ),
        0,
    )
    assert list(b_child.events) == []
    assert child_norm.counts.dropped["dropped_parent"] == 1
