"""The engines' KV-cache events relayed into the gateway's ``KvEventBatch`` stream.

One relay per ``SubscribeKvEvents`` call: a SUB socket per data-parallel rank
(vLLM and SGLang publish one stream per rank on ``base_port + rank``, each
with its own sequence counter), each rank's sequence followed with gap replay
through the publisher's ROUTER, and every event normalized by the rules the
Rust relay applies (``crates/engine_servicer/src/kv_wire.rs``; the relay tests
on both sides build the same engine wire shapes in code and expect the same
output of them).

What the gateway sees is one stream carrying every rank's batches under
that rank's own sequence numbers, the rank on every batch: the gateway keeps
one admission cursor per rank, so a numbering shared across the ranks would
read as a gap on every rank whenever they interleave. Recovery is the
relay's: a gap on a rank is filled from that rank's replay endpoint before
anything later is forwarded; a replay that cannot be verified (history
truncated, timeout, malformed) and a publisher restart (its counter starts
over) end the stream with ``DATA_LOSS``, which the gateway answers by
clearing the worker and resubscribing from zero. A non-zero
``start_sequence_number`` is refused with ``OUT_OF_RANGE``: nothing is kept
between calls to resume from. A zero cursor is live only: there is no
history and no state snapshot to serve (the Rust relay in
``crates/engine_servicer`` keeps both for the servicer's lifetime and serves a
``KvSnapshotChunk`` snapshot once its history window has rolled).

Decoding is lenient, as the engines evolve their events by adding optional
keys: batches are ``[ts, events, rank]``, events are tagged maps (``type``) or
the legacy tag-first arrays, unknown keys are ignored, missing or unreadable
fields cost that event and not the batch, and ``token_ids`` cells may be an
int or a ``[token, next_token]`` bigram (Eagle-family speculative decoding),
folded to their tokens. A payload that does not decode at all is relayed as
an empty batch under its sequence, as the Rust relay relays it, so the
gateway sees no gap for it.

Hash identity: an integer hash is used as is (vLLM sends the low 64 bits of
the digest unsigned, SGLang the high 64 bits signed; both are 64-bit patterns
the proto carries as ``int64``); a raw digest folds to its last eight bytes
big-endian, the integer vLLM would have sent for it.

Stores and removals are forwarded one for one. vLLM keeps up to two physical
copies of one hash and removes them one at a time; every copy's store and
every removal go through, and the gateway counts copies per worker and tier.
The relay's own record of a hash (the namespace a child inherits, the digest
the hash check chains on) counts the copies too, capped as the gateway caps
them, and goes with the last removal. Of a hybrid model's KV-cache
groups only the main-attention ones are forwarded; this relay drops every
sliding-window and state-space group's events (the Rust relay additionally
forwards a rank that publishes sliding-window groups only, with the hashes
aligned to the tail of the tokens).

``SMG_KV_EVENT_HASH_CHECK=sglang|vllm-sha256-cbor`` (or ``relay(...,
hash_check=...)``) turns on engine-hash verification: every store whose
parent is known is rehashed the worker's way (SGLang's per-page SHA-256
chain; vLLM's ``sha256_cbor`` with the default seed) and mismatches are
counted, never dropped, so a worker with a different algorithm, seed or page
size shows up as a counter. The algorithms and their test vectors mirror
``crates/engine_servicer/src/engine_hash.rs`` and the crate's ``tests/unit/engine_hash/tests.rs``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import grpc
import msgspec
from smg_grpc_proto.generated import common_pb2

from smg_grpc_servicer.load_record import (
    HEARTBEAT_BACKOFF,
    HEARTBEAT_INTERVAL,
    LOAD_TICK,
    LoadRecorder,
    LoadSource,
    poll_timeout_for,
)

if TYPE_CHECKING:
    import zmq
    import zmq.asyncio

# ``zmq`` is imported where the relay opens sockets (``replay_frames`` and
# ``relay``), not here: the rank discovery and normalization half of this
# module serves engines whose servicers carry no ``pyzmq`` (the vLLM
# servicer's unit tests import it on a bare interpreter).

logger = logging.getLogger(__name__)

__all__ = [
    "HASH_CHECKS",
    "HASH_CHECK_ENV",
    "Counts",
    "Engine",
    "Normalizer",
    "RankSource",
    "RelayFailure",
    "WireBatch",
    "WireEvent",
    "decode_batch",
    "endpoint_for_rank",
    "fold_hash",
    "rank_sources",
    "relay",
    "replay_frames",
    "sglang_chain",
    "sglang_event_int",
    "sglang_page",
    "sglang_salt_seed",
    "vllm_block",
    "vllm_chain",
    "vllm_event_int",
    "vllm_none_hash",
]

_U64_MASK = 0xFFFF_FFFF_FFFF_FFFF
_I64_SIGN = 0x8000_0000_0000_0000
_INVALID_GROUP_IDX = 2**32 - 1
_END_SEQ = _U64_MASK.to_bytes(8, "big")  # (-1) signed and 2**64-1 unsigned are the same bytes

MAIN_ATTENTION_KINDS = ("full_attention", "mla_attention", "sink_full_attention")
# The most physical copies of one block counted per record: the gateway's cap.
COPIES_CAP = 8
# Per-rank, per-tier cap on omitted dropped block hashes tracked for descendant dropping.
OMITTED_BLOCKS_CAP = 65_536
KINDLESS_GROUPS_CAP = COPIES_CAP * 2
NAMELESS_PARENT_CAP = 256
_RESIDENCY_AGENT = "kvcr"

_TIER_BY_MEDIUM = {
    "GPU": common_pb2.KV_CACHE_TIER_DEVICE,
    "DEVICE": common_pb2.KV_CACHE_TIER_DEVICE,
    "CPU": common_pb2.KV_CACHE_TIER_HOST,
    "CPU_PINNED": common_pb2.KV_CACHE_TIER_HOST,
    "CPU_TIER1": common_pb2.KV_CACHE_TIER_HOST,
    "CPU_TIER2": common_pb2.KV_CACHE_TIER_DISK,
    "DISK": common_pb2.KV_CACHE_TIER_DISK,
    "NVME": common_pb2.KV_CACHE_TIER_DISK,
    "STORAGE": common_pb2.KV_CACHE_TIER_DISK,
    "EXTERNAL": common_pb2.KV_CACHE_TIER_EXTERNAL,
    "NETWORK": common_pb2.KV_CACHE_TIER_EXTERNAL,
    "REMOTE": common_pb2.KV_CACHE_TIER_EXTERNAL,
    "SHARED": common_pb2.KV_CACHE_TIER_EXTERNAL,
}
_CACHE_LEVEL = {
    common_pb2.KV_CACHE_TIER_DEVICE: None,
    common_pb2.KV_CACHE_TIER_HOST: 1,
    common_pb2.KV_CACHE_TIER_DISK: 2,
    common_pb2.KV_CACHE_TIER_EXTERNAL: 3,
}
_INDEXED_TIERS = (common_pb2.KV_CACHE_TIER_DEVICE, common_pb2.KV_CACHE_TIER_HOST)


class Engine(Enum):
    """Which publisher is on the other end; only the replay reply framing differs."""

    VLLM = "vllm"
    SGLANG = "sglang"
    TOKENSPEED = "tokenspeed"


# ---------------------------------------------------------------------------
# Wire decoding
# ---------------------------------------------------------------------------


def fold_hash(value: object) -> int | None:
    """An engine block hash as the proto's signed 64-bit identity; ``None`` if unreadable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        masked = value & _U64_MASK
    elif isinstance(value, (bytes, bytearray)):
        masked = int.from_bytes(bytes(value)[-8:], "big")
    else:
        return None
    return masked - (1 << 64) if masked >= _I64_SIGN else masked


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _unsigned32(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**32
        else None
    )


def _parse_group_idx(value: object) -> int | None:
    if value is None:
        return None
    parsed = _unsigned32(value)
    return _INVALID_GROUP_IDX if parsed is None else parsed


def _is_valid_group_idx(value: object) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool) and 0 <= value < _INVALID_GROUP_IDX
    )


def _signed(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and -(2**63) <= value < 2**63
        else None
    )


def _hashes(value: object) -> list[int] | None:
    if not isinstance(value, (list, tuple)):
        return None
    folded = [fold_hash(item) for item in value]
    return None if any(item is None for item in folded) else folded  # type: ignore[return-value]


def _tokens(value: object) -> tuple[list[int], list[int] | None] | None:
    """Token ids as plain ints, or bigram ``[token, next]`` cells folded to their
    tokens; the second item is both words of every bigram (for the engine-hash
    check), ``None`` for plain ids."""
    if not isinstance(value, (list, tuple)):
        return None
    ids: list[int] = []
    words: list[int] = []
    pairs = 0
    for cell in value:
        if isinstance(cell, int) and not isinstance(cell, bool):
            if not 0 <= cell < 2**32:
                return None
            ids.append(cell)
        elif (
            isinstance(cell, (list, tuple))
            and len(cell) == 2
            and all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < 2**32 for t in cell)
        ):
            ids.append(cell[0])
            words.extend(cell)
            pairs += 1
        else:
            return None
    if pairs and pairs != len(value):
        return None
    return ids, (words if pairs else None)


def _extra_key(value: object) -> tuple | None:
    """One item of vLLM's untagged per-block extra keys; ``None`` for shapes not modeled."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return ("text", value)
    if isinstance(value, int):
        return ("number", value) if -(2**63) <= value < 2**63 else None
    if isinstance(value, (bytes, bytearray)):
        return ("blob", bytes(value))
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
        and -(2**63) <= value[1] < 2**63
    ):
        return ("multimodal", value[0], value[1])
    return None


def _extra_keys(value: object) -> list[list[tuple] | None] | None:
    if not isinstance(value, (list, tuple)):
        return None
    per_block: list[list[tuple] | None] = []
    for keys in value:
        if isinstance(keys, (list, tuple)):
            per_block.append([_extra_key(item) or ("opaque",) for item in keys])
        else:
            per_block.append(None)
    return per_block


_TAIL_KEYS = (
    "medium",
    "group_idx",
    "kv_cache_spec_kind",
    "kv_cache_spec_sliding_window",
    "locality",
    "ownership",
    "session_id",
)

# The legacy array layout, slots in the order vLLM's msgspec structs declare
# their fields; trailing defaults are omitted on the wire.
_STORED_SLOTS = (
    "block_hashes",
    "parent_block_hash",
    "token_ids",
    "block_size",
    "lora_id",
    "medium",
    "lora_name",
    "extra_keys",
    "group_idx",
    "kv_cache_spec_kind",
    "kv_cache_spec_sliding_window",
    "locality",
    "ownership",
    "session_id",
)
_REMOVED_SLOTS = ("block_hashes", "medium", "group_idx", "locality", "ownership")


@dataclass
class WireEvent:
    """One decoded event. ``kind`` is the engine's tag, ``"unknown"`` for a tag
    the relay does not convert, or ``"malformed"`` (``missing`` names the field
    that was absent or unreadable)."""

    kind: str
    missing: str | None = None
    block_hashes: list[int] = field(default_factory=list)
    parent_block_hash: int | None = None
    token_ids: list[int] = field(default_factory=list)
    bigrams: bool = False
    bigram_words: list[int] | None = None
    block_size: int = 0
    lora_id: int | None = None
    lora_name: str | None = None
    cache_salt: str | None = None
    extra_keys: list[list[tuple] | None] | None = None
    medium: str | None = None
    group_idx: int | None = None
    kv_cache_spec_kind: str | None = None
    kv_cache_spec_sliding_window: int | None = None
    locality: str | None = None
    ownership: str | None = None
    session_id: str | None = None


@dataclass
class WireBatch:
    ts: float
    events: list[WireEvent]
    dp_rank: int | None


def _event_from_fields(kind: str, raw: dict[str, Any]) -> WireEvent:
    tail = {key: raw.get(key) for key in _TAIL_KEYS}
    tail_parsed = {
        "medium": _text(tail["medium"]),
        "group_idx": _parse_group_idx(tail["group_idx"]),
        "kv_cache_spec_kind": _text(tail["kv_cache_spec_kind"]),
        "kv_cache_spec_sliding_window": _unsigned32(tail["kv_cache_spec_sliding_window"]),
        "locality": _text(tail["locality"]),
        "ownership": _text(tail["ownership"]),
        "session_id": _text(tail["session_id"]),
    }
    if kind == "BlockStored":
        hashes = _hashes(raw.get("block_hashes"))
        if hashes is None:
            return WireEvent("malformed", "block_hashes", **tail_parsed)
        tokens = _tokens(raw.get("token_ids"))
        if tokens is None:
            return WireEvent("malformed", "token_ids", block_hashes=hashes, **tail_parsed)
        block_size = _signed(raw.get("block_size"))
        if block_size is None:
            return WireEvent("malformed", "block_size", block_hashes=hashes, **tail_parsed)
        raw_parent = raw.get("parent_block_hash")
        parent = fold_hash(raw_parent)
        if raw_parent is not None and parent is None:
            return WireEvent("malformed", "parent_block_hash", block_hashes=hashes, **tail_parsed)
        return WireEvent(
            kind,
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=tokens[0],
            bigrams=tokens[1] is not None,
            bigram_words=tokens[1],
            block_size=block_size,
            lora_id=_signed(raw.get("lora_id")),
            lora_name=_text(raw.get("lora_name")),
            cache_salt=_text(raw.get("cache_salt")),
            extra_keys=_extra_keys(raw.get("extra_keys")),
            **tail_parsed,
        )
    if kind == "BlockRemoved":
        hashes = _hashes(raw.get("block_hashes"))
        if hashes is None:
            return WireEvent("malformed", "block_hashes", ownership=tail_parsed["ownership"])
        return WireEvent(kind, block_hashes=hashes, **tail_parsed)
    if kind == "AllBlocksCleared":
        return WireEvent(kind, ownership=tail_parsed["ownership"])
    return WireEvent("unknown")


def parse_event(raw: object) -> WireEvent:
    """A tagged map or a tag-first array as a :class:`WireEvent`."""
    if isinstance(raw, dict):
        kind = raw.get("type")
        if not isinstance(kind, str):
            return WireEvent("malformed", "type")
        return _event_from_fields(kind, raw)
    if isinstance(raw, (list, tuple)):
        if not raw or not isinstance(raw[0], str):
            return WireEvent("malformed", "type")
        kind, slots = raw[0], raw[1:]
        names = {
            "BlockStored": _STORED_SLOTS,
            "BlockRemoved": _REMOVED_SLOTS,
            "AllBlocksCleared": (),
        }.get(kind)
        if names is None:
            return WireEvent("unknown")
        return _event_from_fields(kind, dict(zip(names, slots)))
    return WireEvent("malformed", "event")


_decoder = msgspec.msgpack.Decoder()


def decode_batch(payload: bytes) -> WireBatch:
    """A publisher payload, ``[ts, events, rank]``, leniently decoded.

    Raises ``ValueError`` when the envelope itself is not a batch; a bad event
    inside a good envelope becomes a ``malformed`` event instead.
    """
    raw = _decoder.decode(payload)
    if not isinstance(raw, (list, tuple)) or len(raw) < 2 or not isinstance(raw[1], (list, tuple)):
        raise ValueError("KV event batch is not [ts, events, rank]")
    ts = raw[0] if isinstance(raw[0], (int, float)) and not isinstance(raw[0], bool) else 0.0
    rank = raw[2] if len(raw) > 2 else None
    rank = rank if isinstance(rank, int) and not isinstance(rank, bool) else None
    return WireBatch(ts=float(ts), events=[parse_event(item) for item in raw[1]], dp_rank=rank)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


@dataclass
class Counts:
    """What one stream has forwarded and dropped, by ``DropReason::as_str`` name."""

    forwarded_stored: int = 0
    forwarded_removed: int = 0
    forwarded_cleared: int = 0
    duplicate_stores: int = 0
    bigram_stores: int = 0
    hash_checked: int = 0
    hash_mismatch: int = 0
    hash_unverifiable: int = 0
    dropped: dict[str, int] = field(default_factory=dict)


def tier_of(medium: str | None) -> int | None:
    """The tier a medium names: the device when absent, ``None`` when unknown."""
    if medium is None:
        return common_pb2.KV_CACHE_TIER_DEVICE
    return _TIER_BY_MEDIUM.get(medium.upper())


def _locality_of(locality: str | None) -> int | None:
    if locality is None or locality.upper() == "LOCAL":
        return common_pb2.KV_CACHE_LOCALITY_LOCAL
    return None


def _is_residency_agent(ownership: str | None) -> bool:
    return ownership is not None and ownership.lower() == _RESIDENCY_AGENT


def _salts_from_extra_keys(extra_keys, lora_name: str | None) -> tuple[str | None, str | None]:
    """vLLM's cache salt and next distinct text candidate from block 0, skipping ``lora_name``."""
    if not extra_keys or not extra_keys[0]:
        return None, None
    first: str | None = None
    for key in extra_keys[0]:
        if key[0] == "text" and key[1] and key[1] != lora_name:
            if first is None:
                first = key[1]
            elif key[1] != first:
                return first, key[1]
    return first, None


def _extra_key_proto(key: tuple) -> common_pb2.KvBlockExtraKey | None:
    if key[0] == "text":
        return common_pb2.KvBlockExtraKey(text=key[1])
    if key[0] == "number":
        return common_pb2.KvBlockExtraKey(number=key[1])
    if key[0] == "blob":
        return common_pb2.KvBlockExtraKey(blob=key[1])
    if key[0] == "multimodal":
        return common_pb2.KvBlockExtraKey(
            multimodal=common_pb2.KvMultimodalKey(identifier=key[1], offset=key[2])
        )
    return None


class _OmittedBlocks:
    """Bounded LRU set of block hashes whose ``BlockStored`` event was dropped."""

    __slots__ = ("_entries", "_cap")

    def __init__(self, cap: int = OMITTED_BLOCKS_CAP) -> None:
        self._entries: OrderedDict[int, tuple[bool, int]] = OrderedDict()
        self._cap = cap

    def __len__(self) -> int:
        return len(self._entries)

    def insert(
        self,
        block_hash: int,
        *,
        mark_omitted: bool = True,
        add_suppressed: bool | int = False,
        max_suppressed: int = COPIES_CAP,
    ) -> None:
        if self._cap == 0:
            return
        add = int(add_suppressed)
        entry = self._entries.get(block_hash)
        if entry is not None:
            omitted, suppressed = entry
            suppressed = min(suppressed + add, max_suppressed)
            omitted = omitted or mark_omitted
            if not omitted and suppressed == 0:
                del self._entries[block_hash]
                return
            self._entries[block_hash] = (omitted, suppressed)
            self._entries.move_to_end(block_hash)
            return
        suppressed = min(add, max_suppressed)
        if not mark_omitted and suppressed == 0:
            return
        if len(self._entries) >= self._cap:
            self._entries.popitem(last=False)
        self._entries[block_hash] = (mark_omitted, suppressed)

    def contains_and_touch(self, block_hash: int) -> bool:
        entry = self._entries.get(block_hash)
        if entry is None or not entry[0]:
            return False
        self._entries.move_to_end(block_hash)
        return True

    def remove(self, block_hash: int, *, max_suppressed: int = COPIES_CAP) -> None:
        entry = self._entries.get(block_hash)
        if entry is None:
            return
        suppressed = min(entry[1], max_suppressed)
        if suppressed == 0:
            del self._entries[block_hash]
        else:
            self._entries[block_hash] = (False, suppressed)

    def cap_suppressed(self, block_hash: int, *, max_suppressed: int) -> None:
        entry = self._entries.get(block_hash)
        if entry is None:
            return
        suppressed = min(entry[1], max_suppressed)
        if not entry[0] and suppressed == 0:
            del self._entries[block_hash]
        else:
            self._entries[block_hash] = (entry[0], suppressed)

    def has_suppressed(self, block_hash: int) -> bool:
        entry = self._entries.get(block_hash)
        return entry is not None and entry[1] > 0

    def take_suppressed(self, block_hash: int) -> bool:
        entry = self._entries.get(block_hash)
        if entry is None or entry[1] == 0:
            return False
        omitted, suppressed = entry[0], entry[1] - 1
        if not omitted and suppressed == 0:
            del self._entries[block_hash]
        else:
            self._entries[block_hash] = (omitted, suppressed)
        return True


class _RankState:
    __slots__ = (
        "tiers",
        "groups",
        "omitted",
        "unknown_group_omitted",
        "kindless_copies",
        "nameless_namespaces",
        "nameless_digests",
    )

    def __init__(self) -> None:
        # tier -> engine hash -> ((lora_name, cache_salt, salt_inferred, alt_salt),
        # recomputed digest or None, physical copies stored and not yet
        # removed). `salt_inferred` marks a salt read from extra keys without
        # `lora_name` (vLLM's first text key is the adapter name), so a later
        # matching LoRA name falls back to `alt_salt`. A record lives until its
        # last copy is removed, so a child stored after one copy went still
        # finds its parent's namespace and digest.
        self.tiers: dict[
            int,
            dict[int, tuple[tuple[str | None, str | None, bool, str | None], bytes | None, int]],
        ] = {}
        # cache group -> whether it is a main-attention group
        self.groups: dict[int, bool] = {}
        # tier -> bounded LRU set of deliberately dropped block hashes
        self.omitted: dict[int, _OmittedBlocks] = {}
        # (group_idx, tier) -> provisional omissions recorded before group kind was learned
        self.unknown_group_omitted: dict[tuple[int, int], _OmittedBlocks] = {}
        # (tier, hash) -> [[prefix_budget, sealed, {group: [kindless, explicit]}], ...]
        self.kindless_copies: dict[tuple[int, int], list[list]] = {}
        # tier -> hash -> (lora_name, cache_salt, salt_inferred, alt_salt) / digest (independent FIFO caps)
        self.nameless_namespaces: dict[
            int, dict[int, tuple[str | None, str | None, bool, str | None]]
        ] = {}
        self.nameless_digests: dict[int, dict[int, bytes]] = {}

    def has_live_indexed_copy(self, block_hash: int) -> bool:
        return any(
            (live := self.tiers.get(t)) is not None and block_hash in live for t in _INDEXED_TIERS
        )

    def has_kindless_group(self, tier: int, group: int, block_hash: int) -> bool:
        eras = self.kindless_copies.get((tier, block_hash))
        if not eras:
            return False
        return any((counts := era[2].get(group)) is not None and counts[0] > 0 for era in eras)

    def parent_namespace(
        self, tier: int, parent_hash: int
    ) -> tuple[str | None, str | None, bool, str | None] | None:
        same = self.tiers.get(tier)
        if same is not None and (record := same.get(parent_hash)) is not None:
            return record[0]
        if tier in _INDEXED_TIERS:
            other = (
                common_pb2.KV_CACHE_TIER_HOST
                if tier == common_pb2.KV_CACHE_TIER_DEVICE
                else common_pb2.KV_CACHE_TIER_DEVICE
            )
            other_tier = self.tiers.get(other)
            if other_tier is not None and (record := other_tier.get(parent_hash)) is not None:
                return record[0]
        nameless = self.nameless_namespaces.get(tier)
        return nameless.get(parent_hash) if nameless is not None else None

    def migrate_unknown_omitted(self, group: int, cap: int) -> None:
        if not self.unknown_group_omitted:
            return
        for key in [k for k in self.unknown_group_omitted if k[0] == group]:
            unk_omitted = self.unknown_group_omitted.pop(key)
            live = self.tiers.get(key[1])
            dst = self.omitted.get(key[1])
            for block_hash, (is_omitted, sup) in unk_omitted._entries.items():
                record = live.get(block_hash) if live is not None else None
                live_copies = record[2] if record is not None else 0
                max_suppressed = max(0, COPIES_CAP - live_copies)
                mark_omitted = is_omitted and live_copies == 0
                if not mark_omitted and (sup == 0 or max_suppressed == 0):
                    continue
                if dst is None:
                    dst = self.omitted[key[1]] = _OmittedBlocks(cap)
                dst.insert(
                    block_hash,
                    mark_omitted=mark_omitted,
                    add_suppressed=sup,
                    max_suppressed=max_suppressed,
                )

    def discard_unknown_omitted(self, group: int) -> None:
        if not self.unknown_group_omitted:
            return
        for key in [k for k in self.unknown_group_omitted if k[0] == group]:
            del self.unknown_group_omitted[key]

    def set_nameless_namespace(
        self,
        tier: int,
        block_hash: int,
        namespace: tuple[str | None, str | None] | None,
        salt_inferred: bool = False,
        alt_salt: str | None = None,
        preserve_existing: bool = False,
    ) -> None:
        tier_map = self.nameless_namespaces.get(tier)
        entry: tuple[str | None, str | None, bool, str | None] | None = (
            None
            if namespace is None
            else (namespace[0], namespace[1], salt_inferred, alt_salt if salt_inferred else None)
        )
        if tier_map is not None:
            existing = tier_map.get(block_hash)
            if existing is not None:
                if preserve_existing:
                    if entry is None:
                        return
                    lora = entry[0] if entry[0] is not None else existing[0]
                    if entry[2] and entry[1] is not None and entry[1] == lora:
                        ns_salt, ns_inferred, ns_alt = entry[3], False, None
                    else:
                        ns_inferred = entry[2] and lora is None
                        ns_salt = entry[1]
                        ns_alt = entry[3] if ns_inferred else None
                    if entry[2] and not existing[2] and existing[1] is not None:
                        salt, inferred, alt = existing[1], False, None
                    elif ns_salt is not None:
                        if ns_inferred and existing[2] and existing[1] == ns_salt:
                            salt, inferred, alt = ns_salt, True, ns_alt or existing[3]
                        else:
                            salt, inferred, alt = ns_salt, ns_inferred, ns_alt
                    elif existing[2] and existing[1] is not None and existing[1] == lora:
                        salt, inferred, alt = existing[3], False, None
                    else:
                        inferred = existing[2] and lora is None and existing[1] is not None
                        salt = existing[1]
                        alt = existing[3] if inferred else None
                    entry = (lora, salt, inferred, alt)
                elif entry is not None and entry[2] and not existing[2] and existing[1] == entry[1]:
                    entry = (entry[0], entry[1], False, None)
        if entry is None:
            if tier_map is not None:
                tier_map.pop(block_hash, None)
            return
        if tier_map is None:
            tier_map = self.nameless_namespaces.setdefault(tier, {})
        tier_map[block_hash] = entry
        if len(tier_map) > NAMELESS_PARENT_CAP:
            del tier_map[next(iter(tier_map))]

    def set_nameless_digest(self, tier: int, block_hash: int, digest: bytes) -> None:
        tier_map = self.nameless_digests.setdefault(tier, {})
        tier_map[block_hash] = digest
        if len(tier_map) > NAMELESS_PARENT_CAP:
            del tier_map[next(iter(tier_map))]

    @staticmethod
    def _normalize_eras(eras: list[list]) -> list[list]:
        eras = [era for era in eras if era[0] > 0 and era[2]]
        i = 0
        while i < len(eras):
            budget = eras[i][0]
            for counts in eras[i][2].values():
                counts[0] = min(counts[0], budget)
                counts[1] = min(counts[1], budget)
            if i + 1 < len(eras) and eras[i][0] == eras[i + 1][0]:
                nxt = eras.pop(i + 1)
                cur = eras[i]
                cur[1] = cur[1] or nxt[1]
                for group, counts in nxt[2].items():
                    if group in cur[2]:
                        cur[2][group][0] = min(cur[2][group][0] + counts[0], budget)
                        cur[2][group][1] = min(cur[2][group][1] + counts[1], budget)
                    else:
                        cur[2][group] = [min(counts[0], budget), min(counts[1], budget)]
                continue
            i += 1
        return eras

    @staticmethod
    def _has_any_kindless(eras: list[list]) -> bool:
        return any(counts[0] > 0 for era in eras for counts in era[2].values())

    def add_copy(
        self, tier: int, group: int, block_hash: int, max_copies: int, explicit: bool
    ) -> None:
        key = (tier, block_hash)
        if max_copies <= 0 or (explicit and key not in self.kindless_copies):
            return
        eras = self.kindless_copies.setdefault(key, [])
        prev = eras[-1][0] if eras else 0
        next_budget = min(prev + 1, max_copies)
        if not eras or (eras[-1][1] and next_budget > prev):
            eras.append([next_budget, False, {}])
        else:
            eras[-1][0] = next_budget
        last = eras[-1]
        cap = last[0]
        added = group not in last[2]
        if added:
            last[2][group] = [0, 1] if explicit else [1, 0]
        else:
            slot = 1 if explicit else 0
            last[2][group][slot] = min(last[2][group][slot] + 1, cap)
        if added:
            total = sum(len(era[2]) for era in eras)
            while total > KINDLESS_GROUPS_CAP:
                oldest = eras[0][2]
                del oldest[next(iter(oldest))]
                total -= 1
                if not oldest:
                    eras.pop(0)
            if not self._has_any_kindless(eras):
                self.kindless_copies.pop(key, None)

    def take_kindless(self, tier: int, group: int, block_hash: int) -> bool:
        return self._take_copy(tier, group, block_hash, allow_explicit=False)

    def take_main(self, tier: int, group: int, block_hash: int) -> bool:
        return self._take_copy(tier, group, block_hash, allow_explicit=True)

    def _take_copy(self, tier: int, group: int, block_hash: int, allow_explicit: bool) -> bool:
        key = (tier, block_hash)
        eras = self.kindless_copies.get(key)
        if not eras:
            return False
        hit = None
        for idx in range(len(eras) - 1, -1, -1):
            counts = eras[idx][2].get(group)
            if counts is None:
                continue
            if allow_explicit and counts[1] > 0:
                hit = (idx, 1)
                break
            if counts[0] > 0:
                hit = (idx, 0)
                break
        if hit is None:
            return False
        idx, slot = hit
        counts = eras[idx][2][group]
        counts[slot] -= 1
        if counts[0] == 0 and counts[1] == 0:
            del eras[idx][2][group]
        for era in eras[idx:]:
            era[0] = max(0, era[0] - 1)
        eras = self._normalize_eras(eras)
        if not self._has_any_kindless(eras):
            self.kindless_copies.pop(key, None)
        else:
            self.kindless_copies[key] = eras
        return True

    def cap_kindless(self, tier: int, block_hash: int, remaining: int) -> None:
        key = (tier, block_hash)
        eras = self.kindless_copies.get(key)
        if not eras:
            return
        if remaining <= 0:
            self.kindless_copies.pop(key, None)
            return
        lowered = False
        for era in eras:
            if era[0] > remaining:
                era[0] = remaining
                era[1] = True
                lowered = True
        if lowered:
            eras = self._normalize_eras(eras)
            if not self._has_any_kindless(eras):
                self.kindless_copies.pop(key, None)
            else:
                self.kindless_copies[key] = eras


class Normalizer:
    """Per-stream normalization: the drop rules, the namespace inheritance and
    the counters, as ``kv_wire::Normalizer`` keeps them. ``hash_check`` names
    the engine hash to recompute per store (one of :data:`HASH_CHECKS`), or
    ``None`` for no verification; an unknown name is logged and ignored."""

    def __init__(
        self, hash_check: str | None = None, *, omitted_cap: int = OMITTED_BLOCKS_CAP
    ) -> None:
        self.ranks: dict[int, _RankState] = {}
        self.counts = Counts()
        self._event_id = 0
        self.hash_check = _hash_check_name(hash_check)
        self._omitted_cap = max(0, omitted_cap)

    def _drop(self, reason: str, event_id: int) -> None:
        count = self.counts.dropped.get(reason, 0) + 1
        self.counts.dropped[reason] = count
        if count <= 3:
            logger.debug("KV event %d not forwarded: %s", event_id, reason)

    def _record_omitted(
        self,
        rank: int,
        tier: int,
        hashes: list[int],
        *,
        group_idx: int | None = None,
        kv_cache_spec_kind: str | None = None,
        suppressed: bool = False,
    ) -> None:
        if not hashes or self._omitted_cap == 0:
            return
        if (
            group_idx is None
            and kv_cache_spec_kind is not None
            and kv_cache_spec_kind not in MAIN_ATTENTION_KINDS
        ):
            return
        state = self.ranks.setdefault(rank, _RankState())
        live = state.tiers.get(tier)
        if group_idx is not None and group_idx not in state.groups:
            key = (group_idx, tier)
            unk_omitted = state.unknown_group_omitted.get(key)
            for block_hash in hashes:
                record = live.get(block_hash) if live is not None else None
                tiers_live = record[2] if record is not None else 0
                group_live = state.has_kindless_group(tier, group_idx, block_hash)
                max_suppressed = max(0, COPIES_CAP - tiers_live)
                mark_omitted = not group_live
                if not mark_omitted and (not suppressed or max_suppressed == 0):
                    continue
                if unk_omitted is None:
                    unk_omitted = state.unknown_group_omitted[key] = _OmittedBlocks(
                        self._omitted_cap
                    )
                unk_omitted.insert(
                    block_hash,
                    mark_omitted=mark_omitted,
                    add_suppressed=suppressed,
                    max_suppressed=max_suppressed,
                )
            return
        omitted = state.omitted.get(tier)
        for block_hash in hashes:
            record = live.get(block_hash) if live is not None else None
            live_copies = record[2] if record is not None else 0
            max_suppressed = max(0, COPIES_CAP - live_copies)
            if live_copies > 0 and (not suppressed or max_suppressed == 0):
                continue
            if omitted is None:
                omitted = state.omitted[tier] = _OmittedBlocks(self._omitted_cap)
            omitted.insert(
                block_hash,
                mark_omitted=live_copies == 0,
                add_suppressed=suppressed,
                max_suppressed=max_suppressed,
            )

    def _record_invalid_group_omitted(self, event: WireEvent, rank: int) -> None:
        if (
            not event.block_hashes
            or event.kv_cache_spec_kind not in MAIN_ATTENTION_KINDS
            or _is_residency_agent(event.ownership)
            or _locality_of(event.locality) is None
        ):
            return
        tier = tier_of(event.medium)
        if tier is None:
            return
        self._record_omitted(
            rank,
            tier,
            event.block_hashes,
            group_idx=None,
            kv_cache_spec_kind=event.kv_cache_spec_kind,
            suppressed=False,
        )

    def _record_malformed_omitted(self, event: WireEvent, rank: int) -> None:
        reason, admitted = self._classify(event, rank, learn_group=True)
        if reason is None and admitted is not None and event.block_hashes:
            self._record_omitted(
                rank,
                admitted[0],
                event.block_hashes,
                group_idx=event.group_idx,
                kv_cache_spec_kind=event.kv_cache_spec_kind,
                suppressed=True,
            )
        elif reason == "malformed":
            self._record_invalid_group_omitted(event, rank)

    def _reconcile_malformed_removed(self, event: WireEvent, rank: int) -> None:
        if (
            not event.block_hashes
            or _is_residency_agent(event.ownership)
            or _locality_of(event.locality) is None
        ):
            return
        tier = tier_of(event.medium)
        if tier is None:
            return
        explicit_main: bool | None = None
        if event.kv_cache_spec_kind is not None:
            explicit_main = event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS
            if not explicit_main:
                return
        state = self.ranks.get(rank)
        if state is None:
            return
        unknown_groups = {g for g, _ in state.unknown_group_omitted}
        for eras in state.kindless_copies.values():
            for era in eras:
                for g, counts in era[2].items():
                    if counts[0] > 0 and g not in state.groups:
                        unknown_groups.add(g)
        main_groups = sum(1 for is_main in state.groups.values() if is_main)
        if (
            not unknown_groups
            and main_groups <= 1
            and (explicit_main is True or all(state.groups.values()))
        ):
            omitted = state.omitted.get(tier)
            if omitted is None:
                return
            live = state.tiers.get(tier)
            for block_hash in event.block_hashes:
                if live is None or block_hash not in live:
                    omitted.take_suppressed(block_hash)
            if not omitted:
                del state.omitted[tier]
        elif not state.groups and len(unknown_groups) == 1:
            key = (next(iter(unknown_groups)), tier)
            unk_omitted = state.unknown_group_omitted.get(key)
            if unk_omitted is None:
                return
            live = state.tiers.get(tier)
            omitted = state.omitted.get(tier)
            for block_hash in event.block_hashes:
                if (live is None or block_hash not in live) and (
                    omitted is None or not omitted.has_suppressed(block_hash)
                ):
                    unk_omitted.take_suppressed(block_hash)
            if not unk_omitted:
                del state.unknown_group_omitted[key]

    def _remember_non_main(self, rank: int, event: WireEvent) -> None:
        if (
            not _is_residency_agent(event.ownership)
            and _locality_of(event.locality) is not None
            and tier_of(event.medium) is not None
            and event.group_idx is not None
            and _is_valid_group_idx(event.group_idx)
            and event.kv_cache_spec_kind is not None
            and event.kv_cache_spec_kind not in MAIN_ATTENTION_KINDS
        ):
            state = self.ranks.setdefault(rank, _RankState())
            if event.group_idx not in state.groups:
                state.groups[event.group_idx] = False
                state.discard_unknown_omitted(event.group_idx)

    def normalize_batch(
        self, batch: WireBatch, sequence_number: int, dp_rank: int | None = None
    ) -> common_pb2.KvEventBatch:
        """A whole batch as its proto. ``dp_rank`` (the socket's rank) wins over
        the payload's; event ids advance once per event, forwarded or not."""
        rank = batch.dp_rank if dp_rank is None else dp_rank
        for event in batch.events:
            if event.kind == "malformed":
                self._remember_non_main(-1 if rank is None else rank, event)
        proto = common_pb2.KvEventBatch(sequence_number=sequence_number, timestamp=batch.ts)
        if rank is not None:
            proto.dp_rank = rank
        for event in batch.events:
            self._event_id += 1
            converted = self.normalize(event, rank, self._event_id)
            if converted is not None:
                proto.events.append(converted)
        return proto

    def normalize(
        self, event: WireEvent, dp_rank: int | None, event_id: int
    ) -> common_pb2.KvCacheEvent | None:
        rank = -1 if dp_rank is None else dp_rank
        if event.kind == "unknown":
            self._drop("unknown_type", event_id)
            return None
        if event.kind == "malformed":
            self._remember_non_main(rank, event)
            self._record_malformed_omitted(event, rank)
            logger.debug("KV event %d field unreadable: %s", event_id, event.missing)
            self._drop("malformed", event_id)
            return None
        if event.kind == "AllBlocksCleared":
            if _is_residency_agent(event.ownership):
                self._drop("unsupported_ownership", event_id)
                return None
            state = self.ranks.get(rank)
            if state is not None:
                state.tiers.clear()
                state.omitted.clear()
                state.unknown_group_omitted.clear()
                state.kindless_copies.clear()
                state.nameless_namespaces.clear()
                state.nameless_digests.clear()
            self.counts.forwarded_cleared += 1
            cleared = common_pb2.KvCacheCleared()
            if event.ownership is not None:
                cleared.ownership = event.ownership
            return common_pb2.KvCacheEvent(event_id=event_id, cleared=cleared)
        if event.kind == "BlockStored":
            data = self._stored(event, rank, event_id)
            return None if data is None else common_pb2.KvCacheEvent(event_id=event_id, stored=data)
        if event.kind == "BlockRemoved":
            data = self._removed(event, rank, event_id)
            return (
                None if data is None else common_pb2.KvCacheEvent(event_id=event_id, removed=data)
            )
        self._drop("unknown_type", event_id)
        return None

    def _classify(
        self, event: WireEvent, rank: int, *, learn_group: bool
    ) -> tuple[str | None, tuple[int, int, bool] | None]:
        """The shared gates without counting drops: ownership, locality, medium, cache group."""
        if _is_residency_agent(event.ownership):
            return "unsupported_ownership", None
        locality = _locality_of(event.locality)
        if locality is None:
            return "non_local_locality", None
        tier = tier_of(event.medium)
        if tier is None:
            return "unknown_medium", None
        if event.group_idx is not None:
            if not _is_valid_group_idx(event.group_idx):
                return "malformed", None
            state = self.ranks.setdefault(rank, _RankState())
            if event.kv_cache_spec_kind is not None:
                main = event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS
                if learn_group and not main:
                    if event.group_idx not in state.groups:
                        state.groups[event.group_idx] = False
                        state.discard_unknown_omitted(event.group_idx)
            else:
                # A kind-less event follows its learned group; an unknown
                # group counts as main, as a single-group publisher's does.
                main = state.groups.get(event.group_idx, True)
            if not main:
                if not learn_group:
                    return None, (tier, locality, False)
                return "non_main_attention_group", (tier, locality, False)
        return None, (tier, locality, True)

    def _admit(self, event: WireEvent, rank: int, event_id: int, learn_group: bool):
        """The shared gates: ownership, locality, medium, cache group."""
        reason, admitted = self._classify(event, rank, learn_group=learn_group)
        if reason is not None:
            if reason == "malformed":
                if event.kind == "BlockStored":
                    self._record_invalid_group_omitted(event, rank)
                elif event.kind == "BlockRemoved":
                    self._reconcile_malformed_removed(event, rank)
            self._drop(reason, event_id)
            return None
        return admitted

    def _stored(self, event: WireEvent, rank: int, event_id: int):
        admitted = self._admit(event, rank, event_id, learn_group=True)
        if admitted is None:
            return None
        tier, locality, _ = admitted
        # Match worker Admission::GroupNameless (apply.rs): nameless non-main stores hold no physical copies.
        track_copies = (
            event.group_idx is not None
            or event.kv_cache_spec_kind is None
            or event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS
        )
        if not event.block_hashes or not event.token_ids:
            if track_copies and not (event.block_size == 0 and event.parent_block_hash is None):
                self._record_omitted(
                    rank,
                    tier,
                    event.block_hashes,
                    group_idx=event.group_idx,
                    kv_cache_spec_kind=event.kv_cache_spec_kind,
                )
            self._drop("placeholder", event_id)
            return None
        width = event.block_size
        if width <= 0 or width >= 2**31 or len(event.block_hashes) * width != len(event.token_ids):
            if track_copies:
                self._record_omitted(
                    rank,
                    tier,
                    event.block_hashes,
                    group_idx=event.group_idx,
                    kv_cache_spec_kind=event.kv_cache_spec_kind,
                    suppressed=True,
                )
            self._drop("unaligned_blocks", event_id)
            return None
        seen = set()
        if event.parent_block_hash is not None:
            seen.add(event.parent_block_hash)
        for block_hash in event.block_hashes:
            if block_hash in seen:
                if track_copies:
                    self._record_omitted(
                        rank,
                        tier,
                        event.block_hashes,
                        group_idx=event.group_idx,
                        kv_cache_spec_kind=event.kv_cache_spec_kind,
                    )
                self._drop("self_referencing_hashes", event_id)
                return None
            seen.add(block_hash)
        if track_copies and event.parent_block_hash is not None:
            state = self.ranks.get(rank)
            if state is not None and not (
                tier in _INDEXED_TIERS and state.has_live_indexed_copy(event.parent_block_hash)
            ):
                omitted = state.omitted.get(tier)
                unk_omitted = (
                    state.unknown_group_omitted.get((event.group_idx, tier))
                    if event.group_idx is not None and event.group_idx not in state.groups
                    else None
                )
                if (
                    omitted is not None and omitted.contains_and_touch(event.parent_block_hash)
                ) or (
                    unk_omitted is not None
                    and unk_omitted.contains_and_touch(event.parent_block_hash)
                ):
                    self._record_omitted(
                        rank,
                        tier,
                        event.block_hashes,
                        group_idx=event.group_idx,
                        kv_cache_spec_kind=event.kv_cache_spec_kind,
                        suppressed=True,
                    )
                    self._drop("dropped_parent", event_id)
                    return None

        rank_state = self.ranks.setdefault(rank, _RankState())
        if event.group_idx is not None and event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS:
            rank_state.groups[event.group_idx] = True
            rank_state.migrate_unknown_omitted(event.group_idx, self._omitted_cap)

        lora_name = event.lora_name or None
        explicit_salt = event.cache_salt or None
        if explicit_salt is not None:
            cache_salt, salt_inferred, alt_salt = explicit_salt, False, None
        else:
            first_salt, second_salt = _salts_from_extra_keys(event.extra_keys, lora_name)
            salt_inferred = lora_name is None and first_salt is not None
            cache_salt = first_salt
            alt_salt = second_salt if salt_inferred else None
        if event.bigrams:
            self.counts.bigram_stores += 1
        blocks_state = rank_state.tiers.setdefault(tier, {})
        nameless_ns_tier = rank_state.nameless_namespaces.get(tier)
        parent_unresolved = False
        if (lora_name is None or cache_salt is None) and event.parent_block_hash is not None:
            parent_ns = rank_state.parent_namespace(tier, event.parent_block_hash)
            if parent_ns is None:
                parent_unresolved = True
            else:
                lora_name = lora_name if lora_name is not None else parent_ns[0]
                if salt_inferred and lora_name is not None:
                    if cache_salt == lora_name:
                        cache_salt, alt_salt = alt_salt, None
                    else:
                        alt_salt = None
                    salt_inferred = False
                if salt_inferred and parent_ns[1] == cache_salt:
                    if not parent_ns[2]:
                        salt_inferred = False
                        alt_salt = None
                    elif alt_salt is None:
                        alt_salt = parent_ns[3]
                if cache_salt is None:
                    if parent_ns[2] and parent_ns[1] is not None and parent_ns[1] == lora_name:
                        cache_salt = parent_ns[3]
                        salt_inferred = False
                        alt_salt = None
                    else:
                        cache_salt = parent_ns[1]
                        salt_inferred = (
                            parent_ns[2] and lora_name is None and cache_salt is not None
                        )
                        alt_salt = parent_ns[3] if salt_inferred else None
        namespace = (lora_name, cache_salt, salt_inferred, alt_salt)
        if track_copies:
            if nameless_ns_tier:
                for block_hash in event.block_hashes:
                    nameless_ns_tier.pop(block_hash, None)
            nameless_digest_tier = rank_state.nameless_digests.get(tier)
            if nameless_digest_tier:
                for block_hash in event.block_hashes:
                    nameless_digest_tier.pop(block_hash, None)
            omitted = rank_state.omitted.get(tier)
            unknown_group = (
                event.group_idx
                if event.group_idx is not None and event.group_idx not in rank_state.groups
                else None
            )
            all_seen = True
            for block_hash in event.block_hashes:
                record = blocks_state.get(block_hash)
                if record is None:
                    all_seen = False
                    new_copies = 1
                    blocks_state[block_hash] = (namespace, None, new_copies)
                else:
                    existing_ns = record[0]
                    ns_to_store = (
                        (namespace[0], namespace[1], False, None)
                        if (namespace[2] and not existing_ns[2] and existing_ns[1] == namespace[1])
                        else namespace
                    )
                    # A second physical copy: the digest stays, one more copy counted.
                    new_copies = min(record[2] + 1, COPIES_CAP)
                    blocks_state[block_hash] = (ns_to_store, record[1], new_copies)
                max_suppressed = COPIES_CAP - new_copies
                if omitted:
                    omitted.remove(block_hash, max_suppressed=max_suppressed)
                if rank_state.unknown_group_omitted:
                    for key in [k for k in rank_state.unknown_group_omitted if k[1] == tier]:
                        unk = rank_state.unknown_group_omitted[key]
                        if unknown_group is not None and key[0] == unknown_group:
                            unk.remove(block_hash, max_suppressed=max_suppressed)
                        else:
                            unk.cap_suppressed(block_hash, max_suppressed=max_suppressed)
                        if not unk:
                            del rank_state.unknown_group_omitted[key]
            if all_seen:
                self.counts.duplicate_stores += 1
            if event.group_idx is not None:
                explicit = event.kv_cache_spec_kind is not None
                if not explicit or rank_state.kindless_copies:
                    for block_hash in event.block_hashes:
                        rank_state.add_copy(
                            tier, event.group_idx, block_hash, blocks_state[block_hash][2], explicit
                        )
        else:
            stored_ns = (
                (lora_name, cache_salt)
                if (lora_name is not None or cache_salt is not None)
                else None
            )
            for block_hash in event.block_hashes:
                if block_hash not in blocks_state:
                    rank_state.set_nameless_namespace(
                        tier,
                        block_hash,
                        stored_ns,
                        salt_inferred=salt_inferred,
                        alt_salt=alt_salt,
                        preserve_existing=parent_unresolved,
                    )
        if self.hash_check is not None:
            self._verify_hashes(
                rank_state, tier, blocks_state, event, width, lora_name, cache_salt, track_copies
            )

        cache_level = _CACHE_LEVEL[tier]
        extra_keys = event.extra_keys or []
        blocks = []
        for index, block_hash in enumerate(event.block_hashes):
            block = common_pb2.KvBlock(
                block_hash=block_hash,
                token_ids=event.token_ids[index * width : (index + 1) * width],
                block_size=width,
            )
            if event.lora_id is not None:
                block.lora_id = event.lora_id
            if cache_level is not None:
                block.cache_level = cache_level
            keys = extra_keys[index] if index < len(extra_keys) else None
            if keys:
                block.extra_keys.extend(
                    proto for key in keys if (proto := _extra_key_proto(key)) is not None
                )
            blocks.append(block)
        stored = common_pb2.KvBlocksStored(blocks=blocks, tier=tier, locality=locality)
        if event.parent_block_hash is not None:
            stored.parent_block_hash = event.parent_block_hash
        for name, value in (
            ("medium", event.medium),
            ("group_idx", event.group_idx),
            ("kv_cache_spec_kind", event.kv_cache_spec_kind),
            ("kv_cache_spec_sliding_window", event.kv_cache_spec_sliding_window),
            ("ownership", event.ownership),
            ("session_id", event.session_id),
            ("lora_name", lora_name),
            ("cache_salt", cache_salt),
        ):
            if value is not None:
                setattr(stored, name, value)
        self.counts.forwarded_stored += 1
        return stored

    def _removed(self, event: WireEvent, rank: int, event_id: int):
        admitted = self._admit(event, rank, event_id, learn_group=False)
        if admitted is None:
            return None
        tier, locality, main = admitted
        state = self.ranks.get(rank)
        block_hashes = event.block_hashes
        if not main:
            group = event.group_idx if event.kv_cache_spec_kind is None else None
            block_hashes = [
                h
                for h in block_hashes
                if state and group is not None and state.take_kindless(tier, group, h)
            ]
            if not block_hashes:
                self._drop("non_main_attention_group", event_id)
                return None
        elif state is not None:
            blocks_state = state.tiers.get(tier)
            omitted = state.omitted.get(tier)
            unknown_group = (
                event.group_idx
                if event.group_idx is not None and event.group_idx not in state.groups
                else None
            )
            unk_omitted = (
                state.unknown_group_omitted.get((unknown_group, tier))
                if unknown_group is not None
                else None
            )
            kept: list[int] = []
            swallowed = False
            for h in block_hashes:
                taken = (unk_omitted is not None and unk_omitted.take_suppressed(h)) or (
                    omitted is not None and omitted.take_suppressed(h)
                )
                if taken and blocks_state is not None and h in blocks_state:
                    swallowed = True
                    continue
                if event.group_idx is not None and state.kindless_copies:
                    state.take_main(tier, event.group_idx, h)
                kept.append(h)
            if unk_omitted is not None and not unk_omitted and unknown_group is not None:
                del state.unknown_group_omitted[(unknown_group, tier)]
            block_hashes = kept
            if swallowed and not block_hashes:
                self._drop("suppressed_copy", event_id)
                return None
        if state is not None:
            blocks_state = state.tiers.get(tier)
            nameless_ns = state.nameless_namespaces.get(tier)
            nameless_digests = state.nameless_digests.get(tier)
            if blocks_state or nameless_ns or nameless_digests:
                # One physical copy goes; the record goes with the last.
                for block_hash in block_hashes:
                    record = blocks_state.get(block_hash) if blocks_state is not None else None
                    if record is None or blocks_state is None:
                        if nameless_ns:
                            nameless_ns.pop(block_hash, None)
                        if nameless_digests:
                            nameless_digests.pop(block_hash, None)
                        continue
                    if record[2] <= 1:
                        del blocks_state[block_hash]
                        state.kindless_copies.pop((tier, block_hash), None)
                    else:
                        blocks_state[block_hash] = (record[0], record[1], record[2] - 1)
                        if state.kindless_copies:
                            state.cap_kindless(tier, block_hash, record[2] - 1)
        removed = common_pb2.KvBlocksRemoved(
            block_hashes=block_hashes, tier=tier, locality=locality
        )
        cache_level = _CACHE_LEVEL[tier]
        if cache_level is not None:
            removed.cache_level = cache_level
        for name, value in (
            ("medium", event.medium),
            ("group_idx", event.group_idx),
            ("ownership", event.ownership),
        ):
            if value is not None:
                setattr(removed, name, value)
        self.counts.forwarded_removed += 1
        return removed

    def _verify_hashes(
        self,
        rank_state: _RankState,
        tier: int,
        blocks_state,
        event: WireEvent,
        width: int,
        lora_name,
        cache_salt,
        store_resident: bool,
    ):
        """Rehash the store's blocks the worker's way and count the outcome;
        what is forwarded never changes. Digests stay on the records so
        children can chain on them."""
        check = self.hash_check
        blocks = len(event.block_hashes)
        nameless_digests = rank_state.nameless_digests.get(tier)
        if event.parent_block_hash is not None:
            record = blocks_state.get(event.parent_block_hash)
            if record is not None:
                prior = record[1]
            else:
                prior = nameless_digests.get(event.parent_block_hash) if nameless_digests else None
            if prior is None:
                self.counts.hash_unverifiable += blocks
                return
        elif check == "sglang" and cache_salt:
            prior = sglang_salt_seed(cache_salt)
        else:
            prior = None  # vllm_block applies NONE_HASH itself
        if check == "vllm-sha256-cbor" and (
            lora_name is not None or event.lora_id is not None or event.bigram_words is not None
        ):
            self.counts.hash_unverifiable += blocks
            return
        extra_keys = event.extra_keys or []
        for index, block_hash in enumerate(event.block_hashes):
            tokens = event.token_ids[index * width : (index + 1) * width]
            if check == "sglang":
                words = (
                    event.bigram_words[index * 2 * width : (index + 1) * 2 * width]
                    if event.bigram_words is not None
                    else tokens
                )
                digest = sglang_page(prior, words)
                expected = sglang_event_int(digest)
            else:
                keys = _vllm_hash_keys(
                    extra_keys[index] if index < len(extra_keys) else None, index
                )
                if keys is _UNVERIFIABLE:
                    self.counts.hash_unverifiable += blocks - index
                    return
                digest = vllm_block(prior, tokens, keys)
                expected = vllm_event_int(digest)
            self.counts.hash_checked += 1
            if expected != block_hash:
                self.counts.hash_mismatch += 1
            if store_resident:
                record = blocks_state.get(block_hash)
                if record is not None:
                    blocks_state[block_hash] = (record[0], digest, record[2])
            elif block_hash not in blocks_state:
                rank_state.set_nameless_digest(tier, block_hash, digest)
            prior = digest


# ---------------------------------------------------------------------------
# Engine-exact hashes (verification only; the index uses SMG content hashes)
# ---------------------------------------------------------------------------

HASH_CHECK_ENV = "SMG_KV_EVENT_HASH_CHECK"
HASH_CHECKS = ("sglang", "vllm-sha256-cbor")
_UNVERIFIABLE = object()


def _hash_check_name(value: str | None) -> str | None:
    if value is None:
        return None
    name = value.strip().lower().replace("_", "-")
    if not name:
        return None
    if name not in HASH_CHECKS:
        logger.warning("%s names no known engine hash (%r); check off", HASH_CHECK_ENV, value)
        return None
    return name


def sglang_salt_seed(cache_salt: str) -> bytes:
    """The chain seed of a salted SGLang request."""
    return hashlib.sha256(b"sglang-cache-salt-v1\0" + cache_salt.encode("utf-8")).digest()


def sglang_page(prior: bytes | None, words) -> bytes:
    """One SGLang page: the prior digest (if any), then each word as four
    little-endian bytes (both words of every bigram under Eagle hashing)."""
    hasher = hashlib.sha256()
    if prior is not None:
        hasher.update(prior)
    for word in words:
        hasher.update(int(word).to_bytes(4, "little"))
    return hasher.digest()


def sglang_event_int(digest: bytes) -> int:
    """The integer SGLang publishes: the first eight digest bytes, big-endian, signed."""
    return int.from_bytes(digest[:8], "big", signed=True)


def sglang_chain(tokens, page_size: int, prior: bytes | None = None) -> list[tuple[bytes, int]]:
    """Every full page of ``tokens`` chained from ``prior``: (digest, published int)."""
    out = []
    if page_size <= 0:
        return out
    for start in range(0, len(tokens) - page_size + 1, page_size):
        prior = sglang_page(prior, tokens[start : start + page_size])
        out.append((prior, sglang_event_int(prior)))
    return out


def _cbor_head(out: bytearray, major: int, value: int) -> None:
    major <<= 5
    if value < 24:
        out.append(major | value)
    elif value <= 0xFF:
        out += bytes((major | 24, value))
    elif value <= 0xFFFF:
        out += bytes((major | 25,)) + value.to_bytes(2, "big")
    elif value <= 0xFFFF_FFFF:
        out += bytes((major | 26,)) + value.to_bytes(4, "big")
    else:
        out += bytes((major | 27,)) + value.to_bytes(8, "big")


def _cbor(out: bytearray, value) -> None:
    """Canonical CBOR for the shapes vLLM's hash input uses (what ``cbor2.dumps(
    value, canonical=True)`` emits for them): ints, bytes, text, tuples/lists, None."""
    if value is None:
        out.append(0xF6)
    elif isinstance(value, bool):
        raise TypeError("booleans are not part of a block hash input")
    elif isinstance(value, int):
        if value >= 0:
            _cbor_head(out, 0, value)
        else:
            _cbor_head(out, 1, -1 - value)
    elif isinstance(value, (bytes, bytearray)):
        _cbor_head(out, 2, len(value))
        out += value
    elif isinstance(value, str):
        encoded = value.encode("utf-8")
        _cbor_head(out, 3, len(encoded))
        out += encoded
    elif isinstance(value, (list, tuple)):
        _cbor_head(out, 4, len(value))
        for item in value:
            _cbor(out, item)
    else:
        raise TypeError(f"unsupported hash input {type(value).__name__}")


_VLLM_NONE_HASH_SEED = "vllm-none-hash"


def vllm_none_hash() -> bytes:
    """``NONE_HASH``: sha256 of the CBOR text ``vllm-none-hash`` (PYTHONHASHSEED unset)."""
    out = bytearray()
    _cbor(out, _VLLM_NONE_HASH_SEED)
    return hashlib.sha256(out).digest()


def vllm_block(parent: bytes | None, tokens, extra_keys=None) -> bytes:
    """One vLLM ``sha256_cbor`` block hash: ``sha256(cbor([parent or NONE,
    [tokens...], extra_keys or None]))`` with the keys as the tagged tuples the
    engine folds in (``("lora", name, path)``, ``("mm", identifier, offset)``,
    ``("cache_salt", salt)``, ``("prompt_embeds", digest)``)."""
    out = bytearray()
    _cbor(
        out,
        (
            parent if parent is not None else vllm_none_hash(),
            tuple(int(t) for t in tokens),
            tuple(extra_keys) if extra_keys else None,
        ),
    )
    return hashlib.sha256(out).digest()


def vllm_event_int(digest: bytes) -> int:
    """The integer vLLM publishes: the low 64 bits, carried as the same bits in an int64."""
    return fold_hash(digest)


def vllm_chain(tokens, block_size: int, parent: bytes | None = None) -> list[tuple[bytes, int]]:
    """Every full block of ``tokens`` chained from ``parent`` with no extra keys."""
    out = []
    if block_size <= 0:
        return out
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = vllm_block(parent, tokens[start : start + block_size])
        out.append((parent, vllm_event_int(parent)))
    return out


def _vllm_hash_keys(keys, index: int):
    """vLLM's untagged event keys as the tagged keys inside the hash: block 0's
    text is the cache salt (a LoRA request was excluded before), a pair is a
    multimodal item, bytes are a prompt-embeddings digest."""
    if not keys:
        return None
    tagged = []
    for key in keys:
        if key[0] == "text" and index == 0:
            tagged.append(("cache_salt", key[1]))
        elif key[0] == "multimodal":
            tagged.append(("mm", key[1], key[2]))
        elif key[0] == "blob":
            tagged.append(("prompt_embeds", key[1]))
        else:
            return _UNVERIFIABLE
    return tagged


# ---------------------------------------------------------------------------
# Endpoints and ranks
# ---------------------------------------------------------------------------


def endpoint_for_rank(endpoint: str, dp_rank: int) -> str:
    """A connectable SUB address for rank ``dp_rank`` of a publisher at ``endpoint``.

    Bind wildcards (``*``, ``0.0.0.0``) become loopback; tcp ports are offset
    by the rank, as both engines' publishers offset theirs; other transports
    get no port arithmetic.
    """
    resolved = endpoint.replace("*", "127.0.0.1").replace("0.0.0.0", "127.0.0.1")
    if resolved.startswith("tcp://") and dp_rank:
        host, sep, port = resolved.rpartition(":")
        if sep and port.isdigit() and int(port) != 0:
            return f"{host}:{int(port) + dp_rank}"
    return resolved


@dataclass(frozen=True)
class RankSource:
    """One rank's publisher: where to subscribe and where to ask for replay."""

    rank: int
    endpoint: str
    replay_endpoint: str | None = None


def rank_sources(config: object, ranks: Iterable[int]) -> list[RankSource]:
    """Sources for ``ranks`` of a publisher configured by ``config`` (an
    object with ``endpoint`` and optional ``replay_endpoint``)."""
    endpoint = str(getattr(config, "endpoint", "") or "")
    replay = getattr(config, "replay_endpoint", None)
    return [
        RankSource(
            rank=rank,
            endpoint=endpoint_for_rank(endpoint, rank),
            replay_endpoint=endpoint_for_rank(str(replay), rank) if replay else None,
        )
        for rank in ranks
    ]


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class RelayFailure(Exception):
    """The stream can no longer be trusted; the gateway must clear and resubscribe."""


async def replay_frames(
    endpoint: str,
    start: int,
    *,
    timeout: float,
    context: zmq.asyncio.Context | None = None,
) -> AsyncIterator[tuple[int, bytes]]:
    """Ask a publisher's replay ROUTER for every buffered batch from ``start``.

    The request is ``[b"", start as 8-byte big-endian]`` on a DEALER. Replies
    are ``[b"", seq, payload]`` (SGLang) or ``[b"", topic, seq, payload]``
    (vLLM) and end with the all-ones sequence. The first reply must be
    ``start`` itself and the rest contiguous; anything else, or no reply in
    ``timeout`` seconds, raises :class:`RelayFailure`.
    """
    import zmq
    import zmq.asyncio

    ctx = context or zmq.asyncio.Context.instance()
    dealer = ctx.socket(zmq.DEALER)
    dealer.setsockopt(zmq.LINGER, 0)
    try:
        dealer.connect(endpoint)
        await dealer.send_multipart([b"", start.to_bytes(8, "big")])
        expected = start
        while True:
            if not await dealer.poll(timeout=int(timeout * 1000)):
                raise RelayFailure(f"KV event replay from {endpoint} timed out at {expected}")
            frames = await dealer.recv_multipart()
            if len(frames) == 3:
                seq_bytes, payload = frames[1], frames[2]
            elif len(frames) == 4:
                seq_bytes, payload = frames[2], frames[3]
            else:
                raise RelayFailure(f"malformed KV event replay reply ({len(frames)} frames)")
            if len(seq_bytes) != 8:
                raise RelayFailure("malformed KV event replay sequence")
            if seq_bytes == _END_SEQ:
                if expected == start:
                    raise RelayFailure(
                        f"KV event replay history at {endpoint} no longer holds {start}"
                    )
                return
            seq = int.from_bytes(seq_bytes, "big")
            if seq != expected:
                raise RelayFailure(
                    f"KV event replay from {endpoint} is not contiguous: expected {expected}, got {seq}"
                )
            yield seq, payload
            expected += 1
    except zmq.ZMQError as error:
        raise RelayFailure(f"KV event replay transport failed: {error}") from error
    finally:
        dealer.close(linger=0)


class _RankStream:
    __slots__ = ("source", "socket", "cursor", "replayed")

    def __init__(self, source: RankSource, socket: zmq.asyncio.Socket) -> None:
        self.source = source
        self.socket = socket
        self.cursor: int | None = None
        # The sequence range the last gap replay forwarded, while it is still
        # open. A replay usually runs past the live batch that exposed the gap,
        # and the live batches the publisher sent meanwhile are still queued
        # on the SUB socket: they arrive below the cursor the replay left and
        # are duplicates of what it forwarded, not a restarted publisher. The
        # queue drains in order, so the first live batch past the range closes
        # it; a sequence inside it after that can only be a restart.
        self.replayed: tuple[int, int] | None = None

    def covered_by_replay(self, seq: int) -> bool:
        return self.replayed is not None and self.replayed[0] <= seq <= self.replayed[1]


async def relay(
    sources: list[RankSource],
    engine: Engine,
    start_sequence_number: int,
    context: grpc.aio.ServicerContext,
    *,
    topic: str = "",
    hwm: int | None = None,
    recv_timeout: float = 1.0,
    replay_timeout: float = 5.0,
    zmq_context: zmq.asyncio.Context | None = None,
    normalizer: Normalizer | None = None,
    hash_check: str | None = None,
    on_counts: Callable[[Counts], Awaitable[None] | None] | None = None,
    load_source: LoadSource | None = None,
    load_records_before_first_batch: bool = False,
    load_tick: float = LOAD_TICK,
    heartbeat_interval: float = HEARTBEAT_INTERVAL,
    heartbeat_backoff: float = HEARTBEAT_BACKOFF,
    requested_incarnation: int = 0,
    publisher_incarnation: int | None = None,
) -> AsyncIterator[common_pb2.KvEventBatch]:
    """Relay every rank in ``sources`` into one ``KvEventBatch`` stream.

    See the module docstring for the contract. ``engine`` is informational
    (both replay reply framings are accepted); ``hash_check`` (default: the
    ``SMG_KV_EVENT_HASH_CHECK`` environment variable) turns engine-hash
    verification on; ``on_counts`` is called with the stream's counters when
    it ends.

    ``load_source`` (the servicer's ``GetLoads`` figures as a record, see
    :mod:`smg_grpc_servicer.load_record`) puts the engine's load on every
    batch and sends ``load_only`` batches while no batch flows, at the
    intervals given (including sequence-0 batches before the first event when
    ``load_records_before_first_batch`` is set); without it the stream carries
    cache events only.
    """
    import zmq
    import zmq.asyncio

    incarnation = (
        secrets.randbits(64) or 1 if publisher_incarnation is None else int(publisher_incarnation)
    )
    if requested_incarnation and (
        publisher_incarnation is None or (incarnation and requested_incarnation != incarnation)
    ):
        await context.abort(
            grpc.StatusCode.OUT_OF_RANGE,
            f"KV event publisher incarnation {requested_incarnation} does not match current "
            f"incarnation {incarnation}; resubscribe with zero and rebuild",
        )
        return
    if start_sequence_number:
        await context.abort(
            grpc.StatusCode.OUT_OF_RANGE,
            "KV event replay cursors are per subscription; resubscribe with zero and rebuild",
        )
        return
    if not sources:
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED, "KV cache events have no publisher to relay"
        )
        return

    ctx = zmq_context or zmq.asyncio.Context.instance()
    if normalizer is None:
        normalizer = Normalizer(
            hash_check if hash_check is not None else os.environ.get(HASH_CHECK_ENV)
        )
    streams: dict[Any, _RankStream] = {}
    poller = zmq.asyncio.Poller()
    sent_headers = False
    recorder = LoadRecorder.optional(
        load_source,
        load_tick=load_tick,
        heartbeat_interval=heartbeat_interval,
        heartbeat_backoff=heartbeat_backoff,
        records_before_first_batch=load_records_before_first_batch,
        ranks=[source.rank for source in sources],
    )
    poll_timeout = poll_timeout_for(recorder, recv_timeout)

    has_incarnation = (
        bool(incarnation)
        and "publisher_incarnation" in common_pb2.KvEventBatch.DESCRIPTOR.fields_by_name
    )

    def stamped(proto: common_pb2.KvEventBatch) -> common_pb2.KvEventBatch:
        if has_incarnation:
            proto.publisher_incarnation = incarnation
        return recorder.stamp(proto) if recorder is not None else proto

    def forward(payload: bytes, stream: _RankStream, seq: int, kind: str):
        try:
            batch = decode_batch(payload)
        except Exception as error:  # noqa: BLE001 - one bad payload must not end the stream
            logger.warning(
                "Failed to decode %s KV event batch %d from rank %d; relaying it empty: %s",
                kind,
                seq,
                stream.source.rank,
                error,
            )
            empty = common_pb2.KvEventBatch(sequence_number=seq)
            empty.dp_rank = stream.source.rank
            return empty
        # The rank's own sequence, as the publisher numbered it.
        return normalizer.normalize_batch(batch, seq, stream.source.rank)

    try:
        for source in sources:
            socket = ctx.socket(zmq.SUB)
            if hwm is not None:
                socket.setsockopt(zmq.RCVHWM, int(hwm))
            socket.subscribe(topic.encode("utf-8"))
            socket.connect(source.endpoint)
            streams[socket] = _RankStream(source, socket)
            poller.register(socket, zmq.POLLIN)
        logger.info(
            "SubscribeKvEvents: subscribed to %d %s rank(s): %s",
            len(sources),
            engine.value,
            ", ".join(source.endpoint for source in sources),
        )
        await context.send_initial_metadata(())
        sent_headers = True

        next_tick = time.monotonic() + poll_timeout
        while not context.cancelled():
            ready = await poller.poll(timeout=int(poll_timeout * 1000))
            if recorder is not None and (not ready or time.monotonic() >= next_tick):
                for heartbeat in recorder.heartbeats():
                    if has_incarnation:
                        heartbeat.publisher_incarnation = incarnation
                    yield heartbeat
                    if context.cancelled():
                        return
                next_tick = time.monotonic() + recorder.load_tick
            for socket, _ in ready:
                stream = streams[socket]
                frames = await socket.recv_multipart()
                if len(frames) < 3 or len(frames[1]) != 8:
                    continue
                seq = int.from_bytes(frames[1], "big")
                cursor = stream.cursor
                if cursor is not None:
                    if seq == cursor or stream.covered_by_replay(seq):
                        continue  # a duplicate of what a replay already forwarded
                    if seq < cursor:
                        raise RelayFailure(
                            f"publisher of rank {stream.source.rank} restarted its sequence at "
                            f"{seq} after {cursor}"
                        )
                    if seq > cursor + 1:
                        replay_endpoint = stream.source.replay_endpoint
                        if replay_endpoint is None:
                            raise RelayFailure(
                                f"rank {stream.source.rank} skipped from {cursor} to {seq} and has "
                                "no replay endpoint"
                            )
                        logger.warning(
                            "KV events of rank %d skipped from %d to %d; replaying",
                            stream.source.rank,
                            cursor,
                            seq,
                        )
                        async for replayed_seq, payload in replay_frames(
                            replay_endpoint, cursor + 1, timeout=replay_timeout, context=ctx
                        ):
                            proto = forward(payload, stream, replayed_seq, "replayed")
                            stream.cursor = replayed_seq
                            stream.replayed = (cursor + 1, replayed_seq)
                            if proto is not None:
                                yield stamped(proto)
                        if stream.cursor < seq - 1:
                            raise RelayFailure(
                                f"KV event replay of rank {stream.source.rank} ended at "
                                f"{stream.cursor}, before {seq - 1}"
                            )
                        if seq <= stream.cursor:
                            continue  # the replay ran past the live message
                stream.cursor = seq
                if stream.replayed is not None and seq > stream.replayed[1]:
                    stream.replayed = None  # the live stream is past the replay's range
                proto = forward(frames[2], stream, seq, "live")
                if proto is not None:
                    yield stamped(proto)
    except asyncio.CancelledError:
        pass
    except RelayFailure as error:
        logger.warning("SubscribeKvEvents: %s; the gateway will clear and resubscribe", error)
        await context.abort(
            grpc.StatusCode.DATA_LOSS if sent_headers else grpc.StatusCode.OUT_OF_RANGE, str(error)
        )
    finally:
        for socket in streams:
            socket.close(linger=0)
        if on_counts is not None:
            result = on_counts(normalizer.counts)
            if asyncio.iscoroutine(result):
                await result
        logger.info("SubscribeKvEvents: stream closed; %s", normalizer.counts)
