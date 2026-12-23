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
truncated, timeout, malformed), a publisher restart (its counter starts over),
or one hash's fallback groups overflowing ``KINDLESS_GROUPS_CAP`` with no group
safe to evict (or attribution branches exceeding ``KINDLESS_BRANCHES_CAP``) end
the stream with ``DATA_LOSS``, which the gateway answers by clearing the worker
and resubscribing from zero. A non-zero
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
sliding-window and state-space group's events, except removals of copies
forwarded while that group's kind was still unknown (the Rust relay
additionally forwards a rank that publishes sliding-window groups only, with
the hashes aligned to the tail of the tokens).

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
import time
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
# Cap candidate groups and attribution branches per (tier, block_hash); overflow
# moves the oldest unprotected group into _OVERFLOW_GROUP or raises RelayFailure.
KINDLESS_GROUPS_CAP = COPIES_CAP
KINDLESS_BRANCHES_CAP = 32
NAMELESS_PARENT_CAP = 256
_MAIN_GROUP = object()
_ANON_GROUP = object()
_OVERFLOW_GROUP = object()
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


def _signed32(value: object) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and -(2**31) <= value < 2**31
        else None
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
    lora_id_overflow: bool = False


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
            return WireEvent("malformed", "token_ids", **tail_parsed)
        block_size = _signed(raw.get("block_size"))
        if block_size is None:
            return WireEvent("malformed", "block_size", **tail_parsed)
        raw_parent = raw.get("parent_block_hash")
        parent = fold_hash(raw_parent)
        if raw_parent is not None and parent is None:
            return WireEvent("malformed", "parent_block_hash", **tail_parsed)
        raw_lora_id = raw.get("lora_id")
        lora_id = _signed(raw_lora_id)
        return WireEvent(
            kind,
            block_hashes=hashes,
            parent_block_hash=parent,
            token_ids=tokens[0],
            bigrams=tokens[1] is not None,
            bigram_words=tokens[1],
            block_size=block_size,
            lora_id=lora_id,
            lora_name=_text(raw.get("lora_name")),
            cache_salt=_text(raw.get("cache_salt")),
            extra_keys=_extra_keys(raw.get("extra_keys")),
            lora_id_overflow=(
                lora_id is None
                and isinstance(raw_lora_id, int)
                and not isinstance(raw_lora_id, bool)
            ),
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
    rank = _signed32(raw[2]) if len(raw) > 2 else None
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


@dataclass(slots=True)
class _KindlessLayer:
    """Copies of one (tier, hash) recorded together; layers run oldest first. At most
    ``cap`` copies of this layer and below remain live, with caps rising strictly.
    ``counts`` bounds each holder's copies: ``int >= 0`` (unclassified/non-main group_idx),
    ``~group_idx`` (``< 0``, named main group), ``_MAIN_GROUP`` (unnamed/prior main),
    ``_ANON_GROUP`` (groupless stores), or ``_OVERFLOW_GROUP`` (evicted groups).
    ``overflow_gen`` records the earliest main-confirmation epoch at which an
    unclassified group was evicted into ``_OVERFLOW_GROUP`` on this layer."""

    cap: int
    counts: dict[object, int]
    overflow_gen: int | None = None


_Branch = list[_KindlessLayer]
# int >= 0: that many anonymous copies, the rest _MAIN_GROUP's; int < 0: ~group_idx of the
# one named main group holding every copy; list[_Branch]: mutually exclusive branch attributions
# (same shape as kindless_layers) when mixed owners or ambiguous removals cannot collapse.
_Prior = int | list[_Branch]


class _RankState:
    __slots__ = (
        "tiers",
        "groups",
        "kindless_by_group",
        "kindless_layers",
        "main_confirmed_gen",
        "_main_gen",
        "nameless_namespaces",
        "nameless_digests",
    )

    def __init__(self) -> None:
        # tier -> engine hash -> ((lora_name, cache_salt, salt_inferred, alt_salt),
        # recomputed digest or None, physical copies stored and not yet removed,
        # prior owners when not in kindless_layers). `salt_inferred` marks a salt
        # read from extra keys without `lora_name` (vLLM's first text key is the
        # adapter name), so a later matching LoRA name falls back to `alt_salt`.
        # A record lives until its last copy is removed, so a child stored after
        # one copy went still finds its parent's namespace and digest.
        self.tiers: dict[
            int,
            dict[
                int,
                tuple[tuple[str | None, str | None, bool, str | None], bytes | None, int, _Prior],
            ],
        ] = {}
        # cache group -> whether it is a main-attention group
        self.groups: dict[int, bool] = {}
        self.kindless_by_group: dict[int, set[tuple[int, int]]] = {}
        # (tier, block_hash) -> deduplicated attribution branches of fallback copies;
        # every branch's top cap (summed over groups) never exceeds the hash's record copies.
        self.kindless_layers: dict[tuple[int, int], list[_Branch]] = {}
        self.main_confirmed_gen: dict[int, int] = {}
        self._main_gen = 0
        # tier -> hash -> (lora_name, cache_salt, salt_inferred, alt_salt) / digest (independent FIFO caps)
        self.nameless_namespaces: dict[
            int, dict[int, tuple[str | None, str | None, bool, str | None]]
        ] = {}
        self.nameless_digests: dict[int, dict[int, bytes]] = {}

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
    def _branch_groups(branches: list[_Branch]) -> set[int]:
        return {g for b in branches for x in b for g in x.counts if type(g) is int and g >= 0}

    @staticmethod
    def _merge_overflow_gen(a: int | None, b: int | None) -> int | None:
        if a is None:
            return b
        if b is None:
            return a
        return min(a, b)

    @staticmethod
    def _move_member(branches: list[_Branch], src: object, dst: object) -> None:
        for b in branches:
            for x in b:
                if c := x.counts.pop(src, 0):
                    x.counts[dst] = min(x.counts.get(dst, 0) + c, x.cap)

    @staticmethod
    def _prepare_main_member(
        branches: list[_Branch], group_idx: int | None, *, promote_existing: bool = False
    ) -> object:
        if group_idx is None:
            return _MAIN_GROUP
        member = ~group_idx
        mains = {g for b in branches for x in b for g in x.counts if type(g) is int and g < 0}
        if member in mains or len(mains) < KINDLESS_GROUPS_CAP:
            return member
        protected = {g for b in branches for g in mains if _RankState._branch_guaranteed(b, g)}
        victim = next(
            (
                g
                for b in branches
                for x in b
                for g in x.counts
                if type(g) is int and g < 0 and g not in protected
            ),
            None,
        )
        if victim is None:
            if promote_existing and not any(
                _RankState._branch_guaranteed(b, group_idx) for b in branches
            ):
                return _MAIN_GROUP
            victim = next(
                g for b in branches for x in b for g in x.counts if type(g) is int and g < 0
            )
        _RankState._move_member(branches, victim, _MAIN_GROUP)
        return member

    @staticmethod
    def _prior_to_branches(prior: _Prior, copies: int) -> list[_Branch]:
        if isinstance(prior, list):
            return [
                [_KindlessLayer(x.cap, dict(x.counts), x.overflow_gen) for x in b] for b in prior
            ]
        if prior < 0:
            counts: dict[object, int] = {prior: copies}
        else:
            anon = min(prior, copies)
            counts = {k: v for k, v in ((_ANON_GROUP, anon), (_MAIN_GROUP, copies - anon)) if v}
        return [[_KindlessLayer(copies, counts)]]

    @staticmethod
    def _compact_prior_branches(branches: list[_Branch], copies: int) -> _Prior:
        if not branches:
            return 0
        if len(branches) == 1 and len(branches[0]) == 1:
            counts = branches[0][0].counts
            if len(counts) == 1:
                k, v = next(iter(counts.items()))
                if type(k) is int and k < 0:
                    return k
                if k is _ANON_GROUP and v == copies:
                    return v
                if k is _MAIN_GROUP and v == copies:
                    return 0
            elif (
                all(k in (_ANON_GROUP, _MAIN_GROUP) for k in counts)
                and sum(counts.values()) == copies
            ):
                return counts.get(_ANON_GROUP, 0)
        return branches

    def _add_prior(
        self,
        prior: _Prior,
        prior_copies: int,
        new_copies: int,
        group_idx: int | None,
        anonymous: bool,
    ) -> _Prior:
        member: object = (
            _ANON_GROUP if anonymous else (_MAIN_GROUP if group_idx is None else ~group_idx)
        )
        if prior_copies == 0:
            return member if type(member) is int else (1 if member is _ANON_GROUP else 0)
        if isinstance(prior, int):
            if prior >= 0:
                if member is _ANON_GROUP:
                    return min(prior + 1, new_copies)
                if member is _MAIN_GROUP:
                    return prior
            elif member == prior:
                return prior
            branches = self._prior_to_branches(prior, prior_copies)
        else:
            branches = prior
        resolved = _ANON_GROUP if anonymous else self._prepare_main_member(branches, group_idx)
        for b in branches:
            self._append_copy(b, resolved)
        if len(branches) > 1:
            branches = self._dedupe_branches(branches)
        return self._compact_prior_branches(branches, new_copies)

    def _sub_prior(
        self,
        prior: _Prior,
        old_copies: int,
        rem: int,
        group_idx: int | None,
        kind_main: bool | None,
    ) -> _Prior:
        if isinstance(prior, int):
            if prior <= 0:
                return prior
            if prior >= old_copies:
                return rem
            branches = self._prior_to_branches(prior, old_copies)
        else:
            branches = prior
        updated = self._consume_branches(branches, group_idx, rem, kind_main)
        return self._compact_prior_branches(updated, rem)

    def _drop_group_key(self, group_idx: object, key: tuple[int, int]) -> None:
        if type(group_idx) is int and (bucket := self.kindless_by_group.get(group_idx)) is not None:
            bucket.discard(key)
            if not bucket:
                del self.kindless_by_group[group_idx]

    @staticmethod
    def _normalize_branch(layers: _Branch) -> _Branch:
        out: _Branch = []
        prev_cap = 0
        for layer in layers:
            if layer.cap <= 0:
                out, prev_cap = [], 0
            elif layer.counts:
                cap = min(layer.cap, prev_cap + sum(layer.counts.values()))
                cur = layer
                while out and out[-1].cap >= cap:
                    older = out.pop()
                    for g, c in cur.counts.items():
                        older.counts[g] = min(older.counts.get(g, 0) + c, cap)
                    older.overflow_gen = _RankState._merge_overflow_gen(
                        older.overflow_gen, cur.overflow_gen
                    )
                    cur = older
                prev_cap = out[-1].cap if out else 0
                cap = min(cap, prev_cap + sum(cur.counts.values()))
                cur.counts = {g: min(c, cap) for g, c in cur.counts.items()}
                if _OVERFLOW_GROUP not in cur.counts:
                    cur.overflow_gen = None
                cur.cap = prev_cap = cap
                out.append(cur)
        return out

    @staticmethod
    def _branch_available(layers: _Branch, member: object) -> int:
        avail = 0
        for x in layers:
            avail = min(avail + x.counts.get(member, 0), x.cap)
        return avail

    @staticmethod
    def _branch_guaranteed(layers: _Branch, member: object) -> bool:
        top_cap, rem_sum, count = layers[-1].cap, 0, 0
        for i in range(len(layers) - 1, -1, -1):
            layer, prev_cap = layers[i], layers[i - 1].cap if i > 0 else 0
            rem_sum += sum(layer.counts.values())
            count += layer.counts.get(member, 0)
            if count > prev_cap + rem_sum - top_cap:
                return True
        return False

    @staticmethod
    def _dedupe_branches(branches: list[_Branch]) -> list[_Branch]:
        uniq = {
            tuple((x.cap, x.overflow_gen, frozenset(x.counts.items())) for x in b): b
            for b in branches
            if b
        }
        deduped = list(uniq.values())
        if len(deduped) > KINDLESS_BRANCHES_CAP:
            raise RelayFailure("KV event fallback attribution branches saturated")
        return deduped

    def _set_branches(self, key: tuple[int, int], old: set[int], branches: list[_Branch]) -> None:
        deduped = self._dedupe_branches(branches)
        new_groups = self._branch_groups(deduped)
        for g in old - new_groups if (deduped and new_groups) else old:
            self._drop_group_key(g, key)
        if deduped and new_groups:
            self.kindless_layers[key] = deduped
            return
        self.kindless_layers.pop(key, None)
        if (
            deduped
            and (blocks_state := self.tiers.get(key[0]))
            and (record := blocks_state.get(key[1])) is not None
        ):
            blocks_state[key[1]] = (
                record[0],
                record[1],
                record[2],
                self._compact_prior_branches(deduped, record[2]),
            )

    @staticmethod
    def _shrink_layers(layers: _Branch, target: int) -> None:
        for idx, base in enumerate(layers):
            if base.cap < target:
                continue
            if base.cap > target:
                base.cap = target
                base.counts = {g: min(c, target) for g, c in base.counts.items()}
            for later in layers[idx + 1 :]:
                for g, c in later.counts.items():
                    base.counts[g] = min(base.counts.get(g, 0) + c, target)
                base.overflow_gen = _RankState._merge_overflow_gen(
                    base.overflow_gen, later.overflow_gen
                )
            if _OVERFLOW_GROUP not in base.counts:
                base.overflow_gen = None
            del layers[idx + 1 :]
            return

    def _evict_overflow_group(self, key: tuple[int, int], branches: list[_Branch]) -> None:
        protected: set[object] = {_MAIN_GROUP, _ANON_GROUP, _OVERFLOW_GROUP}
        for layers in branches:
            top_cap, rem_sum, suffix = layers[-1].cap, 0, {}
            for i in range(len(layers) - 1, -1, -1):
                layer, prev_cap = layers[i], layers[i - 1].cap if i > 0 else 0
                rem_sum += sum(layer.counts.values())
                missing = prev_cap + rem_sum - top_cap
                for g, count in layer.counts.items():
                    suffix[g] = suffix.get(g, 0) + count
                    if suffix[g] > missing or (
                        type(g) is int and g >= 0 and self.groups.get(g) is False
                    ):
                        protected.add(g)
        v = next(
            (
                g
                for b in branches
                for x in b
                for g in x.counts
                if type(g) is int and g >= 0 and g not in protected
            ),
            None,
        )
        if v is None:
            raise RelayFailure("KV event fallback candidate groups saturated by non-main holders")
        for b in branches:
            for x in b:
                if c := x.counts.pop(v, 0):
                    x.counts[_OVERFLOW_GROUP] = min(x.counts.get(_OVERFLOW_GROUP, 0) + c, x.cap)
                    x.overflow_gen = self._merge_overflow_gen(x.overflow_gen, self._main_gen)
        self._drop_group_key(v, key)

    @staticmethod
    def _append_copy(layers: _Branch, member: object) -> None:
        top, prev_cap = layers[-1], layers[-2].cap if len(layers) >= 2 else 0
        if top.cap == prev_cap + sum(top.counts.values()):
            top.counts[member] = top.counts.get(member, 0) + 1
            top.cap += 1
        else:
            layers.append(_KindlessLayer(top.cap + 1, {member: 1}))

    @staticmethod
    def _contract_member(
        layers: _Branch, member: object, *, max_overflow_gen: int | None = None
    ) -> _Branch | None:
        idx = next(
            (
                i
                for i in range(len(layers) - 1, -1, -1)
                if member in layers[i].counts
                and (
                    max_overflow_gen is None
                    or ((og := layers[i].overflow_gen) is not None and og < max_overflow_gen)
                )
            ),
            -1,
        )
        if idx < 0:
            return None
        cloned = [
            _KindlessLayer(x.cap - (i >= idx), dict(x.counts), x.overflow_gen)
            for i, x in enumerate(layers)
        ]
        counts = cloned[idx].counts
        if counts[member] > 1:
            counts[member] -= 1
        else:
            del counts[member]
            if member is _OVERFLOW_GROUP:
                cloned[idx].overflow_gen = None
        return _RankState._normalize_branch(cloned)

    def _consume_branches(
        self,
        branches: list[_Branch],
        group_idx: int | None,
        remaining: int,
        kind_main: bool | None,
    ) -> list[_Branch]:
        if remaining <= 0:
            return []
        if group_idx is not None:
            learned = self.groups.get(group_idx)
            non_main = kind_main is False or (kind_main is None and learned is False)
            is_main = learned is True or kind_main is True
            primary: object = ~group_idx if learned is True else group_idx
            main_gen = self.main_confirmed_gen.get(group_idx) if learned is True else None
            updated: list[_Branch] = []
            for b in branches:
                if non_main:
                    targets: list[object] = [group_idx]
                else:
                    if any(primary in x.counts for x in b):
                        targets = [primary, _ANON_GROUP]
                        if (
                            is_main
                            and not self._branch_guaranteed(b, primary)
                            and any(_MAIN_GROUP in x.counts for x in b)
                        ):
                            targets.append(_MAIN_GROUP)
                    else:
                        targets = [_ANON_GROUP]
                        if is_main and any(_MAIN_GROUP in x.counts for x in b):
                            targets.append(_MAIN_GROUP)
                        if any(
                            _OVERFLOW_GROUP in x.counts
                            and (
                                main_gen is None
                                or (x.overflow_gen is not None and main_gen > x.overflow_gen)
                            )
                            for x in b
                        ):
                            targets.append(_OVERFLOW_GROUP)
                for t in targets:
                    nxt = self._contract_member(
                        b, t, max_overflow_gen=main_gen if t is _OVERFLOW_GROUP else None
                    )
                    if nxt is not None:
                        updated.append(nxt)
            if updated:
                return self._dedupe_branches(updated)
        shrunk: list[_Branch] = []
        for b in branches:
            cloned = [_KindlessLayer(x.cap, dict(x.counts), x.overflow_gen) for x in b]
            if cloned[-1].cap > remaining:
                self._shrink_layers(cloned, remaining)
            shrunk.append(cloned)
        return self._dedupe_branches(shrunk)

    def record_main(
        self, key: tuple[int, int], *, group_idx: int | None = None, anonymous: bool = False
    ) -> None:
        if branches := self.kindless_layers.get(key):
            member: object = (
                _ANON_GROUP if anonymous else self._prepare_main_member(branches, group_idx)
            )
            for b in branches:
                self._append_copy(b, member)
            if len(branches) > 1:
                self.kindless_layers[key] = self._dedupe_branches(branches)

    def record_kindless(
        self, group_idx: int, key: tuple[int, int], prior_copies: int, prior: _Prior
    ) -> None:
        if not (branches := self.kindless_layers.get(key)):
            if prior_copies:
                branches = self._prior_to_branches(prior, prior_copies)
                for b in branches:
                    self._append_copy(b, group_idx)
            else:
                branches = [[_KindlessLayer(1, {group_idx: 1})]]
            self.kindless_layers[key] = branches
        else:
            if (
                key not in self.kindless_by_group.get(group_idx, ())
                and len(self._branch_groups(branches)) >= KINDLESS_GROUPS_CAP
            ):
                self._evict_overflow_group(key, branches)
            for b in branches:
                self._append_copy(b, group_idx)
        self.kindless_by_group.setdefault(group_idx, set()).add(key)

    def available_kindless(self, group_idx: int, key: tuple[int, int]) -> int:
        bs = self.kindless_layers.get(key, ())
        return max((self._branch_available(b, group_idx) for b in bs), default=0)

    def clear_kindless_group(self, group_idx: int) -> None:
        for key in self.kindless_by_group.pop(group_idx, ()):
            if not (branches := self.kindless_layers.get(key)):
                continue
            old_groups = self._branch_groups(branches)
            dst = self._prepare_main_member(branches, group_idx, promote_existing=True)
            self._move_member(branches, group_idx, dst)
            self._set_branches(key, old_groups, [self._normalize_branch(b) for b in branches])

    def consume_kindless(
        self, group_idx: int | None, key: tuple[int, int], remaining: int, kind_main: bool | None
    ) -> None:
        if not (branches := self.kindless_layers.get(key)):
            return
        old_groups = self._branch_groups(branches)
        updated = self._consume_branches(branches, group_idx, remaining, kind_main)
        self._set_branches(key, old_groups, updated)


class Normalizer:
    """Per-stream normalization: the drop rules, the namespace inheritance and
    the counters, as ``kv_wire::Normalizer`` keeps them. ``hash_check`` names
    the engine hash to recompute per store (one of :data:`HASH_CHECKS`), or
    ``None`` for no verification; an unknown name is logged and ignored."""

    def __init__(self, hash_check: str | None = None) -> None:
        self.ranks: dict[int, _RankState] = {}
        self.counts = Counts()
        self._event_id = 0
        self.hash_check = _hash_check_name(hash_check)

    def _drop(self, reason: str, event_id: int) -> None:
        count = self.counts.dropped.get(reason, 0) + 1
        self.counts.dropped[reason] = count
        if count <= 3:
            logger.debug("KV event %d not forwarded: %s", event_id, reason)

    def _remember_non_main(self, rank: int, event: WireEvent) -> None:
        if (
            not _is_residency_agent(event.ownership)
            and _locality_of(event.locality) is not None
            and event.group_idx is not None
            and _is_valid_group_idx(event.group_idx)
            and event.kv_cache_spec_kind is not None
            and event.kv_cache_spec_kind not in MAIN_ATTENTION_KINDS
        ):
            self.ranks.setdefault(rank, _RankState()).groups.setdefault(event.group_idx, False)

    def _prepass_malformed(self, rank: int, events: list[WireEvent], start: int) -> None:
        for event in events[start:]:
            if event.kind == "AllBlocksCleared" and not _is_residency_agent(event.ownership):
                break
            if event.kind == "malformed":
                self._remember_non_main(rank, event)

    def normalize_batch(
        self, batch: WireBatch, sequence_number: int, dp_rank: int | None = None
    ) -> common_pb2.KvEventBatch:
        """A whole batch as its proto. ``dp_rank`` (the socket's rank) wins over
        the payload's; event ids advance once per event, forwarded or not."""
        rank = batch.dp_rank if dp_rank is None else dp_rank
        proto = common_pb2.KvEventBatch(sequence_number=sequence_number, timestamp=batch.ts)
        if rank is not None:
            proto.dp_rank = rank
        norm_rank = -1 if rank is None else rank
        self._prepass_malformed(norm_rank, batch.events, 0)
        for idx, event in enumerate(batch.events):
            self._event_id += 1
            converted = self.normalize(event, rank, self._event_id)
            if converted is not None:
                proto.events.append(converted)
                if event.kind == "AllBlocksCleared":
                    self._prepass_malformed(norm_rank, batch.events, idx + 1)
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
            logger.debug("KV event %d field unreadable: %s", event_id, event.missing)
            self._drop("malformed", event_id)
            return None
        if event.kind == "AllBlocksCleared":
            if _is_residency_agent(event.ownership):
                self._drop("unsupported_ownership", event_id)
                return None
            self.ranks.pop(rank, None)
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

    def _admit(self, event: WireEvent, rank: int, event_id: int, learn_group: bool):
        """The shared gates: ownership, locality, medium, cache group."""
        if _is_residency_agent(event.ownership):
            self._drop("unsupported_ownership", event_id)
            return None
        locality = _locality_of(event.locality)
        if locality is None:
            self._drop("non_local_locality", event_id)
            return None
        tier = tier_of(event.medium)
        if tier is None:
            self._drop("unknown_medium", event_id)
            return None
        if event.group_idx is not None and not _is_valid_group_idx(event.group_idx):
            self._drop("malformed", event_id)
            return None
        state = self.ranks.get(rank)
        block_hashes = event.block_hashes
        if event.group_idx is not None:
            if event.kv_cache_spec_kind is not None:
                main = event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS
            else:
                # A kind-less event follows its learned group; an unknown
                # group counts as main, as a single-group publisher's does.
                main = state.groups.get(event.group_idx, True) if state is not None else True
            if not main:
                # Forward removals of unknown-group fallback copies (Rust kv_wire does not track).
                matched: list[int] = []
                if (
                    not learn_group
                    and state is not None
                    and (bucket := state.kindless_by_group.get(event.group_idx))
                ):
                    remaining: dict[tuple[int, int], int] = {}
                    for bh in block_hashes:
                        if (key := (tier, bh)) not in bucket:
                            continue
                        if (avail := remaining.get(key)) is None:
                            avail = state.available_kindless(event.group_idx, key)
                        if avail > 0:
                            matched.append(bh)
                            remaining[key] = avail - 1
                if not matched:
                    if event.kv_cache_spec_kind is not None:
                        self.ranks.setdefault(rank, _RankState()).groups.setdefault(
                            event.group_idx, False
                        )
                    self._drop("non_main_attention_group", event_id)
                    return None
                return tier, locality, matched, False
        return tier, locality, block_hashes, True

    def _stored(self, event: WireEvent, rank: int, event_id: int):
        admitted = self._admit(event, rank, event_id, learn_group=True)
        if admitted is None:
            return None
        tier, locality, _, _ = admitted
        if not event.block_hashes or not event.token_ids:
            self._drop("placeholder", event_id)
            return None
        width = event.block_size
        if width <= 0 or width >= 2**31 or len(event.block_hashes) * width != len(event.token_ids):
            self._drop("unaligned_blocks", event_id)
            return None
        seen = set()
        if event.parent_block_hash is not None:
            seen.add(event.parent_block_hash)
        for block_hash in event.block_hashes:
            if block_hash in seen:
                self._drop("self_referencing_hashes", event_id)
                return None
            seen.add(block_hash)

        lora_name = event.lora_name or None
        explicit_salt = event.cache_salt or None
        if explicit_salt is not None:
            cache_salt, salt_inferred, alt_salt = explicit_salt, False, None
        else:
            first_salt, second_salt = _salts_from_extra_keys(event.extra_keys, lora_name)
            salt_inferred = lora_name is None and first_salt is not None
            cache_salt = first_salt
            alt_salt = second_salt if salt_inferred else None
        existing_state = self.ranks.get(rank)
        existing_tier = existing_state.tiers.get(tier) if existing_state is not None else None
        nameless_ns_tier = (
            existing_state.nameless_namespaces.get(tier) if existing_state is not None else None
        )
        parent_unresolved = False
        if (lora_name is None or cache_salt is None) and event.parent_block_hash is not None:
            parent = (
                existing_tier.get(event.parent_block_hash) if existing_tier is not None else None
            )
            if parent is not None:
                parent_ns = parent[0]
            else:
                parent_ns = (
                    nameless_ns_tier.get(event.parent_block_hash) if nameless_ns_tier else None
                )
                if parent_ns is None:
                    parent_unresolved = True
            if parent_ns is not None:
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

        state = self.ranks.setdefault(rank, _RankState())
        if event.group_idx is not None and event.kv_cache_spec_kind is not None:
            newly_main = state.groups.get(event.group_idx) is not True
            state.groups[event.group_idx] = True
            if newly_main:
                state._main_gen += 1
                state.main_confirmed_gen[event.group_idx] = state._main_gen
                state.clear_kindless_group(event.group_idx)
        # Match worker Admission::GroupNameless (apply.rs): nameless non-main stores hold no physical copies.
        track_copies = (
            event.group_idx is not None
            or event.kv_cache_spec_kind is None
            or event.kv_cache_spec_kind in MAIN_ATTENTION_KINDS
        )
        blocks_state = state.tiers.setdefault(tier, {})
        namespace = (lora_name, cache_salt, salt_inferred, alt_salt)
        stored_ns = (
            (lora_name, cache_salt) if (lora_name is not None or cache_salt is not None) else None
        )
        if track_copies:
            parent_missing = (
                tier in _INDEXED_TIERS
                and event.parent_block_hash is not None
                and not any(
                    event.parent_block_hash in state.tiers.get(t, ()) for t in _INDEXED_TIERS
                )
            )
            nameless_digest_tier = state.nameless_digests.get(tier)
            kindless_fallback = (
                event.group_idx is not None
                and event.kv_cache_spec_kind is None
                and event.group_idx not in state.groups
            )
            anon = event.group_idx is None and event.kv_cache_spec_kind is None
            all_seen = True
            for block_hash in event.block_hashes:
                # Match apply.rs:284-292: a missing-parent store only counts already-held hashes.
                if parent_missing and not any(
                    block_hash in state.tiers.get(t, ()) for t in _INDEXED_TIERS
                ):
                    all_seen = False
                    state.set_nameless_namespace(
                        tier,
                        block_hash,
                        stored_ns,
                        salt_inferred=salt_inferred,
                        alt_salt=alt_salt,
                        preserve_existing=parent_unresolved,
                    )
                    continue
                if nameless_ns_tier:
                    nameless_ns_tier.pop(block_hash, None)
                if nameless_digest_tier:
                    nameless_digest_tier.pop(block_hash, None)
                key = (tier, block_hash)
                record = blocks_state.get(block_hash)
                if record is None:
                    all_seen = False
                    prior_copies, new_copies, digest, prev_prior = 0, 1, None, 0
                    ns_to_store = namespace
                else:
                    existing_ns = record[0]
                    ns_to_store = (
                        (namespace[0], namespace[1], False, None)
                        if (namespace[2] and not existing_ns[2] and existing_ns[1] == namespace[1])
                        else namespace
                    )
                    # A second physical copy: the digest stays, one more copy counted.
                    prior_copies, digest, prev_prior = record[2], record[1], record[3]
                    new_copies = min(prior_copies + 1, COPIES_CAP)
                next_prior: _Prior = prev_prior
                if new_copies > prior_copies:
                    if kindless_fallback and event.group_idx is not None:
                        next_prior = 0
                        state.record_kindless(event.group_idx, key, prior_copies, prev_prior)
                    elif key in state.kindless_layers:
                        next_prior = 0
                        state.record_main(key, group_idx=event.group_idx, anonymous=anon)
                    else:
                        next_prior = state._add_prior(
                            prev_prior, prior_copies, new_copies, event.group_idx, anon
                        )
                blocks_state[block_hash] = (ns_to_store, digest, new_copies, next_prior)
            if all_seen:
                self.counts.duplicate_stores += 1
        else:
            for block_hash in event.block_hashes:
                if block_hash not in blocks_state:
                    state.set_nameless_namespace(
                        tier,
                        block_hash,
                        stored_ns,
                        salt_inferred=salt_inferred,
                        alt_salt=alt_salt,
                        preserve_existing=parent_unresolved,
                    )
        if event.bigrams:
            self.counts.bigram_stores += 1
        if self.hash_check is not None:
            self._verify_hashes(
                state,
                tier,
                blocks_state,
                event,
                width,
                lora_name,
                cache_salt,
                store_resident=track_copies,
            )
        self.counts.forwarded_stored += 1
        return stored

    def _removed(self, event: WireEvent, rank: int, event_id: int):
        admitted = self._admit(event, rank, event_id, learn_group=False)
        if admitted is None:
            return None
        tier, locality, block_hashes, main = admitted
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
        state = self.ranks.get(rank)
        if state is not None:
            if event.group_idx is not None and event.kv_cache_spec_kind is not None and not main:
                state.groups.setdefault(event.group_idx, False)
            blocks_state = state.tiers.get(tier)
            nameless_ns = state.nameless_namespaces.get(tier)
            nameless_digests = state.nameless_digests.get(tier)
            kind_main = None if event.kv_cache_spec_kind is None else main
            # One physical copy goes; the record goes with the last.
            for block_hash in block_hashes:
                key = (tier, block_hash)
                remaining_copies = 0
                record = blocks_state.get(block_hash) if blocks_state is not None else None
                if record is None or blocks_state is None:
                    if nameless_ns:
                        nameless_ns.pop(block_hash, None)
                    if nameless_digests:
                        nameless_digests.pop(block_hash, None)
                elif record[2] <= 1:
                    del blocks_state[block_hash]
                else:
                    remaining_copies = record[2] - 1
                    new_prior = (
                        0
                        if key in state.kindless_layers
                        else state._sub_prior(
                            record[3], record[2], remaining_copies, event.group_idx, kind_main
                        )
                    )
                    blocks_state[block_hash] = (
                        record[0],
                        record[1],
                        remaining_copies,
                        new_prior,
                    )
                if key in state.kindless_layers:
                    state.consume_kindless(event.group_idx, key, remaining_copies, kind_main)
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
        # Rust kv_wire drops overflowed lora_id to None and verifies as base-model.
        if check == "vllm-sha256-cbor" and (
            lora_name is not None
            or event.lora_id is not None
            or event.lora_id_overflow
            or event.bigram_words is not None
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
            if store_resident and (record := blocks_state.get(block_hash)) is not None:
                blocks_state[block_hash] = (record[0], digest, record[2], record[3])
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

    def stamped(proto: common_pb2.KvEventBatch) -> common_pb2.KvEventBatch:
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
