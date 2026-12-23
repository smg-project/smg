//! Normalizes the engines' KV-cache event wire format (vLLM and SGLang msgspec batches, tagged maps
//! or legacy positional arrays) into the proto the gateway's per-worker prefix index reads.

use std::{
    borrow::Cow,
    collections::{hash_map::Entry, VecDeque},
    fmt,
    marker::PhantomData,
    mem::size_of,
    sync::Arc,
};

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{
    de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use smg_grpc_client::common_proto::{
    self as common, kv_block_extra_key, kv_cache_event, KvCacheLocality, KvCacheTier,
};
use tracing::{debug, warn};

use crate::{
    engine_hash::{self, Digest32, EngineHash, VllmExtraKey},
    kv_state::COPIES_CAP,
};

/// `int.from_bytes(bytes, "big")` kept to 64 bits: the whole value for the publisher's
/// eight-byte sequence frame, the low 64 bits of a longer hash.
pub(crate) fn low64_big_endian(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0, |value, &byte| (value << 8) | u64::from(byte))
}

/// A positional `[ts, events, dp_rank]` batch. vLLM calls the optional rank `data_parallel_rank`
/// and SGLang `attn_dp_rank`. The caller's codec tolerates later fields.
#[derive(Deserialize)]
pub struct WireBatch {
    pub ts: f64,
    pub events: Vec<WireEvent>,
    #[serde(default)]
    pub dp_rank: Option<i32>,
}

/// vLLM sends the low 64 bits of its digest unsigned, SGLang the high 64 bits signed; a raw digest
/// folds to its last eight bytes big-endian, the integer vLLM would have sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockHash(pub i64);

impl<'de> Deserialize<'de> for BlockHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HashVisitor;

        impl Visitor<'_> for HashVisitor {
            type Value = BlockHash;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a block hash as bytes or an integer")
            }

            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                Ok(BlockHash(low64_big_endian(bytes) as i64))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(BlockHash(value as i64))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(BlockHash(value))
            }
        }

        deserializer.deserialize_any(HashVisitor)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventTail {
    pub medium: Option<Cow<'static, str>>,
    pub group_idx: Option<u32>,
    pub kv_cache_spec_kind: Option<Cow<'static, str>>,
    pub kv_cache_spec_sliding_window: Option<u32>,
    pub locality: Option<Cow<'static, str>>,
    pub ownership: Option<String>,
    pub session_id: Option<String>,
    pub group_mask: Option<u64>,
}

/// Eagle publishers can send `(token, next token)` pairs instead of plain IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WireTokens {
    Ids(Vec<u32>),
    Bigrams(Vec<(u32, u32)>),
}

impl WireTokens {
    fn is_empty(&self) -> bool {
        match self {
            Self::Ids(ids) => ids.is_empty(),
            Self::Bigrams(pairs) => pairs.is_empty(),
        }
    }
}

/// One entry of vLLM's untagged per-block `extra_keys`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtraKey {
    Text(String),
    Number(i64),
    Blob(Vec<u8>),
    Multimodal {
        identifier: String,
        offset: i64,
    },
    /// Keep an unmodeled item as a marker to preserve the per-block key count.
    Opaque,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WireStored {
    pub block_hashes: Vec<BlockHash>,
    pub parent_block_hash: Option<BlockHash>,
    pub token_ids: WireTokens,
    pub block_size: i64,
    pub lora_id: Option<i64>,
    pub lora_name: Option<String>,
    pub cache_salt: Option<String>,
    pub extra_keys: Option<Vec<Option<Vec<ExtraKey>>>>,
    pub tail: EventTail,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WireRemoved {
    pub block_hashes: Vec<BlockHash>,
    pub tail: EventTail,
}

#[derive(Clone, Debug, PartialEq)]
pub enum WireEvent {
    BlockStored(WireStored),
    BlockRemoved(WireRemoved),
    AllBlocksCleared {
        ownership: Option<String>,
    },
    /// Skip an unsupported type without losing the batch's other events.
    Unknown,
    /// Skip just this event when the named field is missing or unreadable.
    Malformed(&'static str),
    /// Skip a malformed store while keeping its decoded hashes and tail metadata so group learning
    /// and omitted-parent tracking stay consistent.
    MalformedStored {
        field: &'static str,
        block_hashes: Vec<BlockHash>,
        tail: EventTail,
    },
    /// Skip a malformed removal while keeping its decoded tail metadata.
    MalformedRemoved {
        field: &'static str,
        tail: EventTail,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Loose {
    Nil,
    Unsigned(u64),
    Signed(i64),
    Text(Cow<'static, str>),
    Bytes(Vec<u8>),
    Other,
}

impl<'de> Deserialize<'de> for Loose {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct LooseVisitor;

        impl<'de> Visitor<'de> for LooseVisitor {
            type Value = Loose;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a scalar, bytes, string, array or nil")
            }

            fn visit_unit<E: de::Error>(self) -> Result<Loose, E> {
                Ok(Loose::Nil)
            }

            fn visit_none<E: de::Error>(self) -> Result<Loose, E> {
                Ok(Loose::Nil)
            }

            fn visit_some<D2: Deserializer<'de>>(
                self,
                deserializer: D2,
            ) -> Result<Loose, D2::Error> {
                Loose::deserialize(deserializer)
            }

            fn visit_bool<E: de::Error>(self, _value: bool) -> Result<Loose, E> {
                Ok(Loose::Other)
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Loose, E> {
                Ok(Loose::Unsigned(value))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Loose, E> {
                Ok(if value >= 0 {
                    Loose::Unsigned(value as u64)
                } else {
                    Loose::Signed(value)
                })
            }

            fn visit_f64<E: de::Error>(self, _value: f64) -> Result<Loose, E> {
                Ok(Loose::Other)
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Loose, E> {
                Ok(Loose::Text(intern_str(value)))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<Loose, E> {
                Ok(Loose::Text(Cow::Owned(value)))
            }

            fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Loose, E> {
                Ok(Loose::Bytes(value.to_vec()))
            }

            fn visit_byte_buf<E: de::Error>(self, value: Vec<u8>) -> Result<Loose, E> {
                Ok(Loose::Bytes(value))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Loose, A::Error> {
                drain_seq(&mut seq)?;
                Ok(Loose::Other)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Loose, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Loose::Other)
            }
        }

        deserializer.deserialize_any(LooseVisitor)
    }
}

impl Loose {
    fn cow_text(self) -> Option<Cow<'static, str>> {
        match self {
            Loose::Text(text) => Some(text),
            _ => None,
        }
    }

    fn text(self) -> Option<String> {
        self.cow_text().map(Cow::into_owned)
    }

    fn unsigned32(self) -> Option<u32> {
        match self {
            Loose::Unsigned(value) => u32::try_from(value).ok(),
            _ => None,
        }
    }

    fn unsigned64(self) -> Option<u64> {
        match self {
            Loose::Unsigned(value) => Some(value),
            _ => None,
        }
    }

    fn signed(self) -> Option<i64> {
        match self {
            Loose::Unsigned(value) => i64::try_from(value).ok(),
            Loose::Signed(value) => Some(value),
            _ => None,
        }
    }

    fn block_hash(&self) -> Option<BlockHash> {
        match self {
            Loose::Unsigned(value) => Some(BlockHash(*value as i64)),
            Loose::Signed(value) => Some(BlockHash(*value)),
            Loose::Bytes(bytes) => Some(BlockHash(low64_big_endian(bytes) as i64)),
            _ => None,
        }
    }
}

fn drain_seq<'de, A: SeqAccess<'de>>(seq: &mut A) -> Result<(), A::Error> {
    while seq.next_element::<IgnoredAny>()?.is_some() {}
    Ok(())
}

fn prealloc<T>(hint: Option<usize>) -> usize {
    hint.unwrap_or(0).min((1 << 20) / size_of::<T>().max(1))
}

fn intern_str(value: &str) -> Cow<'static, str> {
    "GPU|full_attention|BlockStored|BlockRemoved|AllBlocksCleared|CPU|CPU_PINNED|DEVICE|LOCAL|REMOTE|sliding_window|mla_attention|sink_full_attention|mamba|CPU_TIER1|CPU_TIER2|DISK|NVME|STORAGE|EXTERNAL|NETWORK|SHARED"
        .split('|')
        .find(|&known| known == value)
        .map_or_else(|| Cow::Owned(value.to_owned()), Cow::Borrowed)
}

fn read_pair<'de, A: SeqAccess<'de>>(seq: &mut A) -> Result<Option<(Loose, Loose)>, A::Error> {
    match seq.next_element()? {
        Some(a) => match seq.next_element()? {
            Some(b) if seq.next_element::<IgnoredAny>()?.is_none() => Ok(Some((a, b))),
            Some(_) => drain_seq(seq).map(|()| None),
            None => Ok(None),
        },
        None => Ok(None),
    }
}

enum Raw<'a> {
    U(u64),
    I(i64),
    S(&'a str),
    B(&'a [u8]),
}

trait DecodeField {
    type Out: Default;
    fn atom(_: Raw<'_>) -> Self::Out {
        Self::Out::default()
    }
    fn seq<'de, A: SeqAccess<'de>>(seq: &mut A) -> Result<Self::Out, A::Error> {
        drain_seq(seq).map(|()| Self::Out::default())
    }
}

struct Any<F: DecodeField>(F::Out);

macro_rules! any_visits {
    ($($fn:ident($($a:ident: $t:ty)?) => $e:expr;)*) => {
        $(fn $fn<E: de::Error>(self $(, $a: $t)?) -> Result<Self::Value, E> { Ok(Any($e)) })*
    };
}

impl<'de, F: DecodeField> Deserialize<'de> for Any<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V<F>(PhantomData<F>);
        impl<'de, F: DecodeField> Visitor<'de> for V<F> {
            type Value = Any<F>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a KV event field")
            }
            any_visits! {
                visit_unit() => F::Out::default(); visit_none() => F::Out::default();
                visit_f64(_v: f64) => F::Out::default(); visit_bytes(v: &[u8]) => F::atom(Raw::B(v));
                visit_u64(v: u64) => F::atom(Raw::U(v)); visit_str(v: &str) => F::atom(Raw::S(v));
                visit_i64(v: i64) => F::atom(if v >= 0 { Raw::U(v as u64) } else { Raw::I(v) });
                visit_bool(_v: bool) => F::Out::default();
            }
            fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
                Any::deserialize(d)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                F::seq(&mut seq).map(Any)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Any(F::Out::default()))
            }
        }
        deserializer.deserialize_any(V(PhantomData))
    }
}

macro_rules! decode_seq {
    ($($name:ident => $out:ty, |$seq:ident| $body:block)*) => {$(
        struct $name;
        impl DecodeField for $name {
            type Out = Option<$out>;
            fn seq<'de, A: SeqAccess<'de>>($seq: &mut A) -> Result<Self::Out, A::Error> $body
        }
    )*};
}

enum TokenElem {
    Id(u32),
    Bigram(u32, u32),
}

impl DecodeField for TokenElem {
    type Out = Option<Self>;
    fn atom(raw: Raw<'_>) -> Self::Out {
        match raw {
            Raw::U(v) => u32::try_from(v).ok().map(Self::Id),
            _ => None,
        }
    }
    fn seq<'de, A: SeqAccess<'de>>(seq: &mut A) -> Result<Self::Out, A::Error> {
        Ok(read_pair(seq)?.and_then(|(a, b)| Some(Self::Bigram(a.unsigned32()?, b.unsigned32()?))))
    }
}

struct KeyElem;

impl DecodeField for KeyElem {
    type Out = Option<ExtraKey>;
    fn atom(raw: Raw<'_>) -> Self::Out {
        Some(match raw {
            Raw::S(s) => ExtraKey::Text(s.to_owned()),
            Raw::U(v) => i64::try_from(v).map_or(ExtraKey::Opaque, ExtraKey::Number),
            Raw::I(v) => ExtraKey::Number(v),
            Raw::B(b) => ExtraKey::Blob(b.to_vec()),
        })
    }
    fn seq<'de, A: SeqAccess<'de>>(seq: &mut A) -> Result<Self::Out, A::Error> {
        Ok(read_pair(seq)?.and_then(|(a, b)| {
            let offset = b.signed()?;
            let identifier = a.text()?;
            Some(ExtraKey::Multimodal { identifier, offset })
        }))
    }
}

decode_seq! {
    Hashes => Vec<BlockHash>, |seq| {
        let mut out = Vec::with_capacity(prealloc::<BlockHash>(seq.size_hint()));
        while let Some(item) = seq.next_element::<Loose>()? {
            match item.block_hash() {
                Some(hash) => out.push(hash),
                None => return drain_seq(seq).map(|()| None),
            }
        }
        Ok(Some(out))
    }
    Tokens => WireTokens, |seq| {
        let (hint, mut out) = (seq.size_hint(), WireTokens::Ids(Vec::new()));
        let cap = prealloc::<u32>(hint);
        while let Some(Any(elem)) = seq.next_element::<Any<TokenElem>>()? {
            match (elem, &mut out) {
                (Some(TokenElem::Id(id)), WireTokens::Ids(v)) => {
                    v.reserve(if v.is_empty() { cap } else { 0 });
                    v.push(id);
                }
                (Some(TokenElem::Bigram(a, b)), WireTokens::Bigrams(v)) => v.push((a, b)),
                (Some(TokenElem::Bigram(a, b)), WireTokens::Ids(v)) if v.is_empty() => {
                    let mut p = Vec::with_capacity(prealloc::<(u32, u32)>(hint));
                    p.push((a, b));
                    out = WireTokens::Bigrams(p);
                }
                _ => return drain_seq(seq).map(|()| None),
            }
        }
        Ok(Some(out))
    }
    BlockKeys => Vec<ExtraKey>, |seq| {
        let mut out = Vec::with_capacity(prealloc::<ExtraKey>(seq.size_hint()));
        while let Some(Any(key)) = seq.next_element::<Any<KeyElem>>()? {
            out.push(key.unwrap_or(ExtraKey::Opaque));
        }
        Ok(Some(out))
    }
    Keys => Vec<Option<Vec<ExtraKey>>>, |seq| {
        let mut out = Vec::with_capacity(prealloc::<Option<Vec<ExtraKey>>>(seq.size_hint()));
        while let Some(Any(keys)) = seq.next_element::<Any<BlockKeys>>()? {
            out.push(keys);
        }
        Ok(Some(out))
    }
}

struct EventTag(Cow<'static, str>);

impl<'de> Deserialize<'de> for EventTag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = EventTag;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an event tag")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<EventTag, E> {
                Ok(EventTag(intern_str(v)))
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<EventTag, E> {
                std::str::from_utf8(v)
                    .map(|s| EventTag(intern_str(s)))
                    .map_err(|_| E::invalid_value(de::Unexpected::Bytes(v), &self))
            }
        }
        deserializer.deserialize_string(V)
    }
}

/// Collect fields before dispatch because `type` can appear anywhere in a map.
#[derive(Default)]
struct Fields {
    event_type: Option<Cow<'static, str>>,
    block_hashes: Option<Vec<BlockHash>>,
    parent_block_hash: Option<Loose>,
    token_ids: Option<WireTokens>,
    block_size: Option<Loose>,
    lora_id: Option<Loose>,
    lora_name: Option<Loose>,
    cache_salt: Option<Loose>,
    extra_keys: Option<Vec<Option<Vec<ExtraKey>>>>,
    tail: [Option<Loose>; 8],
}

const TAIL_KEYS: [&str; 8] = [
    "medium",
    "group_idx",
    "kv_cache_spec_kind",
    "kv_cache_spec_sliding_window",
    "locality",
    "ownership",
    "session_id",
    "group_mask",
];

fn tail_from(slots: [Option<Loose>; 8]) -> EventTail {
    let [medium, group_idx, kind, sliding, locality, ownership, session_id, group_mask] = slots;
    let group_idx = match group_idx {
        None | Some(Loose::Nil) => None,
        // `kv_state::LiveState::lane_of` maps non-main groups to `group_idx + 1` in `u32`, so
        // `u32::MAX` is never valid and marks any unreadable/out-of-range group for `admit`.
        Some(raw) => Some(raw.unsigned32().unwrap_or(u32::MAX)),
    };
    EventTail {
        medium: medium.and_then(Loose::cow_text),
        group_idx,
        kv_cache_spec_kind: kind.and_then(Loose::cow_text),
        kv_cache_spec_sliding_window: sliding.and_then(Loose::unsigned32),
        locality: locality.and_then(Loose::cow_text),
        ownership: ownership.and_then(Loose::text),
        session_id: session_id.and_then(Loose::text),
        group_mask: group_mask.and_then(Loose::unsigned64),
    }
}

impl Fields {
    fn into_event(self) -> WireEvent {
        let Some(event_type) = self.event_type else {
            return WireEvent::Malformed("type");
        };
        let bad_store = |field, block_hashes, tail| WireEvent::MalformedStored {
            field,
            block_hashes,
            tail,
        };
        let bad_remove = |field, tail| WireEvent::MalformedRemoved { field, tail };
        match event_type.as_ref() {
            "BlockStored" => {
                let tail = tail_from(self.tail);
                let Some(block_hashes) = self.block_hashes else {
                    return bad_store("block_hashes", Vec::new(), tail);
                };
                let Some(token_ids) = self.token_ids else {
                    return bad_store("token_ids", block_hashes, tail);
                };
                let Some(block_size) = self.block_size.and_then(Loose::signed) else {
                    return bad_store("block_size", block_hashes, tail);
                };
                let Some(parent_block_hash) = (match self.parent_block_hash {
                    None | Some(Loose::Nil) => Some(None),
                    Some(hash) => hash.block_hash().map(Some),
                }) else {
                    return bad_store("parent_block_hash", block_hashes, tail);
                };
                WireEvent::BlockStored(WireStored {
                    block_hashes,
                    parent_block_hash,
                    token_ids,
                    block_size,
                    lora_id: self.lora_id.and_then(Loose::signed),
                    lora_name: self.lora_name.and_then(Loose::text),
                    cache_salt: self.cache_salt.and_then(Loose::text),
                    extra_keys: self.extra_keys,
                    tail,
                })
            }
            "BlockRemoved" => {
                let tail = tail_from(self.tail);
                let Some(block_hashes) = self.block_hashes else {
                    return bad_remove("block_hashes", tail);
                };
                WireEvent::BlockRemoved(WireRemoved { block_hashes, tail })
            }
            "AllBlocksCleared" => {
                let [_, _, _, _, _, ownership, _, _] = self.tail;
                WireEvent::AllBlocksCleared {
                    ownership: ownership.and_then(Loose::text),
                }
            }
            _ => WireEvent::Unknown,
        }
    }
}

enum MapKey {
    Type,
    BlockHashes,
    ParentBlockHash,
    TokenIds,
    BlockSize,
    LoraId,
    LoraName,
    CacheSalt,
    ExtraKeys,
    Tail(usize),
    Other,
}

impl<'de> Deserialize<'de> for MapKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = MapKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_str<E: de::Error>(self, key: &str) -> Result<MapKey, E> {
                Ok(match key {
                    "type" => MapKey::Type,
                    "block_hashes" => MapKey::BlockHashes,
                    "parent_block_hash" => MapKey::ParentBlockHash,
                    "token_ids" => MapKey::TokenIds,
                    "block_size" => MapKey::BlockSize,
                    "lora_id" => MapKey::LoraId,
                    "lora_name" => MapKey::LoraName,
                    "cache_salt" => MapKey::CacheSalt,
                    "extra_keys" => MapKey::ExtraKeys,
                    other => TAIL_KEYS
                        .iter()
                        .position(|name| *name == other)
                        .map_or(MapKey::Other, MapKey::Tail),
                })
            }

            fn visit_bytes<E: de::Error>(self, key: &[u8]) -> Result<MapKey, E> {
                match std::str::from_utf8(key) {
                    Ok(key) => self.visit_str(key),
                    Err(_) => Err(E::invalid_value(de::Unexpected::Bytes(key), &self)),
                }
            }
        }

        deserializer.deserialize_string(KeyVisitor)
    }
}

impl<'de> Deserialize<'de> for WireEvent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EventVisitor;

        impl<'de> Visitor<'de> for EventVisitor {
            type Value = WireEvent;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a KV cache event as a tagged map or a tag-first array")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<WireEvent, A::Error> {
                let mut fields = Fields::default();
                while let Some(key) = map.next_key::<MapKey>()? {
                    match key {
                        MapKey::Type => fields.event_type = map.next_value::<Loose>()?.cow_text(),
                        MapKey::BlockHashes => {
                            fields.block_hashes = map.next_value::<Any<Hashes>>()?.0;
                        }
                        MapKey::ParentBlockHash => {
                            fields.parent_block_hash = Some(map.next_value()?);
                        }
                        MapKey::TokenIds => fields.token_ids = map.next_value::<Any<Tokens>>()?.0,
                        MapKey::BlockSize => fields.block_size = Some(map.next_value()?),
                        MapKey::LoraId => fields.lora_id = Some(map.next_value()?),
                        MapKey::LoraName => fields.lora_name = Some(map.next_value()?),
                        MapKey::CacheSalt => fields.cache_salt = Some(map.next_value()?),
                        MapKey::ExtraKeys => fields.extra_keys = map.next_value::<Any<Keys>>()?.0,
                        MapKey::Tail(slot) => fields.tail[slot] = Some(map.next_value()?),
                        MapKey::Other => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(fields.into_event())
            }

            /// Follows vLLM's msgspec field order; legacy SGLang arrays put `cache_salt` in vLLM's
            /// `lora_name` slot, where the two are indistinguishable.
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<WireEvent, A::Error> {
                let EventTag(tag) = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &"an event tag"))?;
                let mut fields = Fields::default();
                match tag.as_ref() {
                    "BlockStored" => {
                        fields.block_hashes = seq.next_element::<Any<Hashes>>()?.and_then(|v| v.0);
                        fields.parent_block_hash = seq.next_element()?;
                        fields.token_ids = seq.next_element::<Any<Tokens>>()?.and_then(|v| v.0);
                        fields.block_size = seq.next_element()?;
                        fields.lora_id = seq.next_element()?;
                        fields.tail[0] = seq.next_element()?;
                        fields.lora_name = seq.next_element()?;
                        fields.extra_keys = seq.next_element::<Any<Keys>>()?.and_then(|v| v.0);
                        for tail in &mut fields.tail[1..=7] {
                            *tail = seq.next_element()?;
                        }
                    }
                    "BlockRemoved" => {
                        fields.block_hashes = seq.next_element::<Any<Hashes>>()?.and_then(|v| v.0);
                        for slot in [0, 1, 4, 5, 7] {
                            fields.tail[slot] = seq.next_element()?;
                        }
                    }
                    "AllBlocksCleared" => {
                        fields.tail[5] = seq.next_element()?;
                    }
                    _ => {}
                }
                fields.event_type = Some(tag);
                drain_seq(&mut seq)?;
                Ok(fields.into_event())
            }
        }

        deserializer.deserialize_any(EventVisitor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DropReason {
    UnknownType,
    UnsupportedOwnership,
    NonLocalLocality,
    UnknownMedium,
    NonMainAttentionGroup,
    UnalignedBlocks,
    SelfReferencingHashes,
    /// An empty store hash list or, on a lane expecting tokens, a tokenless offload chunk key.
    Placeholder,
    Malformed,
    DroppedParent,
    SuppressedCopy,
}

impl DropReason {
    pub const ALL: [Self; 11] = [
        Self::UnknownType,
        Self::UnsupportedOwnership,
        Self::NonLocalLocality,
        Self::UnknownMedium,
        Self::NonMainAttentionGroup,
        Self::UnalignedBlocks,
        Self::SelfReferencingHashes,
        Self::Placeholder,
        Self::Malformed,
        Self::DroppedParent,
        Self::SuppressedCopy,
    ];
    pub const COUNT: usize = Self::ALL.len();

    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnknownType => "unknown_type",
            Self::UnsupportedOwnership => "unsupported_ownership",
            Self::NonLocalLocality => "non_local_locality",
            Self::UnknownMedium => "unknown_medium",
            Self::NonMainAttentionGroup => "non_main_attention_group",
            Self::UnalignedBlocks => "unaligned_blocks",
            Self::SelfReferencingHashes => "self_referencing_hashes",
            Self::Placeholder => "placeholder",
            Self::Malformed => "malformed",
            Self::DroppedParent => "dropped_parent",
            Self::SuppressedCopy => "suppressed_copy",
        }
    }
}

struct DroppedByReason<'a>(&'a [u64; DropReason::COUNT]);

impl fmt::Debug for DroppedByReason<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for reason in DropReason::ALL {
            let count = self.0[reason as usize];
            if count != 0 {
                map.entry(&reason.as_str(), &count);
            }
        }
        map.finish()
    }
}

/// What one stream has forwarded and dropped, by reason.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Counts {
    pub forwarded_stored: u64,
    pub forwarded_removed: u64,
    pub forwarded_cleared: u64,
    pub duplicate_stores: u64,
    pub bigram_stores: u64,
    pub hash_checked: u64,
    pub hash_mismatch: u64,
    pub hash_unverifiable: u64,
    pub window_only_stores: u64,
    pub tail_aligned_stores: u64,
    pub group_stores: u64,
    pub group_removals: u64,
    pub dropped: [u64; DropReason::COUNT],
}

impl fmt::Debug for Counts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            forwarded_stored,
            forwarded_removed,
            forwarded_cleared,
            duplicate_stores,
            bigram_stores,
            hash_checked,
            hash_mismatch,
            hash_unverifiable,
            window_only_stores,
            tail_aligned_stores,
            group_stores,
            group_removals,
            dropped,
        } = self;
        f.debug_struct("Counts")
            .field("forwarded_stored", forwarded_stored)
            .field("forwarded_removed", forwarded_removed)
            .field("forwarded_cleared", forwarded_cleared)
            .field("duplicate_stores", duplicate_stores)
            .field("bigram_stores", bigram_stores)
            .field("hash_checked", hash_checked)
            .field("hash_mismatch", hash_mismatch)
            .field("hash_unverifiable", hash_unverifiable)
            .field("window_only_stores", window_only_stores)
            .field("tail_aligned_stores", tail_aligned_stores)
            .field("group_stores", group_stores)
            .field("group_removals", group_removals)
            .field("dropped", &DroppedByReason(dropped))
            .finish()
    }
}

impl Counts {
    pub fn dropped(&self, reason: DropReason) -> u64 {
        self.dropped[reason as usize]
    }

    pub fn add(&mut self, other: &Counts) {
        self.forwarded_stored += other.forwarded_stored;
        self.forwarded_removed += other.forwarded_removed;
        self.forwarded_cleared += other.forwarded_cleared;
        self.duplicate_stores += other.duplicate_stores;
        self.bigram_stores += other.bigram_stores;
        self.hash_checked += other.hash_checked;
        self.hash_mismatch += other.hash_mismatch;
        self.hash_unverifiable += other.hash_unverifiable;
        self.window_only_stores += other.window_only_stores;
        self.tail_aligned_stores += other.tail_aligned_stores;
        self.group_stores += other.group_stores;
        self.group_removals += other.group_removals;
        for (slot, count) in self.dropped.iter_mut().zip(other.dropped) {
            *slot += count;
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Namespace {
    pub lora_name: Option<String>,
    pub cache_salt: Option<String>,
}

impl Namespace {
    fn is_empty(&self) -> bool {
        self.lora_name.is_none() && self.cache_salt.is_none()
    }
}

/// Per-rank, per-tier cap on dropped block hashes tracked so descendants are not re-rooted.
pub const OMITTED_BLOCKS_CAP: usize = 65_536;

#[derive(Clone, Copy)]
struct OmittedEntry {
    generation: u64,
    omitted: bool,
    suppressed: u8,
}

#[derive(Default)]
struct OmittedBlocks {
    entries: FxHashMap<i64, OmittedEntry>,
    order: VecDeque<(i64, u64)>,
    next_gen: u64,
}

impl OmittedBlocks {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn upsert(
        &mut self,
        hash: i64,
        cap: usize,
        mark_omitted: bool,
        add_suppressed: u8,
        max_suppressed: u8,
    ) {
        if cap == 0 {
            return;
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        let generation = self.next_gen;
        let existed = if let Some(entry) = self.entries.get_mut(&hash) {
            entry.generation = generation;
            entry.omitted |= mark_omitted;
            entry.suppressed = entry
                .suppressed
                .saturating_add(add_suppressed)
                .min(max_suppressed);
            if !entry.omitted && entry.suppressed == 0 {
                self.prune(hash, true);
                return;
            }
            true
        } else {
            let suppressed = add_suppressed.min(max_suppressed);
            if !mark_omitted && suppressed == 0 {
                return;
            }
            self.entries.insert(
                hash,
                OmittedEntry {
                    generation,
                    omitted: mark_omitted,
                    suppressed,
                },
            );
            false
        };
        self.order.push_back((hash, generation));
        if !existed && self.entries.len() > cap {
            while let Some((oldest_hash, oldest_gen)) = self.order.pop_front() {
                if self.entries.get(&oldest_hash).map(|e| e.generation) == Some(oldest_gen) {
                    self.entries.remove(&oldest_hash);
                    break;
                }
            }
        }
        if self.order.len() >= cap.saturating_mul(2) {
            self.order.retain(|&(queued, queued_gen)| {
                self.entries.get(&queued).map(|e| e.generation) == Some(queued_gen)
            });
        }
    }

    fn contains(&self, hash: i64) -> bool {
        self.entries.get(&hash).is_some_and(|entry| entry.omitted)
    }

    fn contains_and_touch(&mut self, hash: i64, cap: usize) -> bool {
        if !self.contains(hash) {
            return false;
        }
        self.insert(hash, cap);
        true
    }

    fn insert(&mut self, hash: i64, cap: usize) {
        self.upsert(hash, cap, true, 0, COPIES_CAP_U8);
    }

    fn prune(&mut self, hash: i64, drop_entry: bool) {
        if drop_entry && self.entries.remove(&hash).is_some() && self.entries.is_empty() {
            self.order.clear();
        }
    }

    fn clear_omitted(&mut self, hash: i64, max_suppressed: u8) {
        let drop_entry = self.entries.get_mut(&hash).is_some_and(|entry| {
            entry.omitted = false;
            entry.suppressed = entry.suppressed.min(max_suppressed);
            entry.suppressed == 0
        });
        self.prune(hash, drop_entry);
    }

    fn cap_suppressed(&mut self, hash: i64, max_suppressed: u8) {
        let drop_entry = self.entries.get_mut(&hash).is_some_and(|entry| {
            entry.suppressed = entry.suppressed.min(max_suppressed);
            !entry.omitted && entry.suppressed == 0
        });
        self.prune(hash, drop_entry);
    }

    fn drain_into(
        mut self,
        dst: &mut OmittedBlocks,
        dst_copies: Option<&FxHashMap<i64, u8>>,
        cap: usize,
    ) {
        if cap == 0 || self.entries.is_empty() {
            return;
        }
        while let Some((hash, generation)) = self.order.pop_front() {
            if self.entries.get(&hash).map(|e| e.generation) == Some(generation) {
                if let Some(entry) = self.entries.remove(&hash) {
                    let live_copies = dst_copies
                        .and_then(|copies| copies.get(&hash).copied())
                        .unwrap_or(0);
                    let max_suppressed = COPIES_CAP_U8.saturating_sub(live_copies);
                    let mark_omitted = entry.omitted && live_copies == 0;
                    dst.upsert(hash, cap, mark_omitted, entry.suppressed, max_suppressed);
                }
            }
        }
    }

    #[cfg(test)]
    fn remove(&mut self, hash: i64) {
        self.clear_omitted(hash, COPIES_CAP_U8);
    }

    fn has_suppressed(&self, hash: i64) -> bool {
        self.entries
            .get(&hash)
            .is_some_and(|entry| entry.suppressed > 0)
    }

    fn take_suppressed(&mut self, hash: i64) -> bool {
        let (taken, drop_entry) = match self.entries.get_mut(&hash) {
            Some(entry) if entry.suppressed > 0 => {
                entry.suppressed -= 1;
                (true, !entry.omitted && entry.suppressed == 0)
            }
            _ => (false, false),
        };
        self.prune(hash, drop_entry);
        taken
    }
}

const KINDLESS_GROUPS_CAP: usize = COPIES_CAP as usize * 2;
const NAMELESS_PARENT_CAP: usize = 256;
const GAP_PARENT_CAP: usize = 4_096;

struct BoundedCache<V, const CAP: usize = NAMELESS_PARENT_CAP> {
    entries: FxHashMap<i64, (u64, V)>,
    order: VecDeque<(i64, u64)>,
    next_gen: u64,
}

impl<V, const CAP: usize> Default for BoundedCache<V, CAP> {
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            order: VecDeque::new(),
            next_gen: 0,
        }
    }
}

impl<V, const CAP: usize> BoundedCache<V, CAP> {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get(&self, hash: i64) -> Option<&V> {
        self.entries.get(&hash).map(|(_, value)| value)
    }

    fn remove(&mut self, hash: i64) {
        self.entries.remove(&hash);
        if self.entries.is_empty() {
            self.order.clear();
        }
    }

    fn insert(&mut self, hash: i64, value: V) {
        if let Some((_, cur)) = self.entries.get_mut(&hash) {
            *cur = value;
            return;
        }
        self.next_gen = self.next_gen.wrapping_add(1);
        let generation = self.next_gen;
        self.entries.insert(hash, (generation, value));
        self.order.push_back((hash, generation));
        while self.entries.len() > CAP {
            let Some((old_hash, old_gen)) = self.order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&old_hash)
                .is_some_and(|&(cur_gen, _)| cur_gen == old_gen)
            {
                self.entries.remove(&old_hash);
            }
        }
        if self.order.len() > CAP * 2 {
            self.order.retain(|&(h, g)| {
                self.entries
                    .get(&h)
                    .is_some_and(|&(cur_gen, _)| cur_gen == g)
            });
        }
    }
}

/// Bounded per-hash fallback credits split into prefix-budget eras (strictly increasing `budget`
/// up to `copies`, capped at `KINDLESS_GROUPS_CAP` total `(group, kindless, explicit)` slots).
/// `windows` counts shadowed group-lane copies taken first by `take_kindless(.., true)` as `false`.
#[derive(Default)]
struct KindlessEntry {
    eras: Vec<KindlessEra>,
    windows: Vec<(u32, u8)>,
}

struct KindlessEra {
    budget: u8,
    sealed: bool,
    groups: Vec<(u32, u8, u8)>,
}

impl KindlessEntry {
    fn has_kindless_group(&self, group: u32) -> bool {
        self.eras
            .iter()
            .any(|era| era.groups.iter().any(|&(g, k, _)| g == group && k > 0))
    }

    fn has_any_kindless(&self) -> bool {
        self.eras
            .iter()
            .any(|era| era.groups.iter().any(|&(_, k, _)| k > 0))
    }

    fn normalize(&mut self) {
        self.eras
            .retain(|era| era.budget > 0 && !era.groups.is_empty());
        let mut i = 0;
        while i < self.eras.len() {
            let b = self.eras[i].budget;
            for (_, k, e) in &mut self.eras[i].groups {
                *k = (*k).min(b);
                *e = (*e).min(b);
            }
            if i + 1 < self.eras.len() && self.eras[i].budget == self.eras[i + 1].budget {
                let next = self.eras.remove(i + 1);
                let cur = &mut self.eras[i];
                cur.sealed |= next.sealed;
                for (g, k, e) in next.groups {
                    match cur.groups.iter_mut().find(|(cg, _, _)| *cg == g) {
                        Some((_, ck, ce)) => {
                            *ck = ck.saturating_add(k).min(b);
                            *ce = ce.saturating_add(e).min(b);
                        }
                        None => cur.groups.push((g, k.min(b), e.min(b))),
                    }
                }
                continue;
            }
            i += 1;
        }
        let eras = &self.eras;
        self.windows.retain(|&(g, _)| {
            eras.iter()
                .any(|era| era.groups.iter().any(|&(eg, k, _)| eg == g && k > 0))
        });
    }
}

struct CachedNamespace {
    lora_name: Option<String>,
    cache_salt: Option<String>,
    /// `cache_salt` came from extra keys, whose first text key is vLLM's LoRA name when
    /// `lora_name` is omitted; a later matching LoRA name falls back to `alt_salt`.
    salt_inferred: bool,
    alt_salt: Option<String>,
}

fn merge_nameless_namespace(
    existing: &CachedNamespace,
    ns: &CachedNamespace,
) -> Arc<CachedNamespace> {
    let lora_name = ns.lora_name.clone().or_else(|| existing.lora_name.clone());
    let (ns_salt, ns_inferred, ns_alt) =
        if ns.salt_inferred && ns.cache_salt.is_some() && ns.cache_salt == lora_name {
            (ns.alt_salt.clone(), false, None)
        } else {
            let inferred = ns.salt_inferred && lora_name.is_none();
            (
                ns.cache_salt.clone(),
                inferred,
                inferred.then(|| ns.alt_salt.clone()).flatten(),
            )
        };
    let (cache_salt, salt_inferred, alt_salt) =
        if ns.salt_inferred && !existing.salt_inferred && existing.cache_salt.is_some() {
            (existing.cache_salt.clone(), false, None)
        } else if ns_salt.is_some() {
            if ns_inferred && existing.salt_inferred && existing.cache_salt == ns_salt {
                (ns_salt, true, ns_alt.or_else(|| existing.alt_salt.clone()))
            } else {
                (ns_salt, ns_inferred, ns_alt)
            }
        } else if existing.salt_inferred
            && existing.cache_salt.is_some()
            && existing.cache_salt == lora_name
        {
            (existing.alt_salt.clone(), false, None)
        } else {
            let inferred =
                existing.salt_inferred && lora_name.is_none() && existing.cache_salt.is_some();
            (
                existing.cache_salt.clone(),
                inferred,
                inferred.then(|| existing.alt_salt.clone()).flatten(),
            )
        };
    Arc::new(CachedNamespace {
        lora_name,
        cache_salt,
        salt_inferred,
        alt_salt,
    })
}

#[derive(Default)]
struct TierState {
    copies: FxHashMap<i64, u8>,
    namespaces: FxHashMap<i64, Arc<CachedNamespace>>,
    digests: FxHashMap<i64, Digest32>,
    omitted: OmittedBlocks,
    kindless_copies: FxHashMap<i64, KindlessEntry>,
    nameless_namespaces: BoundedCache<Arc<CachedNamespace>>,
    nameless_digests: BoundedCache<Digest32>,
    gap_namespaces: BoundedCache<Arc<CachedNamespace>, GAP_PARENT_CAP>,
    gap_digests: BoundedCache<Digest32, GAP_PARENT_CAP>,
    /// `(source group, hash)` kind-less main copies `show_main` moved to the sole window-signal
    /// group, or `None` when several signals made the gateway drop them, with removals left.
    migrated_sources: FxHashMap<(u32, i64), (Option<u32>, u8)>,
    /// Copies migrated onto a `(target group, hash)` suppressed at the switch, so their removals
    /// pass `Lane::Suppressed`; unsuppressing the group clears its entries.
    migrated_targets: FxHashMap<(u32, i64), u8>,
}

impl TierState {
    fn clear_physical(&mut self) {
        self.copies.clear();
        self.namespaces.clear();
        self.digests.clear();
        self.kindless_copies.clear();
    }

    fn clear_for_gap(&mut self) {
        for (hash, ns) in self.namespaces.drain() {
            self.gap_namespaces.insert(hash, ns);
        }
        for (hash, digest) in self.digests.drain() {
            self.gap_digests.insert(hash, digest);
        }
        self.copies.clear();
        self.omitted.clear();
        self.kindless_copies.clear();
        self.migrated_sources.clear();
        self.migrated_targets.clear();
    }

    fn has_retained_state(&self) -> bool {
        !self.omitted.is_empty()
            || !self.nameless_namespaces.is_empty()
            || !self.nameless_digests.is_empty()
            || !self.gap_namespaces.is_empty()
            || !self.gap_digests.is_empty()
            || !self.migrated_sources.is_empty()
            || !self.migrated_targets.is_empty()
    }

    fn has_namespaces(&self) -> bool {
        !self.namespaces.is_empty()
            || !self.nameless_namespaces.is_empty()
            || !self.gap_namespaces.is_empty()
    }

    fn migrate_window_signal(&mut self, target: Option<u32>, target_suppressed: bool) {
        for (&hash, entry) in &self.kindless_copies {
            let total = entry.eras.last().map_or(0, |era| era.budget);
            if total == 0 {
                continue;
            }
            if let Some(target_group) = target.filter(|_| target_suppressed) {
                let slot = self
                    .migrated_targets
                    .entry((target_group, hash))
                    .or_insert(0);
                *slot = slot.saturating_add(total).min(COPIES_CAP_U8);
            }
            let mut by_group: Vec<(u32, u8)> = Vec::new();
            for era in &entry.eras {
                for &(group, kindless, _) in &era.groups {
                    if kindless == 0 {
                        continue;
                    }
                    match by_group.iter_mut().find(|(g, _)| *g == group) {
                        Some((_, count)) => *count = count.saturating_add(kindless).min(total),
                        None => by_group.push((group, kindless.min(total))),
                    }
                }
            }
            for (source_group, count) in by_group {
                if target == Some(source_group) {
                    continue;
                }
                let entry = self
                    .migrated_sources
                    .entry((source_group, hash))
                    .or_insert((target, 0));
                entry.0 = target;
                entry.1 = entry.1.saturating_add(count).min(COPIES_CAP_U8);
            }
        }
    }

    fn take_migrated_source(&mut self, group: u32, hash: i64) -> Option<Option<u32>> {
        let (target, count) = self.migrated_sources.get_mut(&(group, hash))?;
        let target = *target;
        *count -= 1;
        if *count == 0 {
            self.migrated_sources.remove(&(group, hash));
        }
        Some(target)
    }

    fn has_migrated_target(&self, group: u32) -> bool {
        !self.migrated_targets.is_empty() && self.migrated_targets.keys().any(|&(g, _)| g == group)
    }

    fn take_migrated_target(&mut self, group: u32, hash: i64) -> bool {
        let Some(count) = self.migrated_targets.get_mut(&(group, hash)) else {
            return false;
        };
        *count -= 1;
        if *count == 0 {
            self.migrated_targets.remove(&(group, hash));
        }
        true
    }

    /// `digests` holds only hashes in `copies`, so with no fallback parent it answers alone.
    fn parent_digest(&self, hash: i64) -> Option<Digest32> {
        if (self.nameless_digests.is_empty() && self.gap_digests.is_empty())
            || self.copies.contains_key(&hash)
        {
            self.digests.get(&hash).copied()
        } else {
            self.gap_digests
                .get(hash)
                .or_else(|| self.nameless_digests.get(hash))
                .copied()
        }
    }

    fn add_copy(&mut self, group: u32, hash: i64, max_copies: u8, explicit: bool) {
        if max_copies == 0 || (explicit && !self.kindless_copies.contains_key(&hash)) {
            return;
        }
        let entry = self.kindless_copies.entry(hash).or_default();
        let prev = entry.eras.last().map_or(0, |era| era.budget);
        let next_budget = prev.saturating_add(1).min(max_copies);
        if entry
            .eras
            .last()
            .is_none_or(|era| era.sealed && next_budget > prev)
        {
            entry.eras.push(KindlessEra {
                budget: next_budget,
                sealed: false,
                groups: Vec::new(),
            });
        }
        let Some(last) = entry.eras.last_mut() else {
            return;
        };
        last.budget = next_budget;
        let cap = last.budget;
        let added = match last.groups.iter_mut().find(|(g, _, _)| *g == group) {
            Some((_, k, e)) => {
                if explicit {
                    *e = e.saturating_add(1).min(cap);
                } else {
                    *k = k.saturating_add(1).min(cap);
                }
                false
            }
            None => {
                last.groups
                    .push((group, u8::from(!explicit), u8::from(explicit)));
                true
            }
        };
        if added {
            let mut total: usize = entry.eras.iter().map(|era| era.groups.len()).sum();
            while total > KINDLESS_GROUPS_CAP {
                let (evicted, _, _) = entry.eras[0].groups.remove(0);
                total -= 1;
                if entry.eras[0].groups.is_empty() {
                    entry.eras.remove(0);
                }
                if !entry.has_kindless_group(evicted) {
                    entry.windows.retain(|(g, _)| *g != evicted);
                }
            }
            if !entry.has_any_kindless() {
                self.kindless_copies.remove(&hash);
            }
        }
    }

    fn add_kindless_window(&mut self, group: u32, hashes: &[BlockHash]) {
        if self.kindless_copies.is_empty() {
            return;
        }
        for hash in hashes {
            if let Some(entry) = self.kindless_copies.get_mut(&hash.0) {
                if entry.has_kindless_group(group) {
                    match entry.windows.iter_mut().find(|(g, _)| *g == group) {
                        Some((_, w)) => *w = w.saturating_add(1).min(COPIES_CAP_U8),
                        None => entry.windows.push((group, 1)),
                    }
                }
            }
        }
    }

    fn take_kindless(&mut self, group: u32, hash: i64, prefer_window: bool) -> bool {
        self.take_copy(group, hash, prefer_window, false)
    }

    fn take_copy(
        &mut self,
        group: u32,
        hash: i64,
        prefer_window: bool,
        allow_explicit: bool,
    ) -> bool {
        let Some(entry) = (!self.kindless_copies.is_empty())
            .then(|| self.kindless_copies.get_mut(&hash))
            .flatten()
        else {
            return false;
        };
        if prefer_window {
            if !entry.has_kindless_group(group) {
                return false;
            }
            if let Some(pos) = entry.windows.iter().position(|&(g, _)| g == group) {
                entry.windows[pos].1 -= 1;
                if entry.windows[pos].1 == 0 {
                    entry.windows.remove(pos);
                }
                return false;
            }
        }
        let Some((era_idx, pos, take_explicit)) =
            entry.eras.iter().enumerate().rev().find_map(|(i, era)| {
                era.groups.iter().enumerate().find_map(|(pos, &(g, k, e))| {
                    if g != group {
                        return None;
                    }
                    if allow_explicit && e > 0 {
                        Some((i, pos, true))
                    } else if k > 0 {
                        Some((i, pos, false))
                    } else {
                        None
                    }
                })
            })
        else {
            return false;
        };
        {
            let (_, k, e) = &mut entry.eras[era_idx].groups[pos];
            if take_explicit {
                *e -= 1;
            } else {
                *k -= 1;
            }
            if *k == 0 && *e == 0 {
                entry.eras[era_idx].groups.remove(pos);
            }
        }
        for era in &mut entry.eras[era_idx..] {
            era.budget = era.budget.saturating_sub(1);
        }
        entry.normalize();
        if !entry.has_any_kindless() {
            self.kindless_copies.remove(&hash);
        }
        true
    }

    fn cap_kindless(&mut self, hash: i64, remaining: u8) {
        let Some(entry) = self.kindless_copies.get_mut(&hash) else {
            return;
        };
        if remaining == 0 {
            self.kindless_copies.remove(&hash);
            return;
        }
        let mut lowered = false;
        for era in &mut entry.eras {
            if era.budget > remaining {
                era.budget = remaining;
                era.sealed = true;
                lowered = true;
            }
        }
        if lowered {
            entry.normalize();
            if !entry.has_any_kindless() {
                self.kindless_copies.remove(&hash);
            }
        }
    }
}

const _: () = assert!(COPIES_CAP <= u8::MAX as u32);
const COPIES_CAP_U8: u8 = COPIES_CAP as u8;

#[derive(Default)]
struct RankState {
    tiers: FxHashMap<i32, TierState>,
    groups: FxHashMap<u32, bool>,
    /// Advertised non-main `(kind, sliding_window)`, committed only after validation so rejected
    /// stores cannot overwrite the spec stamped onto kind-less group stores.
    advertised_specs: FxHashMap<u32, (Cow<'static, str>, Option<u32>)>,
    /// Non-main groups no forwarded store has named since first seen or since the last clear. A
    /// subscriber that has not seen one named reads their kind-less events as main, so `admit`
    /// drops them until `advertise_group` runs, except stores `advertised_specs` can stamp and
    /// removals matching live kindless or migrated copies.
    suppressed_groups: FxHashSet<u32>,
    /// Forwarded as `Lane::WindowOnly` and held as main-lane blocks, so their removals must still
    /// reach the record once the rank has a main group.
    window_forwarded: FxHashSet<i64>,
    window_omitted: FxHashMap<i32, OmittedBlocks>,
    unknown_group_omitted: FxHashMap<(u32, i32), OmittedBlocks>,
    main_shown: bool,
    window_signals: Vec<u32>,
}

impl RankState {
    fn main_seen(&self) -> bool {
        self.main_shown || self.groups.values().any(|&main| main)
    }

    fn has_live_indexed_copy(&self, hash: i64) -> bool {
        [KvCacheTier::Device as i32, KvCacheTier::Host as i32]
            .iter()
            .any(|t| {
                self.tiers
                    .get(t)
                    .is_some_and(|b| b.copies.contains_key(&hash))
            })
    }

    /// Whether a main-lane drop of `hash` on `tier` is still recorded, for any group.
    fn main_lane_omits(&self, (tier, hash): (i32, i64)) -> bool {
        self.tiers
            .get(&tier)
            .is_some_and(|b| b.omitted.contains(hash))
            || self
                .unknown_group_omitted
                .iter()
                .any(|(&(_, t), omitted)| t == tier && omitted.contains(hash))
    }

    fn has_namespaces_for(&self, tier: KvCacheTier) -> bool {
        if self
            .tiers
            .get(&(tier as i32))
            .is_some_and(TierState::has_namespaces)
        {
            return true;
        }
        let other = match tier {
            KvCacheTier::Device => KvCacheTier::Host,
            KvCacheTier::Host => KvCacheTier::Device,
            _ => return false,
        };
        self.tiers
            .get(&(other as i32))
            .is_some_and(|b| !b.namespaces.is_empty())
    }

    fn parent_namespace(&self, tier: KvCacheTier, parent: i64) -> Option<&Arc<CachedNamespace>> {
        let same = self.tiers.get(&(tier as i32));
        if let Some(same) = same {
            if same.copies.contains_key(&parent) {
                return same.namespaces.get(&parent);
            }
        }
        let other = match tier {
            KvCacheTier::Device => Some(KvCacheTier::Host),
            KvCacheTier::Host => Some(KvCacheTier::Device),
            _ => None,
        };
        if let Some(ns) = other
            .and_then(|t| self.tiers.get(&(t as i32)))
            .filter(|b| b.copies.contains_key(&parent))
            .and_then(|b| b.namespaces.get(&parent))
        {
            return Some(ns);
        }
        same.and_then(|b| {
            b.gap_namespaces
                .get(parent)
                .or_else(|| b.nameless_namespaces.get(parent))
        })
    }

    fn migrate_unknown_omitted(&mut self, group: u32, lane: Lane, cap: usize) {
        if self.unknown_group_omitted.is_empty() {
            return;
        }
        let keys: Vec<(u32, i32)> = self
            .unknown_group_omitted
            .keys()
            .copied()
            .filter(|&(g, _)| g == group)
            .collect();
        for key in keys {
            if let Some(omitted) = self.unknown_group_omitted.remove(&key) {
                if lane == Lane::WindowOnly {
                    let dst = self.window_omitted.entry(key.1).or_default();
                    let copies = self.tiers.get(&key.1).map(|t| &t.copies);
                    omitted.drain_into(dst, copies, cap);
                    if dst.is_empty() {
                        self.window_omitted.remove(&key.1);
                    }
                } else {
                    let tier = self.tiers.entry(key.1).or_default();
                    let copies =
                        (self.main_shown || self.window_signals.is_empty()).then_some(&tier.copies);
                    omitted.drain_into(&mut tier.omitted, copies, cap);
                }
            }
        }
    }

    fn discard_unknown_omitted(&mut self, group: u32) {
        self.unknown_group_omitted.retain(|&(g, _), _| g != group);
    }

    fn suppress_non_main_groups(&mut self) {
        for (&group, &main) in &self.groups {
            if !main {
                self.suppressed_groups.insert(group);
            }
        }
    }

    fn clear_migrated_targets_for(&mut self, group: u32) {
        for tier in self.tiers.values_mut() {
            tier.migrated_targets.retain(|&(g, _), _| g != group);
        }
    }

    fn show_main(&mut self) {
        self.main_shown = true;
        self.window_omitted.clear();
        if !self.window_signals.is_empty() {
            let signals = std::mem::take(&mut self.window_signals);
            let target = (signals.len() == 1).then_some(signals[0]);
            let target_suppressed =
                target.is_some_and(|group| self.suppressed_groups.contains(&group));
            self.tiers.retain(|_, tier| {
                tier.migrate_window_signal(target, target_suppressed);
                tier.clear_physical();
                tier.has_retained_state()
            });
            self.window_forwarded.clear();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Main,
    WindowOnly,
    Group,
    Suppressed,
}

struct Admitted {
    tier: KvCacheTier,
    locality: KvCacheLocality,
    lane: Lane,
}

/// Hybrid models publish a block under the same hash once per cache group; non-main groups go on
/// `Lane::Group` so their removals never lower the gateway's full-attention count.
#[derive(Default)]
pub struct Normalizer {
    ranks: FxHashMap<i32, RankState>,
    counts: Counts,
    hash_check: Option<EngineHash>,
    omitted_cap: Option<usize>,
    /// The batch holds a store that can end its rank's window-only state, so every main-lane
    /// store of the batch is judged as after that switch.
    main_candidate: bool,
    seen: FxHashSet<i64>,
}

/// The environment variable that turns the engine-hash check on for every relay in the process:
/// `sglang` or `vllm-sha256-cbor`.
pub const HASH_CHECK_ENV: &str = "SMG_KV_EVENT_HASH_CHECK";

/// Main attention feeds the prefix index. This list must match the gateway's.
pub(crate) const MAIN_ATTENTION_KINDS: [&str; 3] =
    ["full_attention", "mla_attention", "sink_full_attention"];

/// The cache tier an event's `medium` names, the device when absent; `None` for a medium not
/// known.
pub fn tier_of(medium: Option<&str>) -> Option<KvCacheTier> {
    let Some(medium) = medium else {
        return Some(KvCacheTier::Device);
    };
    let mut buf = [0u8; 12];
    let slice = buf.get_mut(..medium.len())?;
    slice.copy_from_slice(medium.as_bytes());
    slice.make_ascii_uppercase();
    match std::str::from_utf8(slice).ok()? {
        "GPU" | "DEVICE" => Some(KvCacheTier::Device),
        "CPU" | "CPU_PINNED" | "CPU_TIER1" => Some(KvCacheTier::Host),
        "CPU_TIER2" | "DISK" | "NVME" | "STORAGE" => Some(KvCacheTier::Disk),
        "EXTERNAL" | "NETWORK" | "REMOTE" | "SHARED" => Some(KvCacheTier::External),
        _ => None,
    }
}

/// Omit the level for `Device` and `Unspecified`. Older consumers read absence as device.
pub(crate) fn cache_level_of(tier: KvCacheTier) -> Option<i32> {
    match tier {
        KvCacheTier::Unspecified | KvCacheTier::Device => None,
        KvCacheTier::Host => Some(1),
        KvCacheTier::Disk => Some(2),
        KvCacheTier::External => Some(3),
    }
}

fn locality_of(locality: Option<&str>) -> Result<KvCacheLocality, ()> {
    match locality.filter(|v| !v.eq_ignore_ascii_case("LOCAL")) {
        None => Ok(KvCacheLocality::Local),
        Some(_) => Err(()),
    }
}

fn is_residency_agent(ownership: Option<&str>) -> bool {
    ownership.is_some_and(|owner| owner.eq_ignore_ascii_case("kvcr"))
}

/// Must match the restart-clear gate in `smg_worker::kv_events::subscription::batch_facts`.
pub(crate) fn is_unowned_clear(event: &WireEvent) -> bool {
    matches!(event, WireEvent::AllBlocksCleared { ownership: None })
}

pub(crate) fn is_owned_clear(event: &WireEvent) -> bool {
    matches!(event, WireEvent::AllBlocksCleared { ownership: Some(_) })
}

pub(crate) fn is_residency_agent_event(event: &WireEvent) -> bool {
    match event {
        WireEvent::AllBlocksCleared { ownership } => is_residency_agent(ownership.as_deref()),
        WireEvent::BlockStored(stored) => is_residency_agent(stored.tail.ownership.as_deref()),
        WireEvent::BlockRemoved(removed) => is_residency_agent(removed.tail.ownership.as_deref()),
        WireEvent::MalformedStored { tail, .. } | WireEvent::MalformedRemoved { tail, .. } => {
            is_residency_agent(tail.ownership.as_deref())
        }
        WireEvent::Unknown | WireEvent::Malformed(_) => false,
    }
}

fn extra_key_proto(key: ExtraKey) -> Option<common::KvBlockExtraKey> {
    let key = match key {
        ExtraKey::Text(text) => kv_block_extra_key::Key::Text(text),
        ExtraKey::Number(number) => kv_block_extra_key::Key::Number(number),
        ExtraKey::Blob(blob) => kv_block_extra_key::Key::Blob(blob),
        ExtraKey::Multimodal { identifier, offset } => {
            kv_block_extra_key::Key::Multimodal(common::KvMultimodalKey { identifier, offset })
        }
        ExtraKey::Opaque => return None,
    };
    Some(common::KvBlockExtraKey { key: Some(key) })
}

fn salts_from_extra_keys(
    extra_keys: Option<&[Option<Vec<ExtraKey>>]>,
    lora_name: Option<&str>,
) -> (Option<String>, Option<String>) {
    let Some(first_keys) = extra_keys.and_then(|keys| keys.first()?.as_ref()) else {
        return (None, None);
    };
    let mut first: Option<&str> = None;
    let mut second: Option<&str> = None;
    for key in first_keys {
        if let ExtraKey::Text(text) = key {
            if text.is_empty() || Some(text.as_str()) == lora_name {
                continue;
            }
            match first {
                None => first = Some(text.as_str()),
                Some(prev) if prev != text.as_str() => {
                    second = Some(text.as_str());
                    break;
                }
                Some(_) => {}
            }
        }
    }
    (first.map(str::to_owned), second.map(str::to_owned))
}

pub(crate) fn prefer_positive_window(primary: Option<u32>, fallback: Option<u32>) -> Option<u32> {
    primary
        .filter(|&size| size > 0)
        .or_else(|| fallback.filter(|&size| size > 0))
        .or(primary)
        .or(fallback)
}

fn local_tier(tail: &EventTail) -> Option<KvCacheTier> {
    (!is_residency_agent(tail.ownership.as_deref())
        && locality_of(tail.locality.as_deref()).is_ok())
    .then(|| tier_of(tail.medium.as_deref()))
    .flatten()
}

fn valid_store_blocks(seen: &mut FxHashSet<i64>, s: &WireStored, check_alignment: bool) -> bool {
    if s.tail.group_idx == Some(u32::MAX)
        || local_tier(&s.tail).is_none()
        || s.block_hashes.is_empty()
    {
        return false;
    }
    if check_alignment {
        let span = match &s.token_ids {
            WireTokens::Ids(ids) => ids.len(),
            WireTokens::Bigrams(pairs) => pairs.len(),
        };
        let aligned = usize::try_from(s.block_size)
            .ok()
            .filter(|&w| w > 0 && i32::try_from(w).is_ok())
            .and_then(|w| s.block_hashes.len().checked_mul(w).map(|n| (w, n)))
            .is_some_and(|(w, n)| n == span || (n < span && span.is_multiple_of(w)));
        if !aligned {
            return false;
        }
    }
    seen.clear();
    if let Some(parent) = s.parent_block_hash {
        seen.insert(parent.0);
    }
    s.block_hashes.iter().all(|h| seen.insert(h.0))
}

/// Whether `admit` then `normalize_stored` or `forward_group_stored` forwards this store; keep in step.
fn valid_non_main_store(
    seen: &mut FxHashSet<i64>,
    s: &WireStored,
    main_seen: bool,
) -> Option<(Cow<'static, str>, Option<u32>)> {
    let kind = s.tail.kv_cache_spec_kind.as_ref()?;
    (!MAIN_ATTENTION_KINDS.contains(&kind.as_ref()) && valid_store_blocks(seen, s, !main_seen))
        .then(|| (kind.clone(), s.tail.kv_cache_spec_sliding_window))
}

fn is_main_store(tail: &EventTail) -> bool {
    names_main(tail.kv_cache_spec_kind.as_deref(), tail.group_idx)
}

/// Whether a store shows its rank's main group. Must match `GroupsShown::show_batch` in
/// `smg_worker`, whose first such store restarts a window-only worker.
pub(crate) fn names_main(kind: Option<&str>, group_idx: Option<u32>) -> bool {
    match kind {
        Some(kind) => MAIN_ATTENTION_KINDS.contains(&kind),
        None => group_idx.is_none(),
    }
}

impl Normalizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// A normalizer that also rehashes every verifiable store outside the group lane with `check`
    /// and counts mismatches; nothing is dropped for it.
    pub fn with_hash_check(check: EngineHash) -> Self {
        Self {
            hash_check: Some(check),
            ..Self::default()
        }
    }

    fn omitted_cap(&self) -> usize {
        self.omitted_cap.unwrap_or(OMITTED_BLOCKS_CAP)
    }

    /// Whether a kind-less grouped store takes the main lane; the batch pre-scan follows these
    /// too, since a main store can descend from one.
    fn kindless_main_lane(&self, rank: i32, tail: &EventTail) -> bool {
        tail.kv_cache_spec_kind.is_none()
            && tail.group_idx.is_some_and(|group| {
                group != u32::MAX
                    && self
                        .ranks
                        .get(&rank)
                        .is_none_or(|state| state.groups.get(&group) != Some(&false))
            })
    }

    fn parent_omitted_peek(
        &self,
        rank: i32,
        lane: Lane,
        stored: &WireStored,
        batch_marks: Option<&FxHashMap<(i32, i64), bool>>,
    ) -> bool {
        let Some(parent) = stored.parent_block_hash else {
            return false;
        };
        let Some(tier) = local_tier(&stored.tail) else {
            return false;
        };
        if lane == Lane::Main && !is_main_store(&stored.tail) && stored.tail.group_idx.is_none() {
            return false;
        }
        let tier_key = tier as i32;
        let batch_mark = batch_marks.and_then(|marks| marks.get(&(tier_key, parent.0)).copied());
        let Some(state) = self.ranks.get(&rank) else {
            return batch_mark == Some(true);
        };
        let ignore_window =
            lane == Lane::Main && !state.main_shown && !state.window_signals.is_empty();
        let live_indexed = !ignore_window
            && matches!(tier, KvCacheTier::Device | KvCacheTier::Host)
            && state.has_live_indexed_copy(parent.0);
        if live_indexed {
            return false;
        }
        if let Some(dropped) = batch_mark {
            return dropped;
        }
        if lane == Lane::WindowOnly {
            state
                .window_omitted
                .get(&tier_key)
                .is_some_and(|o| o.contains(parent.0))
        } else {
            // Any group's record counts: the batch can show that group as main before this
            // store is converted, and its records then reach every main-lane store.
            state.main_lane_omits((tier_key, parent.0))
        }
    }

    fn parent_omitted_touch(
        &mut self,
        rank: i32,
        lane: Lane,
        tier: KvCacheTier,
        tail: &EventTail,
        parent: i64,
    ) -> bool {
        let cap = self.omitted_cap();
        let after_switch = self.main_candidate || is_main_store(tail);
        let Some(state) = self.ranks.get_mut(&rank) else {
            return false;
        };
        let ignore_window = lane == Lane::Main
            && after_switch
            && !state.main_shown
            && !state.window_signals.is_empty();
        let live_indexed = !ignore_window
            && matches!(tier, KvCacheTier::Device | KvCacheTier::Host)
            && state.has_live_indexed_copy(parent);
        if live_indexed {
            return false;
        }
        let tier_key = tier as i32;
        if lane == Lane::WindowOnly {
            state
                .window_omitted
                .get_mut(&tier_key)
                .is_some_and(|o| o.contains_and_touch(parent, cap))
        } else {
            state
                .tiers
                .get_mut(&tier_key)
                .is_some_and(|b| b.omitted.contains_and_touch(parent, cap))
                || tail
                    .group_idx
                    .filter(|g| !state.groups.contains_key(g))
                    .is_some_and(|g| {
                        state
                            .unknown_group_omitted
                            .get_mut(&(g, tier_key))
                            .is_some_and(|o| o.contains_and_touch(parent, cap))
                    })
        }
    }

    /// [`Self::new`], or [`Self::with_hash_check`] when [`HASH_CHECK_ENV`] names an algorithm; an
    /// unknown value is logged and the check stays off.
    pub fn from_env() -> Self {
        match std::env::var(HASH_CHECK_ENV) {
            Ok(value) if !value.trim().is_empty() => match EngineHash::parse(&value) {
                Some(check) => Self::with_hash_check(check),
                None => {
                    warn!(%value, "{HASH_CHECK_ENV} names no known engine hash; check off");
                    Self::new()
                }
            },
            _ => Self::new(),
        }
    }

    pub fn counts(&self) -> &Counts {
        &self.counts
    }

    pub fn hash_check(&self) -> Option<EngineHash> {
        self.hash_check
    }

    fn drop(&mut self, reason: DropReason, event_id: u64) -> DropReason {
        let count = &mut self.counts.dropped[reason as usize];
        *count += 1;
        if *count <= 3 {
            debug!(event_id, reason = reason.as_str(), "KV event not forwarded");
        }
        reason
    }

    /// Routes removals of pre-main kind-less blocks migrated off the main lane to their migrated
    /// group, or drops them when a multi-signal restart discarded the fallback.
    fn take_migrated_removed(
        &mut self,
        r: &mut WireRemoved,
        rank: i32,
    ) -> (Option<WireRemoved>, bool) {
        let Some(g) = r
            .tail
            .group_idx
            .filter(|&g| g != u32::MAX && r.tail.kv_cache_spec_kind.is_none())
        else {
            return (None, false);
        };
        let Some(state) = self.ranks.get_mut(&rank) else {
            return (None, false);
        };
        if state.tiers.values().all(|t| t.migrated_sources.is_empty()) {
            return (None, false);
        }
        let Some(tier) = local_tier(&r.tail).map(|tier| tier as i32) else {
            return (None, false);
        };
        let Some(b) = state
            .tiers
            .get_mut(&tier)
            .filter(|b| !b.migrated_sources.is_empty())
        else {
            return (None, false);
        };
        let mut target_group = None;
        let mut rewritten = Vec::new();
        let mut dropped = false;
        r.block_hashes
            .retain(|&h| match b.take_migrated_source(g, h.0) {
                Some(Some(target)) => {
                    target_group = Some(target);
                    rewritten.push(h);
                    false
                }
                Some(None) => {
                    dropped = true;
                    false
                }
                None => true,
            });
        let moved = target_group.map(|target| WireRemoved {
            block_hashes: rewritten,
            tail: EventTail {
                group_idx: Some(target),
                ..r.tail.clone()
            },
        });
        (moved, dropped)
    }

    /// Splits off removals of earlier kind-less main copies as `group_idx: None`, since once `g`
    /// is non-main the gateway and `LiveState` route grouped removals to `g`'s lane.
    fn take_fallback_removed(
        &mut self,
        r: &mut WireRemoved,
        rank: i32,
        kinds: &FxHashMap<u32, (Cow<'static, str>, Option<u32>)>,
    ) -> Option<WireRemoved> {
        let g = r
            .tail
            .group_idx
            .filter(|&g| g != u32::MAX && r.tail.kv_cache_spec_kind.is_none())?;
        let state = self.ranks.get_mut(&rank)?;
        if state.groups.get(&g) != Some(&false)
            || (state.suppressed_groups.contains(&g) && !kinds.contains_key(&g))
            || state.tiers.values().all(|t| t.kindless_copies.is_empty())
        {
            return None;
        }
        let tier = local_tier(&r.tail)? as i32;
        let b = state
            .tiers
            .get_mut(&tier)
            .filter(|b| !b.kindless_copies.is_empty())?;
        let mut main = Vec::new();
        r.block_hashes.retain(|&h| {
            let take = b.take_kindless(g, h.0, true);
            if take {
                main.push(h);
            }
            !take
        });
        (!main.is_empty()).then(|| WireRemoved {
            block_hashes: main,
            tail: EventTail {
                group_idx: None,
                ..r.tail.clone()
            },
        })
    }

    fn tier_mut(&mut self, rank: i32, tier: KvCacheTier) -> Option<&mut TierState> {
        self.ranks
            .get_mut(&rank)
            .and_then(|s| s.tiers.get_mut(&(tier as i32)))
    }

    fn record_group(
        &mut self,
        rank: i32,
        tail: &EventTail,
        stored: Option<&WireStored>,
        batch_marks: Option<&FxHashMap<(i32, i64), bool>>,
    ) {
        let (Some(group), Some(kind)) = (
            tail.group_idx.filter(|&group| group != u32::MAX),
            tail.kv_cache_spec_kind.as_deref(),
        ) else {
            return;
        };
        let main = MAIN_ATTENTION_KINDS.contains(&kind);
        if is_residency_agent(tail.ownership.as_deref())
            || locality_of(tail.locality.as_deref()).is_err()
        {
            return;
        }
        let cap = self.omitted_cap();
        if main {
            if self
                .ranks
                .get(&rank)
                .is_some_and(|state| state.groups.get(&group) == Some(&true))
            {
                return;
            }
            if !stored.is_some_and(|s| {
                valid_store_blocks(&mut self.seen, s, true)
                    && !self.parent_omitted_peek(rank, Lane::Main, s, batch_marks)
            }) {
                return;
            }
            let state = self.ranks.entry(rank).or_default();
            state.groups.insert(group, true);
            if state.suppressed_groups.remove(&group) {
                state.clear_migrated_targets_for(group);
            }
            state.migrate_unknown_omitted(group, Lane::Main, cap);
            return;
        }
        let state = self.ranks.entry(rank).or_default();
        if let Entry::Vacant(entry) = state.groups.entry(group) {
            entry.insert(false);
            state.suppressed_groups.insert(group);
            if state.main_seen() {
                state.discard_unknown_omitted(group);
            } else {
                state.migrate_unknown_omitted(group, Lane::WindowOnly, cap);
            }
        }
    }

    fn advertise_group(&mut self, rank: i32, tail: &EventTail) {
        let (Some(group), Some(kind)) = (tail.group_idx, tail.kv_cache_spec_kind.as_ref()) else {
            return;
        };
        let cap = self.omitted_cap();
        let state = self.ranks.entry(rank).or_default();
        if state.suppressed_groups.remove(&group) {
            state.clear_migrated_targets_for(group);
        }
        if MAIN_ATTENTION_KINDS.contains(&kind.as_ref()) {
            state.groups.insert(group, true);
            state.advertised_specs.remove(&group);
            state.migrate_unknown_omitted(group, Lane::Main, cap);
        } else {
            state.groups.insert(group, false);
            if state.main_seen() {
                state.discard_unknown_omitted(group);
            } else {
                state.migrate_unknown_omitted(group, Lane::WindowOnly, cap);
            }
            match state.advertised_specs.get_mut(&group) {
                Some((prev_kind, prev_window)) if prev_kind == kind => {
                    *prev_window =
                        prefer_positive_window(tail.kv_cache_spec_sliding_window, *prev_window);
                }
                _ => {
                    state
                        .advertised_specs
                        .insert(group, (kind.clone(), tail.kv_cache_spec_sliding_window));
                }
            }
        }
    }

    fn fill_advertised_spec(&self, rank: i32, tail: &mut EventTail) {
        if let Some((kind, sliding_window)) = tail
            .group_idx
            .and_then(|g| self.ranks.get(&rank)?.advertised_specs.get(&g))
        {
            if tail.kv_cache_spec_kind.is_none() {
                tail.kv_cache_spec_kind = Some(kind.clone());
                tail.kv_cache_spec_sliding_window =
                    prefer_positive_window(*sliding_window, tail.kv_cache_spec_sliding_window);
            } else if tail.kv_cache_spec_kind.as_ref() == Some(kind) {
                tail.kv_cache_spec_sliding_window =
                    prefer_positive_window(tail.kv_cache_spec_sliding_window, *sliding_window);
            }
        }
    }

    /// `event_id` advances once per event whether or not it is forwarded, so ids stay monotonic.
    pub fn normalize_batch(
        &mut self,
        mut batch: WireBatch,
        sequence_number: u64,
        event_id: &mut u64,
    ) -> common::KvEventBatch {
        // Learn the batch's group kinds first. A window store can precede the rank's first
        // main store in the same step and would otherwise look like a window-only signal.
        let rank = batch.dp_rank.unwrap_or(-1);
        let mut has_window_size = false;
        // `true` for a hash the batch drops on the main lane, `false` once a valid store of the
        // batch restores it.
        let mut batch_marks: FxHashMap<(i32, i64), bool> = FxHashMap::default();
        let mut any_valid_main = false;
        let mut main_candidate = false;
        for event in &batch.events {
            match event {
                WireEvent::BlockStored(stored) => {
                    has_window_size |= stored.tail.group_idx != Some(u32::MAX)
                        && stored
                            .tail
                            .kv_cache_spec_sliding_window
                            .is_some_and(|size| size > 0);
                    let marks = (!batch_marks.is_empty()).then_some(&batch_marks);
                    self.record_group(rank, &stored.tail, Some(stored), marks);
                    let main_store = is_main_store(&stored.tail);
                    if main_store || self.kindless_main_lane(rank, &stored.tail) {
                        if let Some(tier) = local_tier(&stored.tail) {
                            let sound = valid_store_blocks(&mut self.seen, stored, true);
                            main_candidate |= main_store && sound;
                            if sound && !self.parent_omitted_peek(rank, Lane::Main, stored, marks) {
                                any_valid_main |= main_store;
                                let state = self.ranks.get(&rank);
                                for h in &stored.block_hashes {
                                    let key = (tier as i32, h.0);
                                    if batch_marks.contains_key(&key)
                                        || state.is_some_and(|s| s.main_lane_omits(key))
                                    {
                                        batch_marks.insert(key, false);
                                    }
                                }
                            } else if stored.tail.group_idx != Some(u32::MAX)
                                || stored
                                    .tail
                                    .kv_cache_spec_kind
                                    .as_deref()
                                    .is_some_and(|k| MAIN_ATTENTION_KINDS.contains(&k))
                            {
                                let skip_placeholder = stored.block_hashes.is_empty()
                                    || (stored.block_size == 0
                                        && stored.parent_block_hash.is_none()
                                        && stored.token_ids.is_empty());
                                if !skip_placeholder {
                                    for h in &stored.block_hashes {
                                        batch_marks.insert((tier as i32, h.0), true);
                                    }
                                }
                            }
                        }
                    }
                }
                WireEvent::MalformedStored {
                    block_hashes, tail, ..
                } => {
                    self.record_group(rank, tail, None, None);
                    if is_main_store(tail) || self.kindless_main_lane(rank, tail) {
                        if let Some(tier) = local_tier(tail) {
                            for h in block_hashes {
                                batch_marks.insert((tier as i32, h.0), true);
                            }
                        }
                    }
                }
                WireEvent::AllBlocksCleared { ownership }
                    if !is_residency_agent(ownership.as_deref()) =>
                {
                    batch_marks.clear();
                }
                _ => {}
            }
        }
        self.main_candidate = main_candidate;
        if any_valid_main && !self.ranks.get(&rank).is_some_and(|s| s.main_shown) {
            self.ranks.entry(rank).or_default().show_main();
        }
        let mut kinds: FxHashMap<u32, (Cow<'static, str>, Option<u32>)> = FxHashMap::default();
        if let Some(state) = self.ranks.get_mut(&rank).filter(|s| {
            !s.suppressed_groups.is_empty()
                || (has_window_size
                    && s.advertised_specs
                        .values()
                        .any(|(_, w)| w.is_none_or(|size| size == 0)))
        }) {
            let main_seen = state.main_seen();
            let mut backfilled: FxHashSet<u32> = FxHashSet::default();
            for event in batch.events.iter_mut().rev() {
                let WireEvent::BlockStored(s) = event else {
                    continue;
                };
                let Some(g) = s.tail.group_idx.filter(|&g| g != u32::MAX) else {
                    continue;
                };
                let window_omitted_parent = !main_seen
                    && s.parent_block_hash.is_some_and(|parent| {
                        local_tier(&s.tail).is_some_and(|tier| {
                            !(matches!(tier, KvCacheTier::Device | KvCacheTier::Host)
                                && state.has_live_indexed_copy(parent.0))
                                && state
                                    .window_omitted
                                    .get(&(tier as i32))
                                    .is_some_and(|o| o.contains(parent.0))
                        })
                    });
                if state.suppressed_groups.contains(&g) {
                    if let Some((kind, win)) = (!window_omitted_parent)
                        .then(|| valid_non_main_store(&mut self.seen, s, main_seen))
                        .flatten()
                    {
                        let prev = prefer_positive_window(
                            kinds
                                .get(&g)
                                .filter(|(prev_kind, _)| *prev_kind == kind)
                                .and_then(|(_, prev_win)| *prev_win),
                            state
                                .advertised_specs
                                .get(&g)
                                .filter(|(adv_kind, _)| *adv_kind == kind)
                                .and_then(|(_, adv_win)| *adv_win),
                        );
                        if s.tail
                            .kv_cache_spec_sliding_window
                            .is_none_or(|size| size == 0)
                        {
                            s.tail.kv_cache_spec_sliding_window = prefer_positive_window(win, prev);
                        }
                        kinds.insert(g, (kind, prefer_positive_window(win, prev)));
                    } else if s.tail.kv_cache_spec_kind.is_none() {
                        if let Some((kind, win)) = kinds.get(&g) {
                            s.tail.kv_cache_spec_kind = Some(kind.clone());
                            s.tail.kv_cache_spec_sliding_window =
                                prefer_positive_window(*win, s.tail.kv_cache_spec_sliding_window);
                        }
                    }
                } else if state.groups.get(&g) == Some(&false)
                    && s.tail
                        .kv_cache_spec_sliding_window
                        .is_some_and(|size| size > 0)
                    && !backfilled.contains(&g)
                {
                    if let Some((adv_kind, adv_win)) = state.advertised_specs.get_mut(&g) {
                        if adv_win.is_none_or(|size| size == 0)
                            && s.tail.kv_cache_spec_kind.as_ref() == Some(adv_kind)
                            && !window_omitted_parent
                            && valid_non_main_store(&mut self.seen, s, main_seen).is_some()
                        {
                            *adv_win = s.tail.kv_cache_spec_sliding_window;
                            backfilled.insert(g);
                        }
                    }
                }
            }
        }
        let mut events = Vec::with_capacity(batch.events.len());
        for mut event in batch.events {
            *event_id += 1;
            if let WireEvent::BlockRemoved(r) = &mut event {
                let (migrated, dropped) = self.take_migrated_removed(r, rank);
                let took_migrated = migrated.is_some() || dropped;
                if let Some(moved) = migrated {
                    if let Ok(ev) =
                        self.normalize(WireEvent::BlockRemoved(moved), batch.dp_rank, *event_id)
                    {
                        events.push(ev);
                    }
                }
                if took_migrated && r.block_hashes.is_empty() {
                    if dropped {
                        self.drop(DropReason::NonMainAttentionGroup, *event_id);
                    }
                    continue;
                }
                if let Some(main) = self.take_fallback_removed(r, rank, &kinds) {
                    if let Ok(ev) =
                        self.normalize(WireEvent::BlockRemoved(main), batch.dp_rank, *event_id)
                    {
                        events.push(ev);
                    }
                    if r.block_hashes.is_empty() {
                        continue;
                    }
                }
            }
            if let Ok(converted) = self.normalize(event, batch.dp_rank, *event_id) {
                events.push(converted);
            }
        }
        self.main_candidate = false;
        common::KvEventBatch {
            sequence_number,
            timestamp: batch.ts,
            events,
            dp_rank: batch.dp_rank,
            snapshot: None,
            load: None,
            publisher_incarnation: 0,
        }
    }

    pub(crate) fn clear_blocks(&mut self, dp_rank: Option<i32>) {
        let rank = dp_rank.unwrap_or(-1);
        if let Some(state) = self.ranks.get_mut(&rank) {
            state.tiers.clear();
            state.window_forwarded.clear();
            state.window_omitted.clear();
            state.unknown_group_omitted.clear();
            state.suppress_non_main_groups();
        }
    }

    pub(crate) fn clear_gap_blocks(&mut self, dp_rank: Option<i32>) {
        let rank = dp_rank.unwrap_or(-1);
        if let Some(state) = self.ranks.get_mut(&rank) {
            state.tiers.retain(|_, tier| {
                tier.clear_for_gap();
                tier.has_retained_state()
            });
            state.window_forwarded.clear();
            state.window_omitted.clear();
            state.unknown_group_omitted.clear();
            state.suppress_non_main_groups();
        }
    }

    fn record_omitted(
        &mut self,
        rank: i32,
        tier: KvCacheTier,
        lane: Lane,
        tail: &EventTail,
        hashes: &[BlockHash],
        add_suppressed: bool,
    ) {
        let cap = self.omitted_cap();
        if hashes.is_empty() || cap == 0 || matches!(lane, Lane::Group | Lane::Suppressed) {
            return;
        }
        let main_store = is_main_store(tail);
        if lane == Lane::Main && !main_store && tail.group_idx.is_none() {
            return;
        }
        let tier_key = tier as i32;
        let state = self.ranks.entry(rank).or_default();
        let add = u8::from(add_suppressed);
        if lane == Lane::WindowOnly {
            let copies = state.tiers.get(&tier_key).map(|b| &b.copies);
            let omitted = state.window_omitted.entry(tier_key).or_default();
            for hash in hashes {
                let live_copies = copies.and_then(|c| c.get(&hash.0)).copied().unwrap_or(0);
                let max_suppressed = COPIES_CAP_U8.saturating_sub(live_copies);
                if live_copies == 0 {
                    omitted.upsert(hash.0, cap, true, add, max_suppressed);
                } else if add > 0 && max_suppressed > 0 {
                    omitted.upsert(hash.0, cap, false, add, max_suppressed);
                }
            }
            if omitted.is_empty() {
                state.window_omitted.remove(&tier_key);
            }
            return;
        }
        let ignore_window = main_store && !state.main_shown && !state.window_signals.is_empty();
        if let Some(group) = tail.group_idx.filter(|g| !state.groups.contains_key(g)) {
            let omitted = state
                .unknown_group_omitted
                .entry((group, tier_key))
                .or_default();
            let tier_state = state.tiers.get(&tier_key);
            for hash in hashes {
                let tiers_live = if ignore_window {
                    0
                } else {
                    tier_state
                        .and_then(|b| b.copies.get(&hash.0))
                        .copied()
                        .unwrap_or(0)
                };
                let group_live = !ignore_window
                    && tier_state.is_some_and(|b| {
                        b.kindless_copies
                            .get(&hash.0)
                            .is_some_and(|entry| entry.has_kindless_group(group))
                    });
                let max_suppressed = COPIES_CAP_U8.saturating_sub(tiers_live);
                let mark_omitted = !group_live;
                if mark_omitted || (add > 0 && max_suppressed > 0) {
                    omitted.upsert(hash.0, cap, mark_omitted, add, max_suppressed);
                }
            }
            if omitted.is_empty() {
                state.unknown_group_omitted.remove(&(group, tier_key));
            }
            return;
        }
        let blocks = state.tiers.entry(tier_key).or_default();
        for hash in hashes {
            let live_copies = if ignore_window {
                0
            } else {
                blocks.copies.get(&hash.0).copied().unwrap_or(0)
            };
            let max_suppressed = COPIES_CAP_U8.saturating_sub(live_copies);
            if live_copies == 0 {
                blocks
                    .omitted
                    .upsert(hash.0, cap, true, add, max_suppressed);
            } else if add > 0 && max_suppressed > 0 {
                blocks
                    .omitted
                    .upsert(hash.0, cap, false, add, max_suppressed);
            }
        }
    }

    fn record_invalid_group_omitted(&mut self, rank: i32, tail: &EventTail, hashes: &[BlockHash]) {
        if tail.group_idx != Some(u32::MAX)
            || !tail
                .kv_cache_spec_kind
                .as_deref()
                .is_some_and(|kind| MAIN_ATTENTION_KINDS.contains(&kind))
            || is_residency_agent(tail.ownership.as_deref())
            || locality_of(tail.locality.as_deref()).is_err()
        {
            return;
        }
        let Some(tier) = tier_of(tail.medium.as_deref()) else {
            return;
        };
        let main_tail = EventTail {
            group_idx: None,
            ..tail.clone()
        };
        self.record_omitted(rank, tier, Lane::Main, &main_tail, hashes, false);
    }

    fn record_malformed_omitted(&mut self, rank: i32, tail: &EventTail, hashes: &[BlockHash]) {
        match self.classify(tail, rank, true) {
            Ok(Admitted { tier, lane, .. }) => {
                self.record_omitted(rank, tier, lane, tail, hashes, true);
            }
            Err(DropReason::Malformed) => {
                self.record_invalid_group_omitted(rank, tail, hashes);
            }
            Err(DropReason::NonMainAttentionGroup) => {
                self.record_unannounced_omitted(rank, tail, hashes, true);
            }
            Err(_) => {}
        }
    }

    /// A kind-less store of an unannounced window group is dropped while the engine keeps its
    /// copy, so a main-less rank records it as any other dropped window copy.
    fn record_unannounced_omitted(
        &mut self,
        rank: i32,
        tail: &EventTail,
        hashes: &[BlockHash],
        add_suppressed: bool,
    ) {
        let main_seen = self.ranks.get(&rank).is_some_and(RankState::main_seen);
        if let Some(tier) = local_tier(tail).filter(|_| !main_seen) {
            self.record_omitted(rank, tier, Lane::WindowOnly, tail, hashes, add_suppressed);
        }
    }

    fn reconcile_malformed_removed(&mut self, rank: i32, tail: &EventTail, hashes: &[BlockHash]) {
        if hashes.is_empty()
            || tail.group_idx != Some(u32::MAX)
            || is_residency_agent(tail.ownership.as_deref())
            || locality_of(tail.locality.as_deref()).is_err()
        {
            return;
        }
        let Some(tier) = tier_of(tail.medium.as_deref()) else {
            return;
        };
        let Some(state) = self.ranks.get_mut(&rank) else {
            return;
        };
        let tier_key = tier as i32;
        let explicit_main = tail
            .kv_cache_spec_kind
            .as_deref()
            .map(|kind| MAIN_ATTENTION_KINDS.contains(&kind));
        let mut unknown_group: Option<u32> = None;
        let groups = &state.groups;
        let kindless_groups = state.tiers.values().flat_map(|t| {
            t.kindless_copies.values().flat_map(|entry| {
                entry.eras.iter().flat_map(|era| {
                    era.groups
                        .iter()
                        .filter_map(|&(g, k, _)| (k > 0 && !groups.contains_key(&g)).then_some(g))
                })
            })
        });
        for group in state
            .unknown_group_omitted
            .keys()
            .map(|&(g, _)| g)
            .chain(kindless_groups)
        {
            match unknown_group {
                None => unknown_group = Some(group),
                Some(prev) if prev == group => {}
                Some(_) => return,
            }
        }
        let has_non_main = state.groups.values().any(|&main| !main);
        let main_groups = state.groups.values().filter(|&&main| main).count();
        let window_empty = state.window_forwarded.is_empty()
            && state.window_omitted.values().all(OmittedBlocks::is_empty);
        // A removal's mask names the groups that dropped the blocks; no other group gave up a copy.
        let dropped_by = |group: u32| {
            tail.group_mask
                .is_none_or(|mask| mask.checked_shr(group).is_some_and(|bits| bits & 1 == 1))
        };
        if unknown_group.is_none()
            && main_groups <= 1
            && explicit_main != Some(false)
            && (explicit_main == Some(true) || !has_non_main)
            && window_empty
            && groups.iter().all(|(&g, &main)| !main || dropped_by(g))
        {
            if let Some(blocks) = state.tiers.get_mut(&tier_key) {
                for hash in hashes {
                    if !blocks.copies.contains_key(&hash.0) {
                        blocks.omitted.take_suppressed(hash.0);
                    }
                }
            }
        } else if unknown_group.is_none()
            && explicit_main != Some(true)
            && !state.main_seen()
            && state.groups.len() == 1
            && groups.keys().all(|&g| dropped_by(g))
        {
            let main_tier = state.tiers.get(&tier_key);
            if let Some(window_omitted) = state.window_omitted.get_mut(&tier_key) {
                for hash in hashes {
                    let blocked = main_tier.is_some_and(|b| {
                        b.copies.contains_key(&hash.0) || b.omitted.has_suppressed(hash.0)
                    });
                    if !blocked {
                        window_omitted.take_suppressed(hash.0);
                    }
                }
                if window_omitted.is_empty() {
                    state.window_omitted.remove(&tier_key);
                }
            }
        } else if let Some(group) = unknown_group.filter(|&group| dropped_by(group)) {
            if explicit_main != Some(false)
                && state.groups.is_empty()
                && !state.main_shown
                && window_empty
            {
                let key = (group, tier_key);
                if let Some(omitted) = state.unknown_group_omitted.get_mut(&key) {
                    let main_tier = state.tiers.get(&tier_key);
                    for hash in hashes {
                        let main_has = main_tier.is_some_and(|b| {
                            b.copies.contains_key(&hash.0) || b.omitted.has_suppressed(hash.0)
                        });
                        if !main_has {
                            omitted.take_suppressed(hash.0);
                        }
                    }
                    if omitted.is_empty() {
                        state.unknown_group_omitted.remove(&key);
                    }
                }
            }
        }
    }

    pub fn normalize(
        &mut self,
        event: WireEvent,
        dp_rank: Option<i32>,
        event_id: u64,
    ) -> Result<common::KvCacheEvent, DropReason> {
        let rank = dp_rank.unwrap_or(-1);
        let data = match event {
            WireEvent::Unknown => return Err(self.drop(DropReason::UnknownType, event_id)),
            WireEvent::Malformed(field)
            | WireEvent::MalformedStored { field, .. }
            | WireEvent::MalformedRemoved { field, .. } => {
                if let WireEvent::MalformedStored {
                    block_hashes, tail, ..
                } = event
                {
                    self.record_group(rank, &tail, None, None);
                    self.record_malformed_omitted(rank, &tail, &block_hashes);
                }
                debug!(event_id, field, "KV event field unreadable");
                return Err(self.drop(DropReason::Malformed, event_id));
            }
            WireEvent::AllBlocksCleared { ownership } => {
                if is_residency_agent(ownership.as_deref()) {
                    return Err(self.drop(DropReason::UnsupportedOwnership, event_id));
                }
                // Groups describe the model and persist for the rank's life. A clear can share
                // this batch with new stores that still need the same group policy.
                self.clear_blocks(dp_rank);
                self.counts.forwarded_cleared += 1;
                kv_cache_event::Data::Cleared(common::KvCacheCleared { ownership })
            }
            WireEvent::BlockStored(stored) => self.normalize_stored(stored, rank, event_id)?,
            WireEvent::BlockRemoved(removed) => self.normalize_removed(removed, rank, event_id)?,
        };
        Ok(common::KvCacheEvent {
            event_id,
            data: Some(data),
        })
    }

    fn classify(
        &mut self,
        tail: &EventTail,
        rank: i32,
        learn_group: bool,
    ) -> Result<Admitted, DropReason> {
        if is_residency_agent(tail.ownership.as_deref()) {
            return Err(DropReason::UnsupportedOwnership);
        }
        let locality =
            locality_of(tail.locality.as_deref()).map_err(|()| DropReason::NonLocalLocality)?;
        let tier = tier_of(tail.medium.as_deref()).ok_or(DropReason::UnknownMedium)?;
        let mut lane = Lane::Main;
        if let Some(group) = tail.group_idx {
            if group == u32::MAX {
                return Err(DropReason::Malformed);
            }
            let cap = self.omitted_cap();
            let state = self.ranks.entry(rank).or_default();
            let main = match tail.kv_cache_spec_kind.as_deref() {
                Some(kind) => {
                    let main = MAIN_ATTENTION_KINDS.contains(&kind);
                    if learn_group && !main {
                        if let Entry::Vacant(entry) = state.groups.entry(group) {
                            entry.insert(false);
                            state.suppressed_groups.insert(group);
                            if state.main_seen() {
                                state.discard_unknown_omitted(group);
                            } else {
                                state.migrate_unknown_omitted(group, Lane::WindowOnly, cap);
                            }
                        }
                    }
                    main
                }
                // Unknown groups default to main for compatibility with single-group publishers.
                None => state.groups.get(&group).copied().unwrap_or(true),
            };
            if !main {
                let suppressed = state.suppressed_groups.contains(&group);
                if learn_group
                    && tail.kv_cache_spec_kind.is_none()
                    && suppressed
                    && !state.advertised_specs.contains_key(&group)
                {
                    return Err(DropReason::NonMainAttentionGroup);
                }
                lane = if !learn_group && (suppressed || state.groups.get(&group) != Some(&false)) {
                    Lane::Suppressed
                } else if state.main_seen() {
                    Lane::Group
                } else {
                    Lane::WindowOnly
                };
            }
        }
        Ok(Admitted {
            tier,
            locality,
            lane,
        })
    }

    fn admit(
        &mut self,
        tail: &EventTail,
        rank: i32,
        event_id: u64,
        learn_group: bool,
    ) -> Result<Admitted, DropReason> {
        self.classify(tail, rank, learn_group)
            .map_err(|reason| self.drop(reason, event_id))
    }

    fn forward_stored(
        &mut self,
        blocks: Vec<common::KvBlock>,
        parent: Option<BlockHash>,
        tier: KvCacheTier,
        locality: KvCacheLocality,
        tail: EventTail,
        namespace: Namespace,
    ) -> kv_cache_event::Data {
        self.counts.forwarded_stored += 1;
        let EventTail {
            medium,
            group_idx,
            kv_cache_spec_kind,
            kv_cache_spec_sliding_window,
            ownership,
            session_id,
            group_mask,
            ..
        } = tail;
        kv_cache_event::Data::Stored(common::KvBlocksStored {
            blocks,
            parent_block_hash: parent.map(|hash| hash.0),
            tier: Some(tier as i32),
            medium: medium.map(Cow::into_owned),
            group_idx,
            kv_cache_spec_kind: kv_cache_spec_kind.map(Cow::into_owned),
            kv_cache_spec_sliding_window,
            locality: Some(locality as i32),
            ownership,
            session_id,
            lora_name: namespace.lora_name,
            cache_salt: namespace.cache_salt,
            group_mask,
            block_hashes: Vec::new(),
            content_hashes: Vec::new(),
            block_size: 0,
        })
    }

    fn forward_group_stored(
        &mut self,
        stored: WireStored,
        rank: i32,
        tier: KvCacheTier,
        locality: KvCacheLocality,
        event_id: u64,
    ) -> Result<kv_cache_event::Data, DropReason> {
        if stored.block_hashes.is_empty() {
            return Err(self.drop(DropReason::Placeholder, event_id));
        }
        {
            let seen = &mut self.seen;
            seen.clear();
            if let Some(parent) = stored.parent_block_hash {
                seen.insert(parent.0);
            }
            if stored.block_hashes.iter().any(|hash| !seen.insert(hash.0)) {
                return Err(self.drop(DropReason::SelfReferencingHashes, event_id));
            }
        }
        let cache_level = cache_level_of(tier);
        let block_size = i32::try_from(stored.block_size).unwrap_or(i32::MAX).max(0);
        let blocks = stored
            .block_hashes
            .iter()
            .map(|hash| common::KvBlock {
                block_hash: hash.0,
                token_ids: Vec::new(),
                block_size,
                lora_id: stored.lora_id,
                cache_level,
                extra_keys: Vec::new(),
            })
            .collect();
        self.counts.group_stores += 1;
        let namespace = Namespace {
            lora_name: stored.lora_name.filter(|name| !name.is_empty()),
            cache_salt: stored.cache_salt.filter(|salt| !salt.is_empty()),
        };
        if let (Some(g), Some(b)) = (stored.tail.group_idx, self.tier_mut(rank, tier)) {
            b.add_kindless_window(g, &stored.block_hashes);
        }
        let mut tail = stored.tail;
        self.fill_advertised_spec(rank, &mut tail);
        self.advertise_group(rank, &tail);
        Ok(self.forward_stored(
            blocks,
            stored.parent_block_hash,
            tier,
            locality,
            tail,
            namespace,
        ))
    }

    fn normalize_stored(
        &mut self,
        stored: WireStored,
        rank: i32,
        event_id: u64,
    ) -> Result<kv_cache_event::Data, DropReason> {
        let Admitted {
            tier,
            locality,
            lane,
        } = match self.admit(&stored.tail, rank, event_id, true) {
            Ok(admitted) => admitted,
            Err(DropReason::Malformed) => {
                self.record_invalid_group_omitted(rank, &stored.tail, &stored.block_hashes);
                return Err(DropReason::Malformed);
            }
            Err(DropReason::NonMainAttentionGroup) => {
                let tokenless = stored.token_ids.is_empty();
                if !(tokenless && stored.block_size == 0 && stored.parent_block_hash.is_none()) {
                    let copy = !tokenless && valid_store_blocks(&mut self.seen, &stored, false);
                    self.record_unannounced_omitted(rank, &stored.tail, &stored.block_hashes, copy);
                }
                return Err(DropReason::NonMainAttentionGroup);
            }
            Err(reason) => return Err(reason),
        };
        if lane == Lane::Group {
            return self.forward_group_stored(stored, rank, tier, locality, event_id);
        }
        let window_only = lane == Lane::WindowOnly;
        let main_store = is_main_store(&stored.tail);
        // Match worker Admission::GroupNameless (apply.rs): nameless non-main stores hold no physical copies.
        let track_copies = main_store || stored.tail.group_idx.is_some();
        let (mut token_ids, mut bigram_words): (Vec<u32>, Option<Vec<u32>>) = match stored.token_ids
        {
            WireTokens::Ids(ids) => (ids, None),
            WireTokens::Bigrams(pairs) => (
                pairs.iter().map(|&(token, _)| token).collect(),
                Some(
                    pairs
                        .iter()
                        .flat_map(|&(token, next)| [token, next])
                        .collect(),
                ),
            ),
        };
        let bigrams = bigram_words.is_some();
        if stored.block_hashes.is_empty() || token_ids.is_empty() {
            if track_copies && !(stored.block_size == 0 && stored.parent_block_hash.is_none()) {
                self.record_omitted(rank, tier, lane, &stored.tail, &stored.block_hashes, false);
            }
            return Err(self.drop(DropReason::Placeholder, event_id));
        }
        // A sliding window can name only the newest blocks of a full step. Align fewer hashes
        // to the tail of the tokens, never the head; a span that is not whole blocks is dropped.
        let width = usize::try_from(stored.block_size)
            .ok()
            .filter(|&width| width > 0 && i32::try_from(width).is_ok());
        let Some(width) = width else {
            if track_copies {
                self.record_omitted(rank, tier, lane, &stored.tail, &stored.block_hashes, true);
            }
            return Err(self.drop(DropReason::UnalignedBlocks, event_id));
        };
        let span = token_ids.len();
        let tail_aligned = match stored.block_hashes.len().checked_mul(width) {
            Some(need) if need == span => false,
            Some(need) if need < span && span.is_multiple_of(width) => {
                let start = span - need;
                token_ids = token_ids.split_off(start);
                bigram_words = bigram_words.map(|mut words| words.split_off(start * 2));
                true
            }
            _ => {
                if track_copies {
                    self.record_omitted(rank, tier, lane, &stored.tail, &stored.block_hashes, true);
                }
                return Err(self.drop(DropReason::UnalignedBlocks, event_id));
            }
        };
        {
            let seen = &mut self.seen;
            seen.clear();
            if let Some(parent) = stored.parent_block_hash {
                seen.insert(parent.0);
            }
            if stored.block_hashes.iter().any(|hash| !seen.insert(hash.0)) {
                if track_copies {
                    self.record_omitted(
                        rank,
                        tier,
                        lane,
                        &stored.tail,
                        &stored.block_hashes,
                        false,
                    );
                }
                return Err(self.drop(DropReason::SelfReferencingHashes, event_id));
            }
        }
        if track_copies {
            if let Some(parent) = stored.parent_block_hash {
                if self.parent_omitted_touch(rank, lane, tier, &stored.tail, parent.0) {
                    self.record_omitted(rank, tier, lane, &stored.tail, &stored.block_hashes, true);
                    return Err(self.drop(DropReason::DroppedParent, event_id));
                }
            }
        }

        let lora_name = stored.lora_name.filter(|name| !name.is_empty());
        let explicit_salt = stored.cache_salt.filter(|salt| !salt.is_empty());
        let (cache_salt, mut salt_inferred, mut alt_salt) = match explicit_salt {
            Some(salt) => (Some(salt), false, None),
            None => {
                let (first, second) =
                    salts_from_extra_keys(stored.extra_keys.as_deref(), lora_name.as_deref());
                let inferred = lora_name.is_none() && first.is_some();
                (first, inferred, inferred.then_some(second).flatten())
            }
        };
        let mut namespace = Namespace {
            lora_name,
            cache_salt,
        };
        if bigrams {
            self.counts.bigram_stores += 1;
        }
        if tail_aligned {
            self.counts.tail_aligned_stores += 1;
        }
        let rank_state = self.ranks.entry(rank).or_default();
        if !window_only && main_store && !rank_state.main_shown {
            rank_state.show_main();
        }
        // A chain stays in one namespace, so a child fills what it omits from its parent:
        // vLLM names the salt on block 0 only, while SGLang repeats it.
        if (namespace.lora_name.is_none() || namespace.cache_salt.is_none())
            && rank_state.has_namespaces_for(tier)
        {
            if let Some(parent) = stored
                .parent_block_hash
                .and_then(|parent| rank_state.parent_namespace(tier, parent.0))
            {
                if namespace.lora_name.is_none() {
                    namespace.lora_name.clone_from(&parent.lora_name);
                }
                if salt_inferred && namespace.lora_name.is_some() {
                    if namespace.cache_salt == namespace.lora_name {
                        namespace.cache_salt = alt_salt.take();
                    } else {
                        alt_salt = None;
                    }
                    salt_inferred = false;
                }
                if salt_inferred && parent.cache_salt == namespace.cache_salt {
                    if !parent.salt_inferred {
                        salt_inferred = false;
                        alt_salt = None;
                    } else if alt_salt.is_none() {
                        alt_salt.clone_from(&parent.alt_salt);
                    }
                }
                if namespace.cache_salt.is_none() {
                    if parent.salt_inferred
                        && parent.cache_salt.is_some()
                        && parent.cache_salt == namespace.lora_name
                    {
                        namespace.cache_salt.clone_from(&parent.alt_salt);
                        salt_inferred = false;
                        alt_salt = None;
                    } else {
                        namespace.cache_salt.clone_from(&parent.cache_salt);
                        salt_inferred = parent.salt_inferred
                            && namespace.lora_name.is_none()
                            && namespace.cache_salt.is_some();
                        alt_salt = salt_inferred.then(|| parent.alt_salt.clone()).flatten();
                    }
                }
            }
        }
        let unknown_group = if lane == Lane::Main && track_copies {
            stored
                .tail
                .group_idx
                .filter(|group| !rank_state.groups.contains_key(group))
        } else {
            None
        };
        let blocks_state = rank_state.tiers.entry(tier as i32).or_default();
        let stored_namespace = (!namespace.is_empty()).then(|| {
            Arc::new(CachedNamespace {
                lora_name: namespace.lora_name.clone(),
                cache_salt: namespace.cache_salt.clone(),
                salt_inferred,
                alt_salt,
            })
        });
        if track_copies {
            if !blocks_state.nameless_namespaces.is_empty() {
                for hash in &stored.block_hashes {
                    blocks_state.nameless_namespaces.remove(hash.0);
                }
            }
            if !blocks_state.nameless_digests.is_empty() {
                for hash in &stored.block_hashes {
                    blocks_state.nameless_digests.remove(hash.0);
                }
            }
            if !blocks_state.gap_namespaces.is_empty() {
                for hash in &stored.block_hashes {
                    blocks_state.gap_namespaces.remove(hash.0);
                }
            }
            if !blocks_state.gap_digests.is_empty() {
                for hash in &stored.block_hashes {
                    blocks_state.gap_digests.remove(hash.0);
                }
            }
            let explicit_main = stored.tail.kv_cache_spec_kind.is_some();
            let main_group = (!window_only
                && (!explicit_main || !blocks_state.kindless_copies.is_empty()))
            .then_some(stored.tail.group_idx)
            .flatten();
            let mut all_seen = true;
            for hash in &stored.block_hashes {
                match blocks_state.copies.get_mut(&hash.0) {
                    Some(copies) => {
                        *copies = copies.saturating_add(1).min(COPIES_CAP_U8);
                        if let Some(ns) = &stored_namespace {
                            let to_store = if ns.salt_inferred
                                && blocks_state
                                    .namespaces
                                    .get(&hash.0)
                                    .is_some_and(|existing| {
                                        !existing.salt_inferred
                                            && existing.cache_salt == ns.cache_salt
                                    }) {
                                Arc::new(CachedNamespace {
                                    lora_name: ns.lora_name.clone(),
                                    cache_salt: ns.cache_salt.clone(),
                                    salt_inferred: false,
                                    alt_salt: None,
                                })
                            } else {
                                Arc::clone(ns)
                            };
                            blocks_state.namespaces.insert(hash.0, to_store);
                        } else if !blocks_state.namespaces.is_empty() {
                            blocks_state.namespaces.remove(&hash.0);
                        }
                    }
                    None => {
                        all_seen = false;
                        blocks_state.copies.insert(hash.0, 1);
                        if let Some(ns) = &stored_namespace {
                            blocks_state.namespaces.insert(hash.0, Arc::clone(ns));
                        }
                    }
                }
                if let Some(group) = main_group {
                    blocks_state.add_copy(
                        group,
                        hash.0,
                        blocks_state.copies[&hash.0],
                        explicit_main,
                    );
                }
                if !window_only {
                    let new_copies = blocks_state.copies[&hash.0];
                    blocks_state
                        .omitted
                        .clear_omitted(hash.0, COPIES_CAP_U8.saturating_sub(new_copies));
                }
            }
            if let Some(g) = window_only.then_some(stored.tail.group_idx).flatten() {
                blocks_state.add_kindless_window(g, &stored.block_hashes);
            }
            if all_seen {
                self.counts.duplicate_stores += 1;
            }
        } else {
            let parent_unresolved = stored.parent_block_hash.is_some_and(|parent| {
                !blocks_state.copies.contains_key(&parent.0)
                    && blocks_state.nameless_namespaces.get(parent.0).is_none()
                    && blocks_state.gap_namespaces.get(parent.0).is_none()
            });
            for hash in &stored.block_hashes {
                if blocks_state.copies.contains_key(&hash.0) {
                    continue;
                }
                match &stored_namespace {
                    Some(ns) => {
                        let merged = if parent_unresolved
                            && (ns.lora_name.is_none()
                                || ns.cache_salt.is_none()
                                || ns.salt_inferred)
                        {
                            blocks_state
                                .nameless_namespaces
                                .get(hash.0)
                                .map(|existing| merge_nameless_namespace(existing, ns))
                                .unwrap_or_else(|| Arc::clone(ns))
                        } else if ns.salt_inferred {
                            blocks_state
                                .nameless_namespaces
                                .get(hash.0)
                                .filter(|existing| {
                                    !existing.salt_inferred && existing.cache_salt == ns.cache_salt
                                })
                                .map(|_| {
                                    Arc::new(CachedNamespace {
                                        lora_name: ns.lora_name.clone(),
                                        cache_salt: ns.cache_salt.clone(),
                                        salt_inferred: false,
                                        alt_salt: None,
                                    })
                                })
                                .unwrap_or_else(|| Arc::clone(ns))
                        } else {
                            Arc::clone(ns)
                        };
                        blocks_state.nameless_namespaces.insert(hash.0, merged);
                    }
                    None if !parent_unresolved => {
                        blocks_state.nameless_namespaces.remove(hash.0);
                    }
                    None => {}
                }
            }
        }
        if let Some(check) = self.hash_check {
            verify_hashes(
                check,
                blocks_state,
                &mut self.counts,
                track_copies,
                HashInput {
                    hashes: &stored.block_hashes,
                    parent: stored.parent_block_hash,
                    tokens: &token_ids,
                    width,
                    bigram_words: bigram_words.as_deref(),
                    extra_keys: stored.extra_keys.as_deref(),
                    lora: stored.lora_id.is_some() || namespace.lora_name.is_some(),
                    cache_salt: namespace.cache_salt.as_deref(),
                },
            );
        }

        if track_copies {
            let tier_key = tier as i32;
            let copies_map = &rank_state.tiers[&tier_key].copies;
            if let Some(omitted) = rank_state.window_omitted.get_mut(&tier_key) {
                for hash in &stored.block_hashes {
                    let new_copies = copies_map.get(&hash.0).copied().unwrap_or(0);
                    let max_suppressed = COPIES_CAP_U8.saturating_sub(new_copies);
                    if window_only {
                        omitted.clear_omitted(hash.0, max_suppressed);
                    } else {
                        omitted.cap_suppressed(hash.0, max_suppressed);
                    }
                }
                if omitted.is_empty() {
                    rank_state.window_omitted.remove(&tier_key);
                }
            }
            if !window_only && !rank_state.unknown_group_omitted.is_empty() {
                rank_state.unknown_group_omitted.retain(|&(g, t), omitted| {
                    if t == tier_key {
                        for hash in &stored.block_hashes {
                            let max_suppressed = COPIES_CAP_U8
                                .saturating_sub(copies_map.get(&hash.0).copied().unwrap_or(0));
                            if unknown_group == Some(g) {
                                omitted.clear_omitted(hash.0, max_suppressed);
                            } else {
                                omitted.cap_suppressed(hash.0, max_suppressed);
                            }
                        }
                    }
                    !omitted.is_empty()
                });
            }
        }

        if window_only {
            self.counts.window_only_stores += 1;
            let rank_state = self.ranks.entry(rank).or_default();
            if !rank_state.main_shown {
                if let Some(group) = stored.tail.group_idx {
                    if !rank_state.window_signals.contains(&group) {
                        rank_state.window_signals.push(group);
                    }
                }
            }
            rank_state
                .window_forwarded
                .extend(stored.block_hashes.iter().map(|hash| hash.0));
        }

        let cache_level = cache_level_of(tier);
        let mut extra_keys = stored.extra_keys.unwrap_or_default().into_iter();
        let blocks = stored
            .block_hashes
            .iter()
            .zip(token_ids.chunks_exact(width))
            .map(|(hash, tokens)| common::KvBlock {
                block_hash: hash.0,
                token_ids: tokens.to_vec(),
                block_size: i32::try_from(width).unwrap_or(i32::MAX),
                lora_id: stored.lora_id,
                cache_level,
                extra_keys: extra_keys
                    .next()
                    .flatten()
                    .map(|keys| keys.into_iter().filter_map(extra_key_proto).collect())
                    .unwrap_or_default(),
            })
            .collect();
        let mut tail = stored.tail;
        if window_only {
            self.fill_advertised_spec(rank, &mut tail);
        }
        self.advertise_group(rank, &tail);
        Ok(self.forward_stored(
            blocks,
            stored.parent_block_hash,
            tier,
            locality,
            tail,
            namespace,
        ))
    }

    fn normalize_removed(
        &mut self,
        removed: WireRemoved,
        rank: i32,
        event_id: u64,
    ) -> Result<kv_cache_event::Data, DropReason> {
        let Admitted {
            tier,
            locality,
            mut lane,
        } = match self.admit(&removed.tail, rank, event_id, false) {
            Ok(admitted) => admitted,
            Err(DropReason::Malformed) => {
                self.reconcile_malformed_removed(rank, &removed.tail, &removed.block_hashes);
                return Err(DropReason::Malformed);
            }
            Err(reason) => return Err(reason),
        };
        let mut block_hashes: Vec<i64> = removed.block_hashes.iter().map(|hash| hash.0).collect();
        let group = removed.tail.group_idx;
        let tier_key = tier as i32;
        if lane == Lane::Suppressed {
            let mut suppressed_swallowed = false;
            let kindless_group = group.filter(|_| removed.tail.kv_cache_spec_kind.is_none());
            if let (Some(g), Some(state)) = (kindless_group, self.ranks.get_mut(&rank)) {
                if !state.main_seen() && state.groups.len() == 1 {
                    if let (Some(b), Some(omitted)) = (
                        state.tiers.get(&tier_key),
                        state.window_omitted.get_mut(&tier_key),
                    ) {
                        block_hashes.retain(|&h| {
                            let live = b.copies.contains_key(&h)
                                && b.kindless_copies
                                    .get(&h)
                                    .is_some_and(|e| e.has_kindless_group(g));
                            if live && omitted.take_suppressed(h) {
                                suppressed_swallowed = true;
                                return false;
                            }
                            true
                        });
                        if omitted.is_empty() {
                            state.window_omitted.remove(&tier_key);
                        }
                    }
                }
            }
            let mut dropped = Vec::new();
            match (kindless_group, self.tier_mut(rank, tier)) {
                (Some(g), Some(b)) if b.has_migrated_target(g) => {
                    block_hashes.retain(|&h| b.take_migrated_target(g, h));
                    lane = Lane::Group;
                }
                (Some(g), Some(b)) => block_hashes.retain(|&h| {
                    if b.take_kindless(g, h, false) {
                        true
                    } else {
                        dropped.push(h);
                        false
                    }
                }),
                _ => dropped = std::mem::take(&mut block_hashes),
            }
            if !dropped.is_empty() {
                if let Some(state) = self.ranks.get_mut(&rank).filter(|s| !s.main_seen()) {
                    if let Some(omitted) = state.window_omitted.get_mut(&tier_key) {
                        for hash in dropped {
                            omitted.take_suppressed(hash);
                        }
                        if omitted.is_empty() {
                            state.window_omitted.remove(&tier_key);
                        }
                    }
                }
            }
            if block_hashes.is_empty() {
                let reason = if suppressed_swallowed {
                    DropReason::SuppressedCopy
                } else {
                    DropReason::NonMainAttentionGroup
                };
                return Err(self.drop(reason, event_id));
            }
        }
        let mut swallowed = false;
        if let Some(state) = self.ranks.get_mut(&rank) {
            let take_group = group.filter(|_| lane == Lane::Main);
            let drop_copy = |blocks_state: &mut TierState, hash: i64| {
                if let Some(g) = take_group {
                    blocks_state.take_copy(g, hash, false, true);
                }
                if let Some(copies) = blocks_state.copies.get_mut(&hash) {
                    *copies = copies.saturating_sub(1);
                    if *copies == 0 {
                        blocks_state.copies.remove(&hash);
                        if !blocks_state.namespaces.is_empty() {
                            blocks_state.namespaces.remove(&hash);
                        }
                        if !blocks_state.digests.is_empty() {
                            blocks_state.digests.remove(&hash);
                        }
                        if !blocks_state.kindless_copies.is_empty() {
                            blocks_state.kindless_copies.remove(&hash);
                        }
                    } else if !blocks_state.kindless_copies.is_empty() {
                        let remaining = *copies;
                        blocks_state.cap_kindless(hash, remaining);
                    }
                } else {
                    if !blocks_state.nameless_namespaces.is_empty() {
                        blocks_state.nameless_namespaces.remove(hash);
                    }
                    if !blocks_state.nameless_digests.is_empty() {
                        blocks_state.nameless_digests.remove(hash);
                    }
                    if !blocks_state.gap_namespaces.is_empty() {
                        blocks_state.gap_namespaces.remove(hash);
                    }
                    if !blocks_state.gap_digests.is_empty() {
                        blocks_state.gap_digests.remove(hash);
                    }
                }
            };
            match lane {
                Lane::Main | Lane::Suppressed => {
                    let unknown_group = if lane == Lane::Main {
                        group.filter(|g| !state.groups.contains_key(g))
                    } else {
                        None
                    };
                    block_hashes.retain(|&hash| {
                        let suppressed_unknown = unknown_group.is_some_and(|g| {
                            let taken = state
                                .unknown_group_omitted
                                .get_mut(&(g, tier_key))
                                .is_some_and(|o| o.take_suppressed(hash));
                            if taken
                                && state
                                    .unknown_group_omitted
                                    .get(&(g, tier_key))
                                    .is_some_and(OmittedBlocks::is_empty)
                            {
                                state.unknown_group_omitted.remove(&(g, tier_key));
                            }
                            taken
                        });
                        let Some(blocks_state) = state.tiers.get_mut(&tier_key) else {
                            return true;
                        };
                        let suppressed =
                            suppressed_unknown || blocks_state.omitted.take_suppressed(hash);
                        if suppressed && blocks_state.copies.contains_key(&hash) {
                            swallowed = true;
                            return false;
                        }
                        drop_copy(blocks_state, hash);
                        true
                    });
                }
                Lane::WindowOnly => {
                    block_hashes.retain(|&hash| {
                        let suppressed = state
                            .window_omitted
                            .get_mut(&tier_key)
                            .is_some_and(|o| o.take_suppressed(hash));
                        if suppressed
                            && state
                                .window_omitted
                                .get(&tier_key)
                                .is_some_and(OmittedBlocks::is_empty)
                        {
                            state.window_omitted.remove(&tier_key);
                        }
                        if suppressed
                            && state
                                .tiers
                                .get(&tier_key)
                                .is_some_and(|b| b.copies.contains_key(&hash))
                        {
                            swallowed = true;
                            return false;
                        }
                        state.window_forwarded.remove(&hash);
                        if let Some(blocks_state) = state.tiers.get_mut(&tier_key) {
                            drop_copy(blocks_state, hash);
                        }
                        true
                    });
                }
                Lane::Group => {
                    let blocks_state = state.tiers.get_mut(&tier_key);
                    if let Some(blocks_state) = blocks_state {
                        for &hash in &block_hashes {
                            if state.window_forwarded.remove(&hash) {
                                drop_copy(blocks_state, hash);
                            }
                        }
                    } else {
                        for &hash in &block_hashes {
                            state.window_forwarded.remove(&hash);
                        }
                    }
                }
            }
        }
        if swallowed && block_hashes.is_empty() {
            return Err(self.drop(DropReason::SuppressedCopy, event_id));
        }
        if lane == Lane::Group {
            self.counts.group_removals += 1;
        }
        self.counts.forwarded_removed += 1;
        let EventTail {
            medium,
            group_idx,
            ownership,
            group_mask,
            ..
        } = removed.tail;
        Ok(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
            block_hashes,
            cache_level: cache_level_of(tier),
            tier: Some(tier as i32),
            medium: medium.map(Cow::into_owned),
            group_idx,
            locality: Some(locality as i32),
            ownership,
            group_mask,
        }))
    }
}

struct HashInput<'a> {
    hashes: &'a [BlockHash],
    parent: Option<BlockHash>,
    tokens: &'a [u32],
    width: usize,
    bigram_words: Option<&'a [u32]>,
    extra_keys: Option<&'a [Option<Vec<ExtraKey>>]>,
    /// A LoRA request: vLLM folds the adapter path into the hash and does not publish it.
    lora: bool,
    cache_salt: Option<&'a str>,
}

fn verify_hashes(
    check: EngineHash,
    records: &mut TierState,
    counts: &mut Counts,
    store_resident: bool,
    input: HashInput<'_>,
) {
    let blocks = input.hashes.len() as u64;
    let mut prior: Option<Digest32> = match input.parent {
        Some(parent) => match records.parent_digest(parent.0) {
            Some(digest) => Some(digest),
            None => {
                counts.hash_unverifiable += blocks;
                return;
            }
        },
        None => match check {
            EngineHash::Sglang => input.cache_salt.map(engine_hash::sglang_salt_seed),
            // `vllm_block` applies NONE_HASH itself.
            EngineHash::VllmSha256Cbor => None,
        },
    };
    if check == EngineHash::VllmSha256Cbor && (input.lora || input.bigram_words.is_some()) {
        counts.hash_unverifiable += blocks;
        return;
    }
    for (index, hash) in input.hashes.iter().enumerate() {
        let tokens = &input.tokens[index * input.width..(index + 1) * input.width];
        let digest = match check {
            EngineHash::Sglang => {
                let words = match input.bigram_words {
                    Some(words) => &words[index * 2 * input.width..(index + 1) * 2 * input.width],
                    None => tokens,
                };
                engine_hash::sglang_page(prior.as_ref(), words)
            }
            EngineHash::VllmSha256Cbor => {
                let keys = input
                    .extra_keys
                    .and_then(|keys| keys.get(index))
                    .and_then(Option::as_deref);
                let Ok(keys) = vllm_keys(keys, index) else {
                    counts.hash_unverifiable += blocks - index as u64;
                    return;
                };
                engine_hash::vllm_block(prior.as_ref(), tokens, keys.as_deref())
            }
        };
        let expected = match check {
            EngineHash::Sglang => engine_hash::sglang_event_int(&digest),
            EngineHash::VllmSha256Cbor => engine_hash::vllm_event_int(&digest),
        };
        counts.hash_checked += 1;
        if expected != hash.0 {
            counts.hash_mismatch += 1;
        }
        if store_resident {
            if records.copies.contains_key(&hash.0) {
                records.digests.insert(hash.0, digest);
            }
        } else if !records.copies.contains_key(&hash.0) {
            records.nameless_digests.insert(hash.0, digest);
        }
        prior = Some(digest);
    }
}

fn vllm_keys(keys: Option<&[ExtraKey]>, index: usize) -> Result<Option<Vec<VllmExtraKey>>, ()> {
    let Some(keys) = keys.filter(|keys| !keys.is_empty()) else {
        return Ok(None);
    };
    keys.iter()
        .map(|key| match key {
            ExtraKey::Text(text) if index == 0 => Ok(VllmExtraKey::CacheSalt(text.clone())),
            ExtraKey::Multimodal { identifier, offset } => Ok(VllmExtraKey::Mm {
                identifier: identifier.clone(),
                offset: *offset,
            }),
            ExtraKey::Blob(blob) => Ok(VllmExtraKey::PromptEmbeds(blob.clone())),
            ExtraKey::Text(_) | ExtraKey::Number(_) | ExtraKey::Opaque => Err(()),
        })
        .collect::<Result<Vec<_>, ()>>()
        .map(Some)
}

#[cfg(test)]
#[path = "../tests/unit/kv_wire/tests/mod.rs"]
mod tests;
