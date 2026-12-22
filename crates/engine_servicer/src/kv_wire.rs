//! Normalizes the engines' KV-cache event wire format (vLLM and SGLang msgspec batches, tagged maps
//! or legacy positional arrays) into the proto the gateway's per-worker prefix index reads.

use std::{borrow::Cow, collections::VecDeque, fmt, marker::PhantomData, mem::size_of, sync::Arc};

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
    /// Skip a `BlockStored` with an unreadable payload while keeping its hashes and tail so
    /// descendants of its omitted blocks are not re-rooted.
    MalformedStored(&'static str, Vec<BlockHash>, EventTail),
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

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Loose, E> {
                Ok(Loose::Unsigned(u64::from(value)))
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
                visit_bool(v: bool) => F::atom(Raw::U(u64::from(v)));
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
        match event_type.as_ref() {
            "BlockStored" => {
                let Some(block_hashes) = self.block_hashes else {
                    return WireEvent::Malformed("block_hashes");
                };
                let tail = tail_from(self.tail);
                let Some(token_ids) = self.token_ids else {
                    return WireEvent::MalformedStored("token_ids", block_hashes, tail);
                };
                let Some(block_size) = self.block_size.and_then(Loose::signed) else {
                    return WireEvent::MalformedStored("block_size", block_hashes, tail);
                };
                WireEvent::BlockStored(WireStored {
                    block_hashes,
                    parent_block_hash: self.parent_block_hash.and_then(|hash| hash.block_hash()),
                    token_ids,
                    block_size,
                    lora_id: self.lora_id.and_then(Loose::signed),
                    lora_name: self.lora_name.and_then(Loose::text),
                    cache_salt: self.cache_salt.and_then(Loose::text),
                    extra_keys: self.extra_keys,
                    tail,
                })
            }
            "BlockRemoved" => match self.block_hashes {
                Some(block_hashes) => WireEvent::BlockRemoved(WireRemoved {
                    block_hashes,
                    tail: tail_from(self.tail),
                }),
                None => WireEvent::Malformed("block_hashes"),
            },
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

    fn contains_and_touch(&mut self, hash: i64, cap: usize) -> bool {
        if !self.entries.get(&hash).is_some_and(|entry| entry.omitted) {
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

    fn drain_into(mut self, dst: &mut TierState, cap: usize) {
        if cap == 0 || self.entries.is_empty() {
            return;
        }
        while let Some((hash, generation)) = self.order.pop_front() {
            if self.entries.get(&hash).map(|e| e.generation) == Some(generation) {
                if let Some(entry) = self.entries.remove(&hash) {
                    let live_copies = dst.copies.get(&hash).copied().unwrap_or(0);
                    let max_suppressed = COPIES_CAP_U8.saturating_sub(live_copies);
                    let mark_omitted = entry.omitted && live_copies == 0;
                    dst.omitted
                        .upsert(hash, cap, mark_omitted, entry.suppressed, max_suppressed);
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

#[derive(Default)]
struct TierState {
    copies: FxHashMap<i64, u8>,
    namespaces: FxHashMap<i64, Arc<Namespace>>,
    digests: FxHashMap<i64, Digest32>,
    omitted: OmittedBlocks,
}

impl TierState {
    fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.omitted.is_empty()
    }
}

const _: () = assert!(COPIES_CAP <= u8::MAX as u32);
const COPIES_CAP_U8: u8 = COPIES_CAP as u8;

struct GroupInfo {
    main: bool,
    kind: Cow<'static, str>,
    sliding_window: Option<u32>,
    announced: bool,
}

#[derive(Default)]
struct RankState {
    tiers: FxHashMap<i32, TierState>,
    window_tiers: FxHashMap<i32, TierState>,
    groups: FxHashMap<u32, GroupInfo>,
    unknown_group_copies: FxHashMap<(u32, i32), FxHashMap<i64, u8>>,
    unknown_group_omitted: FxHashMap<(u32, i32), OmittedBlocks>,
    main_seen: bool,
    window_signal_seen: bool,
}

struct ReconciledRemoval {
    main_hashes: Vec<i64>,
    group_hashes: Vec<i64>,
}

impl RankState {
    fn main_seen(&self) -> bool {
        self.main_seen || self.groups.values().any(|info| info.main)
    }

    fn on_main_seen(&mut self) {
        self.window_tiers.clear();
        if self.window_signal_seen {
            self.tiers.retain(|_, tier| {
                tier.copies.clear();
                tier.namespaces.clear();
                tier.digests.clear();
                !tier.omitted.is_empty()
            });
            self.unknown_group_copies.clear();
            self.window_signal_seen = false;
        }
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
                let dst = self.tiers_mut(lane).entry(key.1).or_default();
                omitted.drain_into(dst, cap);
            }
        }
    }

    fn discard_unknown_omitted(&mut self, group: u32) {
        self.unknown_group_omitted.retain(|&(g, _), _| g != group);
    }

    fn tiers_for(&self, lane: Lane) -> &FxHashMap<i32, TierState> {
        if lane == Lane::WindowOnly {
            &self.window_tiers
        } else {
            &self.tiers
        }
    }

    fn tiers_mut(&mut self, lane: Lane) -> &mut FxHashMap<i32, TierState> {
        if lane == Lane::WindowOnly {
            &mut self.window_tiers
        } else {
            &mut self.tiers
        }
    }

    fn has_live_indexed_copy(&self, lane: Lane, hash: i64) -> bool {
        let tiers = self.tiers_for(lane);
        [KvCacheTier::Device as i32, KvCacheTier::Host as i32]
            .iter()
            .any(|t| tiers.get(t).is_some_and(|b| b.copies.contains_key(&hash)))
    }

    fn parent_namespace(
        &self,
        lane: Lane,
        tier: KvCacheTier,
        parent: i64,
    ) -> Option<&Arc<Namespace>> {
        let tiers = self.tiers_for(lane);
        if let Some(same) = tiers.get(&(tier as i32)) {
            if same.copies.contains_key(&parent) {
                return same.namespaces.get(&parent);
            }
        }
        let other = match tier {
            KvCacheTier::Device => KvCacheTier::Host,
            KvCacheTier::Host => KvCacheTier::Device,
            _ => return None,
        };
        tiers
            .get(&(other as i32))
            .and_then(|b| b.namespaces.get(&parent))
    }

    fn propagate_group_kind(&mut self, tail: &mut EventTail) {
        let Some(group) = tail.group_idx else {
            return;
        };
        if let Some(info) = self.groups.get_mut(&group) {
            if tail.kv_cache_spec_kind.is_none() {
                tail.kv_cache_spec_kind = Some(info.kind.clone());
            }
            if tail.kv_cache_spec_sliding_window.is_none() {
                tail.kv_cache_spec_sliding_window = info.sliding_window;
            }
            info.announced = true;
        }
    }
    fn drop_live_copy(&mut self, lane: Lane, tier: i32, hash: i64) {
        let Some(blocks_state) = self.tiers_mut(lane).get_mut(&tier) else {
            return;
        };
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
                if lane == Lane::Main && !self.unknown_group_copies.is_empty() {
                    self.unknown_group_copies.retain(|&(_, t), copies| {
                        if t == tier {
                            copies.remove(&hash);
                        }
                        !copies.is_empty()
                    });
                }
            }
        }
    }

    fn drop_tier_hash(
        &mut self,
        lane: Lane,
        tier: i32,
        unknown_group: Option<u32>,
        hash: i64,
    ) -> bool {
        let suppressed = unknown_group.is_some_and(|g| {
            let taken = self
                .unknown_group_omitted
                .get_mut(&(g, tier))
                .is_some_and(|o| o.take_suppressed(hash));
            if taken
                && self
                    .unknown_group_omitted
                    .get(&(g, tier))
                    .is_some_and(OmittedBlocks::is_empty)
            {
                self.unknown_group_omitted.remove(&(g, tier));
            }
            taken
        }) || self
            .tiers_mut(lane)
            .get_mut(&tier)
            .is_some_and(|b| b.omitted.take_suppressed(hash));
        if suppressed
            && self
                .tiers_for(lane)
                .get(&tier)
                .is_some_and(|b| b.copies.contains_key(&hash))
        {
            return false;
        }
        self.drop_live_copy(lane, tier, hash);
        true
    }

    fn reconcile_removed(
        &mut self,
        lane: Lane,
        tier: i32,
        group: Option<u32>,
        mut block_hashes: Vec<i64>,
    ) -> Result<ReconciledRemoval, DropReason> {
        let had = !block_hashes.is_empty();
        let announced = lane == Lane::Main
            || group.is_some_and(|g| self.groups.get(&g).is_some_and(|i| i.announced));
        if !had {
            return if announced {
                Ok(ReconciledRemoval {
                    main_hashes: Vec::new(),
                    group_hashes: block_hashes,
                })
            } else {
                Err(DropReason::NonMainAttentionGroup)
            };
        }
        if lane == Lane::Main {
            let unknown_group = group.filter(|g| !self.groups.contains_key(g));
            let mut swallowed = false;
            block_hashes.retain(|&hash| {
                if !self.drop_tier_hash(Lane::Main, tier, unknown_group, hash) {
                    swallowed = true;
                    return false;
                }
                if let Some(g) = unknown_group {
                    dec_unknown_copy(&mut self.unknown_group_copies, g, tier, hash);
                }
                true
            });
            if block_hashes.is_empty() {
                return Err(if swallowed {
                    DropReason::SuppressedCopy
                } else {
                    DropReason::NonMainAttentionGroup
                });
            }
            return Ok(ReconciledRemoval {
                main_hashes: Vec::new(),
                group_hashes: block_hashes,
            });
        }
        let has_unknown = group.is_some_and(|g| {
            self.unknown_group_copies
                .get(&(g, tier))
                .is_some_and(|m| block_hashes.iter().any(|h| m.contains_key(h)))
        });
        if lane == Lane::Group && !has_unknown {
            return if announced {
                Ok(ReconciledRemoval {
                    main_hashes: Vec::new(),
                    group_hashes: block_hashes,
                })
            } else {
                Err(DropReason::NonMainAttentionGroup)
            };
        }
        let mut main_hashes = Vec::new();
        let mut swallowed = false;
        block_hashes.retain(|&hash| {
            let is_unknown = has_unknown
                && group.is_some_and(|g| {
                    self.unknown_group_copies
                        .get(&(g, tier))
                        .is_some_and(|m| m.contains_key(&hash))
                });
            if is_unknown {
                self.drop_live_copy(Lane::Main, tier, hash);
                if let Some(g) = group {
                    dec_unknown_copy(&mut self.unknown_group_copies, g, tier, hash);
                }
                main_hashes.push(hash);
                return false;
            }
            if lane == Lane::Group {
                return announced;
            }
            if announced {
                if !self.drop_tier_hash(Lane::WindowOnly, tier, None, hash) {
                    swallowed = true;
                    return false;
                }
                return true;
            }
            if self
                .window_tiers
                .get_mut(&tier)
                .is_some_and(|b| b.omitted.take_suppressed(hash))
            {
                swallowed = true;
            }
            false
        });
        if main_hashes.is_empty() && block_hashes.is_empty() {
            return Err(if swallowed {
                DropReason::SuppressedCopy
            } else {
                DropReason::NonMainAttentionGroup
            });
        }
        Ok(ReconciledRemoval {
            main_hashes,
            group_hashes: block_hashes,
        })
    }
}

fn dec_unknown_copy(
    unknown: &mut FxHashMap<(u32, i32), FxHashMap<i64, u8>>,
    group: u32,
    tier: i32,
    hash: i64,
) {
    let Some(copies) = unknown.get_mut(&(group, tier)) else {
        return;
    };
    if let Some(count) = copies.get_mut(&hash) {
        if *count <= 1 {
            copies.remove(&hash);
            if copies.is_empty() {
                unknown.remove(&(group, tier));
            }
        } else {
            *count -= 1;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Main,
    WindowOnly,
    Group,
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
        WireEvent::MalformedStored(_, _, tail) => is_residency_agent(tail.ownership.as_deref()),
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

fn salt_from_extra_keys(
    extra_keys: Option<&[Option<Vec<ExtraKey>>]>,
    lora_name: Option<&str>,
) -> Option<String> {
    let first = extra_keys?.first()?.as_ref()?;
    first.iter().find_map(|key| match key {
        ExtraKey::Text(text) if Some(text.as_str()) != lora_name && !text.is_empty() => {
            Some(text.clone())
        }
        _ => None,
    })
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

    /// `event_id` advances once per wire event whether or not it is forwarded; split removals
    /// share that id so ids stay within the batch's reserved run.
    pub fn normalize_batch(
        &mut self,
        batch: WireBatch,
        sequence_number: u64,
        event_id: &mut u64,
    ) -> common::KvEventBatch {
        // Learn the batch's group kinds first. A window store can precede the rank's first
        // main store in the same step and would otherwise look like a window-only signal.
        let rank = batch.dp_rank.unwrap_or(-1);
        for event in &batch.events {
            let tail = match event {
                WireEvent::BlockStored(stored) => &stored.tail,
                WireEvent::MalformedStored(_, _, tail) => tail,
                _ => continue,
            };
            if tail.kv_cache_spec_kind.is_some() {
                let _ = self.classify(tail, rank, true);
            }
        }
        let mut events = Vec::with_capacity(batch.events.len());
        for event in batch.events {
            *event_id += 1;
            if let WireEvent::BlockRemoved(removed) = event {
                if let Ok((first, second)) = self.normalize_removed_split(removed, rank, *event_id)
                {
                    events.push(common::KvCacheEvent {
                        event_id: *event_id,
                        data: Some(first),
                    });
                    if let Some(second) = second {
                        events.push(common::KvCacheEvent {
                            event_id: *event_id,
                            data: Some(second),
                        });
                    }
                }
            } else if let Ok(converted) = self.normalize(event, batch.dp_rank, *event_id) {
                events.push(converted);
            }
        }
        common::KvEventBatch {
            sequence_number,
            timestamp: batch.ts,
            events,
            dp_rank: batch.dp_rank,
            snapshot: None,
            load: None,
        }
    }

    pub(crate) fn clear_blocks(&mut self, dp_rank: Option<i32>) {
        let rank = dp_rank.unwrap_or(-1);
        if let Some(state) = self.ranks.get_mut(&rank) {
            state.tiers.clear();
            state.window_tiers.clear();
            state.unknown_group_copies.clear();
            state.unknown_group_omitted.clear();
        }
    }

    fn record_omitted(
        &mut self,
        rank: i32,
        tier: KvCacheTier,
        lane: Lane,
        group_idx: Option<u32>,
        hashes: &[BlockHash],
        add_suppressed: bool,
    ) {
        let cap = self.omitted_cap();
        if hashes.is_empty() || cap == 0 || lane == Lane::Group {
            return;
        }
        let tier_key = tier as i32;
        let state = self.ranks.entry(rank).or_default();
        let add = u8::from(add_suppressed);
        if lane == Lane::Main {
            if let Some(group) = group_idx.filter(|g| !state.groups.contains_key(g)) {
                let omitted = state
                    .unknown_group_omitted
                    .entry((group, tier_key))
                    .or_default();
                let tiers_copies = state.tiers.get(&tier_key).map(|b| &b.copies);
                let group_copies = state.unknown_group_copies.get(&(group, tier_key));
                for hash in hashes {
                    let tiers_live = tiers_copies
                        .and_then(|c| c.get(&hash.0))
                        .copied()
                        .unwrap_or(0);
                    let group_live = group_copies
                        .and_then(|c| c.get(&hash.0))
                        .copied()
                        .unwrap_or(0);
                    let max_suppressed = COPIES_CAP_U8.saturating_sub(tiers_live);
                    let mark_omitted = group_live == 0;
                    if mark_omitted || (add > 0 && max_suppressed > 0) {
                        omitted.upsert(hash.0, cap, mark_omitted, add, max_suppressed);
                    }
                }
                if omitted.is_empty() {
                    state.unknown_group_omitted.remove(&(group, tier_key));
                }
                return;
            }
        }
        let blocks = state.tiers_mut(lane).entry(tier_key).or_default();
        for hash in hashes {
            let live_copies = blocks.copies.get(&hash.0).copied().unwrap_or(0);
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
        self.record_omitted(rank, tier, Lane::Main, None, hashes, false);
    }

    fn record_malformed_omitted(&mut self, rank: i32, tail: &EventTail, hashes: &[BlockHash]) {
        match self.classify(tail, rank, true) {
            Ok(Admitted { tier, lane, .. }) => {
                self.record_omitted(rank, tier, lane, tail.group_idx, hashes, true);
            }
            Err(DropReason::Malformed) => {
                self.record_invalid_group_omitted(rank, tail, hashes);
            }
            Err(_) => {}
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
        for &(group, _) in state
            .unknown_group_copies
            .keys()
            .chain(state.unknown_group_omitted.keys())
        {
            match unknown_group {
                None => unknown_group = Some(group),
                Some(prev) if prev == group => {}
                Some(_) => return,
            }
        }
        let has_non_main = state.groups.values().any(|info| !info.main);
        let main_groups = state.groups.values().filter(|info| info.main).count();
        if unknown_group.is_none()
            && main_groups <= 1
            && explicit_main != Some(false)
            && (explicit_main == Some(true) || !has_non_main)
            && state.window_tiers.values().all(TierState::is_empty)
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
            && state.tiers.values().all(|b| b.copies.is_empty())
        {
            for hash in hashes {
                let main_suppressed = state
                    .tiers
                    .get(&tier_key)
                    .is_some_and(|b| b.omitted.has_suppressed(hash.0));
                if !main_suppressed {
                    if let Some(blocks) = state.window_tiers.get_mut(&tier_key) {
                        if !blocks.copies.contains_key(&hash.0) {
                            blocks.omitted.take_suppressed(hash.0);
                        }
                    }
                }
            }
        } else if let Some(group) = unknown_group {
            if explicit_main != Some(false)
                && state.groups.is_empty()
                && !state.main_seen
                && state.window_tiers.values().all(TierState::is_empty)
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
            WireEvent::Malformed(field) => {
                debug!(event_id, field, "KV event field unreadable");
                return Err(self.drop(DropReason::Malformed, event_id));
            }
            WireEvent::MalformedStored(field, block_hashes, tail) => {
                debug!(event_id, field, "KV event field unreadable");
                self.record_malformed_omitted(rank, &tail, &block_hashes);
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
            WireEvent::BlockRemoved(removed) => {
                self.normalize_removed_split(removed, rank, event_id)?.0
            }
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
            let main = match tail.kv_cache_spec_kind.as_ref() {
                Some(kind) => {
                    let main = MAIN_ATTENTION_KINDS.contains(&kind.as_ref());
                    if learn_group {
                        if let Some(info) = state
                            .groups
                            .get_mut(&group)
                            .filter(|info| info.kind == *kind)
                        {
                            if let Some(window) = tail.kv_cache_spec_sliding_window {
                                info.sliding_window = Some(window);
                            }
                        } else {
                            let was_main = state.main_seen();
                            let announced = state
                                .groups
                                .get(&group)
                                .is_some_and(|p| p.announced && p.main == main);
                            state.groups.insert(
                                group,
                                GroupInfo {
                                    main,
                                    kind: kind.clone(),
                                    sliding_window: tail.kv_cache_spec_sliding_window,
                                    announced,
                                },
                            );
                            if main {
                                state.unknown_group_copies.retain(|&(g, _), _| g != group);
                                if !was_main {
                                    state.on_main_seen();
                                }
                                state.migrate_unknown_omitted(group, Lane::Main, cap);
                            } else if !state.main_seen() {
                                state.migrate_unknown_omitted(group, Lane::WindowOnly, cap);
                            } else {
                                state.discard_unknown_omitted(group);
                            }
                        }
                    }
                    main
                }
                // Unknown groups default to main for compatibility with single-group publishers.
                None => state.groups.get(&group).is_none_or(|info| info.main),
            };
            if !main {
                lane = if state.main_seen() {
                    Lane::Group
                } else {
                    Lane::WindowOnly
                };
            }
        } else if let Some(kind) = tail.kv_cache_spec_kind.as_deref() {
            if MAIN_ATTENTION_KINDS.contains(&kind) {
                if learn_group {
                    let state = self.ranks.entry(rank).or_default();
                    let was_main = state.main_seen();
                    state.main_seen = true;
                    if !was_main {
                        state.on_main_seen();
                    }
                }
            } else {
                return Err(DropReason::NonMainAttentionGroup);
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
        })
    }

    fn forward_group_stored(
        &mut self,
        mut stored: WireStored,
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
        if let Some(state) = self.ranks.get_mut(&rank) {
            state.propagate_group_kind(&mut stored.tail);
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
        Ok(self.forward_stored(
            blocks,
            stored.parent_block_hash,
            tier,
            locality,
            stored.tail,
            namespace,
        ))
    }

    fn normalize_stored(
        &mut self,
        mut stored: WireStored,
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
            Err(reason) => return Err(reason),
        };
        if lane == Lane::Group {
            return self.forward_group_stored(stored, rank, tier, locality, event_id);
        }
        let window_only = lane == Lane::WindowOnly;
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
            if !(stored.block_size == 0 && stored.parent_block_hash.is_none()) {
                self.record_omitted(
                    rank,
                    tier,
                    lane,
                    stored.tail.group_idx,
                    &stored.block_hashes,
                    false,
                );
            }
            return Err(self.drop(DropReason::Placeholder, event_id));
        }
        // A sliding window can name only the newest blocks of a full step. Align fewer hashes
        // to the tail of the tokens, never the head; a span that is not whole blocks is dropped.
        let width = usize::try_from(stored.block_size)
            .ok()
            .filter(|&width| width > 0 && i32::try_from(width).is_ok());
        let Some(width) = width else {
            self.record_omitted(
                rank,
                tier,
                lane,
                stored.tail.group_idx,
                &stored.block_hashes,
                true,
            );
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
                self.record_omitted(
                    rank,
                    tier,
                    lane,
                    stored.tail.group_idx,
                    &stored.block_hashes,
                    true,
                );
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
                self.record_omitted(
                    rank,
                    tier,
                    lane,
                    stored.tail.group_idx,
                    &stored.block_hashes,
                    false,
                );
                return Err(self.drop(DropReason::SelfReferencingHashes, event_id));
            }
        }
        let omitted_cap = self.omitted_cap();
        if let Some(parent) = stored.parent_block_hash {
            if let Some(state) = self.ranks.get_mut(&rank) {
                let live_indexed = matches!(tier, KvCacheTier::Device | KvCacheTier::Host)
                    && state.has_live_indexed_copy(lane, parent.0);
                let parent_omitted = !live_indexed
                    && (state
                        .tiers_mut(lane)
                        .get_mut(&(tier as i32))
                        .is_some_and(|b| b.omitted.contains_and_touch(parent.0, omitted_cap))
                        || (lane == Lane::Main
                            && stored
                                .tail
                                .group_idx
                                .filter(|g| !state.groups.contains_key(g))
                                .is_some_and(|g| {
                                    state
                                        .unknown_group_omitted
                                        .get_mut(&(g, tier as i32))
                                        .is_some_and(|o| {
                                            o.contains_and_touch(parent.0, omitted_cap)
                                        })
                                })));
                if parent_omitted {
                    self.record_omitted(
                        rank,
                        tier,
                        lane,
                        stored.tail.group_idx,
                        &stored.block_hashes,
                        true,
                    );
                    return Err(self.drop(DropReason::DroppedParent, event_id));
                }
            }
        }

        let lora_name = stored.lora_name.filter(|name| !name.is_empty());
        let cache_salt = stored
            .cache_salt
            .filter(|salt| !salt.is_empty())
            .or_else(|| salt_from_extra_keys(stored.extra_keys.as_deref(), lora_name.as_deref()));
        let mut namespace = Namespace {
            lora_name,
            cache_salt,
        };
        let state = self.ranks.entry(rank).or_default();
        // A chain stays in one namespace, so a child fills what it omits from its parent:
        // vLLM names the salt on block 0 only, while SGLang repeats it.
        if namespace.lora_name.is_none() || namespace.cache_salt.is_none() {
            if let Some(parent) = stored
                .parent_block_hash
                .and_then(|parent| state.parent_namespace(lane, tier, parent.0))
            {
                if namespace.lora_name.is_none() {
                    namespace.lora_name.clone_from(&parent.lora_name);
                }
                if namespace.cache_salt.is_none() {
                    namespace.cache_salt.clone_from(&parent.cache_salt);
                }
            }
        }
        let unknown_group = if lane == Lane::Main {
            stored
                .tail
                .group_idx
                .filter(|group| !state.groups.contains_key(group))
        } else {
            None
        };
        let blocks_state = state.tiers_mut(lane).entry(tier as i32).or_default();
        let stored_namespace = (!namespace.is_empty()).then(|| Arc::new(namespace.clone()));
        let mut all_seen = true;
        let mut added_unknown = Vec::new();
        for hash in &stored.block_hashes {
            let (old_copies, new_copies) = match blocks_state.copies.get_mut(&hash.0) {
                Some(copies) => {
                    let old = *copies;
                    *copies = copies.saturating_add(1).min(COPIES_CAP_U8);
                    if let Some(ns) = &stored_namespace {
                        blocks_state.namespaces.insert(hash.0, Arc::clone(ns));
                    } else if !blocks_state.namespaces.is_empty() {
                        blocks_state.namespaces.remove(&hash.0);
                    }
                    (old, *copies)
                }
                None => {
                    all_seen = false;
                    blocks_state.copies.insert(hash.0, 1);
                    if let Some(ns) = &stored_namespace {
                        blocks_state.namespaces.insert(hash.0, Arc::clone(ns));
                    }
                    (0, 1)
                }
            };
            blocks_state
                .omitted
                .clear_omitted(hash.0, COPIES_CAP_U8.saturating_sub(new_copies));
            if unknown_group.is_some() && new_copies > old_copies {
                added_unknown.push(hash.0);
            }
        }
        if all_seen {
            self.counts.duplicate_stores += 1;
        }
        if bigrams {
            self.counts.bigram_stores += 1;
        }
        if tail_aligned {
            self.counts.tail_aligned_stores += 1;
        }
        if let Some(check) = self.hash_check {
            verify_hashes(
                check,
                blocks_state,
                &mut self.counts,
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
        if lane == Lane::Main && !state.unknown_group_omitted.is_empty() {
            let tier_key = tier as i32;
            let copies_map = &state.tiers[&tier_key].copies;
            state.unknown_group_omitted.retain(|&(g, t), omitted| {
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
        if let Some(group) = unknown_group {
            if !added_unknown.is_empty() {
                let group_copies = state
                    .unknown_group_copies
                    .entry((group, tier as i32))
                    .or_default();
                for hash in added_unknown {
                    let entry = group_copies.entry(hash).or_insert(0);
                    *entry = entry.saturating_add(1).min(COPIES_CAP_U8);
                }
            }
        }
        if window_only {
            self.counts.window_only_stores += 1;
            state.window_signal_seen = true;
        }
        state.propagate_group_kind(&mut stored.tail);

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
        Ok(self.forward_stored(
            blocks,
            stored.parent_block_hash,
            tier,
            locality,
            stored.tail,
            namespace,
        ))
    }

    fn normalize_removed_split(
        &mut self,
        removed: WireRemoved,
        rank: i32,
        event_id: u64,
    ) -> Result<(kv_cache_event::Data, Option<kv_cache_event::Data>), DropReason> {
        let Admitted {
            tier,
            locality,
            lane,
        } = match self.admit(&removed.tail, rank, event_id, false) {
            Ok(admitted) => admitted,
            Err(DropReason::Malformed) => {
                self.reconcile_malformed_removed(rank, &removed.tail, &removed.block_hashes);
                return Err(DropReason::Malformed);
            }
            Err(reason) => return Err(reason),
        };
        let block_hashes: Vec<i64> = removed.block_hashes.iter().map(|hash| hash.0).collect();
        let reconciled = match self.ranks.get_mut(&rank) {
            Some(state) => state
                .reconcile_removed(lane, tier as i32, removed.tail.group_idx, block_hashes)
                .map_err(|reason| self.drop(reason, event_id))?,
            None => ReconciledRemoval {
                main_hashes: Vec::new(),
                group_hashes: block_hashes,
            },
        };
        let EventTail {
            medium,
            group_idx,
            ownership,
            group_mask,
            ..
        } = removed.tail;
        let cache_level = cache_level_of(tier);
        let make = |hashes: Vec<i64>,
                    group_idx: Option<u32>,
                    medium: Option<Cow<'static, str>>,
                    ownership: Option<String>| {
            kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                block_hashes: hashes,
                cache_level,
                tier: Some(tier as i32),
                medium: medium.map(Cow::into_owned),
                group_idx,
                locality: Some(locality as i32),
                ownership,
                group_mask,
            })
        };
        match (
            reconciled.main_hashes.is_empty(),
            reconciled.group_hashes.is_empty(),
        ) {
            (false, false) => {
                if lane == Lane::Group {
                    self.counts.group_removals += 1;
                }
                self.counts.forwarded_removed += 2;
                let first = make(
                    reconciled.main_hashes,
                    None,
                    medium.clone(),
                    ownership.clone(),
                );
                let second = make(reconciled.group_hashes, group_idx, medium, ownership);
                Ok((first, Some(second)))
            }
            (false, true) => {
                self.counts.forwarded_removed += 1;
                Ok((make(reconciled.main_hashes, None, medium, ownership), None))
            }
            (true, _) => {
                if lane == Lane::Group {
                    self.counts.group_removals += 1;
                }
                self.counts.forwarded_removed += 1;
                Ok((
                    make(reconciled.group_hashes, group_idx, medium, ownership),
                    None,
                ))
            }
        }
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
    input: HashInput<'_>,
) {
    let blocks = input.hashes.len() as u64;
    let mut prior: Option<Digest32> = match input.parent {
        Some(parent) => match records.digests.get(&parent.0).copied() {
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
        if records.copies.contains_key(&hash.0) {
            records.digests.insert(hash.0, digest);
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
