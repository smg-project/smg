//! The prompt tokens an engine served from a cache, by the cache tier that
//! served them, as vLLM's scheduler reports them with every step's stats:
//! its frontend counts them as `vllm:prompt_tokens_cached_by_source`. Read
//! off the step's two cache records and summed per rank until a taker
//! collects them.

use std::sync::atomic::{AtomicBool, Ordering};

use serde::{
    de::{
        value::MapAccessDeserializer, DeserializeSeed, Error, IgnoredAny, MapAccess, SeqAccess,
        Visitor,
    },
    ser::SerializeMap,
    Deserialize, Deserializer, Serialize, Serializer,
};
use tracing::warn;

/// The cache tier that served cached prompt tokens: vLLM's `CacheHitSource`
/// (`vllm/v1/metrics/cache_hit_source.py`), in its order. The set is closed:
/// a name this client does not know, such as a tier a newer engine adds,
/// counts as [`Self::ExternalUnspecified`], the engine's own name for a tier
/// it cannot tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheHitSource {
    /// The engine's own prefix cache in accelerator memory.
    Device = 0,
    /// A KV connector's host-memory tier.
    Host = 1,
    /// Another engine instance, over a KV connector (the decode side of a
    /// disaggregated prefill).
    P2p = 2,
    /// A KV connector's disk tier.
    Disk = 3,
    /// A KV connector that does not name the tier.
    ExternalUnspecified = 4,
}

impl CacheHitSource {
    /// Every source, in the engine's order.
    pub const ALL: [Self; 5] = [
        Self::Device,
        Self::Host,
        Self::P2p,
        Self::Disk,
        Self::ExternalUnspecified,
    ];

    /// The engine's name for the source: the `source` label of its metric.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Host => "host",
            Self::P2p => "p2p",
            Self::Disk => "disk",
            Self::ExternalUnspecified => "external_unspecified",
        }
    }

    /// The source an engine's name stands for. A name this client does not
    /// know counts as [`Self::ExternalUnspecified`], logged ([`unplaced`]).
    fn from_label(label: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|source| source.label() == label)
            .unwrap_or_else(|| {
                unplaced(format_args!("the tier {label:?}"));
                Self::ExternalUnspecified
            })
    }
}

/// Logs cached prompt tokens an engine reported in a form this client cannot
/// place, which count as `external_unspecified`: a tier name it does not
/// know, a split key that is no name, or a split that is neither a map nor
/// nil. (The local record's split is not counted at all; vLLM sends it
/// empty.) Only the first such report is logged, once per process, so a
/// newer engine's change is seen, not just folded, without a line per step.
fn unplaced(what: std::fmt::Arguments<'_>) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        warn!(
            "the engine reported cached prompt tokens under {what}, which this client \
             does not know: they count as external_unspecified"
        );
    }
}

// `CacheHits` and the servicer's counters index by discriminant and walk
// `ALL`: the two orders must agree.
const _: () = {
    let mut index = 0;
    while index < CacheHitSource::ALL.len() {
        assert!(CacheHitSource::ALL[index] as usize == index);
        index += 1;
    }
};

/// Cached prompt tokens by [`CacheHitSource`]: one step's report, or a rank's
/// reports summed since the last take. Fixed in size, so a sum never grows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheHits([u64; CacheHitSource::ALL.len()]);

impl CacheHits {
    /// The tokens counted under `source`.
    pub fn get(&self, source: CacheHitSource) -> u64 {
        self.0[source as usize]
    }

    /// Count `tokens` more under `source`.
    pub fn add(&mut self, source: CacheHitSource, tokens: u64) {
        let count = &mut self.0[source as usize];
        *count = count.saturating_add(tokens);
    }

    /// The same counts with `tokens` more under `source`.
    #[must_use]
    pub fn with(mut self, source: CacheHitSource, tokens: u64) -> Self {
        self.add(source, tokens);
        self
    }

    /// Add another report's counts to these.
    pub fn merge(&mut self, other: &Self) {
        for (source, tokens) in other.iter() {
            self.add(source, tokens);
        }
    }

    /// Whether no source counts a token.
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|tokens| *tokens == 0)
    }

    /// Every source with its count, zeros included, in the engine's order.
    pub fn iter(&self) -> impl Iterator<Item = (CacheHitSource, u64)> + '_ {
        CacheHitSource::ALL
            .into_iter()
            .map(|source| (source, self.get(source)))
    }

    /// A step's counts from its scheduler stats' two cache records, as vLLM's
    /// frontend counts them (`PrometheusStatLogger.record`): the hits of the
    /// local prefix cache ([`local_hits`]) as `device`, added to the
    /// connector's hits by tier ([`connector_hits`]). The engine records both
    /// at admission and leaves out a preempted request's re-admission. Boxed,
    /// and none when nothing was cached.
    pub(crate) fn of_step(local: u64, connector: Option<Box<Self>>) -> Option<Box<Self>> {
        let mut hits = connector.or_else(|| (local > 0).then(Box::default))?;
        hits.add(CacheHitSource::Device, local);
        Some(hits)
    }

    /// The two records in the engine's wire shape, which a mock engine sends
    /// and [`local_hits`], [`connector_hits`] and [`Self::of_step`] read
    /// back: the local record with the `device` count, and the connector's
    /// with the other sources, or none when they count nothing.
    pub(crate) fn to_wire(self) -> (WireCacheStats, Option<WireCacheStats>) {
        let local = WireCacheStats {
            hits: self.get(CacheHitSource::Device),
            hits_by_source: None,
        };
        let mut external = self;
        external.0[CacheHitSource::Device as usize] = 0;
        let connector = (!external.is_empty()).then(|| WireCacheStats {
            hits: external
                .iter()
                .fold(0u64, |sum, (_, tokens)| sum.saturating_add(tokens)),
            hits_by_source: Some(external),
        });
        (local, connector)
    }
}

/// One of the two cache records of vLLM's `SchedulerStats`
/// (`PrefixCacheStats`, a dataclass, so a map), as far as the count by source
/// reads it: the hits of the step's admissions and, on the connector's record
/// from 0.32 on, those hits by tier. The rest of the map is skipped. The two
/// fields, and the record itself, read whatever shape they arrive in
/// ([`Field`]): they are metrics, so a newer engine that changes them costs
/// these counts, never the step's outputs and load, which a decode error
/// would fail with them. A record that is no map counts as none.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct WireCacheStats {
    #[serde(default, deserialize_with = "Field::count")]
    pub(crate) hits: u64,
    #[serde(
        default,
        deserialize_with = "Field::split",
        skip_serializing_if = "Option::is_none"
    )]
    pub(crate) hits_by_source: Option<CacheHits>,
}

impl WireCacheStats {
    /// The record's hits by tier. Without the split, from an engine before
    /// 0.32, its hits count as `external_unspecified`.
    fn by_source(self) -> CacheHits {
        self.hits_by_source.unwrap_or_else(|| {
            CacheHits::default().with(CacheHitSource::ExternalUnspecified, self.hits)
        })
    }
}

/// `prefix_cache_stats`, the local record, as its hits: the step's `device`
/// tokens. The decoded scheduler stats, which every engine message carries
/// and moves, keep the count alone.
pub(crate) fn local_hits<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    Ok(Field::record(deserializer)?.map_or(0, |record| record.hits))
}

/// `connector_prefix_cache_stats` as its hits by tier, boxed, and none when
/// it counts none, as on most steps.
pub(crate) fn connector_hits<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<CacheHits>>, D::Error> {
    Ok(Field::record(deserializer)?
        .map(WireCacheStats::by_source)
        .filter(|hits| !hits.is_empty())
        .map(Box::new))
}

/// The written form of `hits_by_source`: the sources that count a token.
impl Serialize for CacheHits {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let counted = self.0.iter().filter(|tokens| **tokens > 0).count();
        let mut map = serializer.serialize_map(Some(counted))?;
        for (source, tokens) in self.iter().filter(|(_, tokens)| *tokens > 0) {
            map.serialize_entry(source.label(), &tokens)?;
        }
        map.end()
    }
}

/// A cache record or one of its values, whatever its shape, read for its
/// place ([`Place`]): the record (a map), a count, a tier's name (a key of the
/// split), the split (`hits_by_source`, a map from tier names to counts, read
/// straight into the counts: no key is kept), nil, or anything else, skipped
/// whole.
enum Field {
    Record(WireCacheStats),
    Count(u64),
    Tier(CacheHitSource),
    Split(CacheHits),
    Nil,
    Other,
}

impl Field {
    /// One of the two cache records: a map, or none.
    fn record<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<WireCacheStats>, D::Error> {
        Ok(match Place::Record.deserialize(deserializer)? {
            Self::Record(record) => Some(record),
            _ => None,
        })
    }

    /// `hits`: a count, or nothing.
    fn count<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        Ok(match Place::Value.deserialize(deserializer)? {
            Self::Count(tokens) => tokens,
            _ => 0,
        })
    }

    /// `hits_by_source`: the split, or none, so the record's hits count as
    /// `external_unspecified`, as an engine's before the split do. A split
    /// that is neither a map nor nil is logged ([`unplaced`]): an engine from
    /// 0.32 on always sends a map, and one before leaves the key out.
    fn split<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<CacheHits>, D::Error> {
        Ok(match Place::Split.deserialize(deserializer)? {
            Self::Split(hits) => Some(hits),
            Self::Nil => None,
            _ => {
                unplaced(format_args!("a hits_by_source that is no map"));
                None
            }
        })
    }
}

/// Where a [`Field`] stands, which decides what its shape may mean: only a
/// key of the split names a tier, and only a record or `hits_by_source` is
/// read as a map. A string or a map anywhere else is skipped.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// `prefix_cache_stats` or `connector_prefix_cache_stats`.
    Record,
    /// `hits_by_source`.
    Split,
    /// A key of the split.
    Key,
    /// `hits`, or a value of the split.
    Value,
}

impl<'de> DeserializeSeed<'de> for Place {
    type Value = Field;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Field, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Place {
    type Value = Field;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("any value")
    }

    fn visit_u64<E: Error>(self, tokens: u64) -> Result<Field, E> {
        Ok(Field::Count(tokens))
    }

    fn visit_i64<E: Error>(self, tokens: i64) -> Result<Field, E> {
        Ok(u64::try_from(tokens).map_or(Field::Other, Field::Count))
    }

    fn visit_str<E: Error>(self, name: &str) -> Result<Field, E> {
        Ok(if self == Self::Key {
            Field::Tier(CacheHitSource::from_label(name))
        } else {
            Field::Other
        })
    }

    /// A record, or the split: each tier's tokens under its name. A key that
    /// is no name counts as an unknown tier's, and a value that is no count is
    /// skipped.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Field, A::Error> {
        match self {
            Self::Record => {
                return WireCacheStats::deserialize(MapAccessDeserializer::new(map))
                    .map(Field::Record)
            }
            Self::Split => {}
            Self::Key | Self::Value => return IgnoredAny.visit_map(map).map(|_| Field::Other),
        }
        let mut hits = CacheHits::default();
        while let Some((tier, tokens)) = map.next_entry_seed(Self::Key, Self::Value)? {
            if let Field::Count(tokens) = tokens {
                let tier = match tier {
                    Field::Tier(tier) => tier,
                    _ => {
                        unplaced(format_args!("a split key that is no tier name"));
                        CacheHitSource::ExternalUnspecified
                    }
                };
                hits.add(tier, tokens);
            }
        }
        Ok(Field::Split(hits))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Field, A::Error> {
        IgnoredAny.visit_seq(seq).map(|_| Field::Other)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, inner: D) -> Result<Field, D::Error> {
        IgnoredAny.visit_newtype_struct(inner).map(|_| Field::Other)
    }

    fn visit_f64<E: Error>(self, _: f64) -> Result<Field, E> {
        Ok(Field::Other)
    }

    fn visit_bool<E: Error>(self, _: bool) -> Result<Field, E> {
        Ok(Field::Other)
    }

    fn visit_bytes<E: Error>(self, _: &[u8]) -> Result<Field, E> {
        Ok(Field::Other)
    }

    fn visit_unit<E: Error>(self) -> Result<Field, E> {
        Ok(Field::Nil)
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
    use crate::{
        codec::{encode_msgpack, hex},
        protocol::vllm::{
            output::{
                decode_engine_core_outputs, EngineCoreOutput, EngineCoreOutputs,
                RequestBatchOutputs,
            },
            stats::SchedulerStats,
        },
    };

    // Stats-only messages from vLLM's own encoder
    // (`vllm.v1.serial_utils.MsgpackEncoder`, vLLM 0.35.0 unless named),
    // `EngineCoreOutputs(engine_index, scheduler_stats, timestamp=1.5)` with
    // the stats built through `PrefixCacheStats.record` as the scheduler
    // builds them. The counts each test expects are what vLLM's frontend adds
    // to `vllm:prompt_tokens_cached_by_source` for that step
    // (`PrometheusStatLogger.record`). Both are regenerated by
    // `scripts/generate_cache_hits_golden.py`.
    /// Local hits only, no connector: two admissions (128 and 64 hits) and a
    /// preempted request's re-admission (96, not counted).
    const LOCAL_ONLY: &str = "
        990090de0014b06e756d5f72756e6e696e675f7265717302b06e756d5f77616974696e675f7265717301b86e
        756d5f736b69707065645f77616974696e675f7265717300b26e756d5f707265656d707465645f7265717300
        ba6e756d5f6b765f66657463685f726571735f62795f737461676580ac737465705f636f756e74657200ac63
        757272656e745f7761766500ae6b765f63616368655f7573616765cb3fe0000000000000b169746572617469
        6f6e5f7265636f72647390af7175657565645f776f726b6c6f6164c0b27072656669785f63616368655f7374
        61747388a57265736574c2a8726571756573747302a771756572696573cd01f4a468697473ccc0b270726565
        6d707465645f726571756573747301b1707265656d707465645f7175657269657364ae707265656d70746564
        5f6869747360ae686974735f62795f736f7572636580bc636f6e6e6563746f725f7072656669785f63616368
        655f7374617473c0b86b765f63616368655f6576696374696f6e5f6576656e747390b3737065635f6465636f
        64696e675f7374617473c0b26b765f636f6e6e6563746f725f7374617473c0b265635f636f6e6e6563746f72
        5f7374617473c0b577616974696e675f6c6f72615f616461707465727380b572756e6e696e675f6c6f72615f
        616461707465727380af6375646167726170685f7374617473c0aa706572665f7374617473c0cb3ff8000000
        000000c0c0c0c0c0
    ";

    /// A connector with host and disk tiers and a P2P hit; one admission whose
    /// split does not sum to its hits (vLLM records it as
    /// `external_unspecified`) and a preempted re-admission (not counted).
    const CONNECTOR_TIERS: &str = "
        990090de0014b06e756d5f72756e6e696e675f7265717303b06e756d5f77616974696e675f7265717300b86e
        756d5f736b69707065645f77616974696e675f7265717300b26e756d5f707265656d707465645f7265717300
        ba6e756d5f6b765f66657463685f726571735f62795f737461676580ac737465705f636f756e74657200ac63
        757272656e745f7761766500ae6b765f63616368655f7573616765cb3fd0000000000000b169746572617469
        6f6e5f7265636f72647390af7175657565645f776f726b6c6f6164c0b27072656669785f63616368655f7374
        61747388a57265736574c2a8726571756573747301a771756572696573cd0200a468697473cd0100b2707265
        656d707465645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465
        645f6869747300ae686974735f62795f736f7572636580bc636f6e6e6563746f725f7072656669785f636163
        68655f737461747388a57265736574c2a8726571756573747303a771756572696573cd0160a468697473cce0
        b2707265656d707465645f726571756573747301b1707265656d707465645f7175657269657340ae70726565
        6d707465645f6869747340ae686974735f62795f736f7572636584a4686f7374cc80a46469736b20a3703270
        30b465787465726e616c5f756e73706563696669656410b86b765f63616368655f6576696374696f6e5f6576
        656e747390b3737065635f6465636f64696e675f7374617473c0b26b765f636f6e6e6563746f725f73746174
        73c0b265635f636f6e6e6563746f725f7374617473c0b577616974696e675f6c6f72615f6164617074657273
        80b572756e6e696e675f6c6f72615f616461707465727380af6375646167726170685f7374617473c0aa7065
        72665f7374617473c0cb3ff8000000000000c0c0c0c0c0
    ";

    /// A tier this client does not know (`cxl`), as a newer engine would send
    /// it.
    const UNKNOWN_TIER: &str = "
        990090de0014b06e756d5f72756e6e696e675f7265717301b06e756d5f77616974696e675f7265717300b86e
        756d5f736b69707065645f77616974696e675f7265717300b26e756d5f707265656d707465645f7265717300
        ba6e756d5f6b765f66657463685f726571735f62795f737461676580ac737465705f636f756e74657200ac63
        757272656e745f7761766500ae6b765f63616368655f7573616765cb3fc0000000000000b169746572617469
        6f6e5f7265636f72647390af7175657565645f776f726b6c6f6164c0b27072656669785f63616368655f7374
        61747388a57265736574c2a8726571756573747301a77175657269657340a46869747300b2707265656d7074
        65645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465645f6869
        747300ae686974735f62795f736f7572636580bc636f6e6e6563746f725f7072656669785f63616368655f73
        7461747388a57265736574c2a8726571756573747301a771756572696573cc80a46869747350b2707265656d
        707465645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465645f
        6869747300ae686974735f62795f736f7572636582a4686f737410a363786c40b86b765f63616368655f6576
        696374696f6e5f6576656e747390b3737065635f6465636f64696e675f7374617473c0b26b765f636f6e6e65
        63746f725f7374617473c0b265635f636f6e6e6563746f725f7374617473c0b577616974696e675f6c6f7261
        5f616461707465727380b572756e6e696e675f6c6f72615f616461707465727380af6375646167726170685f
        7374617473c0aa706572665f7374617473c0cb3ff8000000000000c0c0c0c0c0
    ";

    /// A decode step with a connector: nothing admitted, nothing cached.
    const NO_HITS: &str = "
        990090de0014b06e756d5f72756e6e696e675f7265717304b06e756d5f77616974696e675f7265717300b86e
        756d5f736b69707065645f77616974696e675f7265717300b26e756d5f707265656d707465645f7265717300
        ba6e756d5f6b765f66657463685f726571735f62795f737461676580ac737465705f636f756e74657200ac63
        757272656e745f7761766500ae6b765f63616368655f7573616765cb3fe8000000000000b169746572617469
        6f6e5f7265636f72647390af7175657565645f776f726b6c6f6164c0b27072656669785f63616368655f7374
        61747388a57265736574c2a8726571756573747300a77175657269657300a46869747300b2707265656d7074
        65645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465645f6869
        747300ae686974735f62795f736f7572636580bc636f6e6e6563746f725f7072656669785f63616368655f73
        7461747388a57265736574c2a8726571756573747300a77175657269657300a46869747300b2707265656d70
        7465645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465645f68
        69747300ae686974735f62795f736f7572636580b86b765f63616368655f6576696374696f6e5f6576656e74
        7390b3737065635f6465636f64696e675f7374617473c0b26b765f636f6e6e6563746f725f7374617473c0b2
        65635f636f6e6e6563746f725f7374617473c0b577616974696e675f6c6f72615f616461707465727380b572
        756e6e696e675f6c6f72615f616461707465727380af6375646167726170685f7374617473c0aa706572665f
        7374617473c0cb3ff8000000000000c0c0c0c0c0
    ";

    /// vLLM 0.31.0, before the split by tier: local hits (64) and connector
    /// hits (96) without `hits_by_source`, and a preempted re-admission (64,
    /// not counted).
    const BEFORE_SPLIT: &str = "
        980090de0011b06e756d5f72756e6e696e675f7265717302b06e756d5f77616974696e675f7265717300b86e
        756d5f736b69707065645f77616974696e675f7265717300ac737465705f636f756e74657200ac6375727265
        6e745f7761766500ae6b765f63616368655f7573616765cb3fe0000000000000b1697465726174696f6e5f64
        657461696c73c0b27072656669785f63616368655f737461747387a57265736574c2a8726571756573747301
        a771756572696573cd0100a46869747340b2707265656d707465645f726571756573747300b1707265656d70
        7465645f7175657269657300ae707265656d707465645f6869747300bc636f6e6e6563746f725f7072656669
        785f63616368655f737461747387a57265736574c2a8726571756573747301a771756572696573ccc0a46869
        747360b2707265656d707465645f726571756573747301b1707265656d707465645f7175657269657340ae70
        7265656d707465645f6869747340b86b765f63616368655f6576696374696f6e5f6576656e747390b3737065
        635f6465636f64696e675f7374617473c0b26b765f636f6e6e6563746f725f7374617473c0b265635f636f6e
        6e6563746f725f7374617473c0b577616974696e675f6c6f72615f616461707465727380b572756e6e696e67
        5f6c6f72615f616461707465727380af6375646167726170685f7374617473c0aa706572665f7374617473c0
        cb3ff8000000000000c0c0c0c0
    ";

    fn decoded(message: &str) -> RequestBatchOutputs {
        decode_engine_core_outputs(&[Bytes::from(hex(message))])
            .expect("vLLM's message decodes")
            .into_request_batch()
            .expect("a stats-only message is a request batch")
    }

    /// Counts in [`CacheHitSource::ALL`] order: device, host, p2p, disk,
    /// external_unspecified.
    fn counts(tokens: [u64; 5]) -> CacheHits {
        CacheHitSource::ALL
            .into_iter()
            .zip(tokens)
            .fold(CacheHits::default(), |hits, (source, tokens)| {
                hits.with(source, tokens)
            })
    }

    /// A step's cached prompt tokens by source are the ones vLLM's frontend
    /// counts for it: the local hits as `device`, the connector's by the
    /// tier it names, a preempted request's re-admission in neither.
    #[test]
    fn a_step_counts_what_the_engines_frontend_counts() {
        for (message, engine_index, expected) in [
            (LOCAL_ONLY, 0, [192, 0, 0, 0, 0]),
            (CONNECTOR_TIERS, 0, [256, 128, 48, 32, 16]),
        ] {
            let batch = decoded(message);
            assert_eq!(batch.engine_index, engine_index);
            assert_eq!(batch.cache_hits.as_deref(), Some(&counts(expected)));
        }
    }

    /// A tier this client does not know counts as `external_unspecified`.
    /// vLLM's own frontend refuses such a message as it decodes it; the
    /// tokens were cached all the same, and the batch carries outputs.
    #[test]
    fn a_tier_this_client_does_not_know_counts_as_external_unspecified() {
        assert_eq!(
            decoded(UNKNOWN_TIER).cache_hits.as_deref(),
            Some(&counts([0, 16, 0, 0, 64]))
        );
    }

    /// A split of a shape this client does not expect costs only the counts
    /// it cannot read, never the step: CONNECTOR_TIERS with `host` sent as a
    /// float and `disk` under an integer key. The float is skipped, the
    /// integer key counts as an unknown tier's, and the load still decodes.
    #[test]
    fn a_split_of_an_unexpected_shape_still_decodes_its_step() {
        // "host": 128, "disk": 32 becomes "host": 1.5, 7: 32.
        let sent = "a4686f7374cc80a46469736b20";
        assert!(CONNECTOR_TIERS.contains(sent));
        let reshaped = CONNECTOR_TIERS.replace(sent, "a4686f7374cb3ff80000000000000720");
        let batch = decoded(&reshaped);
        assert_eq!(
            batch.cache_hits.as_deref(),
            Some(&counts([256, 0, 48, 0, 48]))
        );
        assert_eq!(
            batch.scheduler_stats.map(|stats| stats.num_running_reqs),
            Some(3)
        );
    }

    /// A cache record of a shape this client does not expect costs only its
    /// own counts, never the step: with either record sent as any shape but a
    /// map, the batch's generated tokens and load decode as sent, and the
    /// other record still counts.
    #[test]
    fn a_record_of_an_unexpected_shape_still_decodes_its_step() {
        use rmpv::Value;

        let sent = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "r".to_string().into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                ..Default::default()
            }),
            cache_hits: Some(Box::new(counts([64, 32, 0, 0, 0]))),
            ..Default::default()
        });
        let bytes = encode_msgpack(&sent).unwrap();
        let message = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
        for (record, left) in [
            ("prefix_cache_stats", counts([0, 32, 0, 0, 0])),
            ("connector_prefix_cache_stats", counts([64, 0, 0, 0, 0])),
        ] {
            for shape in [
                Value::Nil,
                Value::from(false),
                Value::from(1u64),
                Value::from(-1i64),
                Value::from(1.5f64),
                Value::from("hits"),
                Value::Binary(vec![1]),
                Value::Array(vec![Value::from(64u64)]),
                Value::Ext(1, vec![1]),
            ] {
                let mut reshaped = message.clone();
                let Value::Array(fields) = &mut reshaped else {
                    panic!("the batch is an array")
                };
                let Value::Map(stats) = &mut fields[2] else {
                    panic!("the scheduler stats are a map")
                };
                let value = stats
                    .iter_mut()
                    .find_map(|(key, value)| (key.as_str() == Some(record)).then_some(value))
                    .expect("the mock sends both records");
                *value = shape.clone();
                let mut bytes = Vec::new();
                rmpv::encode::write_value(&mut bytes, &reshaped).unwrap();
                let batch = decode_engine_core_outputs(&[Bytes::from(bytes)])
                    .unwrap_or_else(|error| panic!("{shape} as {record}: {error}"))
                    .into_request_batch()
                    .expect("a request batch");
                let tokens: Vec<_> = batch
                    .outputs
                    .iter()
                    .map(|output| (output.request_id.as_ref(), output.new_token_ids.clone()))
                    .collect();
                assert_eq!(tokens, [("r", vec![7])], "{shape} as {record}");
                assert_eq!(
                    batch.scheduler_stats.map(|stats| stats.num_running_reqs),
                    Some(1),
                    "{shape} as {record}"
                );
                assert_eq!(
                    batch.cache_hits.as_deref(),
                    Some(&left),
                    "{shape} as {record}"
                );
            }
        }
    }

    /// Every shape msgpack carries reads as no count wherever a record holds
    /// it, and leaves the rest of the record readable: as a split's value
    /// (that tier's tokens are skipped), as `hits`, and as `hits_by_source`
    /// (anything but a map is no split, so the hits count as
    /// `external_unspecified`).
    #[test]
    fn every_shape_in_a_cache_record_reads_as_no_count() {
        use rmpv::Value;

        let read = |hits: Value, by_source: Value| -> WireCacheStats {
            let record = Value::Map(vec![
                (Value::from("hits"), hits),
                (Value::from("hits_by_source"), by_source),
                (Value::from("requests"), Value::from(1u64)),
            ]);
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &record).unwrap();
            rmp_serde::from_slice(&bytes).expect("any shape decodes")
        };
        for shape in [
            Value::Nil,
            Value::from(true),
            Value::from(-1i64),
            Value::from(1.5f64),
            Value::from("disk"),
            Value::Binary(vec![1]),
            Value::Array(vec![Value::from(1u64)]),
            Value::Map(vec![(Value::from("host"), Value::from(1u64))]),
            Value::Ext(1, vec![1]),
        ] {
            let split = Value::Map(vec![
                (Value::from("host"), shape.clone()),
                (Value::from("disk"), Value::from(8u64)),
            ]);
            assert_eq!(
                read(Value::from(8u64), split).hits_by_source,
                Some(counts([0, 0, 0, 8, 0])),
                "{shape} as a split's value"
            );
            assert_eq!(read(shape.clone(), Value::Nil).hits, 0, "{shape} as hits");
            let connector = read(Value::from(8u64), shape.clone());
            let expected = match shape {
                Value::Map(_) => counts([0, 1, 0, 0, 0]),
                _ => counts([0, 0, 0, 0, 8]),
            };
            assert_eq!(connector.by_source(), expected, "{shape} as hits_by_source");
        }
    }

    /// A step that admitted nothing from a cache carries no counts: the box
    /// exists only on steps with hits.
    #[test]
    fn a_step_without_hits_carries_none() {
        let batch = decoded(NO_HITS);
        assert_eq!(batch.cache_hits, None);
        assert!(batch.scheduler_stats.is_some());
    }

    /// An engine before 0.32 sends the connector's hits without the split;
    /// they count as `external_unspecified`, this client's choice, since that
    /// engine's frontend serves no split at all.
    #[test]
    fn an_engine_before_the_split_counts_its_connector_hits_as_external_unspecified() {
        assert_eq!(
            decoded(BEFORE_SPLIT).cache_hits.as_deref(),
            Some(&counts([64, 0, 0, 0, 96]))
        );
    }

    /// The send side writes what the decode side reads, so a mock engine can
    /// report cached tokens: every source, and the local record alone.
    #[test]
    fn the_send_side_writes_what_the_decode_side_reads() {
        for hits in [counts([7, 6, 5, 4, 3]), counts([9, 0, 0, 0, 0])] {
            let sent = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                scheduler_stats: Some(SchedulerStats::default()),
                cache_hits: Some(Box::new(hits)),
                ..Default::default()
            });
            let back = decode_engine_core_outputs(&[Bytes::from(encode_msgpack(&sent).unwrap())])
                .unwrap()
                .into_request_batch()
                .expect("a request batch");
            assert_eq!(back.cache_hits.as_deref(), Some(&hits));
        }
    }
}
