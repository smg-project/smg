//! The stage entries of a profile: the parameter record of each built-in
//! scorer, of the `has-room` filter and of the two pickers a document writes
//! with parameters, the typed stages ([`ScoreStage`], [`FilterStage`],
//! [`PickStage`]) and the entries a document writes ([`ScoreSpec`],
//! [`FilterSpec`], [`PickSpec`]), with how each entry is serialized, read
//! and stated in the schema.

use std::{borrow::Cow, collections::BTreeMap, fmt};

use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    ser::SerializeMap,
    Deserialize, Deserializer, Serialize, Serializer,
};

use super::{
    is_default, keyed_once, PolicySpec, RefusalSpec, COST_PARAMETER_LIMIT, FILTERS, PICKERS,
    RELATIVE_MARGIN_LIMIT, SCORERS, SIGNAL_NAME_PATTERN, TYPED_PICKERS,
};
use crate::stages::{
    cost_terms::{CostTerm, SIGNAL_FAMILY},
    filters::HasRoomRule,
    scorers::LeastCost,
};

fn one() -> f32 {
    1.0
}

/// A scorer with no parameters of its own: its weight alone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Weight {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
}

impl Default for Weight {
    fn default() -> Self {
        Self { weight: 1.0 }
    }
}

/// The least-load scorer: the expected wait from token work over the drain
/// rate, with a convex KV-pressure barrier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct LeastLoadParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// The weight of the KV-pressure barrier in the expected wait; at or
    /// above zero (default 0.15).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub kv_pressure_weight: Option<f32>,
    /// The token-work estimate for a request whose count is unknown; above
    /// zero (default 1024).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub mean_prefill_tokens: Option<u32>,
    /// The drain rate assumed when no candidate reports a live one, in
    /// tokens per second; above zero (default 2000).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub default_throughput: Option<f32>,
}

impl Default for LeastLoadParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            kv_pressure_weight: None,
            mean_prefill_tokens: None,
            default_throughput: None,
        }
    }
}

/// Where prefix affinity reads placements from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum AffinitySource {
    /// The index of cache events alone.
    Index,
    /// The record of the prefixes sent alone.
    Predictor,
    /// Each worker by what is held of it: its cache events where the
    /// model's index holds a block for it, and the prefixes sent to it
    /// where the index holds none. That is for a
    /// request no placement map names: under a hash index a single request
    /// whose host lends its map can be named by that map alone. Of the
    /// others, a request hashed by its text can read the prefixes sent to every
    /// worker, since cache events are token blocks, and a single request
    /// of token ids under a model whose index holds a block can be read from
    /// the index alone. A request whose host names its holders itself is
    /// read by that naming alone, and by no map.
    /// Under an index of the kind `tree`, the in-process engine reads its
    /// own record of sent prefixes for a single request only where the
    /// request's profile is handed a whole column. Where it names any
    /// other single request its rows, it names sent prefixes only from a
    /// tree its host lends, by the entry the host names for the request:
    /// with no tree lent, or no entry named, it names none. A side of a
    /// pair is read worker by worker, as the first sentence says, unless
    /// it is decided inside a token tree its host lends for the side's
    /// phase: that tree then names the side's holders, and the record of
    /// sent prefixes is neither read nor written for the side.
    #[default]
    Merged,
}

/// The spill gate of prefix affinity: when the affine worker is loaded this
/// far past the least-loaded one, the request spills to the latter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SpillParams {
    /// The absolute part of the gate, in requests (default 64).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs: Option<u32>,
    /// The relative part of the gate; at least 1 (default 1.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0))]
    pub rel: Option<f32>,
    /// The gate's floor from the held prefix, in tokens (default 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_margin_tokens: Option<u32>,
    /// Count a send to a worker that holds the request's head at the
    /// prompt it has left to prefill (default false). The profile's tally
    /// of sends counts the send's tokens less the tokens its decision says
    /// the worker holds, never under the mean prefill of the profile's
    /// `least-load` and never over the whole prompt. A decode's send, a
    /// send that states no size and a send whose decision states no
    /// holding count whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncached_credit: Option<bool>,
}

/// The prefix-affinity scorer: the matched prefix share per candidate, with
/// the match threshold, the spill gate and the placement source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PrefixAffinityParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// The matched share under which a request is balanced instead of
    /// pinned; between 0 and 1 (default 0.3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub threshold: Option<f32>,
    /// The decay of a holder's match by its waiting backlog; at or above
    /// zero (default 0, off). The match is divided by `1 + decay * x`:
    /// `x` is the holder's waiting uncached tokens above the least among
    /// the holders that report, in blocks, over the request's blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub decay: Option<f32>,
    /// The temperature of the draw among the workers that hold a part of
    /// the request's prefix; at or above zero (default 0, off). A holder
    /// weighs `exp((held - deepest) / (spread * temperature))` by the
    /// blocks it holds: the spread is the deepest match less the
    /// shallowest. The holder drawn names the match that leads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0))]
    pub temperature: Option<f32>,
    /// Where placements come from (default `merged`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<AffinitySource>,
    /// How long a request the profile sent names its worker as a holder
    /// of the request's prefix before the engine reports the blocks, in
    /// milliseconds (default 0, off). Read under `source: merged` and a
    /// tree index, for a model whose index of cache events holds a block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accounting_ttl_ms: Option<u64>,
    /// The spill gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<SpillParams>,
    /// Score runner-up prefix holders proportionally between `0.5` and `1.0`
    /// (`0.5 + 0.5 * matched / best`) instead of collapsing all non-deepest
    /// holders to `0.5` (default `false`). Under a `decay`, scores by decayed
    /// standing over the leading standing (`0.5 + 0.5 * stands / lead`), so a
    /// deepest holder with more backlog also scores in `(0.5, 1.0)`. Cannot be
    /// enabled with `temperature` above zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proportional: Option<bool>,
}

impl Default for PrefixAffinityParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            threshold: None,
            decay: None,
            temperature: None,
            source: None,
            accounting_ttl_ms: None,
            spill: None,
            proportional: None,
        }
    }
}

impl PrefixAffinityParams {
    /// The accounting time the stage reads, in milliseconds: the one it
    /// writes, where its source reads sent prefixes beside cache events
    /// (`merged`). Zero under any other source: a stage that reads one of
    /// the two alone has no use of a time.
    pub(crate) fn accounting_time(&self) -> u64 {
        match self.source.unwrap_or_default() {
            AffinitySource::Merged => self.accounting_ttl_ms.unwrap_or(0),
            AffinitySource::Index | AffinitySource::Predictor => 0,
        }
    }
}

/// The KV limits of the affinity stages. Where a candidate that `prefix-affinity`
/// would prefer for a request is past one, load decides that request;
/// `warmup-slice` passes over such a candidate. The stage orders nothing
/// itself. All `kv-pressure` entries of a profile write the same limits;
/// limits that are off (1 and above) count as the same.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct KvPressureParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// A candidate's KV usage above the coldest candidate's; above zero, 1
    /// and above switches the limit off (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub spread: Option<f32>,
    /// A candidate's own KV usage; above zero, 1 and above switches the
    /// limit off (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub ceiling: Option<f32>,
}

impl Default for KvPressureParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            spread: None,
            ceiling: None,
        }
    }
}

/// The warm-up slice: the share of misses offered to workers whose index is
/// still thin. The in-process engine names a single request no warming
/// worker while the model's index of cache events holds no block, nor
/// under an index of the kind `tree` where `prefix-affinity` reads sent
/// prefixes alone and no stage reads the index's holders. A profile that
/// is handed a whole column is ruled by its column in both cases, and a
/// host that names a request's rows itself is read as it names them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct WarmupSliceParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// How long after admission a worker counts as warming, in seconds; 0
    /// switches the age rule off (default 60).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secs: Option<u64>,
    /// The share of misses offered to warming workers; between 0 and 1
    /// (default 0.25).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub share: Option<f32>,
    /// The index growth after which a worker is warm, in blocks (default
    /// 1024).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks: Option<u64>,
    /// The share of the fleet's median index under which a worker is thin;
    /// between 0 and 1, 0 keeps the age rule alone (default 0.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub thin_ratio: Option<f32>,
    /// One hit in this many is diverted to a thin worker; 0 switches the
    /// diversion off (default 8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divert_every: Option<u64>,
    /// The index overlap share at or under which a hit counts as a miss
    /// for the slice; between 0 and 1 (default 0.3, the affinity
    /// threshold's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 0.0, max = 1.0))]
    pub miss_share: Option<f32>,
}

impl Default for WarmupSliceParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            secs: None,
            share: None,
            blocks: None,
            thin_ratio: None,
            divert_every: None,
            miss_share: None,
        }
    }
}

/// The bucket scorer: prefill placement by request size, over ranges of
/// sizes. A cut of the ranges falls due each interval and is made, from the
/// tokens booked on the workers, where a worker's share of them moved by
/// more than a factor of two since the last cut or the listing changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BucketParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// The absolute part of the balance rule, in booked tokens (default 64).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_threshold: Option<u32>,
    /// The relative part of the balance rule; at least 1 (default 1.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0))]
    pub rel_threshold: Option<f32>,
    /// The bookings' window and the cut's cadence, in seconds; above zero
    /// (default 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub adjust_interval_s: Option<u32>,
}

impl Default for BucketParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            abs_threshold: None,
            rel_threshold: None,
            adjust_interval_s: None,
        }
    }
}

/// The bounded-load rule of the consistent-hash scorer: a ring owner whose
/// requests in flight are past both parts of the rule over the candidates'
/// mean, the request being placed counted in the mean, is passed over. A
/// prefix keyed at a boundary is then tried at the next boundary down. A
/// request no owner keeps is scored as one with no key: the profile's next
/// stage places it, and in a profile with no stage after the ring the picker
/// draws among every candidate, the passed owner among them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BoundedLoadParams {
    /// The relative part of the rule; at least 1 (default 1.25).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1.0))]
    pub factor: Option<f64>,
    /// The absolute part of the rule, in requests (default 10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abs_margin: Option<u32>,
}

/// The consistent-hash scorer: a per-model ring keyed by the routing key
/// and, under `prefix_tokens`, by the prefix of a request that carries none,
/// with a bounded-load rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ConsistentHashParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// The depth in tokens at which a request with no routing key is keyed
    /// by its prefix through the last whole block at or under the depth, so at
    /// least one block of the view's block size and at most the blocks a
    /// request carries. Under the view's `boundaries` a request that reaches
    /// one is keyed there instead, at the deepest it reaches. The depth is
    /// checked in the view's token blocks and read in the blocks a request
    /// was hashed by. A host that hashes a text request by windows of the
    /// block size times four bytes gives it the checked depth in windows,
    /// as a token request has it in blocks. Under a block size
    /// an engine published above the depth a request has no key. Where
    /// the request's caller lends its ring no block is read: the request
    /// is keyed at the token, at each boundary it reaches or else at the
    /// depth, a shorter request whole, and a text at four characters a
    /// token. The check of a host whose catalog says it lends its ring
    /// holds the depth and each of the view's boundaries under such a ring
    /// to no block where that ring places the profile: every ring of the
    /// profile is cut at this one depth, and no binding names the profile as
    /// a shadow. A routing key the request's own id handed (a `rid` source)
    /// leads no prompt under this form: it names the session alone, and
    /// the request is keyed by its prefix as one with no routing key. A
    /// gateway's frame states to a controller where the key came from.
    /// The frame of a host older than that field states nothing, and
    /// under it the id's key places as any other. Absent, a request with
    /// no routing key has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(range(min = 1))]
    pub prefix_tokens: Option<u32>,
    /// The bounded-load rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounded_load: Option<BoundedLoadParams>,
    /// While a `single` binding steers (`shed_when_all_vetoed: false`) among regular
    /// workers, let a session key bypass `not-overloaded` for the whole ring walk.
    /// The owner is the first worker the key maps to. It can take the request even
    /// after reaching a load threshold. If it is down, an overloaded successor can
    /// win ahead of a free worker. Session keys come from a configured header,
    /// request ID (`rid`) or issued session ID. Client keys do not qualify.
    /// Only a lone ring without `prefix_tokens` or `bounded_load` under bare
    /// `best` accepts `true`. In `smg.policy/v1` that ring defaults to `true`.
    /// All others default to `false`, which keeps the overload filter in effect.
    // An audit must preserve an explicit false so older readers reject the document.
    #[serde(
        default,
        deserialize_with = "bool_if_present",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(with = "bool")]
    pub session_key_keeps_overloaded_owner: Option<bool>,
}

fn bool_if_present<'de, D: Deserializer<'de>>(value: D) -> Result<Option<bool>, D::Error> {
    bool::deserialize(value).map(Some)
}

impl Default for ConsistentHashParams {
    fn default() -> Self {
        Self {
            weight: 1.0,
            prefix_tokens: None,
            bounded_load: None,
            session_key_keeps_overloaded_owner: None,
        }
    }
}

impl ConsistentHashParams {
    /// An omitted v1 setting must give the same pick on either side of a failover.
    pub(super) fn keeps_overloaded_owner(
        &self,
        scorers: usize,
        pick: &PickSpec,
    ) -> Result<bool, &'static str> {
        let reason = if self.prefix_tokens.is_some() {
            "valid with prefix_tokens"
        } else if self.bounded_load.is_some() {
            "valid with bounded_load"
        } else if scorers != 1 {
            "valid alongside another scorer"
        } else if pick.name() != "best" {
            "valid under a picker other than best"
        } else if !matches!(pick, PickSpec::Name(_)) {
            "valid with parameters on best"
        } else {
            return Ok(self.session_key_keeps_overloaded_owner.unwrap_or(true));
        };
        match self.session_key_keeps_overloaded_owner {
            Some(true) => Err(reason),
            Some(false) | None => Ok(false),
        }
    }
}

impl PolicySpec {
    /// Compare settings in the saved ring's spelling so the supplied policy keeps its digest.
    pub(in crate::document) fn match_saved_ring_defaults(&mut self, given: &Self) {
        for (name, profile) in &mut self.profiles {
            let Some(saved) = given.profiles.get(name) else {
                continue;
            };
            let ([printed], [written]) = (&mut profile.score[..], &saved.score[..]) else {
                continue;
            };
            let mut ring = match written {
                ScoreSpec::Name(name) if name == "consistent-hash" => {
                    ConsistentHashParams::default()
                }
                ScoreSpec::Params(ScoreStage::ConsistentHash(params)) => params.clone(),
                _ => continue,
            };
            if ring.session_key_keeps_overloaded_owner.is_some()
                || ring.keeps_overloaded_owner(1, &saved.pick) != Ok(true)
            {
                continue;
            }
            ring.session_key_keeps_overloaded_owner = Some(true);
            if *printed == ScoreSpec::Params(ScoreStage::ConsistentHash(ring)) {
                printed.clone_from(written);
            }
        }
    }
}

/// The resident-work scorer: the context tokens resident on a candidate,
/// and a price in tokens for every request it holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct ResidentWorkParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub weight: f32,
    /// What one request a candidate holds adds to its resident tokens, in
    /// context tokens; zero compares the tokens alone.
    pub request_tokens: u32,
}

/// The least-cost scorer: a sum of a row's fields times their coefficients,
/// in the document's units. Lower cost scores higher.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct LeastCostParams {
    /// The scorer's weight in the profile's combined score.
    #[serde(default = "one")]
    #[schemars(extend("exclusiveMinimum" = 0, "maximum" = COST_PARAMETER_LIMIT))]
    pub weight: f32,
    /// Field names and their coefficients. At least one field is required.
    /// A name written `signal.<name>` reads a signal the document declares.
    #[serde(deserialize_with = "keyed_once")]
    #[schemars(extend(
        "minProperties" = 1,
        "propertyNames" = {
            "anyOf": [
                { "enum": CostTerm::NAMES.map(|(name, _)| name) },
                { "pattern": signal_pattern() }
            ]
        },
        "additionalProperties" = {
            "type": "number",
            "format": "double",
            "minimum": -COST_PARAMETER_LIMIT,
            "maximum": COST_PARAMETER_LIMIT,
            "not": { "const": 0 }
        }
    ))]
    pub terms: BTreeMap<String, f64>,
    /// How far above the least cost a row still ties for the top score: the
    /// map of its two parts, or a bare number, the absolute margin.
    #[serde(default, deserialize_with = "absolute_or_parts")]
    #[schemars(with = "AbsoluteOrParts")]
    pub margin: CostMargin,
    /// What a row costs when a named value is missing. Required for terms
    /// that read a report or a signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unreported: Option<Unreported>,
}

/// How to cost a row that lacks a value a term reads.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, JsonSchema)]
#[serde(
    rename_all = "kebab-case",
    deny_unknown_fields,
    into = "UnreportedEntry"
)]
#[schemars(!into)]
#[non_exhaustive]
pub enum Unreported {
    /// Start at the least cost among the reported rows handed to the scorer,
    /// or zero if none report, and add `request_cost` for each request in flight.
    OverLeast {
        #[schemars(extend("minimum" = 0, "maximum" = COST_PARAMETER_LIMIT))]
        request_cost: f64,
    },
    /// Sum the row's available values. A missing value adds nothing.
    MissingAsZero,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "kebab-case")]
enum UnreportedEntry {
    MissingAsZero,
    #[serde(untagged)]
    OverLeast {
        #[serde(rename = "over-least")]
        over_least: RequestCost,
    },
}

struct OverLeastKey;

impl<'de> Deserialize<'de> for OverLeastKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Key;

        impl Visitor<'_> for Key {
            type Value = OverLeastKey;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("`over-least`")
            }

            fn visit_str<E: de::Error>(self, key: &str) -> Result<Self::Value, E> {
                match key {
                    "over-least" => Ok(OverLeastKey),
                    "missing-as-zero" => Err(E::custom(
                        "write `missing-as-zero` as a bare string with no colon, or `{ over-least: { request_cost } }`",
                    )),
                    other => Err(E::unknown_field(other, &["over-least"])),
                }
            }
        }

        deserializer.deserialize_identifier(Key)
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestCost {
    request_cost: f64,
}

impl<'de> Deserialize<'de> for Unreported {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UnreportedVisitor;

        impl<'de> Visitor<'de> for UnreportedVisitor {
            type Value = Unreported;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("`missing-as-zero` or `{ over-least: { request_cost } }`")
            }

            fn visit_str<E: de::Error>(self, word: &str) -> Result<Self::Value, E> {
                if word == "missing-as-zero" {
                    Ok(Unreported::MissingAsZero)
                } else {
                    Err(E::invalid_value(de::Unexpected::Str(word), &self))
                }
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut over_least = None;
                while map.next_key::<OverLeastKey>()?.is_some() {
                    if over_least.is_some() {
                        return Err(de::Error::duplicate_field("over-least"));
                    }
                    over_least = Some(map.next_value::<RequestCost>()?);
                }
                let Some(RequestCost { request_cost }) = over_least else {
                    return Err(de::Error::missing_field("over-least"));
                };
                Ok(Unreported::OverLeast { request_cost })
            }
        }

        deserializer.deserialize_any(UnreportedVisitor)
    }
}

impl From<Unreported> for UnreportedEntry {
    fn from(unreported: Unreported) -> Self {
        match unreported {
            Unreported::MissingAsZero => Self::MissingAsZero,
            Unreported::OverLeast { request_cost } => Self::OverLeast {
                over_least: RequestCost { request_cost },
            },
        }
    }
}

/// The sum of the absolute and relative margins. Both default to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
#[non_exhaustive]
pub struct CostMargin {
    /// In cost units.
    #[schemars(extend("minimum" = 0, "maximum" = COST_PARAMETER_LIMIT))]
    pub absolute: f64,
    /// A share of the magnitude of the least cost.
    #[schemars(extend("minimum" = 0, "maximum" = RELATIVE_MARGIN_LIMIT))]
    pub relative: f64,
}

/// Reads a margin as a document writes it. A bare number is the absolute
/// margin, and a map is read part by part.
fn absolute_or_parts<'de, D: Deserializer<'de>>(deserializer: D) -> Result<CostMargin, D::Error> {
    struct MarginVisitor;

    impl<'de> Visitor<'de> for MarginVisitor {
        type Value = CostMargin;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a number, the absolute margin, or a map of `absolute` and `relative`")
        }

        fn visit_f64<E: de::Error>(self, absolute: f64) -> Result<CostMargin, E> {
            Ok(CostMargin {
                absolute,
                ..CostMargin::default()
            })
        }

        fn visit_i64<E: de::Error>(self, absolute: i64) -> Result<CostMargin, E> {
            self.visit_f64(absolute as f64)
        }

        fn visit_u64<E: de::Error>(self, absolute: u64) -> Result<CostMargin, E> {
            self.visit_f64(absolute as f64)
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<CostMargin, A::Error> {
            CostMargin::deserialize(de::value::MapAccessDeserializer::new(map))
        }
    }

    deserializer.deserialize_any(MarginVisitor)
}

/// The schema of a margin's two forms in a document. It holds no value.
enum AbsoluteOrParts {}

impl JsonSchema for AbsoluteOrParts {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> Cow<'static, str> {
        "AbsoluteOrParts".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "anyOf": [
                {
                    "description": "The absolute margin, in cost units.",
                    "type": "number",
                    "format": "double",
                    "minimum": 0,
                    "maximum": COST_PARAMETER_LIMIT
                },
                generator.subschema_for::<CostMargin>()
            ]
        })
    }
}

/// The `best` picker's parameters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BestParams {
    /// How many rows the picker draws where the host names the request's
    /// holders and the pool's warming rows: a pool of more than twice this
    /// many rows, and of at least 16, is decided by that sample and the
    /// named rows, any other by the whole pool. From 1 to 64.
    #[schemars(range(min = 1, max = 64))]
    pub sample: u32,
}

/// The `best-with-temperature` picker's parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct BestWithTemperatureParams {
    /// The temperature of the draw by score. A row weighs
    /// `exp((score - best) / (spread * temperature))`: the spread is the
    /// best combined score less the lowest. At or above zero; 0 picks as
    /// the `best` picker does. The draw covers every row: a
    /// `prefix-affinity` scorer's own `temperature` draws among the
    /// workers that hold the request's prefix.
    #[schemars(range(min = 0.0))]
    pub temperature: f32,
}

/// A scorer with its parameters, keyed by the scorer's name: `{ least-load:
/// { weight: 0.3 } }`. One key per entry; a second key or an unknown
/// parameter is refused by name.
#[derive(Clone, Debug, PartialEq, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum ScoreStage {
    LeastLoad(LeastLoadParams),
    LeastRequests(Weight),
    FewestSessions(Weight),
    SessionAffinity(Weight),
    PrefixAffinity(PrefixAffinityParams),
    KvPressure(KvPressureParams),
    WarmupSlice(WarmupSliceParams),
    Bucket(BucketParams),
    ConsistentHash(ConsistentHashParams),
    ResidentWork(ResidentWorkParams),
    LeastCost(LeastCostParams),
}

impl ScoreStage {
    /// The scorer's name, as the document spells it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::LeastLoad(_) => "least-load",
            Self::LeastRequests(_) => "least-requests",
            Self::FewestSessions(_) => "fewest-sessions",
            Self::SessionAffinity(_) => "session-affinity",
            Self::PrefixAffinity(_) => "prefix-affinity",
            Self::KvPressure(_) => "kv-pressure",
            Self::WarmupSlice(_) => "warmup-slice",
            Self::Bucket(_) => "bucket",
            Self::ConsistentHash(_) => "consistent-hash",
            Self::ResidentWork(_) => "resident-work",
            Self::LeastCost(_) => LeastCost::NAME,
        }
    }

    /// The scorer's weight in the profile's combined score.
    pub fn weight(&self) -> f32 {
        match self {
            Self::LeastLoad(p) => p.weight,
            Self::LeastRequests(p) | Self::FewestSessions(p) | Self::SessionAffinity(p) => p.weight,
            Self::PrefixAffinity(p) => p.weight,
            Self::KvPressure(p) => p.weight,
            Self::WarmupSlice(p) => p.weight,
            Self::Bucket(p) => p.weight,
            Self::ConsistentHash(p) => p.weight,
            Self::ResidentWork(p) => p.weight,
            Self::LeastCost(p) => p.weight,
        }
    }

    /// The stage a bare name stands for, with its parameters at their
    /// defaults; `None` for a name outside the catalog or one whose
    /// parameters have no default.
    pub(super) fn by_name(name: &str) -> Option<Self> {
        Some(match name {
            "least-load" => Self::LeastLoad(LeastLoadParams::default()),
            "least-requests" => Self::LeastRequests(Weight::default()),
            "fewest-sessions" => Self::FewestSessions(Weight::default()),
            "session-affinity" => Self::SessionAffinity(Weight::default()),
            "prefix-affinity" => Self::PrefixAffinity(PrefixAffinityParams::default()),
            "kv-pressure" => Self::KvPressure(KvPressureParams::default()),
            "warmup-slice" => Self::WarmupSlice(WarmupSliceParams::default()),
            "bucket" => Self::Bucket(BucketParams::default()),
            "consistent-hash" => Self::ConsistentHash(ConsistentHashParams::default()),
            _ => return None,
        })
    }
}

/// A filter reference: a bare name, a built-in mapped to its parameters
/// ([`FilterStage`]), or a name the catalog adds mapped to the parameters
/// its factory reads. A name YAML reads as no string (`true`, `7`, `~`) is
/// written in quotes.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum FilterSpec {
    Name(String),
    Params(FilterStage),
    /// A name that is no built-in's with parameters, mapped to what the
    /// document wrote under it. The map is kept as read so the validator
    /// can ask the catalog for the name first. Parsing refuses a repeated
    /// key.
    Added {
        name: String,
        written: serde_json::Value,
    },
}

impl FilterSpec {
    /// The filter's name as written.
    pub fn name(&self) -> &str {
        match self {
            Self::Name(name) | Self::Added { name, .. } => name,
            Self::Params(stage) => stage.name(),
        }
    }
}

impl From<FilterStage> for FilterSpec {
    fn from(stage: FilterStage) -> Self {
        Self::Params(stage)
    }
}

/// A built-in filter with its parameters, keyed by the filter's name:
/// `{ has-room: { used, capacity_per_worker } }`. One key per entry.
#[derive(Clone, Debug, PartialEq, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum FilterStage {
    HasRoom(HasRoomParams),
    HasCapacity(HasCapacityParams),
}

impl FilterStage {
    /// The filter's name, as the document spells it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::HasRoom(_) => HasRoomRule::NAME,
            Self::HasCapacity(_) => HAS_CAPACITY,
        }
    }

    /// Whether the stage is `has-capacity` and says that a pool its limits
    /// close on every worker is refused: `None` where it says nothing.
    pub(crate) fn refuses_when_all_overloaded(&self) -> Option<bool> {
        match self {
            Self::HasCapacity(p) => p.refuse_when_all_overloaded,
            Self::HasRoom(_) => None,
        }
    }

    pub(crate) fn overload_refusal(&self) -> Option<&RefusalSpec> {
        match self {
            Self::HasCapacity(p) => Some(&p.refusal),
            Self::HasRoom(_) => None,
        }
    }
}

/// The name of the filter that keeps a worker under its role limits.
const HAS_CAPACITY: &str = "has-capacity";

/// One stateless per-worker limit inside `has-capacity.limits`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(transform = super::metrics_required)]
#[non_exhaustive]
pub struct CapacityLimit {
    /// Each worker's limit: a number from 1e-12 to 1e12, `signal.<name>`, or `load.max_running`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "super::CapacityOrWindow")]
    pub limit: Option<Capacity>,
    /// What is measured against the limit: at least one metric, summed by multiplier.
    #[serde(default)]
    #[schemars(extend("minItems" = 1))]
    pub metrics: Vec<super::LoadLimitMetric>,
    /// Percentage kept free on each worker, a whole number from 0 to 99.
    #[serde(default, skip_serializing_if = "is_default")]
    #[schemars(extend("minimum" = 0, "maximum" = 99, "multipleOf" = 1))]
    pub headroom_percent: f64,
    /// Stateless filter limits keep no per-worker hysteresis; refused by path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) reopen_at_percent: Option<super::Written>,
}

/// `has-capacity` with its own stateless limits and what its profile does
/// where the filter refuses every worker it may take on overload. Written bare,
/// it leaves that to the binding's other profiles and its overload block.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct HasCapacityParams {
    /// Stateless per-worker limits for this filter alone. Empty falls back to
    /// the admission's load limits or the built-in thresholds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("maxItems" = super::MAX_ADMISSION_LOAD_LIMITS))]
    pub limits: Vec<CapacityLimit>,
    /// Refuse with `refusal.status` (default 503) when role load limits close every
    /// worker the profile may take. Left out, the binding's other profiles
    /// and its overload block decide. False, the profile's own scorers and
    /// picker choose among them, and no other profile of the binding may
    /// say true.
    #[serde(
        default,
        deserialize_with = "bool_if_present",
        skip_serializing_if = "Option::is_none"
    )]
    #[schemars(with = "bool")]
    pub refuse_when_all_overloaded: Option<bool>,
    /// Status (503 by default) and headers added to an overload refusal.
    #[serde(default, skip_serializing_if = "is_default")]
    pub refusal: RefusalSpec,
}

/// `has-room` by a rule: a worker has room where what it holds is at most
/// its capacity less the headroom,
/// `used <= (1 - headroom) * capacity_per_worker`.
/// The filter stays soft: where no worker has room, every worker stands.
/// Written bare, `has-room` reads the bit its host sets. A null under the
/// name, the slip of a bare name written with a colon, is refused with
/// both forms named, whichever reader takes the document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[serde(expecting = "a rule with `used` and `capacity_per_worker`, or the bare name `has-room`")]
#[non_exhaustive]
pub struct HasRoomParams {
    /// What a worker holds: field names and their coefficients, summed. At
    /// least one is required. A name written `signal.<name>` reads a signal
    /// the document declares. `request.max_output_tokens` reads the most
    /// tokens the request's answer may hold, so a coefficient above zero
    /// reserves room for the answer: a request that states no limit
    /// reserves none. Under a capacity that is a number, a field or a
    /// signal of the worker is required: the request's own values alone
    /// read nothing of a worker there. A worker that lacks a named value
    /// has no room.
    #[serde(deserialize_with = "keyed_once")]
    #[schemars(extend(
        "minProperties" = 1,
        "propertyNames" = {
            "anyOf": [
                { "enum": room_fields() },
                { "pattern": signal_pattern() }
            ]
        },
        "additionalProperties" = {
            "type": "number",
            "format": "double",
            "minimum": -COST_PARAMETER_LIMIT,
            "maximum": COST_PARAMETER_LIMIT,
            "not": { "const": 0 }
        }
    ))]
    pub used: BTreeMap<String, f64>,
    /// What one worker can hold, in the units of `used`: a number above
    /// zero, or a signal the document declares, written `signal.<name>`. A
    /// worker whose capacity reads zero or less has no room. A rule that
    /// leaves the word out is refused. An admission's load limit writes
    /// the same two forms in its `limit`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Capacity")]
    pub capacity_per_worker: Option<Capacity>,
    /// The share of the capacity kept free: from 0 to under 1.
    #[serde(default)]
    #[schemars(extend("minimum" = 0, "exclusiveMaximum" = 1))]
    pub headroom: f64,
    /// The word left the rule: it is written `capacity_per_worker`. A rule
    /// that still writes it is refused by this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "()")]
    pub(crate) capacity: Option<super::Written>,
}

/// The schema's pattern of a signal's name as a sum writes it: the
/// family's name before the signal names' own pattern
/// ([`SIGNAL_NAME_PATTERN`]), which is written once.
fn signal_pattern() -> String {
    format!(
        "^{}{}",
        SIGNAL_FAMILY.replace('.', r"\."),
        SIGNAL_NAME_PATTERN.trim_start_matches('^')
    )
}

/// The names `has-room` may sum: every term's, the request's size and its
/// output limit.
fn room_fields() -> Vec<&'static str> {
    let mut names: Vec<_> = CostTerm::NAMES.iter().map(|&(name, _)| name).collect();
    names.extend([HasRoomRule::REQUEST_TOKENS, HasRoomRule::OUTPUT_TOKENS]);
    names.sort_unstable();
    names
}

/// What a worker can hold: a number above zero in the units of `used`, or
/// the name of a value that holds one. A declared signal is such a value,
/// written `signal.<name>`. So is the worker's own running window,
/// `load.max_running`, as the `limit` of an admission's load limit and
/// nowhere else. Any other name is read and refused.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Capacity {
    Fixed(f64),
    /// A name as the document writes it: a declared signal's, or
    /// `load.max_running` under an admission's load limit.
    Field(String),
}

impl Serialize for Capacity {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Fixed(capacity) => serializer.serialize_f64(*capacity),
            Self::Field(name) => serializer.serialize_str(name),
        }
    }
}

impl<'de> Deserialize<'de> for Capacity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CapacityVisitor;

        impl Visitor<'_> for CapacityVisitor {
            type Value = Capacity;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a number, a declared signal written signal.<name>, or load.max_running \
                     under a load limit",
                )
            }

            fn visit_f64<E: de::Error>(self, capacity: f64) -> Result<Capacity, E> {
                Ok(Capacity::Fixed(capacity))
            }

            fn visit_i64<E: de::Error>(self, capacity: i64) -> Result<Capacity, E> {
                Ok(Capacity::Fixed(capacity as f64))
            }

            fn visit_u64<E: de::Error>(self, capacity: u64) -> Result<Capacity, E> {
                Ok(Capacity::Fixed(capacity as f64))
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Capacity, E> {
                Ok(Capacity::Field(name.to_string()))
            }
        }

        deserializer.deserialize_any(CapacityVisitor)
    }
}

impl JsonSchema for Capacity {
    fn schema_name() -> Cow<'static, str> {
        "Capacity".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "description": "What a worker can hold: a number above zero in the units of `used`, or a signal the document declares, written `signal.<name>`.",
            "anyOf": [
                { "type": "number", "format": "double", "exclusiveMinimum": 0 },
                { "type": "string", "pattern": signal_pattern() }
            ]
        })
    }
}

impl From<&str> for FilterSpec {
    fn from(name: &str) -> Self {
        Self::Name(name.to_string())
    }
}

impl From<String> for FilterSpec {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

/// A scorer reference: a bare name (a built-in at its defaults, or a scorer
/// the catalog adds at weight one), or the name mapped to its weight and
/// parameters ([`ScoreStage`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ScoreSpec {
    Name(String),
    Params(ScoreStage),
    /// A name that is no built-in's, mapped to its weight and any parameters
    /// its factory reads. The map is kept as read so the validator can ask
    /// the catalog for the name first. Parsing refuses a repeated key.
    Added {
        name: String,
        written: serde_json::Value,
    },
}

impl ScoreSpec {
    /// The scorer's name as written.
    pub fn name(&self) -> &str {
        match self {
            Self::Name(name) | Self::Added { name, .. } => name,
            Self::Params(stage) => stage.name(),
        }
    }
}

impl From<&str> for ScoreSpec {
    fn from(name: &str) -> Self {
        Self::Name(name.to_string())
    }
}

impl From<ScoreStage> for ScoreSpec {
    fn from(stage: ScoreStage) -> Self {
        Self::Params(stage)
    }
}

/// What a document wrote under a registered stage's name, written with
/// the keys of every map in order: the canonical bytes, and so the digest,
/// are the same whatever order a file wrote the keys in. The validator
/// hands a factory its parameters in that order too.
struct Ordered<'a>(&'a serde_json::Value);

impl Serialize for Ordered<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::Object(written) => {
                let mut keys: Vec<&String> = written.keys().collect();
                keys.sort_unstable();
                let mut map = serializer.serialize_map(Some(keys.len()))?;
                for key in keys {
                    map.serialize_entry(key, &Ordered(&written[key.as_str()]))?;
                }
                map.end()
            }
            serde_json::Value::Array(values) => serializer.collect_seq(values.iter().map(Ordered)),
            value => value.serialize(serializer),
        }
    }
}

impl Serialize for FilterSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Name(name) => serializer.serialize_str(name),
            Self::Params(stage) => {
                let mut map = serializer.serialize_map(Some(1))?;
                match stage {
                    FilterStage::HasRoom(p) => map.serialize_entry(stage.name(), p)?,
                    FilterStage::HasCapacity(p) => map.serialize_entry(stage.name(), p)?,
                }
                map.end()
            }
            Self::Added { name, written } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(name, &Ordered(written))?;
                map.end()
            }
        }
    }
}

impl Serialize for ScoreSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let stage = match self {
            Self::Name(name) => return serializer.serialize_str(name),
            Self::Added { name, written } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(name, &Ordered(written))?;
                return map.end();
            }
            Self::Params(stage) => stage,
        };
        // One key, the stage's name, to its parameters: the document form in
        // JSON and in YAML alike (a derived enum would render as a YAML tag).
        let mut map = serializer.serialize_map(Some(1))?;
        match stage {
            ScoreStage::LeastLoad(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::LeastRequests(p)
            | ScoreStage::FewestSessions(p)
            | ScoreStage::SessionAffinity(p) => {
                map.serialize_entry(stage.name(), p)?;
            }
            ScoreStage::PrefixAffinity(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::KvPressure(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::WarmupSlice(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::Bucket(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::ConsistentHash(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::ResidentWork(p) => map.serialize_entry(stage.name(), p)?,
            ScoreStage::LeastCost(p) => map.serialize_entry(stage.name(), p)?,
        }
        map.end()
    }
}

/// The one scorer of a score entry's map, read by its key; a built-in's key
/// chooses the parameter struct, so the struct's own message names an
/// unknown or mistyped parameter. Any other key is kept with what is
/// written under it ([`ScoreSpec::Added`]): only the validator knows the
/// names a catalog adds.
fn scorer_entry<'de, A: MapAccess<'de>>(mut map: A) -> Result<ScoreSpec, A::Error> {
    let Some(key) = map.next_key::<String>()? else {
        return Err(de::Error::custom("a score entry names one scorer"));
    };
    let stage = match key.as_str() {
        "least-load" => ScoreStage::LeastLoad(map.next_value()?),
        "least-requests" => ScoreStage::LeastRequests(map.next_value()?),
        "fewest-sessions" => ScoreStage::FewestSessions(map.next_value()?),
        "session-affinity" => ScoreStage::SessionAffinity(map.next_value()?),
        "prefix-affinity" => ScoreStage::PrefixAffinity(map.next_value()?),
        "kv-pressure" => ScoreStage::KvPressure(map.next_value()?),
        "warmup-slice" => ScoreStage::WarmupSlice(map.next_value()?),
        "bucket" => ScoreStage::Bucket(map.next_value()?),
        "consistent-hash" => ScoreStage::ConsistentHash(map.next_value()?),
        "resident-work" => ScoreStage::ResidentWork(map.next_value()?),
        LeastCost::NAME => ScoreStage::LeastCost(map.next_value()?),
        _ => {
            let Written(written) = map.next_value()?;
            return single_key(map, ScoreSpec::Added { name: key, written });
        }
    };
    single_key(map, ScoreSpec::Params(stage))
}

/// `entry`, once its map holds no second key.
fn single_key<'de, A: MapAccess<'de>>(mut map: A, entry: ScoreSpec) -> Result<ScoreSpec, A::Error> {
    if map.next_key::<de::IgnoredAny>()?.is_some() {
        return Err(de::Error::custom(
            "a score entry maps a single key to its parameters; write one entry per scorer",
        ));
    }
    Ok(entry)
}

/// What a document wrote under the name of a stage the catalog adds, kept
/// as read for the validator. Read maps and lists recursively so a key
/// written twice is refused even inside a parameter.
struct Written(serde_json::Value);

impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WrittenVisitor;

        impl<'de> Visitor<'de> for WrittenVisitor {
            type Value = Written;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a stage's parameters")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Written, E> {
                Ok(Written(value.into()))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<Written, E> {
                Ok(Written(value.into()))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Written, E> {
                Ok(Written(value.into()))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<Written, E> {
                serde_json::Number::from_f64(value)
                    .map(|number| Written(serde_json::Value::Number(number)))
                    .ok_or_else(|| de::Error::custom("a stage parameter number must be finite"))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Written, E> {
                Ok(Written(value.into()))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Written, E> {
                Ok(Written(serde_json::Value::Null))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Written, A::Error> {
                let mut values = Vec::new();
                while let Some(Written(value)) = seq.next_element()? {
                    values.push(value);
                }
                Ok(Written(serde_json::Value::Array(values)))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Written, A::Error> {
                let mut keys = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if keys.contains_key(&key) {
                        return Err(de::Error::custom(format_args!("duplicate field `{key}`")));
                    }
                    let Written(value) = map.next_value()?;
                    keys.insert(key, value);
                }
                Ok(Written(keys.into()))
            }
        }

        deserializer.deserialize_any(WrittenVisitor)
    }
}

/// What a document wrote under `has-room`: the rule. A null there is the
/// slip of a bare name written with a colon, and it is refused here with
/// both forms named, ahead of the rule's own read: a reader that takes a
/// null for an empty map would name the part the rule lacks. The refusal
/// is made inside the value's read, so each reader places it at the
/// rule's path.
struct RoomRule(HasRoomParams);

impl<'de> Deserialize<'de> for RoomRule {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RuleVisitor;

        impl<'de> Visitor<'de> for RuleVisitor {
            type Value = RoomRule;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a rule with `used` and `capacity_per_worker`, or the bare name `has-room`",
                )
            }

            fn visit_unit<E: de::Error>(self) -> Result<RoomRule, E> {
                let expected: &dyn de::Expected = &self;
                Err(E::custom(format_args!(
                    "invalid type: null, expected {expected}"
                )))
            }

            fn visit_map<A: MapAccess<'de>>(self, rule: A) -> Result<RoomRule, A::Error> {
                HasRoomParams::deserialize(de::value::MapAccessDeserializer::new(rule))
                    .map(RoomRule)
            }
        }

        // `deserialize_any` so a refusal made here is placed at the rule's own path, and one behind
        // an option's read at the entry's.
        deserializer.deserialize_any(RuleVisitor)
    }
}

impl<'de> Deserialize<'de> for FilterSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FilterVisitor;

        impl<'de> Visitor<'de> for FilterVisitor {
            type Value = FilterSpec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a filter name, or one filter name mapped to its parameters")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<FilterSpec, E> {
                Ok(FilterSpec::Name(name.to_string()))
            }

            // Unknown names are kept as read: only the validator knows the names a catalog adds.
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<FilterSpec, A::Error> {
                let Some(name) = map.next_key::<String>()? else {
                    return Err(de::Error::custom("a filter entry names one filter"));
                };
                let entry = if name == HasRoomRule::NAME {
                    let RoomRule(rule) = map.next_value()?;
                    FilterSpec::Params(FilterStage::HasRoom(rule))
                } else if name == HAS_CAPACITY {
                    FilterSpec::Params(FilterStage::HasCapacity(map.next_value()?))
                } else {
                    let Written(written) = map.next_value()?;
                    FilterSpec::Added { name, written }
                };
                if map.next_key::<de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(
                        "a filter entry maps a single key to its parameters; write one entry per filter",
                    ));
                }
                Ok(entry)
            }
        }

        deserializer.deserialize_any(FilterVisitor)
    }
}

impl JsonSchema for FilterSpec {
    fn schema_name() -> Cow<'static, str> {
        "FilterSpec".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        // A host adds names, so the stock filters are examples only, not enforced.
        json_schema!({
            "description": "A filter: its bare name, a built-in mapped to its parameters, or the name of a filter the host adds mapped to its parameters.",
            "anyOf": [
                { "type": "string", "examples": FILTERS },
                generator.subschema_for::<FilterStage>(),
                {
                    "type": "object",
                    "minProperties": 1,
                    "maxProperties": 1,
                    "propertyNames": { "not": { "enum": [HasRoomRule::NAME, HAS_CAPACITY] } },
                    "additionalProperties": { "type": "object" }
                }
            ]
        })
    }
}

impl<'de> Deserialize<'de> for ScoreSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ScoreVisitor;

        impl<'de> Visitor<'de> for ScoreVisitor {
            type Value = ScoreSpec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a scorer name, or one scorer name mapped to its parameters")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<ScoreSpec, E> {
                Ok(ScoreSpec::Name(name.to_string()))
            }

            // The map is read by its one key, so the message names a
            // built-in's wrong parameter, never "no variant matched".
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<ScoreSpec, A::Error> {
                scorer_entry(map)
            }
        }

        deserializer.deserialize_any(ScoreVisitor)
    }
}

impl JsonSchema for ScoreSpec {
    fn schema_name() -> Cow<'static, str> {
        "ScoreSpec".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        // The schema cannot know a host's catalog, so names are open; the validator refuses an
        // unknown one by its path.
        let names: Vec<&str> = SCORERS
            .iter()
            .copied()
            .filter(|name| ScoreStage::by_name(name).is_some())
            .collect();
        let description = format!(
            "A scorer: its bare name (a stock scorer at its defaults, or a scorer the host adds at weight one), a stock scorer mapped to its weight and parameters, or the name of a scorer the host adds mapped to its weight and parameters. The stock scorers a document names bare: {}.",
            names.join(", ")
        );
        json_schema!({
            "description": description,
            "anyOf": [
                { "type": "string", "examples": names },
                generator.subschema_for::<ScoreStage>(),
                {
                    "type": "object",
                    "minProperties": 1,
                    "maxProperties": 1,
                    "propertyNames": { "not": { "enum": SCORERS } },
                    "additionalProperties": { "type": "object" }
                }
            ]
        })
    }
}

/// A picker with its parameters, keyed by the picker's name.
#[derive(Clone, Debug, PartialEq, JsonSchema)]
#[serde(rename_all = "kebab-case")]
#[non_exhaustive]
pub enum PickStage {
    Best(BestParams),
    BestWithTemperature(BestWithTemperatureParams),
}

impl PickStage {
    /// The picker's name, as the document spells it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Best(_) => "best",
            Self::BestWithTemperature(_) => "best-with-temperature",
        }
    }
}

/// A picker reference: a bare name, a built-in mapped to its parameters
/// ([`PickStage`]), or a name the catalog adds mapped to the parameters
/// its factory reads.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PickSpec {
    Name(String),
    Params(PickStage),
    /// A name that is no built-in's with parameters, mapped to what the
    /// document wrote under it. The map is kept as read so the validator
    /// can ask the catalog for the name first. Parsing refuses a repeated
    /// key.
    Added {
        name: String,
        written: serde_json::Value,
    },
}

impl PickSpec {
    /// The picker's name as written.
    pub fn name(&self) -> &str {
        match self {
            Self::Name(name) | Self::Added { name, .. } => name,
            Self::Params(stage) => stage.name(),
        }
    }
}

impl From<&str> for PickSpec {
    fn from(name: &str) -> Self {
        Self::Name(name.to_string())
    }
}

impl From<String> for PickSpec {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl From<PickStage> for PickSpec {
    fn from(stage: PickStage) -> Self {
        Self::Params(stage)
    }
}

impl Serialize for PickSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Name(name) => serializer.serialize_str(name),
            Self::Params(PickStage::Best(p)) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("best", p)?;
                map.end()
            }
            Self::Params(PickStage::BestWithTemperature(p)) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("best-with-temperature", p)?;
                map.end()
            }
            Self::Added { name, written } => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry(name, &Ordered(written))?;
                map.end()
            }
        }
    }
}

/// The one picker of a pick entry's map, read by its key. A built-in's
/// key chooses its parameter struct, so the struct's own message names an
/// unknown or mistyped parameter. What stands under any other name is
/// kept as read: only the validator knows the names a catalog adds.
fn picker_entry<'de, A: MapAccess<'de>>(mut map: A) -> Result<PickSpec, A::Error> {
    let Some(key) = map.next_key::<String>()? else {
        return Err(de::Error::custom("a pick entry names one picker"));
    };
    let entry = match key.as_str() {
        "best" => PickSpec::Params(PickStage::Best(map.next_value()?)),
        "best-with-temperature" => {
            PickSpec::Params(PickStage::BestWithTemperature(map.next_value()?))
        }
        _ => {
            let Written(written) = map.next_value()?;
            PickSpec::Added { name: key, written }
        }
    };
    if map.next_key::<de::IgnoredAny>()?.is_some() {
        return Err(de::Error::custom(
            "a pick entry maps a single key to its parameters",
        ));
    }
    Ok(entry)
}

impl<'de> Deserialize<'de> for PickSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PickVisitor;

        impl<'de> Visitor<'de> for PickVisitor {
            type Value = PickSpec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a picker name, or one picker name mapped to its parameters")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<PickSpec, E> {
                Ok(PickSpec::Name(name.to_string()))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<PickSpec, A::Error> {
                picker_entry(map)
            }
        }

        deserializer.deserialize_any(PickVisitor)
    }
}

impl JsonSchema for PickSpec {
    fn schema_name() -> Cow<'static, str> {
        "PickSpec".into()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let names: Vec<&str> = PICKERS
            .iter()
            .copied()
            .filter(|name| *name != "best-with-temperature")
            .collect();
        let description = format!(
            "{} The stock pickers a document names bare: {}.",
            "A picker: its bare name, a built-in mapped to its parameters, or the name of a picker the host adds mapped to its parameters. `power-of-two` and `power-of-two-count-first` compare two workers drawn from those the filters left, `count-first` the fewest in flight among them: the built-in scorers score the workers compared and no other. Between two workers a normalized score is all or nothing, so several weighted scorers under a two-draw picker vote by weight where over the pool they would blend: name one scorer there, or the `best` picker over the pool.",
            names.join(", ")
        );
        json_schema!({
            "description": description,
            "anyOf": [
                { "type": "string", "examples": names },
                generator.subschema_for::<PickStage>(),
                {
                    "type": "object",
                    "minProperties": 1,
                    "maxProperties": 1,
                    "propertyNames": { "not": { "enum": TYPED_PICKERS } },
                    "additionalProperties": { "type": "object" }
                }
            ]
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/stages/tests.rs"]
mod tests;
