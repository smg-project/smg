//! The policy document a gateway's routing settings mean: [`RoutingSettings`],
//! the types it is made of, and why some settings have no document
//! ([`RoutingSettingsError`]).

mod translation;

use std::collections::BTreeMap;

use serde_json::Value;

use self::translation::{
    both_families, override_lands, presets, three_sided, written, written_from, written_with,
    Planned,
};
// The metric is named only by a doc link of this module and by its cases.
#[cfg(any(test, doc))]
use crate::policies::power_of_two::PowerOfTwoMetric;
use crate::{
    document::spec::{
        Assignment, IndexKind, Pairing, PlanName, PolicySpec, SpecError, MANUAL_SESSION_HEADER,
        OVERLOAD_WAITING_REQUESTS, STOCK,
    },
    policies::cache_aware::{
        DEFAULT_WARMUP_BLOCKS, DEFAULT_WARMUP_DIVERT_EVERY, DEFAULT_WARMUP_SECS,
        DEFAULT_WARMUP_SHARE, DEFAULT_WARMUP_THIN_RATIO,
    },
    stages::StageRegistry,
};

/// A gateway's routing settings, and the policy document they mean.
///
/// # Why this exists
///
/// A gateway that ran routing policies of its own holds routing settings: a
/// policy by its name with its numbers, a mode, and a few settings every
/// policy shares. This type is those settings in the one form this crate
/// reads: what the gateway's flags, its configuration file or its bindings say
/// about where a request goes. The gateway maps its own configuration onto it.
/// A field carries the name the configuration gives its setting, and a
/// refusal names a setting by that name.
///
/// [`RoutingSettings::policy_document`] converts the settings into the
/// controller's [`PolicySpec`]. [`RoutingSettings::policy_document_in_force`]
/// takes a supplied document when the settings are at the gateway's defaults
/// or describe that same document. A gateway calls them at its start, and
/// applies the document in force to its store. No request path calls them.
///
/// # Where a setting lands
///
/// - A policy name lands on the controller's preset of that name. A
///   prefill-decode mode lands on the pair plan, with one profile a side.
/// - A gateway in the prefill-decode mode places one single request beside
///   its pairs over HTTP, a token count that takes one prefill worker, and
///   a gateway of many routers serves pairs and single workers over its one
///   document. Either document binds both: pairs first, over the prefill
///   and decode phases, and single requests behind. The sides of a pair run
///   under the mode's side policies and single requests under the main
///   policy, as under the gateway's own policies. Over gRPC or ZMQ the mode
///   counts tokens with no worker, so a gateway of one router plans the
///   pair alone there ([`ConnectionModeSetting`]).
/// - A gateway of many routers mounts its three-sided router in every
///   mode, and a model with an encode pool goes to it. Its document's
///   first binding therefore plans three sides, over the encode, prefill
///   and decode phases: the pair's two as above, and an encode side under
///   the mode's encode policy, or under `consistent_hashing` where the mode
///   names none.
/// - A policy's own setting lands in the stage of the preset that reads it,
///   and only where it differs from the number that stage runs at when its
///   document names none. The controller names those numbers and this
///   module reads them, so a configuration at them is the preset itself.
/// - The overload veto's switch and its shed word land on every binding,
///   the pairing mode on the pair plan, the index settings under every
///   model, and the block size and the cache boundaries in the view.
/// - A prefix ring names no block size. Where no policy of the document
///   names one and a ring's depth holds no block of the default size, the
///   view takes the largest size that every ring's depth and every cache
///   boundary ends on a whole block of. The gateway's own policy keys a
///   prompt by that many tokens, and the ring's key then ends there. The
///   size is named only where each of those depths holds no more blocks of
///   it than a request carries: past that the document stands as it stood,
///   and the controller's check refuses the ring's stage.
/// - The manual policy's settings land in the binding's session rule. The
///   rule places a single request, or the two sides of a pair, with an
///   encode side ahead of them or with none. Where one side of the pair is
///   manual, the rule names that side and covers it alone. A manual encode
///   side is refused by its setting's name: no rule places an item.
/// - A keyed policy's key sources land on the binding. The two rings name
///   them under `routing_key`. The manual policy names them in its session
///   rule while they are headers alone, and under `routing_key` once the
///   override adds the request's own id, or the pair's other side is the
///   hash ring's.
/// - The sticky override lands as a session rule on the binding of every
///   policy but `manual` and `consistent_hashing`, which place by the key
///   themselves (`override_places` says why of each):
///   the override's own assignment and times, its two requests of a key a
///   worker, and the configured headers then the request's own id under
///   `routing_key`. The rule runs under the single plan and under the
///   pair's, in a gateway of one router and of many. Under a plan with an
///   encode side it places the pair's two sides and no item.
/// - A number that means never lands as the largest its place holds: a
///   balance threshold past the document's width, and the sweep interval of
///   an index the configuration never sweeps. The gateway's own policy
///   trims an index at its sweep alone, so that index's size bound lands as
///   the largest too.
/// - A worker's `policy` label is no setting, and a host hands it beside
///   them ([`RoutingSettings::policy_document_with_labels`]). It lands as a
///   binding of its model's single requests, ahead of the binding of every
///   model, under the policy it names.
///
/// # What is refused
///
/// A setting that decides a placement and has no place in the document is
/// refused by its name ([`RoutingSettingsError::UnsupportedSetting`]). It is never left
/// out in silence, but for what the gateway keeps for itself (below).
///
/// # What is left out
///
/// A document of two families plans one where the other has no document.
/// Single requests are left out of a pair gateway of one router that
/// reaches its workers over gRPC or ZMQ: it places none.
/// They are left out of a pair configuration whose main policy reads a
/// setting no document says: a gateway of one router then refuses its token
/// count, which its own policies place. That gateway and the encode mode of
/// many routers leave them out as well where one family's policy names a
/// block size and the other places by a prefix ring whose depth, or a cache
/// boundary, does not end on a whole block of that size: the size would
/// end the ring's key at another token. Beside a size its depths end on,
/// the ring counts its key in that size and both families are bound. A
/// host that lends its ring leaves no family out for a ring's sake: that
/// ring reads no block. Its planner is asked over the host's own catalog,
/// which says the word ([`RoutingSettings::policy_document_in`]). The
/// encode mode of many routers also leaves them out where the controller's
/// check refuses the document of both families, whatever it refuses: a main
/// prefix ring the view carries no block for and a main policy setting the
/// build does not run are two such. The mode's own document is checked
/// where it is applied.
/// Under the sticky override a gateway of many routers leaves a family out
/// the same way in every mode, where the override places the main policy
/// or a side of the pair: the controller's check refuses the document of
/// both families, and the mode's own stands. Before the rule had a
/// document under many routers such a gateway said that document, or none.
/// A request of the family left out is refused.
///
/// The encode side is left out of a gateway of many routers, outside the
/// encode mode, where the plan of three sides has no document. The
/// settings then say what they said before that plan, and an encode
/// request meets no binding with an encode side. A document of three
/// sides the controller's check refuses is left out too. The sticky
/// override leaves no side out: its rule places the pair's two sides
/// under that plan, and the binding of three sides holds it.
///
/// # What is not read
///
/// What the gateway keeps for itself under the controller is no part of the
/// document: the pools and their addresses, discovery, the probes and the
/// load poll, retries and the breaker, the prefill queue and the decode
/// rooms. The two overload thresholds are the gateway's too: the default it
/// builds its worker objects with, under each worker's own registration. No
/// document carries a threshold, so one off its default means the same
/// document. Both at none leave no default to veto by, and the settings' own
/// document switches the block off. Beside a supplied document the two are
/// no difference, whatever they are: its host says what a block that is on
/// means over no threshold. The pin of a sticky key to one engine of a
/// grouped worker is the dispatch's as well: it runs behind the decision, on
/// the worker the decision names. Its key is the gateway's own, read from
/// the routing-key headers. A supplied document names its own key sources,
/// which need not be that key, so the pin is refused beside one. The copy
/// of the cache boundaries at the top of the configuration decides nothing
/// either: each policy reads its own.
///
/// The record is closed, so a gateway can name every setting in one literal:
/// a setting that joins then stops its build until the gateway states it. A
/// literal that takes the rest from the default leaves a new setting out by
/// silence, and it decides by this crate's default with no word.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a literal with no rest stops its build at a new setting"
)]
pub struct RoutingSettings {
    /// The kinds of worker the gateway routes to, with each side's own policy.
    pub mode: ModeSettings,
    /// The main policy. Single workers run under it, and so does a side of
    /// the mode that names no policy of its own. A worker's `policy` label
    /// names another one for its model's single requests
    /// ([`RoutingSettings::policy_document_with_labels`]).
    pub policy: PolicySettings,
    /// The gateway runs many routers side by side, so one document plans pairs
    /// and single workers.
    pub enable_igw: bool,
    /// How the gateway reaches its workers. A pair mode of one router places
    /// a single request, its token count, over HTTP alone.
    pub connection_mode: ConnectionModeSetting,
    /// A document supplied beside the settings, to run in place of the one
    /// they mean.
    pub policy_spec: Option<PolicySpec>,
    /// The pin of a sticky key to one engine of a grouped worker: its
    /// spelling in the configuration where the pin is on, and none where it
    /// is off.
    pub grouped_dp_sticky: Option<&'static str>,
    /// The gateway chooses a data-parallel rank itself, from the ranks'
    /// reported token loads.
    pub dp_minimum_tokens_scheduler: bool,
    /// How strictly a prefill pairs with a decode.
    pub pd_pairing_mode: Pairing,
    /// The warm-up slice of the cache-aware policy: the seconds a worker
    /// stays in it after it becomes routable.
    pub worker_warmup_secs: u64,
    /// The share of cache misses offered to the workers of the slice.
    pub worker_warmup_share: f32,
    /// The blocks a worker's index grows by before it leaves the slice.
    pub worker_warmup_blocks: usize,
    /// The share of the fleet's level under which a worker's index is thin.
    pub worker_warmup_thin_ratio: f32,
    /// One cache hit in this many is diverted to a thin worker.
    pub worker_warmup_divert_every: u64,
    /// The sticky override, and the headers a request's routing key is read
    /// from.
    pub routing_key_override: RoutingKeyOverrideSettings,
    /// The overload veto is on.
    pub worker_overload_protection: bool,
    /// The waiting requests at which a worker counts as overloaded. None
    /// switches the signal off. The gateway's own: no document carries it.
    pub worker_overload_waiting_requests: Option<usize>,
    /// The KV-cache token usage at which a worker counts as overloaded. None
    /// switches the signal off. The gateway's own: no document carries it.
    pub worker_overload_token_usage: Option<f64>,
    /// A request is refused where every worker it could use is overloaded.
    pub worker_overload_shed: bool,
}

impl Default for RoutingSettings {
    /// The settings of a gateway that sets none: each setting at the value it
    /// has where a configuration leaves it out. The document they mean is the
    /// `random` preset.
    ///
    /// The warm-up numbers are the ones the controller's stages run at when
    /// a document names none, so settings at them write none into a
    /// document. The overload thresholds are the worker crate's two
    /// defaults, 8 queued requests and a usage of 0.8, and no document
    /// carries one at any value.
    fn default() -> Self {
        Self {
            mode: ModeSettings::Regular,
            policy: PolicySettings::Random,
            enable_igw: false,
            connection_mode: ConnectionModeSetting::Http,
            policy_spec: None,
            grouped_dp_sticky: None,
            dp_minimum_tokens_scheduler: false,
            pd_pairing_mode: Pairing::Lenient,
            worker_warmup_secs: DEFAULT_WARMUP_SECS,
            worker_warmup_share: DEFAULT_WARMUP_SHARE,
            worker_warmup_blocks: DEFAULT_WARMUP_BLOCKS as usize,
            worker_warmup_thin_ratio: DEFAULT_WARMUP_THIN_RATIO,
            worker_warmup_divert_every: DEFAULT_WARMUP_DIVERT_EVERY,
            routing_key_override: RoutingKeyOverrideSettings::default(),
            worker_overload_protection: true,
            worker_overload_waiting_requests: Some(OVERLOAD_WAITING_REQUESTS as usize),
            // The worker crate's `DEFAULT_TOKEN_USAGE_CEILING`, the 64-bit
            // 0.8 a configuration writes. This module builds without that
            // crate, so the number is written out here.
            worker_overload_token_usage: Some(0.8),
            worker_overload_shed: false,
        }
    }
}

impl RoutingSettings {
    /// The provider's name, where every router of the gateway is that
    /// provider's: a provider mode of a gateway that does not run many routers.
    /// It places by no routing policy: a host asks here ahead of the document.
    pub fn provider_alone(&self) -> Option<&'static str> {
        match self.mode {
            ModeSettings::Provider(provider) => (!self.enable_igw).then_some(provider),
            ModeSettings::Regular
            | ModeSettings::PrefillDecode { .. }
            | ModeSettings::EncodePrefillDecode { .. } => None,
        }
    }
}

/// How a gateway reaches its workers, as the configuration names it. One
/// thing follows from it here: whether a gateway of one router in the pair
/// mode places a single request, which its document then binds
/// ([`RoutingSettings`], where a setting lands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConnectionModeSetting {
    /// Over HTTP. A pair mode counts tokens on one prefill worker, a single
    /// request its own routing places by the main policy.
    Http,
    /// Over gRPC. A pair mode counts tokens with no worker.
    Grpc,
    /// Over ZMQ, by the router that serves gRPC: no worker counts tokens.
    Zmq,
}

/// The settings of the sticky override this module reads.
///
/// The record is closed, as the settings that hold it are: a literal of it
/// with no rest stops its build at a field that joins.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a literal with no rest stops its build at a new setting"
)]
pub struct RoutingKeyOverrideSettings {
    /// A request that carries a sticky key is placed by the sticky sessions'
    /// rule, whatever the policy.
    pub enabled: bool,
    /// The header names a request's routing key is read from, in order.
    pub headers: Vec<String>,
    /// The seconds between two sweeps of the override's sessions. Zero here
    /// or in `max_idle_secs` keeps every key the session table holds pinned
    /// for ever: a table full of such keys records no new key.
    pub eviction_interval_secs: u64,
    /// The seconds with no request after which a key of the override leaves
    /// at the next sweep. Zero here or in `eviction_interval_secs` keeps
    /// every key the session table holds pinned for ever: a table full of
    /// such keys records no new key.
    pub max_idle_secs: u64,
    /// How a key the override sees for the first time picks its worker.
    pub assignment_mode: Assignment,
}

impl Default for RoutingKeyOverrideSettings {
    /// The override of a gateway that sets none of it: off, with the header,
    /// the two times and the assignment a configuration that leaves them out
    /// gets.
    fn default() -> Self {
        Self {
            enabled: false,
            headers: vec![MANUAL_SESSION_HEADER.to_owned()],
            eviction_interval_secs: 60,
            max_idle_secs: 4 * 3600,
            assignment_mode: Assignment::Delegate,
        }
    }
}

/// The kinds of worker a gateway routes to. A side names its own policy or
/// runs under the main one. The pools of a mode and their addresses are the
/// gateway's own, and no part of this type.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ModeSettings {
    /// Single workers.
    Regular,
    /// Pairs of a prefill worker and a decode worker.
    PrefillDecode {
        /// The prefill side's own policy.
        prefill_policy: Option<PolicySettings>,
        /// The decode side's own policy.
        decode_policy: Option<PolicySettings>,
    },
    /// An encode worker ahead of a pair.
    EncodePrefillDecode {
        /// The encode side's own policy. A gateway's configuration takes
        /// three policies on this side: consistent hashing, round robin and
        /// random. The profile written for consistent hashing is held to
        /// the encoder the gateway's own policy of that name answers for
        /// an item. The profiles written for round robin and random are
        /// held to the shape of the gateway's picks, each item on a ready
        /// encoder, and not to its sequence: round robin can start at
        /// another encoder, and a random draw is the item's own. A manual
        /// encode side is refused by its setting's name: no rule places an
        /// item. Any other policy lands on its preset as it does on every
        /// side, and no answer of a gateway holds that profile.
        encode_policy: Option<PolicySettings>,
        /// The prefill side's own policy.
        prefill_policy: Option<PolicySettings>,
        /// The decode side's own policy.
        decode_policy: Option<PolicySettings>,
    },
    /// The workers of an outside provider, under the mode's name in the
    /// configuration.
    Provider(&'static str),
}

/// What the `power_of_two` policy compares its candidates by, as the
/// configuration says it: [`PowerOfTwoMetric`], with the price of a request
/// in the configuration's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LoadMetricSetting {
    /// The expected wait of two random workers.
    ExpectedWait,
    /// The requests in flight of two random workers.
    Requests,
    /// The requests in flight of every worker.
    LeastRequests,
    /// The resident context tokens of every worker, each request also priced
    /// at `request_tokens`.
    ResidentTokens {
        /// The price of one request, in context tokens.
        request_tokens: u64,
    },
}

/// A routing policy under its name in the configuration, with its settings.
/// A policy lands on the preset of its name ([`PolicySettings::name`]), and
/// each setting in the stage of that preset that reads it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PolicySettings {
    /// `random`.
    Random,
    /// `round_robin`.
    RoundRobin,
    /// `passthrough`: one worker, and no balancing.
    Passthrough,
    /// `cache_aware`: a request goes to the worker that holds its prefix,
    /// unless the load says otherwise.
    CacheAware {
        /// The matched share of a prompt at which a request pins to the
        /// worker that holds it.
        cache_threshold: f32,
        /// The spill gate's absolute part: requests over the fleet's mean.
        balance_abs_threshold: usize,
        /// The spill gate's relative part: a multiple of the fleet's mean.
        balance_rel_threshold: f32,
        /// The price of a held prefix at the spill gate, in tokens a request.
        balance_prefix_margin_tokens: u32,
        /// A pick on a holder is credited with the prompt it still has to
        /// prefill, and not with the whole prompt.
        balance_uncached_credit: bool,
        /// The seconds between two sweeps of the index. Zero sweeps nothing.
        eviction_interval_secs: u64,
        /// The size the index is trimmed to at a sweep.
        max_tree_size: usize,
        /// The tokens of one block.
        block_size: usize,
        /// The spread of KV usage over the fleet past which affinity is
        /// given up.
        balance_token_usage_threshold: f32,
        /// The KV usage of one worker past which affinity is given up.
        overload_token_usage_threshold: f32,
        /// The decay of an overlap score by the worker's waiting prefill.
        /// The document carries it under the tree index alone: the
        /// classic hash index reads no decay.
        overlap_decay: f32,
        /// The temperature of the pick. Zero takes the best candidate.
        selection_temperature: f32,
        /// The under-layer of the index.
        cache_index: IndexKind,
        /// The seconds a placement stays in the index.
        cache_ttl_secs: u64,
        /// The token positions a request's head is keyed at.
        cache_boundaries: Vec<usize>,
        /// A selection policy other than the gateway's default one. The gateway
        /// leaves its default's name out: no document says another.
        selection_policy: Option<String>,
        /// The milliseconds an optimistic booking lives. Zero books none.
        selection_accounting_ttl_ms: u64,
    },
    /// `power_of_two`.
    PowerOfTwo {
        /// What the policy compares its candidates by.
        load_metric: LoadMetricSetting,
    },
    /// `least_load`: the lowest expected wait.
    LeastLoad {
        /// The weight of KV pressure, in seconds.
        kv_pressure_weight: f64,
        /// The prefill length assumed for a request of unknown size, in
        /// tokens.
        mean_prefill_tokens: u32,
        /// The throughput of a prefill worker, and of any worker where none
        /// reports its own, in tokens a second.
        default_throughput: f64,
    },
    /// `bucket`.
    Bucket {
        /// The absolute load difference that starts balancing.
        balance_abs_threshold: usize,
        /// The relative load ratio that starts balancing.
        balance_rel_threshold: f32,
        /// The seconds between two adjustments of the bucket boundaries.
        bucket_adjust_interval_secs: usize,
    },
    /// `manual`: sticky sessions by a routing key.
    Manual {
        /// The seconds between two sweeps of the sessions.
        eviction_interval_secs: u64,
        /// The seconds a key stays pinned with no request.
        max_idle_secs: u64,
        /// How a key seen for the first time picks its worker.
        assignment_mode: Assignment,
    },
    /// `consistent_hashing`.
    ConsistentHashing,
    /// `prefix_hash`: a hash ring over a prompt's first tokens, with a bound
    /// on a worker's load.
    PrefixHash {
        /// The prefix tokens hashed.
        prefix_token_count: usize,
        /// The multiple of the mean load past which a worker is passed over.
        load_factor: f64,
        /// The load over the mean a worker must also exceed to be passed
        /// over.
        balance_abs_threshold: usize,
        /// The token positions a request's head is keyed at.
        cache_boundaries: Vec<usize>,
    },
}

impl PolicySettings {
    /// The policy's name in the configuration, which is its preset's.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::RoundRobin => "round_robin",
            Self::Passthrough => "passthrough",
            Self::CacheAware { .. } => "cache_aware",
            Self::PowerOfTwo { .. } => "power_of_two",
            Self::LeastLoad { .. } => "least_load",
            Self::Bucket { .. } => "bucket",
            Self::Manual { .. } => "manual",
            Self::ConsistentHashing => "consistent_hashing",
            Self::PrefixHash { .. } => "prefix_hash",
        }
    }

    /// The policy a worker's `policy` label names, by the name of its
    /// preset: that policy with the settings a gateway's own registry
    /// builds it with from the name alone (`PolicyFactory::create_by_name`,
    /// `model_gateway/src/policies/factory.rs:118-134`). `None` for a name
    /// with no preset.
    ///
    /// A label carries a name and no setting, so the registry builds each
    /// policy at its type's own defaults, and a labelled model runs those.
    /// A label that names the main policy is the one exception: the
    /// registry builds that one from the settings, and the builder never
    /// asks this table for it. For eight names the defaults are the values
    /// of the name's preset. For two they are not, by seven numbers:
    ///
    /// - `cache_aware` (`CacheAwareConfig::default`,
    ///   `model_gateway/src/policies/mod.rs:359-385`): a cache threshold of
    ///   0.5, a balance threshold of 32 requests and of 1.1 times the mean,
    ///   a sweep every 30 seconds and an index trimmed to 10,000. Its preset
    ///   runs 0.3, 64, 1.5, 120 seconds and 67,108,864.
    /// - `bucket` (`BucketConfig::default`,
    ///   `model_gateway/src/policies/mod.rs:394-402`): a balance rule that
    ///   starts at a load difference of 32 booked tokens, or characters,
    ///   and a load ratio of 1.0001. Its preset runs 64 and 1.5.
    pub fn of_label(name: &str) -> Option<Self> {
        Some(match name {
            "random" => Self::Random,
            "round_robin" => Self::RoundRobin,
            "passthrough" => Self::Passthrough,
            "consistent_hashing" => Self::ConsistentHashing,
            "power_of_two" => Self::PowerOfTwo {
                load_metric: LoadMetricSetting::ExpectedWait,
            },
            "least_load" => Self::LeastLoad {
                kv_pressure_weight: 0.15,
                mean_prefill_tokens: 1024,
                default_throughput: 2000.0,
            },
            "bucket" => Self::Bucket {
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.0001,
                bucket_adjust_interval_secs: 5,
            },
            "manual" => Self::Manual {
                eviction_interval_secs: 60,
                max_idle_secs: 14_400,
                assignment_mode: Assignment::Random,
            },
            "prefix_hash" => Self::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: Vec::new(),
            },
            "cache_aware" => Self::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
                eviction_interval_secs: 30,
                max_tree_size: 10_000,
                block_size: 16,
                balance_token_usage_threshold: 1.0,
                overload_token_usage_threshold: 1.0,
                overlap_decay: 0.0,
                selection_temperature: 0.0,
                cache_index: IndexKind::Tree,
                cache_ttl_secs: 180,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
            },
            _ => return None,
        })
    }
}

/// Why a set of routing settings has no policy document to run.
#[derive(Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RoutingSettingsError {
    /// A setting decides a placement and the document has no place for it.
    #[error("{setting} = {value}: {reason}")]
    UnsupportedSetting {
        /// The setting, as the configuration spells its field.
        setting: &'static str,
        /// Its value, as it reads.
        value: String,
        /// Why no document says it.
        reason: &'static str,
    },
    /// A policy's preset holds no stage for one of the policy's settings:
    /// the controller's presets and this module have parted.
    #[error("the {policy} preset has no {stage} stage")]
    NoStage {
        policy: &'static str,
        stage: &'static str,
    },
    /// The same parting over a part that is no stage: a preset holds no
    /// profile, binding or session rule where a setting is written.
    #[error("the {policy} preset has no {part}")]
    NoPart {
        policy: &'static str,
        part: &'static str,
    },
    /// The document's own error: a preset that does not build, or a supplied
    /// document that does not validate.
    #[error(transparent)]
    Document(#[from] SpecError),
    /// The flags change the default document and differ from the supplied one.
    #[error("the routing flags and the policy document disagree at {at}: the flags mean {flags}, the document says {document}")]
    Disagreement {
        /// Where the documents first differ, in their own field names.
        at: String,
        /// The value from the routing flags.
        flags: String,
        /// The value from the supplied document.
        document: String,
    },
    /// A worker's `policy` label that the document of these settings has no
    /// binding for. The call that refuses it answers no document. The
    /// refusal names the label alone, so a host leaves that one out and
    /// calls again ([`RoutingSettings::policy_document_with_labels`]). It
    /// is never a parting of the presets and this module, which is
    /// answered as itself under a label too.
    #[error("the policy label of model {model:?} names {policy:?}: {reason}")]
    Label {
        /// The model the label's worker serves.
        model: String,
        /// The policy the label names.
        policy: String,
        /// Why the document has no binding for it.
        reason: String,
    },
}

/// The families of requests that a gateway serves and that its policy
/// document binds no plan for, by one cause
/// ([`RoutingSettings::left_out`]): each request of them is declined for
/// its binding.
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub struct LeftOut {
    /// The families, each by the narrowest plan that binds it: `single`
    /// for a single request, `pd-pair` for a pair, `epd` for an encode
    /// request. Never empty. They stand in the order the settings' plans
    /// left them out, and the families of one plan in the order above.
    pub plans: Vec<PlanName>,
    /// Why the settings' own document leaves them out: the refusal of the
    /// plan the settings passed over, the last that binds them. Plans
    /// passed over for equal refusals share one record. `None` where the
    /// settings passed no such plan over, as under a supplied document.
    pub refusal: Option<RoutingSettingsError>,
}

/// A record as one line for a person: its families by the names a document
/// spells their plans with, then the settings' refusal in parentheses where
/// the record holds one. A host that decides reads [`LeftOut::plans`] and
/// [`LeftOut::refusal`], not this text.
impl std::fmt::Display for LeftOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let plans: Vec<&str> = self.plans.iter().map(|plan| plan.name()).collect();
        let plans = plans.join(", ");
        match &self.refusal {
            Some(refusal) => write!(f, "{plans} ({refusal})"),
            None => f.write_str(&plans),
        }
    }
}

/// The families of requests, each by the narrowest plan that binds it, in
/// the order [`RoutingSettings::left_out`] answers them.
const FAMILIES: [PlanName; 3] = [PlanName::Single, PlanName::PdPair, PlanName::Epd];

/// What the settings' planner tried ([`RoutingSettings::decided`]), for the
/// call that says what its document leaves out. Each list of families is
/// in the order of [`FAMILIES`].
#[derive(Default)]
struct Tried {
    /// The families the first plan that applies binds: the ones a gateway
    /// of the settings serves.
    served: Option<[bool; 3]>,
    /// The plans passed over, in the order they were tried: the families
    /// each binds, and its refusal.
    passed: Vec<([bool; 3], RoutingSettingsError)>,
}

impl Tried {
    /// The families the plan's document binds, noted as the ones served
    /// where the plan is the first tried.
    fn plan(&mut self, (document, _): &Planned<'_>) -> [bool; 3] {
        let binds = FAMILIES.map(|family| document.binds(family));
        self.served.get_or_insert(binds);
        binds
    }

    /// The records of what `document` leaves out of the families served
    /// ([`RoutingSettings::left_out`]). A family stands under the last
    /// plan passed over that binds it. Plans passed over for equal
    /// refusals are one cause: the later value is dropped, and its
    /// families join the earlier record. A family no plan passed over
    /// binds stands in a last record, with no refusal.
    fn left_out(self, document: &PolicySpec) -> Vec<LeftOut> {
        // Each family, in the order of `FAMILIES`: whether it is left out
        // and no record holds it yet.
        let mut left = self.served.unwrap_or_default();
        for (out, family) in left.iter_mut().zip(FAMILIES) {
            *out = *out && !document.binds(family);
        }
        // The families still left that `binds` holds: they leave `left`
        // for one record.
        let mut claimed = |binds: [bool; 3]| -> Vec<PlanName> {
            let mut plans = Vec::new();
            for ((out, bound), family) in left.iter_mut().zip(binds).zip(FAMILIES) {
                if *out && bound {
                    *out = false;
                    plans.push(family);
                }
            }
            plans
        };
        // From the last plan passed over: a family is that plan's, and
        // no earlier plan's.
        let mut passed = Vec::with_capacity(self.passed.len());
        for (binds, refusal) in self.passed.into_iter().rev() {
            passed.push((claimed(binds), Some(refusal)));
        }
        let mut records: Vec<LeftOut> = Vec::new();
        for (plans, refusal) in passed.into_iter().rev() {
            if plans.is_empty() {
                continue;
            }
            match records.iter_mut().find(|record| record.refusal == refusal) {
                Some(record) => record.plans.extend(plans),
                None => records.push(LeftOut { plans, refusal }),
            }
        }
        let plans = claimed([true; 3]);
        if !plans.is_empty() {
            let refusal = None;
            records.push(LeftOut { plans, refusal });
        }
        records
    }
}

/// The document a plan was written into, where that plan is taken: its
/// refusal where the next plan stands in its place. A setting that the
/// plan's other family reads and that no document says leaves that plan,
/// by its own refusal. So does a document the controller's check refuses,
/// for a plan that is `checked`: one that binds more than the gateway's
/// document bound before it, so the binding costs the gateway no document
/// that was taken. Its refusal is the check's. The check is
/// [`PolicySpec::validate_in`], over `stages`, the catalog of the host
/// that asks, and the built-in list of denied headers: a header its host
/// alone denies is judged where the document is applied.
fn taken(
    said: Result<PolicySpec, RoutingSettingsError>,
    checked: bool,
    stages: &StageRegistry,
) -> Result<Result<PolicySpec, RoutingSettingsError>, RoutingSettingsError> {
    match said {
        Err(refusal @ RoutingSettingsError::UnsupportedSetting { .. }) => Err(refusal),
        Ok(document) if checked => match document.validate_in(stages, &[]) {
            Ok(_) => Ok(Ok(document)),
            Err(refused) => Err(RoutingSettingsError::Document(refused)),
        },
        said => Ok(said),
    }
}

fn unsupported(
    setting: &'static str,
    value: impl ToString,
    reason: &'static str,
) -> RoutingSettingsError {
    RoutingSettingsError::UnsupportedSetting {
        setting,
        value: value.to_string(),
        reason,
    }
}

impl RoutingSettings {
    /// The policy document these settings say, or the first of them that no
    /// document says.
    ///
    /// A gateway of many routers mounts its three-sided router in every
    /// mode, so its document plans the three sides first: one `epd`
    /// binding ahead of the main policy's own. Where a setting has no
    /// document under that plan, or the controller's check refuses the
    /// plan's document, the settings say what they said before it: no
    /// gateway loses a document it has, and a refusal keeps its words.
    /// Under the sticky override the binding of three sides holds the
    /// override's rule where the override places a side of the pair, and
    /// so does the binding of every other request where it places the
    /// main policy. Where the check refuses the document of three sides
    /// the pair's plan stands, and an encode request then meets no binding
    /// with an encode side. Where the override places the main policy or a
    /// side of the pair, the plan of two families is checked as well:
    /// where the check refuses its document the mode's own plan stands,
    /// and in a pair mode a single request then meets no binding with a
    /// single side. Such a gateway said that document, or none, before the
    /// rule had one under many routers. The override's rule reads no
    /// block: the plan of two families keeps under it the one size it has
    /// without it.
    ///
    /// The manual policy on both sides of a pair runs under the plan of
    /// three sides, and under the encode mode's own plan. Its rule places
    /// the pair's two sides, each by its own session, and the encode side
    /// places an item by its own policy.
    ///
    /// A pure function of the settings. The document is not validated
    /// here, two plans of a gateway of many routers apart: one with an
    /// encode side, and the plan of two families where the sticky override
    /// places one of the settings' policies. The controller validates a
    /// document where it is applied, and names there a stage its build
    /// does not run yet.
    ///
    /// The planner is asked here as a host that lends no ring asks it, over
    /// the stock stages. A host with a catalog of its own asks
    /// [`Self::policy_document_in`].
    pub fn policy_document(&self) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_in(&STOCK)
    }

    /// [`Self::policy_document`] as the host of `stages` says it. The
    /// planner reads that catalog twice. Where it checks a plan's document,
    /// it checks it over `stages`. And it reads the host's word that it
    /// lends its ring to every request a ring places
    /// ([`StageRegistry::lending_rings`]). Under that word a prefix ring is
    /// held to no block size: the ring keys a prompt by its heads, cut in
    /// tokens, as the gateway's own policy does. So both families are
    /// bound beside any size another policy names, and the check takes the
    /// ring's depth as the tokens it is. A catalog that does not say the
    /// word answers what [`Self::policy_document`] answers.
    ///
    /// A host asks every call of the planner over one catalog, the one its
    /// document is validated over. The other three calls are
    /// [`Self::left_out_in`], [`Self::policy_document_with_labels_in`] and
    /// [`Self::policy_document_in_force_in`].
    pub fn policy_document_in(
        &self,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.decided(stages, &mut None)
    }

    /// The settings' planner: the plans in the order they are tried, and
    /// the document of the first that stands
    /// ([`Self::policy_document`]). Where `tried` is handed, it is told
    /// the families each plan binds and the refusal of each plan passed
    /// over ([`Self::left_out`]): no refusal is dropped there.
    fn decided(
        &self,
        stages: &StageRegistry,
        tried: &mut Option<&mut Tried>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        refuse_unsupported(self)?;
        if let Some(three) = three_sided(&self.mode, &self.policy, self.enable_igw)? {
            if let Some(said) = self.plan_tried(three, true, stages, tried) {
                return said;
            }
        }
        if let Some(both) = both_families(self)? {
            // Checked where it binds more than the gateway's document bound
            // before it: in the encode mode, and where the sticky override
            // places a policy of the settings under many routers.
            let encode_mode = matches!(self.mode, ModeSettings::EncodePrefillDecode { .. });
            let overridden = self.routing_key_override.enabled;
            let ruled = override_lands(&self.mode, &self.policy, overridden, self.enable_igw);
            if let Some(said) = self.plan_tried(both, encode_mode || ruled, stages, tried) {
                return said;
            }
        }
        let own = presets(self)?;
        if let Some(tried) = tried {
            tried.plan(&own);
        }
        written(self, own, stages.lends_rings())
    }

    /// One plan of the planner, written: its document where the plan is
    /// taken ([`taken`]), and `None` where the next plan stands in its
    /// place. `tried` is told the plan either way, with its refusal where
    /// it is passed over.
    fn plan_tried(
        &self,
        planned: Planned<'_>,
        checked: bool,
        stages: &StageRegistry,
        tried: &mut Option<&mut Tried>,
    ) -> Option<Result<PolicySpec, RoutingSettingsError>> {
        let binds = tried.as_deref_mut().map(|tried| tried.plan(&planned));
        let said = written(self, planned, stages.lends_rings());
        match taken(said, checked, stages) {
            Ok(said) => Some(said),
            Err(refusal) => {
                if let (Some(tried), Some(binds)) = (tried, binds) {
                    tried.passed.push((binds, refusal));
                }
                None
            }
        }
    }

    /// The families of requests that a gateway of these settings serves
    /// and that `document`, its document in force, binds no plan for.
    /// Each request of such a family is declined for its binding: a
    /// gateway answers it 501 `no_policy_plan_for_model`.
    ///
    /// A family is named by the narrowest plan that binds it
    /// ([`LeftOut::plans`]). The families served are the ones the
    /// settings' first plan binds: the plan of three sides, else the plan
    /// of two families, else the mode's own, whose docs say which gateway
    /// mounts what ([`Self::policy_document`]). Whether a document binds a
    /// family is the engine's rule, read off its bindings: no model is
    /// read, so a family that some models alone are bound for is not
    /// answered.
    ///
    /// A record is one cause. Where the settings' own document is in
    /// force, a family stands under the last plan the settings passed
    /// over that binds it, with that plan's refusal: the setting no
    /// document says, or the check's own refusal of the plan's document.
    /// [`Self::policy_document`] answers the next plan's document there
    /// and says no refusal. Plans passed over for equal refusals are one
    /// record, so a refusal is said once. The records stand in the order
    /// the plans were tried, and so do a record's families. A supplied
    /// document that leaves families out answers one record with no
    /// refusal: the settings passed no plan over for it.
    ///
    /// A worker's `policy` label needs no word here. The settings' own
    /// document is decided with no label, so a label never changes which
    /// families it binds ([`Self::policy_document_with_labels`]).
    ///
    /// The settings' own refusal, where they have no document at all.
    pub fn left_out(&self, document: &PolicySpec) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        self.left_out_in(document, &STOCK)
    }

    /// [`Self::left_out`] as the host of `stages` is answered. The planner
    /// is asked again over that catalog ([`Self::policy_document_in`]), so
    /// the families served and each plan's refusal are the ones that
    /// host's own document was decided by.
    pub fn left_out_in(
        &self,
        document: &PolicySpec,
        stages: &StageRegistry,
    ) -> Result<Vec<LeftOut>, RoutingSettingsError> {
        let mut tried = Tried::default();
        self.decided(stages, &mut Some(&mut tried))?;
        if self.policy_spec.is_some() {
            tried.passed.clear();
        }
        Ok(tried.left_out(document))
    }

    /// [`Self::policy_document`] where workers' `policy` labels name the
    /// policy of their model, as a gateway's own registry reads them: a
    /// labelled model's single requests are placed by the label's policy.
    /// `labels` holds each such model's id with the name of the policy's
    /// preset. Its host resolves a label's spelling to that name, and says
    /// which registration's label stands for a model and until when.
    ///
    /// A label's binding is one, of its model alone. It stands right ahead
    /// of the binding of every model's single requests and behind a pair's
    /// or an encode's, in the order of the models' ids.
    ///
    /// The binding is the one these settings would say for single requests
    /// under that policy, at the settings a label builds it with
    /// ([`PolicySettings::of_label`]). It holds the policy's own key sources
    /// and session rule, and the sticky override's rule where the override
    /// places the policy. The warm-up settings stand in its profile, and
    /// the settings' overload block on the binding.
    ///
    /// The settings' own profiles are named for a side or for the main
    /// policy. A label's is named for its policy and its model
    /// ([`Self::label_profile`]), so each labelled model has a profile of
    /// its own.
    ///
    /// A profile's stages are its own. So a stage that keeps a history
    /// keeps one for each labelled model, as a gateway's own registry
    /// builds a policy for each. Models with no label share the main
    /// policy's profile, as they share the registry's default policy.
    ///
    /// Two stock stages keep a history. Round robin draws the start of a
    /// list it sees first from a count of its own. The cache-aware warm-up
    /// counts its misses and its hits and marks a shallow hit.
    ///
    /// A label that names the main policy is a label too. Its model gets a
    /// profile of its own with the settings' options: the main profile's
    /// text under the label's name. Its binding is the one of every model's
    /// single requests, for that model alone. One exception stands: where
    /// no binding can name the model's id alone, that label adds nothing,
    /// and the model runs the main policy's profile.
    ///
    /// The spec holds 65,535 profiles at most. A label whose profile would
    /// be one more is refused by its model and its policy.
    ///
    /// Some labels add nothing. With no label this is
    /// [`Self::policy_document`]. And where the settings' document
    /// binds no single request, no label is bound: a model's own binding
    /// would place the requests that document refuses. A label's id and its
    /// name are checked there as everywhere. What its binding would cost
    /// the document is checked only where the binding is written.
    ///
    /// The document's view is one for every binding. The headers a label's
    /// side lists there join the list behind the ones that stand in it, in
    /// the labels' order, each once. They are the key headers of a `manual`
    /// label, and the sticky override's where the override places the
    /// label's policy.
    ///
    /// The builder writes one block size and one list of cache boundaries
    /// for the document. So a label whose policy names another value than a
    /// side of the settings is refused, as two sides of the settings are. A
    /// label's prefix ring counts its key in that block size under every
    /// gateway. It is taken beside its own size of 16 tokens, and beside
    /// another where its depth and each cache boundary end on a whole block
    /// of it. Beside any other size it is refused. In a gateway of many
    /// routers the rings of the settings' own sides stand as they stood,
    /// and a label's is new. A label of the main policy is the exception:
    /// it writes the settings' own side again, and its ring stands as that
    /// side's does.
    ///
    /// A label's index is not shared. It stands under the label's own model
    /// id, where it differs from what the document answers for that model
    /// without it: the settings' one entry, or the defaults.
    ///
    /// A label the document has no binding for is refused by its model and
    /// its policy ([`RoutingSettingsError::Label`]): a model's id that is
    /// empty or holds a `*`, a name with no preset, a policy that cannot
    /// stand beside the settings' own, and headers that would take the
    /// view's list past its bound. The call then answers that refusal and
    /// no document: a host leaves the label out and calls again. The
    /// settings' own document is decided first, with no label, so a label
    /// never changes which families it binds. Short of the document's two
    /// bounds, of its profiles and of its view's headers, two labels never
    /// refuse one another: each stands or falls beside the settings alone,
    /// so every subset of labels that build builds too. At a bound the
    /// label that would pass it is refused, whatever it would be alone. A
    /// preset this module has parted from is no label's refusal: it is
    /// answered as itself
    /// ([`RoutingSettingsError::NoStage`], [`RoutingSettingsError::NoPart`],
    /// [`RoutingSettingsError::Document`]), under a label too.
    ///
    /// A pure function of the settings and the labels. Like
    /// [`Self::policy_document`] it answers the document the settings mean
    /// and reads no supplied document: where one is in force
    /// ([`Self::policy_document_in_force`]), that document decides, and a
    /// host hands this function no label. It does not run the document's
    /// own check on what the labels add: that check judges the whole
    /// document and names no label, so a host that adds one label at a time
    /// knows whose document it refused.
    pub fn policy_document_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_with_labels_in(labels, &STOCK)
    }

    /// [`Self::policy_document_with_labels`] as the host of `stages` says
    /// it ([`Self::policy_document_in`]). Under a host that lends its ring
    /// a label's prefix ring is held to no block size either: it is taken
    /// beside any size.
    pub fn policy_document_with_labels_in(
        &self,
        labels: &BTreeMap<String, String>,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let document = self.policy_document_in(stages)?;
        let labels = labelled(self, labels)?;
        if labels.is_empty() {
            return Ok(document);
        }
        // The plan that document was written from ([`written_from`]),
        // written again with the labels' sides.
        let plan = match three_sided(&self.mode, &self.policy, self.enable_igw)? {
            Some(three) if written_from(&three, &document) => three,
            _ => match both_families(self)? {
                Some(both) if written_from(&both, &document) => both,
                _ => presets(self)?,
            },
        };
        written_with(self, plan, &labels, stages.lends_rings())
    }

    /// The name of the profile a labelled model runs: the label's policy, a
    /// colon, and the model's id.
    ///
    /// No policy's name holds a colon, so the first colon parts the two,
    /// whatever the id holds. So no two labelled models share a name. None
    /// takes a name of the settings' own profiles either: those are named
    /// for a side or for the main policy, and hold no colon.
    ///
    /// A host that needs the name asks here and spells the rule nowhere
    /// itself.
    #[must_use]
    pub fn label_profile(policy: &str, model: &str) -> String {
        format!("{policy}:{model}")
    }

    /// The policy a labelled model's profile is named for, and the model's
    /// id. Both are read off the name by the rule of
    /// [`Self::label_profile`]: the text ahead of the first colon, and the
    /// text behind it.
    ///
    /// `None` for a name with no colon, as the settings' own profiles
    /// bear, and for a name with nothing behind its first colon: the
    /// settings build no labelled model's profile for an empty id, so
    /// such a name is a supplied document's own. The engine labels a
    /// labelled model's profile by its policy
    /// (`engine::in_process::labels`), so no host reads the rule.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn label_policy(profile: &str) -> Option<(&str, &str)> {
        let named = profile.split_once(':');
        named.filter(|(_, model)| !model.is_empty())
    }

    /// The document a gateway of these settings runs. Without a supplied
    /// document, it is the one the routing settings mean. A supplied
    /// document takes effect if the settings describe the same document or
    /// the document of `defaults` for this mode. `defaults` are the
    /// settings of a gateway that sets none: [`RoutingSettings::default`],
    /// or the gateway's own where its configuration defaults a setting to
    /// another value. A conflict names the first difference and the two
    /// values.
    ///
    /// The two overload thresholds are no part of the comparison with the
    /// document of `defaults`: no document carries one, so beside settings
    /// that state nothing else they stand beside a supplied document
    /// whatever they are, both at none too. Settings that state a policy of
    /// their own are held to their whole document, whose block is off for
    /// both at none. What a supplied document's switch means over no
    /// threshold is its host's to say.
    ///
    /// Both launchers refuse a routing setting beside a document before
    /// this runs, so the comparison judges a configuration built by hand.
    /// The generation is no part of it: it numbers the document, and no
    /// routing setting says it. A document that names none is this
    /// gateway's first and takes number 1, since a store applies only a
    /// number above the one it holds.
    pub fn policy_document_in_force(
        &self,
        defaults: &Self,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        self.policy_document_in_force_in(defaults, &STOCK)
    }

    /// [`Self::policy_document_in_force`] as the host of `stages` says it
    /// ([`Self::policy_document_in`]). The settings' own document and the
    /// one of `defaults` are planned over that catalog, and a supplied
    /// document's last check is made over it.
    pub fn policy_document_in_force_in(
        &self,
        defaults: &Self,
        stages: &StageRegistry,
    ) -> Result<PolicySpec, RoutingSettingsError> {
        let mut said = self.policy_document_in(stages)?;
        let Some(given) = &self.policy_spec else {
            return Ok(said);
        };
        // The dispatch pins a sticky key by the gateway's own key. A supplied
        // document names its own key sources: where they are not that key,
        // the pin would split a conversation the document keeps together.
        if let Some(pin) = self.grouped_dp_sticky {
            return Err(unsupported(
                "grouped_dp_sticky",
                pin,
                "beside a supplied document the pin would read the gateway's own key, which that document's key sources need not be",
            ));
        }
        let mut given = given.clone();
        if given.generation == 0 {
            given.generation = 1;
        }
        // The default configuration of this gateway's kind: a provider mode
        // has a document under the multi-router setting alone, and a pair
        // mode binds a single request by how the gateway reaches its workers.
        // The two overload thresholds are the gateway's own beside a
        // document, so the default configuration states them as they are.
        let plain = Self {
            mode: self.mode.with_defaults(),
            enable_igw: self.enable_igw,
            connection_mode: self.connection_mode,
            worker_overload_waiting_requests: self.worker_overload_waiting_requests,
            worker_overload_token_usage: self.worker_overload_token_usage,
            ..defaults.clone()
        }
        .policy_document_in(stages)?;
        if said == plain {
            return Ok(given);
        }
        said.generation = given.generation;
        if said == given {
            return Ok(given);
        }

        let written = |spec| {
            serde_json::to_value(spec)
                .map_err(|error| SpecError::NoCanonicalForm(error.to_string()))
        };
        let flags = written(&said)?;
        let document = written(&given)?;
        if let Some(difference) = first_difference(Some(&flags), Some(&document), String::new()) {
            return Err(difference);
        }

        // A field the reader accepts to report a validation error can be
        // absent from the written form. Let the document name that error.
        given.validate_in(stages, &[])?;
        Err(RoutingSettingsError::Disagreement {
            at: "document".to_owned(),
            flags: flags.to_string(),
            document: document.to_string(),
        })
    }
}

impl ModeSettings {
    /// This mode with no side policy, so the default document for this mode
    /// carries none of the configured side settings.
    fn with_defaults(&self) -> Self {
        match self {
            Self::Regular => Self::Regular,
            Self::PrefillDecode {
                prefill_policy: _,
                decode_policy: _,
            } => Self::PrefillDecode {
                prefill_policy: None,
                decode_policy: None,
            },
            Self::EncodePrefillDecode {
                encode_policy: _,
                prefill_policy: _,
                decode_policy: _,
            } => Self::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            Self::Provider(provider) => Self::Provider(provider),
        }
    }
}

/// Walk each object in the flags' written order, then through keys that
/// appear only in the supplied document. Walk lists by index.
fn first_difference(
    flags: Option<&Value>,
    document: Option<&Value>,
    at: String,
) -> Option<RoutingSettingsError> {
    match (flags, document) {
        (Some(Value::Object(flags)), Some(Value::Object(document))) => flags
            .keys()
            .chain(document.keys().filter(|key| !flags.contains_key(*key)))
            .find_map(|key| {
                let path = if at.is_empty() {
                    key.clone()
                } else {
                    format!("{at}.{key}")
                };
                first_difference(flags.get(key), document.get(key), path)
            }),
        (Some(Value::Array(flags)), Some(Value::Array(document))) => {
            (0..flags.len().max(document.len())).find_map(|index| {
                first_difference(
                    flags.get(index),
                    document.get(index),
                    format!("{at}[{index}]"),
                )
            })
        }
        _ if flags == document => None,
        _ => {
            let written = |value: Option<&Value>| {
                value.map_or_else(|| "nothing".to_owned(), Value::to_string)
            };
            Some(RoutingSettingsError::Disagreement {
                at,
                flags: written(flags),
                document: written(document),
            })
        }
    }
}

/// The settings that decide a placement today and that no document says.
fn refuse_unsupported(config: &RoutingSettings) -> Result<(), RoutingSettingsError> {
    if config.dp_minimum_tokens_scheduler {
        return Err(unsupported(
            "dp_minimum_tokens_scheduler",
            true,
            "the document has no rank policy: under the controller a rank is a candidate of the profile",
        ));
    }
    Ok(())
}

/// A model whose worker's `policy` label names a policy, with the policy
/// its profile is written from. A label that names the main policy takes
/// the settings' own, with their options. Any other name takes its policy
/// as a label builds it ([`PolicySettings::of_label`]).
type Labelled<'a> = (&'a str, PolicySettings);

/// The labels a document binds, in the order of their models' ids. A
/// model's id no binding can name alone is refused, and so is a name with
/// no preset.
///
/// One label is left out and refuses nothing: the main policy's own name
/// on such an id. Its model runs the main policy's profile already, with
/// the settings' options.
fn labelled<'a>(
    config: &RoutingSettings,
    labels: &'a BTreeMap<String, String>,
) -> Result<Vec<Labelled<'a>>, RoutingSettingsError> {
    let mut bound = Vec::with_capacity(labels.len());
    for (model, name) in labels {
        let refused = |reason: &str| RoutingSettingsError::Label {
            model: model.clone(),
            policy: name.clone(),
            reason: reason.to_owned(),
        };
        let main = name == config.policy.name();
        let unnamed = if model.is_empty() {
            Some("a binding names its model by the model's id, and this id is empty")
        } else if model.contains('*') {
            Some("a binding reads a `*` at the start or the end of a model's name as a pattern and the document refuses one anywhere else, so no binding names this model alone")
        } else {
            None
        };
        if let Some(reason) = unnamed {
            if main {
                continue;
            }
            return Err(refused(reason));
        }
        let policy = if main {
            config.policy.clone()
        } else {
            PolicySettings::of_label(name)
                .ok_or_else(|| refused(&SpecError::UnknownPreset(name.clone()).to_string()))?
        };
        bound.push((model.as_str(), policy));
    }
    Ok(bound)
}

#[cfg(test)]
#[path = "../../tests/unit/document/routing_settings/tests.rs"]
mod tests;
