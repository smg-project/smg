use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
};

use dashmap::DashMap;
use http::{header::HeaderName, HeaderMap};
#[cfg(test)]
use openai_protocol::UNKNOWN_MODEL_ID;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxBuildHasher;
use smg_grand_central::{
    document::{AppliedSpec, Needs, PolicySpec},
    engine::{Engine, InProcess, Phase},
};
use smg_worker::{
    identity::{
        basic::{RequestCompletionSink, Worker, WorkerType},
        endpoint::Endpoint,
    },
    load::{monitor::LoadConsumer, state::LoadReceiver},
};
use tracing::{debug, info, warn};

/// Policy Registry for managing model-to-policy mappings
///
/// This registry manages the dynamic assignment of load balancing policies to models.
/// When the first worker of a new model is added, it determines the policy for that model.
/// All subsequent workers of the same model use the established policy.
/// When the last worker of a model is removed, the policy mapping is cleaned up.
use super::{
    as_bucket, as_cache_aware, get_healthy_worker_indices,
    hash_ring::HashRing,
    kept_rings::KeptRings,
    manual::{ExecutionBranch, PinState},
    normalize_model_key, DPRankLoadPolicy, LentTrees, LoadBalancingPolicy, ManualConfig,
    ManualPolicy, PolicyFactory, SelectWorkerInfo, WorkerRole,
};
use crate::{
    config::types::{
        ManualAssignmentMode, PdPairingMode, PolicyConfig, RouterConfig, RoutingKeyOverrideConfig,
    },
    mesh::adapters::TreeSyncAdapter,
    observability::{cache_trace, metrics::Metrics},
    policies::kv_index::event_monitor::KvEventMonitor,
    routers::common::{
        header_utils::{
            extract_routing_key_hint_named, parse_routing_tokens_hint, ROUTING_KEY_HINT_MAX_BYTES,
        },
        snapshot::{ModelWorkerSnapshot, WorkerRegistry, WorkerRegistryExt},
    },
};

/// A side of a pair deployment: the place of one of the registry's side
/// policies ([`PolicyRegistry::set_side_policy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prefill,
    Decode,
    Encode,
}

/// Routes a request completion to the policy that placed the request: the
/// prefill, decode or encode policy by worker type, else the model's policy.
/// Holds the registry weakly so a worker outliving its registry reports to
/// nobody instead of keeping the registry alive. While no policy of the
/// registry hears a request's end (`completion_heard`), it reports to nobody
/// and reads no policy.
#[derive(Debug)]
struct PolicyCompletionSink {
    registry: Weak<PolicyRegistry>,
    completion_heard: Arc<AtomicBool>,
}

impl RequestCompletionSink for PolicyCompletionSink {
    fn request_completed(&self, worker: &dyn Worker) {
        if !self.completion_heard.load(Ordering::Acquire) {
            return;
        }
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        registry
            .policy_for_worker(worker)
            .on_request_complete(worker.url());
    }
}

/// What stands where a classic policy would in a registry whose gateway
/// runs Grand Central ([`PolicyRegistry::for_engine`]): in the
/// default slot and the encode slot, so every getter hands it out. It is no
/// classic policy, and the policy factory never makes it.
///
/// It places nothing. A request that reaches its placing call is answered
/// that no worker is available, and is never sent: a path that wrongly asks
/// a classic policy under the engine shows as a failure, and not as a
/// classic placement. Each such request counts on the registry's count
/// ([`PolicyRegistry::classic_made_or_asked`]).
///
/// It answers the two text questions from the registry's stored bits
/// ([`TextNeeds`]), so a reader that asks the object a getter handed it
/// gets the registry's answer. The one in the two side slots answers from
/// the pairs' own bits: the pair routes ask those two objects, as they ask
/// a classic registry's two side policies. It reads no load report and no
/// cache event, and it keeps no state of its own.
#[derive(Debug)]
struct NoClassicPolicy {
    /// The registry's text bits: the document's, or the pairs' own.
    text_needs: Arc<AtomicU8>,
    /// The registry's count.
    asked: Arc<AtomicUsize>,
}

impl NoClassicPolicy {
    fn text_needs(&self) -> TextNeeds {
        TextNeeds(self.text_needs.load(Ordering::Acquire))
    }
}

impl LoadBalancingPolicy for NoClassicPolicy {
    fn select_worker(&self, _: &[Arc<dyn Worker>], _: &SelectWorkerInfo) -> Option<usize> {
        self.asked.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "grand_central"
    }

    fn needs_request_text(&self) -> bool {
        self.text_needs().answer(false, false)
    }

    fn needs_request_text_with_tokens(&self) -> bool {
        self.text_needs().answer(true, false)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// What the policies a registry answers the text questions for (its default
/// and its per-model policies) say, as four bits: each of the two questions
/// ([`LoadBalancingPolicy::needs_request_text`] and the with-tokens form)
/// over every policy, and over the policies the routing-key override does
/// not supersede, which is what a request with a valid routing key asks. A
/// policy's answers are constants, so the bits change only where a policy is
/// added or removed, and a request reads one byte instead of walking the
/// per-model map.
///
/// Where Grand Central places every request the bits are its
/// document's answers ([`Self::of_spec`]), written where the engine is
/// set, and no policy is asked. A fifth bit then says whether a binding of
/// the document keys by the request's own id ([`Self::REQUEST_ID`]). A
/// second value there holds what a pair's two decisions read
/// ([`Self::of_pairs`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TextNeeds(u8);

impl TextNeeds {
    const TEXT: u8 = 1;
    const TEXT_UNDER_KEY: u8 = 1 << 1;
    const TEXT_WITH_TOKENS: u8 = 1 << 2;
    const TEXT_WITH_TOKENS_UNDER_KEY: u8 = 1 << 3;
    /// A binding of the engine's document takes a routing key from the
    /// request's own id. The id stands in the body, so the question a route
    /// asks before it sends a body on unread reads this bit beside the
    /// text's ([`Self::reads_body`]). No text question reads it
    /// ([`Self::answer`]): a route that holds a request's body reads the id
    /// off the request, and renders no text for it.
    const REQUEST_ID: u8 = 1 << 4;

    /// What `policy` answers.
    fn of(policy: &dyn LoadBalancingPolicy) -> Self {
        Self::from_answers(
            policy.needs_request_text(),
            policy.needs_request_text_with_tokens(),
            policy.honors_routing_key(),
        )
    }

    fn from_answers(text: bool, text_with_tokens: bool, keeps_text_under_key: bool) -> Self {
        let mut bits = 0;
        for (wants, any, under_key) in [
            (text, Self::TEXT, Self::TEXT_UNDER_KEY),
            (
                text_with_tokens,
                Self::TEXT_WITH_TOKENS,
                Self::TEXT_WITH_TOKENS_UNDER_KEY,
            ),
        ] {
            if wants {
                bits |= any;
                if keeps_text_under_key {
                    bits |= under_key;
                }
            }
        }
        Self(bits)
    }

    fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// What a document that needs `needs` answers, where Grand Central
    /// places every request. The text of a request that carries no token
    /// ids is read where a stage hashes the text's windows or places by the
    /// prompt's size, and the text of a request that carries them where a
    /// stage reads the text itself. A routing key lifts neither: the
    /// document's stages place a key that follows no session yet, and read
    /// of it what they read of any request.
    fn of_document(needs: Needs) -> Self {
        let with_tokens = needs.text;
        let without_tokens = with_tokens || needs.text_hashes || needs.prompt_size;
        Self::from_answers(without_tokens, with_tokens, true)
    }

    /// What the document `spec` answers of a single request's body: its
    /// text answers ([`Self::of_document`]), and [`Self::REQUEST_ID`] where
    /// a binding of it takes a routing key from the request's own id
    /// ([`AppliedSpec::reads_request_id`]). A route asks before it knows
    /// the request's binding, so any binding that reads the id keeps every
    /// body. A pair's answer holds no such bit ([`Self::of_pairs`]): the
    /// pair routers hold a request's body already.
    fn of_spec(spec: &AppliedSpec) -> Self {
        let text = Self::of_document(spec.needs());
        if spec.reads_request_id() {
            Self(text.0 | Self::REQUEST_ID)
        } else {
            text
        }
    }

    /// What a pair's two decisions read of a request's text under the
    /// document `engine` runs: what some decision of the prefill phase and
    /// some decision of the decode phase may read
    /// ([`Engine::needs_for_phase`]). The engine keeps that answer by the
    /// bindings' order, and a binding behind a catch-all one adds nothing
    /// to a phase: a binding of single requests behind the pairs' asks no
    /// text of a pair. That is the grain of the classic answer, the two
    /// side policies' and not the main policy's. It names no model, so it
    /// is one answer for every pair request: a text one model's pair reads
    /// is built for every model's.
    fn of_pairs(engine: &Engine) -> Self {
        let read = |phase| Self::of_document(engine.needs_for_phase(phase));
        read(Phase::Prefill).join(read(Phase::Decode))
    }

    /// Whether some policy wants the text of a request that carries token
    /// ids (`with_tokens`) or not, under a valid routing key
    /// (`keyed_override`) or without one.
    fn answer(self, with_tokens: bool, keyed_override: bool) -> bool {
        let bit = match (with_tokens, keyed_override) {
            (false, false) => Self::TEXT,
            (false, true) => Self::TEXT_UNDER_KEY,
            (true, false) => Self::TEXT_WITH_TOKENS,
            (true, true) => Self::TEXT_WITH_TOKENS_UNDER_KEY,
        };
        self.0 & bit != 0
    }

    /// Whether a request's body is read before the request is sent on:
    /// where a policy wants the text of a request that carries no token
    /// ids ([`Self::answer`]), or a binding keys by the request's own id
    /// ([`Self::REQUEST_ID`]). A valid routing key (`keyed_override`) lifts
    /// the text's need alone: the id is read whatever the headers say.
    fn reads_body(self, keyed_override: bool) -> bool {
        let text = if keyed_override {
            Self::TEXT_UNDER_KEY
        } else {
            Self::TEXT
        };
        self.0 & (text | Self::REQUEST_ID) != 0
    }
}

/// Registry for managing model-to-policy mappings
#[derive(Clone)]
pub struct PolicyRegistry {
    /// Model ID -> Policy instance mapping (lock-free reads via DashMap; the
    /// Fx hasher over the operator's model ids, read on every request)
    model_policies: Arc<DashMap<String, Arc<dyn LoadBalancingPolicy>, FxBuildHasher>>,

    /// The text questions' answers over the default and the per-model
    /// policies ([`TextNeeds`]), recomputed where one is added or removed
    /// ([`Self::refresh_text_needs`]).
    text_needs: Arc<AtomicU8>,

    /// Serializes the recomputations of `text_needs`: a removal's walk that
    /// started before a concurrent addition's insert must not publish over
    /// the bits that addition published.
    text_needs_refresh: Arc<Mutex<()>>,

    /// Whether a policy that hears a request's end
    /// ([`LoadBalancingPolicy::hears_request_complete`]) ever entered this
    /// registry as its default, a model's or a side's policy. Only ever set,
    /// and set before the policy is published; the completion sink reports
    /// to no policy while it reads no.
    completion_heard: Arc<AtomicBool>,

    /// What a pair's two decisions read of a request's text under
    /// Grand Central ([`TextNeeds::of_pairs`]): the answer of the stand-in
    /// a registry made for the engine keeps in its two side slots, written
    /// where the engine is set ([`Self::set_engine`]). A classic registry
    /// never reads it: its two side policies answer for themselves.
    pair_text_needs: Arc<AtomicU8>,

    /// Default policy instance (cached, immutable after creation)
    default_policy: Arc<dyn LoadBalancingPolicy>,

    /// Operator config the default policy was built from; hinted per-model
    /// policies of the same type are built from it so they inherit the
    /// operator's tunables.
    default_policy_config: PolicyConfig,

    /// Prefill policy for PD mode (set once at startup, lock-free reads via OnceLock)
    prefill_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Decode policy for PD mode (set once at startup, lock-free reads via OnceLock)
    decode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Encode policy for EPD mode (set once at startup, lock-free reads via OnceLock)
    encode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    /// Optional KV event monitor for event-driven cache-aware routing.
    /// When set, new CacheAwarePolicy instances are injected with this monitor.
    kv_event_monitor: Arc<RwLock<Option<Arc<KvEventMonitor>>>>,

    /// Optional backend load-snapshot receiver from the `WorkerMonitor`. When
    /// set, new CacheAwarePolicy instances are injected with it for the KV-usage
    /// imbalance trigger.
    load_rx: Arc<RwLock<Option<LoadReceiver>>>,

    /// Optional mesh outbound bridge. When set, every cache-aware policy
    /// created here is attached to this adapter so its local tree inserts
    /// join the next gossip round. Absence means mesh is disabled and
    /// cache-aware policies stay local.
    mesh_tree_sync: Arc<RwLock<Option<Arc<TreeSyncAdapter>>>>,

    // DP-rank policy: Supports the selection of dp-rank outside the engine.
    dp_rank_policy: Arc<OnceLock<Arc<dyn DPRankLoadPolicy>>>,

    /// Grand Central, where the gateway started one
    /// (`grand_central: on`): set once at start
    /// ([`Self::set_engine`]). The placement functions ask it then, for
    /// every request.
    engine: Arc<OnceLock<&'static InProcess>>,

    /// The trees Grand Central is lent, in their cell: filled where a
    /// document put in force first reads sent prefixes, at the start
    /// ([`Self::lend_trees`]) or behind a worker's label
    /// ([`LentTrees::under`]). A worker the registry lost is taken out of
    /// them by their own task ([`LentTrees::follow_removals`]).
    lent_trees: Arc<OnceLock<Arc<LentTrees>>>,

    /// Shared sticky selector for the routing-key override. `Some` when the
    /// override is enabled; consulted (instead of the configured policy) for keyed
    /// requests via [`PolicyRegistry::select_worker_for_model`]. `None` in a
    /// registry made for Grand Central, whatever the settings say.
    routing_key_sticky: Option<Arc<ManualPolicy>>,

    /// Whether the settings enable the routing-key override: what the
    /// registry answers a route that derives a request's key. Under the
    /// classic policies it is `routing_key_sticky.is_some()`.
    routing_key_override: bool,

    /// Whether the classic policies place this gateway's requests. `false`
    /// in a registry made for Grand Central
    /// ([`Self::for_engine`]): it makes no classic policy object,
    /// and what feeds one does nothing. Read at the start and at a
    /// worker's registration, never by a decision.
    classic: bool,

    /// How many classic policy objects this registry made or was handed,
    /// and how many requests reached its stand-in's placing call
    /// ([`Self::classic_made_or_asked`]).
    made_or_asked: Arc<AtomicUsize>,

    /// The name the settings give each side's policy, by the side's place
    /// in [`Side`]: kept where the side is set
    /// ([`Self::set_side_policy`]), the first name set standing as the
    /// first policy does. A registry made for Grand Central keeps this
    /// of a side and nothing else ([`Self::side_policy_name`]).
    side_names: Arc<[OnceLock<&'static str>; 3]>,

    /// Ordered routing-key header names, parsed once from
    /// `routing_key_override.headers`; the first header present with a valid
    /// value wins.
    routing_key_headers: Arc<Vec<HeaderName>>,
    /// How strictly PD placement pairs prefill and decode descriptors.
    pd_pairing_mode: PdPairingMode,
    /// Grand Central decides under a document the gateway was supplied
    /// ([`Self::runs_supplied_document`]).
    supplied_document: bool,
    /// The hash rings kept between membership generations ([`KeptRings`]).
    rings: Arc<KeptRings>,
    /// Under Grand Central, the models a registration decided by its
    /// `policy` label, with the maker of the specs those labels put in
    /// force ([`Labels`](super::labels::Labels)). A classic registry leaves
    /// it empty: it keeps a policy object for such a model.
    labels: Arc<super::labels::Labels>,
}

/// A sticky key with this many of its own requests already in flight on its
/// pinned worker (router-local, counted per replica) is bypassed and the
/// request reassigned. Guards one conversation stacking onto its pin; total
/// worker load is not a respill trigger.
const STICKY_INFLIGHT_CAP: u16 = 2;

/// `conv_t2_r1` -> `conv`: strip one trailing `_r<n>` retry suffix, then one
/// trailing `_t<n>` turn suffix. A bare retry suffix is stripped too: a retry
/// shares identity with its original regardless of turn structure.
fn strip_lineage_suffixes(rid: &str) -> &str {
    strip_suffix_tag(strip_suffix_tag(rid, 'r'), 't')
}

fn strip_suffix_tag(s: &str, tag: char) -> &str {
    let Some((head, tail)) = s.rsplit_once('_') else {
        return s;
    };
    let digits = match tail.strip_prefix(tag) {
        Some(d) => d,
        None => return s,
    };
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        head
    } else {
        s
    }
}

impl PolicyRegistry {
    /// Create a new PolicyRegistry with a default policy (no routing-key override).
    pub fn new(default_policy_config: PolicyConfig) -> Self {
        Self::with_override(default_policy_config, RoutingKeyOverrideConfig::default())
    }

    /// Create a PolicyRegistry. When `routing_key_override.enabled`, builds a shared
    /// sticky selector consulted for keyed requests in [`Self::select_worker_for_model`].
    pub fn with_override(
        default_policy_config: PolicyConfig,
        routing_key_override: RoutingKeyOverrideConfig,
    ) -> Self {
        let default_policy = Self::create_policy_from_config(&default_policy_config);
        let routing_key_sticky = routing_key_override.enabled.then(|| {
            Arc::new(ManualPolicy::with_config(ManualConfig {
                eviction_interval_secs: routing_key_override.eviction_interval_secs,
                max_idle_secs: routing_key_override.max_idle_secs,
                assignment_mode: routing_key_override.assignment_mode,
            }))
        });
        // The default policy, and the override's pin table where it is on.
        let made = 1 + usize::from(routing_key_sticky.is_some());
        Self::assembled(
            default_policy,
            default_policy_config,
            routing_key_sticky,
            &routing_key_override,
            true,
            made,
        )
    }

    /// The registry of a gateway whose requests Grand Central places
    /// (`grand_central: on`). It makes NO classic policy object, here or
    /// later: its default slot and its encode slot hold a stand-in that
    /// places nothing, it keeps no pin table for the routing-key override,
    /// a worker's registration and a router's build add no policy to it,
    /// and what would feed a policy (the load feed, the cache-event
    /// monitor, the mesh bridge, a request's end) does nothing. The set-up
    /// and the removal of a policy's trees and tables find no policy in
    /// it. A request that reached the stand-in would be refused, and
    /// counted ([`Self::classic_made_or_asked`]). The stand-in answers the
    /// two text questions from the registry's stored answers, and the two
    /// side slots hold one that answers what a pair's own decisions read.
    /// What a route asks of the registry beside a policy stands as the
    /// settings say: the routing key's headers, whether the override is on,
    /// the pairing mode, the hash rings.
    pub fn for_engine(
        default_policy_config: PolicyConfig,
        routing_key_override: RoutingKeyOverrideConfig,
    ) -> Self {
        let text_needs = Arc::new(AtomicU8::new(TextNeeds::default().0));
        let pair_text_needs = Arc::new(AtomicU8::new(TextNeeds::default().0));
        let asked = Arc::new(AtomicUsize::new(0));
        let stand_in_over = |text_needs: &Arc<AtomicU8>| -> Arc<dyn LoadBalancingPolicy> {
            Arc::new(NoClassicPolicy {
                text_needs: Arc::clone(text_needs),
                asked: Arc::clone(&asked),
            })
        };
        let stand_in = stand_in_over(&text_needs);
        // The pair routes ask the two side slots' objects what they read,
        // as they ask a classic registry's two side policies. Their
        // stand-in answers for a pair's own decisions, and not for the
        // whole document.
        let pair_side = stand_in_over(&pair_text_needs);
        Self {
            // The stand-in reads the registry's text bits and counts on
            // the registry's count.
            text_needs,
            pair_text_needs,
            made_or_asked: asked,
            prefill_policy: Arc::new(OnceLock::from(Arc::clone(&pair_side))),
            decode_policy: Arc::new(OnceLock::from(pair_side)),
            // The encode slot is filled: empty, its getter would build a
            // policy at each call.
            encode_policy: Arc::new(OnceLock::from(Arc::clone(&stand_in))),
            ..Self::assembled(
                stand_in,
                default_policy_config,
                None,
                &routing_key_override,
                false,
                0,
            )
        }
    }

    /// The registry of a gateway of `config`: the classic one
    /// ([`Self::with_override`]), or the one that makes no classic policy
    /// where Grand Central places the gateway's requests
    /// (`RouterConfig::engine_decides`, [`Self::for_engine`]),
    /// under the pairing mode in force
    /// (`RouterConfig::pd_pairing_in_force`): a supplied document's own
    /// where Grand Central runs one, else the configuration's. It
    /// knows whether the engine decides under a supplied document
    /// (`Self::runs_supplied_document`). The one place that reads the
    /// option for the registry.
    pub fn of_config(config: &RouterConfig) -> Self {
        let (policy, routing_key_override) =
            (config.policy.clone(), config.routing_key_override.clone());
        let decides = config.engine_decides();
        let mut registry = if decides {
            Self::for_engine(policy, routing_key_override)
        } else {
            Self::with_override(policy, routing_key_override)
        };
        registry.supplied_document = decides && config.policy_spec.is_some();
        registry.with_pd_pairing_mode(config.pd_pairing_in_force())
    }

    /// The registry's fields from what a constructor made: `made` classic
    /// policy objects, the default policy and the pin table among them.
    fn assembled(
        default_policy: Arc<dyn LoadBalancingPolicy>,
        default_policy_config: PolicyConfig,
        routing_key_sticky: Option<Arc<ManualPolicy>>,
        routing_key_override: &RoutingKeyOverrideConfig,
        classic: bool,
        made: usize,
    ) -> Self {
        // ConfigValidator rejects invalid names at startup; skipping here
        // covers direct construction.
        let routing_key_headers = routing_key_override
            .headers
            .iter()
            .filter_map(|name| match HeaderName::try_from(name.as_str()) {
                Ok(parsed) => Some(parsed),
                Err(_) => {
                    warn!("Ignoring invalid routing-key header name: {name:?}");
                    None
                }
            })
            .collect();
        let text_needs = TextNeeds::of(default_policy.as_ref());
        let completion_heard = default_policy.hears_request_complete();
        Self {
            model_policies: Arc::new(DashMap::with_hasher(FxBuildHasher)),
            text_needs: Arc::new(AtomicU8::new(text_needs.0)),
            text_needs_refresh: Arc::new(Mutex::new(())),
            completion_heard: Arc::new(AtomicBool::new(completion_heard)),
            pair_text_needs: Arc::default(),
            default_policy,
            default_policy_config,
            prefill_policy: Arc::new(OnceLock::new()),
            decode_policy: Arc::new(OnceLock::new()),
            encode_policy: Arc::new(OnceLock::new()),
            kv_event_monitor: Arc::new(RwLock::new(None)),
            load_rx: Arc::new(RwLock::new(None)),
            mesh_tree_sync: Arc::new(RwLock::new(None)),
            dp_rank_policy: Arc::new(OnceLock::new()),
            engine: Arc::new(OnceLock::new()),
            lent_trees: Arc::new(OnceLock::new()),
            routing_key_sticky,
            routing_key_override: routing_key_override.enabled,
            classic,
            made_or_asked: Arc::new(AtomicUsize::new(made)),
            side_names: Arc::default(),
            routing_key_headers: Arc::new(routing_key_headers),
            pd_pairing_mode: PdPairingMode::default(),
            supplied_document: false,
            rings: Arc::new(KeptRings::default()),
            labels: Arc::default(),
        }
    }

    /// The consistent-hash ring `model_id`'s requests are placed on: the
    /// ring of the generation the registry holds for the model, `None` for a
    /// model nobody serves. The model-less id reads the ring over every
    /// worker, the candidates of a request that names no model. While that
    /// generation's ring is filled it is the ring kept from another
    /// generation, and `None` before the model's first ring
    /// ([`KeptRings::of`]). A caller holding a client's name for the model
    /// resolves it at request entry, as for the registry's other reads by
    /// model.
    pub(crate) fn hash_ring(
        &self,
        registry: &WorkerRegistry,
        model_id: &str,
    ) -> Option<Arc<HashRing>> {
        self.rings
            .of(model_id, &registry.get_routing_snapshot(model_id))
    }

    /// [`Self::hash_ring`] for a generation the caller holds: no second read
    /// of the registry, and that generation's own ring once it is filled.
    pub(crate) fn hash_ring_of(
        &self,
        model_id: &str,
        generation: &ModelWorkerSnapshot,
    ) -> Option<Arc<HashRing>> {
        self.rings.of(model_id, generation)
    }

    /// Whether the hash rings have followed the membership: a request
    /// placed now walks the ring of its own generation. After a membership
    /// change, that holds again within one fill of the task that keeps the
    /// rings warm. For a caller that changed the membership and waits for
    /// the placements to follow, as a test bed does.
    #[cfg(any(test, feature = "test-util"))]
    pub fn hash_rings_are_current(&self, registry: &WorkerRegistry) -> bool {
        self.rings.are_current(registry)
    }

    /// Starts the task that fills the hash rings off the request path
    /// ([`KeptRings::keep_warm`]).
    pub(crate) fn keep_rings_warm(
        &self,
        registry: &Arc<WorkerRegistry>,
        runtime: &tokio::runtime::Handle,
    ) {
        self.rings.keep_warm(registry, runtime);
    }

    /// Set how strictly PD placement pairs prefill and decode descriptors.
    #[must_use]
    pub fn with_pd_pairing_mode(mut self, mode: PdPairingMode) -> Self {
        self.pd_pairing_mode = mode;
        self
    }

    /// How strictly PD placement pairs prefill and decode descriptors.
    pub fn pd_pairing_mode(&self) -> PdPairingMode {
        self.pd_pairing_mode
    }

    /// Derive the session key from a request id: trailing `_r<n>` retry and
    /// `_t<n>` turn suffixes are stripped so every turn of a conversation
    /// shares one key. `None` when the override is disabled, there is no rid,
    /// or the key exceeds the routing-key byte cap; a rid that is nothing but
    /// suffix keys as itself.
    pub fn derive_rid_key<'a>(&self, rid: Option<&'a str>) -> Option<&'a str> {
        if !self.routing_key_override {
            return None;
        }
        let rid = rid?;
        let stripped = strip_lineage_suffixes(rid);
        let key = if stripped.is_empty() { rid } else { stripped };
        (!key.is_empty() && key.len() <= ROUTING_KEY_HINT_MAX_BYTES).then_some(key)
    }

    /// Resolve the routing key from the configured header names: the first
    /// header present with a valid value (non-empty UTF-8 within the byte
    /// cap) wins.
    pub fn resolve_routing_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        self.routing_key_headers
            .iter()
            .find_map(|name| extract_routing_key_hint_named(headers, name))
    }

    /// The header the gateway sets a key under itself: the first configured
    /// routing-key name, the one [`Self::resolve_routing_key`] reads first.
    pub(crate) fn routing_key_header(&self) -> Option<&HeaderName> {
        self.routing_key_headers.first()
    }

    /// A key that is nothing but suffix keys as itself, like the rid path.
    fn strip_header_key(raw: &str) -> &str {
        let stripped = strip_lineage_suffixes(raw);
        if stripped.is_empty() {
            raw
        } else {
            stripped
        }
    }

    /// The one header-derived key: the resolved routing key, lineage-stripped
    /// when the override is enabled, raw otherwise. Placement hands it to
    /// every policy as `SelectWorkerInfo::routing_key` and the load guard
    /// counts under it, so selection and accounting agree by construction.
    pub fn sticky_header_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        let raw = self.resolve_routing_key(headers)?;
        Some(if self.routing_key_override {
            Self::strip_header_key(raw)
        } else {
            raw
        })
    }

    /// Use the same header-first key for load accounting and worker selection.
    pub(crate) fn sticky_key<'a>(
        &self,
        headers: Option<&'a HeaderMap>,
        rid_key: Option<&'a str>,
    ) -> Option<&'a str> {
        self.sticky_header_key(headers).or(rid_key)
    }

    /// Whether sticky routing may derive its fallback key from the request
    /// body's `rid`, requiring automatic body-path selection to keep the body
    /// readable.
    pub(crate) fn routing_key_override_enabled(&self) -> bool {
        self.routing_key_override
    }

    /// Resolve the effective sticky key: a valid configured routing-key header
    /// wins, with the rid-derived key as fallback. `info.routing_key` is the
    /// header key as placement derived it ([`Self::sticky_header_key`]:
    /// lineage-stripped under the override, so a proxy forwarding `conv_t2`
    /// pins the entry `conv`); a caller that left it empty gets the same
    /// derivation from the headers here. Nothing strips twice.
    fn effective_sticky_key<'a>(
        &self,
        info: &SelectWorkerInfo<'a>,
    ) -> Option<(&'a str, &'static str)> {
        info.routing_key
            .or_else(|| self.sticky_header_key(info.headers))
            .map(|key| (key, "header"))
            .or_else(|| info.rid_key.map(|key| (key, "rid")))
    }

    /// The sticky routing-key override's selector, with the request's key and
    /// its source, when the override places this request: it is enabled,
    /// `policy` does not honor the key itself
    /// ([`LoadBalancingPolicy::honors_routing_key`]: `manual` and
    /// `consistent_hashing` read `rid_key` and the header themselves with the
    /// same header-first precedence), and the request carries a key from a
    /// configured source. The one predicate the keyed path is entered by; the
    /// policy is asked only when the override is enabled.
    fn sticky_for<'a>(
        &self,
        policy: &dyn LoadBalancingPolicy,
        info: &SelectWorkerInfo<'a>,
    ) -> Option<(&Arc<ManualPolicy>, &'a str, &'static str)> {
        let sticky = self.routing_key_sticky.as_ref()?;
        if policy.honors_routing_key() {
            return None;
        }
        let (key, source) = self.effective_sticky_key(info)?;
        Some((sticky, key, source))
    }

    /// Select a worker, applying the sticky routing-key override when it
    /// places the request (`sticky_for`); otherwise delegates to
    /// `policy`. `policy.name()` stays the real policy (for metrics).
    pub fn select_worker_for_model(
        &self,
        policy: &Arc<dyn LoadBalancingPolicy>,
        model_id: &str,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        cache_trace::begin_selection(workers);
        if let Some((sticky, key, source)) = self.sticky_for(policy.as_ref(), info) {
            return Self::select_sticky(sticky, policy, model_id, workers, info, key, source);
        }
        let selected = policy.select_worker(workers, info);
        cache_trace::selection(policy.name(), "policy", workers, selected);
        selected
    }

    #[cfg(test)]
    fn select_worker(
        &self,
        policy: &Arc<dyn LoadBalancingPolicy>,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let model_id = workers
            .first()
            .map(|worker| worker.model_id())
            .unwrap_or(UNKNOWN_MODEL_ID);
        self.select_worker_for_model(policy, model_id, workers, info)
    }

    /// Keyed selection: honor an existing pin under the in-flight cap;
    /// otherwise assign — via the underlying policy in `delegate` mode, via
    /// the sticky map's own assignment mode otherwise — and pin the result.
    fn select_sticky(
        sticky: &Arc<ManualPolicy>,
        policy: &Arc<dyn LoadBalancingPolicy>,
        model_id: &str,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
        source: &'static str,
    ) -> Option<usize> {
        Metrics::record_routing_key_source(source);

        // WorkerLoadGuard records the raw session key, so the cap must query
        // that same key. Model/role-scoped cap accounting is a separate contract.
        let load_key = key;

        // Models and PD roles stick independently while sharing one bounded map.
        // Length-prefix the model so delimiters in model IDs cannot cross fields.
        let model = normalize_model_key(model_id);
        let role = match info.role {
            WorkerRole::Single => 's',
            WorkerRole::Prefill => 'p',
            WorkerRole::Decode => 'd',
        };
        let namespaced = format!("{}:{model}:{role}:{key}", model.len());
        let key = namespaced.as_str();

        let over_cap = |idx: usize| {
            workers[idx].routing_key_inflight(load_key) >= usize::from(STICKY_INFLIGHT_CAP)
        };
        let finish = |result: Option<usize>, branch: ExecutionBranch| {
            cache_trace::selection(policy.name(), branch.as_str(), workers, result);
            Metrics::record_worker_manual_policy_branch(branch.as_str());
            debug!(
                source,
                key,
                branch = branch.as_str(),
                worker = result.map_or("none", |idx| workers[idx].redacted_url()),
                model_id = result.map_or("none", |idx| workers[idx].model_id()),
                "Sticky routing decision"
            );
            result
        };

        let delegate = sticky.assignment_mode() == ManualAssignmentMode::Delegate;

        // A hit reads the pin's candidates alone; the eligible list is built
        // only where a worker has to be chosen from it.
        let pin = sticky.peek_pin(workers, key, |idx| {
            info.admits(workers[idx].routing_state())
        });
        if let PinState::Pinned(idx) = pin {
            if !over_cap(idx) {
                return finish(Some(idx), ExecutionBranch::OccupiedHit);
            }
            // Over the cap: reassign, but re-pin only on a strict improvement.
            // Re-picking the pinned worker (a prefix-affine policy often will)
            // or another saturated worker keeps the pin, so fleet-wide
            // pressure cannot random-walk it off the prefix owner.
            let new_idx = if delegate {
                match policy.select_worker(workers, info) {
                    Some(idx) => idx,
                    None => return finish(None, ExecutionBranch::CapRespill),
                }
            } else {
                // The pin was admitted by a live read above; the pool can lose
                // every eligible worker before this second read.
                let healthy = get_healthy_worker_indices(workers, info);
                if healthy.is_empty() {
                    return finish(None, ExecutionBranch::NoHealthyWorkers);
                }
                sticky.assign_index(workers, &healthy)
            };
            if new_idx != idx && !over_cap(new_idx) {
                sticky.pin_front(key, workers[new_idx].url());
            }
            return finish(Some(new_idx), ExecutionBranch::CapRespill);
        }

        let healthy = get_healthy_worker_indices(workers, info);
        if healthy.is_empty() {
            return finish(None, ExecutionBranch::NoHealthyWorkers);
        }

        if delegate {
            let branch = match pin {
                PinState::Stale => ExecutionBranch::OccupiedMiss,
                _ => ExecutionBranch::Vacant,
            };
            let idx = match policy.select_worker(workers, info) {
                Some(idx) => idx,
                None => return finish(None, branch),
            };
            sticky.pin_front(key, workers[idx].url());
            return finish(Some(idx), branch);
        }

        let (idx, branch) = sticky.assign_pin(workers, key, &healthy);
        finish(Some(idx), branch)
    }

    /// Set KV event monitor (thread-safe, can be called after initialization).
    /// Propagates to all existing cache-aware policies (including default, prefill, decode).
    pub fn set_kv_event_monitor(&self, monitor: Option<Arc<KvEventMonitor>>) {
        if !self.classic {
            return;
        }
        {
            let mut guard = self.kv_event_monitor.write();
            guard.clone_from(&monitor);
        }

        // Propagate to existing cache-aware policies so they don't miss the monitor.
        // This covers the default_policy (created before the monitor was available)
        // and any model/PD policies that were already set up.
        Self::maybe_inject_monitor(&self.default_policy, monitor.as_ref());
        if let Some(p) = self.prefill_policy.get() {
            Self::maybe_inject_monitor(p, monitor.as_ref());
        }
        if let Some(p) = self.decode_policy.get() {
            Self::maybe_inject_monitor(p, monitor.as_ref());
        }
        if let Some(p) = self.encode_policy.get() {
            Self::maybe_inject_monitor(p, monitor.as_ref());
        }
        for entry in self.model_policies.iter() {
            Self::maybe_inject_monitor(entry.value(), monitor.as_ref());
        }
    }

    /// Inject KV event monitor into a policy if it's cache-aware.
    fn maybe_inject_monitor(
        policy: &Arc<dyn LoadBalancingPolicy>,
        monitor: Option<&Arc<KvEventMonitor>>,
    ) {
        if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
            cache_aware.set_kv_event_monitor(monitor.cloned());
        }
    }

    /// The Grand Central that places every request, where the gateway
    /// started one. `None` under the classic policies, which is every
    /// gateway that does not set `grand_central: on`.
    #[inline]
    pub(crate) fn engine(&self) -> Option<&'static InProcess> {
        self.engine.get().copied()
    }

    /// Hands the registry the engine the gateway started, once: a second
    /// engine is not taken. From here on the engine's document answers the
    /// text questions ([`TextNeeds::of_spec`]): the stored answer is
    /// written here, and a request reads it as before. What a pair's two
    /// decisions read is stored here too, of the engine that is taken
    /// ([`TextNeeds::of_pairs`]). Both are stored again behind each spec a
    /// worker's `policy` label puts in force ([`Self::read_spec_again`]).
    pub(crate) fn set_engine(&self, engine: &'static InProcess) {
        if self.engine.set(engine).is_err() {
            warn!("Grand Central is already set: the second one is not taken");
            self.refresh_text_needs();
        } else {
            self.read_spec_again(engine);
        }
    }

    /// Stores again the two answers the registry keeps of the spec in force
    /// on `engine`, behind the start and behind each later spec: what a
    /// pair's two decisions read, and the text questions' answer. Nothing
    /// else of the spec is kept here: every other read asks the engine at
    /// its call.
    fn read_spec_again(&self, engine: &InProcess) {
        let pairs = TextNeeds::of_pairs(engine.spec().engine());
        self.pair_text_needs.store(pairs.0, Ordering::Release);
        self.refresh_text_needs();
    }

    /// Hands the registry the maker of every later spec of this process,
    /// once, with the engine at the start
    /// ([`Respec`](super::labels::Respec)). A worker's `policy` label is
    /// built into a spec by it. A registry that was handed none applies no
    /// label. `workers` is the registry of the worker lists the engine is
    /// lent: they are published again behind each spec a label puts in
    /// force. The maker is handed with the cell of the lent trees, which
    /// follow each of those specs.
    pub(crate) fn set_respec(&self, respec: super::labels::Respec, workers: Arc<WorkerRegistry>) {
        self.labels
            .set_respec(respec, workers, Arc::clone(&self.lent_trees));
    }

    /// Whether the spec in force places `model_id`'s single requests by the
    /// policy `hint` names, a worker's `policy` label
    /// ([`Labels::places`](super::labels::Labels::places)). False for a
    /// name that is no policy's, and where the spec binds no single request
    /// of the model. `None` under the classic policies, where the label
    /// builds a policy object.
    pub(crate) fn label_places(&self, model_id: &str, hint: &str) -> Option<bool> {
        let engine = self.engine()?;
        let own = self.default_policy_config.name();
        let supplied = self.supplied_document;
        Some(self.labels.places(engine, model_id, hint, own, supplied))
    }

    /// The name of the profile that places `model_id`'s single requests
    /// under the spec in force: what a case reads of a label's effect.
    /// `None` under the classic policies, and where the spec binds no
    /// single request of the model.
    #[cfg(test)]
    pub(crate) fn placing_profile(&self, model_id: &str) -> Option<String> {
        super::labels::placing_profile(self.engine()?, model_id)
    }

    /// Whether Grand Central decides under a document the gateway was
    /// supplied, and not under the one its routing settings mean. The names
    /// the settings give the policies ([`Self::policy_name`],
    /// [`Self::side_policy_name`]) then name nothing that runs: a row of a
    /// traced request's decision record reads none of them. False for a
    /// registry made of settings alone, as a classic one is, and beside a
    /// document's path whose document was not loaded: that configuration
    /// runs the settings' document.
    pub(crate) fn runs_supplied_document(&self) -> bool {
        self.supplied_document
    }

    /// The trees Grand Central is lent, made at the first call
    /// under the numbers of `document`, the document the engine runs, whose
    /// block size is `page` tokens ([`LentTrees::lend`]). They are kept
    /// here in their cell. The engine's start calls it, and only where its
    /// document reads the prefixes sent to each worker. With the engine on
    /// no classic policy is made that would keep such trees. Where the
    /// start's document reads none, the first document a worker's label
    /// puts in force that reads them fills the same cell
    /// ([`LentTrees::under`]).
    pub(crate) fn lend_trees(
        &self,
        document: &PolicySpec,
        page: u32,
        workers: &WorkerRegistry,
    ) -> Arc<LentTrees> {
        LentTrees::lend(&self.lent_trees, document, page, workers)
    }

    /// The cell of the lent trees, for the object the engine reads its
    /// host's caches through. Trees lent behind a worker's label are read
    /// through the cell the start handed.
    pub(crate) fn lent_cell(&self) -> Arc<OnceLock<Arc<LentTrees>>> {
        Arc::clone(&self.lent_trees)
    }

    /// The trees Grand Central is lent, where a document put in force
    /// asked for them: for a case that reads what was made.
    #[cfg(test)]
    pub(crate) fn lent_trees(&self) -> Option<Arc<LentTrees>> {
        self.lent_trees.get().cloned()
    }

    /// The name the settings give the main policy: what a classic selection
    /// counts a request under where its model has no policy of its own. An
    /// answer of Grand Central that names no profile is counted under
    /// it, and no policy object is asked for the name.
    pub(crate) fn policy_name(&self) -> &'static str {
        self.default_policy_config.name()
    }

    /// The name the settings give the policy of a pair's `side`
    /// ([`Self::set_side_policy`]), and where they give the side none the
    /// name of the policy its getter falls back to: the main policy for a
    /// prefill or a decode side, `consistent_hashing` for an encode side.
    /// A side of Grand Central's answer that names no profile is
    /// counted under it. No policy object is asked for the name, and a
    /// policy handed whole ([`Self::set_prefill_policy`]) names nothing
    /// here.
    pub(crate) fn side_policy_name(&self, side: Side) -> &'static str {
        let kept = self.side_names[side as usize].get().copied();
        kept.unwrap_or_else(|| match side {
            Side::Prefill | Side::Decode => self.policy_name(),
            Side::Encode => PolicyConfig::ConsistentHashing.name(),
        })
    }

    /// Hand every policy the worker monitor's load feed (thread-safe, can be
    /// called after initialization); a policy created later takes it from
    /// the registry (see [`Self::publish_with_shared_state`]).
    pub(crate) fn set_load_receiver(&self, rx: Option<LoadReceiver>) {
        if !self.classic {
            return;
        }
        {
            let mut guard = self.load_rx.write();
            guard.clone_from(&rx);
        }
        self.each_policy(|policy| policy.set_load_receiver(rx.clone()));
    }

    /// Visit every policy the registry holds once: the default, the PD and
    /// EPD roles, then the per-model policies. A policy shared between slots
    /// (a model with no hint takes the default) is visited for the first
    /// slot it stands in only, so a visit that does work, a worker's
    /// removal, is not repeated per model.
    fn each_policy(&self, mut visit: impl FnMut(&Arc<dyn LoadBalancingPolicy>)) {
        let mut seen: Vec<*const ()> = Vec::new();
        let mut once = |policy: &Arc<dyn LoadBalancingPolicy>| {
            let ptr = Arc::as_ptr(policy) as *const ();
            if !seen.contains(&ptr) {
                seen.push(ptr);
                visit(policy);
            }
        };
        once(&self.default_policy);
        for role in [
            &self.prefill_policy,
            &self.decode_policy,
            &self.encode_policy,
        ] {
            if let Some(policy) = role.get() {
                once(policy);
            }
        }
        for entry in self.model_policies.iter() {
            once(entry.value());
        }
    }

    /// Attach the mesh outbound bridge (thread-safe, can be called after
    /// initialization). Every existing cache-aware policy gets the adapter
    /// wired in and its mesh flag raised (both flip
    /// atomically inside [`super::CacheAwarePolicy::set_mesh_tree_sync`]); every
    /// future cache-aware policy created here inherits both. Pass `None`
    /// to detach.
    pub fn set_mesh_tree_sync(&self, adapter: Option<Arc<TreeSyncAdapter>>) {
        if !self.classic {
            return;
        }
        {
            let mut guard = self.mesh_tree_sync.write();
            guard.clone_from(&adapter);
        }
        Self::maybe_inject_mesh_tree_sync(&self.default_policy, adapter.as_ref());
        if let Some(p) = self.prefill_policy.get() {
            Self::maybe_inject_mesh_tree_sync(p, adapter.as_ref());
        }
        if let Some(p) = self.decode_policy.get() {
            Self::maybe_inject_mesh_tree_sync(p, adapter.as_ref());
        }
        if let Some(p) = self.encode_policy.get() {
            Self::maybe_inject_mesh_tree_sync(p, adapter.as_ref());
        }
        for entry in self.model_policies.iter() {
            Self::maybe_inject_mesh_tree_sync(entry.value(), adapter.as_ref());
        }
    }

    /// Inject the mesh adapter into a policy if it's cache-aware.
    /// The setter also flips the policy's mesh flag to match adapter
    /// presence, so callers do not need to touch that flag directly.
    fn maybe_inject_mesh_tree_sync(
        policy: &Arc<dyn LoadBalancingPolicy>,
        adapter: Option<&Arc<TreeSyncAdapter>>,
    ) {
        if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
            cache_aware.set_mesh_tree_sync(adapter.cloned());
        }
    }

    /// The request-completion observer to install on every worker (see
    /// [`RequestCompletionSink`]): policies that book state at dispatch
    /// release it when the request's load guard drops.
    pub fn completion_sink(self: &Arc<Self>) -> Arc<dyn RequestCompletionSink> {
        Arc::new(PolicyCompletionSink {
            registry: Arc::downgrade(self),
            completion_heard: Arc::clone(&self.completion_heard),
        })
    }

    /// The request-completion observer a worker of this gateway is given
    /// at its registration: the registry's own ([`Self::completion_sink`])
    /// under the classic policies, and none where Grand Central places
    /// the requests. The engine hears a request's end from its placement,
    /// and a guard's drop then reaches no policy.
    pub fn worker_completion_sink(self: &Arc<Self>) -> Option<Arc<dyn RequestCompletionSink>> {
        self.classic.then(|| self.completion_sink())
    }

    /// What this registry counts for the rule that a gateway which runs
    /// Grand Central uses no classic policy: the classic policy
    /// objects it made or was handed, and the requests that reached its
    /// stand-in's placing call.
    ///
    /// A made or handed object is the default policy, the routing-key
    /// override's pin table, a model's own policy built from a worker's
    /// label, a side's policy of a pair or an encode deployment, a policy
    /// handed whole, or the rank policy. A policy counts once, with what
    /// its own constructor builds inside it. The gateway makes a classic
    /// policy nowhere else: the policy factory is called from this file
    /// alone, and the router factory builds the rank policy only for a
    /// registry that keeps classic policies. One object is not counted,
    /// the consistent-hashing policy [`Self::get_encode_policy`] builds at
    /// each call where no encode policy was set: a registry made for
    /// Grand Central never builds it.
    ///
    /// A registry made for Grand Central makes none of these. It
    /// reads zero until a request reaches its stand-in's placing call,
    /// which refuses the request and counts it. The stand-in a getter
    /// hands out is no classic object and does not count by itself: a
    /// reader may ask it its name and its text answers.
    pub fn classic_made_or_asked(&self) -> usize {
        self.made_or_asked.load(Ordering::Relaxed)
    }

    /// Whether the classic policies place this gateway's requests:
    /// `false` for a registry made for Grand Central. The router
    /// factory reads it before it builds a policy to hand over.
    pub(crate) fn keeps_classic_policies(&self) -> bool {
        self.classic
    }

    /// One more classic policy object was made or handed.
    fn count_classic_policy(&self) {
        self.made_or_asked.fetch_add(1, Ordering::Relaxed);
    }

    /// What the document in force needs of the host, where Grand
    /// Central stands: the load poll and the stored text answers are asked of
    /// it in a registry made for the engine. They are a group's poll and one
    /// stored byte, read with no model at hand.
    fn document_needs(&self) -> Option<Needs> {
        self.engine().map(|engine| engine.spec().needs())
    }

    /// The policy that places requests on `worker`: the prefill, decode or
    /// encode policy by worker type, else the model's policy. Completion
    /// reports and in-flight reconciliation both go there, and the worker's
    /// stream is chosen by what it needs (see `UpdatePoliciesStep`).
    pub(crate) fn policy_for_worker(&self, worker: &dyn Worker) -> Arc<dyn LoadBalancingPolicy> {
        match worker.worker_type() {
            WorkerType::Prefill => self.get_prefill_policy(),
            WorkerType::Decode => self.get_decode_policy(),
            WorkerType::Encode => self.get_encode_policy(),
            WorkerType::Regular => self.get_policy_or_default(worker.model_id()),
        }
    }

    /// Reconcile the policy that places requests on `worker` against the
    /// router's live in-flight count there (see
    /// [`LoadBalancingPolicy::reconcile_in_flight`]). The worker monitor
    /// calls this at every batch of a group's load answers, for every
    /// worker of the group but a handle that left an address where another
    /// worker counts on its own now (a handle a replacement swapped out
    /// shares the replacement's count and is still reconciled).
    pub fn reconcile_in_flight(&self, worker: &dyn Worker) {
        if !self.classic {
            return;
        }
        self.policy_for_worker(worker)
            .reconcile_in_flight(worker.url(), worker.load());
    }

    /// The policy for `model_id`'s requests: built for the model's first
    /// worker (from `policy_hint`, its `policy` label) and returned as it is
    /// for every later one, until no worker of this node serves the model
    /// ([`Self::on_model_unserved`]). Registering or replacing a worker of
    /// the model calls this as often as it likes.
    pub fn on_worker_added(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        if !self.classic {
            // No model has a policy object of its own under the engine: the
            // stand-in is answered. The label names the model's policy in
            // the spec in force instead.
            self.label_decides(model_id, policy_hint);
            return Arc::clone(&self.default_policy);
        }
        // Check if model already has a policy (lock-free read via DashMap)
        if let Some(existing_policy) = self.model_policies.get(model_id) {
            debug!(
                "Model {} already has policy: {}",
                model_id,
                existing_policy.name()
            );
            return Arc::clone(&existing_policy);
        }

        // New model - determine policy
        let policy = self.determine_policy_for_model(model_id, policy_hint);

        info!(
            "Assigning policy {} to new model {}",
            policy.name(),
            model_id
        );

        self.publish_with_shared_state(&policy, || {
            self.model_policies
                .insert(model_id.to_string(), Arc::clone(&policy));
        });
        self.refresh_text_needs();

        policy
    }

    /// The engine a worker's `policy` label is applied on: the one this
    /// gateway started, where it decides under the spec its routing
    /// settings mean. `None` under the classic policies, ahead of the
    /// engine's start, and beside a supplied spec, where no label is read.
    fn label_engine(&self) -> Option<&'static InProcess> {
        if self.classic || self.supplied_document {
            return None;
        }
        self.engine()
    }

    /// Under Grand Central, a registration of `model_id` with `hint` as
    /// its `policy` label: the registration that finds the model undecided
    /// decides its policy, and the spec that names it is put in force
    /// ([`Labels::registered`](super::labels::Labels::registered)). The
    /// registry's stored answers of the spec are read again behind it.
    fn label_decides(&self, model_id: &str, hint: Option<&str>) {
        let Some(engine) = self.label_engine() else {
            return;
        };
        let own = self.default_policy_config.name();
        if self.labels.registered(engine, model_id, hint, own) {
            self.read_spec_again(engine);
        }
    }

    /// Hand `policy` the shared state a cache-aware policy consumes (the KV
    /// event monitor, the backend load feed, the mesh tree bridge), then run
    /// `publish` while the three guards are still held. Holding them across
    /// the publish is what makes this race-free against the setters: a
    /// setter either wrote before these reads, or its propagation scan runs
    /// after `publish` and finds the policy in place.
    ///
    /// A policy that hears a request's end is noted ahead of `publish`
    /// (`completion_heard`), so the end of the first request it places
    /// already reaches it.
    fn publish_with_shared_state(
        &self,
        policy: &Arc<dyn LoadBalancingPolicy>,
        publish: impl FnOnce(),
    ) {
        let monitor = self.kv_event_monitor.read();
        let load_rx = self.load_rx.read();
        let mesh = self.mesh_tree_sync.read();
        Self::maybe_inject_monitor(policy, monitor.as_ref());
        policy.set_load_receiver(load_rx.as_ref().cloned());
        Self::maybe_inject_mesh_tree_sync(policy, mesh.as_ref());
        if policy.hears_request_complete() {
            self.completion_heard.store(true, Ordering::Release);
        }
        publish();
    }

    /// Called once no worker of this node serves `model_id` any more (see
    /// `WorkerRegistry::serves_model_locally`): the model's policy goes with
    /// its last worker, so a later registration builds the policy its own
    /// labels name.
    ///
    /// Under Grand Central no policy object stands for the model. What
    /// its deciding registration said goes with its last worker instead,
    /// and where its label stood in the spec in force, the spec without it
    /// is put in force (`Labels::unserved`, `policies/labels.rs`).
    pub fn on_model_unserved(&self, model_id: &str) {
        if let Some(engine) = self.label_engine() {
            if self.labels.unserved(engine, model_id) {
                self.read_spec_again(engine);
            }
            return;
        }
        if let Some((_, policy)) = self.model_policies.remove(model_id) {
            info!(
                "Removed policy {} for model {} (no worker of this node serves it)",
                policy.name(),
                model_id
            );
            self.refresh_text_needs();
        }
    }

    /// Get the policy for a model (lock-free via DashMap)
    pub fn get_policy(&self, model_id: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        self.model_policies.get(model_id).map(|r| Arc::clone(&r))
    }

    /// Get the default policy
    pub fn get_default_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        Arc::clone(&self.default_policy)
    }

    /// Get policy for a model, or default if not found
    pub fn get_policy_or_default(&self, model_id: &str) -> Arc<dyn LoadBalancingPolicy> {
        self.get_policy(model_id)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Every distinct policy this registry might dispatch requests
    /// through for `model_id`, ordered from most-specific to least
    /// (per-model → default → PD/EPD roles). Deduplicated by `Arc`
    /// pointer identity so a policy that appears in multiple slots
    /// (e.g. the same `CacheAwarePolicy` as both default and prefill
    /// role) is returned once.
    ///
    /// The tree-sync bridge uses this to reach every `CacheAwarePolicy`
    /// that could have produced a delta for `model_id` — reaching
    /// only `model_policies` misses PD-role and default-fallback
    /// deployments, and inbound deltas never resolve.
    pub(crate) fn policies_for_model(&self, model_id: &str) -> Vec<Arc<dyn LoadBalancingPolicy>> {
        let mut out: Vec<Arc<dyn LoadBalancingPolicy>> = Vec::new();
        let mut push = |candidate: Arc<dyn LoadBalancingPolicy>| {
            let ptr = Arc::as_ptr(&candidate) as *const ();
            if !out
                .iter()
                .any(|existing| Arc::as_ptr(existing) as *const () == ptr)
            {
                out.push(candidate);
            }
        };
        if let Some(policy) = self.get_policy(model_id) {
            push(policy);
        }
        push(Arc::clone(&self.default_policy));
        if let Some(p) = self.prefill_policy.get() {
            push(Arc::clone(p));
        }
        if let Some(p) = self.decode_policy.get() {
            push(Arc::clone(p));
        }
        if let Some(p) = self.encode_policy.get() {
            push(Arc::clone(p));
        }
        out
    }

    /// Determine policy for a new model
    fn determine_policy_for_model(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        // 1. Check policy hint from worker
        if let Some(policy_type) = policy_hint {
            debug!("Using policy hint '{}' for model {}", policy_type, model_id);
            return self.create_policy_from_type(policy_type);
        }

        // 2. Use default policy
        debug!("Using default policy for model {}", model_id);
        Arc::clone(&self.default_policy)
    }

    /// Create a policy from a type string. A hint naming the operator's
    /// default policy type is built from that config so it inherits the
    /// operator's tunables; other types are built with their defaults.
    /// Integration injection happens at publication in
    /// [`Self::on_worker_added`].
    fn create_policy_from_type(&self, policy_type: &str) -> Arc<dyn LoadBalancingPolicy> {
        if Self::hint_matches_config(policy_type, self.default_policy_config.name()) {
            self.count_classic_policy();
            Self::create_policy_from_config(&self.default_policy_config)
        } else if let Some(policy) = PolicyFactory::create_by_name(policy_type) {
            self.count_classic_policy();
            policy
        } else {
            warn!("Unknown policy type '{}', using default", policy_type);
            Arc::clone(&self.default_policy)
        }
    }

    /// Whether a policy hint names `config_name`, accepting the same
    /// underscore-stripped aliases as [`PolicyFactory::create_by_name`].
    fn hint_matches_config(policy_type: &str, config_name: &str) -> bool {
        let hint = policy_type.to_lowercase();
        hint == config_name || hint == config_name.replace('_', "")
    }

    /// Create a policy from a PolicyConfig (delegates to PolicyFactory)
    fn create_policy_from_config(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        PolicyFactory::create_from_config(config)
    }

    /// Builds the policy of a pair's `side` from the side's own `config`
    /// and sets it, once at startup, as [`Self::set_prefill_policy`] sets
    /// a policy handed whole. The registry keeps one policy a side. A
    /// gateway of many routers asks this once from each of its pair
    /// routers: the first policy set stands, and a later call builds
    /// nothing.
    pub fn set_side_policy(&self, side: Side, config: &PolicyConfig) {
        // The side's name stands whether or not a policy is built for it.
        let _ = self.side_names[side as usize].set(config.name());
        let kept = match side {
            Side::Prefill => &self.prefill_policy,
            Side::Decode => &self.decode_policy,
            Side::Encode => &self.encode_policy,
        };
        if !self.classic || kept.get().is_some() {
            return;
        }
        let policy = Self::create_policy_from_config(config);
        match side {
            Side::Prefill => self.set_prefill_policy(policy),
            Side::Decode => self.set_decode_policy(policy),
            Side::Encode => self.set_encode_policy(policy),
        }
    }

    /// Get current model->policy mappings (for debugging/monitoring)
    pub fn get_all_mappings(&self) -> HashMap<String, String> {
        self.model_policies
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().name().to_string()))
            .collect()
    }

    /// Clear all policies (useful for testing)
    pub fn clear(&self) {
        self.model_policies.clear();
        self.refresh_text_needs();
    }

    /// Set the prefill policy for PD mode (set once at startup).
    ///
    /// The router factory sets the prefill policy after the app context wired the
    /// KV event monitor, the load feed and the mesh tree bridge into the
    /// registry, and those setters only reach policies that already exist,
    /// so the policy takes that state here, under the shared-state read guards.
    pub fn set_prefill_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        self.publish_with_shared_state(&policy, || {
            // OnceLock::set returns Err if already set, which we ignore since
            // the policy should only be set once at startup
            let _ = self.prefill_policy.set(Arc::clone(&policy));
        });
    }

    pub fn set_dp_rank_policy(&self, policy: Arc<dyn DPRankLoadPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        // OnceLock::set returns Err if already set, which we ignore since
        // the policy should only be set once at startup
        debug!("set dp rank policy");
        let _ = self.dp_rank_policy.set(policy);
    }

    pub fn get_dp_rank_policy(&self) -> Option<Arc<dyn DPRankLoadPolicy>> {
        self.dp_rank_policy.get().map(Arc::clone)
    }

    /// Set the decode policy for PD mode (set once at startup).
    ///
    /// The router factory sets the decode policy after the app context wired the
    /// KV event monitor, the load feed and the mesh tree bridge into the
    /// registry, and those setters only reach policies that already exist,
    /// so the policy takes that state here, under the shared-state read guards.
    pub fn set_decode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        self.publish_with_shared_state(&policy, || {
            // OnceLock::set returns Err if already set, which we ignore since
            // the policy should only be set once at startup
            let _ = self.decode_policy.set(Arc::clone(&policy));
        });
    }

    /// Set the encode policy for EPD mode (set once at startup).
    ///
    /// The router factory sets the encode policy after the app context wired the
    /// KV event monitor, the load feed and the mesh tree bridge into the
    /// registry, and those setters only reach policies that already exist,
    /// so the policy takes that state here, under the shared-state read guards.
    pub fn set_encode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        self.publish_with_shared_state(&policy, || {
            // OnceLock::set returns Err if already set, which we ignore since
            // the policy should only be set once at startup
            let _ = self.encode_policy.set(Arc::clone(&policy));
        });
    }

    /// Get the prefill policy for PD mode, or default if not set (lock-free)
    pub fn get_prefill_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.prefill_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Get the decode policy for PD mode, or default if not set (lock-free)
    pub fn get_decode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.decode_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Get the encode policy for EPD mode. Falls back to consistent_hashing so
    /// repeated multimodal items keep stable affinity even when the main policy is
    /// load-oriented or random.
    pub fn get_encode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.encode_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| PolicyFactory::create_from_config(&PolicyConfig::ConsistentHashing))
    }

    /// Whether any registered policy (default or per-model) routes on
    /// request text this request cannot supply. Content-blind dispatch must
    /// stay buffered when one does: the model inside the unread body could
    /// select that policy. A routing hint lifts the requirement — with a
    /// valid `x-smg-routing-tokens` the buffered path never extracts text
    /// either (the hint wins over body-derived routing), and a valid
    /// routing-key header under the sticky override supersedes the policy
    /// before it reads text. Hints are validated by the same extractors
    /// selection uses, so malformed or over-cap values lift nothing.
    pub fn any_policy_needs_request_text(&self, headers: Option<&HeaderMap>) -> bool {
        self.any_policy_wants_text(headers, false)
    }

    /// Whether a route reads this request's body before it sends the
    /// request on. It does where a policy routes on the request's text
    /// ([`Self::any_policy_needs_request_text`]). Where Grand Central
    /// places every request it also does while a binding of its document
    /// keys by the request's own id: the id stands in the unread body too.
    /// A valid routing-tokens hint lifts that need with the text's: such a
    /// request is sent on unread, and the engine is handed no id for it. A
    /// routing key lifts the text's need alone.
    ///
    /// A route that holds the body asks the text question instead: it
    /// reads the id off the request, and renders no text for it.
    pub fn any_policy_needs_request_body(&self, headers: Option<&HeaderMap>) -> bool {
        self.read_text_needs(headers, TextNeeds::reads_body)
    }

    /// [`Self::any_policy_needs_request_text`] for a request whose token ids
    /// are available: a policy that routes on the ids and reads text only
    /// without them ([`LoadBalancingPolicy::needs_request_text_with_tokens`])
    /// does not count, so the ids go into the selection snapshot alone.
    pub fn any_policy_needs_request_text_with_tokens(&self, headers: Option<&HeaderMap>) -> bool {
        self.any_policy_wants_text(headers, true)
    }

    /// The two text questions, read of the stored answers under the shared
    /// rules ([`Self::read_text_needs`]).
    fn any_policy_wants_text(&self, headers: Option<&HeaderMap>, with_tokens: bool) -> bool {
        self.read_text_needs(headers, |needs, keyed_override| {
            needs.answer(with_tokens, keyed_override)
        })
    }

    /// The text questions' and the body question's shared rules: a valid
    /// routing-tokens hint lifts the requirement, and a valid routing key
    /// under the sticky override lifts it for the policies the override
    /// supersedes; what the policies answer is read from
    /// [`Self::text_needs`], kept current where a policy is added or
    /// removed, so a request walks nothing. `read` is the asker's reading
    /// of those answers, under such a key (its second word) or without one.
    fn read_text_needs(
        &self,
        headers: Option<&HeaderMap>,
        read: impl FnOnce(TextNeeds, bool) -> bool,
    ) -> bool {
        if parse_routing_tokens_hint(headers).is_some() {
            return false;
        }
        let keyed_override =
            self.routing_key_override && self.resolve_routing_key(headers).is_some();
        read(
            TextNeeds(self.text_needs.load(Ordering::Acquire)),
            keyed_override,
        )
    }

    /// Recompute [`Self::text_needs`] over the policies the text questions
    /// range over: the default policy and the per-model policies. Called
    /// where the per-model map changes; one recomputation at a time, so the
    /// bits published last are those of a walk that saw every earlier change.
    /// Where Grand Central places every request its document answers
    /// instead, and no policy is walked: called where the engine is set too.
    fn refresh_text_needs(&self) {
        let _one_at_a_time = self.text_needs_refresh.lock();
        let needs = match self.engine() {
            Some(engine) => TextNeeds::of_spec(&engine.spec()),
            None => self.policies_text_needs(),
        };
        self.text_needs.store(needs.0, Ordering::Release);
    }

    /// What the default policy and the per-model policies answer the text
    /// questions.
    fn policies_text_needs(&self) -> TextNeeds {
        let mut needs = TextNeeds::of(self.default_policy.as_ref());
        for entry in self.model_policies.iter() {
            let policy = entry.value().as_ref();
            needs = needs.join(TextNeeds::of(policy));
        }
        needs
    }

    /// Whether any policy routes on backend load (see
    /// [`LoadBalancingPolicy::needs_backend_loads`]): with load monitoring
    /// off, the worker monitor still polls a group while this holds.
    pub fn needs_backend_loads(&self) -> bool {
        if !self.classic {
            // The document's word, as the engine keeps the load channel by
            // it: a load report or a named signal read.
            return self
                .document_needs()
                .is_some_and(|needs| needs.loads || needs.signal_cells);
        }
        let mut needs = false;
        self.each_policy(|policy| needs |= policy.needs_backend_loads());
        needs
    }

    /// Whether the prefill or the decode policy reads the request text: the
    /// pair routers' body question. Under Grand Central the two side
    /// slots hold a stand-in that answers what a pair's own decisions read
    /// ([`TextNeeds::of_pairs`]), settled where the engine is set: a
    /// request looks nothing up, and no kind of registry is tested here.
    ///
    /// The count route asks it too, though its request is decided as a
    /// single one over the prefill pool: the classic pass asks the model's
    /// main policy there (`select_pass`). Beside a main policy that reads
    /// the text and sides that read none, either kind places a count with
    /// no text.
    pub(crate) fn pair_needs_request_text(&self) -> bool {
        self.get_prefill_policy().needs_request_text()
            || self.get_decode_policy().needs_request_text()
    }

    /// Whether `worker`'s stream carries its KV events into its model's
    /// index: what the policy that places requests on it reads
    /// ([`Self::policy_for_worker`]). Under Grand Central it is what a
    /// decision of the worker's kind for its model reads
    /// ([`Engine::needs_for`]), and not the document's whole list: a binding
    /// that another kind of worker runs under opens no stream to this one.
    /// The answer is no before an engine stands.
    pub(crate) fn worker_needs_kv_events(&self, worker: &dyn Worker) -> bool {
        if !self.classic {
            let phase = match worker.worker_type() {
                WorkerType::Regular => Phase::Single,
                WorkerType::Prefill => Phase::Prefill,
                WorkerType::Decode => Phase::Decode,
                WorkerType::Encode => Phase::Encode,
            };
            return self.engine().is_some_and(|engine| {
                let reads = engine.spec().engine().needs_for(worker.model_id(), phase);
                reads.events
            });
        }
        self.policy_for_worker(worker).needs_kv_events()
    }

    /// Initialize cache-aware policy with workers if applicable
    /// This should be called after workers are registered for a model
    pub fn init_cache_aware_policy(&self, model_id: &str, workers: &[Arc<dyn Worker>]) {
        // Get the policy for this model
        if let Some(policy) = self.get_policy(model_id) {
            if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
                debug!(
                    "Initializing cache-aware policy with {} workers for model {}",
                    workers.len(),
                    model_id
                );
                cache_aware.init_workers(workers);
            }
        }
    }

    /// Remove a worker from cache-aware policy if applicable
    /// This should be called when a worker is being removed
    pub fn remove_worker_from_cache_aware(&self, model_id: &str, worker_url: &str) {
        // Get the policy for this model
        if let Some(policy) = self.get_policy(model_id) {
            if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
                cache_aware.remove_worker_by_url(worker_url);
                debug!(
                    "Removed worker {} from cache-aware policy for model {}",
                    Endpoint::redacted_url(worker_url),
                    model_id
                );
            }
        }
    }

    /// Remove a worker from PD cache-aware policies if applicable
    /// This should be called when a prefill or decode worker is being removed
    pub fn remove_worker_from_pd_cache_aware(&self, worker_url: &str) {
        for (worker_type, policy) in [
            ("prefill", self.prefill_policy.get()),
            ("decode", self.decode_policy.get()),
            ("encode", self.encode_policy.get()),
        ] {
            if let Some(policy) = policy {
                if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
                    cache_aware.remove_worker_by_url(worker_url);
                    debug!(
                        "Removed worker {} from {} cache-aware policy",
                        Endpoint::redacted_url(worker_url),
                        worker_type
                    );
                }
            }
        }
    }

    /// Remove a batch of workers from every cache-aware policy that may route
    /// the model. Shared policies are deduplicated by Arc identity.
    pub(crate) fn remove_workers_from_cache_aware(
        &self,
        model_id: &str,
        worker_urls: &HashSet<String>,
    ) {
        // A model can route through its explicit, default, or PD/EPD policy.
        // `policies_for_model` deduplicates shared policy instances so each
        // tree is cleaned at most once.
        for policy in self.policies_for_model(model_id) {
            if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
                cache_aware.remove_workers_from_model(model_id, worker_urls);
                debug!(
                    "Removed {} workers from cache-aware policy for model {}",
                    worker_urls.len(),
                    model_id
                );
            }
        }
    }

    /// Drop the state every policy keeps on a removed worker (a load-aware
    /// policy's dispatch tally; see [`LoadBalancingPolicy::remove_worker`]),
    /// which would otherwise grow without bound under worker churn. Called
    /// on worker removal alongside the cache-aware cleanup above.
    pub fn remove_worker_from_policies(&self, worker_url: &str) {
        self.each_policy(|policy| policy.remove_worker(worker_url));
    }

    /// Whether the prefill and the decode side's policy read their side's
    /// workers at [`Self::init_pd_cache_aware_policies`] and
    /// [`Self::init_pd_bucket_policies`]. A side's policy is set once, so
    /// the answer of two set sides stands. While a side has none, both
    /// read as `true`: one can still be set, and those calls test it
    /// after their caller has listed the workers.
    pub(crate) fn pd_lists_read(&self) -> (bool, bool) {
        let (Some(prefill), Some(decode)) = (self.prefill_policy.get(), self.decode_policy.get())
        else {
            return (true, true);
        };
        let prefill = prefill.as_ref();
        (
            as_cache_aware(prefill).is_some() || as_bucket(prefill).is_some(),
            as_cache_aware(decode.as_ref()).is_some(),
        )
    }

    /// Initialize cache-aware policies for PD mode (prefill and decode) - lock-free
    pub fn init_pd_cache_aware_policies(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
    ) {
        // Initialize prefill policy if it's cache-aware (lock-free via OnceLock::get)
        if let Some(prefill_policy) = self.prefill_policy.get() {
            if let Some(cache_aware) = as_cache_aware(prefill_policy.as_ref()) {
                if !prefill_workers.is_empty() {
                    debug!(
                        "Initializing prefill cache-aware policy with {} workers",
                        prefill_workers.len()
                    );
                    cache_aware.init_workers(prefill_workers);
                }
            }
        }

        // Initialize decode policy if it's cache-aware (lock-free via OnceLock::get)
        if let Some(decode_policy) = self.decode_policy.get() {
            if let Some(cache_aware) = as_cache_aware(decode_policy.as_ref()) {
                if !decode_workers.is_empty() {
                    debug!(
                        "Initializing decode cache-aware policy with {} workers",
                        decode_workers.len()
                    );
                    cache_aware.init_workers(decode_workers);
                }
            }
        }
    }

    /// Initialize bucket policies for PD mode - lock-free
    pub fn init_pd_bucket_policies(&self, prefill_workers: &[Arc<dyn Worker>]) {
        // Initialize prefill policy if it's bucket (lock-free via OnceLock::get)
        if let Some(prefill_policy) = self.prefill_policy.get() {
            if let Some(bucket) = as_bucket(prefill_policy.as_ref()) {
                if !prefill_workers.is_empty() {
                    debug!(
                        "Initializing prefill bucket policy with {} workers",
                        prefill_workers.len()
                    );
                    bucket.init_prefill_worker_urls(prefill_workers);
                }
            }
        }
    }
}

impl std::fmt::Debug for PolicyRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolicyRegistry")
            .field("model_policies", &self.model_policies)
            .field("default_policy", &self.default_policy.name())
            .field(
                "text_needs",
                &TextNeeds(self.text_needs.load(Ordering::Relaxed)),
            )
            .finish()
    }
}

impl LoadConsumer for PolicyRegistry {
    fn needs_loads(&self) -> bool {
        self.needs_backend_loads() || self.get_dp_rank_policy().is_some()
    }

    fn reconcile_in_flight(&self, worker: &dyn Worker) {
        PolicyRegistry::reconcile_in_flight(self, worker);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/registry/tests.rs"]
mod tests;
