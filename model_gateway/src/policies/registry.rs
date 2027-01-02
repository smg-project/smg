use std::{
    collections::{HashMap, HashSet},
    ops::Deref,
    sync::{
        atomic::{fence, AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc, LazyLock, OnceLock, Weak,
    },
    time::Duration,
};

use dashmap::DashMap;
use http::{header::HeaderName, HeaderMap};
#[cfg(test)]
use openai_protocol::UNKNOWN_MODEL_ID;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxBuildHasher;
use smg_grand_central::{
    document::{AppliedSpec, Needs, PolicySpec},
    engine::{Engine, InProcess, PeerGroup, Phase},
    service::worker_follower::{self, UnderControllerCell},
};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, RequestCompletionSink, Worker, WorkerType},
        endpoint::Endpoint,
    },
    load::{monitor::LoadConsumer, state::LoadReceiver},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tracing::{debug, info, warn};

use super::{
    as_bucket, as_cache_aware, get_healthy_worker_indices,
    manual::{ExecutionBranch, PinState},
    normalize_model_key, DPRankLoadPolicy, LoadBalancingPolicy, ManualConfig, ManualPolicy,
    PolicyFactory, SelectWorkerInfo, WorkerRole,
};
use crate::{
    config::types::{
        ManualAssignmentMode, PdPairingMode, PolicyConfig, RouterConfig, RoutingKeyOverrideConfig,
        DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS,
    },
    engine_host::{hash_ring::HashRing, kept_rings::KeptRings, labels, lent_trees::LentTrees},
    kv_events::event_monitor::KvEventMonitor,
    mesh::adapters::TreeSyncAdapter,
    middleware::TokenBucket,
    observability::{cache_trace, metrics::Metrics},
    routers::common::{
        copies::Copies,
        header_utils::{
            extract_routing_key_hint_named, parse_routing_tokens_hint, ROUTING_KEY_HINT_MAX_BYTES,
        },
        pair_index::PdWire,
        place_request::Callers,
        snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
    },
    sync_barrier::SyncArc,
};

/// What a gateway under a controller asks its controller through: the one
/// link the gateway holds, and the holder of the worker objects the
/// controller's list lays, which names each followed worker's record. It
/// is the crate's record, which the link's keeper hands in a cell.
pub(crate) type UnderController = worker_follower::UnderController<ModelWorkerSnapshot>;

/// The prefill, decode or encode side of a disaggregated deployment, whose policy
/// [`PolicyRegistry::set_side_policy`] sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Prefill,
    Decode,
    Encode,
}

/// Holds the registry weakly so a worker outliving its registry reports to nobody instead of
/// keeping the registry alive.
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

/// Places nothing: a request reaching it is answered that no worker is available, never sent, and
/// counted on the registry's count.
#[derive(Debug)]
struct NoClassicPolicy {
    text_needs: Arc<AtomicU8>,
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TextNeeds(u8);

impl TextNeeds {
    const TEXT: u8 = 1;
    const TEXT_UNDER_KEY: u8 = 1 << 1;
    const TEXT_WITH_TOKENS: u8 = 1 << 2;
    const TEXT_WITH_TOKENS_UNDER_KEY: u8 = 1 << 3;
    /// No text question reads this bit: a route holding the body reads the id off the request and
    /// renders no text for it.
    const REQUEST_ID: u8 = 1 << 4;
    const OUTPUT_LIMIT: u8 = 1 << 5;
    /// Single-phase requests on prefill workers (`Phase::Single` text or shared prefill send sizing).
    const PREFILL_SINGLE_TEXT: u8 = 1 << 6;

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

    fn of_document(needs: Needs) -> Self {
        let with_tokens = needs.text;
        let without_tokens = with_tokens || needs.text_hashes || needs.prompt_size;
        Self::from_answers(without_tokens, with_tokens, true)
    }

    fn of_spec(spec: &AppliedSpec) -> Self {
        let mut text = Self::of_document(spec.needs());
        if spec.reads_output_limit() {
            text.0 |= Self::OUTPUT_LIMIT;
        }
        if spec.reads_request_id() {
            Self(text.0 | Self::REQUEST_ID)
        } else {
            text
        }
    }

    fn of_pairs(engine: &Engine) -> Self {
        let read = |phase| Self::of_document(engine.needs_for_phase(phase));
        let pair = read(Phase::Prefill).join(read(Phase::Decode));
        let mut single = engine.needs_for_phase(Phase::Single);
        single.prompt_size |= engine.sizes_prefill_sends();
        let bit =
            u8::from(Self::of_document(single).answer(false, false)) * Self::PREFILL_SINGLE_TEXT;
        Self(pair.0 | bit)
    }

    fn prefill_single_text(self) -> bool {
        self.0 & Self::PREFILL_SINGLE_TEXT != 0
    }

    fn answer(self, with_tokens: bool, keyed_override: bool) -> bool {
        let bit = match (with_tokens, keyed_override) {
            (false, false) => Self::TEXT,
            (false, true) => Self::TEXT_UNDER_KEY,
            (true, false) => Self::TEXT_WITH_TOKENS,
            (true, true) => Self::TEXT_WITH_TOKENS_UNDER_KEY,
        };
        self.0 & bit != 0
    }

    fn reads_body(self, keyed_override: bool) -> bool {
        let text = if keyed_override {
            Self::TEXT_UNDER_KEY
        } else {
            Self::TEXT
        };
        self.0 & (text | Self::REQUEST_ID) != 0
    }
}

/// Registry for managing model-to-policy mappings.
#[derive(Clone)]
pub struct PolicyRegistry {
    host: EngineHost,

    model_policies: SyncArc<DashMap<String, Arc<dyn LoadBalancingPolicy>, FxBuildHasher>>,

    /// Only ever set, and set before the policy is published; the completion sink reports to no
    /// policy while it reads no.
    completion_heard: Arc<AtomicBool>,

    default_policy: Arc<dyn LoadBalancingPolicy>,

    prefill_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    decode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    encode_policy: Arc<OnceLock<Arc<dyn LoadBalancingPolicy>>>,

    kv_event_monitor: SyncArc<RwLock<Option<Arc<KvEventMonitor>>>>,

    load_rx: SyncArc<RwLock<Option<LoadReceiver>>>,

    mesh_tree_sync: SyncArc<RwLock<Option<Arc<TreeSyncAdapter>>>>,

    dp_rank_policy: Arc<OnceLock<Arc<dyn DPRankLoadPolicy>>>,

    /// `None` in a registry made for Grand Central, whatever the settings say.
    routing_key_sticky: Option<SyncArc<Arc<ManualPolicy>>>,

    classic: bool,

    made_or_asked: Arc<AtomicUsize>,
}

const SINGLE_HOLDS: u8 = 1 << 0;
const PAIR_HOLDS: u8 = 1 << 1;

/// Tracks in-flight and held asks per model and pool when multiple router families share a phase,
/// so upkeep withholds conflicting pools within that phase.
#[derive(Debug, Default)]
pub(crate) struct SinglePoolHolds {
    enabled: AtomicU8,
    counts: DashMap<Arc<str>, [usize; Self::SLOTS], FxBuildHasher>,
}

#[must_use]
#[derive(Debug)]
pub(crate) struct ArmedSlot(Arc<str>, usize);

#[derive(Debug)]
pub(crate) struct SinglePoolHold(Arc<SinglePoolHolds>, ArmedSlot);

impl SinglePoolHolds {
    const FIRST_PAIR: usize = 3;
    const SLOTS: usize = Self::FIRST_PAIR + PdWire::COUNT;

    fn slot(pool: RoutingPool) -> Option<usize> {
        match pool {
            RoutingPool::HttpRegular => Some(0),
            RoutingPool::GrpcPipelineRegular => Some(1),
            RoutingPool::HttpPrefill => Some(2),
            _ => None,
        }
    }

    pub(crate) fn set_enabled(&self, single: bool, pair: bool) {
        let mask = (u8::from(single) * SINGLE_HOLDS) | (u8::from(pair) * PAIR_HOLDS);
        self.enabled.store(mask, Ordering::Release);
    }

    #[must_use = "the slot stays counted until it goes to keep or release"]
    pub(crate) fn arm(&self, model: &str, pool: RoutingPool) -> Option<ArmedSlot> {
        self.arm_slot(model, SINGLE_HOLDS, Self::slot(pool)?)
    }

    #[must_use = "the slot stays counted until it goes to keep or release"]
    pub(crate) fn arm_pair(&self, model: &str, wire: PdWire) -> Option<ArmedSlot> {
        self.arm_slot(model, PAIR_HOLDS, Self::FIRST_PAIR + wire.index())
    }

    fn arm_slot(&self, model: &str, bit: u8, slot: usize) -> Option<ArmedSlot> {
        if self.enabled.load(Ordering::Acquire) & bit == 0 {
            return None;
        }
        let key = if let Some(mut entry) = self.counts.get_mut(model) {
            entry[slot] += 1;
            Arc::clone(entry.key())
        } else {
            let key: Arc<str> = Arc::from(model);
            self.counts
                .entry(Arc::clone(&key))
                .or_insert([0; Self::SLOTS])[slot] += 1;
            key
        };
        // Pairs with `has_other`'s fence so this shard write cannot reorder past the caller's
        // snapshot read while upkeep sees the post-removal snapshot and an absent map entry.
        fence(Ordering::SeqCst);
        Some(ArmedSlot(key, slot))
    }

    pub(crate) fn keep(self: &Arc<Self>, armed: ArmedSlot) -> SinglePoolHold {
        SinglePoolHold(Arc::clone(self), armed)
    }

    pub(crate) fn release(&self, ArmedSlot(model, slot): ArmedSlot) {
        self.unarm(&model, slot);
    }

    fn unarm(&self, model: &str, slot: usize) {
        let removed = self.counts.remove_if_mut(model, |_, counts| {
            counts[slot] -= 1;
            counts == &[0; Self::SLOTS]
        });
        drop(removed);
    }

    pub(crate) fn has_other(&self, model: &str, allowed: RoutingPool) -> bool {
        Self::slot(allowed)
            .is_some_and(|slot| self.has_other_in(model, SINGLE_HOLDS, 0..Self::FIRST_PAIR, slot))
    }

    pub(crate) fn has_other_pair(&self, model: &str, allowed: PdWire) -> bool {
        self.has_other_in(
            model,
            PAIR_HOLDS,
            Self::FIRST_PAIR..Self::SLOTS,
            Self::FIRST_PAIR + allowed.index(),
        )
    }

    fn has_other_in(
        &self,
        model: &str,
        bit: u8,
        range: std::ops::Range<usize>,
        slot: usize,
    ) -> bool {
        if self.enabled.load(Ordering::Acquire) & bit == 0 {
            return false;
        }
        fence(Ordering::SeqCst);
        self.counts
            .get(model)
            .is_some_and(|e| range.into_iter().any(|i| i != slot && e[i] != 0))
    }

    #[cfg(test)]
    pub(crate) fn tracked(&self) -> (usize, usize) {
        let sum = self.counts.iter().map(|e| e.iter().sum::<usize>()).sum();
        (sum, self.counts.len())
    }
}

impl Drop for SinglePoolHold {
    fn drop(&mut self) {
        self.0.unarm(&self.1 .0, self.1 .1);
    }
}

/// The engine's half of the registry: what Grand Central runs on in this gateway.
///
/// Where the classic policies answer a question too, both types have a method of the same name:
/// this one gives the engine's answer, and the registry's hides it.
#[derive(Clone)]
pub struct EngineHost {
    text_needs: Arc<AtomicU8>,

    /// Serializes `text_needs` / `pair_text_needs` refreshes and spans a push's and a label's apply
    /// so a concurrent refresh cannot put back the standing spec's bits ahead of the apply.
    text_needs_refresh: Arc<Mutex<()>>,

    pair_text_needs: Arc<AtomicU8>,

    default_policy_config: SyncArc<PolicyConfig>,

    engine: SyncArc<OnceLock<&'static InProcess>>,
    pub(crate) copies: SyncArc<OnceLock<&'static Copies>>,

    controller: SyncArc<OnceLock<UnderControllerCell<ModelWorkerSnapshot>>>,
    controller_answer_wait: Duration,

    lent_trees: SyncArc<Arc<OnceLock<Arc<LentTrees>>>>,
    keep_lent_sent: Arc<AtomicBool>,

    routing_key_override: bool,

    side_names: Arc<[OnceLock<&'static str>; 3]>,

    routing_key_headers: Arc<Vec<HeaderName>>,
    pd_pairing_mode: PdPairingMode,
    under_controller: bool,
    supplied_document: bool,
    rings: SyncArc<Arc<KeptRings>>,
    labels: SyncArc<labels::Labels>,
    callers: SyncArc<Arc<Callers>>,
    /// The room of the requests this gateway holds on a ticket under a
    /// controller's address ([`Self::wait_place`]): fewer than its bound
    /// on requests in flight (`RouterConfig::hold_room`). `None` where
    /// nothing bounds them here: with that bound off, and with no
    /// controller; bypassed in `wait_place()` while `outer_limiter.is_bypassed()`.
    hold_room: Option<Arc<Semaphore>>,
    /// Outer concurrency limiter checked by `wait_place` to skip `hold_room` while bypassed.
    outer_limiter: Option<Arc<TokenBucket>>,
    single_pool_holds: SyncArc<Arc<SinglePoolHolds>>,
}

/// A sticky key with this many of its own requests already in flight on its
/// pinned worker (router-local, counted per replica) is bypassed and the
/// request reassigned. Guards one conversation stacking onto its pin; total
/// worker load is not a respill trigger.
const STICKY_INFLIGHT_CAP: u16 = 2;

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

impl Deref for PolicyRegistry {
    type Target = EngineHost;

    #[inline]
    fn deref(&self) -> &EngineHost {
        &self.host
    }
}

impl PolicyRegistry {
    /// A registry whose default policy is built from `default_policy_config`, with no routing-key
    /// override.
    pub fn new(default_policy_config: PolicyConfig) -> Self {
        Self::with_override(default_policy_config, RoutingKeyOverrideConfig::default())
    }

    /// A registry whose default policy is built from `default_policy_config`, with the sticky
    /// routing-key override when `routing_key_override` enables it.
    pub fn with_override(
        default_policy_config: PolicyConfig,
        routing_key_override: RoutingKeyOverrideConfig,
    ) -> Self {
        let host = EngineHost::for_engine(default_policy_config, routing_key_override.clone());
        Self::classic_over(host, &routing_key_override)
    }

    fn classic_over(host: EngineHost, routing_key_override: &RoutingKeyOverrideConfig) -> Self {
        let default_policy = Self::create_policy_from_config(&host.default_policy_config);
        let routing_key_sticky = routing_key_override.enabled.then(|| {
            Arc::new(ManualPolicy::with_config(ManualConfig {
                eviction_interval_secs: routing_key_override.eviction_interval_secs,
                max_idle_secs: routing_key_override.max_idle_secs,
                assignment_mode: routing_key_override.assignment_mode,
            }))
        });
        let made = 1 + usize::from(routing_key_sticky.is_some());
        Self::assembled(host, default_policy, routing_key_sticky, true, made)
    }

    /// The registry of a gateway whose requests Grand Central places (`grand_central: on`).
    pub fn for_engine(
        default_policy_config: PolicyConfig,
        routing_key_override: RoutingKeyOverrideConfig,
    ) -> Self {
        Self::over(EngineHost::for_engine(
            default_policy_config,
            routing_key_override,
        ))
    }

    fn over(host: EngineHost) -> Self {
        let asked = Arc::new(AtomicUsize::new(0));
        let stand_in_over = |text_needs: &Arc<AtomicU8>| -> Arc<dyn LoadBalancingPolicy> {
            Arc::new(NoClassicPolicy {
                text_needs: Arc::clone(text_needs),
                asked: Arc::clone(&asked),
            })
        };
        let stand_in = stand_in_over(&host.text_needs);
        let pair_side = stand_in_over(&host.pair_text_needs);
        Self {
            made_or_asked: asked,
            prefill_policy: Arc::new(OnceLock::from(Arc::clone(&pair_side))),
            decode_policy: Arc::new(OnceLock::from(pair_side)),
            // The encode slot is filled so its getter returns the stand-in instead of the classic
            // fallback.
            encode_policy: Arc::new(OnceLock::from(Arc::clone(&stand_in))),
            ..Self::assembled(host, stand_in, None, false, 0)
        }
    }

    /// The registry `config` asks for; when Grand Central places the requests it builds no classic
    /// policies.
    pub fn of_config(config: &RouterConfig) -> Self {
        let host = EngineHost::of_config(config);
        if config.engine_decides() {
            Self::over(host)
        } else {
            Self::classic_over(host, &config.routing_key_override)
        }
    }

    fn assembled(
        host: EngineHost,
        default_policy: Arc<dyn LoadBalancingPolicy>,
        routing_key_sticky: Option<Arc<ManualPolicy>>,
        classic: bool,
        made: usize,
    ) -> Self {
        let text_needs = TextNeeds::of(default_policy.as_ref());
        host.text_needs.store(text_needs.0, Ordering::Release);
        let completion_heard = default_policy.hears_request_complete();
        Self {
            host,
            model_policies: SyncArc::new(DashMap::with_hasher(FxBuildHasher)),
            completion_heard: Arc::new(AtomicBool::new(completion_heard)),
            default_policy,
            prefill_policy: Arc::new(OnceLock::new()),
            decode_policy: Arc::new(OnceLock::new()),
            encode_policy: Arc::new(OnceLock::new()),
            kv_event_monitor: SyncArc::new(RwLock::new(None)),
            load_rx: SyncArc::new(RwLock::new(None)),
            mesh_tree_sync: SyncArc::new(RwLock::new(None)),
            dp_rank_policy: Arc::new(OnceLock::new()),
            routing_key_sticky: routing_key_sticky.map(SyncArc::new),
            classic,
            made_or_asked: Arc::new(AtomicUsize::new(made)),
        }
    }

    /// Sets how strictly PD placement pairs prefill and decode descriptors.
    #[must_use]
    pub fn with_pd_pairing_mode(mut self, mode: PdPairingMode) -> Self {
        self.host.pd_pairing_mode = mode;
        self
    }

    pub(crate) fn with_outer_limiter(mut self, limiter: Option<Arc<TokenBucket>>) -> Self {
        self.host.outer_limiter = limiter;
        self
    }
}

/// The host's public methods under the registry's own path, so a call such as
/// `PolicyRegistry::pd_pairing_mode(&registry)` keeps compiling.
impl PolicyRegistry {
    #[cfg(any(test, feature = "test-util"))]
    pub fn hash_rings_are_current(&self, registry: &WorkerRegistry) -> bool {
        self.host.hash_rings_are_current(registry)
    }
    pub fn pd_pairing_mode(&self) -> PdPairingMode {
        self.host.pd_pairing_mode()
    }
    pub fn derive_rid_key<'a>(&self, rid: Option<&'a str>) -> Option<&'a str> {
        self.host.derive_rid_key(rid)
    }
    pub fn resolve_routing_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        self.host.resolve_routing_key(headers)
    }
    pub fn sticky_header_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        self.host.sticky_header_key(headers)
    }
    pub fn any_policy_needs_request_text(&self, headers: Option<&HeaderMap>) -> bool {
        self.host.any_policy_needs_request_text(headers)
    }
    pub fn any_policy_needs_request_text_with_tokens(&self, headers: Option<&HeaderMap>) -> bool {
        self.host.any_policy_needs_request_text_with_tokens(headers)
    }
    pub fn any_policy_needs_request_body(&self, headers: Option<&HeaderMap>) -> bool {
        self.host.any_policy_needs_request_body(headers)
    }
}

impl EngineHost {
    /// The host before its engine is set. A classic registry has one too, which decides nothing.
    pub fn for_engine(
        default_policy_config: PolicyConfig,
        routing_key_override: RoutingKeyOverrideConfig,
    ) -> Self {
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
        Self {
            text_needs: Arc::default(),
            text_needs_refresh: Arc::new(Mutex::new(())),
            pair_text_needs: Arc::default(),
            default_policy_config: SyncArc::new(default_policy_config),
            engine: SyncArc::new(OnceLock::new()),
            copies: SyncArc::default(),
            controller: SyncArc::new(OnceLock::new()),
            controller_answer_wait: Duration::from_millis(
                DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS as u64,
            ),
            lent_trees: SyncArc::new(Arc::new(OnceLock::new())),
            keep_lent_sent: Arc::new(AtomicBool::new(false)),
            routing_key_override: routing_key_override.enabled,
            side_names: Arc::default(),
            routing_key_headers: Arc::new(routing_key_headers),
            pd_pairing_mode: PdPairingMode::default(),
            under_controller: false,
            supplied_document: false,
            rings: SyncArc::new(Arc::new(KeptRings::default())),
            labels: SyncArc::default(),
            callers: SyncArc::default(),
            hold_room: None,
            outer_limiter: None,
            single_pool_holds: SyncArc::default(),
        }
    }

    /// The engine's half of the registry `config` asks for.
    pub fn of_config(config: &RouterConfig) -> Self {
        let decides = config.engine_decides();
        let (policy, routing_key_override) =
            (config.policy.clone(), config.routing_key_override.clone());
        let mut host = Self::for_engine(policy, routing_key_override);
        host.controller_answer_wait =
            Duration::from_millis(config.grand_central_answer_wait_ms as u64);
        let under_controller = config.grand_central_address.is_some();
        let supplied = config.policy_spec.is_some() || under_controller;
        host.supplied_document = decides && supplied;
        if decides {
            host.callers = SyncArc::new(Arc::new(Callers::from_config(config)));
        }
        host.under_controller = under_controller;
        let room = |room| Arc::new(Semaphore::new(room));
        host.hold_room = config.hold_room().map(room);
        host.with_pd_pairing_mode(config.pd_pairing_in_force())
    }

    /// A caller holding a client's name for the model resolves it at request entry, as for the
    /// registry's other reads by model.
    pub(crate) fn hash_ring(
        &self,
        registry: &WorkerRegistry,
        model_id: &str,
    ) -> Option<Arc<HashRing>> {
        self.rings
            .of(model_id, &registry.get_routing_snapshot(model_id))
    }

    pub(crate) fn hash_ring_of(
        &self,
        model_id: &str,
        generation: &ModelWorkerSnapshot,
    ) -> Option<Arc<HashRing>> {
        self.rings.of(model_id, generation)
    }

    /// Whether the hash rings match the current worker membership of `registry`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn hash_rings_are_current(&self, registry: &WorkerRegistry) -> bool {
        self.rings.are_current(registry)
    }

    pub(crate) fn keep_rings_warm(
        &self,
        registry: &Arc<WorkerRegistry>,
        runtime: &tokio::runtime::Handle,
    ) {
        self.rings.keep_warm(registry, runtime);
    }

    /// Sets how strictly PD placement pairs prefill and decode descriptors.
    #[must_use]
    pub fn with_pd_pairing_mode(mut self, mode: PdPairingMode) -> Self {
        self.pd_pairing_mode = mode;
        self
    }

    /// How strictly PD placement pairs prefill and decode descriptors.
    pub fn pd_pairing_mode(&self) -> PdPairingMode {
        if !self.under_controller {
            return self.pd_pairing_mode;
        }
        match self.engine() {
            Some(engine) => RouterConfig::pd_pairing_of(engine.pairing()),
            None => self.pd_pairing_mode,
        }
    }

    /// `None` when the override is disabled, there is no rid, or the key exceeds the routing-key
    /// byte cap; a rid that is nothing but suffix keys as itself.
    pub fn derive_rid_key<'a>(&self, rid: Option<&'a str>) -> Option<&'a str> {
        if !self.routing_key_override {
            return None;
        }
        let rid = rid?;
        let stripped = strip_lineage_suffixes(rid);
        let key = if stripped.is_empty() { rid } else { stripped };
        (!key.is_empty() && key.len() <= ROUTING_KEY_HINT_MAX_BYTES).then_some(key)
    }

    /// Resolve the routing key from the configured header names: the first header present with a
    /// valid value (non-empty UTF-8 within the byte cap) wins.
    pub fn resolve_routing_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        self.routing_key_headers
            .iter()
            .find_map(|name| extract_routing_key_hint_named(headers, name))
    }

    pub(crate) fn routing_key_header(&self) -> Option<&HeaderName> {
        self.routing_key_headers.first()
    }

    fn strip_header_key(raw: &str) -> &str {
        let stripped = strip_lineage_suffixes(raw);
        if stripped.is_empty() {
            raw
        } else {
            stripped
        }
    }

    /// Placement hands this key to every policy and the load guard counts under it, so selection
    /// and accounting agree.
    pub fn sticky_header_key<'a>(&self, headers: Option<&'a HeaderMap>) -> Option<&'a str> {
        let raw = self.resolve_routing_key(headers)?;
        Some(if self.routing_key_override {
            Self::strip_header_key(raw)
        } else {
            raw
        })
    }

    pub(crate) fn sticky_key<'a>(
        &self,
        headers: Option<&'a HeaderMap>,
        rid_key: Option<&'a str>,
    ) -> Option<&'a str> {
        self.sticky_header_key(headers).or(rid_key)
    }

    pub(crate) fn routing_key_override_enabled(&self) -> bool {
        self.routing_key_override
    }
}

impl PolicyRegistry {
    /// `info.routing_key` is the header key as placement derived it (lineage-stripped under the
    /// override); nothing strips twice.
    fn effective_sticky_key<'a>(
        &self,
        info: &SelectWorkerInfo<'a>,
    ) -> Option<(&'a str, &'static str)> {
        info.routing_key
            .or_else(|| self.sticky_header_key(info.headers))
            .map(|key| (key, "header"))
            .or_else(|| info.rid_key.map(|key| (key, "rid")))
    }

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

    /// The index in `workers` for `model_id`'s request, chosen by the sticky routing-key override
    /// when it places the request and by `policy` otherwise.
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

        // WorkerLoadGuard records the raw session key, so the cap must query that same key.
        let load_key = key;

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

        // A hit reads only its pin; the eligible list is built only where a worker must be chosen.
        let pin = sticky.peek_pin(workers, key, |idx| {
            super::is_pre_admitted() || info.admits(workers[idx].routing_state())
        });
        if let PinState::Pinned(idx) = pin {
            if !over_cap(idx) {
                return finish(Some(idx), ExecutionBranch::OccupiedHit);
            }
            // Re-pin only on a strict improvement, so fleet-wide pressure cannot random-walk the
            // pin off the prefix owner.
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

    fn maybe_inject_monitor(
        policy: &Arc<dyn LoadBalancingPolicy>,
        monitor: Option<&Arc<KvEventMonitor>>,
    ) {
        if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
            cache_aware.set_kv_event_monitor(monitor.cloned());
        }
    }
}

/// Joins what `spec` reads ahead of its apply, so that spec meets no request built meanwhile
/// without its text, or without its tenant, which would take the cap of `"*"`. Call it under
/// `text_needs_refresh`, and store the needs of the spec in force behind the apply.
fn join_needs([text, pairs]: [&AtomicU8; 2], callers: &Callers, spec: &AppliedSpec) {
    callers.read_spec_too(spec);
    pairs.fetch_or(TextNeeds::of_pairs(spec.engine()).0, Ordering::AcqRel);
    text.fetch_or(TextNeeds::of_spec(spec).0, Ordering::AcqRel);
}

impl EngineHost {
    #[inline]
    pub(crate) fn engine(&self) -> Option<&'static InProcess> {
        self.engine.get().copied()
    }

    pub(crate) fn set_engine(&self, engine: &'static InProcess) {
        if self.engine.set(engine).is_err() {
            warn!("Grand Central is already set: the second one is not taken");
            self.refresh_text_needs();
        } else {
            self.read_spec_again(engine);
        }
    }

    fn read_spec_again(&self, engine: &InProcess) {
        #[cfg(test)]
        tests::before_refresh_lock(&self.text_needs_refresh);
        let _one_at_a_time = self.text_needs_refresh.lock();
        let spec = engine.spec();
        self.callers.read_spec(&spec);
        self.store_engine_text_needs(&spec);
        Metrics::policy_spec_applied();
    }

    fn store_engine_text_needs(&self, spec: &AppliedSpec) {
        self.pair_text_needs
            .store(TextNeeds::of_pairs(spec.engine()).0, Ordering::Release);
        self.text_needs
            .store(TextNeeds::of_spec(spec).0, Ordering::Release);
    }

    #[inline]
    pub(crate) fn callers(&self) -> &Callers {
        &self.callers
    }

    #[inline]
    pub(crate) fn single_pool_holds(&self) -> &Arc<SinglePoolHolds> {
        &self.single_pool_holds
    }

    /// `Ok(None)` where nothing bounds the held requests; `Err` where one more would reach the
    /// gateway's bound on requests in flight, and that request does not wait.
    pub(crate) fn wait_place(&self) -> Result<Option<OwnedSemaphorePermit>, TryAcquireError> {
        if self.outer_limiter.as_ref().is_some_and(|b| b.is_bypassed()) {
            return Ok(None);
        }
        let room = self.hold_room.clone();
        room.map(Semaphore::try_acquire_owned).transpose()
    }

    /// The caller keeps the answer for as long as it asks through it: the keeper's cell lets go of
    /// its own at the gateway's leave.
    #[inline]
    pub(crate) fn controller(&self) -> Option<Arc<UnderController>> {
        self.controller.get()?.get()
    }

    #[inline]
    pub(crate) fn dispatch_shed(&self, workers: &WorkerRegistry) -> bool {
        self.controller.get().is_none() && workers.overload_shed_enabled()
    }

    pub(crate) fn controller_answer_wait(&self) -> Duration {
        self.controller_answer_wait
    }

    pub(crate) fn set_controller(&self, cell: UnderControllerCell<ModelWorkerSnapshot>) {
        if self.controller.set(cell).is_err() {
            warn!("A controller's link is already set: the second one is not taken");
        }
    }

    /// Applies a pushed spec in the order [`trees_under`](labels::trees_under) states.
    pub(crate) fn put_pushed(
        &self,
        engine: &InProcess,
        workers: &WorkerRegistry,
        document: PolicySpec,
        spec: AppliedSpec,
    ) -> Result<(), smg_grand_central::store::StaleGeneration> {
        let shed = RouterConfig::shed_word_of(&document);
        let (prev_roles, roles) = (engine.spec().overload_roles(), spec.overload_roles());
        let trees = &self.lent_trees;
        let followed = labels::trees_under(trees, workers, document, &spec, &self.keep_lent_sent);
        let applied = {
            // Spans the apply: a refresh in between would put back the standing spec's bits.
            let _one_at_a_time = self.text_needs_refresh.lock();
            let needs: [&AtomicU8; 2] = [&self.text_needs, &self.pair_text_needs];
            join_needs(needs, &self.callers, &spec);
            #[cfg(test)]
            tests::on_put_pushed_step(engine, self, false);
            let applied = engine.apply(spec);
            let active = engine.spec();
            if applied.is_err() {
                self.callers.set_flags(&active);
            }
            self.store_engine_text_needs(&active);
            applied
        };
        if let Err(stale) = applied {
            labels::trees_back(trees, followed);
            return Err(stale);
        }
        #[cfg(test)]
        tests::on_put_pushed_step(engine, self, true);
        workers.publish_again();
        self.read_spec_again(engine);
        let shed = shed.unwrap_or_else(|differs| {
            warn!("Grand Central: the routes steer under the pushed policy spec: {differs}");
            false
        });
        // Lower vetoes before writing the shed word and raise them after so readers never pair a
        // new shed word with vetoes the old document suppressed.
        let under = self.controller();
        if let Some(under) = under.as_deref() {
            under.state_overload_roles(prev_roles.intersection(roles));
        }
        workers.set_overload_shed(shed);
        if let Some(under) = under.as_deref() {
            under.state_overload_roles(roles);
        }
        // The retirement comes last: it can wait for a store's timer and walks each tree it
        // empties, while requests read the answers stored above.
        if let Some(owner) = trees.get() {
            owner.retire();
        }
        Ok(())
    }

    /// Hands the registry the maker of every later spec of this process,
    /// once, with the engine at the start
    /// ([`Respec`](labels::Respec)). A worker's `policy` label is
    /// built into a spec by it. A registry that was handed none applies no
    /// label. `workers` is the registry of the worker lists the engine is
    /// lent: they are published again behind each spec a label puts in
    /// force. The maker is handed with the cell of the lent trees, which
    /// follow each of those specs.
    pub(crate) fn set_respec(&self, respec: labels::Respec, workers: Arc<WorkerRegistry>) {
        let [text, pairs] = [&self.text_needs, &self.pair_text_needs].map(Arc::clone);
        let callers = Arc::clone(&self.callers);
        let joining = move |labels: &_, generation| {
            let made = respec(labels, generation);
            made.inspect(|(_, spec)| join_needs([&text, &pairs], &callers, spec))
        };
        let (trees, keep) = (
            Arc::clone(&self.lent_trees),
            Arc::clone(&self.keep_lent_sent),
        );
        self.labels
            .host()
            .set_respec(Box::new(joining), workers, trees, keep);
    }

    pub(crate) fn label_places(&self, model_id: &str, hint: &str) -> Option<bool> {
        let engine = self.engine()?;
        let own = self.default_policy_config.name();
        let supplied = self.supplied_document;
        Some(self.labels.places(engine, model_id, hint, own, supplied))
    }

    #[cfg(test)]
    pub(crate) fn placing_profile(&self, model_id: &str) -> Option<String> {
        self.engine()?.placing_profile(model_id)
    }

    pub(crate) fn runs_supplied_document(&self) -> bool {
        self.supplied_document
    }

    pub(crate) fn lend_trees(
        &self,
        document: &PolicySpec,
        page: u32,
        workers: &WorkerRegistry,
    ) -> Arc<LentTrees> {
        LentTrees::lend(&self.lent_trees, document, page, workers)
    }

    pub(crate) fn lent_cell(&self) -> Arc<OnceLock<Arc<LentTrees>>> {
        Arc::clone(&self.lent_trees)
    }

    pub(crate) fn keep_lent_sent(&self) {
        self.keep_lent_sent.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let _ = self.lent_trees.get().map(|t| t.keep_sent());
    }

    #[cfg(test)]
    pub(crate) fn lent_trees(&self) -> Option<Arc<LentTrees>> {
        self.lent_trees.get().cloned()
    }

    pub(crate) fn policy_name(&self) -> &'static str {
        self.default_policy_config.name()
    }

    pub(crate) fn side_policy_name(&self, side: Side) -> &'static str {
        let kept = self.side_names[side as usize].get().copied();
        kept.unwrap_or_else(|| match side {
            Side::Prefill | Side::Decode => self.policy_name(),
            Side::Encode => PolicyConfig::ConsistentHashing.name(),
        })
    }
}

impl PolicyRegistry {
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

    /// A policy shared between slots is visited only once, so a visit that does work is not
    /// repeated per model.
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

    /// Hands the mesh tree-sync adapter to every cache-aware policy, present and later; does
    /// nothing where Grand Central places requests.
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

    fn maybe_inject_mesh_tree_sync(
        policy: &Arc<dyn LoadBalancingPolicy>,
        adapter: Option<&Arc<TreeSyncAdapter>>,
    ) {
        if let Some(cache_aware) = as_cache_aware(policy.as_ref()) {
            cache_aware.set_mesh_tree_sync(adapter.cloned());
        }
    }

    /// The request-completion observer to install on every worker (see [`RequestCompletionSink`]):
    /// policies that book state at dispatch release it when the request's load guard drops.
    pub fn completion_sink(self: &Arc<Self>) -> Arc<dyn RequestCompletionSink> {
        Arc::new(PolicyCompletionSink {
            registry: Arc::downgrade(self),
            completion_heard: Arc::clone(&self.completion_heard),
        })
    }

    /// The completion observer to give a worker at registration: [`Self::completion_sink`], or
    /// `None` where Grand Central places the requests.
    pub fn worker_completion_sink(self: &Arc<Self>) -> Option<Arc<dyn RequestCompletionSink>> {
        self.classic.then(|| self.completion_sink())
    }

    /// The number of classic policies this registry made or was handed, plus the requests its
    /// stand-in policy was asked to place.
    pub fn classic_made_or_asked(&self) -> usize {
        self.made_or_asked.load(Ordering::Relaxed)
    }

    pub(crate) fn keeps_classic_policies(&self) -> bool {
        self.classic
    }

    fn count_classic_policy(&self) {
        self.made_or_asked.fetch_add(1, Ordering::Relaxed);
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

    /// Reconcile the policy that places requests on `worker` against the router's live in-flight
    /// count there (see [`LoadBalancingPolicy::reconcile_in_flight`]).
    pub fn reconcile_in_flight(&self, worker: &dyn Worker) {
        if !self.classic {
            return;
        }
        self.policy_for_worker(worker)
            .reconcile_in_flight(worker.url(), worker.load());
    }

    /// The policy for `model_id`'s requests, built from `policy_hint` for the model's first worker
    /// and kept until [`Self::on_model_unserved`]; the default policy under Grand Central.
    pub fn on_worker_added(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        if !self.classic {
            self.host.on_worker_added(model_id, policy_hint);
            return Arc::clone(&self.default_policy);
        }
        if let Some(existing_policy) = self.model_policies.get(model_id) {
            debug!(
                "Model {} already has policy: {}",
                model_id,
                existing_policy.name()
            );
            return Arc::clone(&existing_policy);
        }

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

    /// Holding the three guards across `publish` makes this race-free against the setters: a setter
    /// either wrote before these reads, or its propagation scan finds the policy in place.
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

    /// Drops `model_id`'s policy once no worker of this node serves the model, so a later
    /// registration builds the policy its own labels name.
    pub fn on_model_unserved(&self, model_id: &str) {
        if !self.classic {
            self.host.on_model_unserved(model_id);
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

    /// The policy kept for `model_id`, or `None` when the model has none.
    pub fn get_policy(&self, model_id: &str) -> Option<Arc<dyn LoadBalancingPolicy>> {
        self.model_policies.get(model_id).map(|r| Arc::clone(&r))
    }

    pub fn get_default_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        Arc::clone(&self.default_policy)
    }

    /// Get policy for a model, or default if not found.
    pub fn get_policy_or_default(&self, model_id: &str) -> Arc<dyn LoadBalancingPolicy> {
        self.get_policy(model_id)
            .unwrap_or_else(|| self.get_default_policy())
    }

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

    fn determine_policy_for_model(
        &self,
        model_id: &str,
        policy_hint: Option<&str>,
    ) -> Arc<dyn LoadBalancingPolicy> {
        if let Some(policy_type) = policy_hint {
            debug!("Using policy hint '{}' for model {}", policy_type, model_id);
            return self.create_policy_from_type(policy_type);
        }

        debug!("Using default policy for model {}", model_id);
        Arc::clone(&self.default_policy)
    }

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

    fn hint_matches_config(policy_type: &str, config_name: &str) -> bool {
        let hint = policy_type.to_lowercase();
        hint == config_name || hint == config_name.replace('_', "")
    }

    fn create_policy_from_config(config: &PolicyConfig) -> Arc<dyn LoadBalancingPolicy> {
        PolicyFactory::create_from_config(config)
    }

    /// Builds `side`'s policy from `config` and sets it, unless the side has one already or Grand
    /// Central places the requests.
    pub fn set_side_policy(&self, side: Side, config: &PolicyConfig) {
        // The side's name stands whether or not a policy is built for it.
        self.host.set_side_policy(side, config);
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

    /// Drops every model's policy; the default and side policies stay.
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
            let _ = self.prefill_policy.set(Arc::clone(&policy));
        });
    }

    pub fn set_dp_rank_policy(&self, policy: Arc<dyn DPRankLoadPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        debug!("set dp rank policy");
        let _ = self.dp_rank_policy.set(policy);
    }

    pub fn get_dp_rank_policy(&self) -> Option<Arc<dyn DPRankLoadPolicy>> {
        self.dp_rank_policy.get().map(Arc::clone)
    }

    /// Sets the decode policy for PD mode; a later call, or one where Grand Central places
    /// requests, changes nothing.
    pub fn set_decode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        self.publish_with_shared_state(&policy, || {
            let _ = self.decode_policy.set(Arc::clone(&policy));
        });
    }

    /// Sets the encode policy for EPD mode; a later call, or one where Grand Central places
    /// requests, changes nothing.
    pub fn set_encode_policy(&self, policy: Arc<dyn LoadBalancingPolicy>) {
        if !self.classic {
            return;
        }
        self.count_classic_policy();
        self.publish_with_shared_state(&policy, || {
            let _ = self.encode_policy.set(Arc::clone(&policy));
        });
    }

    /// The prefill policy for PD mode, or the default policy when none is set.
    pub fn get_prefill_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.prefill_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// The decode policy for PD mode, or the default policy when none is set.
    pub fn get_decode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        self.decode_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| self.get_default_policy())
    }

    /// Falls back to a shared `consistent_hashing` policy so repeated multimodal items keep stable
    /// affinity without per-call allocation even when the main policy is load-oriented or random.
    pub fn get_encode_policy(&self) -> Arc<dyn LoadBalancingPolicy> {
        static DEFAULT_ENCODE_POLICY: LazyLock<Arc<dyn LoadBalancingPolicy>> =
            LazyLock::new(|| PolicyFactory::create_from_config(&PolicyConfig::ConsistentHashing));

        self.encode_policy
            .get()
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&DEFAULT_ENCODE_POLICY))
    }
}

impl EngineHost {
    /// Content-blind dispatch must stay buffered when this holds: the model inside the unread body
    /// could select that policy.
    pub fn any_policy_needs_request_text(&self, headers: Option<&HeaderMap>) -> bool {
        self.any_policy_wants_text(headers, false)
    }

    /// Whether a route reads this request's body before it sends the request on.
    pub fn any_policy_needs_request_body(&self, headers: Option<&HeaderMap>) -> bool {
        if self.text_needs.load(Ordering::Acquire) & TextNeeds::OUTPUT_LIMIT != 0 {
            return true;
        }
        self.read_text_needs(headers, TextNeeds::reads_body)
    }

    /// [`Self::any_policy_needs_request_text`] for a request whose token ids are available, where a
    /// policy that reads text only without the ids does not count.
    pub fn any_policy_needs_request_text_with_tokens(&self, headers: Option<&HeaderMap>) -> bool {
        self.any_policy_wants_text(headers, true)
    }

    fn any_policy_wants_text(&self, headers: Option<&HeaderMap>, with_tokens: bool) -> bool {
        self.read_text_needs(headers, |needs, keyed_override| {
            needs.answer(with_tokens, keyed_override)
        })
    }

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

    fn refresh_text_needs(&self) {
        #[cfg(test)]
        tests::before_refresh_lock(&self.text_needs_refresh);
        let _one_at_a_time = self.text_needs_refresh.lock();
        if let Some(engine) = self.engine() {
            self.store_engine_text_needs(&engine.spec());
        }
    }

    fn label_engine(&self) -> Option<&'static InProcess> {
        if self.supplied_document {
            return None;
        }
        self.engine()
    }

    pub(crate) fn on_worker_added(&self, model_id: &str, hint: Option<&str>) {
        self.relabelled(|labels, engine| labels.registered(engine, model_id, hint));
    }

    pub(crate) fn on_model_unserved(&self, model_id: &str) {
        self.relabelled(|labels, engine| labels.unserved(engine, model_id));
    }

    /// `change` says whether a new spec took effect; the maker of that spec has joined its needs.
    fn relabelled(&self, change: impl FnOnce(&labels::Labels, &InProcess) -> bool) {
        let Some(engine) = self.label_engine() else {
            return;
        };
        let applied = {
            // Spans the apply, as in `put_pushed`.
            let _one_at_a_time = self.text_needs_refresh.lock();
            let applied = change(&self.labels, engine);
            let active = engine.spec();
            self.callers.set_flags(&active);
            self.store_engine_text_needs(&active);
            applied
        };
        if applied {
            self.read_spec_again(engine);
        }
    }

    pub(crate) fn set_side_policy(&self, side: Side, config: &PolicyConfig) {
        let _ = self.side_names[side as usize].set(config.name());
    }

    fn document_needs(&self) -> Option<Needs> {
        self.engine().map(|engine| engine.spec().needs())
    }

    pub(crate) fn needs_backend_loads(&self) -> bool {
        self.document_needs()
            .is_some_and(|needs| needs.loads || needs.signal_cells)
    }

    pub(crate) fn pair_needs_request_text(&self) -> bool {
        TextNeeds(self.pair_text_needs.load(Ordering::Acquire)).answer(false, false)
    }

    pub(crate) fn prefill_single_needs_request_text(&self) -> bool {
        TextNeeds(self.pair_text_needs.load(Ordering::Acquire)).prefill_single_text()
    }

    pub(crate) fn worker_needs_kv_events(&self, worker: &dyn Worker) -> bool {
        let phase = match worker.worker_type() {
            WorkerType::Regular => Phase::Single,
            WorkerType::Prefill => Phase::Prefill,
            WorkerType::Decode => Phase::Decode,
            WorkerType::Encode => Phase::Encode,
        };
        self.engine().is_some_and(|engine| {
            let reads = engine.spec().engine().needs_for(worker.model_id(), phase);
            reads.events || !self.peer_groups(worker).is_empty()
        })
    }

    /// The groups of peers that `worker` reads from and is read by, whose cache events tell a
    /// request which peer to name. Only a gRPC worker streams them.
    pub(crate) fn peer_groups(&self, worker: &dyn Worker) -> Vec<PeerGroup> {
        let streams = *worker.connection_mode() == ConnectionMode::Grpc;
        let engine = self.engine().filter(|_| streams);
        engine.map_or_else(Vec::new, |engine| engine.spec().peer_groups(worker))
    }

    pub(crate) fn worker_needs_peer_loads(&self, worker: &dyn Worker) -> bool {
        !self.peer_groups(worker).is_empty()
    }

    pub(crate) fn clear_cache_for_workers(&self, worker_urls: &[String]) {
        if worker_urls.is_empty() {
            return;
        }
        if let Some(engine) = self.engine() {
            engine.forget_prefixes(worker_urls);
        }
        if let Some(trees) = self.lent_trees.get() {
            trees.forget_workers(worker_urls);
        }
        if let Some(copies) = self.copies.get() {
            copies.clear_cache(worker_urls);
        }
    }
}

impl PolicyRegistry {
    fn refresh_text_needs(&self) {
        #[cfg(test)]
        tests::before_refresh_lock(&self.text_needs_refresh);
        let _one_at_a_time = self.text_needs_refresh.lock();
        match self.engine() {
            Some(engine) => self.store_engine_text_needs(&engine.spec()),
            None => self
                .text_needs
                .store(self.policies_text_needs().0, Ordering::Release),
        }
    }

    fn policies_text_needs(&self) -> TextNeeds {
        let mut needs = TextNeeds::of(self.default_policy.as_ref());
        for entry in self.model_policies.iter() {
            let policy = entry.value().as_ref();
            needs = needs.join(TextNeeds::of(policy));
        }
        needs
    }

    /// With load monitoring off, the worker monitor still polls a group while this holds.
    pub fn needs_backend_loads(&self) -> bool {
        if !self.classic {
            return self.host.needs_backend_loads();
        }
        let mut needs = false;
        self.each_policy(|policy| needs |= policy.needs_backend_loads());
        needs
    }

    pub(crate) fn pair_needs_request_text(&self) -> bool {
        if !self.classic {
            return self.host.pair_needs_request_text();
        }
        self.get_prefill_policy().needs_request_text()
            || self.get_decode_policy().needs_request_text()
    }

    pub(crate) fn prefill_single_needs_request_text(&self) -> bool {
        if self.engine().is_some() {
            return self.host.prefill_single_needs_request_text();
        }
        self.pair_needs_request_text()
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
            return self.host.worker_needs_kv_events(worker);
        }
        self.policy_for_worker(worker).needs_kv_events()
    }

    /// Initialize cache-aware policy with workers if applicable
    /// This should be called after workers are registered for a model
    pub fn init_cache_aware_policy(&self, model_id: &str, workers: &[Arc<dyn Worker>]) {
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

    /// Removes `worker_url` from `model_id`'s policy when that policy is cache-aware.
    pub fn remove_worker_from_cache_aware(&self, model_id: &str, worker_url: &str) {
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

    /// Removes `worker_url` from each prefill, decode and encode policy that is cache-aware.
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

    pub(crate) fn remove_workers_from_cache_aware(
        &self,
        model_id: &str,
        worker_urls: &HashSet<String>,
    ) {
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

    /// Drops the state every policy keeps on the removed worker `worker_url`, such as a load-aware
    /// policy's dispatch tally.
    pub fn remove_worker_from_policies(&self, worker_url: &str) {
        self.each_policy(|policy| policy.remove_worker(worker_url));
    }

    pub(crate) fn clear_cache_for_workers(&self, worker_urls: &[String]) {
        if worker_urls.is_empty() {
            return;
        }
        if !self.classic {
            self.host.clear_cache_for_workers(worker_urls);
            return;
        }
        let mut policies = Vec::new();
        self.each_policy(|policy| {
            if as_cache_aware(policy.as_ref()).is_some() {
                policies.push(Arc::clone(policy));
            }
        });
        for cache_aware in policies.iter().filter_map(|p| as_cache_aware(p.as_ref())) {
            for url in worker_urls {
                cache_aware.clear_worker_cache(url);
            }
        }
    }

    /// While a side has no policy, both read as `true`: one can still be set, and the init calls
    /// test it after their caller has listed the workers.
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

    /// Hands each non-empty worker list to its side's policy, prefill or decode, where that policy
    /// is cache-aware.
    pub fn init_pd_cache_aware_policies(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
    ) {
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

    /// Hands a non-empty `prefill_workers` to the prefill policy where that policy is a bucket
    /// policy.
    pub fn init_pd_bucket_policies(&self, prefill_workers: &[Arc<dyn Worker>]) {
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

    fn worker_needs_loads(&self, worker: &dyn Worker) -> bool {
        self.host.worker_needs_peer_loads(worker)
    }

    fn reconcile_in_flight(&self, worker: &dyn Worker) {
        PolicyRegistry::reconcile_in_flight(self, worker);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::mpsc::SyncSender,
        time::{Duration, Instant},
    };

    use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerLoadResponse};
    use smg_grand_central::document::{AppliedSpec, Pairing, PolicySpec};
    use smg_worker::{
        identity::basic::{Worker, WorkerLoadGuard, WorkerType},
        load::state::LoadSnapshot,
        test_support::{ready_worker, worker_with_model_aliases},
    };
    use tokio::sync::watch;
    use tracing_test::traced_test;

    use super::*;
    use crate::{
        config::RoutingMode,
        policies::{
            test_support::headers_with_routing_key, BucketConfig, BucketPolicy, CacheAwareConfig,
            CacheAwarePolicy, LeastLoadPolicy, SelectWorkerInfo,
        },
        routers::common::snapshot::test_support::worker_of,
    };

    fn every_making_step(registry: &PolicyRegistry) {
        registry.on_worker_added("labelled", Some("power_of_two"));
        registry.on_worker_added("plain", None);
        for side in [Side::Prefill, Side::Decode, Side::Encode] {
            registry.set_side_policy(side, &PolicyConfig::RoundRobin);
        }
        registry.set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::Random));
        registry.set_dp_rank_policy(Arc::new(crate::policies::MinimumTokensPolicy::new(None)));
    }

    #[test]
    fn the_hosts_public_methods_answer_under_the_registrys_path() {
        type Reads = fn(&PolicyRegistry, Option<&HeaderMap>) -> bool;
        let reads: [Reads; 3] = [
            PolicyRegistry::any_policy_needs_request_text,
            PolicyRegistry::any_policy_needs_request_text_with_tokens,
            PolicyRegistry::any_policy_needs_request_body,
        ];
        let registry = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let some = || Some(&registry);
        assert!(reads.iter().all(|reads| !reads(&registry, None)));
        assert_eq!(
            some().map(PolicyRegistry::pd_pairing_mode),
            Some(PdPairingMode::default())
        );
        assert_eq!(PolicyRegistry::derive_rid_key(&registry, Some("a")), None);
        assert_eq!(PolicyRegistry::resolve_routing_key(&registry, None), None);
        assert_eq!(PolicyRegistry::sticky_header_key(&registry, None), None);
        assert!(PolicyRegistry::hash_rings_are_current(
            &registry,
            &WorkerRegistry::new()
        ));
    }

    #[test]
    fn classic_a_registry_counts_each_policy_object_it_makes() {
        let classic = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
        assert_eq!(classic.classic_made_or_asked(), 2);
        every_making_step(&classic);
        assert_eq!(classic.classic_made_or_asked(), 8);
        assert_eq!(classic.derive_rid_key(Some("session-A")), Some("session-A"));
        assert!(Arc::new(classic).worker_completion_sink().is_some());
    }

    #[test]
    fn a_registry_made_for_the_engine_makes_no_classic_policy_object() {
        let engine = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        every_making_step(&engine);
        assert_eq!(engine.classic_made_or_asked(), 0);
        assert!(engine.get_policy("labelled").is_none());
        assert!(engine.get_dp_rank_policy().is_none());
        assert!(engine.routing_key_override_enabled());
        assert_eq!(engine.derive_rid_key(Some("session-A")), Some("session-A"));
        assert!(Arc::new(engine).worker_completion_sink().is_none());
    }

    #[test]
    fn the_stand_in_of_a_registry_made_for_the_engine_places_no_request() {
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        let info = SelectWorkerInfo::default();
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let placed = classic.get_default_policy().select_worker(&workers, &info);
        assert!(placed.is_some());

        let engine = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        for policy in [
            engine.get_default_policy(),
            engine.get_policy_or_default("any-model"),
            engine.get_prefill_policy(),
            engine.get_decode_policy(),
            engine.get_encode_policy(),
            engine.on_worker_added("any-model", Some("round_robin")),
        ] {
            let before = engine.classic_made_or_asked();
            assert_eq!(policy.select_worker(&workers, &info), None);
            assert_eq!(engine.select_worker(&policy, &workers, &info), None);
            assert_eq!(engine.classic_made_or_asked(), before + 2);
        }
    }

    #[test]
    fn the_stand_in_answers_the_text_questions_from_the_registrys_stored_bits() {
        let engine = PolicyRegistry::for_engine(
            PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
            RoutingKeyOverrideConfig::default(),
        );
        let stand_in = engine.get_default_policy();
        let sides = [engine.get_prefill_policy(), engine.get_decode_policy()];
        let answers = |policy: &Arc<dyn LoadBalancingPolicy>| {
            (
                policy.needs_request_text(),
                policy.needs_request_text_with_tokens(),
            )
        };
        assert_eq!(answers(&stand_in), (false, false));
        assert!(!engine.pair_needs_request_text());

        engine.text_needs.store(TextNeeds::TEXT, Ordering::Release);
        assert_eq!(answers(&stand_in), (true, false));
        assert!(engine.any_policy_needs_request_text(None));
        assert_eq!(sides.each_ref().map(answers), [(false, false); 2]);
        assert!(!engine.pair_needs_request_text());

        let text = TextNeeds::TEXT;
        engine.pair_text_needs.store(text, Ordering::Release);
        assert_eq!(sides.each_ref().map(answers), [(true, false); 2]);
        assert!(engine.pair_needs_request_text());

        let both = TextNeeds::TEXT | TextNeeds::TEXT_WITH_TOKENS;
        engine.text_needs.store(both, Ordering::Release);
        assert_eq!(answers(&engine.get_encode_policy()), (true, true));
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    #[test]
    fn under_the_engine_loads_and_cache_events_follow_the_document() {
        let asked = |settings: PolicyConfig, preset: &str| {
            let registry =
                PolicyRegistry::for_engine(settings, RoutingKeyOverrideConfig::default());
            let worker = worker_of("http://w1:8000", WorkerType::Regular);
            let ask = |registry: &PolicyRegistry| {
                (
                    LoadConsumer::needs_loads(registry),
                    registry.worker_needs_kv_events(worker.as_ref()),
                )
            };
            assert_eq!(ask(&registry), (false, false));
            let document = PolicySpec::preset(preset).expect("a stock preset");
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
            assert_eq!(registry.classic_made_or_asked(), 0);
            ask(&registry)
        };
        let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        assert_eq!(asked(cache_aware, "round_robin"), (false, false));
        assert_eq!(asked(PolicyConfig::RoundRobin, "cache_aware"), (true, true));
    }

    #[test]
    fn round_robin_engine_wants_loads_for_participating_peer_workers_under_conditional_monitoring()
    {
        use openai_protocol::model_card::ModelCard;
        use smg_grand_central::{
            document::{IndexSpec, PeerReadSpec},
            stages::StageRegistry,
        };
        use smg_worker::{
            identity::builder::BasicWorkerBuilder, test_support::no_health_check,
            worker::ConnectionMode,
        };

        use crate::routers::common::snapshot::{WorkerMonitor, WorkerRegistry};

        let registry = Arc::new(PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        ));
        let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
        let mut off_reads = PeerReadSpec::default();
        off_reads.enabled = false;
        let mut off_index = IndexSpec::default();
        off_index.peer_reads = Some(off_reads);
        document.index.insert("off-model".into(), off_index);
        let catalog = StageRegistry::builtin().naming_peers();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
        registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
        let monitor = WorkerMonitor::new(
            Arc::new(WorkerRegistry::new()),
            Arc::clone(&registry),
            1,
            false,
            true,
        );
        let build = |url: &str, mode: ConnectionMode, model: &str, peer: bool| -> Arc<dyn Worker> {
            let mut b = <BasicWorkerBuilder>::new(url)
                .connection_mode(mode)
                .models(vec![ModelCard::new(model)])
                .health_config(no_health_check());
            if peer {
                b = b
                    .label("peer_prefix_endpoints", r#"["peer:7100"]"#)
                    .label("peer_prefix_identity", "aa");
            }
            Arc::new(b.build())
        };
        let peer_grpc = build("grpc://w1:9000", ConnectionMode::Grpc, "m", true);
        let plain_grpc = build("grpc://w2:9000", ConnectionMode::Grpc, "m", false);
        let http_peer = build("http://w3:8000", ConnectionMode::Http, "m", true);
        let disabled_peer = build("grpc://w4:9000", ConnectionMode::Grpc, "off-model", true);
        assert!(monitor.loads_wanted(&[peer_grpc]));
        assert!(!monitor.loads_wanted(&[plain_grpc]));
        assert!(!monitor.loads_wanted(&[http_peer]));
        assert!(!monitor.loads_wanted(&[disabled_peer]));
    }

    #[test]
    fn under_the_engine_a_supplied_documents_pairing_is_the_registrys() {
        let pair_mode = || RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(
            RouterConfig::default().pd_pairing_mode,
            PdPairingMode::Lenient
        );
        for (pairing, mode) in [
            (Pairing::Off, PdPairingMode::Off),
            (Pairing::Lenient, PdPairingMode::Lenient),
            (Pairing::Strict, PdPairingMode::Strict),
        ] {
            let mut document =
                PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
            document.plans.pd_pair.pairing = pairing;
            let supplied = RouterConfig {
                mode: pair_mode(),
                grand_central: true,
                policy_spec: Some(document.clone()),
                ..RouterConfig::default()
            };
            assert_eq!(supplied.policy_document_in_force(), Ok(document));
            assert_eq!(PolicyRegistry::of_config(&supplied).pd_pairing_mode(), mode);
            let off = RouterConfig {
                grand_central: false,
                ..supplied
            };
            assert_eq!(
                PolicyRegistry::of_config(&off).pd_pairing_mode(),
                PdPairingMode::Lenient
            );
        }
        let settings = RouterConfig {
            mode: pair_mode(),
            grand_central: true,
            pd_pairing_mode: PdPairingMode::Strict,
            ..RouterConfig::default()
        };
        assert_eq!(
            PolicyRegistry::of_config(&settings).pd_pairing_mode(),
            PdPairingMode::Strict
        );
    }

    #[test]
    fn a_registry_knows_whether_its_gateway_runs_a_supplied_document() {
        let on = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let supplied = RouterConfig {
            policy_spec: Some(PolicySpec::preset("round_robin").expect("a stock preset")),
            ..on.clone()
        };
        let path = || Some("policy.yaml".to_owned());
        let read_from_its_path = RouterConfig {
            policy_spec_path: path(),
            ..supplied.clone()
        };
        let not_loaded = RouterConfig {
            policy_spec_path: path(),
            ..on.clone()
        };
        assert_eq!(
            not_loaded.policy_document_in_force(),
            not_loaded.policy_document(),
            "the settings' document"
        );
        let unread = RouterConfig {
            grand_central: false,
            ..supplied.clone()
        };
        let knows =
            |config: &RouterConfig| PolicyRegistry::of_config(config).runs_supplied_document();
        assert_eq!([&supplied, &read_from_its_path].map(knows), [true, true]);
        let settings_alone = [&on, &RouterConfig::default(), &unread, &not_loaded].map(knows);
        assert_eq!(settings_alone, [false; 4]);
        assert!(!PolicyRegistry::new(PolicyConfig::RoundRobin).runs_supplied_document());
    }

    #[test]
    fn classic_a_cache_aware_default_needs_the_text_the_load_poll_and_the_kv_events() {
        let registry = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        let regular = worker_of("http://w1:8000", WorkerType::Regular);
        assert!(registry.any_policy_needs_request_text(None));
        assert!(registry.needs_backend_loads());
        assert!(registry.worker_needs_kv_events(regular.as_ref()));
        assert!(registry.pair_needs_request_text());
    }

    #[test]
    fn under_the_engine_a_stream_and_a_pairs_text_follow_their_own_decisions() {
        let cache_aware = || PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864);
        let round_robin = || PolicyConfig::RoundRobin;
        let under = |mode: RoutingMode, main: PolicyConfig, pairs_of: Option<&str>| {
            let settings = RouterConfig {
                mode,
                policy: main,
                ..RouterConfig::default()
            };
            let registry = PolicyRegistry::for_engine(
                settings.policy.clone(),
                settings.routing_key_override.clone(),
            );
            let mut document = settings.policy_document().expect("the settings' document");
            if let Some(model) = pairs_of {
                document.bindings[0].matcher.model = model.to_owned();
            }
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
            registry
        };
        let pairs = |prefill: PolicyConfig, decode: PolicyConfig| RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: Some(prefill),
            decode_policy: Some(decode),
        };
        let asked = |registry: &PolicyRegistry| {
            let stream =
                |kind| registry.worker_needs_kv_events(worker_of("grpc://w:9000", kind).as_ref());
            (
                [
                    stream(WorkerType::Prefill),
                    stream(WorkerType::Decode),
                    stream(WorkerType::Regular),
                    stream(WorkerType::Encode),
                ],
                registry.pair_needs_request_text(),
                registry.any_policy_needs_request_text(None),
            )
        };
        let quiet_pairs = under(pairs(round_robin(), round_robin()), cache_aware(), None);
        let streams = [false, false, true, true];
        assert_eq!(asked(&quiet_pairs), (streams, false, true));
        let reading_pairs = under(pairs(cache_aware(), cache_aware()), round_robin(), None);
        let streams = [true, true, false, false];
        assert_eq!(asked(&reading_pairs), (streams, true, true));
        assert_eq!(quiet_pairs.classic_made_or_asked(), 0);
        let reading_prefill = under(pairs(cache_aware(), round_robin()), round_robin(), None);
        let streams = [true, false, false, false];
        assert_eq!(asked(&reading_prefill), (streams, true, true));
        let reading_decode = under(pairs(round_robin(), cache_aware()), round_robin(), None);
        let streams = [false, true, false, false];
        assert_eq!(asked(&reading_decode), (streams, true, true));
        let quiet = RouterConfig {
            mode: pairs(round_robin(), round_robin()),
            policy: cache_aware(),
            ..RouterConfig::default()
        };
        let document = quiet.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        reading_decode.set_engine(Box::leak(Box::new(InProcess::new(spec))));
        assert_eq!(asked(&reading_decode), (streams, true, true));

        let one_models = under(
            pairs(cache_aware(), cache_aware()),
            round_robin(),
            Some("m"),
        );
        assert_eq!(asked(&one_models), ([false; 4], true, true));
        let its_own = worker_with_model_aliases("grpc://m:9000", "m", &[], WorkerType::Prefill);
        assert!(one_models.worker_needs_kv_events(its_own.as_ref()));

        let three_sides = RoutingMode::EncodePrefillDecode {
            encode_urls: Vec::new(),
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            encode_policy: Some(cache_aware()),
            prefill_policy: Some(round_robin()),
            decode_policy: Some(round_robin()),
        };
        let reading_encode = under(three_sides, round_robin(), None);
        let streams = [false, false, false, true];
        assert_eq!(asked(&reading_encode), (streams, false, true));
    }

    #[test]
    fn under_the_engine_an_uncached_tokens_match_streams_kv_events_for_its_estimated_role() {
        let under = |bindings: &str| {
            let text = format!(
                r#"{{
                  "apiVersion": "smg.policy/v1",
                  "profiles": {{
                    "warm": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best" }},
                    "cold": {{ "filter": ["healthy"], "pick": "round-robin" }},
                    "side": {{ "filter": ["healthy"], "pick": "round-robin" }}
                  }},
                  "bindings": [{bindings}]
                }}"#
            );
            let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
            let config = RouterConfig {
                grand_central: true,
                ..RouterConfig::default()
            };
            let stages = config.stage_table(None);
            let spec = config
                .hosted_policy(&document, &stages)
                .expect("the gateway takes the document");
            let registry =
                PolicyRegistry::for_engine(PolicyConfig::RoundRobin, config.routing_key_override);
            registry.set_engine(Box::leak(Box::new(InProcess::new(spec))));
            registry
        };
        let asked = |registry: &PolicyRegistry, model: &str| {
            let stream = |kind| {
                registry.worker_needs_kv_events(
                    worker_with_model_aliases("grpc://w:9000", model, &[], kind).as_ref(),
                )
            };
            [
                stream(WorkerType::Prefill),
                stream(WorkerType::Decode),
                stream(WorkerType::Regular),
                stream(WorkerType::Encode),
            ]
        };

        let single = under(
            r#"{ "match": { "model": "chat-*", "uncached_tokens": { "max": 32 } }, "profile": "warm" },
               { "match": { "model": "chat-*" }, "profile": "cold" }"#,
        );
        assert_eq!(asked(&single, "chat-1"), [true, false, true, false]);
        assert_eq!(asked(&single, "other"), [false; 4]);

        let pair = under(
            r#"{ "match": { "model": "pd-*", "uncached_tokens": { "max": 32 } },
                 "plan": "pd-pair", "profile": { "prefill": "warm", "decode": "side" } },
               { "match": { "model": "pd-*" },
                 "plan": "pd-pair", "profile": { "prefill": "cold", "decode": "side" } }"#,
        );
        assert_eq!(asked(&pair, "pd-1"), [true, false, false, false]);
        assert_eq!(asked(&pair, "other"), [false; 4]);

        let epd = under(
            r#"{ "match": { "model": "epd-*", "uncached_tokens": { "max": 32 } },
                 "plan": "epd", "profile": { "encode": "side", "prefill": "warm", "decode": "side" } },
               { "match": { "model": "epd-*" },
                 "plan": "epd", "profile": { "encode": "side", "prefill": "cold", "decode": "side" } }"#,
        );
        assert_eq!(asked(&epd, "epd-1"), [true, false, false, false]);
        assert_eq!(asked(&epd, "other"), [false; 4]);
    }

    #[test]
    fn classic_an_encode_workers_kv_event_need_is_the_encode_policys_own() {
        let encode = worker_of("grpc://encode:9000", WorkerType::Encode);
        let regular = worker_of("http://w1:8000", WorkerType::Regular);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_encode_policy(cache_aware_policy());
        assert!(
            policies.worker_needs_kv_events(encode.as_ref()),
            "the encode policy reads the KV events"
        );
        assert!(
            !policies.worker_needs_kv_events(regular.as_ref()),
            "the round-robin default reads none"
        );
    }

    fn cache_aware_policy() -> Arc<dyn LoadBalancingPolicy> {
        Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        }))
    }

    #[test]
    fn classic_override_eligibility_skips_key_native_policies() {
        let honors = |name: &str| {
            PolicyFactory::create_by_name(name)
                .expect("a policy's name")
                .honors_routing_key()
        };
        assert!(!honors("cache_aware"));
        assert!(!honors("prefix_hash"));
        assert!(!honors("least_load"));
        assert!(honors("manual"));
        assert!(honors("consistent_hashing"));
    }

    #[test]
    fn classic_override_routes_keyed_request_stickily() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
            worker_of("http://w3", WorkerType::Regular),
        ];
        let headers = headers_with_routing_key("session-A");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let first = reg.select_worker(&policy, &workers, &info).unwrap();
        for _ in 0..5 {
            assert_eq!(reg.select_worker(&policy, &workers, &info), Some(first));
        }
    }

    #[test]
    fn classic_routing_key_override_keeps_model_pins_independent() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                assignment_mode: ManualAssignmentMode::Delegate,
                ..Default::default()
            },
        );
        let policy = reg.get_default_policy();
        let pools = [
            vec![
                worker_of("http://a1", WorkerType::Regular),
                worker_of("http://a2", WorkerType::Regular),
            ],
            vec![worker_of("http://b1", WorkerType::Regular)],
            vec![worker_of("http://c1", WorkerType::Regular)],
        ];
        let info = SelectWorkerInfo {
            rid_key: Some("session-42"),
            ..Default::default()
        };

        let first_a = reg
            .select_worker_for_model(&policy, "model-a", &pools[0], &info)
            .unwrap();
        reg.select_worker_for_model(&policy, "model-b", &pools[1], &info)
            .unwrap();
        reg.select_worker_for_model(&policy, "model-c", &pools[2], &info)
            .unwrap();

        assert_eq!(
            reg.select_worker_for_model(&policy, "model-a", &pools[0], &info),
            Some(first_a),
            "other models must not consume this model's bounded failover slots"
        );
    }

    #[test]
    fn classic_header_key_outranks_rid_under_key_native_policies() {
        for config in [
            PolicyConfig::Manual {
                eviction_interval_secs: 60,
                max_idle_secs: 3600,
                assignment_mode: ManualAssignmentMode::Random,
            },
            PolicyConfig::ConsistentHashing,
        ] {
            let reg = PolicyRegistry::with_override(
                config,
                RoutingKeyOverrideConfig {
                    enabled: true,
                    ..Default::default()
                },
            );
            let policy = reg.get_default_policy();
            let name = policy.name();
            assert!(policy.honors_routing_key(), "{name}");
            let workers = vec![
                worker_of("http://w1", WorkerType::Regular),
                worker_of("http://w2", WorkerType::Regular),
                worker_of("http://w3", WorkerType::Regular),
                worker_of("http://w4", WorkerType::Regular),
            ];
            let hash_ring = Some(Arc::new(HashRing::new(workers.iter().map(|w| w.url()))));
            let headers = headers_with_routing_key("conversation-42");
            let pinned = reg
                .select_worker(
                    &policy,
                    &workers,
                    &SelectWorkerInfo {
                        headers: Some(&headers),
                        routing_key: reg.resolve_routing_key(Some(&headers)),
                        hash_ring: hash_ring.clone(),
                        ..Default::default()
                    },
                )
                .unwrap();

            for request in 0..4 {
                let rid = format!("request:group:request-{request}");
                let info = SelectWorkerInfo {
                    headers: Some(&headers),
                    routing_key: reg.resolve_routing_key(Some(&headers)),
                    rid_key: reg.derive_rid_key(Some(&rid)),
                    hash_ring: hash_ring.clone(),
                    ..Default::default()
                };
                assert_eq!(
                    reg.select_worker(&policy, &workers, &info),
                    Some(pinned),
                    "{name}: header must outrank body rid {rid}"
                );
            }
            if let Some(manual) = policy.as_any().downcast_ref::<ManualPolicy>() {
                assert_eq!(manual.entry_count(), 1);
            }
        }
    }

    #[test]
    fn classic_override_without_key_uses_configured_policy() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        let info = SelectWorkerInfo::default(); // no key header
        let a = reg.select_worker(&policy, &workers, &info).unwrap();
        let b = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_ne!(a, b);
    }

    fn cache_aware_config() -> PolicyConfig {
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
    }

    fn headers_with_tokens(value: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert("x-smg-routing-tokens", value.parse().unwrap());
        h
    }

    fn enabled_override() -> RoutingKeyOverrideConfig {
        RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        }
    }

    #[test]
    fn classic_request_text_scan_is_false_for_text_free_policies() {
        let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(!reg.any_policy_needs_request_text(None));
        assert!(!reg.any_policy_needs_request_text(Some(&headers_with_routing_key("k"))));
    }

    #[test]
    fn classic_tokens_hint_lifts_text_requirement_only_when_valid() {
        let reg = PolicyRegistry::new(cache_aware_config());
        assert!(reg.any_policy_needs_request_text(None));
        assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
        assert!(reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,,3"))));
        let over_cap = vec!["7"; 513].join(",");
        assert!(reg.any_policy_needs_request_text(Some(&headers_with_tokens(&over_cap))));
    }

    #[test]
    fn classic_key_hint_lifts_text_requirement_only_under_enabled_override() {
        let without = PolicyRegistry::new(cache_aware_config());
        assert!(without.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));

        let with = PolicyRegistry::with_override(cache_aware_config(), enabled_override());
        assert!(with.any_policy_needs_request_text(None));
        assert!(!with.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));
        let over_cap = "k".repeat(129);
        assert!(with.any_policy_needs_request_text(Some(&headers_with_routing_key(&over_cap))));
    }

    #[test]
    fn classic_per_model_text_policy_scanned_with_the_same_hint_rules() {
        let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
        assert!(!reg.any_policy_needs_request_text(None));
        reg.on_worker_added("llama-3", Some("cache_aware"));
        assert!(reg.any_policy_needs_request_text(None));
        assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
        assert!(!reg.any_policy_needs_request_text(Some(&headers_with_routing_key("session-A"))));
    }

    #[test]
    fn classic_text_requirement_follows_the_per_model_policies() {
        let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
        reg.on_worker_added("plain", None);
        assert!(!reg.any_policy_needs_request_text(None));

        reg.on_worker_added("affine", Some("cache_aware"));
        reg.on_worker_added("affine", Some("cache_aware"));
        assert!(reg.any_policy_needs_request_text(None));
        reg.on_model_unserved("affine");
        assert!(!reg.any_policy_needs_request_text(None));
        reg.on_model_unserved("plain");
        assert!(!reg.any_policy_needs_request_text(None));

        reg.on_worker_added("affine", Some("cache_aware"));
        assert!(reg.any_policy_needs_request_text(None));
        reg.clear();
        assert!(!reg.any_policy_needs_request_text(None));
    }

    #[test]
    fn classic_text_requirement_under_a_key_counts_the_exempt_policies_only() {
        let reg = PolicyRegistry::with_override(cache_aware_config(), enabled_override());
        let keyed = headers_with_routing_key("session-A");
        assert!(reg.any_policy_needs_request_text(None));
        assert!(!reg.any_policy_needs_request_text(Some(&keyed)));
        assert!(!reg.any_policy_needs_request_text_with_tokens(None));
        assert_eq!(
            TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
            TextNeeds(TextNeeds::TEXT)
        );

        reg.model_policies
            .insert("keyed-text".to_string(), Arc::new(TextBesideIdsExempt));
        reg.refresh_text_needs();
        assert!(reg.any_policy_needs_request_text(Some(&keyed)));
        assert!(reg.any_policy_needs_request_text_with_tokens(Some(&keyed)));
        assert!(reg.any_policy_needs_request_text_with_tokens(None));
        assert!(!reg.any_policy_needs_request_text(Some(&headers_with_tokens("1,2,3"))));
        assert_eq!(
            TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
            TextNeeds(
                TextNeeds::TEXT
                    | TextNeeds::TEXT_UNDER_KEY
                    | TextNeeds::TEXT_WITH_TOKENS
                    | TextNeeds::TEXT_WITH_TOKENS_UNDER_KEY
            )
        );

        reg.model_policies.remove("keyed-text");
        reg.refresh_text_needs();
        assert!(!reg.any_policy_needs_request_text(Some(&keyed)));
        assert!(!reg.any_policy_needs_request_text_with_tokens(None));
        assert_eq!(
            TextNeeds(reg.text_needs.load(Ordering::Relaxed)),
            TextNeeds(TextNeeds::TEXT)
        );
    }

    #[derive(Debug)]
    struct TextBesideIdsExempt;

    impl LoadBalancingPolicy for TextBesideIdsExempt {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &SelectWorkerInfo,
        ) -> Option<usize> {
            (!workers.is_empty()).then_some(0)
        }

        fn name(&self) -> &'static str {
            "text_by_its_own_key"
        }

        fn honors_routing_key(&self) -> bool {
            true
        }

        fn needs_request_text(&self) -> bool {
            true
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[derive(Debug)]
    struct TextBesideIds;

    impl LoadBalancingPolicy for TextBesideIds {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &SelectWorkerInfo,
        ) -> Option<usize> {
            (!workers.is_empty()).then_some(0)
        }

        fn name(&self) -> &'static str {
            "text_beside_ids"
        }

        fn needs_request_text(&self) -> bool {
            true
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn classic_text_beside_token_ids_is_wanted_only_by_a_policy_that_reads_it_there() {
        let reg = PolicyRegistry::new(cache_aware_config());
        assert!(reg.any_policy_needs_request_text(None));
        assert!(!reg.any_policy_needs_request_text_with_tokens(None));
        assert!(!reg.any_policy_needs_request_text_with_tokens(Some(&headers_with_tokens("1,2,3"))));
        for policy in ["cache_aware", "bucket"] {
            let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
            reg.on_worker_added("llama-3", Some(policy));
            assert!(reg.any_policy_needs_request_text(None), "{policy}");
            assert!(
                !reg.any_policy_needs_request_text_with_tokens(None),
                "{policy}"
            );
        }
        let reg = PolicyRegistry::new(PolicyConfig::RoundRobin);
        reg.model_policies
            .insert("llama-text".to_string(), Arc::new(TextBesideIds));
        reg.refresh_text_needs();
        assert!(reg.any_policy_needs_request_text_with_tokens(None));
        assert!(!reg.any_policy_needs_request_text_with_tokens(Some(&headers_with_tokens("1,2,3"))));
    }

    #[test]
    fn classic_override_disabled_ignores_key() {
        let reg = PolicyRegistry::new(PolicyConfig::RoundRobin); // override off
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        let headers = headers_with_routing_key("session-A");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let a = reg.select_worker(&policy, &workers, &info).unwrap();
        let b = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_ne!(a, b);
    }

    fn override_with_headers(names: &[&str]) -> RoutingKeyOverrideConfig {
        RoutingKeyOverrideConfig {
            enabled: true,
            headers: names.iter().map(|n| n.to_string()).collect(),
            ..Default::default()
        }
    }

    fn headers_with(name: &str, key: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(HeaderName::try_from(name).unwrap(), key.parse().unwrap());
        h
    }

    #[test]
    fn resolve_routing_key_first_present_and_valid_wins() {
        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
        );

        let mut both = headers_with("x-routing-key", "primary");
        both.insert("x-smg-routing-key", "legacy".parse().unwrap());
        assert_eq!(reg.resolve_routing_key(Some(&both)), Some("primary"));

        let legacy_only = headers_with_routing_key("legacy");
        assert_eq!(reg.resolve_routing_key(Some(&legacy_only)), Some("legacy"));

        let mut over_cap_first = headers_with("x-routing-key", &"k".repeat(129));
        over_cap_first.insert("x-smg-routing-key", "legacy".parse().unwrap());
        assert_eq!(
            reg.resolve_routing_key(Some(&over_cap_first)),
            Some("legacy")
        );

        assert_eq!(reg.resolve_routing_key(None), None);
    }

    #[test]
    fn default_headers_ignore_unconfigured_names() {
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        assert_eq!(
            reg.resolve_routing_key(Some(&headers_with("x-routing-key", "primary"))),
            None
        );
        assert_eq!(
            reg.resolve_routing_key(Some(&headers_with_routing_key("legacy"))),
            Some("legacy")
        );
    }

    #[test]
    fn invalid_configured_header_names_are_skipped() {
        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            override_with_headers(&["not a header", "x-routing-key"]),
        );
        assert_eq!(
            reg.resolve_routing_key(Some(&headers_with("x-routing-key", "primary"))),
            Some("primary")
        );
    }

    #[test]
    fn header_keys_share_rid_lineage_stripping() {
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        assert_eq!(
            reg.sticky_header_key(Some(&headers_with_routing_key("conv_t2"))),
            Some("conv")
        );
        assert_eq!(
            reg.sticky_header_key(Some(&headers_with_routing_key("conv_t2_r1"))),
            Some("conv")
        );
        assert_eq!(
            reg.sticky_header_key(Some(&headers_with_routing_key("_t1"))),
            Some("_t1")
        );

        let disabled = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        assert_eq!(
            disabled.sticky_header_key(Some(&headers_with_routing_key("conv_t2"))),
            Some("conv_t2")
        );
    }

    #[test]
    fn classic_header_turns_pin_the_same_sticky_entry() {
        let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
            worker_of("http://w3", WorkerType::Regular),
        ];
        let t1 = headers_with_routing_key("conv_t1");
        let info_t1 = SelectWorkerInfo {
            headers: Some(&t1),
            ..Default::default()
        };
        let first = reg.select_worker(&policy, &workers, &info_t1).unwrap();
        let t2 = headers_with_routing_key("conv_t2");
        let info_t2 = SelectWorkerInfo {
            headers: Some(&t2),
            ..Default::default()
        };
        for _ in 0..5 {
            assert_eq!(reg.select_worker(&policy, &workers, &info_t2), Some(first));
        }
    }

    #[test]
    fn classic_alternate_header_routes_stickily() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
            worker_of("http://w3", WorkerType::Regular),
        ];
        let headers = headers_with("x-routing-key", "session-A");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };
        let first = reg.select_worker(&policy, &workers, &info).unwrap();
        for _ in 0..5 {
            assert_eq!(reg.select_worker(&policy, &workers, &info), Some(first));
        }
    }

    #[test]
    fn classic_alternate_header_lifts_text_gate() {
        let reg = PolicyRegistry::with_override(
            cache_aware_config(),
            override_with_headers(&["x-routing-key", "x-smg-routing-key"]),
        );
        assert!(
            !reg.any_policy_needs_request_text(Some(&headers_with("x-routing-key", "session-A")))
        );
        assert!(reg.any_policy_needs_request_text(Some(&headers_with("x-other-key", "session-A"))));
    }

    fn rid_override(assignment_mode: ManualAssignmentMode) -> RoutingKeyOverrideConfig {
        RoutingKeyOverrideConfig {
            enabled: true,
            assignment_mode,
            ..Default::default()
        }
    }

    fn delegating_registry_with_two_workers() -> (
        PolicyRegistry,
        Arc<dyn LoadBalancingPolicy>,
        Vec<Arc<dyn Worker>>,
    ) {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::Delegate),
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        (reg, policy, workers)
    }

    #[test]
    fn derive_rid_key_strips_turn_and_retry_suffixes() {
        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::Delegate),
        );
        assert_eq!(reg.derive_rid_key(Some("conv123_t1")), Some("conv123"));
        assert_eq!(reg.derive_rid_key(Some("conv123_t12")), Some("conv123"));
        assert_eq!(reg.derive_rid_key(Some("conv123_t2_r1")), Some("conv123"));
        assert_eq!(reg.derive_rid_key(Some("conv123_r1")), Some("conv123"));
        assert_eq!(reg.derive_rid_key(Some("conv_t1_t2")), Some("conv_t1"));
        assert_eq!(
            reg.derive_rid_key(Some("under_scored_id")),
            Some("under_scored_id")
        );
        assert_eq!(reg.derive_rid_key(Some("no-suffix")), Some("no-suffix"));
        assert_eq!(reg.derive_rid_key(Some("conv_tx1")), Some("conv_tx1"));
        assert_eq!(reg.derive_rid_key(Some("conv_t")), Some("conv_t"));
        assert_eq!(reg.derive_rid_key(Some("_t1")), Some("_t1"));
        assert_eq!(reg.derive_rid_key(None), None);
        let over_cap = format!("{}_t1", "k".repeat(200));
        assert_eq!(reg.derive_rid_key(Some(&over_cap)), None);

        let disabled = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        assert_eq!(disabled.derive_rid_key(Some("conv123_t1")), None);
    }

    #[test]
    fn classic_header_key_wins_over_rid_and_rid_is_fallback() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();

        let headers = headers_with_routing_key("conversation-42");
        let first = reg
            .select_worker(
                &policy,
                &workers,
                &SelectWorkerInfo {
                    headers: Some(&headers),
                    rid_key: Some("request:group:request-1"),
                    ..Default::default()
                },
            )
            .unwrap();
        for rid in ["request:group:request-2", "request:group:request-3"] {
            assert_eq!(
                reg.select_worker(
                    &policy,
                    &workers,
                    &SelectWorkerInfo {
                        headers: Some(&headers),
                        rid_key: Some(rid),
                        ..Default::default()
                    },
                ),
                Some(first)
            );
        }

        assert_eq!(reg.routing_key_sticky.as_ref().unwrap().entry_count(), 1);

        let rid_info = SelectWorkerInfo {
            rid_key: reg.derive_rid_key(Some("conv42_t1")),
            ..Default::default()
        };
        let pinned = reg.select_worker(&policy, &workers, &rid_info).unwrap();
        assert_ne!(pinned, first);
        assert_eq!(
            reg.select_worker(
                &policy,
                &workers,
                &SelectWorkerInfo {
                    rid_key: reg.derive_rid_key(Some("conv42_t2_r1")),
                    ..Default::default()
                },
            ),
            Some(pinned)
        );
    }

    #[test]
    fn classic_invalid_header_keys_fall_back_to_rid_for_selection_and_accounting() {
        let reg = PolicyRegistry::with_override(PolicyConfig::RoundRobin, enabled_override());
        let rid_key = reg.derive_rid_key(Some("conversation_t2_r1"));
        let mut invalid_utf8 = HeaderMap::new();
        invalid_utf8.insert(
            "x-smg-routing-key",
            http::HeaderValue::from_bytes(&[0xff]).unwrap(),
        );
        for headers in [
            HeaderMap::new(),
            headers_with_routing_key(""),
            headers_with_routing_key(&"k".repeat(ROUTING_KEY_HINT_MAX_BYTES + 1)),
            invalid_utf8,
        ] {
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                rid_key,
                ..Default::default()
            };
            assert_eq!(
                reg.effective_sticky_key(&info),
                Some(("conversation", "rid"))
            );
            assert_eq!(
                reg.sticky_key(Some(&headers), rid_key),
                Some("conversation")
            );
        }
    }

    #[test]
    fn classic_header_priority_accounts_inflight_requests_under_the_selected_key() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let headers = headers_with_routing_key("conversation_t1");
        let mut guards = Vec::new();
        for rid in ["request-1", "request-2", "request-3"] {
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                rid_key: Some(rid),
                ..Default::default()
            };
            assert_eq!(
                reg.effective_sticky_key(&info),
                Some(("conversation", "header"))
            );
            let selected = reg.select_worker(&policy, &workers, &info).unwrap();
            assert_eq!(
                selected,
                usize::from(guards.len() == usize::from(STICKY_INFLIGHT_CAP))
            );
            guards.push(WorkerLoadGuard::with_key(
                workers[selected].clone(),
                reg.sticky_key(Some(&headers), info.rid_key),
            ));
            assert_eq!(workers[selected].routing_key_inflight(rid), 0);
        }
        assert_eq!(workers[0].routing_key_inflight("conversation"), 2);
        assert_eq!(workers[1].routing_key_inflight("conversation"), 1);
        drop(guards);
        assert_eq!(workers[0].routing_key_inflight("conversation"), 0);
        assert_eq!(workers[1].routing_key_inflight("conversation"), 0);
    }

    #[test]
    fn classic_delegate_assignment_routes_via_underlying_policy_then_pins() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 10000),
            rid_override(ManualAssignmentMode::Delegate),
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        as_cache_aware(policy.as_ref())
            .unwrap()
            .init_workers(&workers);

        let turn1_text = "conversation opening with a long shared instruction block";
        let seeded = reg
            .select_worker(
                &policy,
                &workers,
                &SelectWorkerInfo {
                    request_text: Some(turn1_text),
                    ..Default::default()
                },
            )
            .unwrap();

        let key = reg.derive_rid_key(Some("conv42_t1")).unwrap();
        let keyed_turn1 = SelectWorkerInfo {
            request_text: Some(turn1_text),
            rid_key: Some(key),
            ..Default::default()
        };
        assert_eq!(
            reg.select_worker(&policy, &workers, &keyed_turn1),
            Some(seeded)
        );

        // The policy alone would pick the other worker (its tie-break counts prior selections), so
        // equality proves the pin decided.
        let keyed_turn2 = SelectWorkerInfo {
            request_text: Some("unrelated follow-up tail"),
            rid_key: reg.derive_rid_key(Some("conv42_t2")),
            ..Default::default()
        };
        assert_eq!(
            reg.select_worker(&policy, &workers, &keyed_turn2),
            Some(seeded)
        );
    }

    #[test]
    #[traced_test]
    fn classic_sticky_selection_emits_decision_line_per_request() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let info = SelectWorkerInfo {
            rid_key: Some("conv1"),
            ..Default::default()
        };
        reg.select_worker(&policy, &workers, &info).unwrap();
        assert!(logs_contain("Sticky routing decision"));
        assert!(logs_contain("vacant"));
        reg.select_worker(&policy, &workers, &info).unwrap();
        assert!(logs_contain("occupied_hit"));
    }

    #[test]
    fn classic_the_debug_lines_name_a_worker_masked() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        const LINES: [(&str, &str); 3] = [
            ("the sticky decision", "Sticky routing decision"),
            (
                "the removal from a model's policy",
                "from cache-aware policy for model",
            ),
            (
                "the removal from a role's policy",
                "from prefill cache-aware policy",
            ),
        ];
        let address = |host: &str| format!("http://user:s3cret@{host}:8000/v1?token=s3cret");

        let registry = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::Delegate),
        );
        let workers = vec![
            worker_of(&address("w1"), WorkerType::Regular),
            worker_of(&address("w2"), WorkerType::Regular),
        ];
        let info = SelectWorkerInfo {
            rid_key: Some("conv1"),
            ..Default::default()
        };
        registry
            .select_worker(&registry.get_default_policy(), &workers, &info)
            .unwrap();

        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.on_worker_added("llama-3", Some("cache_aware"));
        registry.remove_worker_from_cache_aware("llama-3", &address("w3"));
        registry.set_prefill_policy(cache_aware_policy());
        registry.remove_worker_from_pd_cache_aware(&address("w4"));

        logs.assert(|lines: &[&str]| {
            let written = |told_by: &str| -> Vec<&str> {
                lines
                    .iter()
                    .copied()
                    .filter(|line| line.contains(told_by))
                    .collect()
            };
            let unwritten: Vec<&str> = LINES
                .iter()
                .filter(|(_, told_by)| written(told_by).is_empty())
                .map(|(line, _)| *line)
                .collect();
            if !unwritten.is_empty() {
                return Err(format!("lines nothing wrote: {unwritten:#?}"));
            }
            let whole: Vec<&str> = LINES
                .iter()
                .filter(|(_, told_by)| {
                    written(told_by)
                        .iter()
                        .any(|line| !line.contains("http://***@") || line.contains("s3cret"))
                })
                .map(|(line, _)| *line)
                .collect();
            if whole.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "lines that do not name their worker masked: {whole:#?}"
                ))
            }
        });
    }

    #[test]
    #[traced_test]
    fn classic_overloaded_sticky_pin_respills_through_the_stale_path() {
        let (reg, policy, fleet) = delegating_registry_with_two_workers();
        let available = |fleet: &[Arc<dyn Worker>]| -> Vec<Arc<dyn Worker>> {
            fleet.iter().filter(|w| w.is_available()).cloned().collect()
        };
        let info = SelectWorkerInfo {
            rid_key: Some("convOverload"),
            ..Default::default()
        };

        let workers = available(&fleet);
        let pinned_url = {
            let idx = reg.select_worker(&policy, &workers, &info).unwrap();
            assert_eq!(
                reg.select_worker(&policy, &workers, &info),
                Some(idx),
                "the pin holds while the worker is eligible"
            );
            workers[idx].url().to_string()
        };

        fleet
            .iter()
            .find(|w| w.url() == pinned_url)
            .unwrap()
            .set_overloaded(true);
        let workers = available(&fleet);
        assert_eq!(workers.len(), 1, "the veto removes the pinned worker");
        let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_ne!(
            workers[respilled].url(),
            pinned_url,
            "an overloaded pin must be abandoned"
        );
        assert!(logs_contain("occupied_miss"));

        fleet
            .iter()
            .find(|w| w.url() == pinned_url)
            .unwrap()
            .set_overloaded(false);
        let workers = available(&fleet);
        assert!(reg.select_worker(&policy, &workers, &info).is_some());
    }

    #[test]
    #[traced_test]
    fn classic_all_overloaded_leaves_sticky_selection_empty() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        for w in &workers {
            w.set_overloaded(true);
        }
        let info = SelectWorkerInfo {
            rid_key: Some("convShed"),
            ..Default::default()
        };

        assert_eq!(reg.select_worker(&policy, &workers, &info), None);
        assert!(logs_contain("no_healthy_workers"));
    }

    #[test]
    fn classic_cap_respill_reassigns_and_pin_follows_strict_improvement() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let info = SelectWorkerInfo {
            rid_key: Some("convA"),
            ..Default::default()
        };

        let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(pinned));

        // At the cap (2 of this key in flight on its pin) the key reassigns to the idle worker and
        // the pin follows it.
        let guards = [
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convA")),
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convA")),
        ];
        let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_ne!(respilled, pinned);
        drop(guards);
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(respilled));
    }

    #[test]
    fn classic_cap_respill_keeps_pin_when_no_strictly_better_pick() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let info = SelectWorkerInfo {
            rid_key: Some("convB"),
            ..Default::default()
        };

        let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
        let mut guards = Vec::new();
        for w in &workers {
            guards.push(WorkerLoadGuard::with_key(w.clone(), Some("convB")));
            guards.push(WorkerLoadGuard::with_key(w.clone(), Some("convB")));
        }
        for _ in 0..4 {
            reg.select_worker(&policy, &workers, &info).unwrap();
        }
        drop(guards);
        assert_eq!(
            reg.select_worker(&policy, &workers, &info),
            Some(pinned),
            "pin must not move to an equally saturated worker"
        );
    }

    #[test]
    fn classic_cap_respill_under_legacy_assignment() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::MinLoad),
        );
        let policy = reg.get_default_policy();
        let workers = vec![
            worker_of("http://w1", WorkerType::Regular),
            worker_of("http://w2", WorkerType::Regular),
        ];
        let info = SelectWorkerInfo {
            rid_key: Some("convC"),
            ..Default::default()
        };

        let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
        let guards = [
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convC")),
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convC")),
        ];
        let respilled = reg.select_worker(&policy, &workers, &info).unwrap();
        assert_ne!(respilled, pinned);
        drop(guards);
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(respilled));
    }

    #[test]
    fn classic_busy_worker_does_not_respill_idle_key() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let info = SelectWorkerInfo {
            rid_key: Some("convD"),
            ..Default::default()
        };

        let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
        let _unrelated = [
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convZ")),
            WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convZ")),
            WorkerLoadGuard::with_key(workers[pinned].clone(), None),
            WorkerLoadGuard::with_key(workers[pinned].clone(), None),
        ];
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(pinned));
        assert!(logs.contain("occupied_hit"));
        assert!(!logs.contain("cap_respill"));
    }

    #[test]
    #[traced_test]
    fn classic_two_inflight_same_key_respill_the_third() {
        let (reg, policy, workers) = delegating_registry_with_two_workers();
        let info = SelectWorkerInfo {
            rid_key: Some("convE"),
            ..Default::default()
        };

        let pinned = reg.select_worker(&policy, &workers, &info).unwrap();
        let _g1 = WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convE"));
        let _g2 = WorkerLoadGuard::with_key(workers[pinned].clone(), Some("convE"));
        assert_ne!(reg.select_worker(&policy, &workers, &info), Some(pinned));
        assert!(logs_contain("cap_respill"));
    }

    #[test]
    #[traced_test]
    fn classic_cap_lifts_when_key_inflight_drains() {
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::Delegate),
        );
        let policy = reg.get_default_policy();
        // Single worker: the respill has nowhere to go, so the branch flips
        // purely on the key's in-flight count.
        let workers = vec![worker_of("http://w1", WorkerType::Regular)];
        let info = SelectWorkerInfo {
            rid_key: Some("convF"),
            ..Default::default()
        };

        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
        let guards = [
            WorkerLoadGuard::with_key(workers[0].clone(), Some("convF")),
            WorkerLoadGuard::with_key(workers[0].clone(), Some("convF")),
        ];
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
        assert!(logs_contain("cap_respill"));
        drop(guards);
        assert_eq!(reg.select_worker(&policy, &workers, &info), Some(0));
        assert!(logs_contain("occupied_hit"));
    }

    #[test]
    fn classic_policy_registry_basic() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        let policy1 = registry.on_worker_added("llama-3", Some("cache_aware"));
        assert_eq!(policy1.name(), "cache_aware");

        let policy2 = registry.on_worker_added("llama-3", Some("round_robin"));
        assert_eq!(policy2.name(), "cache_aware"); // Ignores hint, uses existing

        let policy3 = registry.on_worker_added("gpt-4", Some("random"));
        assert_eq!(policy3.name(), "random");

        let mappings = registry.get_all_mappings();
        assert_eq!(mappings.get("llama-3").unwrap(), "cache_aware");
        assert_eq!(mappings.get("gpt-4").unwrap(), "random");
    }

    #[test]
    fn classic_policy_registry_cleanup() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        registry.on_worker_added("llama-3", Some("cache_aware"));
        registry.on_worker_added("llama-3", None);
        registry.on_worker_added("llama-3", None);
        assert!(registry.get_policy("llama-3").is_some());

        registry.on_model_unserved("llama-3");
        assert!(registry.get_policy("llama-3").is_none());
        let policy = registry.on_worker_added("llama-3", Some("round_robin"));
        assert_eq!(policy.name(), "round_robin");
    }

    #[test]
    fn classic_a_policy_shared_between_slots_is_visited_once() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        for model in ["m1", "m2", "m3"] {
            registry.on_worker_added(model, None);
        }
        registry.on_worker_added("hinted", Some("least_load"));
        let mut visits: Vec<*const ()> = Vec::new();
        registry.each_policy(|policy| visits.push(Arc::as_ptr(policy) as *const ()));
        assert_eq!(
            visits.len(),
            2,
            "the shared default once, the hinted policy once"
        );
        let default = Arc::as_ptr(&registry.default_policy) as *const ();
        assert_eq!(visits.iter().filter(|p| **p == default).count(), 1);
    }

    #[test]
    fn classic_loads_are_wanted_for_a_policy_that_reads_them_or_a_dp_rank_policy() {
        let plain = PolicyRegistry::new(PolicyConfig::RoundRobin);
        assert!(!LoadConsumer::needs_loads(&plain));

        let reading = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        assert!(LoadConsumer::needs_loads(&reading));

        let ranked = PolicyRegistry::new(PolicyConfig::RoundRobin);
        ranked.set_dp_rank_policy(Arc::new(crate::policies::MinimumTokensPolicy::new(None)));
        assert!(!ranked.needs_backend_loads());
        assert!(LoadConsumer::needs_loads(&ranked));
    }

    #[test]
    fn classic_passthrough_is_not_load_aware() {
        let registry = PolicyRegistry::new(PolicyConfig::Passthrough);
        registry.on_worker_added("m", Some("passthrough"));
        assert!(!registry.needs_backend_loads());
    }

    #[test]
    fn classic_the_load_feed_reaches_every_policy_that_scores_on_it() {
        fn report(queued_tokens: i32) -> WorkerLoadResponse {
            WorkerLoadResponse {
                loads: vec![SchedulerLoadSnapshot {
                    num_waiting_uncached_tokens: queued_tokens,
                    gen_throughput: 100.0,
                    ..Default::default()
                }],
                ..Default::default()
            }
        }

        let registry = PolicyRegistry::new(PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        });
        let (_tx, rx) = watch::channel(LoadSnapshot::from_loads_for_test(vec![
            ("http://a:8000".to_string(), report(100_000)),
            ("http://b:8000".to_string(), report(0)),
        ]));
        registry.set_load_receiver(Some(rx));
        let later = registry.on_worker_added("m", Some("least_load"));

        let workers = vec![
            worker_of("http://a:8000", WorkerType::Regular),
            worker_of("http://b:8000", WorkerType::Regular),
        ];
        for policy in [registry.get_default_policy(), later] {
            for _ in 0..20 {
                assert_eq!(
                    policy.select_worker(&workers, &SelectWorkerInfo::default()),
                    Some(1),
                    "{} did not route on the feed",
                    policy.name()
                );
            }
        }
    }

    #[test]
    fn classic_cache_aware_is_always_load_aware_for_expected_wait() {
        fn cache_aware(
            overlap_decay: f32,
            balance_token_usage_threshold: f32,
            overload_token_usage_threshold: f32,
        ) -> PolicyConfig {
            PolicyConfig::CacheAware {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 0,
                max_tree_size: 4096,
                block_size: 16,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                overlap_decay,
                selection_temperature: 0.0,
                cache_index: Default::default(),
                cache_ttl_secs: None,
                cache_boundaries: Vec::new(),
                selection_policy: None,
                selection_accounting_ttl_ms: 0,
                balance_prefix_margin_tokens: 0,
                balance_uncached_credit: false,
            }
        }

        let plain = PolicyRegistry::new(cache_aware(0.0, 1.0, 1.0));
        assert!(plain.needs_backend_loads());

        for pressured in [
            cache_aware(1.0, 1.0, 1.0),
            cache_aware(0.0, 0.5, 1.0),
            cache_aware(0.0, 1.0, 0.9),
        ] {
            let registry = PolicyRegistry::new(pressured);
            assert!(registry.needs_backend_loads());
        }
    }

    #[test]
    fn classic_default_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);

        let policy = registry.on_worker_added("unknown-model", None);
        assert_eq!(policy.name(), "round_robin");

        let default = registry.get_default_policy();
        assert_eq!(default.name(), "round_robin");
    }

    #[test]
    fn classic_hinted_policy_inherits_operator_cache_aware_config() {
        let registry = PolicyRegistry::new(PolicyConfig::CacheAware {
            cache_threshold: 0.9,
            balance_abs_threshold: 64,
            balance_rel_threshold: 2.5,
            eviction_interval_secs: 0,
            max_tree_size: 4096,
            block_size: 32,
            balance_token_usage_threshold: 0.5,
            overload_token_usage_threshold: 0.8,
            overlap_decay: 0.0,
            selection_temperature: 0.0,
            cache_index: Default::default(),
            cache_ttl_secs: None,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
        });

        let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
        assert!(!Arc::ptr_eq(&policy, &registry.get_default_policy()));

        let config = as_cache_aware(policy.as_ref()).unwrap().config_for_test();
        assert_eq!(config.cache_threshold, 0.9);
        assert_eq!(config.balance_abs_threshold, 64);
        assert_eq!(config.balance_rel_threshold, 2.5);
        assert_eq!(config.eviction_interval_secs, 0);
        assert_eq!(config.max_tree_size, 4096);
        assert_eq!(config.block_size, 32);
        assert_eq!(config.balance_token_usage_threshold, 0.5);
        assert_eq!(config.overload_token_usage_threshold, 0.8);

        let alias = registry.on_worker_added("llama-4", Some("CacheAware"));
        let alias_config = as_cache_aware(alias.as_ref()).unwrap().config_for_test();
        assert_eq!(alias_config.max_tree_size, 4096);
    }

    #[test]
    fn classic_hinted_policy_inherits_operator_least_load_config() {
        let registry = PolicyRegistry::new(PolicyConfig::LeastLoad {
            kv_pressure_weight: 0.4,
            mean_prefill_tokens: 2048,
            default_throughput: 555.0,
        });

        let policy = registry.on_worker_added("llama-3", Some("least_load"));
        assert!(!Arc::ptr_eq(&policy, &registry.get_default_policy()));
        let least_load = policy.as_any().downcast_ref::<LeastLoadPolicy>().unwrap();
        assert_eq!(least_load.params_for_test(), (0.4, 2048, 555.0));
    }

    #[test]
    fn classic_hinted_policy_publication_races_integration_setter() {
        use std::sync::Barrier;

        use crate::kv_events::event_monitor::KvEventMonitor;

        const ADDERS: usize = 4;

        let registry = Arc::new(PolicyRegistry::new(PolicyConfig::cache_aware(
            0.5, 32, 1.5, 0, 128,
        )));

        for round in 0..64 {
            let monitor = Arc::new(KvEventMonitor::new());
            let barrier = Arc::new(Barrier::new(ADDERS + 1));
            let handles: Vec<_> = (0..ADDERS)
                .map(|k| {
                    let registry = Arc::clone(&registry);
                    let barrier = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        barrier.wait();
                        registry
                            .on_worker_added(&format!("model-{round}-{k}"), Some("cache_aware"));
                    })
                })
                .collect();
            barrier.wait();
            registry.set_kv_event_monitor(Some(monitor));
            for handle in handles {
                handle.join().unwrap();
            }
            for entry in registry.model_policies.iter() {
                let cache_aware = as_cache_aware(entry.value().as_ref()).unwrap();
                assert!(
                    cache_aware.kv_event_monitor_is_set_for_test(),
                    "policy for {} missed the concurrently-set monitor",
                    entry.key()
                );
            }
            registry.set_kv_event_monitor(None);
            registry.clear();
        }
    }

    #[test]
    fn classic_the_registry_builds_a_pairs_sides_from_their_settings() {
        use crate::policies::RoundRobinPolicy;

        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        classic.set_side_policy(Side::Prefill, &PolicyConfig::RoundRobin);
        classic.set_side_policy(Side::Decode, &PolicyConfig::Random);
        assert!(classic
            .get_prefill_policy()
            .as_any()
            .is::<RoundRobinPolicy>());
        assert_eq!(classic.get_decode_policy().name(), "random");
    }

    #[tokio::test]
    async fn classic_pd_role_policies_receive_the_shared_state_set_before_them() {
        use std::collections::BTreeMap;

        use smg_mesh::MeshKV;

        use crate::{mesh::MeshAdapters, routers::common::snapshot::WorkerRegistry};

        let registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        registry.set_kv_event_monitor(Some(Arc::new(KvEventMonitor::new())));
        let (_load_tx, load_rx) = watch::channel(LoadSnapshot::from_loads_for_test(Vec::new()));
        registry.set_load_receiver(Some(load_rx));
        let mesh = MeshKV::new("node-a".into());
        let _adapters = MeshAdapters::start(
            &mesh,
            "node-a".into(),
            Arc::new(WorkerRegistry::new()),
            Arc::new(RwLock::new(BTreeMap::new())),
            Arc::clone(&registry),
        );

        let prefill = cache_aware_policy();
        let decode = cache_aware_policy();
        let encode = cache_aware_policy();
        registry.set_prefill_policy(Arc::clone(&prefill));
        registry.set_decode_policy(Arc::clone(&decode));
        registry.set_encode_policy(Arc::clone(&encode));

        for (role, policy) in [("prefill", prefill), ("decode", decode), ("encode", encode)] {
            let cache_aware = as_cache_aware(policy.as_ref()).unwrap();
            assert!(
                cache_aware.kv_event_monitor_is_set_for_test(),
                "{role} policy missed the KV event monitor"
            );
            assert!(
                cache_aware.has_load_receiver_for_test(),
                "{role} policy missed the load feed"
            );
            assert!(
                cache_aware.mesh_attached_for_test(),
                "{role} policy missed the mesh tree bridge"
            );
        }
    }

    #[test]
    fn classic_hinted_policy_without_operator_config_uses_type_defaults() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
        let config = as_cache_aware(policy.as_ref()).unwrap().config_for_test();
        let defaults = CacheAwareConfig::default();
        assert_eq!(config.cache_threshold, defaults.cache_threshold);
        assert_eq!(config.max_tree_size, defaults.max_tree_size);
        assert_eq!(
            config.eviction_interval_secs,
            defaults.eviction_interval_secs
        );
    }

    #[test]
    fn classic_pd_cache_aware_policy_initialization() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_prefill_policy(cache_aware_policy());
        registry.set_decode_policy(cache_aware_policy());

        let prefill_workers = vec![
            worker_of("http://prefill-1:8000", WorkerType::Prefill),
            worker_of("http://prefill-2:8000", WorkerType::Prefill),
        ];
        let decode_workers = vec![
            worker_of("http://decode-1:8000", WorkerType::Decode),
            worker_of("http://decode-2:8000", WorkerType::Decode),
        ];

        registry.init_pd_cache_aware_policies(&prefill_workers, &decode_workers);

        let prefill_policy = registry.get_prefill_policy();
        let decode_policy = registry.get_decode_policy();
        let info = SelectWorkerInfo {
            request_text: Some("shared prefix request"),
            ..Default::default()
        };

        let prefill_first = prefill_policy.select_worker(&prefill_workers, &info);
        let prefill_second = prefill_policy.select_worker(&prefill_workers, &info);
        assert!(prefill_first.is_some());
        assert_eq!(prefill_first, prefill_second);

        let decode_first = decode_policy.select_worker(&decode_workers, &info);
        let decode_second = decode_policy.select_worker(&decode_workers, &info);
        assert!(decode_first.is_some());
        assert_eq!(decode_first, decode_second);

        registry.remove_worker_from_pd_cache_aware("http://prefill-1:8000");
        registry.remove_worker_from_pd_cache_aware("http://decode-1:8000");
    }

    fn tree_of(policy: &Arc<dyn LoadBalancingPolicy>, model: &str) -> Vec<String> {
        as_cache_aware(policy.as_ref())
            .expect("a cache-aware policy")
            .tree_tenants_for_test(model)
    }

    fn cache_aware_model() -> (
        PolicyRegistry,
        Arc<dyn LoadBalancingPolicy>,
        Vec<Arc<dyn Worker>>,
    ) {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let policy = registry.on_worker_added("llama-3", Some("cache_aware"));
        let workers = vec![
            ready_worker("http://w1:8000", "llama-3"),
            ready_worker("http://w2:8000", "llama-3"),
        ];
        assert!(
            tree_of(&policy, "llama-3").is_empty(),
            "a fresh tree is empty"
        );
        registry.init_cache_aware_policy("llama-3", &workers);
        (registry, policy, workers)
    }

    #[test]
    fn classic_init_cache_aware_policy_fills_the_models_tree() {
        let (_registry, policy, _workers) = cache_aware_model();
        assert_eq!(
            tree_of(&policy, "llama-3"),
            ["http://w1:8000", "http://w2:8000"]
        );
    }

    #[test]
    fn classic_remove_worker_from_cache_aware_drops_the_worker_from_the_tree() {
        let (registry, policy, _workers) = cache_aware_model();
        registry.remove_worker_from_cache_aware("llama-3", "http://w1:8000");
        assert_eq!(tree_of(&policy, "llama-3"), ["http://w2:8000"]);
    }

    #[test]
    fn classic_remove_workers_from_cache_aware_empties_the_models_tree() {
        let (registry, policy, workers) = cache_aware_model();
        let urls: HashSet<String> = workers.iter().map(|w| w.url().to_string()).collect();
        registry.remove_workers_from_cache_aware("llama-3", &urls);
        assert!(tree_of(&policy, "llama-3").is_empty());
    }

    #[test]
    fn classic_clear_cache_for_workers_prunes_flushed_workers_across_models_and_pd() {
        let registry = PolicyRegistry::new(cache_aware_config());
        let default_policy = registry.get_default_policy();
        let model_policy = registry.on_worker_added("model-b", Some("cache_aware"));
        let prefill_policy = cache_aware_policy();
        let decode_policy = cache_aware_policy();
        let encode_policy = cache_aware_policy();
        registry.set_prefill_policy(Arc::clone(&prefill_policy));
        registry.set_decode_policy(Arc::clone(&decode_policy));
        registry.set_encode_policy(Arc::clone(&encode_policy));

        let workers = vec![
            worker_of("http://w1:8000", WorkerType::Regular),
            worker_of("http://w2:8000", WorkerType::Regular),
        ];
        for policy in [
            &default_policy,
            &model_policy,
            &prefill_policy,
            &decode_policy,
            &encode_policy,
        ] {
            as_cache_aware(policy.as_ref())
                .unwrap()
                .init_workers(&workers);
        }

        registry.clear_cache_for_workers(&["http://w1:8000".to_string()]);

        let model_id = workers[0].model_id();
        for policy in [
            &default_policy,
            &model_policy,
            &prefill_policy,
            &decode_policy,
            &encode_policy,
        ] {
            assert_eq!(tree_of(policy, model_id), ["http://w2:8000"]);
        }
    }

    #[test]
    fn a_flush_under_the_engine_asks_no_classic_policy() {
        let engine = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine.clear_cache_for_workers(&["http://w1:8000".to_string()]);
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn a_worker_that_left_is_taken_out_of_the_lent_trees() {
        let config = RouterConfig {
            policy: cache_aware_config(),
            ..RouterConfig::default()
        };
        let document = config.policy_document().expect("the settings' document");
        let registry =
            PolicyRegistry::for_engine(config.policy.clone(), RoutingKeyOverrideConfig::default());
        let workers = WorkerRegistry::new();
        for url in ["http://w1:8000", "http://w2:8000"] {
            workers.register(ready_worker(url, "llama-3"));
        }
        assert!(registry.lent_trees().is_none());
        let trees = registry.lend_trees(&document, 8, &workers);
        assert!(Arc::ptr_eq(
            &trees,
            &registry.lend_trees(&document, 8, &workers)
        ));
        let tokens: Vec<u32> = (0..64).collect();
        let tree = trees.token_tree("llama-3");
        assert_eq!(tree.page_size(), 8, "the block size the start handed");
        tree.insert_tokens(&tokens, "http://w1:8000");
        tree.insert_tokens(&tokens, "http://w2:8000");

        workers
            .remove_by_url("http://w1:8000")
            .expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while tree.get_tenant_token_counts().len() > 1 {
            assert!(Instant::now() < bound, "the trees' task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let kept: Vec<String> = tree.get_tenant_token_counts().into_keys().collect();
        assert_eq!(kept, ["http://w2:8000"]);
        let left = HashSet::from(["http://w1:8000".to_owned()]);
        registry.remove_workers_from_cache_aware("llama-3", &left);
        assert_eq!(registry.classic_made_or_asked(), 0);
    }

    #[test]
    fn classic_init_pd_cache_aware_policies_fills_both_role_trees() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_prefill_policy(cache_aware_policy());
        registry.set_decode_policy(cache_aware_policy());
        let prefill = vec![worker_of("http://prefill-1:8000", WorkerType::Prefill)];
        let decode = vec![worker_of("http://decode-1:8000", WorkerType::Decode)];
        registry.init_pd_cache_aware_policies(&prefill, &decode);
        assert_eq!(
            tree_of(&registry.get_prefill_policy(), prefill[0].model_id()),
            ["http://prefill-1:8000"]
        );
        assert_eq!(
            tree_of(&registry.get_decode_policy(), decode[0].model_id()),
            ["http://decode-1:8000"]
        );
    }

    #[derive(Debug, Default)]
    struct CompletionRecorder {
        completed: std::sync::Mutex<Vec<String>>,
        reconciled: std::sync::Mutex<Vec<(String, usize)>>,
    }

    impl LoadBalancingPolicy for CompletionRecorder {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &SelectWorkerInfo,
        ) -> Option<usize> {
            (!workers.is_empty()).then_some(0)
        }

        fn on_request_complete(&self, worker_url: &str) {
            self.completed.lock().unwrap().push(worker_url.to_string());
        }

        fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
            self.reconciled
                .lock()
                .unwrap()
                .push((worker_url.to_string(), in_flight));
        }

        fn name(&self) -> &'static str {
            "completion_recorder"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn classic_completion_sink_reports_to_the_policy_that_owns_the_worker_type() {
        use smg_worker::identity::basic::WorkerLoadGuard;

        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
        let prefill_policy = Arc::new(CompletionRecorder::default());
        let decode_policy = Arc::new(CompletionRecorder::default());
        registry.set_prefill_policy(Arc::clone(&prefill_policy) as Arc<dyn LoadBalancingPolicy>);
        registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
        let sink = registry.completion_sink();

        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:9000")
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:9000")
                .worker_type(WorkerType::Decode)
                .build(),
        );
        let regular: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://regular:9000")
                .worker_type(WorkerType::Regular)
                .build(),
        );
        for worker in [&prefill, &decode, &regular] {
            worker.set_completion_sink(Some(Arc::clone(&sink)));
        }

        drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
        drop(WorkerLoadGuard::with_key(Arc::clone(&decode), None));
        drop(WorkerLoadGuard::with_key(Arc::clone(&regular), None));

        assert_eq!(
            prefill_policy.completed.lock().unwrap().as_slice(),
            ["grpc://prefill:9000"]
        );
        assert_eq!(
            decode_policy.completed.lock().unwrap().as_slice(),
            ["grpc://decode:9000"]
        );

        drop(registry);
        drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
        assert_eq!(prefill_policy.completed.lock().unwrap().len(), 1);
    }

    /// A [`CompletionRecorder`] that says it hears no request's end.
    #[derive(Debug, Default)]
    struct SaysNo(CompletionRecorder);

    impl LoadBalancingPolicy for SaysNo {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            info: &SelectWorkerInfo,
        ) -> Option<usize> {
            self.0.select_worker(workers, info)
        }

        fn on_request_complete(&self, worker_url: &str) {
            self.0.on_request_complete(worker_url);
        }

        fn hears_request_complete(&self) -> bool {
            false
        }

        fn name(&self) -> &'static str {
            "says_no"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn classic_completion_sink_reports_to_no_policy_until_one_that_hears_enters() {
        use smg_worker::identity::basic::WorkerLoadGuard;

        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
        let prefill_policy = Arc::new(SaysNo::default());
        registry.set_prefill_policy(Arc::clone(&prefill_policy) as Arc<dyn LoadBalancingPolicy>);
        let sink = registry.completion_sink();
        let worker_of = |url: &str, worker_type| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(worker_type)
                    .build(),
            );
            worker.set_completion_sink(Some(Arc::clone(&sink)));
            worker
        };
        let prefill = worker_of("grpc://prefill:9000", WorkerType::Prefill);
        let decode = worker_of("grpc://decode:9000", WorkerType::Decode);

        drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
        assert!(
            prefill_policy.0.completed.lock().unwrap().is_empty(),
            "no policy of the registry hears"
        );

        let decode_policy = Arc::new(CompletionRecorder::default());
        registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
        drop(WorkerLoadGuard::with_key(Arc::clone(&decode), None));
        drop(WorkerLoadGuard::with_key(Arc::clone(&prefill), None));
        assert_eq!(
            decode_policy.completed.lock().unwrap().as_slice(),
            ["grpc://decode:9000"]
        );
        assert_eq!(
            prefill_policy.0.completed.lock().unwrap().as_slice(),
            ["grpc://prefill:9000"]
        );
    }

    /// Of the stock policies cache_aware alone hears a request's end, and
    /// only while it books dispatches (`selection_accounting_ttl_ms` above
    /// 0). A policy that hears is noted on every road it enters the registry
    /// by: as the default, for a model's hint and on each side.
    #[test]
    fn classic_a_policy_that_hears_is_noted_on_every_road_it_enters_by() {
        let heard = |registry: &PolicyRegistry| registry.completion_heard.load(Ordering::Acquire);
        let quiet = || PolicyRegistry::new(PolicyConfig::Random);

        for name in [
            "random",
            "round_robin",
            "passthrough",
            "power_of_two",
            "least_load",
            "bucket",
            "manual",
            "consistent_hashing",
            "prefix_hash",
            "cache_aware",
        ] {
            let registry = quiet();
            let policy = registry.on_worker_added("model", Some(name));
            assert_eq!(policy.name(), name);
            assert!(!heard(&registry), "{name}");
        }

        // A cache_aware that books nothing, the default, is the tenth that
        // does not hear.
        assert!(!heard(&PolicyRegistry::new(cache_aware_config())));

        let booking = || {
            let mut config = cache_aware_config();
            if let PolicyConfig::CacheAware {
                selection_accounting_ttl_ms,
                ..
            } = &mut config
            {
                *selection_accounting_ttl_ms = 500;
            }
            PolicyRegistry::new(config)
        };
        assert!(heard(&booking()));

        // The default policy set the word already: it is cleared to show the hint's road alone.
        let by_hint = booking();
        by_hint.completion_heard.store(false, Ordering::Release);
        assert_eq!(
            by_hint.on_worker_added("model", Some("cache_aware")).name(),
            "cache_aware"
        );
        assert!(heard(&by_hint));

        for set in [
            PolicyRegistry::set_prefill_policy,
            PolicyRegistry::set_decode_policy,
            PolicyRegistry::set_encode_policy,
        ] {
            let registry = quiet();
            set(&registry, Arc::new(CompletionRecorder::default()));
            assert!(heard(&registry));
        }
    }

    #[test]
    fn classic_reconcile_in_flight_reaches_the_policy_that_owns_the_worker_type() {
        use smg_worker::identity::basic::WorkerLoadGuard;

        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        let registry = Arc::new(PolicyRegistry::new(PolicyConfig::Random));
        let decode_policy = Arc::new(CompletionRecorder::default());
        registry.set_decode_policy(Arc::clone(&decode_policy) as Arc<dyn LoadBalancingPolicy>);
        let decode: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:9000")
                .worker_type(WorkerType::Decode)
                .build(),
        );

        let held = [
            WorkerLoadGuard::with_key(Arc::clone(&decode), None),
            WorkerLoadGuard::with_key(Arc::clone(&decode), None),
        ];
        registry.reconcile_in_flight(decode.as_ref());
        drop(held);
        let consumer: &dyn LoadConsumer = registry.as_ref();
        consumer.reconcile_in_flight(decode.as_ref());
        assert_eq!(
            decode_policy.reconciled.lock().unwrap().as_slice(),
            [
                ("grpc://decode:9000".to_string(), 2),
                ("grpc://decode:9000".to_string(), 0)
            ]
        );
    }

    #[derive(Debug, Default)]
    struct RemovalRecorder {
        removed: std::sync::Mutex<Vec<String>>,
    }

    impl LoadBalancingPolicy for RemovalRecorder {
        fn select_worker(
            &self,
            workers: &[Arc<dyn Worker>],
            _info: &SelectWorkerInfo,
        ) -> Option<usize> {
            (!workers.is_empty()).then_some(0)
        }

        fn remove_worker(&self, url: &str) {
            self.removed.lock().unwrap().push(url.to_string());
        }

        fn name(&self) -> &'static str {
            "removal_recorder"
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn classic_worker_removal_reaches_every_policy_once() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let shared = Arc::new(RemovalRecorder::default());
        registry.set_prefill_policy(Arc::clone(&shared) as Arc<dyn LoadBalancingPolicy>);
        registry.set_decode_policy(Arc::clone(&shared) as Arc<dyn LoadBalancingPolicy>);
        let per_model = Arc::new(RemovalRecorder::default());
        registry.model_policies.insert(
            "m1".to_string(),
            Arc::clone(&per_model) as Arc<dyn LoadBalancingPolicy>,
        );

        registry.remove_worker_from_policies("http://w2:8000");

        assert_eq!(
            shared.removed.lock().unwrap().as_slice(),
            ["http://w2:8000"]
        );
        assert_eq!(
            per_model.removed.lock().unwrap().as_slice(),
            ["http://w2:8000"]
        );
    }

    #[test]
    fn classic_init_pd_bucket_policies_reaches_the_bucket_policy() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_prefill_policy(Arc::new(BucketPolicy::with_config(BucketConfig {
            balance_abs_threshold: usize::MAX,
            bucket_adjust_interval_secs: 3600,
            ..Default::default()
        })));
        let prefill = vec![
            worker_of("http://prefill-1:8000", WorkerType::Prefill),
            worker_of("http://prefill-2:8000", WorkerType::Prefill),
            worker_of("http://prefill-3:8000", WorkerType::Prefill),
        ];

        registry.init_pd_bucket_policies(&prefill);

        assert!(logs.contain("Initializing prefill bucket policy with 3 workers"));
        let text = "a".repeat(10_000);
        let info = SelectWorkerInfo {
            request_text: Some(&text),
            ..Default::default()
        };
        let selected = registry
            .get_prefill_policy()
            .select_worker(&prefill, &info)
            .unwrap_or_else(|| panic!("a request of 10000 chars selects no prefill worker"));
        assert_eq!(
            prefill[selected].url(),
            "http://prefill-3:8000",
            "the largest size falls in the last range of the even split"
        );
        assert!(!logs.contain("No bucket found for model"));
    }

    #[test]
    fn classic_pd_lists_read_names_the_sides_the_init_calls_hand_their_workers() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        const KINDS: [&str; 10] = [
            "random",
            "round_robin",
            "passthrough",
            "power_of_two",
            "least_load",
            "cache_aware",
            "bucket",
            "manual",
            "consistent_hashing",
            "prefix_hash",
        ];
        for (at, kind) in KINDS.into_iter().enumerate() {
            let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
            for set in [
                PolicyRegistry::set_prefill_policy,
                PolicyRegistry::set_decode_policy,
            ] {
                let policy = PolicyFactory::create_by_name(kind)
                    .unwrap_or_else(|| panic!("the factory builds no {kind} policy"));
                set(&registry, policy);
            }
            // A list length of the kind's own tells its debug lines from the
            // lines of the kinds before it.
            let count = at + 2;
            let side = |role: &str, worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
                (0..count)
                    .map(|i| worker_of(&format!("http://{role}-{i}:8000"), worker_type))
                    .collect()
            };
            let prefill = side("prefill", WorkerType::Prefill);
            let decode = side("decode", WorkerType::Decode);

            registry.init_pd_cache_aware_policies(&prefill, &decode);
            registry.init_pd_bucket_policies(&prefill);

            let read = registry.pd_lists_read();
            logs.assert(|lines: &[&str]| {
                let handed = |role: &str| {
                    let start = format!("Initializing {role} ");
                    let end = format!("policy with {count} workers");
                    lines
                        .iter()
                        .any(|line| line.contains(&start) && line.contains(&end))
                };
                let handed = (handed("prefill"), handed("decode"));
                if handed == read {
                    Ok(())
                } else {
                    Err(format!(
                        "{kind}: the init calls hand the sides {handed:?} and pd_lists_read says {read:?}"
                    ))
                }
            });
        }
    }

    #[test]
    fn classic_removing_a_prefill_worker_reaches_the_bucket_policy() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        registry.set_prefill_policy(Arc::new(BucketPolicy::with_config(BucketConfig {
            balance_abs_threshold: usize::MAX,
            bucket_adjust_interval_secs: 3600,
            ..Default::default()
        })));
        let prefill = vec![
            worker_of("http://prefill-1:8000", WorkerType::Prefill),
            worker_of("http://prefill-2:8000", WorkerType::Prefill),
            worker_of("http://prefill-3:8000", WorkerType::Prefill),
        ];
        registry.init_pd_bucket_policies(&prefill);

        registry.remove_worker_from_policies("http://prefill-2:8000");

        let remaining = [Arc::clone(&prefill[0]), Arc::clone(&prefill[2])];
        let policy = registry.get_prefill_policy();
        for size in [0, 1364, 1365, 2000, 2729, 2730, 10_000] {
            let text = "a".repeat(size);
            let info = SelectWorkerInfo {
                request_text: Some(&text),
                ..Default::default()
            };
            let selected = policy
                .select_worker(&remaining, &info)
                .unwrap_or_else(|| panic!("a request of {size} chars selects no prefill worker"));
            assert_ne!(
                remaining[selected].url(),
                "http://prefill-2:8000",
                "size {size}"
            );
        }
    }

    #[test]
    fn classic_the_replayed_keyed_requests_pick_the_recorded_sequence() {
        const RECORDED: [usize; 48] = [
            0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 1, 3, 4, 3, 6, 7, 0, 1, 4, 3, 4,
            6, 6, 7, 0, 1, 1, 3, 4, 3, 6, 7, 0, 1, 4, 3, 4, 6, 6, 7,
        ];
        let reg = PolicyRegistry::with_override(
            PolicyConfig::RoundRobin,
            rid_override(ManualAssignmentMode::Delegate),
        );
        let policy = reg.get_default_policy();
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| worker_of(&format!("http://w{i}"), WorkerType::Regular))
            .collect();
        let keys: Vec<String> = (0..16).map(|i| format!("conv{i}_t{}", i % 3)).collect();
        let mut picks = Vec::with_capacity(RECORDED.len());
        for round in 0..3 {
            for vetoed in [2, 5] {
                workers[vetoed].set_overloaded(round == 1);
            }
            for key in &keys {
                let info = SelectWorkerInfo {
                    rid_key: Some(key),
                    ..Default::default()
                };
                picks.push(
                    reg.select_worker(&policy, &workers, &info)
                        .expect("six workers stay eligible"),
                );
            }
        }
        assert_eq!(
            picks, RECORDED,
            "the replay picked {picks:?}; the recorded sequence is the decision"
        );
    }

    fn preset_engine_on(reg: &PolicyRegistry, preset: &str) {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::routers::common::placement::tests::engine_on;

        let document = PolicySpec::preset(preset).expect("a stock preset");
        engine_on(
            reg,
            AppliedSpec::validate(&document).expect("a valid document"),
        );
    }

    #[test]
    fn an_engines_document_answers_the_text_questions() {
        type Made = fn(PolicyConfig, RoutingKeyOverrideConfig) -> PolicyRegistry;
        let kinds: [(Made, bool); 2] = [
            (PolicyRegistry::for_engine, false),
            (PolicyRegistry::with_override, true),
        ];
        let keyed = headers_with_routing_key("session-A");
        let hinted = headers_with_tokens("1,2,3");
        for (preset, reads) in [
            ("round_robin", false),
            ("consistent_hashing", false),
            ("cache_aware", true),
            ("prefix_hash", true),
            ("bucket", true),
        ] {
            for (made, classic) in kinds {
                let settings = if reads {
                    PolicyConfig::RoundRobin
                } else {
                    cache_aware_config()
                };
                let reg = made(settings, enabled_override());
                let before = classic && !reads;
                assert_eq!(reg.any_policy_needs_request_text(None), before, "{preset}");
                preset_engine_on(&reg, preset);
                let answers = |reg: &PolicyRegistry| {
                    [
                        reg.any_policy_needs_request_text(None),
                        reg.any_policy_needs_request_text(Some(&keyed)),
                        reg.any_policy_needs_request_text(Some(&hinted)),
                        reg.any_policy_needs_request_text_with_tokens(None),
                        reg.any_policy_needs_request_text_with_tokens(Some(&keyed)),
                    ]
                };
                let documents = [reads, reads, false, false, false];
                assert_eq!(answers(&reg), documents, "{preset}");
                let _ = reg.on_worker_added("m", Some("cache_aware"));
                assert_eq!(answers(&reg), documents, "{preset}: a worker added");
                reg.on_model_unserved("m");
                assert_eq!(answers(&reg), documents, "{preset}: its model unserved");
                let pairs = if classic { !reads } else { reads };
                assert_eq!(reg.pair_needs_request_text(), pairs, "{preset}");
                if !classic {
                    assert_eq!(reg.classic_made_or_asked(), 0, "{preset}");
                }
            }
        }
    }

    #[test]
    fn a_document_keyed_by_the_request_id_asks_for_the_body() {
        use smg_grand_central::document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec};

        use crate::routers::common::placement::tests::engine_on;

        let stock = PolicySpec::preset("consistent_hashing").expect("a stock preset");
        let mut by_id = stock.clone();
        let mut source = KeySourceSpec::default();
        source.rid = true;
        by_id.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
        let reads_text = PolicySpec::preset("cache_aware").expect("a stock preset");
        let keyed = headers_with_routing_key("session-A");
        let hinted = headers_with_tokens("1,2,3");
        let asked = [None, Some(&keyed), Some(&hinted)];
        for (name, document, id, text) in [
            ("headers", stock, false, false),
            ("the id", by_id, true, false),
            ("the text", reads_text, false, true),
        ] {
            let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            engine_on(&reg, spec);
            let body = asked.map(|headers| reg.any_policy_needs_request_body(headers));
            assert_eq!(body, [id || text, id || text, false], "{name}");
            let texts = asked.map(|headers| reg.any_policy_needs_request_text(headers));
            assert_eq!(texts, [text, text, false], "{name}");
            assert!(
                !reg.any_policy_needs_request_text_with_tokens(None),
                "{name}"
            );
            let main = reg.get_policy_or_default("m");
            assert_eq!(main.needs_request_text(), text, "{name}");
            assert_eq!(reg.pair_needs_request_text(), text, "{name}");
            assert_eq!(reg.classic_made_or_asked(), 0, "{name}");
        }
    }

    #[test]
    fn request_prompt_tokens_load_limit_asks_single_and_pair_gateways_for_request_text() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::routers::common::placement::tests::engine_on;

        let single_doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" } },
            "admissions": {
                "cap": {
                    "load_limits": {
                        "single": [{
                            "limit": 1000,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "request.prompt_tokens" }
                            ]
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "cap" }]
        }))
        .expect("single spec");
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        engine_on(
            &reg,
            AppliedSpec::validate(&single_doc).expect("valid single"),
        );
        assert!(reg.any_policy_needs_request_text(None));
        assert!(reg.any_policy_needs_request_body(None));
        assert!(reg.pair_needs_request_text());

        let output_only_doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "profiles": { "p": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" } },
            "admissions": {
                "cap": {
                    "load_limits": {
                        "single": [{
                            "limit": 1000,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "request.max_output_tokens" }
                            ]
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "cap" }]
        }))
        .expect("output-only spec");
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        engine_on(
            &reg,
            AppliedSpec::validate(&output_only_doc).expect("valid output-only"),
        );
        assert!(!reg.any_policy_needs_request_text(None));
        assert!(reg.any_policy_needs_request_body(None));
        assert!(reg.any_policy_needs_request_body(Some(&headers_with_tokens("1,2,3"))));
        assert!(!reg.pair_needs_request_text());

        let pair_doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "p": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" },
                "d": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" }
            },
            "admissions": {
                "cap": {
                    "load_limits": {
                        "prefill": [{
                            "limit": 1000,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "request.prompt_tokens" }
                            ]
                        }]
                    }
                }
            },
            "bindings": [{
                "match": { "model": "*" },
                "plan": "pd-pair",
                "profile": { "prefill": "p", "decode": "d" },
                "admission": "cap"
            }]
        }))
        .expect("pair spec");
        let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
        engine_on(&reg, AppliedSpec::validate(&pair_doc).expect("valid pair"));
        assert!(reg.any_policy_needs_request_text(None));
        assert!(reg.pair_needs_request_text());
    }

    #[test]
    fn an_admission_that_sizes_prompts_asks_for_request_text() {
        use serde_json::{json, Value};
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            stages::StageRegistry,
        };

        use crate::routers::common::placement::tests::engine_on;

        let catalog = StageRegistry::builtin()
            .holding_requests()
            .stating_tenants();
        let install = |written: Value| {
            let document: PolicySpec = serde_json::from_value(written).expect("a policy spec");
            let spec =
                AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
            let reg = PolicyRegistry::for_engine(PolicyConfig::RoundRobin, enabled_override());
            engine_on(&reg, spec);
            reg
        };
        let single_ordered = |order: &str, metric: &str| {
            let mut queue = json!({ "size": 8, "timeout_ms": 1000, "order": order });
            if order != "fifo" {
                queue["starvation_threshold_ms"] = json!(500);
            }
            let scheduler = json!({
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [queue]
            });
            json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "profiles": { "default": { "pick": "round-robin" } },
                "admissions": {
                    "gate": {
                        "load_limits": {
                            "single": [{ "limit": 1, "metrics": [{ "name": metric }] }]
                        },
                        "scheduler": scheduler
                    }
                },
                "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "gate" }]
            })
        };
        let single_needs_prompt_size = |reg: &PolicyRegistry| {
            reg.engine().is_some_and(|engine| {
                engine
                    .spec()
                    .engine()
                    .needs_for_phase(Phase::Single)
                    .prompt_size
            })
        };
        let hinted = headers_with_tokens("1,2,3");
        for (order, metric, wants) in [
            ("smallest-first", "sent.requests", true),
            ("smallest-first", "sent.tokens", true),
            ("first-fit", "sent.tokens", true),
            ("best-fit", "sent.tokens", true),
            ("fifo", "sent.tokens", true),
            ("fifo", "sent.uncached_tokens", true),
            ("fifo", "sent.requests", false),
            ("tenant-fair", "sent.requests", false),
            ("first-fit", "sent.requests", false),
            ("best-fit", "sent.requests", false),
        ] {
            let reg = install(single_ordered(order, metric));
            assert_eq!(
                reg.any_policy_needs_request_text(None),
                wants,
                "single {order} / {metric}"
            );
            assert_eq!(
                reg.any_policy_needs_request_body(None),
                wants,
                "single body {order} / {metric}"
            );
            assert_eq!(
                single_needs_prompt_size(&reg),
                wants,
                "single prompt_size {order} / {metric}"
            );
            assert!(
                !reg.any_policy_needs_request_body(Some(&hinted)),
                "hinted tokens stay streamed for {order} / {metric}"
            );
        }

        let pair_admitted = |admission: Value| {
            json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "profiles": { "default": { "pick": "round-robin" } },
                "admissions": { "gate": admission },
                "bindings": [{
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "default", "decode": "default" },
                    "admission": "gate"
                }]
            })
        };
        let pair_queue = |role: &str, metric: &str, order: &str| {
            let mut queue = json!({ "size": 8, "timeout_ms": 1000, "order": order });
            if order != "fifo" {
                queue["starvation_threshold_ms"] = json!(500);
            }
            json!({
                "load_limits": {
                    role: [{ "limit": 1, "metrics": [{ "name": metric }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [queue]
                }
            })
        };
        for (name, admission, wants) in [
            (
                "smallest-first requests",
                pair_queue("prefill", "sent.requests", "smallest-first"),
                true,
            ),
            (
                "first-fit tokens",
                pair_queue("prefill", "sent.tokens", "first-fit"),
                true,
            ),
            (
                "best-fit tokens",
                pair_queue("prefill", "sent.tokens", "best-fit"),
                true,
            ),
            (
                "prefill uncached",
                pair_queue("prefill", "sent.uncached_tokens", "fifo"),
                true,
            ),
            (
                "decode uncached",
                pair_queue("decode", "sent.uncached_tokens", "fifo"),
                true,
            ),
            (
                "token rate limit",
                json!({ "rate_limits": [{ "by": "admission", "tokens_per_minute": 1000 }] }),
                true,
            ),
            (
                "fifo requests",
                pair_queue("prefill", "sent.requests", "fifo"),
                false,
            ),
            (
                "unscheduled prefill requests",
                json!({
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                    }
                }),
                false,
            ),
        ] {
            let reg = install(pair_admitted(admission));
            assert_eq!(reg.pair_needs_request_text(), wants, "pair {name}");
            assert!(!single_needs_prompt_size(&reg), "pair single {name}");
        }

        let mixed = install(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "default": { "pick": "round-robin" } },
            "admissions": {
                "gate": pair_queue("single", "sent.requests", "smallest-first")
            },
            "bindings": [
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "default", "decode": "default" }
                },
                { "match": { "model": "*" }, "profile": "default", "admission": "gate" }
            ]
        }));
        assert!(mixed.any_policy_needs_request_text(None));
        assert!(!mixed.pair_needs_request_text());
        assert!(single_needs_prompt_size(&mixed));

        let conditional_pair = install(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "headers": ["x-tier"] },
            "profiles": { "default": { "pick": "round-robin" } },
            "admissions": {
                "gate": pair_queue("prefill", "sent.requests", "smallest-first")
            },
            "bindings": [
                {
                    "match": {
                        "model": "*",
                        "header": { "name": "x-tier", "values": ["vip"] }
                    },
                    "plan": "pd-pair",
                    "profile": { "prefill": "default", "decode": "default" }
                },
                {
                    "match": { "model": "*" },
                    "plan": "pd-pair",
                    "profile": { "prefill": "default", "decode": "default" },
                    "admission": "gate"
                }
            ]
        }));
        assert!(conditional_pair.pair_needs_request_text());
        assert!(!single_needs_prompt_size(&conditional_pair));
        assert!(!single_needs_prompt_size(&PolicyRegistry::new(
            PolicyConfig::RoundRobin
        )));
    }

    #[test]
    fn the_settings_name_each_side_of_a_pair() {
        let sides = [Side::Prefill, Side::Decode, Side::Encode];
        let names = |reg: &PolicyRegistry| sides.map(|side| reg.side_policy_name(side));
        let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let engine = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        for reg in [&classic, &engine] {
            assert_eq!(
                names(reg),
                ["round_robin", "round_robin", "consistent_hashing"]
            );
            reg.set_side_policy(Side::Prefill, &PolicyConfig::Random);
            reg.set_side_policy(Side::Decode, &PolicyConfig::ConsistentHashing);
            reg.set_side_policy(Side::Encode, &PolicyConfig::Passthrough);
            let set = ["random", "consistent_hashing", "passthrough"];
            assert_eq!(names(reg), set);
            for side in sides {
                reg.set_side_policy(side, &PolicyConfig::RoundRobin);
            }
            assert_eq!(names(reg), set, "the first name set stands");
        }
        let objects = [
            classic.get_prefill_policy().name(),
            classic.get_decode_policy().name(),
            classic.get_encode_policy().name(),
        ];
        assert_eq!(names(&classic), objects);
        assert_eq!(engine.classic_made_or_asked(), 0);
    }

    #[test]
    fn classic_the_settings_name_each_policy_as_it_names_itself() {
        for name in [
            "random",
            "round_robin",
            "passthrough",
            "cache_aware",
            "power_of_two",
            "least_load",
            "bucket",
            "manual",
            "consistent_hashing",
            "prefix_hash",
        ] {
            let mut settings = serde_json::json!({
                "type": name,
                "balance_abs_threshold": 32,
                "balance_rel_threshold": 1.1,
            });
            match name {
                "cache_aware" => {
                    settings["cache_threshold"] = 0.5.into();
                    settings["eviction_interval_secs"] = 0.into();
                    settings["max_tree_size"] = 4096.into();
                }
                "bucket" => settings["bucket_adjust_interval_secs"] = 5.into(),
                _ => settings = serde_json::json!({ "type": name }),
            }
            let settings: PolicyConfig =
                serde_json::from_value(settings).expect("the policy's settings");
            let reg = PolicyRegistry::new(settings);
            assert_eq!(reg.policy_name(), name);
            assert_eq!(reg.policy_name(), reg.get_default_policy().name());
        }
    }

    #[test]
    fn pair_needs_request_text_follows_pair_admissions_and_skips_plain_ones() {
        use smg_grand_central::document::PolicySpec;

        use crate::routers::common::placement::tests::engine_on;

        let config = RouterConfig::default();
        let stages = config.stage_table(None);
        let check = |json: &str| {
            let reg = PolicyRegistry::for_engine(
                PolicyConfig::RoundRobin,
                RoutingKeyOverrideConfig::default(),
            );
            let document: PolicySpec = serde_json::from_str(json).expect("a policy spec");
            let spec = config
                .hosted_policy(&document, &stages)
                .expect("a valid policy spec");
            engine_on(&reg, spec);
            assert_eq!(reg.classic_made_or_asked(), 0);
            (
                reg.pair_needs_request_text(),
                reg.any_policy_needs_request_text(None),
                reg.prefill_single_needs_request_text(),
            )
        };

        for (label, json, expected) in [
            (
                "prefill sent.tokens pair ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"prefill":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, true),
            ),
            (
                "prefill least-cost sent.tokens pair ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "scored":{"filter":["healthy"],"score":[{"least-cost":{"terms":{"sent.tokens":1.0}}}],"pick":"best"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"scored","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, true),
            ),
            (
                "prefill bucket pair ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "bucketed":{"filter":["healthy"],"score":[{"bucket":{"abs_threshold":64,"rel_threshold":1.5,"adjust_interval_s":60}}],"pick":"best"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"bucketed","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, true),
            ),
            (
                "prefill prefix-hash text-only pair ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "ph":{"filter":["healthy"],"score":[{"consistent-hash":{"prefix_tokens":256}}],"pick":"best"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"ph","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "prefill sent.uncached_tokens",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"prefill":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000}]}}},
                    "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
                (true, true, true),
            ),
            (
                "decode sent.uncached_tokens",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":60,"metrics":[{"name":"sent.uncached_tokens"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "smallest-first on decode sent.requests",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "smallest-first on prefill sent.requests",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"prefill":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "first-fit with decode sent.tokens",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":10,"metrics":[{"name":"sent.tokens"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"first-fit"}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "pair token rate limit ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"rate_limits":[{"by":"admission","tokens_per_minute":1000}]}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "prefill prefix-affinity with least-cost sent.requests ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "ca":{"filter":["healthy"],"score":[
                            {"prefix-affinity":{"source":"predictor","threshold":0.5}},
                            {"least-cost":{"terms":{"sent.requests":1.0}}}
                        ],"pick":"best"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"ca","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "prefill has-room sent.tokens ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "hr":{"filter":["healthy",{"has-room":{"used":{"sent.tokens":1.0},"capacity_per_worker":1000}}],"pick":"round-robin"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"hr","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, true),
            ),
            (
                "prefill has-room request.prompt_tokens only ahead of plain single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{
                        "hr":{"filter":["healthy",{"has-room":{"used":{"request.prompt_tokens":1.0,"sent.requests":1.0},"capacity_per_worker":1000}}],"pick":"round-robin"},
                        "p":{"filter":["healthy"],"pick":"round-robin"}
                    },
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"hr","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p"}
                    ]}"#,
                (true, true, false),
            ),
            (
                "first-fit request-only stays unsized",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"first-fit"}]}}},
                    "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
                (false, false, false),
            ),
            (
                "best-fit request-only stays unsized",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"best-fit"}]}}},
                    "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
                (false, false, false),
            ),
            (
                "fifo on sent.requests",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"decode":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"order":"fifo"}]}}},
                    "bindings":[{"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"},"admission":"gate"}]}"#,
                (false, false, false),
            ),
            (
                "quiet pair ahead of sized single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                        {"match":{"model":"*"},"profile":"p","admission":"gate"}
                    ]}"#,
                (false, true, true),
            ),
            (
                "quiet pair ahead of matched sized single",
                r#"{"apiVersion":"smg.policy/v1","generation":1,
                    "view":{"headers":["x-tier"]},
                    "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
                    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
                    "admissions":{"gate":{"load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
                        "scheduler":{"retry_after_s":{"min":1,"max":5},
                            "queues":[{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}]}}},
                    "bindings":[
                        {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"p","decode":"p"}},
                        {"match":{"model":"*","header":{"name":"x-tier","values":["vip"]}},"profile":"p","admission":"gate"}
                    ]}"#,
                (false, true, true),
            ),
        ] {
            assert_eq!(check(json), expected, "{label}");
        }
    }

    type PutPushedStep = (bool, u64, (bool, bool, bool));
    type BeforeApplyHook = Box<dyn FnOnce(&InProcess, &EngineHost)>;

    thread_local! {
        static PUT_PUSHED_LOG: std::cell::RefCell<Option<Vec<PutPushedStep>>> =
            const { std::cell::RefCell::new(None) };
        static PUT_PUSHED_BEFORE_APPLY: std::cell::RefCell<Option<BeforeApplyHook>> =
            const { std::cell::RefCell::new(None) };
        static REFRESH_CONTENDED: std::cell::RefCell<Option<SyncSender<bool>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn before_refresh_lock(lock: &Mutex<()>) {
        if let Some(tx) = REFRESH_CONTENDED.with(|cell| cell.borrow_mut().take()) {
            let _ = tx.send(lock.try_lock().is_none());
        }
    }

    pub(super) fn on_put_pushed_step(engine: &InProcess, reg: &EngineHost, after_apply: bool) {
        if !after_apply {
            if let Some(hook) = PUT_PUSHED_BEFORE_APPLY.with(|cell| cell.borrow_mut().take()) {
                hook(engine, reg);
            }
        }
        PUT_PUSHED_LOG.with(|log| {
            if let Some(entries) = log.borrow_mut().as_mut() {
                if !after_apply {
                    assert!(
                        reg.text_needs_refresh.try_lock().is_none(),
                        "put_pushed must hold text_needs_refresh across engine.apply"
                    );
                }
                entries.push((
                    after_apply,
                    engine.spec().generation(),
                    (
                        reg.pair_needs_request_text(),
                        reg.any_policy_needs_request_text(None),
                        reg.prefill_single_needs_request_text(),
                    ),
                ));
            }
        });
    }

    #[test]
    fn put_pushed_publishes_text_needs_before_apply_and_restores_on_stale() {
        use std::{sync::mpsc, thread, time::Duration};

        use smg_grand_central::document::PolicySpec;

        use crate::routers::common::placement::tests::engine_on;

        let config = RouterConfig::default();
        let stages = config.stage_table(None);
        let build = |json: String| {
            let document: PolicySpec = serde_json::from_str(&json).expect("a policy spec");
            let spec = config
                .hosted_policy(&document, &stages)
                .expect("a valid policy spec");
            (document, spec)
        };
        let plain = |generation: u64| {
            build(format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}}}},
                        {{"match":{{"model":"*"}},"profile":"p"}}
                    ]}}"#
            ))
        };
        let single_min_prompt = |generation: u64| {
            build(format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}}}},
                        {{"match":{{"model":"*","prompt_tokens":{{"min":1}}}},"profile":"p"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}
                    ]}}"#
            ))
        };
        let single_smallest_first = |generation: u64| {
            build(format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "admissions":{{"gate":{{"load_limits":{{"single":[{{"limit":1,"metrics":[{{"name":"sent.requests"}}]}}]}},
                        "scheduler":{{"retry_after_s":{{"min":1,"max":5}},
                            "queues":[{{"size":4,"timeout_ms":60000,"starvation_threshold_ms":50000,"order":"smallest-first"}}]}}}}}},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}}}},
                        {{"match":{{"model":"*"}},"profile":"p","admission":"gate"}}
                    ]}}"#
            ))
        };
        let prefill_sent_tokens = |generation: u64| {
            build(format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                    "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "admissions":{{"gate":{{"load_limits":{{"prefill":[{{"limit":10,"metrics":[{{"name":"sent.tokens"}}]}}]}},
                        "scheduler":{{"retry_after_s":{{"min":1,"max":5}},
                            "queues":[{{"size":4,"timeout_ms":60000}}]}}}}}},
                    "bindings":[
                        {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"gate"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}
                    ]}}"#
            ))
        };

        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let workers = WorkerRegistry::new();
        engine_on(&reg, plain(1).1);
        let engine = reg.engine().expect("engine set");
        let flags = || {
            (
                reg.pair_needs_request_text(),
                reg.any_policy_needs_request_text(None),
                reg.prefill_single_needs_request_text(),
            )
        };
        let record = |doc, spec| {
            PUT_PUSHED_LOG.with(|log| *log.borrow_mut() = Some(Vec::new()));
            let out = reg.put_pushed(engine, &workers, doc, spec);
            let steps = PUT_PUSHED_LOG.with(|log| log.borrow_mut().take().unwrap_or_default());
            (out, steps)
        };
        assert_eq!(flags(), (false, false, false));

        let (doc, spec) = single_min_prompt(1);
        let (stale, steps) = record(doc, spec);
        assert!(stale.is_err());
        assert_eq!(
            steps,
            vec![(false, 1, (true, true, true))],
            "union must be published ahead of engine.apply"
        );
        assert_eq!(
            flags(),
            (false, false, false),
            "rejected push must restore active spec bits"
        );

        let (doc, spec) = single_min_prompt(2);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        assert_eq!(
            steps,
            vec![
                (false, 1, (true, true, true)),
                (true, 2, (true, true, true))
            ],
            "newly applied spec must expose sizing bits ahead of apply and before republish"
        );
        assert_eq!(flags(), (true, true, true));

        let (doc, spec) = plain(3);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        assert_eq!(
            steps,
            vec![
                (false, 2, (true, true, true)),
                (true, 3, (false, false, false))
            ],
            "downgrade keeps union ahead of apply and restores active bits once applied"
        );
        assert_eq!(flags(), (false, false, false));

        let (doc, spec) = single_smallest_first(4);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        assert_eq!(
            steps,
            vec![
                (false, 3, (false, true, true)),
                (true, 4, (false, true, true))
            ],
            "single-only sizing upgrade publishes prefill-single bits without tainting pair bits"
        );
        assert_eq!(flags(), (false, true, true));

        let (doc, spec) = plain(5);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        assert_eq!(
            steps,
            vec![
                (false, 4, (false, true, true)),
                (true, 5, (false, false, false))
            ],
            "downgrade from single-only sizing clears prefill-single bits"
        );
        assert_eq!(flags(), (false, false, false));

        let (doc, spec) = prefill_sent_tokens(6);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        assert_eq!(
            steps,
            vec![
                (false, 5, (true, true, true)),
                (true, 6, (true, true, true))
            ],
            "pair upgrade joins pair and prefill-single bits ahead of apply"
        );
        assert_eq!(flags(), (true, true, true));

        let (doc, spec) = plain(7);
        assert!(reg.put_pushed(engine, &workers, doc, spec).is_ok());
        assert_eq!(flags(), (false, false, false));

        type Refresh = (&'static str, fn(&PolicyRegistry));
        let refreshes: [Refresh; 2] = [
            ("the registry's", PolicyRegistry::clear),
            ("the host's", |reg| reg.host.refresh_text_needs()),
        ];
        let done = Arc::new(AtomicUsize::new(0));
        let done_hook = Arc::clone(&done);
        let handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>> = Arc::default();
        let handles_hook = Arc::clone(&handles);
        let cleared = reg.clone();
        PUT_PUSHED_BEFORE_APPLY.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move |_engine, _host| {
                for (whose, refresh) in refreshes {
                    let (tx, rx) = mpsc::sync_channel::<bool>(1);
                    let reg_bg = cleared.clone();
                    let done_bg = Arc::clone(&done_hook);
                    handles_hook.lock().push(thread::spawn(move || {
                        REFRESH_CONTENDED.with(|cell| *cell.borrow_mut() = Some(tx));
                        refresh(&reg_bg);
                        done_bg.fetch_add(1, Ordering::Release);
                    }));
                    let contended = rx
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap_or_else(|_| panic!("{whose} refresh must reach the lock"));
                    assert!(contended, "{whose} refresh must find the lock held");
                }
                thread::sleep(Duration::from_millis(50));
                assert_eq!(
                    done_hook.load(Ordering::Acquire),
                    0,
                    "both refreshes must wait until put_pushed finishes engine.apply"
                );
                assert_eq!(
                    (
                        cleared.pair_needs_request_text(),
                        cleared.any_policy_needs_request_text(None),
                        cleared.prefill_single_needs_request_text(),
                    ),
                    (true, true, true),
                    "a concurrent refresh must not overwrite joined bits before engine.apply"
                );
            }));
        });
        let (doc, spec) = single_min_prompt(8);
        let (applied, steps) = record(doc, spec);
        assert!(applied.is_ok());
        for handle in handles.lock().drain(..) {
            handle.join().expect("refresh thread joined");
        }
        assert_eq!(done.load(Ordering::Acquire), 2);
        assert_eq!(
            steps,
            vec![
                (false, 7, (true, true, true)),
                (true, 8, (true, true, true))
            ],
            "interleaved refreshes must not disturb put_pushed's joined or applied bits"
        );
        assert_eq!(flags(), (true, true, true));
    }

    #[test]
    fn a_labels_spec_has_its_text_needs_published_before_apply_and_restored_on_stale() {
        use smg_grand_central::document::PolicySpec;
        use tracing_subscriber::{layer::Context, Layer};

        use crate::{
            engine_host::labels::tests::watch_before_apply,
            observability::logging::test_support::test_subscriber,
            routers::common::placement::tests::engine_on,
        };

        type Step = (u64, bool, bool);

        #[derive(Clone)]
        struct Steps(PolicyRegistry, Arc<Mutex<Vec<Step>>>);

        impl Steps {
            /// The generation in force, whether text is read, and whether the needs' lock is held.
            fn look(&self) {
                let Self(reg, steps) = self;
                steps.lock().push((
                    reg.engine().expect("engine set").spec().generation(),
                    reg.any_policy_needs_request_text(None),
                    reg.text_needs_refresh.try_lock().is_none(),
                ));
            }
        }

        /// The label's host logs one line right behind the apply.
        impl<S: tracing::Subscriber> Layer<S> for Steps {
            fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
                if event.metadata().target() == "smg::engine_host::labels" {
                    self.look();
                }
            }
        }

        let config = RouterConfig::default();
        let stages = config.stage_table(None);
        let build = move |preset: &str, generation| {
            let mut document = PolicySpec::preset(preset).expect("a built-in preset");
            document.generation = generation;
            let spec = config.hosted_policy(&document, &stages);
            (document, spec.expect("a valid policy spec"))
        };
        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&reg, build("round_robin", 1).1);
        let engine = reg.engine().expect("engine set");
        let overtaken = Arc::new(AtomicBool::new(false));
        let overtakes = Arc::clone(&overtaken);
        let respec: labels::Respec = Box::new(move |labels, generation| {
            let preset = labels.values().next();
            let made = build(preset.map_or("round_robin", String::as_str), generation);
            if overtakes.load(Ordering::Relaxed) {
                let ahead = build("round_robin", generation + 1).1;
                engine.apply(ahead).expect("a later generation");
            }
            Ok(made)
        });
        reg.set_respec(respec, Arc::new(WorkerRegistry::new()));
        let steps = Steps(reg.clone(), Arc::default());
        let ahead = steps.clone();
        watch_before_apply(move || ahead.look());
        let _subscriber = test_subscriber(steps.clone());
        let told = || std::mem::take(&mut *steps.1.lock());
        let reads = || reg.any_policy_needs_request_text(None);
        assert!(!reads());

        reg.on_worker_added("m", Some("cache_aware"));
        assert_eq!(
            told(),
            [(1, true, true), (2, true, true)],
            "ahead of a spec that reads text"
        );
        assert!(reads());

        reg.on_model_unserved("m");
        assert_eq!(
            told(),
            [(2, true, true), (3, true, true)],
            "until the spec that reads it is gone"
        );
        assert!(!reads());

        overtaken.store(true, Ordering::Relaxed);
        reg.on_worker_added("m", Some("cache_aware"));
        assert_eq!(
            told(),
            [(5, true, true), (5, true, true)],
            "ahead of an apply that is refused"
        );
        assert!(
            !reads(),
            "a refused spec leaves the needs of the one in force"
        );
    }

    #[test]
    fn a_spec_read_again_waits_for_an_apply_under_way() {
        use std::{sync::mpsc, thread, time::Duration};

        use crate::routers::common::placement::tests::engine_on;

        let config = RouterConfig::default();
        let stages = config.stage_table(None);
        let build = |generation: u64, limits: &str| {
            let document = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                    "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "admissions":{{"gate":{{"rate_limits":[{limits}]}}}},
                    "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"gate"}}]}}"#
            );
            let document = serde_json::from_str(&document).expect("a policy spec");
            let spec = config.hosted_policy(&document, &stages);
            spec.expect("a valid policy spec")
        };
        let requests = r#"{"by":"admission","requests_per_minute":600,"mode":"enforce"}"#;
        let tokens = r#"{"by":"admission","tokens_per_minute":600,"mode":"enforce"}"#;
        let reg = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&reg, build(1, requests));
        let engine = reg.engine().expect("engine set");
        assert!(!reg.callers().limits_tokens());

        for (next, sized) in [(build(2, tokens), true), (build(3, requests), false)] {
            let under_way = reg.text_needs_refresh.lock();
            join_needs(
                [&reg.text_needs, &reg.pair_text_needs],
                reg.callers(),
                &next,
            );
            let (tx, rx) = mpsc::sync_channel::<bool>(1);
            let reads = reg.clone();
            let reads = thread::spawn(move || {
                REFRESH_CONTENDED.with(|cell| *cell.borrow_mut() = Some(tx));
                reads.read_spec_again(engine);
            });
            let contended = rx.recv_timeout(Duration::from_secs(5));
            assert_eq!(contended, Ok(true), "it finds the lock held");
            assert!(
                reg.callers().limits_tokens(),
                "it takes no joined need back ahead of the apply"
            );
            engine.apply(next).expect("a later generation");
            drop(under_way);
            reads.join().expect("the thread ends");
            let sizes = reg.callers().limits_tokens();
            assert_eq!(sizes, sized, "it reads the spec in force");
        }
    }

    #[test]
    fn classic_default_encode_policy_is_cached_across_calls_and_clones() {
        let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
        let early_clone = registry.clone();
        assert_eq!(registry.classic_made_or_asked(), 1);

        let first = registry.get_encode_policy();
        let second = registry.get_encode_policy();
        let cloned = early_clone.get_encode_policy();
        assert_eq!(first.name(), "consistent_hashing");
        assert!(
            Arc::ptr_eq(&first, &second),
            "repeated fallback get_encode_policy calls must reuse the cached Arc"
        );
        assert!(
            Arc::ptr_eq(&first, &cloned),
            "registries cloned before lookup must share the cached default encode policy"
        );
        assert_eq!(
            registry.classic_made_or_asked(),
            1,
            "the cached fallback must not increment classic_made_or_asked"
        );

        let explicit = PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
        registry.set_encode_policy(Arc::clone(&explicit));
        assert!(
            Arc::ptr_eq(&explicit, &registry.get_encode_policy()),
            "an explicit encode policy overrides the cached fallback"
        );
    }
}
