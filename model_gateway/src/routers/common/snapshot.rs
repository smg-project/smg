//! The gateway's value of a membership generation ([`Generation`]): the
//! members, and the cells that keep what the routers derive from them (the
//! routing pools, the prefill and decode pairs, the window floors, the
//! labels the workers say together, the hash ring). The registry builds
//! one at every publish; the routing readers hand it to a request.

use std::{
    ops::Deref,
    sync::{Arc, OnceLock},
};

use openai_protocol::{worker::TagVocabulary, UNKNOWN_MODEL_ID};
use smg_grand_central::{
    engine::{EncodeClasses, EncodeMember, EncoderFacts, LentList, PublishedList, RuleCell},
    store::{EncodeHandoff, EncodeOffer},
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    load,
    pd::pairing::PdPairingMode,
    registry::{self, Generation},
};
use symphony::grammar::GrammarStart;

use crate::{
    policies::hash_ring::HashRing,
    routers::{
        common::{
            pair_index::{PdPairIndex, PdWire},
            place_request::stated_facts,
        },
        grpc::multimodal::MediaFacts,
    },
};

/// Static routing pool inside a model snapshot.
///
/// Availability is deliberately not encoded here: health, circuit-breaker and
/// overload state change independently of membership and remain lock-free on
/// each worker. Policies validate that live state while selecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RoutingPool {
    HttpRegular,
    GrpcPipelineRegular,
    /// gRPC workers, and direct-ZMQ engines whose wire carries the
    /// KV-transfer rendezvous, unlike [`Self::GrpcPipelineRegular`]'s every
    /// ZMQ worker: the other ZMQ wires carry none, so such a worker must
    /// never join a PD pool even though it rides the gRPC pipeline elsewhere.
    GrpcPrefill,
    /// The members [`Self::GrpcPrefill`] admits.
    GrpcDecode,
    /// The members [`Self::GrpcPrefill`] admits: a direct-ZMQ encode server
    /// takes its encode request on the ZMQ lane; a gRPC one's encode
    /// dispatch is a gRPC encoder RPC.
    GrpcEncode,
    /// HTTP-transport prefill pool for the HTTP PD router: it proxies plain
    /// HTTP to the selected worker's URL, so a gRPC or ZMQ worker must never
    /// be selectable (the same rule `select_first_worker` follows).
    HttpPrefill,
    /// HTTP-transport decode pool (same contract as [`Self::HttpPrefill`]).
    HttpDecode,
    /// Workers that front a third-party provider, whatever their type.
    External,
}

type WorkerSnapshot = Arc<[Arc<dyn Worker>]>;
type LazyRoutingPool = OnceLock<WorkerSnapshot>;

impl RoutingPool {
    const COUNT: usize = 8;

    const fn index(self) -> usize {
        match self {
            Self::HttpRegular => 0,
            Self::GrpcPipelineRegular => 1,
            Self::GrpcPrefill => 2,
            Self::GrpcDecode => 3,
            Self::GrpcEncode => 4,
            Self::HttpPrefill => 5,
            Self::HttpDecode => 6,
            Self::External => 7,
        }
    }

    /// Whether `worker` is a member of this pool: the one rule of
    /// membership. The snapshot projects its pools by it.
    pub(crate) fn matches(self, worker: &dyn Worker) -> bool {
        match self {
            Self::HttpRegular => {
                *worker.worker_type() == WorkerType::Regular
                    && *worker.connection_mode() == ConnectionMode::Http
            }
            Self::GrpcPipelineRegular => {
                *worker.worker_type() == WorkerType::Regular
                    && worker.connection_mode().uses_grpc_pipeline()
            }
            Self::GrpcPrefill => {
                *worker.worker_type() == WorkerType::Prefill && serves_disaggregated_role(worker)
            }
            Self::GrpcDecode => {
                *worker.worker_type() == WorkerType::Decode && serves_disaggregated_role(worker)
            }
            Self::GrpcEncode => {
                *worker.worker_type() == WorkerType::Encode && serves_disaggregated_role(worker)
            }
            Self::HttpPrefill => {
                *worker.worker_type() == WorkerType::Prefill
                    && *worker.connection_mode() == ConnectionMode::Http
            }
            Self::HttpDecode => {
                *worker.worker_type() == WorkerType::Decode
                    && *worker.connection_mode() == ConnectionMode::Http
            }
            Self::External => worker.metadata().spec.runtime_type == RuntimeType::External,
        }
    }
}

/// Whether a worker of a disaggregated role rides the gRPC pipeline's
/// encode/prefill/decode dispatch: a gRPC worker, or a direct-ZMQ
/// engine whose wire carries the rendezvous and the encode request (the
/// other ZMQ wires carry neither, and registration refuses them a role).
fn serves_disaggregated_role(worker: &dyn Worker) -> bool {
    match worker.connection_mode() {
        ConnectionMode::Grpc => true,
        ConnectionMode::Zmq => worker.metadata().spec.runtime_type == RuntimeType::TokenSpeed,
        ConnectionMode::Http => false,
    }
}

/// The narrowest known context windows of a pool for one model id, as a
/// membership snapshot keeps them ([`ModelWorkerSnapshot::window_floor`]):
/// `budget` over the workers that hold a request's completion budget,
/// `prefill` over the prefill workers, which are held to the input alone.
/// `None` where no worker of the class is bound by a window.
///
/// The figure depends on the pool and on the model id as spelled, never on
/// a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowFloor {
    pub(crate) budget: Option<u32>,
    pub(crate) prefill: Option<u32>,
}

/// What a model's workers say together to a request, before one of them is
/// selected: the parser names their cards set for the model, where their
/// engines start a grammar, and the structural-tag vocabulary their grammar
/// compilers take. The stage that prepares a request's reading holds the
/// rule that reads each from the workers; a snapshot keeps the answers
/// ([`ModelWorkerSnapshot::labels`]).
///
/// The answers depend on the membership and on the model id as spelled,
/// never on a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelLabels {
    /// The tool-call parser the cards name, when one does.
    pub(crate) tool_parser: Option<String>,
    /// The reasoning parser the cards name, when one does.
    pub(crate) reasoning_parser: Option<String>,
    /// Where the workers' engines start a grammar, taken together.
    pub(crate) grammar_start: GrammarStart,
    /// The structural-tag vocabulary every worker's compiler takes.
    pub(crate) vocabulary: TagVocabulary,
    /// The table the facts of the model's cards mark, when they mark one
    /// (`symphony::formats::table_for_card`).
    pub(crate) table: Option<symphony::formats::Table>,
}

/// What the regular HTTP workers of a generation say together to the
/// decision of a request's body path, before the body arrives
/// ([`ModelWorkerSnapshot::body_facts`]). The HTTP router holds the rule
/// that reads each from the workers; a snapshot keeps the answers.
///
/// The answers depend on the membership, never on a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BodyFacts {
    /// A card of a worker names an alias.
    pub(crate) aliased: bool,
    /// A worker rewrites the body it is sent.
    pub(crate) mutates: bool,
}

/// What an encode request's decision reads of a generation's encoders and
/// prefills beside their lists, as Grand Central's class rule derives it
/// ([`EncodeClasses`]): which encoders hand an item to which prefills. A
/// snapshot keeps up to two ([`ModelWorkerSnapshot::encode_columns`]): one
/// for the requests whose references carry per-item hints, and one for
/// every other encode request. Each is made by the first request that
/// reads it.
#[derive(Debug)]
pub(crate) struct EncodeColumns {
    /// One entry an encoder of the gRPC encode pool, in the pool's order.
    pub(crate) facts: Box<[EncoderFacts]>,
    /// The encode class of each prefill of the gRPC prefill pool, in the
    /// pool's order.
    pub(crate) prefill_classes: Box<[u32]>,
    /// Whether an encoder's end in this set is of the pushing form: only
    /// such a fleet places a request's items as one.
    pub(crate) pushes: bool,
}

/// Immutable membership snapshot. Route-specific projections are populated
/// lazily once and then shared by every request until membership changes
/// publish a replacement snapshot.
///
/// Multi-role selection (PD/EPD) must derive every role from ONE snapshot: two
/// separate registry lookups can straddle a concurrent membership change and
/// pair workers that never coexisted.
///
/// A snapshot stands on cache lines of its own, apart from the count of its
/// handles. Every request takes a handle of its model's snapshot and drops
/// it, so the count's line is one every caller writes, and a selection
/// borrows its pool from the snapshot: a field beside the count would be
/// read from that line all through the selection.
#[derive(Debug)]
#[repr(align(128))]
pub struct ModelWorkerSnapshot {
    all: WorkerSnapshot,
    pools: [LazyRoutingPool; RoutingPool::COUNT],
    /// Each pool's list as Grand Central is lent it: the list, the cell
    /// the engine keeps its value of the list in, and what this gateway
    /// states of each worker beside its object. Made where the engine is
    /// first asked over that list (see [`Self::lent`]). A gateway that
    /// starts no engine makes none.
    lent: [OnceLock<PublishedList>; RoutingPool::COUNT],
    /// The compatible prefill/decode pairs per wire and pairing mode, built
    /// once from the pools above (see [`PdPairIndex`]).
    pd_pairs: [[OnceLock<Arc<PdPairIndex>>; PdPairingMode::COUNT]; PdWire::COUNT],
    /// The pools' window floors, each kept with the model id it was read
    /// for (see [`Self::window_floor`]).
    window_floors: [OnceLock<(Box<str>, WindowFloor)>; RoutingPool::COUNT],
    /// What the workers of this generation say together, kept with the
    /// model id it was read for (see [`Self::labels`]).
    labels: OnceLock<(Box<str>, ModelLabels)>,
    /// What the media gates read from the workers of this generation
    /// together (see [`Self::media`]). `MediaFacts` stays with the gates in
    /// `routers::grpc::multimodal`, so this module depends on that one.
    media: OnceLock<MediaFacts>,
    /// What an encode request's decision reads of the encoders and the
    /// prefills beside their lists (see [`Self::encode_columns`]): indexed by
    /// `(hints, detail)` capability requirements.
    encode_columns: [OnceLock<EncodeColumns>; 4],
    /// What the encode route's rule takes of this generation's prefills
    /// and decodes, as Grand Central keeps it: a cell a cache partition
    /// demand (see [`Self::encode_rule`]).
    encode_rules: [RuleCell; 4],
    /// The consistent-hash ring over the URLs of this generation's members
    /// (see [`Self::hash_ring`]).
    hash_ring: OnceLock<Arc<HashRing>>,
    /// What the regular HTTP workers of this generation say together to
    /// the decision of a request's body path (see [`Self::body_facts`]).
    body_facts: OnceLock<Option<BodyFacts>>,
}

impl ModelWorkerSnapshot {
    /// Wrap a `WorkerSnapshot` with empty lazy caches for pools, PD pairs,
    /// capability summaries, and per-hint/detail encode columns.
    fn new(all: WorkerSnapshot) -> Self {
        Self {
            all,
            pools: std::array::from_fn(|_| OnceLock::new()),
            lent: std::array::from_fn(|_| OnceLock::new()),
            pd_pairs: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            window_floors: std::array::from_fn(|_| OnceLock::new()),
            labels: OnceLock::new(),
            media: OnceLock::new(),
            encode_columns: std::array::from_fn(|_| OnceLock::new()),
            encode_rules: std::array::from_fn(|_| RuleCell::new()),
            hash_ring: OnceLock::new(),
            body_facts: OnceLock::new(),
        }
    }

    /// The window floor of `pool` for `model_id`: `read` reads the pool's
    /// workers on the first request after the membership change, every
    /// request after it reads the kept figure. Whatever changes a card
    /// publishes a new snapshot: a registration, a removal and a property
    /// rebuild each do, and so does a model refresh that changes a worker's
    /// cards in place ([`WorkerRegistry::refresh_models`]). The rule that
    /// reads a worker's window stays with the pipeline's context check.
    ///
    /// The figure is kept with the model id it was read for, as spelled: a
    /// worker answers an id by the card that matches it and, with none, by
    /// its primary card, so another spelling can read other windows. `None`
    /// for another spelling than the kept one: the caller then asks the
    /// workers themselves. The gRPC router resolves an alias to its
    /// canonical id before it selects, so a model's snapshot is read under
    /// one spelling.
    pub(crate) fn window_floor(
        &self,
        pool: RoutingPool,
        model_id: &str,
        read: impl FnOnce(&[Arc<dyn Worker>]) -> WindowFloor,
    ) -> Option<WindowFloor> {
        let workers = self.pool(pool);
        if workers.is_empty() {
            // Nothing to keep, whatever the spelling: the snapshot shared by
            // every unknown model keeps no client's model id.
            return Some(WindowFloor::default());
        }
        let (spelling, floor) =
            self.window_floors[pool.index()].get_or_init(|| (model_id.into(), read(workers)));
        (**spelling == *model_id).then_some(*floor)
    }

    /// What the snapshot's workers say together for `model_id`: `read` reads
    /// them on the first request after the membership change, every request
    /// after it reads the kept answers, so preparing a request walks no
    /// worker, whatever the size of the fleet. Whatever changes a card
    /// publishes a new snapshot (see [`Self::window_floor`]), and a worker's
    /// labels are read once, at its construction. The rules stay with the
    /// stage that prepares a request's reading.
    ///
    /// The answers are kept with the model id they were read for, as
    /// spelled, like a window floor ([`Self::window_floor`]). `None` for
    /// another spelling than the kept one, and for a snapshot without a
    /// worker (the one every unknown model shares keeps no client's model
    /// id): the caller then reads the workers itself.
    pub(crate) fn labels(
        &self,
        model_id: &str,
        read: impl FnOnce(&[Arc<dyn Worker>]) -> ModelLabels,
    ) -> Option<&ModelLabels> {
        if self.all.is_empty() {
            return None;
        }
        let (spelling, labels) = self
            .labels
            .get_or_init(|| (model_id.into(), read(&self.all)));
        (**spelling == *model_id).then_some(labels)
    }

    /// What the media gates read from the snapshot's workers together:
    /// `read` reads them on the first media request after the membership
    /// change, every request after it reads the kept answers. They hang on
    /// the workers' labels, connection modes and engines, which a worker
    /// holds from its construction (see [`Self::labels`]), and on no model
    /// id as spelled, so one snapshot keeps one value. The rules stay with
    /// the media gates.
    pub(crate) fn media(&self, read: impl FnOnce(&[Arc<dyn Worker>]) -> MediaFacts) -> &MediaFacts {
        self.media.get_or_init(|| read(&self.all))
    }

    /// What the regular HTTP workers of this generation say together to
    /// the decision of a request's body path: `read` reads them at the first
    /// such decision after the membership change, every decision after it
    /// reads what `read` said, so it walks no worker here, however many
    /// there are. The HTTP router asks the snapshot of the whole membership
    /// alone. A built-in worker holds what the answers hang on from its
    /// construction (the cards and the rank of its spec), so whatever
    /// changes one publishes a new snapshot (see [`Self::window_floor`]). A
    /// worker of another type may change an answer on the handle this
    /// snapshot holds: `read` says `None` for a pool with one, and a caller
    /// that is told `None` reads that pool itself at every decision. The
    /// rule stays with the HTTP router.
    pub(crate) fn body_facts(
        &self,
        read: impl FnOnce(&[Arc<dyn Worker>]) -> Option<BodyFacts>,
    ) -> Option<BodyFacts> {
        *self
            .body_facts
            .get_or_init(|| read(self.pool(RoutingPool::HttpRegular)))
    }

    /// What an encode request's decision reads of the gRPC encode pool and
    /// the gRPC prefill pool beside their lists ([`EncodeColumns`]). A
    /// generation keeps two sets: the plain one, and with `hinted` the one
    /// of the requests whose references carry per-item hints, which the
    /// stage reads by a rule of its own for them.
    ///
    /// `offer` reads each worker's end of the encode handoff for a set on
    /// the first encode request that reads that set after the membership
    /// change, placed or refused, and every request of the set after it
    /// reads the kept columns. A worker states its end by its runtime, its labels
    /// and its role, which it holds from its construction (see
    /// [`Self::labels`]). The rule that reads an end stays with the encode
    /// stage, and the rule that reads ends into classes is the engine's. A
    /// gateway that starts no engine derives none.
    pub(crate) fn encode_columns(
        &self,
        hinted: bool,
        detailed: bool,
        offer: impl Fn(&dyn Worker) -> EncodeOffer,
    ) -> &EncodeColumns {
        let slot = usize::from(hinted) | (usize::from(detailed) << 1);
        self.encode_columns[slot].get_or_init(|| {
            let encoders = self.pool(RoutingPool::GrpcEncode);
            let prefills = self.pool(RoutingPool::GrpcPrefill);
            let offers = |pool: &WorkerSnapshot| -> Vec<EncodeOffer> {
                pool.iter().map(|worker| offer(worker.as_ref())).collect()
            };
            let (of_encoders, of_prefills) = (offers(encoders), offers(prefills));
            let classes = EncodeClasses::derive(
                members(encoders, &of_encoders),
                members(prefills, &of_prefills),
            );
            EncodeColumns {
                facts: classes.encoder_facts(&of_encoders),
                // One entry a prefill, whether or not a class stands.
                prefill_classes: (0..prefills.len())
                    .map(|at| classes.prefill_class(at))
                    .collect(),
                pushes: of_encoders
                    .iter()
                    .any(|offer| offer.handoff == EncodeHandoff::Push),
            }
        })
    }

    /// The cell the encode route lends Grand Central beside the rule it
    /// states for a request with items, under the cache partition demand
    /// of number `demand`. The rule reads what a worker holds from its
    /// construction and that demand alone, so its word of this
    /// generation's prefills and decodes is one a demand: the engine asks
    /// it at the first such request and keeps it here. A gateway that
    /// starts no engine fills none. A number that has no cell lends none:
    /// the engine then asks the rule ahead at every such request.
    pub(crate) fn encode_rule(&self, demand: usize) -> Option<&RuleCell> {
        self.encode_rules.get(demand)
    }

    /// The consistent-hash ring over the URLs of this generation's members,
    /// once it is filled ([`Self::fill_hash_ring`], [`Self::put_hash_ring`]).
    pub(crate) fn hash_ring(&self) -> Option<&Arc<HashRing>> {
        self.hash_ring.get()
    }

    /// Fills the ring cell, where it is empty, and answers its ring. The
    /// fill reconciles `kept`, the ring the gateway kept for the model, to
    /// these members, hashing only the URLs it does not hold; with none
    /// kept it builds the ring whole. A kept ring over these very members
    /// is taken as it is. A call that arrives during another's fill waits
    /// for it. Whatever ring `kept` is, the cell holds the ring of these
    /// members: `kept` saves hashing and decides nothing of the ring filled.
    pub(crate) fn fill_hash_ring(&self, kept: Option<Arc<HashRing>>) -> &Arc<HashRing> {
        self.hash_ring.get_or_init(|| {
            let urls = || self.all.iter().map(|worker| worker.url());
            match kept {
                Some(kept) if kept.is_over(urls()) => kept,
                Some(kept) => Arc::new(kept.updated(urls())),
                None => Arc::new(HashRing::new(urls())),
            }
        })
    }

    /// Puts `ring` into the ring cell where `listed` are these members'
    /// URLs in this list's order, as after a generation is published again
    /// over the same list. `ring` is the ring over `listed`
    /// ([`Self::listed_urls`] of the generation it was filled for), so it
    /// is then the ring of these members: a compare of the URLs, with
    /// nothing hashed. Any other ring is left out, and so is every ring
    /// once the cell is filled.
    pub(crate) fn put_hash_ring(&self, ring: &Arc<HashRing>, listed: &[Arc<str>]) {
        let same_list = listed.len() == self.all.len()
            && self
                .all
                .iter()
                .zip(listed)
                .all(|(worker, url)| &**url == worker.url());
        if same_list {
            // A fill that got there first put in a ring of the same content.
            let _ = self.hash_ring.set(Arc::clone(ring));
        }
    }

    /// These members' URLs in this list's order, kept beside `ring`, this
    /// generation's ring, for a later generation's [`Self::put_hash_ring`].
    /// A ring keeps an order of its own, so they are the ring's own list
    /// only where that is in this order, and a copy elsewhere.
    pub(crate) fn listed_urls(&self, ring: &HashRing) -> Arc<[Arc<str>]> {
        let urls = || self.all.iter().map(|worker| worker.url());
        if ring.is_over(urls()) {
            Arc::clone(ring.urls())
        } else {
            urls().map(Arc::<str>::from).collect()
        }
    }

    /// Whether the ring cell is filled, for the cases that say who filled it.
    #[cfg(test)]
    pub(crate) fn hash_ring_is_filled(&self) -> bool {
        self.hash_ring.get().is_some()
    }

    /// The compatible prefill/decode pairs of `wire` under `mode`: descriptor
    /// comparisons happen here, once per membership snapshot, never on the
    /// request path.
    pub(crate) fn pd_pairs(&self, wire: PdWire, mode: PdPairingMode) -> Arc<PdPairIndex> {
        self.pd_pairs[wire.index()][mode.index()]
            .get_or_init(|| {
                let (prefill, decode) = wire.pools();
                Arc::new(PdPairIndex::build(
                    Arc::clone(self.pool(prefill)),
                    Arc::clone(self.pool(decode)),
                    wire,
                    mode,
                ))
            })
            .clone()
    }

    /// The workers of `pool`, projected once per snapshot and borrowed from
    /// it: a length or membership read costs no refcount step. A caller that
    /// keeps the pool past the snapshot clones the `Arc` itself.
    pub(crate) fn pool(&self, pool: RoutingPool) -> &WorkerSnapshot {
        self.pools[pool.index()].get_or_init(|| {
            if self.all.iter().all(|worker| pool.matches(worker.as_ref())) {
                return Arc::clone(&self.all);
            }
            self.all
                .iter()
                .filter(|worker| pool.matches(worker.as_ref()))
                .cloned()
                .collect()
        })
    }

    /// The list of `pool` as Grand Central is lent it: the pool's own
    /// list ([`Self::pool`]) with the cell that stands beside it and what
    /// the gateway states of each worker ([`stated_facts`]). The engine
    /// keeps its value of the list in that cell from the list's first
    /// request on, and the value falls with this snapshot, as the list
    /// does: a membership change publishes the next one with none. A list
    /// of no workers is lent on with a cell of its request's own
    /// (`placed_by_engine`), so the cell here takes no value of it.
    ///
    /// The three are one [`PublishedList`], made at the list's first
    /// lending and read from one place at every later one: a lending reads
    /// no more than it did while the gateway stated no fact.
    pub(crate) fn lent(&self, pool: RoutingPool) -> LentList<'_> {
        self.lent[pool.index()]
            .get_or_init(|| {
                let workers = Arc::clone(self.pool(pool));
                let facts = stated_facts(&workers);
                PublishedList::stating(workers, facts)
            })
            .lent()
    }
}

/// Each worker of `pool` as the encode class rule reads it: its runtime by
/// name, and its end of the handoff at its place in `offers`.
fn members<'a>(
    pool: &'a [Arc<dyn Worker>],
    offers: &'a [EncodeOffer],
) -> impl Iterator<Item = EncodeMember<'a>> {
    pool.iter().zip(offers).map(|(worker, offer)| {
        EncodeMember::of(worker.metadata().spec.runtime_type.as_str(), offer)
    })
}

impl Deref for ModelWorkerSnapshot {
    type Target = [Arc<dyn Worker>];

    fn deref(&self) -> &Self::Target {
        &self.all
    }
}

/// The gateway's value of a generation: the members, and the cells that
/// keep what its routers derive from them.
impl Generation for ModelWorkerSnapshot {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self::new(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.all
    }
}

/// The registry as the gateway names it: its value of a membership
/// generation is the model snapshot that keeps the routers' projections.
/// The load monitor holds that registry. The registry is the worker crate's;
/// this name for it is the gateway's.
pub type WorkerRegistry = registry::WorkerRegistry<ModelWorkerSnapshot>;
/// The load monitor over that registry.
pub type WorkerMonitor = load::monitor::WorkerMonitor<ModelWorkerSnapshot>;

/// The routing readers. They are the gateway's, over the registry's readers
/// of a generation: a trait, because the registry is the worker crate's type
/// and an inherent impl stands only where its type is defined.
pub(crate) trait WorkerRegistryExt {
    /// Return a shared route-specific candidate snapshot for a model.
    ///
    /// The first lookup after a membership change builds the projection once;
    /// subsequent requests only clone the outer `Arc`. Dynamic availability is
    /// intentionally checked by the policy so health, circuit-breaker and
    /// overload changes never require rebuilding this snapshot. The wildcard
    /// model ID uses the global registry snapshot.
    fn get_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]>;

    /// Like [`Self::get_routing_pool`] but never widens to the global
    /// snapshot: the wildcard id resolves through the literal `"unknown"`
    /// model-index entry (untagged workers index there), yielding an empty
    /// slice when no such entry exists. The HTTP PD router uses this to keep
    /// its conditional wildcard fallback — untagged workers win when present,
    /// and only an empty entry widens to the global pool.
    fn get_model_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]>;

    /// One membership snapshot for a model (alias-aware), from which several
    /// role pools can be derived atomically: a PD/EPD selection must draw all
    /// its roles from a single generation, and two separate pool lookups could
    /// straddle a concurrent membership change.
    fn model_routing_snapshot(&self, model_id: &str) -> Option<Arc<ModelWorkerSnapshot>>;

    /// One membership snapshot for multi-role selection, with the wildcard
    /// model mapping to the global snapshot and an unknown model to a shared
    /// empty one.
    fn get_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot>;

    /// Return the immutable global membership snapshot used by routing paths
    /// whose model/provider filters are evaluated dynamically, and by the
    /// readiness recompute, which visits every worker: one pointer load while
    /// the fleet is stable, where an iteration of the worker map locks every
    /// shard.
    fn get_routing_workers(&self) -> Arc<[Arc<dyn Worker>]>;
}

/// No worker, for a model the registry does not hold.
const EMPTY_WORKERS: &[Arc<dyn Worker>] = &[];

impl WorkerRegistryExt for WorkerRegistry {
    fn get_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]> {
        if model_id == UNKNOWN_MODEL_ID {
            return Arc::clone(self.global_generation().pool(pool));
        }
        self.get_model_routing_pool(model_id, pool)
    }

    fn get_model_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]> {
        self.model_routing_snapshot(model_id).map_or_else(
            || Arc::from(EMPTY_WORKERS),
            |snapshot| Arc::clone(snapshot.pool(pool)),
        )
    }

    fn model_routing_snapshot(&self, model_id: &str) -> Option<Arc<ModelWorkerSnapshot>> {
        self.model_generation(model_id)
    }

    fn get_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot> {
        self.generation(model_id)
    }

    fn get_routing_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        Arc::clone(self.global_generation().members())
    }
}

#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
#[cfg(test)]
#[path = "../../../tests/unit/routers/common/snapshot/tests.rs"]
mod tests;
