//! The registry publishes the worker crate's routing pools with each
//! [`Generation`]. Routers share the pairs, window floors, labels and
//! hash ring they derive from it.

use std::{
    ops::Deref,
    sync::{Arc, OnceLock},
};

use openai_protocol::{worker::TagVocabulary, UNKNOWN_MODEL_ID};
use smg_grand_central::{
    engine::{EncodeClasses, EncodeMember, EncoderFacts, LentList, PublishedList, RuleCell},
    store::{EncodeHandoff, EncodeOffer},
};
pub(crate) use smg_worker::registry::RoutingPool;
use smg_worker::{
    identity::basic::Worker,
    load,
    pd::pairing::PdPairingMode,
    registry::{self, Generation, PublishedModelAlias, RoutingSnapshot},
};
use symphony::grammar::GrammarStart;

use crate::{
    endpoints::models::ServedModels,
    policies::hash_ring::HashRing,
    routers::{
        common::{
            pair_index::{PdPairIndex, PdWire},
            place_request::stated_facts,
        },
        grpc::multimodal::MediaFacts,
    },
};

type WorkerSnapshot = Arc<[Arc<dyn Worker>]>;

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
    /// Whether an encoder in this set takes a prepared input.
    pub(crate) prepared_input: bool,
}

/// How many spellings of a model keep their labels in one snapshot: its id
/// and its aliases, the names that reach it (`WorkerRegistry::model_generation`).
/// A fixed count, so what a client writes cannot grow it.
const KEPT_SPELLINGS: usize = 4;

/// Every role in a PD or EPD selection must come from one generation.
/// Two lookups could pair workers that never coexisted.
/// Alignment keeps the shared pools off the cache line that every request
/// writes when taking and dropping a handle.
#[derive(Debug)]
#[repr(align(128))]
pub struct ModelWorkerSnapshot {
    /// Shared with the pair indexes built from its pools.
    routing: Arc<RoutingSnapshot>,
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
    /// What the workers of this generation say together, each kept with
    /// the spelling of the model it was read for (see [`Self::labels`]).
    labels: [OnceLock<(Box<str>, ModelLabels)>; KEPT_SPELLINGS],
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
    /// What the model endpoints answer for a fleet, built as the fleet is
    /// published. A model's own generation holds none.
    served_models: Option<Arc<ServedModels>>,
}

impl ModelWorkerSnapshot {
    fn new(all: WorkerSnapshot) -> Self {
        Self::from_routing(Arc::new(RoutingSnapshot::of(all)))
    }

    fn from_routing(routing: Arc<RoutingSnapshot>) -> Self {
        Self {
            routing,
            lent: std::array::from_fn(|_| OnceLock::new()),
            pd_pairs: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            window_floors: std::array::from_fn(|_| OnceLock::new()),
            labels: std::array::from_fn(|_| OnceLock::new()),
            media: OnceLock::new(),
            encode_columns: std::array::from_fn(|_| OnceLock::new()),
            encode_rules: std::array::from_fn(|_| RuleCell::new()),
            hash_ring: OnceLock::new(),
            body_facts: OnceLock::new(),
            served_models: None,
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
    /// spelled, one cell each: a cell is set once, so a spelling finds its
    /// answers in the first cell it took. `None` for a spelling past
    /// [`KEPT_SPELLINGS`], and for a snapshot without a worker (the one
    /// every unknown model shares keeps no client's model id): the caller
    /// then reads the workers itself.
    pub(crate) fn labels(
        &self,
        model_id: &str,
        read: impl Fn(&[Arc<dyn Worker>]) -> ModelLabels,
    ) -> Option<&ModelLabels> {
        if self.is_empty() {
            return None;
        }
        self.labels.iter().find_map(|cell| {
            let (spelling, labels) = cell.get_or_init(|| (model_id.into(), read(self)));
            (**spelling == *model_id).then_some(labels)
        })
    }

    /// What the media gates read from the snapshot's workers together:
    /// `read` reads them on the first media request after the membership
    /// change, every request after it reads the kept answers. They hang on
    /// the workers' labels, connection modes and engines, which a worker
    /// holds from its construction (see [`Self::labels`]), and on no model
    /// id as spelled, so one snapshot keeps one value. The rules stay with
    /// the media gates.
    pub(crate) fn media(&self, read: impl FnOnce(&[Arc<dyn Worker>]) -> MediaFacts) -> &MediaFacts {
        self.media.get_or_init(|| read(self))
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
            let facts: Box<[EncoderFacts]> = classes.encoder_facts(&of_encoders);
            let prepared_input = facts
                .iter()
                .any(|of| of.handoff == EncodeHandoff::PreparedInput);
            EncodeColumns {
                facts,
                // One entry a prefill, whether or not a class stands.
                prefill_classes: (0..prefills.len())
                    .map(|at| classes.prefill_class(at))
                    .collect(),
                pushes: of_encoders
                    .iter()
                    .any(|offer| offer.handoff == EncodeHandoff::Push),
                prepared_input,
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
            let urls = || self.iter().map(|worker| worker.url());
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
        let same_list = listed.len() == self.len()
            && self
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
        let urls = || self.iter().map(|worker| worker.url());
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
            .get_or_init(|| Arc::new(PdPairIndex::of(Arc::clone(&self.routing), wire, mode)))
            .clone()
    }

    pub(crate) fn routing(&self) -> &RoutingSnapshot {
        &self.routing
    }

    pub(crate) fn pool(&self, pool: RoutingPool) -> &WorkerSnapshot {
        self.routing.pool(pool)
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
                let summary = self.routing.pool_summary(pool).cloned();
                PublishedList::stating_with_summary(workers, facts, summary)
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
        self.routing.members()
    }
}

impl Generation for ModelWorkerSnapshot {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self::new(members)
    }

    fn of_fleet(
        members: &Arc<[Arc<dyn Worker>]>,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<Self> {
        let mut fleet = Self::new(Arc::clone(members));
        fleet.served_models = Some(Arc::new(ServedModels::of(members, &aliases())));
        Some(fleet)
    }

    fn again(&self) -> Self {
        Self::from_routing(Arc::clone(&self.routing))
    }

    /// The members, their cards and the aliases stand, and with them what the
    /// model endpoints answer: no worker is read again.
    fn again_fleet(&self, _aliases: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self> {
        let mut fleet = self.again();
        fleet.served_models.clone_from(&self.served_models);
        Some(fleet)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        self.routing.members()
    }
}

/// The worker registry shared by the gateway and its load monitor.
pub type WorkerRegistry = registry::WorkerRegistry<ModelWorkerSnapshot>;
/// The load monitor over that registry.
pub type WorkerMonitor = load::monitor::WorkerMonitor<ModelWorkerSnapshot>;

/// Gateway lookups on the worker registry's published generations.
pub(crate) trait WorkerRegistryExt {
    /// Clone the published pool's `Arc`, using the fleet for the wildcard.
    /// Policies check live health, circuit breakers and overload.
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

    /// Like [`Self::get_routing_snapshot`], consulting `model_index` only so a
    /// pre-resolved request fails explicitly if its canonical model disappears.
    fn get_canonical_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot>;

    /// The fleet list for dynamic filtering and readiness, already published
    /// even on the first read after a membership change.
    fn get_routing_workers(&self) -> Arc<[Arc<dyn Worker>]>;

    /// What `GET /v1/models` and `GET /v1/models/{id}` answer for the
    /// published fleet: one handle, with no worker and no registry map read.
    /// It keeps no worker and no generation alive.
    fn served_models(&self) -> Arc<ServedModels>;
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

    fn get_canonical_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot> {
        self.canonical_generation(model_id)
    }

    fn get_routing_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        Arc::clone(self.global_generation().members())
    }

    fn served_models(&self) -> Arc<ServedModels> {
        // A registry that never published a fleet holds a generation of no worker.
        let fleet = self.global_generation().served_models.clone();
        fleet.unwrap_or_else(|| Arc::new(ServedModels::of(&[], &[])))
    }
}

#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
#[cfg(test)]
#[path = "../../../tests/unit/routers/common/snapshot/tests.rs"]
mod tests;
