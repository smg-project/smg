use std::{
    ops::Deref,
    sync::{Arc, OnceLock, Weak},
};

use openai_protocol::{worker::TagVocabulary, UNKNOWN_MODEL_ID};
use smg_grand_central::{
    engine::{
        EncodeClasses, EncodeMember, EncoderFacts, LentList, ModelLists, Phase, PublishedList,
        RuleCell,
    },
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
    engine_host::hash_ring::HashRing,
    policies::PolicyRegistry,
    routers::{
        common::{
            pair_index::{PdPairIndex, PdWire},
            place_request::stated_facts,
        },
        factory::{router_ids, RouterId},
        grpc::multimodal::MediaFacts,
        http::pd_router::PDRouter,
    },
};

type WorkerSnapshot = Arc<[Arc<dyn Worker>]>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowFloor {
    pub(crate) budget: Option<u32>,
    pub(crate) prefill: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelLabels {
    pub(crate) tool_parser: Option<String>,
    pub(crate) reasoning_parser: Option<String>,
    pub(crate) grammar_start: GrammarStart,
    pub(crate) vocabulary: TagVocabulary,
    pub(crate) table: Option<symphony::formats::Table>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BodyFacts {
    pub(crate) aliased: bool,
    pub(crate) mutates: bool,
}

#[derive(Debug)]
pub(crate) struct EncodeColumns {
    pub(crate) facts: Box<[EncoderFacts]>,
    pub(crate) prefill_classes: Box<[u32]>,
    pub(crate) pushes: bool,
    pub(crate) prepared_input: bool,
}

const KEPT_SPELLINGS: usize = 4;

/// Every role in a PD or EPD selection must come from one generation; two lookups could pair
/// workers that never coexisted. Alignment keeps the pools off the cache line every request writes.
#[derive(Debug)]
#[repr(align(128))]
pub struct ModelWorkerSnapshot {
    routing: Arc<RoutingSnapshot>,
    lent: [OnceLock<PublishedList>; RoutingPool::COUNT],
    pd_pairs: [[OnceLock<Arc<PdPairIndex>>; PdPairingMode::COUNT]; PdWire::COUNT],
    window_floors: [OnceLock<(Box<str>, WindowFloor)>; RoutingPool::COUNT],
    labels: [OnceLock<(Box<str>, ModelLabels)>; KEPT_SPELLINGS],
    media: OnceLock<MediaFacts>,
    encode_columns: [OnceLock<EncodeColumns>; 4],
    encode_rules: [RuleCell; 4],
    hash_ring: OnceLock<Arc<HashRing>>,
    body_facts: OnceLock<Option<BodyFacts>>,
    /// Published model entries for fleet generations; `None` on per-model generations.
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

    /// Kept with the model id as spelled, since another spelling can read other cards' windows.
    /// `None` for another spelling over a nonempty pool: the caller then asks the workers.
    pub(crate) fn window_floor(
        &self,
        pool: RoutingPool,
        model_id: &str,
        read: impl FnOnce(&[Arc<dyn Worker>]) -> WindowFloor,
    ) -> Option<WindowFloor> {
        let workers = self.pool(pool);
        if workers.is_empty() {
            // The snapshot shared by every unknown model keeps no client's model id.
            return Some(WindowFloor::default());
        }
        let (spelling, floor) =
            self.window_floors[pool.index()].get_or_init(|| (model_id.into(), read(workers)));
        (**spelling == *model_id).then_some(*floor)
    }

    pub(crate) fn cached_floor(&self, pool: RoutingPool, model: &str) -> Option<WindowFloor> {
        let (s, f) = self.window_floors[pool.index()].get()?;
        (**s == *model).then_some(*f)
    }

    /// `None` for a spelling past [`KEPT_SPELLINGS`] and for a snapshot without a worker: the
    /// caller then reads the workers itself.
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

    pub(crate) fn media(&self, read: impl FnOnce(&[Arc<dyn Worker>]) -> MediaFacts) -> &MediaFacts {
        self.media.get_or_init(|| read(self))
    }

    /// A worker of a non-built-in type may change an answer, so `read` says `None` for its pool and
    /// the caller then reads that pool itself at every decision.
    pub(crate) fn body_facts(
        &self,
        read: impl FnOnce(&[Arc<dyn Worker>]) -> Option<BodyFacts>,
    ) -> Option<BodyFacts> {
        *self
            .body_facts
            .get_or_init(|| read(self.pool(RoutingPool::HttpRegular)))
    }

    /// Filled once a generation for each `(hinted, detailed)` by its first caller, so `offer`
    /// may read only what a worker holds from its construction and those two flags.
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

    pub(crate) fn encode_rule(&self, demand: usize) -> Option<&RuleCell> {
        self.encode_rules.get(demand)
    }

    pub(crate) fn hash_ring(&self) -> Option<&Arc<HashRing>> {
        self.hash_ring.get()
    }

    /// `kept` only saves hashing: the cell always holds the ring of these members. A call that
    /// arrives during another's fill waits for it.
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

    /// `ring` must be the ring over `listed` (the `listed_urls` of the generation it was filled
    /// for).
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

    pub(crate) fn listed_urls(&self, ring: &HashRing) -> Arc<[Arc<str>]> {
        let urls = || self.iter().map(|worker| worker.url());
        if ring.is_over(urls()) {
            Arc::clone(ring.urls())
        } else {
            urls().map(Arc::<str>::from).collect()
        }
    }

    #[cfg(test)]
    pub(crate) fn hash_ring_is_filled(&self) -> bool {
        self.hash_ring.get().is_some()
    }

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

    pub(crate) fn lent(&self, pool: RoutingPool) -> LentList<'_> {
        self.lent[pool.index()]
            .get_or_init(|| {
                let workers = Arc::clone(self.pool(pool));
                let facts = stated_facts(&workers);
                let summary = self.routing.pool_summary(pool).cloned();
                let index = self.routing.pool_member_index(pool).cloned();
                PublishedList::stating_with_summary(workers, facts, summary)
                    .with_member_index(index)
            })
            .lent()
    }
}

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
        let mut fleet =
            Self::from_routing(Arc::new(RoutingSnapshot::of_fleet(Arc::clone(members))));
        fleet.served_models = Some(Arc::new(ServedModels::of(members, &aliases())));
        Some(fleet)
    }

    fn again(&self) -> Self {
        Self::from_routing(Arc::clone(&self.routing))
    }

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
/// The load monitor over a [`WorkerRegistry`].
pub type WorkerMonitor = load::monitor::WorkerMonitor<ModelWorkerSnapshot>;

pub(crate) trait WorkerRegistryExt {
    /// Policies check live health, circuit breakers and overload.
    fn get_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]>;

    /// Never widens to the global snapshot: the wildcard resolves through the literal `"unknown"`
    /// model-index entry, empty when no such entry exists.
    fn get_model_routing_pool(&self, model_id: &str, pool: RoutingPool) -> Arc<[Arc<dyn Worker>]>;

    fn model_routing_snapshot(&self, model_id: &str) -> Option<Arc<ModelWorkerSnapshot>>;

    fn get_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot>;

    fn get_canonical_routing_snapshot(&self, model_id: &str) -> Arc<ModelWorkerSnapshot>;

    fn get_routing_workers(&self) -> Arc<[Arc<dyn Worker>]>;

    /// Published model entries for `/v1/models` and `/v1/models/{id}`; pins no worker.
    fn served_models(&self) -> Arc<ServedModels>;
}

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

/// The lists that this gateway's requests lend, for the engine's upkeep. Last, the one router that
/// is mounted; `None` where one of each kind is.
#[derive(Debug)]
pub(crate) struct RegistryLists(
    pub(crate) Arc<WorkerRegistry>,
    pub(crate) Weak<PolicyRegistry>,
    pub(crate) Option<RouterId>,
);

impl ModelLists for RegistryLists {
    fn lists_of(&self, _: &str, _: &mut dyn FnMut(LentList<'_>)) {}

    fn pools_of(&self, model: &str, hand: &mut dyn FnMut(Phase, &[LentList<'_>])) {
        use router_ids::{GRPC_EPD, GRPC_PD, GRPC_REGULAR, HTTP_PD, HTTP_REGULAR};
        use RoutingPool::{GrpcEncode, GrpcPipelineRegular, HttpRegular};
        let Self(registry, policies, only) = self;
        let snapshot = registry.get_canonical_routing_snapshot(model);
        // Nobody serves it. The name can be another model's alias now, which the pairs' look-up takes.
        if snapshot.is_empty() {
            return;
        }
        let stands = |pool| !snapshot.pool(pool).is_empty();
        let mounted = |router| only.as_ref().is_none_or(|only| *only == router);
        let routers = [HTTP_REGULAR, GRPC_REGULAR];
        for (pool, router) in [HttpRegular, GrpcPipelineRegular].into_iter().zip(routers) {
            if stands(pool) && mounted(router) {
                hand(Phase::Single, &[snapshot.lent(pool)]);
            }
        }
        let policies = policies.upgrade();
        let mode = policies.map_or_else(Default::default, |of| of.pd_pairing_mode());
        let http = PDRouter::pairs_of(registry, mode, model);
        let grpc = snapshot.pd_pairs(PdWire::Grpc, mode);
        // The routers refuse half a pair ahead of the engine.
        if mounted(HTTP_PD) && http.can_pair() {
            hand(Phase::Prefill, &http.lent().0);
        }
        if (mounted(GRPC_PD) || mounted(GRPC_EPD)) && grpc.can_pair() {
            let ([prefills, decodes], _) = grpc.lent();
            let pools = [prefills, decodes, snapshot.lent(GrpcEncode)];
            let encodes = mounted(GRPC_EPD) && stands(GrpcEncode);
            hand(Phase::Prefill, &pools[..2 + usize::from(encodes)]);
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
#[cfg(test)]
#[path = "../../../tests/unit/routers/common/snapshot/tests.rs"]
mod tests;
