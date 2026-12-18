//! Static routing pools and adapter counts for one membership generation.

use std::{fmt, sync::Arc};

use rustc_hash::{FxHashMap, FxHashSet};

use super::{ConnectionMode, Generation, RuntimeType, Worker, WorkerType};
use crate::{
    inference_pool::{is_inference_pool_spec, InferencePoolKey, INFERENCE_POOL_LABEL},
    model_card::ModelCard,
    worker::ProviderType,
    UNKNOWN_MODEL_ID,
};

type Workers = Arc<[Arc<dyn Worker>]>;

/// A worker's runtime and transport.
type Wire = (RuntimeType, ConnectionMode);

/// A pool's workers by base URL: each engine's ranks.
type RanksByUrl = FxHashMap<Box<str>, Box<[Arc<dyn Worker>]>>;

/// Whether `worker` shows a model `pick` takes: one of its cards, or its
/// primary model, under which a request that names no model is placed even
/// where its cards leave that model out.
pub(super) fn any_model_shown(worker: &dyn Worker, pick: &mut dyn FnMut(&str) -> bool) -> bool {
    worker.any_model(&mut |card| pick(&card.id)) || pick(worker.model_id())
}

/// Transport and role determine one pool. External providers also belong to `External`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutingPool {
    HttpRegular,
    GrpcPipelineRegular,
    GrpcPrefill,
    GrpcDecode,
    GrpcEncode,
    HttpPrefill,
    HttpDecode,
    External,
}

impl RoutingPool {
    pub const COUNT: usize = Self::External as usize + 1;

    pub const fn index(self) -> usize {
        self as usize
    }

    fn of(worker: &dyn Worker, runtime: RuntimeType) -> Option<Self> {
        use ConnectionMode::{Grpc, Http, Zmq};
        use WorkerType::{Decode, Encode, Prefill, Regular};

        Some(match (*worker.worker_type(), *worker.connection_mode()) {
            (Regular, Http) => Self::HttpRegular,
            (Regular, Grpc | Zmq) => Self::GrpcPipelineRegular,
            (Prefill, Http) => Self::HttpPrefill,
            (Decode, Http) => Self::HttpDecode,
            (Encode, Http) => return None,
            // Only TokenSpeed's ZMQ wire carries the disaggregation rendezvous.
            (_, Zmq) if runtime != RuntimeType::TokenSpeed => return None,
            (Prefill, Grpc | Zmq) => Self::GrpcPrefill,
            (Decode, Grpc | Zmq) => Self::GrpcDecode,
            (Encode, Grpc | Zmq) => Self::GrpcEncode,
        })
    }

    pub fn matches(self, worker: &dyn Worker) -> bool {
        let runtime = worker.metadata().spec.runtime_type;
        match self {
            Self::External => runtime == RuntimeType::External,
            _ => Self::of(worker, runtime) == Some(self),
        }
    }
}

/// IGW weights regular families. A single router recognizes adapters on every role.
#[derive(Debug, Default)]
pub struct InferencePoolCounts {
    http: usize,
    grpc: usize,
    sglang_grpc_regular: usize,
    has_sglang_grpc: bool,
    model: Option<String>,
    multiple_models: bool,
}

impl InferencePoolCounts {
    fn add(&mut self, worker: &dyn Worker, pool: Option<RoutingPool>, sglang_grpc: bool) {
        self.has_sglang_grpc |= sglang_grpc;
        match pool {
            Some(RoutingPool::HttpRegular) => self.http += 1,
            Some(RoutingPool::GrpcPipelineRegular) => {
                self.grpc += 1;
                self.sglang_grpc_regular += usize::from(sglang_grpc);
            }
            _ => {}
        }
        if !self.multiple_models {
            let mut has_card = false;
            let mut second = |id: &str| {
                id != UNKNOWN_MODEL_ID && self.model.get_or_insert_with(|| id.to_owned()) != id
            };
            self.multiple_models = worker.any_model(&mut |card| {
                has_card = true;
                second(&card.id)
            }) || (!has_card && second(worker.model_id()));
        }
    }

    pub fn http(&self) -> usize {
        self.http
    }

    pub fn grpc(&self) -> usize {
        self.grpc
    }

    pub fn sglang_grpc_regular(&self) -> usize {
        self.sglang_grpc_regular
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.has_sglang_grpc
    }

    pub fn multiple_models(&self) -> bool {
        self.multiple_models
    }

    pub fn sole_model(&self) -> Option<&str> {
        self.model.as_deref().filter(|_| !self.multiple_models)
    }
}

/// External workers grouped under the provider they reach.
type ProviderWorkers = (Option<ProviderType>, Box<[Arc<dyn Worker>]>);

/// Self-hosted cards and resolved aliases for `/v1/models` and `/v1/models/{id}`,
/// merged local-first registration inventory for `include_external=true`, and
/// external workers grouped by reached provider for BYOK upstream discovery.
/// Published only with fleet generations (`WorkerRegistry::global_generation`).
#[derive(Debug, Default)]
pub struct ServedCards {
    listed: Box<[ModelCard]>,
    by_name: FxHashMap<String, usize>,
    inventory: Box<[ModelCard]>,
    external_by_provider: Box<[ProviderWorkers]>,
}

impl ServedCards {
    fn of(members: &Workers, aliases: &[(String, Arc<str>)]) -> Self {
        let mut by_name = FxHashMap::<String, usize>::default();
        let mut canonical = Vec::<ModelCard>::new();
        let mut ext_seen = FxHashSet::<&str>::default();
        let mut external = Vec::<ModelCard>::new();
        let mut ext_by_provider = Vec::<(Option<ProviderType>, Vec<Arc<dyn Worker>>)>::new();
        let mut registered = FxHashSet::<&str>::default();
        let mut declared = FxHashSet::<(&str, &str)>::default();
        let mut live_declared = FxHashSet::<(String, String)>::default();
        let track_aliases = !aliases.is_empty();

        for worker in members.iter() {
            let spec = &worker.metadata().spec;
            if track_aliases {
                for card in spec.models.iter() {
                    registered.insert(card.id.as_str());
                    if spec.runtime_type != RuntimeType::External {
                        for alias in &card.aliases {
                            declared.insert((alias.as_str(), card.id.as_str()));
                        }
                    }
                }
            }
            if spec.runtime_type == RuntimeType::External {
                let provider = spec.reached_provider();
                if let Some((_, group)) = ext_by_provider.iter_mut().find(|(p, _)| *p == provider) {
                    group.push(Arc::clone(worker));
                } else {
                    ext_by_provider.push((provider.clone(), vec![Arc::clone(worker)]));
                }
                for card in spec.models.iter() {
                    if ext_seen.insert(card.id.as_str()) {
                        let mut copy = card.clone();
                        if copy.provider.is_none() {
                            copy.provider.clone_from(&provider);
                        }
                        external.push(copy);
                    }
                }
            } else {
                worker.any_model(&mut |card| {
                    if track_aliases && !card.aliases.is_empty() {
                        for alias in &card.aliases {
                            live_declared.insert((alias.clone(), card.id.clone()));
                        }
                    }
                    if !by_name.contains_key(card.id.as_str()) {
                        by_name.insert(card.id.clone(), canonical.len());
                        canonical.push(card.clone());
                    }
                    false
                });
            }
        }

        let mut active_alias_names = FxHashSet::<&str>::default();
        let mut active_aliases = Vec::<(&str, &str)>::new();
        if track_aliases {
            for (alias, target) in aliases {
                let alias = alias.as_str();
                let target = target.as_ref();
                if alias == UNKNOWN_MODEL_ID || registered.contains(alias) {
                    continue;
                }
                let claimed = declared.contains(&(alias, target))
                    || (!live_declared.is_empty()
                        && live_declared.contains(&(alias.to_owned(), target.to_owned())));
                if claimed && active_alias_names.insert(alias) {
                    active_aliases.push((alias, target));
                }
            }
        }

        // Registered aliases outrank refresh-only self-hosted cards, matching
        // `resolve_model_alias` precedence on the routing path.
        if !active_alias_names.is_empty() {
            canonical.retain(|card| !active_alias_names.contains(card.id.as_str()));
        }

        canonical.sort_by(|a, b| a.id.cmp(&b.id));
        by_name.clear();
        for (idx, card) in canonical.iter().enumerate() {
            by_name.insert(card.id.clone(), idx);
        }

        if !active_aliases.is_empty() && !canonical.is_empty() {
            let mut aliases_by_target: Vec<Vec<&str>> = vec![Vec::new(); canonical.len()];
            for (alias, target) in active_aliases {
                if let Some(&target_idx) = by_name.get(target) {
                    aliases_by_target[target_idx].push(alias);
                }
            }

            let mut alias_cards = Vec::new();
            for (idx, card) in canonical.iter_mut().enumerate() {
                let names = &aliases_by_target[idx];
                if names.is_empty() {
                    continue;
                }
                // Move `aliases` out while cloning so N aliases cost O(N), not O(N^2).
                let own = std::mem::take(&mut card.aliases);
                for &alias in names {
                    by_name.insert(alias.to_owned(), idx);
                    let mut entry = card.clone();
                    alias.clone_into(&mut entry.id);
                    alias_cards.push(entry);
                }
                card.aliases = own;
            }
            alias_cards.sort_by(|a, b| a.id.cmp(&b.id));
            canonical.extend(alias_cards);
        }

        let mut inventory = Vec::with_capacity(canonical.len() + external.len());
        inventory.extend_from_slice(&canonical);
        inventory.extend(external);
        inventory.sort_by(|a, b| a.id.cmp(&b.id));
        inventory.dedup_by(|a, b| a.id == b.id);

        let external_by_provider = ext_by_provider
            .into_iter()
            .map(|(provider, workers)| (provider, workers.into_boxed_slice()))
            .collect();

        Self {
            listed: canonical.into_boxed_slice(),
            by_name,
            inventory: inventory.into_boxed_slice(),
            external_by_provider,
        }
    }

    /// Pre-sorted listing slice: canonical self-hosted cards by id, then
    /// resolved self-hosted alias cards by id.
    pub fn listed(&self) -> &[ModelCard] {
        &self.listed
    }

    /// Canonical self-hosted card for `name` (canonical id or resolved alias).
    pub fn card(&self, name: &str) -> Option<&ModelCard> {
        let &at = self.by_name.get(name)?;
        self.listed.get(at)
    }

    /// Pre-sorted local-first registration inventory (`include_external=true`):
    /// self-hosted cards and aliases merged with external registration cards,
    /// deduplicated by id with local cards winning collisions.
    pub fn inventory(&self) -> &[ModelCard] {
        &self.inventory
    }

    /// Healthy external worker URLs whose reached provider `wanted` accepts.
    /// Reads live `is_healthy()` because status transitions do not rebuild
    /// routing snapshots.
    pub fn healthy_external_urls<'a>(
        &'a self,
        mut wanted: impl FnMut(Option<&ProviderType>) -> bool + 'a,
    ) -> impl Iterator<Item = &'a str> + 'a {
        self.external_by_provider
            .iter()
            .filter(move |(provider, _)| wanted(provider.as_ref()))
            .flat_map(|(_, workers)| workers.iter())
            .filter(|worker| worker.is_healthy())
            .map(|worker| worker.url())
    }
}

/// The registry builds the lists and their counts together, before any request can read them.
pub struct RoutingSnapshot {
    members: Workers,
    pools: [Workers; RoutingPool::COUNT],
    on_wire: FxHashMap<(RoutingPool, Wire), Workers>,
    ranks: [RanksByUrl; RoutingPool::COUNT],
    empty: Workers,
    sglang_grpc: [usize; RoutingPool::COUNT],
    scoped: FxHashMap<InferencePoolKey, InferencePoolCounts>,
    several_models: bool,
    served_cards: Option<Box<ServedCards>>,
}

/// The indexes are left out: they repeat the members, and the base URLs keyed
/// raw would show what a worker's own `Debug` redacts.
impl fmt::Debug for RoutingSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoutingSnapshot")
            .field("members", &self.members)
            .field("pools", &self.pools)
            .field("sglang_grpc", &self.sglang_grpc)
            .field("scoped", &self.scoped)
            .field("several_models", &self.several_models)
            .finish_non_exhaustive()
    }
}

impl Generation for RoutingSnapshot {
    fn of(members: Workers) -> Self {
        Self::build(members, None)
    }

    fn of_fleet(members: Workers, aliases: &[(String, Arc<str>)]) -> Self {
        let served_cards = Some(Box::new(ServedCards::of(&members, aliases)));
        Self::build(members, served_cards)
    }

    fn members(&self) -> &Workers {
        &self.members
    }
}

impl RoutingSnapshot {
    fn build(members: Workers, served_cards: Option<Box<ServedCards>>) -> Self {
        let mut pools: [Vec<_>; RoutingPool::COUNT] = Default::default();
        let mut parts = FxHashMap::<(RoutingPool, Wire), Vec<_>>::default();
        let mut ranks: [FxHashMap<&str, Vec<_>>; RoutingPool::COUNT] = Default::default();
        let mut sglang_grpc = [0; RoutingPool::COUNT];
        let mut scoped = FxHashMap::<&str, InferencePoolCounts>::default();
        for worker in members.iter() {
            let spec = &worker.metadata().spec;
            let pool = RoutingPool::of(worker.as_ref(), spec.runtime_type);
            let wire = Self::wire_of(worker.as_ref());
            let adapter = wire == (RuntimeType::Sglang, ConnectionMode::Grpc);
            let external = spec.runtime_type == RuntimeType::External;
            for pool in pool
                .into_iter()
                .chain(external.then_some(RoutingPool::External))
            {
                pools[pool.index()].push(worker);
                parts.entry((pool, wire)).or_default().push(worker);
                ranks[pool.index()]
                    .entry(worker.base_url())
                    .or_default()
                    .push(worker);
            }
            if let Some(pool) = pool {
                sglang_grpc[pool.index()] += usize::from(adapter);
            }
            if !external && is_inference_pool_spec(spec) {
                if let Some(label) = spec.labels.get(INFERENCE_POOL_LABEL) {
                    scoped
                        .entry(label)
                        .or_default()
                        .add(worker.as_ref(), pool, adapter);
                }
            }
        }
        let scoped = scoped
            .into_iter()
            .filter_map(|(label, counts)| Some((InferencePoolKey::parse(label).ok()?, counts)))
            .collect();
        // A reader may keep state on a pool list until it drops, so none outlives its generation.
        let empty: Workers = Arc::from([]);
        let part_of = |part: Vec<&Arc<dyn Worker>>, whole: &Workers| {
            if part.len() == whole.len() {
                Arc::clone(whole)
            } else if part.is_empty() {
                Arc::clone(&empty)
            } else {
                part.into_iter().cloned().collect()
            }
        };
        let pools = pools.map(|pool| part_of(pool, &members));
        let on_wire = parts
            .into_iter()
            .map(|((pool, wire), part)| ((pool, wire), part_of(part, &pools[pool.index()])))
            .collect();
        let ranks = ranks.map(|engines| {
            engines
                .into_iter()
                .map(|(url, ranks)| (url.into(), ranks.into_iter().cloned().collect()))
                .collect()
        });
        let mut first = None;
        let several_models = members.iter().any(|worker| {
            any_model_shown(worker.as_ref(), &mut |model_id| {
                *first.get_or_insert_with(|| model_id.to_owned()) != model_id
            })
        });
        Self {
            members,
            pools,
            on_wire,
            ranks,
            empty,
            sglang_grpc,
            scoped,
            several_models,
            served_cards,
        }
    }

    pub fn pool(&self, pool: RoutingPool) -> &Workers {
        &self.pools[pool.index()]
    }

    /// The part of `pool` on `runtime` over `connection`, in the pool's
    /// order: the pool's own list where all of it is on that wire.
    pub fn pool_on(
        &self,
        pool: RoutingPool,
        runtime: RuntimeType,
        connection: ConnectionMode,
    ) -> &Workers {
        self.on_wire
            .get(&(pool, (runtime, connection)))
            .unwrap_or(&self.empty)
    }

    /// The wire [`Self::pool_on`] files `worker` under: its runtime and
    /// its transport.
    pub fn wire_of(worker: &dyn Worker) -> (RuntimeType, ConnectionMode) {
        (
            worker.metadata().spec.runtime_type,
            *worker.connection_mode(),
        )
    }

    /// The workers of `pool` at `base_url`, each rank of a data-parallel
    /// engine, in the pool's order.
    pub fn ranks_at(&self, pool: RoutingPool, base_url: &str) -> &[Arc<dyn Worker>] {
        self.ranks[pool.index()]
            .get(base_url)
            .map_or(&[][..], |ranks| &**ranks)
    }

    pub fn sglang_grpc_count(&self, pool: RoutingPool) -> usize {
        self.sglang_grpc[pool.index()]
    }

    pub fn has_sglang_grpc(&self) -> bool {
        self.sglang_grpc != [0; RoutingPool::COUNT]
    }

    pub fn inference_pool(&self, key: &InferencePoolKey) -> Option<&InferencePoolCounts> {
        self.scoped.get(key)
    }

    /// Whether the members show more than one model, untagged ones
    /// `unknown`. A reader that places by the fleet's sole model asks the
    /// fleet it places over, not a count kept beside it.
    pub fn several_models(&self) -> bool {
        self.several_models
    }

    /// Served model cards and resolved aliases on a fleet generation
    /// (`WorkerRegistry::global_generation`), or `None` on a per-model generation.
    pub fn served_cards(&self) -> Option<&ServedCards> {
        self.served_cards.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model_card::ModelCard, registry::WorkerRegistry, test_support::BasicWorkerBuilder,
        worker::WorkerStatus, UNKNOWN_MODEL_ID,
    };

    #[test]
    fn a_removal_cannot_publish_ahead_of_a_join_already_in_the_map() {
        use std::{cell::RefCell, sync::mpsc, thread};

        type Pause = (mpsc::Sender<()>, mpsc::Receiver<()>);
        thread_local! {
            static PAUSE: RefCell<Option<Pause>> = const { RefCell::new(None) };
        }

        #[derive(Debug)]
        struct Paused(RoutingSnapshot);

        impl Generation for Paused {
            fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
                if members.len() == 2 {
                    if let Some((entered, resume)) = PAUSE.take() {
                        entered.send(()).expect("join visible");
                        resume.recv().expect("resume join");
                    }
                }
                Self(RoutingSnapshot::of(members))
            }

            fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
                self.0.members()
            }
        }

        let registry = WorkerRegistry::<Paused>::new();
        let regular = |url, model| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            )
        };
        let first = registry
            .register(regular("grpc://old:1", UNKNOWN_MODEL_ID))
            .expect("first");
        let count = || {
            registry
                .global_generation()
                .0
                .sglang_grpc_count(RoutingPool::GrpcPipelineRegular)
        };
        let (entered, visible) = mpsc::channel();
        thread::scope(|threads| {
            let (resume, paused) = mpsc::channel();
            let workers = &registry;
            threads.spawn(move || {
                PAUSE.set(Some((entered, paused)));
                workers
                    .register(regular("grpc://new:1", "other"))
                    .expect("new");
            });
            visible.recv().expect("the join publishes both workers");
            assert!(registry.get_by_url("grpc://new:1").is_some());
            let (removing, started) = mpsc::channel();
            threads.spawn(move || {
                workers
                    .remove_if(&first, |_| {
                        removing.send(()).expect("remove started");
                        true
                    })
                    .expect("removed");
            });
            started.recv().expect("removal attempted");
            assert!(registry.global_routing_update.try_lock().is_none());
            assert_eq!(count(), 1);
            resume.send(()).expect("resume");
        });
        assert_eq!(count(), 1);
        assert_eq!(
            registry.global_generation().members()[0].url(),
            "grpc://new:1"
        );
    }

    #[test]
    fn every_pool_falls_with_its_generation() {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://a:1").build());
        let snapshot = RoutingSnapshot::of(Arc::from([worker]));
        let pools = [
            RoutingPool::HttpRegular,
            RoutingPool::GrpcPipelineRegular,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
            RoutingPool::GrpcEncode,
            RoutingPool::HttpPrefill,
            RoutingPool::HttpDecode,
            RoutingPool::External,
        ]
        .map(|pool| (pool, Arc::downgrade(snapshot.pool(pool))));
        drop(snapshot);
        for (pool, list) in pools {
            assert_eq!(list.strong_count(), 0, "{pool:?}");
        }
    }

    #[test]
    fn a_generation_indexes_its_ranks_by_base_url_and_its_pools_by_wire() {
        let worker = |url: &str, runtime, connection, rank| -> Arc<dyn Worker> {
            let builder = BasicWorkerBuilder::new(url)
                .runtime_type(runtime)
                .connection_mode(connection);
            Arc::new(match rank {
                Some(rank) => builder.dp_config(rank, 2).build(),
                None => builder.build(),
            })
        };
        let (grpc, http) = (ConnectionMode::Grpc, ConnectionMode::Http);
        let members: Workers = Arc::from([
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(0)),
            worker("http://a:1", RuntimeType::Sglang, grpc, Some(1)),
            worker("http://b:1", RuntimeType::Vllm, grpc, None),
            worker("http://c:1", RuntimeType::Sglang, http, None),
        ]);
        let snapshot = RoutingSnapshot::of(Arc::clone(&members));
        let urls = |workers: &[Arc<dyn Worker>]| -> Vec<String> {
            workers
                .iter()
                .map(|worker| worker.url().to_owned())
                .collect()
        };

        let regular = RoutingPool::GrpcPipelineRegular;
        let at = |pool, url| urls(snapshot.ranks_at(pool, url));
        assert_eq!(at(regular, "http://a:1"), urls(&members[..2]));
        assert!(at(RoutingPool::HttpRegular, "http://a:1").is_empty());
        assert!(at(regular, "http://gone:1").is_empty());
        let sglang = snapshot.pool_on(regular, RuntimeType::Sglang, grpc);
        assert_eq!(urls(sglang), urls(&members[..2]));
        let vllm = snapshot.pool_on(regular, RuntimeType::Vllm, grpc);
        assert_eq!(urls(vllm), urls(&members[2..3]));
        assert!(snapshot
            .pool_on(regular, RuntimeType::Sglang, http)
            .is_empty());
        let whole = snapshot.pool(RoutingPool::HttpRegular);
        let on_wire = snapshot.pool_on(RoutingPool::HttpRegular, RuntimeType::Sglang, http);
        assert!(
            Arc::ptr_eq(on_wire, whole),
            "a pool on one wire is its own part"
        );

        let rebuilt = RoutingSnapshot::of(Arc::from([Arc::clone(&members[2])]));
        assert!(rebuilt.ranks_at(regular, "http://a:1").is_empty());
        assert!(rebuilt
            .pool_on(regular, RuntimeType::Sglang, grpc)
            .is_empty());
        assert_eq!(
            urls(rebuilt.ranks_at(regular, "http://b:1")),
            urls(&members[2..3])
        );
    }

    #[test]
    fn sglang_grpc_counts_follow_model_membership() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = |url: &str, role, connection, runtime| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![
                        ModelCard::new("base").with_alias("alias"),
                        ModelCard::new("other"),
                    ])
                    .worker_type(role)
                    .connection_mode(connection)
                    .runtime_type(runtime)
                    .build(),
            )
        };
        let counts = |model| {
            let snapshot = registry.generation(model);
            [
                RoutingPool::GrpcPipelineRegular,
                RoutingPool::GrpcPrefill,
                RoutingPool::GrpcDecode,
                RoutingPool::GrpcEncode,
            ]
            .map(|pool| snapshot.sglang_grpc_count(pool))
        };
        for (url, connection, runtime) in [
            ("http://a:1", ConnectionMode::Http, RuntimeType::Sglang),
            ("grpc://b:1", ConnectionMode::Grpc, RuntimeType::Vllm),
            ("tcp://c:1", ConnectionMode::Zmq, RuntimeType::Sglang),
        ] {
            registry
                .register(worker(url, WorkerType::Regular, connection, runtime))
                .expect("register");
        }
        assert!(!registry.generation("base").has_sglang_grpc());
        let grpc = |url, role| worker(url, role, ConnectionMode::Grpc, RuntimeType::Sglang);
        let first = registry
            .register(grpc("grpc://d:1", WorkerType::Prefill))
            .expect("first");
        let second = registry
            .register(grpc("grpc://e:1", WorkerType::Prefill))
            .expect("second");
        assert!(registry.generation("alias").has_sglang_grpc());
        assert!(registry.model_generation(UNKNOWN_MODEL_ID).is_none());
        assert_eq!(counts("missing"), [0; 4]);
        for model in ["base", "alias", "other", UNKNOWN_MODEL_ID] {
            assert_eq!(counts(model), [0, 2, 0, 0]);
        }
        let held = registry.generation("base");
        assert!(registry.replace(&first, grpc("grpc://d:1", WorkerType::Decode)));
        registry.publish_again();
        assert_eq!(held.sglang_grpc_count(RoutingPool::GrpcPrefill), 2);
        assert_eq!(counts("alias"), [0, 1, 1, 0]);
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0, 1, 1, 0]);
        registry.remove(&second).expect("remove prefill");
        assert_eq!(counts("other"), [0, 0, 1, 0]);
        let vllm = worker(
            "grpc://d:1",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        );
        assert!(registry.replace(&first, vllm));
        assert!(!registry.generation("base").has_sglang_grpc());
        assert_eq!(counts(UNKNOWN_MODEL_ID), [0; 4]);
    }

    #[test]
    fn a_fleet_shows_several_models_where_its_primaries_or_cards_differ() {
        use crate::test_support::ready_worker;

        let untagged_serving_m = || {
            let worker = ready_worker("http://u:8000", UNKNOWN_MODEL_ID);
            worker.set_models(vec![ModelCard::new("m")]);
            worker
        };
        let cases = [
            ("one model", vec![ready_worker("http://a:8000", "m")], false),
            (
                "untagged workers alone",
                vec![ready_worker("http://u:8000", UNKNOWN_MODEL_ID)],
                false,
            ),
            (
                "two models",
                vec![
                    ready_worker("http://a:8000", "m"),
                    ready_worker("http://b:8000", "n"),
                ],
                true,
            ),
            (
                "an untagged worker whose cards name the other's model",
                vec![ready_worker("http://a:8000", "m"), untagged_serving_m()],
                true,
            ),
        ];
        let wrong: Vec<_> = cases
            .into_iter()
            .filter(|(_, members, several)| {
                RoutingSnapshot::of(members.clone().into()).several_models() != *several
            })
            .map(|(case, ..)| case)
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn served_cards_populate_only_on_fleet_generations_and_resolve_aliases() {
        let local_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://b:8000")
                .models(vec![ModelCard::new("m-b")
                    .with_context_length(4_096)
                    .with_alias("alias-z")
                    .with_alias("alias-a")])
                .build(),
        );
        let local_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a:8000")
                .models(vec![ModelCard::new("m-a").with_context_length(8_192)])
                .build(),
        );
        let external: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://api.openai.com")
                .runtime_type(RuntimeType::External)
                .models(vec![ModelCard::new("ext-reg")])
                .build(),
        );
        // Lazy discovery override must not leak into external registration cards.
        external.set_models(vec![ModelCard::new("ext-lazy")]);
        let members: Workers = Arc::from([local_b, local_a, external]);

        let per_model = RoutingSnapshot::of(Arc::clone(&members));
        assert!(per_model.served_cards().is_none());

        let aliases: Vec<(String, Arc<str>)> = vec![
            ("alias-z".into(), Arc::from("m-b")),
            ("alias-a".into(), Arc::from("m-b")),
            ("m-a".into(), Arc::from("m-b")),
            (UNKNOWN_MODEL_ID.into(), Arc::from("m-b")),
            ("ext-alias".into(), Arc::from("ext-reg")),
            ("dangling".into(), Arc::from("missing")),
        ];
        let fleet = RoutingSnapshot::of_fleet(members, &aliases);
        let served = fleet.served_cards().expect("fleet served cards");
        let listed_ids: Vec<&str> = served.listed().iter().map(|c| c.id.as_str()).collect();
        assert_eq!(listed_ids, ["m-a", "m-b", "alias-a", "alias-z"]);
        assert!(served.listed()[2].aliases.is_empty());
        assert_eq!(served.listed()[2].context_length, Some(4_096));
        assert_eq!(served.card("alias-a").map(|c| c.id.as_str()), Some("m-b"));
        assert_eq!(
            served.card("m-a").and_then(|c| c.context_length),
            Some(8_192)
        );
        assert!(served.card("ext-reg").is_none());
        assert!(served.card("ext-alias").is_none());
        assert!(served.card("dangling").is_none());
        let inventory_ids: Vec<&str> = served.inventory().iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            inventory_ids,
            ["alias-a", "alias-z", "ext-reg", "m-a", "m-b"]
        );
        assert_eq!(served.inventory()[2].provider, Some(ProviderType::OpenAI));
        // Pending external worker is excluded until it becomes Ready.
        assert!(served
            .healthy_external_urls(|p| matches!(p, Some(ProviderType::OpenAI)))
            .next()
            .is_none());
        fleet.members()[2].set_status(WorkerStatus::Ready);
        let openai_urls: Vec<&str> = served
            .healthy_external_urls(|p| matches!(p, Some(ProviderType::OpenAI)))
            .collect();
        assert_eq!(openai_urls, ["https://api.openai.com"]);
        let anthropic_urls: Vec<&str> = served
            .healthy_external_urls(|p| matches!(p, Some(ProviderType::Anthropic)))
            .collect();
        assert!(anthropic_urls.is_empty());
    }

    #[test]
    fn duplicate_alias_input_keeps_first_claim_for_listing_and_lookup() {
        let m1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://m1:8000")
                .models(vec![ModelCard::new("m1")
                    .with_context_length(8_192)
                    .with_alias("dup")])
                .build(),
        );
        let m2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://m2:8000")
                .models(vec![ModelCard::new("m2")
                    .with_context_length(4_096)
                    .with_alias("dup")])
                .build(),
        );
        let members: Workers = Arc::from([m1, m2]);
        let aliases: Vec<(String, Arc<str>)> = vec![
            ("dup".into(), Arc::from("m1")),
            ("dup".into(), Arc::from("m2")),
        ];
        let fleet = RoutingSnapshot::of_fleet(members, &aliases);
        let served = fleet.served_cards().expect("fleet served cards");
        let listed_dup = served
            .listed()
            .iter()
            .find(|c| c.id == "dup")
            .expect("listed dup");
        assert_eq!(listed_dup.context_length, Some(8_192));
        assert_eq!(served.card("dup").map(|c| c.id.as_str()), Some("m1"));
        assert_eq!(
            served.card("dup").and_then(|c| c.context_length),
            Some(8_192)
        );
    }
}
