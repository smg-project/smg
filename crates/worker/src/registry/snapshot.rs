use std::{
    any::Any,
    fmt,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use rustc_hash::FxHashMap;

use super::{ConnectionMode, Generation, RuntimeType, Worker, WorkerType};
use crate::{
    identity::basic::BasicWorker,
    inference_pool::{is_inference_pool_spec, InferencePoolKey, INFERENCE_POOL_LABEL},
    runtime::PoolRoutingSummary,
    worker::WorkerStatus,
    UNKNOWN_MODEL_ID,
};

type Workers = Arc<[Arc<dyn Worker>]>;

type Wire = (RuntimeType, ConnectionMode);

type RanksByUrl = FxHashMap<Box<str>, Box<[Arc<dyn Worker>]>>;

/// A request that names no model is placed under the primary model even where its cards leave that
/// model out.
pub(super) fn any_model_shown(worker: &dyn Worker, pick: &mut dyn FnMut(&str) -> bool) -> bool {
    worker.any_model(&mut |card| pick(&card.id)) || pick(worker.model_id())
}

/// A routing pool, set by a worker's transport and role, with external providers in a pool apart.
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

/// Counts of one inference pool's regular HTTP and gRPC workers, and whether the pool shows more
/// than one model.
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

fn is_basic_worker(worker: &dyn Worker) -> bool {
    let object: &dyn Any = worker;
    object.downcast_ref::<BasicWorker>().is_some()
}

pub(super) fn custom_self_hosted_http_slot(worker: &dyn Worker) -> Option<usize> {
    if is_basic_worker(worker)
        || *worker.connection_mode() != ConnectionMode::Http
        || worker.metadata().spec.is_external_provider()
    {
        return None;
    }
    match *worker.worker_type() {
        WorkerType::Regular => Some(0),
        WorkerType::Prefill => Some(1),
        _ => None,
    }
}

fn worker_key(worker: &dyn Worker) -> usize {
    (worker as *const dyn Worker).cast::<()>() as usize
}

struct CustomHealthyTrack {
    counts: [AtomicUsize; 2],
    members: FxHashMap<usize, usize>,
}

impl CustomHealthyTrack {
    fn from_slices(regular: &Workers, prefill: &Workers) -> Option<Self> {
        let (mut counts, mut members) = ([0usize; 2], FxHashMap::default());
        for (slot, slice) in [(0, regular), (1, prefill)] {
            for w in slice.iter().filter(|w| !is_basic_worker(w.as_ref())) {
                *members.entry(worker_key(w.as_ref())).or_insert(0) += 1;
                counts[slot] += usize::from(w.status() == WorkerStatus::Ready);
            }
        }
        (!members.is_empty()).then(|| Self {
            counts: counts.map(AtomicUsize::new),
            members,
        })
    }
}

/// A generation's workers sorted into routing pools, with their counts, built whole before any
/// request reads it.
pub struct RoutingSnapshot {
    members: Workers,
    pools: [Workers; RoutingPool::COUNT],
    pool_summaries: [Option<Arc<PoolRoutingSummary>>; RoutingPool::COUNT],
    on_wire: FxHashMap<(RoutingPool, Wire), Workers>,
    ranks: [RanksByUrl; RoutingPool::COUNT],
    empty: Workers,
    sglang_grpc: [usize; RoutingPool::COUNT],
    scoped: FxHashMap<InferencePoolKey, InferencePoolCounts>,
    self_hosted_http: [Workers; 3],
    self_hosted_http_summaries: [Option<Arc<PoolRoutingSummary>>; 2],
    custom_self_hosted_healthy: Option<CustomHealthyTrack>,
    scoped_self_hosted_http: FxHashMap<InferencePoolKey, [Workers; 2]>,
    several_models: bool,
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
        let mut pools: [Vec<_>; RoutingPool::COUNT] = Default::default();
        let mut parts = FxHashMap::<(RoutingPool, Wire), Vec<_>>::default();
        let mut ranks: [FxHashMap<&str, Vec<_>>; RoutingPool::COUNT] = Default::default();
        let mut sglang_grpc = [0; RoutingPool::COUNT];
        let mut scoped = FxHashMap::<&str, InferencePoolCounts>::default();
        let mut local_http = [Vec::new(), Vec::new(), Vec::new()];
        let mut scoped_local = FxHashMap::<&str, [Vec<_>; 2]>::default();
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
            let local_slot = match pool.filter(|_| !spec.is_external_provider()) {
                Some(RoutingPool::HttpRegular) => Some(0),
                Some(RoutingPool::HttpDecode) => Some(1),
                Some(RoutingPool::HttpPrefill) => Some(2),
                _ => None,
            };
            if let Some(slot) = local_slot {
                local_http[slot].push(worker);
            }
            if !external && is_inference_pool_spec(spec) {
                if let Some(label) = spec.labels.get(INFERENCE_POOL_LABEL) {
                    scoped
                        .entry(label)
                        .or_default()
                        .add(worker.as_ref(), pool, adapter);
                    if let Some(slot @ 0..=1) = local_slot {
                        scoped_local.entry(label).or_default()[slot].push(worker);
                    }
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
        let pair = |[reg, dec]: [Vec<_>; 2], [wr, wd]: [&Workers; 2]| {
            let r = part_of(reg, wr);
            let c = match (r.is_empty(), dec.is_empty()) {
                (_, true) => Arc::clone(&r),
                (true, false) => part_of(dec, wd),
                (false, false) => r.iter().chain(dec).cloned().collect(),
            };
            [r, c]
        };
        let [local_reg, local_dec, local_pre] = local_http;
        let reg_pool = &pools[RoutingPool::HttpRegular as usize];
        let dec_pool = &pools[RoutingPool::HttpDecode as usize];
        let pre_pool = &pools[RoutingPool::HttpPrefill as usize];
        let [reg, cancel] = pair([local_reg, local_dec], [reg_pool, dec_pool]);
        let self_hosted_http = [reg, cancel, part_of(local_pre, pre_pool)];
        let whole = [&self_hosted_http[0], &self_hosted_http[1]];
        let scoped_self_hosted_http = scoped_local
            .into_iter()
            .filter_map(|(l, v)| Some((InferencePoolKey::parse(l).ok()?, pair(v, whole))))
            .collect();
        let mut pool_summaries: [Option<Arc<PoolRoutingSummary>>; RoutingPool::COUNT] =
            Default::default();
        for i in 0..RoutingPool::COUNT {
            if pools[i].is_empty() {
                continue;
            }
            if let Some(j) = (0..i).find(|&j| {
                Arc::ptr_eq(&pools[j], &pools[i])
                    || (pools[j].len() == pools[i].len()
                        && pools[j]
                            .iter()
                            .zip(pools[i].iter())
                            .all(|(a, b)| Arc::ptr_eq(a, b)))
            }) {
                pool_summaries[i] = pool_summaries[j].as_ref().map(Arc::clone);
            } else {
                pool_summaries[i] = PoolRoutingSummary::from_workers(&pools[i]);
            }
        }
        let summary_for = |slice: &Workers, whole: RoutingPool| {
            Arc::ptr_eq(slice, &pools[whole.index()])
                .then(|| pool_summaries[whole.index()].clone())
                .flatten()
                .or_else(|| PoolRoutingSummary::from_basic_workers(slice))
        };
        let self_hosted_http_summaries = [
            summary_for(&self_hosted_http[0], RoutingPool::HttpRegular),
            summary_for(&self_hosted_http[2], RoutingPool::HttpPrefill),
        ];
        let custom_self_hosted_healthy =
            CustomHealthyTrack::from_slices(&self_hosted_http[0], &self_hosted_http[2]);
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
            pool_summaries,
            on_wire,
            ranks,
            empty,
            sglang_grpc,
            scoped,
            self_hosted_http,
            self_hosted_http_summaries,
            custom_self_hosted_healthy,
            scoped_self_hosted_http,
            several_models,
        }
    }

    fn members(&self) -> &Workers {
        &self.members
    }

    fn routing_snapshot(&self) -> Option<&RoutingSnapshot> {
        Some(self)
    }
}

impl RoutingSnapshot {
    pub fn pool(&self, pool: RoutingPool) -> &Workers {
        &self.pools[pool.index()]
    }

    /// O(1) routing-state summary for `pool`, built once for this generation;
    /// `None` when `pool` is empty or contains any non-[`BasicWorker`](crate::identity::basic::BasicWorker).
    pub fn pool_summary(&self, pool: RoutingPool) -> Option<&Arc<PoolRoutingSummary>> {
        self.pool_summaries[pool.index()].as_ref()
    }

    /// The workers of `pool` on `runtime` over `connection`, in the pool's order; empty when there
    /// are none.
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

    /// The wire [`Self::pool_on`] files `worker` under: its runtime and its transport.
    pub fn wire_of(worker: &dyn Worker) -> (RuntimeType, ConnectionMode) {
        (
            worker.metadata().spec.runtime_type,
            *worker.connection_mode(),
        )
    }

    /// The workers of `pool` at `base_url`, each rank of a data-parallel engine, in the pool's
    /// order.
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

    fn self_hosted(&self, pool: Option<&InferencePoolKey>, slot: usize) -> &Workers {
        let map = &self.scoped_self_hosted_http;
        pool.map_or(&self.self_hosted_http[slot], |k| {
            map.get(k).map_or(&self.empty, |s| &s[slot])
        })
    }

    pub fn self_hosted_http_regular(&self, pool: Option<&InferencePoolKey>) -> &Workers {
        self.self_hosted(pool, 0)
    }

    pub fn self_hosted_http_cancel(&self, pool: Option<&InferencePoolKey>) -> &Workers {
        self.self_hosted(pool, 1)
    }

    pub fn self_hosted_http_prefill(&self) -> &Workers {
        &self.self_hosted_http[2]
    }

    pub(super) fn has_custom_self_hosted(&self) -> bool {
        self.custom_self_hosted_healthy.is_some()
    }

    pub(super) fn adjust_custom_healthy(&self, worker: &dyn Worker, slot: usize, now_ready: bool) {
        if let Some(c) = &self.custom_self_hosted_healthy {
            if let Some(&w) = c.members.get(&worker_key(worker)) {
                if now_ready {
                    c.counts[slot].fetch_add(w, Ordering::AcqRel);
                } else {
                    c.counts[slot].fetch_sub(w, Ordering::AcqRel);
                }
            }
        }
    }

    fn healthy_slot(&self, slot: usize) -> usize {
        self.self_hosted_http_summaries[slot]
            .as_ref()
            .map_or(0, |s| s.healthy_count())
            + self
                .custom_self_hosted_healthy
                .as_ref()
                .map_or(0, |c| c.counts[slot].load(Ordering::Acquire))
    }

    /// Ready members of the unscoped [`Self::self_hosted_http_regular`] slice.
    pub fn healthy_self_hosted_http_regular(&self) -> usize {
        self.healthy_slot(0)
    }

    /// Ready members of [`Self::self_hosted_http_prefill`].
    pub fn healthy_self_hosted_http_prefill(&self) -> usize {
        self.healthy_slot(1)
    }

    /// Whether the snapshot's workers show more than one model, a worker without a model counting
    /// as `unknown`.
    pub fn several_models(&self) -> bool {
        self.several_models
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model_card::ModelCard, registry::WorkerRegistry, test_support::BasicWorkerBuilder,
        UNKNOWN_MODEL_ID,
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
        let summary = Arc::downgrade(
            snapshot
                .pool_summary(RoutingPool::HttpRegular)
                .expect("http regular summary"),
        );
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
        assert_eq!(summary.strong_count(), 0, "pool summary");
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
    fn routing_snapshot_builds_and_deduplicates_pool_summaries_off_request_path() {
        use crate::{
            runtime::PublishedRouting, test_support::without_runtime_state, worker::WorkerStatus,
        };

        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ext:8000")
                .runtime_type(RuntimeType::External)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        ext.set_status(WorkerStatus::Ready);
        let ext_rt = ext.runtime_state().expect("basic worker runtime");
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let snapshot = RoutingSnapshot::of(Arc::from([Arc::clone(&ext)]));
        assert_eq!(
            ext_rt.live_routing_summary_count(),
            1,
            "RoutingSnapshot::of must attach one deduplicated summary for HttpRegular/External"
        );
        let http_sum = snapshot
            .pool_summary(RoutingPool::HttpRegular)
            .expect("http regular summary");
        let ext_sum = snapshot
            .pool_summary(RoutingPool::External)
            .expect("external summary");
        assert!(Arc::ptr_eq(http_sum, ext_sum));
        assert!(snapshot
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .is_none());
        assert!(http_sum.all_available());
        drop(snapshot);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let grpc: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://g:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        grpc.set_status(WorkerStatus::Ready);
        let mixed = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), Arc::clone(&grpc)]));
        assert_eq!(ext_rt.live_routing_summary_count(), 1);
        assert!(Arc::ptr_eq(
            mixed.pool_summary(RoutingPool::HttpRegular).expect("http"),
            mixed.pool_summary(RoutingPool::External).expect("external"),
        ));
        drop(mixed);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let local: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://local:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        local.set_status(WorkerStatus::Ready);
        let both_http = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), Arc::clone(&local)]));
        let http_sum = both_http
            .pool_summary(RoutingPool::HttpRegular)
            .expect("http");
        let ext_sum = both_http
            .pool_summary(RoutingPool::External)
            .expect("external");
        assert!(!Arc::ptr_eq(http_sum, ext_sum));
        assert_eq!(http_sum.len(), 2);
        assert_eq!(ext_sum.len(), 1);
        assert_eq!(ext_rt.live_routing_summary_count(), 2);
        assert!(local.set_overloaded(true));
        assert!(!http_sum.all_available());
        assert!(ext_sum.all_available());
        assert_eq!(
            http_sum
                .try_snapshot()
                .expect("quiescent")
                .count(PublishedRouting::Overloaded),
            1
        );
        drop(both_http);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);

        let custom = without_runtime_state(Arc::clone(&local));
        let custom_snap = RoutingSnapshot::of(Arc::from([Arc::clone(&ext), custom]));
        assert!(custom_snap.pool_summary(RoutingPool::HttpRegular).is_none());
        assert!(custom_snap.pool_summary(RoutingPool::External).is_some());
        assert_eq!(ext_rt.live_routing_summary_count(), 1);
        drop(custom_snap);
        assert_eq!(ext_rt.live_routing_summary_count(), 0);
    }

    #[test]
    fn routing_snapshot_pool_summaries_track_membership_changes() {
        use crate::{runtime::PublishedRouting, worker::WorkerStatus};

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let make = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let w1 = make("grpc://m1:8000");
        let w2 = make("grpc://m2:8000");
        let rt1 = w1.runtime_state().expect("rt1");
        let id1 = registry.register(Arc::clone(&w1)).expect("register w1");
        let gen1 = registry.generation("m");
        let sum1 = gen1
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen1 summary");
        assert_eq!(sum1.len(), 1);
        assert!(sum1.all_available());
        // 1 summary from model snapshot + 1 from global snapshot.
        assert_eq!(rt1.live_routing_summary_count(), 2);

        let id2 = registry.register(Arc::clone(&w2)).expect("register w2");
        let gen2 = registry.generation("m");
        let sum2 = gen2
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen2 summary");
        assert!(!Arc::ptr_eq(sum1, sum2));
        assert_eq!(sum2.len(), 2);
        assert!(sum2.all_available());

        assert!(w1.set_overloaded(true));
        assert!(!sum2.all_available());
        assert_eq!(
            sum2.try_snapshot()
                .expect("quiescent")
                .count(PublishedRouting::Overloaded),
            1
        );
        assert!(!sum1.all_available());
        drop(gen1);
        assert_eq!(rt1.live_routing_summary_count(), 2);

        registry.remove(&id1).expect("remove w1");
        let gen3 = registry.generation("m");
        let sum3 = gen3
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen3 summary");
        assert_eq!(sum3.len(), 1);
        assert!(sum3.all_available());
        drop(gen2);
        assert_eq!(rt1.live_routing_summary_count(), 0);

        let replacement = make("grpc://m2:8000");
        assert!(registry.replace(&id2, Arc::clone(&replacement)));
        let gen4 = registry.generation("m");
        let sum4 = gen4
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .expect("gen4 summary");
        assert_eq!(sum4.len(), 1);
        assert!(sum4.all_available());
        assert!(replacement.set_overloaded(true));
        assert!(!sum4.all_available());

        registry.remove(&id2).expect("remove w2");
        assert!(registry
            .generation("m")
            .pool_summary(RoutingPool::GrpcPipelineRegular)
            .is_none());
    }

    #[test]
    fn self_hosted_http_slices_exclude_external_providers_and_key_by_inference_pool() {
        use crate::{
            inference_pool::INFERENCE_POOL_DISCOVERY_PROVIDER,
            labels::DISCOVERY_PROVIDER_LABEL,
            worker::{ProviderType, WorkerSpec},
        };

        let make = |url: &str,
                    worker_type: WorkerType,
                    connection: ConnectionMode,
                    runtime: RuntimeType,
                    provider: Option<ProviderType>,
                    pool: Option<(&str, bool)>|
         -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.worker_type = worker_type;
            spec.connection_mode = connection;
            spec.runtime_type = runtime;
            spec.provider = provider;
            if let Some((pool_name, discovery_owned)) = pool {
                spec.labels
                    .insert(INFERENCE_POOL_LABEL.to_owned(), pool_name.to_owned());
                if discovery_owned {
                    spec.labels.insert(
                        DISCOVERY_PROVIDER_LABEL.to_owned(),
                        INFERENCE_POOL_DISCOVERY_PROVIDER.to_owned(),
                    );
                }
            }
            Arc::new(BasicWorkerBuilder::from_spec(spec).build())
        };

        fn urls(workers: &Workers) -> Vec<&str> {
            workers.iter().map(|w| w.url()).collect()
        }
        let pool_a = InferencePoolKey::new("ml", "pool-a").expect("pool-a");
        let pool_b = InferencePoolKey::new("ml", "pool-b").expect("pool-b");
        let missing = InferencePoolKey::new("ml", "missing").expect("missing");

        let local_box = make(
            "http://worker.box.ai:8000",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Vllm,
            None,
            Some(("ml/pool-a", true)),
        );
        let local_unspec_box = make(
            "http://box.ai:8001",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Unspecified,
            None,
            Some(("ml/pool-b", true)),
        );
        let local_decode = make(
            "http://decode:8002",
            WorkerType::Decode,
            ConnectionMode::Http,
            RuntimeType::Sglang,
            None,
            Some(("ml/pool-a", true)),
        );
        let hand_labelled = make(
            "http://hand:8003",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Sglang,
            None,
            Some(("ml/pool-a", false)),
        );
        let local_prefill = make(
            "http://prefill:8004",
            WorkerType::Prefill,
            ConnectionMode::Http,
            RuntimeType::Sglang,
            None,
            Some(("ml/pool-a", true)),
        );
        let grpc_local = make(
            "grpc://grpc:9000",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
            None,
            Some(("ml/pool-a", true)),
        );
        let ext_xai = make(
            "https://api.x.ai",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Unspecified,
            None,
            Some(("ml/pool-a", true)),
        );
        let ext_explicit = make(
            "http://127.0.0.1:9001",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::External,
            None,
            Some(("ml/pool-a", true)),
        );
        let ext_provider = make(
            "http://127.0.0.1:9002",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Unspecified,
            Some(ProviderType::Anthropic),
            Some(("ml/pool-a", true)),
        );
        let ext_decode = make(
            "http://127.0.0.1:9003",
            WorkerType::Decode,
            ConnectionMode::Http,
            RuntimeType::External,
            Some(ProviderType::OpenAI),
            Some(("ml/pool-a", true)),
        );

        let snap = RoutingSnapshot::of(Arc::from([
            Arc::clone(&local_box),
            Arc::clone(&local_unspec_box),
            Arc::clone(&local_decode),
            Arc::clone(&hand_labelled),
            Arc::clone(&local_prefill),
            Arc::clone(&grpc_local),
            Arc::clone(&ext_xai),
            Arc::clone(&ext_explicit),
            Arc::clone(&ext_provider),
            Arc::clone(&ext_decode),
        ]));

        assert_eq!(
            urls(snap.self_hosted_http_regular(None)),
            [
                "http://worker.box.ai:8000",
                "http://box.ai:8001",
                "http://hand:8003"
            ]
        );
        assert_eq!(
            urls(snap.self_hosted_http_cancel(None)),
            [
                "http://worker.box.ai:8000",
                "http://box.ai:8001",
                "http://hand:8003",
                "http://decode:8002",
            ]
        );
        assert_eq!(
            urls(snap.self_hosted_http_regular(Some(&pool_a))),
            ["http://worker.box.ai:8000"]
        );
        assert_eq!(
            urls(snap.self_hosted_http_cancel(Some(&pool_a))),
            ["http://worker.box.ai:8000", "http://decode:8002"]
        );
        assert_eq!(
            urls(snap.self_hosted_http_regular(Some(&pool_b))),
            ["http://box.ai:8001"]
        );
        assert_eq!(
            urls(snap.self_hosted_http_cancel(Some(&pool_b))),
            ["http://box.ai:8001"]
        );
        assert!(snap.self_hosted_http_regular(Some(&missing)).is_empty());
        assert!(snap.self_hosted_http_cancel(Some(&missing)).is_empty());

        let regular_only = RoutingSnapshot::of(Arc::from([Arc::clone(&local_box)]));
        assert!(Arc::ptr_eq(
            regular_only.pool(RoutingPool::HttpRegular),
            regular_only.self_hosted_http_regular(None)
        ));
        assert!(Arc::ptr_eq(
            regular_only.self_hosted_http_regular(None),
            regular_only.self_hosted_http_cancel(None)
        ));
        assert!(Arc::ptr_eq(
            regular_only.self_hosted_http_regular(None),
            regular_only.self_hosted_http_regular(Some(&pool_a))
        ));
    }

    #[test]
    fn healthy_self_hosted_http_regular_tracks_live_status_and_excludes_external_workers() {
        use crate::{
            test_support::without_runtime_state,
            worker::{ProviderType, WorkerSpec, WorkerStatus},
        };

        let ext: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://api.openai.com")
                .runtime_type(RuntimeType::External)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let local: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://local:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prefill:8000")
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );

        let ext_and_prefill =
            RoutingSnapshot::of(Arc::from([Arc::clone(&ext), Arc::clone(&prefill)]));
        assert_eq!(ext_and_prefill.healthy_self_hosted_http_regular(), 0);
        assert_eq!(ext_and_prefill.healthy_self_hosted_http_prefill(), 1);

        let mixed = RoutingSnapshot::of(Arc::from([
            Arc::clone(&ext),
            Arc::clone(&local),
            Arc::clone(&prefill),
        ]));
        assert_eq!(mixed.healthy_self_hosted_http_regular(), 1);
        assert_eq!(
            mixed
                .pool_summary(RoutingPool::HttpRegular)
                .map_or(0, |s| s.healthy_count()),
            2
        );
        assert_eq!(mixed.healthy_self_hosted_http_prefill(), 1);

        assert!(local.set_overloaded(true));
        assert_eq!(mixed.healthy_self_hosted_http_regular(), 1);

        local.set_status(WorkerStatus::NotReady);
        assert_eq!(mixed.healthy_self_hosted_http_regular(), 0);
        assert_eq!(
            mixed
                .pool_summary(RoutingPool::HttpRegular)
                .map_or(0, |s| s.healthy_count()),
            1
        );

        local.set_status(WorkerStatus::Ready);
        assert_eq!(mixed.healthy_self_hosted_http_regular(), 1);

        prefill.set_status(WorkerStatus::NotReady);
        assert_eq!(mixed.healthy_self_hosted_http_prefill(), 0);

        let mut provider_prefill_spec = WorkerSpec::new("http://provider-prefill:8000");
        provider_prefill_spec.worker_type = WorkerType::Prefill;
        provider_prefill_spec.runtime_type = RuntimeType::Sglang;
        provider_prefill_spec.provider = Some(ProviderType::OpenAI);
        let provider_prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(provider_prefill_spec)
                .status(WorkerStatus::Ready)
                .build(),
        );
        prefill.set_status(WorkerStatus::Ready);
        let prefill_mixed = RoutingSnapshot::of(Arc::from([
            Arc::clone(&provider_prefill),
            Arc::clone(&prefill),
        ]));
        assert_eq!(
            prefill_mixed
                .pool_summary(RoutingPool::HttpPrefill)
                .map_or(0, |s| s.healthy_count()),
            2
        );
        assert_eq!(prefill_mixed.healthy_self_hosted_http_prefill(), 1);
        assert_eq!(
            prefill_mixed
                .self_hosted_http_prefill()
                .iter()
                .map(|w| w.url())
                .collect::<Vec<_>>(),
            ["http://prefill:8000"]
        );

        let pure_local = RoutingSnapshot::of(Arc::from([Arc::clone(&local), Arc::clone(&prefill)]));
        assert!(Arc::ptr_eq(
            pure_local
                .pool_summary(RoutingPool::HttpRegular)
                .expect("http regular summary"),
            pure_local.self_hosted_http_summaries[0]
                .as_ref()
                .expect("self-hosted regular summary")
        ));
        assert!(Arc::ptr_eq(
            pure_local
                .pool_summary(RoutingPool::HttpPrefill)
                .expect("http prefill summary"),
            pure_local.self_hosted_http_summaries[1]
                .as_ref()
                .expect("self-hosted prefill summary")
        ));

        let custom_other = without_runtime_state(Arc::new(
            BasicWorkerBuilder::new("http://custom-local:8001")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        ));
        let with_custom =
            RoutingSnapshot::of(Arc::from([Arc::clone(&local), Arc::clone(&custom_other)]));
        assert!(with_custom.pool_summary(RoutingPool::HttpRegular).is_none());
        assert_eq!(with_custom.healthy_self_hosted_http_regular(), 2);
        local.set_status(WorkerStatus::NotReady);
        assert_eq!(with_custom.healthy_self_hosted_http_regular(), 1);
        local.set_status(WorkerStatus::Ready);
        assert_eq!(with_custom.healthy_self_hosted_http_regular(), 2);

        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let custom_id = reg
            .register(Arc::clone(&custom_other))
            .expect("register custom");
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            1
        );
        reg.transition_status(&custom_id, WorkerStatus::NotReady);
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            0
        );
        reg.transition_status(&custom_id, WorkerStatus::Ready);
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            1
        );
        let replacement_basic: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://custom-local:8001")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        assert!(reg.replace(&custom_id, replacement_basic));
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            1
        );
        assert!(!reg.global_generation().has_custom_self_hosted());
        let custom_back = without_runtime_state(Arc::new(
            BasicWorkerBuilder::new("http://custom-local:8001")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        ));
        assert!(reg.replace(&custom_id, custom_back));
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            1
        );
        assert!(reg.global_generation().has_custom_self_hosted());
        reg.remove(&custom_id).expect("remove custom");
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            0
        );
    }

    #[test]
    fn healthy_counts_stay_o1_during_deferred_attach_and_inflight_updates() {
        use crate::worker::WorkerStatus;

        let local: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://deferred-local:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let prefill: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://deferred-prefill:8000")
                .worker_type(WorkerType::Prefill)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let local_rt = local.runtime_state().expect("local runtime");
        let prefill_rt = prefill.runtime_state().expect("prefill runtime");

        let guard_local = local_rt.lock_routing_summaries_for_test();
        let guard_prefill = prefill_rt.lock_routing_summaries_for_test();
        let snap = RoutingSnapshot::of(Arc::from([Arc::clone(&local), Arc::clone(&prefill)]));
        let reg_summary = snap
            .pool_summary(RoutingPool::HttpRegular)
            .expect("regular summary");
        let pre_summary = snap
            .pool_summary(RoutingPool::HttpPrefill)
            .expect("prefill summary");
        assert!(reg_summary.try_snapshot().is_none());
        assert!(pre_summary.try_snapshot().is_none());
        assert_eq!(reg_summary.healthy_count(), 1);
        assert_eq!(pre_summary.healthy_count(), 0);
        assert_eq!(snap.healthy_self_hosted_http_regular(), 1);
        assert_eq!(snap.healthy_self_hosted_http_prefill(), 0);

        drop(guard_local);
        drop(guard_prefill);
        assert!(reg_summary.try_snapshot().is_some());
        assert!(pre_summary.try_snapshot().is_some());
        assert_eq!(reg_summary.healthy_count(), 1);
        assert_eq!(pre_summary.healthy_count(), 0);

        local.set_status(WorkerStatus::NotReady);
        prefill.set_status(WorkerStatus::Ready);
        assert_eq!(snap.healthy_self_hosted_http_regular(), 0);
        assert_eq!(snap.healthy_self_hosted_http_prefill(), 1);
    }

    #[test]
    fn custom_worker_with_is_healthy_override_does_not_underflow_on_removal() {
        use std::any::Any;

        use async_trait::async_trait;

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{basic::BasicWorker, error::WorkerResult, metadata::WorkerMetadata},
            worker::WorkerStatus,
        };

        #[derive(Debug)]
        struct UnhealthyOverrideWorker(BasicWorker);

        #[async_trait]
        impl Worker for UnhealthyOverrideWorker {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn is_healthy(&self) -> bool {
                false
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.0.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.0.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.0.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }

        let reg = WorkerRegistry::<RoutingSnapshot>::new();
        let w: Arc<dyn Worker> = Arc::new(UnhealthyOverrideWorker(
            BasicWorkerBuilder::new("http://override-healthy:8000")
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        ));
        let id = reg.register(w).expect("register override worker");
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            1
        );
        reg.remove(&id).expect("remove override worker");
        assert_eq!(
            reg.global_generation().healthy_self_hosted_http_regular(),
            0
        );
    }
}
