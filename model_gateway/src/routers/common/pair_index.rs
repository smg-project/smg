use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashSet;
use smg_grand_central::engine::{LentList, PartnerClasses, PublishedList};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    pd::pairing::{PairingMismatch, PdPairing, PdPairingMode},
    registry::RoutingSnapshot,
};

use crate::routers::common::{
    pair_classes, pd_admission, place_request::stated_facts, snapshot::RoutingPool,
};

type Workers = Arc<[Arc<dyn Worker>]>;
type Wire = (RuntimeType, ConnectionMode);

const fn conn_bit(mode: ConnectionMode) -> u8 {
    match mode {
        ConnectionMode::Http => 1 << 0,
        ConnectionMode::Grpc => 1 << 1,
        ConnectionMode::Zmq => 1 << 2,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WindowBound {
    Unbounded,
    Bounded(u16),
}

impl WindowBound {
    fn include(current: Option<Self>, window: Option<u16>) -> Self {
        match (current, window) {
            (Some(Self::Unbounded), _) | (_, None) => Self::Unbounded,
            (None, Some(w)) => Self::Bounded(w),
            (Some(Self::Bounded(prev)), Some(w)) => Self::Bounded(prev.max(w)),
        }
    }
}

/// Fixed-label decodes settle once per generation; unlabelled decodes keep a deduplicated list
/// because load records move their running window without publishing a new generation.
#[derive(Debug, Default)]
struct BucketWindow {
    fixed: Option<WindowBound>,
    dynamic: Box<[Arc<dyn Worker>]>,
}

impl BucketWindow {
    fn short_of(&self, rooms: usize) -> Option<usize> {
        let mut widest = match self.fixed {
            Some(WindowBound::Unbounded) => return None,
            Some(WindowBound::Bounded(window)) => {
                let window = usize::from(window);
                if rooms <= window {
                    return None;
                }
                Some(window)
            }
            None => None,
        };
        for decode in &*self.dynamic {
            let window = usize::from(decode.max_running_requests()?);
            if rooms <= window {
                return None;
            }
            widest = Some(widest.map_or(window, |prev| prev.max(window)));
        }
        widest
    }
}

#[derive(Default)]
struct BucketBuilder {
    fixed: Option<WindowBound>,
    dynamic: Vec<Arc<dyn Worker>>,
    dynamic_ptrs: FxHashSet<usize>,
}

impl BucketBuilder {
    fn add(&mut self, decode: &Arc<dyn Worker>, is_dynamic: bool, fixed_window: Option<u16>) {
        if self.fixed == Some(WindowBound::Unbounded) {
            return;
        }
        if is_dynamic {
            if self.dynamic_ptrs.insert(Arc::as_ptr(decode).addr()) {
                self.dynamic.push(Arc::clone(decode));
            }
        } else {
            self.fixed = Some(WindowBound::include(self.fixed, fixed_window));
            if self.fixed == Some(WindowBound::Unbounded) {
                self.dynamic.clear();
                self.dynamic_ptrs.clear();
            }
        }
    }

    fn finish(self) -> BucketWindow {
        BucketWindow {
            fixed: self.fixed,
            dynamic: self.dynamic.into_boxed_slice(),
        }
    }
}

fn bucket_mut<K: Copy + Eq>(list: &mut Vec<(K, BucketBuilder)>, key: K) -> &mut BucketBuilder {
    let idx = match list.iter().position(|(existing, _)| *existing == key) {
        Some(idx) => idx,
        None => {
            list.push((key, BucketBuilder::default()));
            list.len() - 1
        }
    };
    &mut list[idx].1
}

#[derive(Debug, Default)]
struct DecodeWindows {
    by_runtime: Box<[(RuntimeType, BucketWindow)]>,
    by_wire: Box<[(Wire, BucketWindow)]>,
}

impl DecodeWindows {
    fn build(by_descriptor: &[(&PdPairing, Workers, u8)]) -> Self {
        let mut by_runtime: Vec<(RuntimeType, BucketBuilder)> = Vec::new();
        let mut by_wire: Vec<(Wire, BucketBuilder)> = Vec::new();
        for &(descriptor, ref partners, conns) in by_descriptor {
            if conns == 0 {
                continue;
            }
            let runtime = descriptor.runtime();
            for decode in &**partners {
                let (d_runtime, d_conn) = RoutingSnapshot::wire_of(decode.as_ref());
                if d_runtime != runtime {
                    continue;
                }
                let is_dynamic = decode.running_window_moves().is_some();
                let fixed_window = if is_dynamic {
                    None
                } else {
                    decode.max_running_requests()
                };
                bucket_mut(&mut by_runtime, runtime).add(decode, is_dynamic, fixed_window);
                if (conns & conn_bit(d_conn)) != 0 {
                    bucket_mut(&mut by_wire, (runtime, d_conn)).add(
                        decode,
                        is_dynamic,
                        fixed_window,
                    );
                }
            }
        }
        Self {
            by_runtime: by_runtime
                .into_iter()
                .map(|(runtime, builder)| (runtime, builder.finish()))
                .collect(),
            by_wire: by_wire
                .into_iter()
                .map(|(wire, builder)| (wire, builder.finish()))
                .collect(),
        }
    }
}

/// PD rendezvous uses the transport, so each wire has its own prefill and decode pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdWire {
    Grpc,
    Http,
}

impl PdWire {
    pub(crate) const COUNT: usize = 2;

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Grpc => 0,
            Self::Http => 1,
        }
    }

    pub(crate) const fn pools(self) -> (RoutingPool, RoutingPool) {
        match self {
            Self::Grpc => (RoutingPool::GrpcPrefill, RoutingPool::GrpcDecode),
            Self::Http => (RoutingPool::HttpPrefill, RoutingPool::HttpDecode),
        }
    }

    /// gRPC builds one request in the prefill runtime's message type. Each client sends
    /// only its own runtime's type. HTTP forwards the same JSON body to both sides.
    pub(crate) const fn runtime_specific(self) -> bool {
        match self {
            Self::Grpc => true,
            Self::Http => false,
        }
    }

    /// A known runtime difference on a runtime-specific wire takes precedence in every mode; `Off`
    /// skips KV handoff checks but still requires matching prepared-input contracts.
    fn mismatch(
        self,
        prefill: &PdPairing,
        decode: &PdPairing,
        mode: PdPairingMode,
    ) -> Option<PairingMismatch> {
        if self.runtime_specific() && prefill.runtime_differs(decode) {
            return Some(PairingMismatch::Runtime);
        }
        prefill.mismatch(decode, mode)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PairingRefusal {
    pub prefill: Vec<String>,
    pub decode: Vec<String>,
    pub mismatches: Vec<String>,
}

/// Use the full pools for role verdicts. Every placement, including the overload default,
/// must respect these partner lists and the wire they were built for.
#[derive(Debug)]
pub(crate) struct PdPairIndex {
    pub wire: PdWire,
    pub prefill_pool: Arc<[Arc<dyn Worker>]>,
    pub decode_pool: Arc<[Arc<dyn Worker>]>,
    pub prefill: Arc<[Arc<dyn Worker>]>,
    /// Compatible decodes in pool order, parallel to `prefill`. Equal descriptors share a list.
    pub partners: Vec<Arc<[Arc<dyn Worker>]>>,
    /// Set when both pools have workers and no pair is compatible.
    pub refusal: Option<PairingRefusal>,
    generation: Arc<RoutingSnapshot>,
    decode_windows: DecodeWindows,
    published: OnceLock<Published>,
}

#[derive(Debug)]
struct Published {
    lists: [PublishedList; 2],
    classes: PartnerClasses,
}

impl PdPairIndex {
    pub(crate) fn of(generation: Arc<RoutingSnapshot>, wire: PdWire, mode: PdPairingMode) -> Self {
        let (prefill, decode) = wire.pools();
        let prefill_pool = Arc::clone(generation.pool(prefill));
        let decode_pool = Arc::clone(generation.pool(decode));
        Self::paired(generation, prefill_pool, decode_pool, wire, mode)
    }

    #[cfg(test)]
    pub(crate) fn build(
        prefill_pool: Arc<[Arc<dyn Worker>]>,
        decode_pool: Arc<[Arc<dyn Worker>]>,
        wire: PdWire,
        mode: PdPairingMode,
    ) -> Self {
        use smg_worker::registry::Generation;

        let members = prefill_pool.iter().chain(decode_pool.iter()).cloned();
        let generation = Arc::new(RoutingSnapshot::of(members.collect()));
        Self::paired(generation, prefill_pool, decode_pool, wire, mode)
    }

    fn paired(
        generation: Arc<RoutingSnapshot>,
        prefill_pool: Arc<[Arc<dyn Worker>]>,
        decode_pool: Arc<[Arc<dyn Worker>]>,
        wire: PdWire,
        mode: PdPairingMode,
    ) -> Self {
        let mut by_descriptor: Vec<(&PdPairing, Workers, u8)> = Vec::new();
        let mut prefill: Vec<Arc<dyn Worker>> = Vec::new();
        let mut partners: Vec<Workers> = Vec::new();
        for worker in &*prefill_pool {
            let descriptor = worker.pd_pairing();
            let idx = match by_descriptor.iter().position(|(d, _, _)| *d == descriptor) {
                Some(idx) => idx,
                None => {
                    let pairs = |d: &Arc<dyn Worker>| {
                        wire.mismatch(descriptor, d.pd_pairing(), mode).is_none()
                    };
                    let list: Workers =
                        if mode == PdPairingMode::Off && decode_pool.iter().all(pairs) {
                            Arc::clone(&decode_pool)
                        } else {
                            decode_pool.iter().filter(|d| pairs(d)).cloned().collect()
                        };
                    by_descriptor.push((descriptor, list, 0));
                    by_descriptor.len() - 1
                }
            };
            let (_, list, conns) = &mut by_descriptor[idx];
            if !list.is_empty() {
                if wire == PdWire::Grpc {
                    *conns |= conn_bit(*worker.connection_mode());
                }
                prefill.push(Arc::clone(worker));
                partners.push(Arc::clone(list));
            }
        }
        let decode_windows = if wire == PdWire::Grpc && !prefill.is_empty() {
            DecodeWindows::build(&by_descriptor)
        } else {
            DecodeWindows::default()
        };
        let refusal = (prefill.is_empty() && !prefill_pool.is_empty() && !decode_pool.is_empty())
            .then(|| PairingRefusal {
                prefill: pairing_keys(&prefill_pool),
                decode: pairing_keys(&decode_pool),
                mismatches: pairing_mismatches(&prefill_pool, &decode_pool, wire, mode),
            });
        Self {
            wire,
            prefill_pool,
            decode_pool,
            prefill: prefill.into(),
            partners,
            refusal,
            generation,
            decode_windows,
            published: OnceLock::new(),
        }
    }

    pub(crate) fn widest_decode_short_of(
        &self,
        pin: Option<Wire>,
        rooms_on: impl Fn(RuntimeType) -> usize,
    ) -> Option<(usize, usize)> {
        if pd_admission::is_disabled() {
            return None;
        }
        match pin {
            Some(wire) => {
                let (_, bucket) = self
                    .decode_windows
                    .by_wire
                    .iter()
                    .find(|(entry, _)| *entry == wire)?;
                if bucket.fixed == Some(WindowBound::Unbounded) {
                    return None;
                }
                let rooms = rooms_on(wire.0);
                let window = bucket.short_of(rooms)?;
                Some((rooms, window))
            }
            None => {
                if self
                    .decode_windows
                    .by_runtime
                    .iter()
                    .any(|(_, bucket)| bucket.fixed == Some(WindowBound::Unbounded))
                {
                    return None;
                }
                let mut widest: Option<(usize, usize)> = None;
                for (runtime, bucket) in &*self.decode_windows.by_runtime {
                    let rooms = rooms_on(*runtime);
                    let window = bucket.short_of(rooms)?;
                    let wider = widest.is_none_or(|(needed, widest)| {
                        window > widest || (window == widest && rooms < needed)
                    });
                    if wider {
                        widest = Some((rooms, window));
                    }
                }
                widest
            }
        }
    }

    pub(crate) fn generation(&self) -> &RoutingSnapshot {
        &self.generation
    }

    /// Build once per index on first use by the engine. Concurrent callers wait for initialization.
    fn published(&self) -> &Published {
        let (prefill, decode) = self.wire.pools();
        let list = |kind: RoutingPool, pool: &Workers| {
            let summary = Arc::ptr_eq(self.generation.pool(kind), pool)
                .then(|| self.generation.pool_summary(kind).cloned())
                .flatten();
            PublishedList::stating_with_summary(Arc::clone(pool), stated_facts(pool), summary)
        };
        self.published.get_or_init(|| Published {
            lists: [
                list(prefill, &self.prefill_pool),
                list(decode, &self.decode_pool),
            ],
            classes: pair_classes::of(self),
        })
    }

    pub(crate) fn lent(&self) -> ([LentList<'_>; 2], &PartnerClasses) {
        let published = self.published();
        let [prefill, decode] = &published.lists;
        ([prefill.lent(), decode.lent()], &published.classes)
    }

    /// Checks compatibility alone, regardless of worker availability.
    pub(crate) fn can_pair(&self) -> bool {
        !self.prefill.is_empty()
    }

    pub(crate) fn empty(wire: PdWire) -> Self {
        use smg_worker::registry::Generation;

        Self {
            wire,
            prefill_pool: Arc::from([]),
            decode_pool: Arc::from([]),
            prefill: Arc::from([]),
            partners: Vec::new(),
            refusal: None,
            generation: Arc::new(RoutingSnapshot::of(Arc::from([]))),
            decode_windows: DecodeWindows::default(),
            published: OnceLock::new(),
        }
    }
}

fn pairing_keys(pool: &[Arc<dyn Worker>]) -> Vec<String> {
    let mut keys: Vec<String> = pool.iter().map(|w| w.pd_pairing().key()).collect();
    keys.sort();
    keys.dedup();
    keys
}

fn pairing_mismatches(
    prefill: &[Arc<dyn Worker>],
    decode: &[Arc<dyn Worker>],
    wire: PdWire,
    mode: PdPairingMode,
) -> Vec<String> {
    let mut mismatches: Vec<String> = prefill
        .iter()
        .flat_map(|p| {
            decode
                .iter()
                .filter_map(move |d| wire.mismatch(p.pd_pairing(), d.pd_pairing(), mode))
        })
        .map(PairingMismatch::describe)
        .collect();
    mismatches.sort();
    mismatches.dedup();
    mismatches
}

#[cfg(test)]
mod tests {
    use openai_protocol::model_card::ModelCard;
    use smg_grand_central::engine::FixedFacts;
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        test_support::no_health_check,
    };

    use super::*;
    use crate::routers::{
        common::place_request::wire_number, grpc::backend_client::BasicWorkerBuilder,
    };

    fn worker(url: &str, worker_type: WorkerType, connector: Option<&str>) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check());
        if let Some(connector) = connector {
            builder = builder.kv_connector(connector);
        }
        Arc::new(builder.build())
    }

    fn urls(workers: &[Arc<dyn Worker>]) -> Vec<&str> {
        workers.iter().map(|w| w.url()).collect()
    }

    #[test]
    fn each_prefill_lists_the_decodes_it_can_hand_off_to() {
        let prefill: Arc<[Arc<dyn Worker>]> = Arc::from([
            worker("grpc://p:nixl", WorkerType::Prefill, Some("NixlConnector")),
            worker(
                "grpc://p:mooncake",
                WorkerType::Prefill,
                Some("MooncakeConnector"),
            ),
            worker("grpc://p:silent", WorkerType::Prefill, None),
        ]);
        let decode: Arc<[Arc<dyn Worker>]> = Arc::from([
            worker("grpc://d:nixl", WorkerType::Decode, Some("NixlConnector")),
            worker(
                "grpc://d:mooncake",
                WorkerType::Decode,
                Some("MooncakeConnector"),
            ),
        ]);

        let index = PdPairIndex::build(
            Arc::clone(&prefill),
            Arc::clone(&decode),
            PdWire::Grpc,
            PdPairingMode::Lenient,
        );
        assert_eq!(
            urls(&index.prefill),
            ["grpc://p:nixl", "grpc://p:mooncake", "grpc://p:silent"]
        );
        assert_eq!(urls(&index.partners[0]), ["grpc://d:nixl"]);
        assert_eq!(urls(&index.partners[1]), ["grpc://d:mooncake"]);
        assert_eq!(
            urls(&index.partners[2]),
            ["grpc://d:nixl", "grpc://d:mooncake"]
        );
        assert!(index.refusal.is_none());

        let strict = PdPairIndex::build(
            Arc::clone(&prefill),
            Arc::clone(&decode),
            PdWire::Grpc,
            PdPairingMode::Strict,
        );
        assert_eq!(
            urls(&strict.prefill),
            ["grpc://p:nixl", "grpc://p:mooncake"]
        );

        let off = PdPairIndex::build(
            prefill,
            Arc::clone(&decode),
            PdWire::Grpc,
            PdPairingMode::Off,
        );
        assert_eq!(off.prefill.len(), 3);
        assert!(off.partners.iter().all(|list| Arc::ptr_eq(list, &decode)));
    }

    #[test]
    fn prefills_with_one_descriptor_share_one_partner_list() {
        let prefill: Arc<[Arc<dyn Worker>]> = Arc::from([
            worker("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            worker("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ]);
        let decode: Arc<[Arc<dyn Worker>]> = Arc::from([worker(
            "grpc://d:1",
            WorkerType::Decode,
            Some("NixlConnector"),
        )]);
        let index = PdPairIndex::build(prefill, decode, PdWire::Grpc, PdPairingMode::Lenient);
        assert!(Arc::ptr_eq(&index.partners[0], &index.partners[1]));
    }

    #[test]
    fn a_fleet_without_a_shared_transport_records_the_refusal() {
        let prefill: Arc<[Arc<dyn Worker>]> = Arc::from([worker(
            "grpc://p:1",
            WorkerType::Prefill,
            Some("NixlConnector"),
        )]);
        let decode: Arc<[Arc<dyn Worker>]> = Arc::from([worker(
            "grpc://d:1",
            WorkerType::Decode,
            Some("MooncakeConnector"),
        )]);
        let index = PdPairIndex::build(prefill, decode, PdWire::Grpc, PdPairingMode::Lenient);
        assert!(index.prefill.is_empty());
        assert_eq!(
            index.refusal,
            Some(PairingRefusal {
                prefill: vec!["vllm/nixl/?".to_string()],
                decode: vec!["vllm/mooncake/?".to_string()],
                mismatches: vec!["transport".to_string()],
            })
        );
        assert!(PdPairIndex::empty(PdWire::Grpc).refusal.is_none());
    }

    fn worker_on(url: &str, worker_type: WorkerType, runtime: RuntimeType) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .health_config(no_health_check())
                .build(),
        )
    }

    fn three_runtimes() -> (Workers, Workers) {
        let prefill = Arc::from([
            worker_on("grpc://p:a", WorkerType::Prefill, RuntimeType::Vllm),
            worker_on("grpc://p:b", WorkerType::Prefill, RuntimeType::Sglang),
            worker_on("grpc://p:c", WorkerType::Prefill, RuntimeType::TokenSpeed),
        ]);
        let decode = Arc::from([
            worker_on("grpc://d:a", WorkerType::Decode, RuntimeType::Vllm),
            worker_on("grpc://d:b", WorkerType::Decode, RuntimeType::Sglang),
        ]);
        (prefill, decode)
    }

    #[test]
    fn pairing_off_keeps_known_runtimes_apart_where_the_wire_is_runtime_specific() {
        let (prefill, decode) = three_runtimes();
        let index = PdPairIndex::build(
            Arc::clone(&prefill),
            Arc::clone(&decode),
            PdWire::Grpc,
            PdPairingMode::Off,
        );
        assert_eq!(urls(&index.prefill), ["grpc://p:a", "grpc://p:b"]);
        assert_eq!(urls(&index.partners[0]), ["grpc://d:a"]);
        assert_eq!(urls(&index.partners[1]), ["grpc://d:b"]);
        assert!(index.refusal.is_none());

        let http = PdPairIndex::build(
            prefill,
            Arc::clone(&decode),
            PdWire::Http,
            PdPairingMode::Off,
        );
        assert_eq!(http.prefill.len(), 3);
        assert!(http.partners.iter().all(|list| Arc::ptr_eq(list, &decode)));
    }

    #[test]
    fn a_fleet_with_no_shared_runtime_is_refused_under_pairing_off_as_under_lenient() {
        let pools = || -> (Workers, Workers) {
            (
                Arc::from([worker_on(
                    "grpc://p:1",
                    WorkerType::Prefill,
                    RuntimeType::Vllm,
                )]),
                Arc::from([worker_on(
                    "grpc://d:1",
                    WorkerType::Decode,
                    RuntimeType::Sglang,
                )]),
            )
        };
        let build = |wire: PdWire, mode: PdPairingMode| {
            let (prefill, decode) = pools();
            PdPairIndex::build(prefill, decode, wire, mode)
        };
        let off = build(PdWire::Grpc, PdPairingMode::Off);
        assert!(!off.can_pair());
        assert_eq!(
            off.refusal,
            Some(PairingRefusal {
                prefill: vec!["vllm/?/?".to_string()],
                decode: vec!["sglang/?/?".to_string()],
                mismatches: vec!["runtime".to_string()],
            })
        );
        assert_eq!(
            off.refusal,
            build(PdWire::Grpc, PdPairingMode::Lenient).refusal
        );
        let http = build(PdWire::Http, PdPairingMode::Off);
        assert!(http.can_pair());
        assert!(http.refusal.is_none());
    }

    #[test]
    fn an_unknown_runtime_pairs_as_the_mode_says() {
        let build = |mode: PdPairingMode| {
            PdPairIndex::build(
                Arc::from([worker_on(
                    "grpc://p:1",
                    WorkerType::Prefill,
                    RuntimeType::Unspecified,
                )]),
                Arc::from([worker_on(
                    "grpc://d:1",
                    WorkerType::Decode,
                    RuntimeType::Vllm,
                )]),
                PdWire::Grpc,
                mode,
            )
        };
        assert!(build(PdPairingMode::Off).can_pair());
        assert!(build(PdPairingMode::Lenient).can_pair());
        let strict = build(PdPairingMode::Strict);
        assert!(!strict.can_pair());
        assert_eq!(
            strict.refusal.map(|refusal| refusal.mismatches),
            Some(vec!["unknown runtime".to_string()])
        );
    }

    #[test]
    fn the_pools_are_lent_with_the_wire_each_worker_is_on() {
        let (prefill, decode) = three_runtimes();
        let index = PdPairIndex::build(
            Arc::clone(&prefill),
            Arc::clone(&decode),
            PdWire::Grpc,
            PdPairingMode::Off,
        );
        let ([prefills, decodes], classes) = index.lent();
        assert!(Arc::ptr_eq(prefills.workers, &prefill));
        assert!(Arc::ptr_eq(decodes.workers, &decode));
        let numbers = |list: LentList<'_>| -> Vec<u32> {
            let facts = list.facts.expect("one fact a worker");
            assert_eq!(facts, &*stated_facts(list.workers), "the one function's");
            facts.iter().map(|facts| facts.demands.runtime).collect()
        };
        let on = |runtime| wire_number(runtime, ConnectionMode::Grpc);
        assert_eq!(
            numbers(prefills),
            [
                on(RuntimeType::Vllm),
                on(RuntimeType::Sglang),
                on(RuntimeType::TokenSpeed)
            ]
        );
        assert_eq!(
            numbers(decodes),
            [on(RuntimeType::Vllm), on(RuntimeType::Sglang)]
        );

        let ([again, _], classes_again) = index.lent();
        assert!(std::ptr::eq(classes, classes_again));
        assert!(std::ptr::eq(prefills.cell, again.cell));
        assert!(!std::ptr::eq(prefills.cell, decodes.cell));
        let at = |list: LentList<'_>| list.facts.map(<[FixedFacts]>::as_ptr);
        assert_eq!(at(prefills), at(again));

        let empty = PdPairIndex::empty(PdWire::Http);
        let ([prefills, decodes], _) = empty.lent();
        assert!(prefills.workers.is_empty() && decodes.workers.is_empty());
        assert!(prefills.summary().is_none() && decodes.summary().is_none());
        assert_eq!(numbers(prefills), numbers(decodes));
        assert!(numbers(prefills).is_empty());
    }

    #[test]
    fn pair_index_lends_generation_pool_summaries() {
        use smg_worker::registry::Generation;

        let (prefill, decode) = three_runtimes();
        let members: Workers = prefill.iter().chain(decode.iter()).cloned().collect();
        let index = PdPairIndex::of(
            Arc::new(RoutingSnapshot::of(members)),
            PdWire::Grpc,
            PdPairingMode::Off,
        );
        let ([prefills, decodes], _) = index.lent();
        assert!(Arc::ptr_eq(
            prefills.summary().expect("prefill summary"),
            index
                .generation()
                .pool_summary(RoutingPool::GrpcPrefill)
                .expect("generation prefill summary"),
        ));
        assert!(Arc::ptr_eq(
            decodes.summary().expect("decode summary"),
            index
                .generation()
                .pool_summary(RoutingPool::GrpcDecode)
                .expect("generation decode summary"),
        ));
    }

    #[test]
    fn decode_windows_deduplicates_dynamic_partners_and_skips_http() {
        let prefills: Workers = Arc::from([
            worker("grpc://p:nixl", WorkerType::Prefill, Some("NixlConnector")),
            worker("grpc://p:silent", WorkerType::Prefill, None),
        ]);
        let decodes: Workers = Arc::from([worker(
            "grpc://d:nixl",
            WorkerType::Decode,
            Some("NixlConnector"),
        )]);
        let grpc = PdPairIndex::build(
            Arc::clone(&prefills),
            Arc::clone(&decodes),
            PdWire::Grpc,
            PdPairingMode::Lenient,
        );
        assert_eq!(grpc.decode_windows.by_runtime.len(), 1);
        assert_eq!(grpc.decode_windows.by_runtime[0].1.dynamic.len(), 1);
        assert_eq!(grpc.decode_windows.by_wire.len(), 1);
        assert_eq!(grpc.decode_windows.by_wire[0].1.dynamic.len(), 1);

        let http = PdPairIndex::build(prefills, decodes, PdWire::Http, PdPairingMode::Lenient);
        assert!(http.decode_windows.by_runtime.is_empty());
        assert!(http.decode_windows.by_wire.is_empty());
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_pair_rows;
