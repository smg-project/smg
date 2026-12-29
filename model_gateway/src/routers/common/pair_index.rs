use std::sync::{Arc, OnceLock};

use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_grand_central::engine::{LentList, PairSide, PartnerClasses, PublishedList};
use smg_worker::{
    identity::basic::Worker,
    pd::pairing::{PairingMismatch, PdPairing, PdPairingMode},
    registry::RoutingSnapshot,
    runtime::PoolRoutingSummary,
};

use crate::routers::common::{pair_classes, place_request::stated_facts, snapshot::RoutingPool};

type Workers = Arc<[Arc<dyn Worker>]>;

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
    /// The group of each of `prefill`: those with equal lists of one runtime and connection. It
    /// holds only what is fixed for a worker's life.
    pub group_of: Vec<u32>,
    /// The places in `prefill`, group by group.
    pub by_group: Vec<usize>,
    /// Set when both pools have workers and no pair is compatible.
    pub refusal: Option<PairingRefusal>,
    generation: Arc<RoutingSnapshot>,
    published: OnceLock<Published>,
}

#[derive(Debug)]
struct Published {
    lists: [PublishedList; 2],
    classes: PartnerClasses,
}

fn hash_of(list: &Workers) -> u64 {
    let decodes: Vec<_> = list.iter().map(|d| Arc::as_ptr(d).cast::<()>()).collect();
    std::hash::BuildHasher::hash_one(&FxBuildHasher, decodes)
}

/// The first list equal to `list` among those of its hash.
fn first_equal(alike: &mut Vec<Workers>, list: &Workers) -> *const Arc<dyn Worker> {
    let equal = |known: &&Workers| {
        #[cfg(test)]
        tests::COMPARED.set(tests::COMPARED.get() + 1);
        let mut both = known.iter().zip(list.iter());
        known.len() == list.len() && both.all(|(a, b)| Arc::ptr_eq(a, b))
    };
    if let Some(known) = alike.iter().find(equal) {
        return known.as_ptr();
    }
    alike.push(Arc::clone(list));
    list.as_ptr()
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
        let mut by_descriptor: Vec<(&PdPairing, Workers)> = Vec::new();
        let mut prefill: Vec<Arc<dyn Worker>> = Vec::new();
        let mut partners: Vec<Workers> = Vec::new();
        let (mut lists, mut groups) = (FxHashMap::default(), FxHashMap::default());
        let (mut hashed, mut group_of) = (FxHashMap::default(), Vec::new());
        for worker in prefill_pool.iter() {
            let descriptor = worker.pd_pairing();
            let list = match by_descriptor.iter().find(|(d, _)| *d == descriptor) {
                Some((_, list)) => Arc::clone(list),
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
                    by_descriptor.push((descriptor, Arc::clone(&list)));
                    list
                }
            };
            if !list.is_empty() {
                let first = *lists.entry(list.as_ptr()).or_insert_with(|| {
                    first_equal(hashed.entry(hash_of(&list)).or_default(), &list)
                });
                let next = groups.len() as u32;
                let wire = RoutingSnapshot::wire_of(worker.as_ref());
                group_of.push(*groups.entry((first, wire)).or_insert(next));
                prefill.push(Arc::clone(worker));
                partners.push(list);
            }
        }
        let mut by_group: Vec<usize> = (0..prefill.len()).collect();
        by_group.sort_by_key(|at| group_of[*at]);
        let refusal = (prefill.is_empty() && !prefill_pool.is_empty() && !decode_pool.is_empty())
            .then(|| PairingRefusal {
                prefill: pairing_keys(&prefill_pool),
                decode: pairing_keys(&decode_pool),
                mismatches: pairing_mismatches(&prefill_pool, &decode_pool, wire, mode),
            });
        Self {
            wire,
            prefill_pool: Arc::clone(&prefill_pool),
            decode_pool,
            prefill: if prefill.len() == prefill_pool.len() {
                prefill_pool
            } else {
                prefill.into()
            },
            partners,
            group_of,
            by_group,
            refusal,
            generation,
            published: OnceLock::new(),
        }
    }

    pub(crate) fn generation(&self) -> &RoutingSnapshot {
        &self.generation
    }

    pub(crate) fn side_summary(&self, side: PairSide) -> Option<&PoolRoutingSummary> {
        let (kind, pool) = match side {
            PairSide::Prefill => (self.wire.pools().0, &self.prefill),
            PairSide::Decode => (self.wire.pools().1, &self.decode_pool),
            _ => return None,
        };
        Arc::ptr_eq(self.generation.pool(kind), pool)
            .then(|| self.generation.pool_summary(kind).map(Arc::as_ref))
            .flatten()
    }

    /// Build once per index on first use by the engine. Concurrent callers wait for initialization.
    fn published(&self) -> &Published {
        let (prefill, decode) = self.wire.pools();
        let list = |kind: RoutingPool, pool: &Workers| {
            let matches = Arc::ptr_eq(self.generation.pool(kind), pool);
            let summary = matches
                .then(|| self.generation.pool_summary(kind).cloned())
                .flatten();
            let index = matches
                .then(|| self.generation.pool_member_index(kind).cloned())
                .flatten();
            PublishedList::stating_with_summary(Arc::clone(pool), stated_facts(pool), summary)
                .with_member_index(index)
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
            group_of: Vec::new(),
            by_group: Vec::new(),
            refusal: None,
            generation: Arc::new(RoutingSnapshot::of(Arc::from([]))),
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

    thread_local! {
        /// How often two lists of decodes were compared.
        pub(super) static COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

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
    fn a_list_is_compared_only_with_those_that_can_be_equal() {
        const SIDE: usize = 48;
        let side = |role: WorkerType, labels: Vec<Option<(&str, usize)>>| -> Workers {
            let each = labels.into_iter().enumerate();
            each.map(|(at, label)| {
                let made = BasicWorkerBuilder::new(format!("grpc://{role}:{at}"))
                    .model(ModelCard::new("m"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(no_health_check());
                let made = match label {
                    Some((name, value)) => made.label(name, value.to_string()),
                    None => made,
                };
                Arc::new(made.build()) as Arc<dyn Worker>
            })
            .collect()
        };
        let build = |own: &str, decodes: Vec<Option<(&str, usize)>>| {
            let prefills = (0..SIDE).map(|at| Some((own, at))).collect();
            let prefills = side(WorkerType::Prefill, prefills);
            let decodes = side(WorkerType::Decode, decodes);
            COMPARED.set(0);
            let index = PdPairIndex::build(prefills, decodes, PdWire::Grpc, PdPairingMode::Lenient);
            let groups: std::collections::BTreeSet<_> = index.group_of.iter().copied().collect();
            (groups.len(), index.partners[0].len(), COMPARED.get())
        };
        // Each prefill's decodes are those that state no protocol, and then one of its own.
        let own = (0..SIDE).map(|at| Some(("pairing_protocol", at)));
        let decodes = std::iter::repeat_n(None, SIDE).chain(own).collect();
        assert_eq!(build("pairing_protocol", decodes), (SIDE, SIDE + 1, 0));
        // Unlike versions with the same decodes: each list is compared with the first alone.
        assert_eq!(build("version", vec![None; SIDE]), (1, SIDE, SIDE - 1));
    }

    #[test]
    fn a_group_is_the_prefills_of_one_wire_that_share_equal_lists() {
        use RuntimeType::{TokenSpeed, Unspecified, Vllm};
        type Stated = (RuntimeType, ConnectionMode, &'static str, &'static str);
        let (grpc, zmq) = (ConnectionMode::Grpc, ConnectionMode::Zmq);
        let of = |side: &str, role: WorkerType, stated: &[Stated]| -> Workers {
            let each = stated.iter().enumerate();
            let build = |(at, (runtime, connection, connector, version)): (usize, &Stated)| {
                let made = BasicWorkerBuilder::new(format!("grpc://{side}:{at}"))
                    .model(ModelCard::new("m"))
                    .worker_type(role)
                    .connection_mode(*connection)
                    .runtime_type(*runtime)
                    .kv_connector(*connector)
                    .label("version", *version)
                    .health_config(no_health_check());
                Arc::new(made.build()) as Arc<dyn Worker>
            };
            each.map(build).collect()
        };
        let (nixl, mooncake) = ("NixlConnector", "MooncakeConnector");
        let groups = |prefills: &[Stated], decodes: &[Stated], mode| {
            let decodes = of("d", WorkerType::Decode, decodes);
            let prefills = of("p", WorkerType::Prefill, prefills);
            let index = PdPairIndex::build(prefills, decodes, PdWire::Grpc, mode);
            let ports = |workers: &[Arc<dyn Worker>]| -> String {
                let ports = workers.iter().filter_map(|w| w.url().rsplit(':').next());
                ports.collect()
            };
            let group = |at: &usize| index.group_of[*at];
            let groups = index.by_group.chunk_by(|a, b| group(a) == group(b));
            groups
                .map(|group| {
                    let prefills: Vec<_> =
                        group.iter().map(|at| index.prefill[*at].clone()).collect();
                    format!(
                        "{} to {}",
                        ports(&prefills),
                        ports(&index.partners[group[0]])
                    )
                })
                .collect::<Vec<_>>()
        };
        let (lenient, off) = (PdPairingMode::Lenient, PdPairingMode::Off);
        let decodes = [(Vllm, grpc, nixl, "1"), (Vllm, grpc, mooncake, "1")];
        let versions = [(Vllm, grpc, nixl, "1"), (Vllm, grpc, nixl, "2"), decodes[1]];
        assert_eq!(groups(&versions, &decodes, lenient), ["01 to 0", "2 to 1"]);
        assert_eq!(groups(&versions, &decodes, off), ["012 to 01"]);
        let runtimes = [(Vllm, grpc, nixl, "1"), (Unspecified, grpc, nixl, "1")];
        assert_eq!(groups(&runtimes, &decodes, off), ["0 to 01", "1 to 01"]);
        let wires = [grpc, zmq, grpc].map(|wire| (TokenSpeed, wire, nixl, "1"));
        assert_eq!(groups(&wires, &wires[..1], off), ["02 to 0", "1 to 0"]);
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
        assert!(prefills.member_index().is_none() && decodes.member_index().is_none());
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
        assert!(Arc::ptr_eq(
            prefills.member_index().expect("prefill member index"),
            index
                .generation()
                .pool_member_index(RoutingPool::GrpcPrefill)
                .expect("generation prefill member index"),
        ));
        assert!(Arc::ptr_eq(
            decodes.member_index().expect("decode member index"),
            index
                .generation()
                .pool_member_index(RoutingPool::GrpcDecode)
                .expect("generation decode member index"),
        ));
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_pair_rows;
