use std::sync::{Arc, OnceLock};

use rustc_hash::FxHashSet;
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
    /// still requires matching prepared inputs and the NIXL Push handshake.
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
        let mut by_descriptor: Vec<(&PdPairing, Workers)> = Vec::new();
        let mut prefill: Vec<Arc<dyn Worker>> = Vec::new();
        let mut partners: Vec<Workers> = Vec::new();
        let mut reasons = Vec::new();
        for worker in prefill_pool.iter() {
            let descriptor = worker.pd_pairing();
            let list = match by_descriptor.iter().find(|(d, _)| *d == descriptor) {
                Some((_, list)) => Arc::clone(list),
                None => {
                    let list = compatible_decodes(&decode_pool, |d| {
                        let Some(reason) = wire.mismatch(descriptor, d.pd_pairing(), mode) else {
                            return true;
                        };
                        if prefill.is_empty() && !reasons.contains(&reason) {
                            reasons.push(reason);
                        }
                        false
                    });
                    by_descriptor.push((descriptor, Arc::clone(&list)));
                    list
                }
            };
            if !list.is_empty() {
                prefill.push(Arc::clone(worker));
                partners.push(list);
            }
        }
        let refusal = (prefill.is_empty() && !prefill_pool.is_empty() && !decode_pool.is_empty())
            .then(|| {
                let prefills = by_descriptor.iter().map(|&(descriptor, _)| descriptor);
                let decodes: FxHashSet<_> = decode_pool.iter().map(|d| d.pd_pairing()).collect();
                let mut mismatches: Vec<_> =
                    reasons.into_iter().map(PairingMismatch::describe).collect();
                mismatches.sort_unstable();
                PairingRefusal {
                    prefill: pairing_keys(prefills),
                    decode: pairing_keys(decodes.into_iter()),
                    mismatches,
                }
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
            refusal: None,
            generation: Arc::new(RoutingSnapshot::of(Arc::from([]))),
            published: OnceLock::new(),
        }
    }
}

/// Remembers up to two recent decode-list answers by partner-list identity and key. Each answer
/// must cover the whole list and depend only on that list and key while the cache lives.
pub(crate) struct LastList<'a, K, T>([Option<(&'a Workers, K, T)>; 2]);

impl<'a, K: Copy + PartialEq, T: Copy> LastList<'a, K, T> {
    pub(crate) const fn new() -> Self {
        Self([None, None])
    }

    pub(crate) fn get(&mut self, list: &Workers, key: K) -> Option<T> {
        for slot in 0..2 {
            let Some((asked, of, answer)) = self.0[slot] else {
                continue;
            };
            if Arc::ptr_eq(asked, list) && of == key {
                if slot == 1 {
                    self.0.swap(0, 1);
                }
                return Some(answer);
            }
        }
        None
    }

    /// Exposed alongside `get` for walks that may exit early and must skip caching a partial scan.
    /// Store only a complete whole-list answer whose other inputs stay fixed while the cache lives.
    pub(crate) fn set(&mut self, list: &'a Workers, key: K, answer: T) {
        self.0[1] = self.0[0];
        self.0[0] = Some((list, key, answer));
    }

    pub(crate) fn get_or_ask(&mut self, list: &'a Workers, key: K, ask: impl FnOnce() -> T) -> T {
        if let Some(answer) = self.get(list, key) {
            return answer;
        }
        let answer = ask();
        self.set(list, key, answer);
        answer
    }
}

fn compatible_decodes(pool: &Workers, mut pairs: impl FnMut(&Arc<dyn Worker>) -> bool) -> Workers {
    let Some(first_miss) = pool.iter().position(|d| !pairs(d)) else {
        return Arc::clone(pool);
    };
    pool[..first_miss]
        .iter()
        .chain(pool[first_miss + 1..].iter().filter(|d| pairs(d)))
        .cloned()
        .collect()
}

fn pairing_keys<'a>(descriptors: impl Iterator<Item = &'a PdPairing>) -> Vec<String> {
    let mut keys: Vec<String> = descriptors.map(PdPairing::key).collect();
    keys.sort();
    keys.dedup();
    keys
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
    fn compatible_decodes_checks_each_candidate_once_and_keeps_pool_order() {
        let pool: Workers = Arc::from([
            worker("grpc://a", WorkerType::Decode, None),
            worker("grpc://b", WorkerType::Decode, None),
            worker("grpc://c", WorkerType::Decode, None),
        ]);
        for mask in 0..8 {
            let mut seen = Vec::new();
            let list = compatible_decodes(&pool, |worker| {
                let i = seen.len();
                seen.push(Arc::clone(worker));
                mask & (1 << i) != 0
            });
            assert_eq!(urls(&seen), urls(&pool));
            let expected: Vec<_> = urls(&pool)
                .into_iter()
                .enumerate()
                .filter_map(|(i, url)| (mask & (1 << i) != 0).then_some(url))
                .collect();
            assert_eq!(urls(&list), expected);
            assert_eq!(Arc::ptr_eq(&list, &pool), mask == 7);
        }
    }

    #[test]
    fn repeated_version_mismatches_do_not_allocate_a_reason_per_pair() {
        let pool = |role, version: &str| -> Workers {
            (0..128)
                .map(|i| {
                    let w = BasicWorkerBuilder::new(format!("grpc://{version}:{i}"))
                        .worker_type(role)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                        .kv_connector("NixlConnector")
                        .label("version", version)
                        .build();
                    Arc::new(w) as Arc<dyn Worker>
                })
                .collect()
        };
        let p = pool(WorkerType::Prefill, "1");
        let d = pool(WorkerType::Decode, "2");
        let index = PdPairIndex::build(
            Arc::clone(&p),
            Arc::clone(&d),
            PdWire::Grpc,
            PdPairingMode::Strict,
        );
        let reason = index.refusal.expect("strict version mismatch");
        assert_eq!(reason.mismatches, ["version"]);
        assert!(reason.mismatches.capacity() < p.len());
        let index = PdPairIndex::build(p, Arc::clone(&d), PdWire::Grpc, PdPairingMode::Lenient);
        assert!(index.partners.iter().all(|peers| Arc::ptr_eq(peers, &d)));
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
