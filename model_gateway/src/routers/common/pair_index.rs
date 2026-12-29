use std::sync::{Arc, OnceLock};

use smg_grand_central::engine::{LentList, PairSide, PartnerClasses, PublishedList};
use smg_worker::{
    identity::basic::Worker,
    labels,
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
    /// The prefills by their descriptor, with the decodes they hand off to.
    pub handoffs: Vec<(Vec<Arc<dyn Worker>>, Workers)>,
    /// Set when both pools have workers and no pair is compatible.
    pub refusal: Option<PairingRefusal>,
    generation: Arc<RoutingSnapshot>,
    published: OnceLock<Published>,
    media: OnceLock<Vec<[Arc<dyn Worker>; 2]>>,
}

#[derive(Debug)]
struct Published {
    lists: [PublishedList; 2],
    classes: PartnerClasses,
}

/// All that a rule given to [`PdPairIndex::media_pair`] may read of a worker.
fn media_statement(worker: &Arc<dyn Worker>) -> impl PartialEq + '_ {
    let facts: [fn(&dyn Worker) -> bool; 5] = [
        labels::accepts_media_refs,
        labels::runs_gateway_pipeline,
        labels::worker_applies_hints,
        labels::worker_takes_item_detail,
        labels::worker_language_model_only,
    ];
    let (stated, facts) = (worker.metadata(), facts.map(|fact| fact(worker.as_ref())));
    let (spec, schemes) = (&stated.spec, &stated.media_ref_schemes);
    (spec.runtime_type, &spec.kv_connector, facts, schemes)
}

/// The first of each group that states the same.
fn stating_apart<'a, const N: usize>(
    groups: impl Iterator<Item = [&'a Arc<dyn Worker>; N]>,
) -> Vec<[&'a Arc<dyn Worker>; N]> {
    groups.fold(Vec::new(), |mut apart: Vec<[_; N]>, group| {
        let stated = group.map(media_statement);
        if apart
            .iter()
            .all(|other| other.map(media_statement) != stated)
        {
            apart.push(group);
        }
        apart
    })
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
                prefill.push(Arc::clone(worker));
                partners.push(list);
            }
        }
        let mut handoffs: Vec<(Vec<Arc<dyn Worker>>, Workers)> = Vec::new();
        for (worker, list) in prefill.iter().zip(&partners) {
            let mut known = handoffs.iter_mut();
            match known.find(|(alike, _)| alike[0].pd_pairing() == worker.pd_pairing()) {
                Some((alike, _)) => alike.push(Arc::clone(worker)),
                None => handoffs.push((vec![Arc::clone(worker)], Arc::clone(list))),
            }
        }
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
            handoffs,
            refusal,
            generation,
            published: OnceLock::new(),
            media: OnceLock::new(),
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

    /// A pair that `takes` accepts, whatever its workers' health. It is asked of one pair for
    /// each distinct [`media_statement`] of both sides, found once an index.
    pub(crate) fn media_pair(
        &self,
        takes: &dyn Fn(&dyn Worker, &dyn Worker) -> bool,
    ) -> Option<&[Arc<dyn Worker>; 2]> {
        let classes = self.media.get_or_init(|| {
            let pairs = self.handoffs.iter().flat_map(|(prefills, decodes)| {
                let decodes = stating_apart(decodes.iter().map(|decode| [decode]));
                let prefills = stating_apart(prefills.iter().map(|prefill| [prefill]));
                let decodes = move |[p]: [_; 1]| decodes.clone().into_iter().map(move |[d]| [p, d]);
                prefills.into_iter().flat_map(decodes)
            });
            let apart = stating_apart(pairs).into_iter();
            apart.map(|pair| pair.map(Arc::clone)).collect()
        });
        let mut classes = classes.iter();
        classes.find(|[prefill, decode]| takes(prefill.as_ref(), decode.as_ref()))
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
            handoffs: Vec::new(),
            refusal: None,
            generation: Arc::new(RoutingSnapshot::of(Arc::from([]))),
            published: OnceLock::new(),
            media: OnceLock::new(),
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
    fn a_rule_about_media_is_asked_of_one_pair_for_each_statement() {
        let fleet = |side: &str, role: WorkerType| -> Workers {
            let stating = |at: usize| -> Arc<dyn Worker> {
                let connector = ["NixlConnector", "MooncakeConnector"][at % 2];
                let schemes = if at == 63 { "https,file" } else { "https" };
                let url = format!("grpc://{side}:{at}");
                let made = BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .kv_connector(connector)
                    .label("mm_processor", "inprocess")
                    .label("mm_media_ref_schemes", schemes)
                    .health_config(no_health_check());
                Arc::new(made.build())
            };
            (0..64).map(stating).collect()
        };
        let index = PdPairIndex::build(
            fleet("p", WorkerType::Prefill),
            fleet("d", WorkerType::Decode),
            PdWire::Grpc,
            PdPairingMode::Lenient,
        );
        let asks = |scheme: &str| {
            let asked = std::cell::Cell::new(0);
            let pair = index.media_pair(&|prefill, decode| {
                asked.set(asked.get() + 1);
                let takes = |w: &dyn Worker| w.metadata().media_ref_schemes.takes(scheme);
                takes(prefill) && takes(decode)
            });
            (pair.map(|pair| urls(pair).join(" ")), asked.get())
        };
        let (pair, asked) = asks("file");
        assert_eq!(pair.as_deref(), Some("grpc://p:63 grpc://d:63"));
        // The side of one connector states two things, that of the other one: five pairs stand for
        // the 2,048 there are.
        assert_eq!(asked, 5);
        let (pair, asked) = asks("ftp");
        assert_eq!((pair, asked), (None, 5));
        assert!(PdPairIndex::empty(PdWire::Grpc)
            .media_pair(&|_, _| true)
            .is_none());
    }

    #[test]
    fn each_fact_a_rule_about_media_reads_keeps_two_pairs_apart() {
        type Labels = &'static [(&'static str, &'static str)];
        type Rule = fn(&dyn Worker) -> bool;
        const IN_PROCESS: (&str, &str) = ("mm_processor", "inprocess");
        const NO_ENCODER: (&str, &str) = ("supports_vision", "false");
        const NIXL: (&str, &str) = ("kv_connector", "NixlConnector");
        let one_scheme: Rule = |w| w.metadata().media_ref_schemes.stated().count() == 1;
        let sglang: Rule = |w| w.metadata().spec.runtime_type == RuntimeType::Sglang;
        // Each row's two pairs differ in the one fact its rule reads.
        let rows: [(Rule, Labels, Labels); 8] = [
            (labels::accepts_media_refs, &[], &[IN_PROCESS]),
            (
                labels::runs_gateway_pipeline,
                &[IN_PROCESS],
                &[("mm_processor", "smg")],
            ),
            (
                labels::worker_applies_hints,
                &[],
                &[("mm_item_hints", "true")],
            ),
            (
                labels::worker_takes_item_detail,
                &[],
                &[("mm_item_detail", "true")],
            ),
            (labels::worker_language_model_only, &[], &[NO_ENCODER]),
            (
                labels::worker_takes_stripped_refs_side,
                &[NO_ENCODER],
                &[NO_ENCODER, NIXL],
            ),
            (sglang, &[], &[("runtime", "sglang")]),
            (one_scheme, &[], &[("mm_media_ref_schemes", "file")]),
        ];
        for (at, (rule, first, second)) in rows.into_iter().enumerate() {
            let stating = |role: WorkerType, pair: usize, stated: Labels| -> Arc<dyn Worker> {
                let made = BasicWorkerBuilder::new(format!("grpc://{role}:{pair}"))
                    .model(ModelCard::new("m"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(no_health_check());
                let made = stated.iter().fold(made, |made, (key, value)| match *key {
                    "kv_connector" => made.kv_connector(*value),
                    "runtime" => made.runtime_type(RuntimeType::Sglang),
                    _ => made.label(*key, *value),
                });
                Arc::new(made.build())
            };
            let side = |role| -> Workers {
                Arc::from([stating(role, 0, first), stating(role, 1, second)])
            };
            let (prefill, decode) = (side(WorkerType::Prefill), side(WorkerType::Decode));
            let index = PdPairIndex::build(prefill, decode, PdWire::Grpc, PdPairingMode::Lenient);
            let first = index.media_pair(&|p, d| !rule(p) && !rule(d)).is_some();
            let second = index.media_pair(&|p, d| rule(p) && rule(d)).is_some();
            assert_eq!((first, second), (true, true), "row {at}");
        }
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
