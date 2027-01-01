use std::{
    any::Any,
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{BasicWorker, ConnectionMode, WorkerMetadata, MOONCAKE_CONNECTOR, NIXL_CONNECTOR},
        error::WorkerResult,
    },
    labels::MM_PROCESSOR_LABEL,
    pd::pairing::PdPairingMode,
    test_support::no_health_check,
};

use super::{tests::grpc_wire, *};
use crate::{
    config::types::PolicyConfig,
    policies::PolicyFactory,
    routers::{
        common::{placement::tests::engine_on, snapshot::test_support::counted},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "test-model-walks";
const SIDE: usize = 64;
const FEW: usize = SIDE / 4;

#[derive(Clone, Copy, Debug)]
struct Kind {
    runtime: RuntimeType,
    connection: ConnectionMode,
    connector: Option<&'static str>,
    protocol: Option<usize>,
    window: Option<u32>,
    sees: bool,
    mm_processor: Option<&'static str>,
}

const WIDE: Kind = Kind {
    runtime: RuntimeType::Vllm,
    connection: ConnectionMode::Grpc,
    connector: Some(NIXL_CONNECTOR),
    protocol: None,
    window: Some(4096),
    sees: true,
    mm_processor: None,
};
const NARROW: Kind = Kind {
    window: Some(64),
    ..WIDE
};
const BLIND: Kind = Kind {
    sees: false,
    ..WIDE
};
const UNSTATED: Kind = Kind {
    runtime: RuntimeType::Unspecified,
    ..WIDE
};

fn of_kind(at: usize, role: WorkerType, kind: Kind) -> BasicWorkerBuilder {
    let scheme = match kind.connection {
        ConnectionMode::Http => "http",
        ConnectionMode::Grpc | ConnectionMode::Zmq => "grpc",
    };
    let card = ModelCard::new(MODEL);
    let card = match kind.window {
        Some(window) => card.with_context_length(window),
        None => card,
    };
    let mut worker = BasicWorkerBuilder::new(format!("{scheme}://{role}:{at}"))
        .model(card)
        .worker_type(role)
        .connection_mode(kind.connection)
        .runtime_type(kind.runtime)
        .label("supports_vision", kind.sees.to_string())
        .health_config(no_health_check());
    if let Some(connector) = kind.connector {
        worker = worker.kv_connector(connector);
    }
    if let Some(protocol) = kind.protocol {
        worker = worker.label("pairing_protocol", protocol.to_string());
    }
    if let Some(processor) = kind.mm_processor {
        worker = worker.label(MM_PROCESSOR_LABEL, processor);
    }
    worker
}

struct Fleet {
    registry: Arc<WorkerRegistry>,
    mode: PdPairingMode,
    pairs: Arc<PdPairIndex>,
    reads: Arc<AtomicUsize>,
}

impl Fleet {
    fn new(prefills: &[Kind], decodes: &[Kind], mode: PdPairingMode) -> Self {
        Self::on_wire(prefills, decodes, PdWire::Grpc, mode)
    }

    fn on_wire(prefills: &[Kind], decodes: &[Kind], wire: PdWire, mode: PdPairingMode) -> Self {
        let each = prefills.iter().enumerate();
        let prefills = each.map(|(at, kind)| of_kind(at, WorkerType::Prefill, *kind).build());
        Self::of_wire(prefills.collect(), decodes, wire, mode)
    }

    fn of(prefills: Vec<BasicWorker>, decodes: &[Kind], mode: PdPairingMode) -> Self {
        Self::of_wire(prefills, decodes, PdWire::Grpc, mode)
    }

    fn of_wire(
        prefills: Vec<BasicWorker>,
        decodes: &[Kind],
        wire: PdWire,
        mode: PdPairingMode,
    ) -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        let reads = Arc::new(AtomicUsize::new(0));
        let each = decodes.iter().enumerate();
        let decodes = each.map(|(at, kind)| of_kind(at, WorkerType::Decode, *kind).build());
        for worker in prefills.into_iter().chain(decodes) {
            let worker = counted(worker, Arc::clone(&reads));
            registry.register(worker).expect("a new worker");
        }
        let pairs = registry.get_routing_snapshot(MODEL).pd_pairs(wire, mode);
        Self {
            registry,
            mode,
            pairs,
            reads,
        }
    }

    fn policies(&self, engine: bool) -> Arc<PolicyRegistry> {
        let policies = if engine {
            PolicyRegistry::for_engine(PolicyConfig::RoundRobin, Default::default())
        } else {
            PolicyRegistry::new(PolicyConfig::RoundRobin)
        };
        let policies = policies.with_pd_pairing_mode(self.mode);
        if engine {
            let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
            engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));
        } else {
            let turns = || PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
            policies.set_prefill_policy(turns());
            policies.set_decode_policy(turns());
        }
        Arc::new(policies)
    }

    fn stage(&self, engine: bool) -> WorkerSelectionStage {
        let mode = WorkerSelectionMode::PrefillDecode;
        WorkerSelectionStage::new(
            Arc::clone(&self.registry),
            self.policies(engine),
            mode,
            None,
        )
    }

    async fn checked(
        &self,
        wire: Option<WireConstraint>,
        demand: PairDemands,
        caller: Option<CandidateFilter<'_>>,
    ) -> String {
        let inputs = PlacementInputs {
            candidate_filter: caller,
            ..Default::default()
        };
        let answer = WorkerSelectionStage::with_pd_pair_inputs(
            MODEL,
            inputs,
            wire,
            demand,
            &self.pairs,
            |_| Ok(()),
        );
        match answer {
            Ok(()) => said(Ok(())).await,
            Err(PdSelectionFailure::Context(refusal)) => said(Err(*refusal)).await,
            Err(other) => format!("{other:?}"),
        }
    }

    fn reads(&self) -> usize {
        self.reads.swap(0, Ordering::Relaxed)
    }
}

async fn said(answer: Result<(), Response>) -> String {
    let Err(refusal) = answer else {
        return "held".to_owned();
    };
    let body = axum::body::to_bytes(refusal.into_body(), 1 << 16).await;
    String::from_utf8_lossy(&body.expect("a body")).into_owned()
}

fn text(input_tokens: usize) -> PairDemands {
    PairDemands::default().with_context(ContextRequirements::of_counts(input_tokens, 10))
}

fn pair_unheld_every_pair(
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    context: ContextRequirements,
    model_id: &str,
    takes_media: &dyn Fn(&dyn Worker, &dyn Worker) -> bool,
) -> Result<(), Response> {
    if context.binds_nobody() {
        return Ok(());
    }
    let mut largest = None;
    let mut widest_decode = None;
    for (prefill, partners) in pairs.prefill.iter().zip(&pairs.partners) {
        if !WireConstraint::admits(wire, prefill.as_ref()) {
            continue;
        }
        let runtime = prefill.metadata().spec.runtime_type;
        for decode in partners.iter().filter(|decode| {
            WireConstraint::admits(wire, decode.as_ref())
                && decode.metadata().spec.runtime_type == runtime
                && takes_media(prefill.as_ref(), decode.as_ref())
        }) {
            if context.admits(prefill.as_ref(), model_id)
                && context.admits(decode.as_ref(), model_id)
            {
                return Ok(());
            }
            let limit = pair_context_length(prefill.as_ref(), decode.as_ref(), model_id);
            largest = largest.max(limit);
            if limit.is_none_or(|limit| context.input_fits(limit)) {
                widest_decode = widest_decode.max(decode.context_length(model_id));
            }
        }
    }
    context.enforce_for_pair(largest, widest_decode, model_id)
}

#[test]
fn a_pick_asks_a_shared_list_of_decodes_once_and_not_once_a_prefill() {
    let last = |usual: Kind, last: Kind| {
        let mut decodes = [usual; SIDE];
        decodes[SIDE - 1] = last;
        decodes
    };
    let half = |at| if at < SIDE / 2 { WIDE } else { UNSTATED };
    let two_runtimes: [Kind; SIDE] = std::array::from_fn(half);
    let unlike_windows: [Kind; SIDE] = std::array::from_fn(|at| Kind {
        window: u32::try_from(4096 + at).ok(),
        ..WIDE
    });
    let alternating: [Kind; SIDE] = std::array::from_fn(|at| Kind {
        protocol: Some(at % 2),
        ..WIDE
    });
    let alt_decodes = |usual: Kind, last: Kind| {
        let mut decodes = Vec::with_capacity(2 * SIDE);
        for proto in 0..2 {
            for at in 0..SIDE {
                let base = if at + 1 == SIDE { last } else { usual };
                decodes.push(Kind {
                    protocol: Some(proto),
                    ..base
                });
            }
        }
        decodes
    };
    let (stated, unstated) = (WIDE.runtime, UNSTATED.runtime);
    let image = PairDemands::new(true, true);
    let mut walked = Vec::new();
    for (pool, prefills, runtime, mode, lists, alt) in [
        (
            "one list lenient",
            unlike_windows,
            stated,
            PdPairingMode::Lenient,
            1,
            false,
        ),
        (
            "one list strict",
            unlike_windows,
            stated,
            PdPairingMode::Strict,
            1,
            false,
        ),
        (
            "alternating protocols strict",
            alternating,
            stated,
            PdPairingMode::Strict,
            2,
            true,
        ),
        (
            "alternating protocols lenient",
            alternating,
            stated,
            PdPairingMode::Lenient,
            2,
            true,
        ),
        (
            "one runtime apart",
            two_runtimes,
            stated,
            PdPairingMode::Off,
            2,
            false,
        ),
        (
            "no decode states a runtime",
            unlike_windows,
            unstated,
            PdPairingMode::Lenient,
            2,
            false,
        ),
    ] {
        for (request, usual, tail, demand, placed) in [
            ("one holds", NARROW, WIDE, text(1000), true),
            ("none holds", NARROW, NARROW, text(1000), false),
            ("one sees", BLIND, WIDE, image, true),
            ("none sees", BLIND, BLIND, image, true),
        ] {
            let decodes: Vec<Kind> = if alt {
                alt_decodes(usual, tail)
            } else {
                last(usual, tail).to_vec()
            }
            .into_iter()
            .map(|kind| Kind { runtime, ..kind })
            .collect();
            let fleet = Fleet::new(&prefills, &decodes, mode);
            for engine in [false, true] {
                let case = format!("{pool}, {request}, engine {engine}");
                let stage = fleet.stage(engine);
                let mut most = 0;
                for turn in 0..3 {
                    fleet.reads();
                    let inputs = PlacementInputs::default();
                    let pair = stage.select_pd_pair(MODEL, inputs, None, None, demand);
                    assert_eq!(pair.is_ok(), placed, "{case}");
                    most = most.max(if turn == 0 { 0 } else { fleet.reads() });
                }
                if most > lists * FEW * 2 * SIDE {
                    walked.push(format!("{case}: {most} reads of {SIDE} workers a side"));
                }
            }
        }
    }

    let http_wide = Kind {
        connection: ConnectionMode::Http,
        ..WIDE
    };
    let http_prefills = [http_wide; SIDE];
    let http_decodes = [http_wide; SIDE];
    let fleet = Fleet::on_wire(
        &http_prefills,
        &http_decodes,
        PdWire::Http,
        PdPairingMode::Lenient,
    );
    let policies = fleet.policies(false);
    let only_last_url = format!("http://{}:{}", WorkerType::Decode, SIDE - 1);
    let only_last = |w: &dyn Worker| {
        *w.worker_type() == WorkerType::Prefill || w.url() == only_last_url.as_str()
    };
    let no_decode = |w: &dyn Worker| *w.worker_type() == WorkerType::Prefill;
    for (case, filter, placed) in [
        ("http one open", &only_last as CandidateFilter<'_>, true),
        ("http none open", &no_decode as CandidateFilter<'_>, false),
    ] {
        fleet.reads();
        let inputs = PlacementInputs {
            candidate_filter: Some(filter),
            ..Default::default()
        };
        let picked = placement::select_pair(
            &fleet.registry,
            &policies,
            MODEL,
            &fleet.pairs,
            None,
            None,
            inputs,
            placement::Stated::nothing,
            None,
        );
        assert_eq!(picked.is_ok(), placed, "{case}");
        let reads = fleet.reads();
        if reads > FEW * 2 * SIDE {
            walked.push(format!("{case}: {reads} reads of {SIDE} workers a side"));
        }
    }

    assert!(walked.is_empty(), "{walked:#?}");
}

#[tokio::test]
async fn refusal_and_unique_lists_never_read_more_than_pair_by_pair() {
    let own = |kind: Kind, protocol| Kind {
        protocol: Some(protocol),
        ..kind
    };
    let decodes_with_shared = |kind: Kind| -> Vec<Kind> {
        let each = (0..SIDE).map(|at| own(kind, at));
        std::iter::repeat_n(kind, SIDE).chain(each).collect()
    };
    let prefills_last = |ahead: Kind, last: Kind| -> Vec<Kind> {
        let ahead = (1..SIDE).map(|at| own(ahead, at));
        ahead.chain([own(last, SIDE)]).collect()
    };
    let unique_one = |kind: Kind| -> Vec<Kind> { (0..SIDE).map(|at| own(kind, at)).collect() };
    let increasing_narrow: Vec<Kind> = (0..SIDE)
        .map(|at| Kind {
            protocol: Some(at),
            window: u32::try_from(at + 1).ok(),
            ..WIDE
        })
        .collect();
    let alt_prefills: Vec<Kind> = (0..SIDE).map(|at| own(WIDE, at % 2)).collect();
    let alt_decodes = vec![own(NARROW, 0), own(NARROW, 1)];
    let mid_decode = Kind {
        window: Some(100),
        ..WIDE
    };
    let context = ContextRequirements::of_counts(1000, 10);

    for (case, prefills, decodes, mode, image, most) in [
        (
            "64 wide prefills sharing 1 narrow decode",
            vec![WIDE; SIDE],
            vec![NARROW],
            PdPairingMode::Lenient,
            false,
            SIDE * 4,
        ),
        (
            "64 wide prefills alternating 2 protocols with 1 narrow decode each",
            alt_prefills,
            alt_decodes,
            PdPairingMode::Strict,
            false,
            SIDE * 4,
        ),
        (
            "64 narrow prefills with unique protocols and 1 wide decode each",
            unique_one(NARROW),
            unique_one(WIDE),
            PdPairingMode::Strict,
            false,
            SIDE * 4,
        ),
        (
            "64 narrow prefills with increasing windows and 1 wide decode each",
            increasing_narrow,
            unique_one(WIDE),
            PdPairingMode::Strict,
            false,
            usize::MAX,
        ),
        (
            "the last prefill holds it",
            prefills_last(NARROW, WIDE),
            decodes_with_shared(WIDE),
            PdPairingMode::Lenient,
            false,
            FEW * SIDE,
        ),
        (
            "no prefill holds it",
            prefills_last(NARROW, NARROW),
            decodes_with_shared(WIDE),
            PdPairingMode::Lenient,
            false,
            usize::MAX,
        ),
        (
            "no decode holds it",
            prefills_last(WIDE, WIDE),
            decodes_with_shared(NARROW),
            PdPairingMode::Lenient,
            false,
            usize::MAX,
        ),
        (
            "the last prefill alone sees, and no decode holds it",
            prefills_last(BLIND, WIDE),
            decodes_with_shared(NARROW),
            PdPairingMode::Lenient,
            true,
            usize::MAX,
        ),
        (
            "narrow prefill early break does not hide a later wide decode",
            vec![NARROW, WIDE],
            vec![mid_decode, WIDE],
            PdPairingMode::Lenient,
            false,
            usize::MAX,
        ),
        (
            "narrow prefill on single-decode list preserves refusal for later wide prefill",
            vec![NARROW, WIDE],
            vec![mid_decode],
            PdPairingMode::Lenient,
            false,
            usize::MAX,
        ),
    ] {
        let fleet = Fleet::new(&prefills, &decodes, mode);
        fleet.reads();
        let takes = |prefill: &dyn Worker, _: &dyn Worker| !image || vision_capable(prefill);
        let expected = pair_unheld_every_pair(&fleet.pairs, None, context, MODEL, &takes);
        let pair_by_pair = fleet.reads();
        let demand = PairDemands::new(image, image).with_context(context);
        let answer = fleet.checked(None, demand, None).await;
        let reads = fleet.reads();
        assert_eq!(answer, said(expected).await, "{case}");
        assert!(
            reads <= pair_by_pair.min(most),
            "{case}: {reads} reads, {pair_by_pair} pair by pair (cap {most})"
        );
    }
}

#[derive(Debug)]
struct RecoveringPrefill {
    inner: Arc<BasicWorker>,
    peer: Arc<BasicWorker>,
    triggers_after: usize,
    reads: AtomicUsize,
}

#[async_trait]
impl Worker for RecoveringPrefill {
    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }
    fn load(&self) -> usize {
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    fn kv_engine_id(&self) -> Option<String> {
        let seen = self.reads.fetch_add(1, Ordering::Relaxed);
        if seen == self.triggers_after {
            self.inner
                .refresh_kv_engine_id(Some("wide-recovered".to_owned()));
            self.peer
                .refresh_kv_engine_id(Some("narrow-recovered".to_owned()));
        }
        self.inner.kv_engine_id()
    }
    fn context_length(&self, model_id: &str) -> Option<u32> {
        self.inner.context_length(model_id)
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

/// Media identity comes from the prefill, so each prefill must be judged live with its decodes.
#[tokio::test]
async fn a_decode_that_takes_the_medias_identity_is_judged_with_each_prefill() {
    let mooncake_kind = |window, sees| Kind {
        connector: Some(MOONCAKE_CONNECTOR),
        window: Some(window),
        sees,
        mm_processor: Some("inprocess"),
        ..WIDE
    };
    let prefill = |at, window, id: Option<&str>| {
        let prefill = of_kind(at, WorkerType::Prefill, mooncake_kind(window, true));
        match id {
            Some(id) => prefill.kv_engine_id(id).build(),
            None => prefill.build(),
        }
    };
    let decode = mooncake_kind(4096, false);
    let demand = PairDemands::new(true, true)
        .with_media_refs(true, PipelinePin::Any, false)
        .with_refs_stripped_decode(true)
        .with_context(ContextRequirements::of_counts(1000, 10));
    for (windows, answer) in [([4096, 4096], "held"), ([4096, 64], "is 64 tokens")] {
        for known_first in [false, true] {
            let mut prefills = vec![
                prefill(0, windows[0], None),
                prefill(1, windows[1], Some("known")),
            ];
            if known_first {
                prefills.reverse();
            }
            let fleet = Fleet::of(prefills, &[decode], PdPairingMode::Lenient);
            let said = fleet.checked(None, demand, None).await;
            assert!(said.contains(answer), "{windows:?}, {known_first}: {said}");
        }
    }

    let wide = Arc::new(prefill(0, 4096, None));
    let narrow = Arc::new(prefill(1, 64, None));
    let registry = Arc::new(WorkerRegistry::new());
    let recovering: Arc<dyn Worker> = Arc::new(RecoveringPrefill {
        inner: Arc::clone(&wide),
        peer: Arc::clone(&narrow),
        triggers_after: 1,
        reads: AtomicUsize::new(0),
    });
    registry.register(recovering).expect("wide prefill");
    registry
        .register(narrow as Arc<dyn Worker>)
        .expect("narrow prefill");
    registry
        .register(Arc::new(of_kind(0, WorkerType::Decode, decode).build()))
        .expect("decode");
    let pairs = registry
        .get_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, PdPairingMode::Lenient);
    let answer = WorkerSelectionStage::with_pd_pair_inputs(
        MODEL,
        PlacementInputs::default(),
        None,
        demand,
        &pairs,
        |_| Ok(()),
    );
    assert!(
        answer.is_ok(),
        "live engine-id recovery must not produce false context refusal: {answer:?}"
    );
}

#[tokio::test]
async fn random_pools_are_answered_as_by_asking_every_pair() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut roll = |sides: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state >> 33).expect("31 bits") % sides
    };
    let (mut held, mut refused, mut unseen) = (0, 0, 0);
    for pool in 0..700 {
        let mut kinds = || -> Vec<Kind> {
            let most = roll(5);
            let kind = |_| {
                let (runtime, connection) = [
                    (RuntimeType::Vllm, ConnectionMode::Grpc),
                    (RuntimeType::Vllm, ConnectionMode::Grpc),
                    (RuntimeType::Unspecified, ConnectionMode::Grpc),
                    (RuntimeType::TokenSpeed, ConnectionMode::Grpc),
                    (RuntimeType::TokenSpeed, ConnectionMode::Zmq),
                ][roll(5)];
                Kind {
                    runtime,
                    connection,
                    connector: [Some(NIXL_CONNECTOR), Some(MOONCAKE_CONNECTOR), None][roll(3)],
                    protocol: [None, None, Some(1), Some(2)][roll(4)],
                    window: [None, Some(64), Some(128), Some(2048), Some(4096)][roll(5)],
                    sees: roll(2) == 0,
                    mm_processor: None,
                }
            };
            (0..=most).map(kind).collect()
        };
        let (prefills, decodes) = (kinds(), kinds());
        let mode = [
            PdPairingMode::Strict,
            PdPairingMode::Lenient,
            PdPairingMode::Off,
        ][roll(3)];
        let fleet = Fleet::new(&prefills, &decodes, mode);
        let pairs = &fleet.pairs;
        for _ in 0..4 {
            let image = roll(2) == 0;
            let wire = [None, None, Some(grpc_wire(RuntimeType::Vllm))][roll(3)];
            let use_caller = roll(4) == 0;
            let skip_even = |w: &dyn Worker| !w.url().ends_with(":0");
            let caller: Option<CandidateFilter<'_>> = use_caller.then_some(&skip_even);
            let input = [0, 100, 1000, 3000, 9000][roll(5)];
            let scoring = roll(5) == 0;
            let output = [None, Some(10), Some(1500), Some(5000)][roll(4)];
            let context = ContextRequirements::of_demand(input, scoring, output);
            let case = format!(
                "pool {pool}: {prefills:?} to {decodes:?}, {mode:?}, image {image}, {wire:?}, caller {use_caller}, {context:?}"
            );
            let runtime = |w: &dyn Worker| w.metadata().spec.runtime_type;
            let on_wire = |w: &dyn Worker| WireConstraint::admits(wire, w);
            let caller_ok = |w: &dyn Worker| caller.is_none_or(|keep| keep(w));
            let paired: Vec<_> = (pairs.prefill.iter().zip(&pairs.partners))
                .flat_map(|(p, list)| list.iter().map(move |d| (p.as_ref(), d.as_ref())))
                .filter(|(p, d)| on_wire(*p) && on_wire(*d))
                .collect();
            let alike = || paired.iter().filter(|(p, d)| runtime(*p) == runtime(*d));
            let seen = alike().any(|(p, d)| {
                caller_ok(*p) && caller_ok(*d) && vision_capable(*p) && vision_capable(*d)
            });
            let takes = |p: &dyn Worker, d: &dyn Worker| {
                !image || vision_capable(p) && (vision_capable(d) || !seen)
            };
            let blind = image && alike().count() > 0 && !alike().any(|(p, _)| vision_capable(*p));
            let expected = if blind {
                "NoVisionCapablePrefill".to_owned()
            } else {
                said(pair_unheld_every_pair(pairs, wire, context, MODEL, &takes)).await
            };
            let demand = PairDemands::new(image, image).with_context(context);
            let answer = fleet.checked(wire, demand, caller).await;
            assert_eq!(answer, expected, "{case}");
            if expected != "held" {
                *(if blind { &mut unseen } else { &mut refused }) += 1;
                continue;
            }
            held += 1;

            let open = |own: bool| -> BTreeSet<&str> {
                let fits = |w| caller_ok(w) && context.admits(w, MODEL);
                let own_runtime = |p, d| runtime(p).is_specified() && runtime(p) == runtime(d);
                paired
                    .iter()
                    .filter(|(p, d)| takes(*p, *d) && fits(*p) && fits(*d))
                    .filter(|(p, d)| !own || own_runtime(*p, *d))
                    .map(|(p, _)| p.url())
                    .collect()
            };
            let own = open(true);
            let expected_prefills = if own.is_empty() { open(false) } else { own };
            let stage = fleet.stage(false);
            let mut placed = BTreeSet::new();
            for _ in 0..pairs.prefill.len() {
                let inputs = PlacementInputs {
                    candidate_filter: caller,
                    ..Default::default()
                };
                if let Ok((prefill, _, _)) = stage.select_pd_pair(MODEL, inputs, wire, None, demand)
                {
                    placed.insert(prefill.url().to_owned());
                }
            }
            assert!(
                placed.iter().map(String::as_str).eq(expected_prefills),
                "{case}: {placed:?}"
            );
        }
    }
    let seen = [held, refused, unseen];
    assert!(seen.iter().all(|count| *count > 50), "{seen:?}");
}
