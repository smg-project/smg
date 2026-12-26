use std::{cell::RefCell, collections::BTreeMap, sync::mpsc, thread, time::Duration};

use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        port::HealthSink as _,
    },
    identity::builder::BasicWorkerBuilder,
    kv_events::port::{BatchFacts, BatchOutcome},
    registry::event::WorkerEvent,
    runtime::StallReason,
    worker::WorkerStatus as ObjectStatus,
};
use tokio::sync::broadcast::Receiver;

#[cfg(feature = "controller")]
pub(crate) use super::write::tests::{on_let_go, Replica as JournaledReplica};
use super::*;
pub(crate) use super::{
    status::tests::stand,
    write::tests::{keep_rows, lay_standing},
};
use crate::{
    store::{
        GatewayId, MembershipChange, MemoryStore, Overload, Registrant, WorkerFacts, WorkerPatch,
        WorkerStatus,
    },
    worker_host::{kv_tables, object, HealthAdapter, Members, SoleLead},
};

mod credentials;
mod event_lanes;
mod host_options;
mod ranks;
mod reconciliation;

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
const C: &str = "http://c:8000";
const D: &str = "http://d:8000";
const E: &str = "http://e:8000";
const F: &str = "http://f:8000";
const G: &str = "http://g:8000";

fn facts(key: &str, incarnation: u64) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        engine: key.to_string(),
        incarnation,
        models: vec!["m".to_string()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

fn rank_facts(key: &str, engine: &str, rank: u16) -> WorkerFacts {
    WorkerFacts {
        engine: engine.to_string(),
        dp_rank: rank,
        dp_size: 2,
        ..facts(key, 1)
    }
}

fn labelled(key: &str, incarnation: u64, tier: &str) -> WorkerFacts {
    WorkerFacts {
        labels: BTreeMap::from([("tier".to_string(), tier.to_string())]),
        ..facts(key, incarnation)
    }
}

fn labels(tier: &str) -> WorkerPatch {
    WorkerPatch {
        labels: Some(BTreeMap::from([("tier".to_string(), tier.to_string())])),
        ..WorkerPatch::default()
    }
}

fn told(events: &mut Receiver<WorkerEvent>) -> Vec<(&'static str, ObjectId)> {
    let mut told = Vec::new();
    while let Ok(event) = events.try_recv() {
        told.push(match event {
            WorkerEvent::Registered { worker_id, .. } => ("registered", worker_id),
            WorkerEvent::Replaced { worker_id, .. } => ("replaced", worker_id),
            WorkerEvent::Removed { worker_id, .. } => ("removed", worker_id),
            WorkerEvent::StatusChanged { worker_id, .. } => ("status", worker_id),
        });
    }
    told
}

struct Replica {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    events: Receiver<WorkerEvent>,
}

impl Replica {
    fn new() -> Self {
        let registry = Arc::new(WorkerRegistry::new());
        let events = registry.subscribe_events();
        Self {
            store: Arc::new(MemoryStore::new()),
            objects: Arc::new(Objects::new(registry)),
            events,
        }
    }

    fn lay_standing(&self) {
        lay_standing(&self.objects, &self.store);
    }

    fn keep_rows(&self) {
        keep_rows(&self.objects, &self.store);
    }

    fn told(&mut self) -> Vec<(&'static str, ObjectId)> {
        told(&mut self.events)
    }

    fn at(&self, url: &str) -> Arc<dyn Worker> {
        self.objects.registry().get_by_url(url).expect("an object")
    }

    fn write(&self, facts: WorkerFacts) -> WorkerId {
        let store = self.store.as_ref();
        let change = self.objects.upsert(store, facts, Registrant::Control);
        change.expect("the store takes the write").id()
    }

    fn id(&self, url: &str) -> ObjectId {
        self.objects.registry().get_id_by_url(url).expect("an id")
    }

    /// Prefer a row kept by the store, which can reflect a write that bypassed the holder.
    fn row(&self, url: &str) -> WorkerRow {
        let kept = self.store.by_key(url);
        let row = kept.or_else(|| self.objects.told_row_under(&self.store, url));
        row.expect("a row")
    }

    fn patch(&self, url: &str, patch: WorkerPatch) {
        let (store, row) = (self.store.as_ref(), self.row(url));
        let change = self.objects.patch(store, row.id, patch, row.revision);
        assert_eq!(change, Some(MembershipChange::Relabelled { id: row.id }));
    }

    fn remove(&self, url: &str) {
        let (store, row) = (self.store.as_ref(), self.row(url));
        let removed = self.objects.remove(store, row.id, row.revision);
        assert!(removed.is_some());
    }

    /// A direct patch or removal needs the holder's row if the store kept no row for the member.
    fn patch_around(&self, url: &str, patch: WorkerPatch) {
        let (row, kept) = (self.row(url), self.store.by_key(url).is_some());
        let id = row.id;
        let change = if kept {
            self.store.patch(id, patch, row.revision)
        } else {
            self.store.patch_handed(row, patch)
        };
        assert_eq!(change, Some(MembershipChange::Relabelled { id }));
    }

    fn remove_around(&self, url: &str) {
        let (row, kept) = (self.row(url), self.store.by_key(url).is_some());
        let removed = if kept {
            self.store.remove(row.id, row.revision)
        } else {
            self.store.remove_handed(row)
        };
        assert!(removed.is_some());
    }

    fn tier(&self, url: &str) -> Option<String> {
        self.at(url).metadata().spec.labels.get("tier").cloned()
    }
}

#[cfg(feature = "in-process")]
fn retry_demanding(
    engine: &crate::engine::InProcess,
    lent: LentList<'_>,
    id: &'static [u8],
    runtime: u32,
) -> crate::engine::Decision {
    let demands = crate::engine::Demands {
        runtime,
        ..crate::engine::Demands::default()
    };
    demanding(engine, lent, id, demands)
}

#[cfg(feature = "in-process")]
fn demanding(
    engine: &crate::engine::InProcess,
    lent: LentList<'_>,
    id: &'static [u8],
    demands: crate::engine::Demands,
) -> crate::engine::Decision {
    use std::time::Instant;

    use crate::{
        document::spec::AppliedSpec,
        engine::{
            Constraints, Decided, LendsLists, Request, RequestFacts, RequestMaker, WorkerLists,
        },
    };

    struct Asks<'a>(Request<'a>, WorkerLists<'a>);

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            self.0.facts.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.0
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            self.1
        }
    }

    let asked = Request {
        id,
        facts: RequestFacts {
            model: "m",
            seed: 7,
            ..RequestFacts::default()
        },
        constraints: Constraints {
            demands,
            ..Constraints::default()
        },
    };
    let asks = Asks(asked, WorkerLists::Single(lent));
    match engine.decide_at(&asks, Instant::now).expect("an answer") {
        Decided::Whole(decided, _) => decided.decision,
        Decided::Alone(_) => panic!("a place for a request that states a demand"),
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_stored_workers_demand_facts_are_lent_and_hold_a_retry_to_its_runtime() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Decision, DemandFacts, InProcess, Role, ShedReason},
    };

    let replica = Replica::new();
    let ready = |key: &str, runtime: u32| {
        let stated = WorkerFacts {
            demand_facts: DemandFacts {
                runtime,
                ..DemandFacts::default()
            },
            ..facts(key, 1)
        };
        let id = replica.write(stated);
        let row = replica.objects.read_row(id).expect("the registered row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    };
    let (seven, nine) = (ready(A, 7), ready(B, 9));

    let registry = replica.objects.registry();
    let generation = registry
        .model_generation("m")
        .expect("the model's generation");
    let lent = replica.objects.lent(&generation, Role::Single);
    let mut stated: Vec<(Option<WorkerId>, DemandFacts)> = lent
        .facts
        .expect("the holder lends facts")
        .iter()
        .map(|facts| (facts.id, facts.demands))
        .collect();
    stated.sort_by_key(|(_, demands)| demands.runtime);
    let states = |runtime| DemandFacts {
        runtime,
        ..DemandFacts::default()
    };
    assert_eq!(
        stated,
        [(Some(seven), states(7)), (Some(nine), states(9))],
        "each worker's statement, with its row's id"
    );

    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(applied);
    let decide = |id: &'static [u8], runtime: u32| retry_demanding(&engine, lent, id, runtime);
    let landed = |id: &'static [u8], runtime: u32| match decide(id, runtime) {
        Decision::Pick(pick) => pick.targets.first().map(|target| target.id),
        other => panic!("a worker states runtime {runtime}: {other:?}"),
    };
    for id in [&b"first"[..], b"second", b"third", b"fourth"] {
        assert_eq!(landed(id, 9), Some(nine), "the runtime's one worker");
        assert_eq!(landed(id, 7), Some(seven), "the runtime's one worker");
    }
    match decide(b"none", 5) {
        Decision::Shed(shed) => {
            assert_eq!(
                (shed.reason, shed.emptied_by),
                (ShedReason::NoEndpoints, "wires")
            );
        }
        other => panic!("no worker states runtime 5: {other:?}"),
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_stored_workers_object_says_whether_it_takes_a_realtime_session() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Decision, Demands, InProcess, Role, ShedReason},
    };

    let replica = Replica::new();
    let ready = |key: &str, model: &str, value: &str| {
        let stated = WorkerFacts {
            models: vec![model.to_string()],
            labels: BTreeMap::from([("realtime".to_string(), value.to_string())]),
            ..facts(key, 1)
        };
        let id = replica.write(stated);
        let row = replica.objects.read_row(id).expect("the registered row");
        assert!(!row.facts.demand_facts.realtime, "no row states the fact");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    };
    let (taking, other) = (ready(A, "m", "true"), ready(B, "m", "1"));
    ready(C, "plain", "false");

    let registry = replica.objects.registry();
    let generation_of = |model: &str| {
        registry
            .model_generation(model)
            .expect("the model's generation")
    };
    let (labelled, plain) = (generation_of("m"), generation_of("plain"));
    let lent = replica.objects.lent(&labelled, Role::Single);
    let mut stated: Vec<(Option<WorkerId>, bool)> = lent
        .facts
        .expect("the holder lends facts")
        .iter()
        .map(|facts| (facts.id, facts.demands.realtime))
        .collect();
    stated.sort_by_key(|(_, realtime)| *realtime);
    assert_eq!(
        stated,
        [(Some(other), false), (Some(taking), true)],
        "the object's answer, under its row's id"
    );

    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(applied);
    let set_up = |lent, id: &'static [u8]| {
        let demands = Demands {
            realtime: true,
            ..Demands::default()
        };
        demanding(&engine, lent, id, demands)
    };
    for id in [&b"first"[..], b"second", b"third", b"fourth"] {
        match set_up(lent, id) {
            Decision::Pick(pick) => {
                let named: Vec<WorkerId> = pick.targets.iter().map(|target| target.id).collect();
                assert_eq!(named, [taking], "the one worker that takes a session");
            }
            other => panic!("a worker takes a realtime session: {other:?}"),
        }
    }
    match set_up(replica.objects.lent(&plain, Role::Single), b"none") {
        Decision::Shed(shed) => {
            assert_eq!(
                (shed.reason, shed.emptied_by),
                (ShedReason::NoEndpoints, "realtime")
            );
        }
        other => panic!("no worker of the model takes a realtime session: {other:?}"),
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_stored_workers_object_says_whether_it_takes_a_native_realtime_session() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{view::WireModes, Decision, Demands, InProcess, Role, ShedReason},
        store::{GatewayId, Reachability},
    };

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: "m".to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("valid native capabilities");

    let replica = Replica::new();
    let add = |key: &str, model: &str, wire: WireModes, labels: BTreeMap<String, String>| {
        let reachable_from = if wire.contains(WireModes::ZMQ) {
            Reachability::Gateway(GatewayId(1))
        } else {
            Reachability::Any
        };
        let stated = WorkerFacts {
            models: vec![model.to_owned()],
            wire_modes: wire,
            labels,
            reachable_from,
            ..facts(key, 1)
        };
        let id = replica.write(stated);
        let row = replica.objects.read_row(id).expect("registered row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    };
    let native_labels = || {
        BTreeMap::from([(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            encoded.clone(),
        )])
    };
    let native_grpc = add("grpc://native:50051", "m", WireModes::GRPC, native_labels());
    let plain_grpc = add("grpc://plain:50052", "m", WireModes::GRPC, BTreeMap::new());
    let http_legacy = add(
        "http://relay:8000",
        "m",
        WireModes::HTTP,
        BTreeMap::from([("realtime".to_owned(), "true".to_owned())]),
    );
    let http_native_label = add("http://bad:8001", "m", WireModes::HTTP, native_labels());
    let zmq_native_label = add("ipc://bad-zmq", "m", WireModes::ZMQ, native_labels());
    add(
        "http://only-relay:8002",
        "relay-only",
        WireModes::HTTP,
        BTreeMap::from([("realtime".to_owned(), "true".to_owned())]),
    );

    let registry = replica.objects.registry();
    let mixed = registry.model_generation("m").expect("mixed generation");
    let lent = replica.objects.lent(&mixed, Role::Single);
    let mut stated: Vec<(Option<WorkerId>, bool)> = lent
        .facts
        .expect("holder lends facts")
        .iter()
        .map(|f| (f.id, f.demands.support.native_realtime))
        .collect();
    stated.sort_by_key(|(id, _)| id.map_or(0, |w| w.0));
    let mut expected = vec![
        (Some(native_grpc), true),
        (Some(plain_grpc), false),
        (Some(http_legacy), false),
        (Some(http_native_label), false),
        (Some(zmq_native_label), false),
    ];
    expected.sort_by_key(|(id, _)| id.map_or(0, |w| w.0));
    assert_eq!(stated, expected);

    let mut document = PolicySpec::preset("random").expect("stock preset");
    document.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("valid spec"));
    let demands = Demands {
        native_realtime: true,
        ..Demands::default()
    };
    for id in [&b"a"[..], b"b", b"c", b"d"] {
        match demanding(&engine, lent, id, demands) {
            Decision::Pick(pick) => {
                let ids: Vec<WorkerId> = pick.targets.iter().map(|t| t.id).collect();
                assert_eq!(ids, [native_grpc]);
            }
            other => panic!("expected native gRPC pick, got {other:?}"),
        }
    }
    let relay_only = registry
        .model_generation("relay-only")
        .expect("relay-only generation");
    match demanding(
        &engine,
        replica.objects.lent(&relay_only, Role::Single),
        b"none",
        demands,
    ) {
        Decision::Shed(shed) => {
            assert_eq!(
                (shed.reason, shed.emptied_by),
                (ShedReason::NoEndpoints, "realtime")
            );
        }
        other => panic!("expected realtime shed, got {other:?}"),
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_registration_that_changes_a_runtime_moves_the_retries_that_demand_it() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Decision, DemandFacts, InProcess, Role, ShedReason},
        worker_host::{
            membership_writer::tests::HolderDoor, MembershipWriteOutcome, MembershipWriter,
            Precondition,
        },
    };

    let replica = Replica::new();
    let door = HolderDoor::new(Arc::clone(&replica.store), Arc::clone(&replica.objects));
    let registers = |runtime: u32| {
        let stating = |_: Option<&WorkerFacts>| WorkerFacts {
            demand_facts: DemandFacts {
                runtime,
                ..DemandFacts::default()
            },
            ..facts(A, 1)
        };
        door.found(&Registrant::Control, Precondition::Any, A, &stating)
    };
    let lends = |replica: &Replica| {
        let registry = replica.objects.registry();
        let generation = registry
            .model_generation("m")
            .expect("the model's generation");
        let lent = replica.objects.lent(&generation, Role::Single);
        let stated: Vec<(Option<WorkerId>, u32)> = lent
            .facts
            .expect("the holder lends facts")
            .iter()
            .map(|facts| (facts.id, facts.demands.runtime))
            .collect();
        (generation, stated)
    };
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    let engine = InProcess::new(applied);
    let retry = |replica: &Replica, runtime: u32| {
        let (generation, _) = lends(replica);
        let lent = replica.objects.lent(&generation, Role::Single);
        match retry_demanding(&engine, lent, b"again", runtime) {
            Decision::Pick(pick) => Ok(pick.targets.first().map(|target| target.id)),
            Decision::Shed(shed) => Err((shed.reason, shed.emptied_by)),
            other @ Decision::Queue(_) => panic!("neither a pick nor a shed: {other:?}"),
        }
    };
    let unstated = Err((ShedReason::NoEndpoints, "wires"));

    let wrote = registers(7);
    let Ok(MembershipWriteOutcome::Registered(first)) = wrote else {
        panic!("the first registration is a join: {wrote:?}");
    };
    // Its checks are on: its connect signal makes the row ready.
    let row = replica.objects.read_row(first).expect("the registered row");
    replica
        .objects
        .connect_row(&replica.store, first, row.revision);
    let (ahead, stated) = lends(&replica);
    assert_eq!(stated, [(Some(first), 7)]);
    assert_eq!(retry(&replica, 7), Ok(Some(first)));
    assert_eq!(retry(&replica, 9), unstated);

    let world = replica.store.snapshot();
    let wrote = registers(9);
    assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(first)));
    assert_eq!(lends(&replica).1, [(Some(first), 9)], "under the same id");
    assert_eq!(retry(&replica, 9), Ok(Some(first)));
    assert_eq!(retry(&replica, 7), unstated);
    assert!(Arc::ptr_eq(&replica.store.snapshot(), &world));
    let kept = replica.objects.lent(&ahead, Role::Single);
    let kept = kept.facts.expect("the holder lends facts");
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].demands.runtime, 7);
}

/// `restate` bypasses normalization so pairing would reject the padded value in debug builds.
#[cfg(feature = "in-process")]
#[test]
fn one_side_alone_makes_no_member_and_every_worker_lent_pairs_with_nobody() {
    use crate::{document::spec::Pairing, engine::WireModes, store::pairing::PairingDescriptor};

    for role in [Role::Prefill, Role::Decode] {
        let replica = Replica::new();
        for url in [A, B] {
            let side = WorkerFacts {
                role,
                ..facts(url, 1)
            };
            replica.write(side);
        }
        let mut row = replica.row(A);
        let between_blanks = PairingDescriptor {
            transport: Some(" a ".to_string()),
            ..PairingDescriptor::default()
        };
        row.facts.pairing = Some(Arc::new(between_blanks));
        replica.objects.restate(&row);

        let registry = replica.objects.registry();
        let generation = registry
            .model_generation("m")
            .expect("the model's generation");
        let members = [A, B].map(|url| {
            let id = replica.row(url).id;
            Member::new(id, WireModes::default(), "", None)
        });
        for mode in [Pairing::Off, Pairing::Lenient, Pairing::Strict] {
            let derived = match role {
                Role::Prefill => PairClasses::derive(&members, &[], mode).by_place([true; 2], []),
                _ => PairClasses::derive(&[], &members, mode).by_place([], [true; 2]),
            };
            let classes = replica.objects.pair_classes(&generation, mode);
            assert_eq!(*classes, derived, "{role:?} alone under {mode:?}");
            let lent = classes.prefills().iter().chain(classes.decodes());
            assert_eq!(lent.collect::<Vec<_>>(), [&0; 2], "{role:?} alone");
            assert!(classes.table().is_empty());
        }
    }
}

#[cfg(feature = "controller")]
#[test]
fn a_lent_worker_says_its_rows_revision_while_its_object_stands_for_the_row() {
    let replica = Replica::new();
    for url in [A, B] {
        let prefill = WorkerFacts {
            role: Role::Prefill,
            ..facts(url, 1)
        };
        replica.write(prefill);
    }
    let (a, b) = (replica.row(A), replica.row(B));
    let generation = || {
        let registry = replica.objects.registry();
        let generation = registry.model_generation("m");
        generation.expect("the model's generation")
    };
    let says = |generation: &Members, role: Role, id: WorkerId| {
        let list = replica.objects.lent(generation, role);
        let at = |place| replica.objects.row_lent(list, id, place);
        let [said, others @ ..] = [None, Some(0), Some(1), Some(2)].map(at);
        assert_eq!(others, [said; 3], "one answer whatever place is stated");
        said
    };
    let ahead = generation();
    assert_eq!(says(&ahead, Role::Prefill, a.id), RowLent::At(a.revision));
    assert_eq!(says(&ahead, Role::Decode, a.id), RowLent::Absent);

    stand(&replica.objects, &replica.store, a.id, WorkerStatus::Ready);
    let stood = says(&generation(), Role::Prefill, a.id);
    assert_eq!(stood, RowLent::At(a.revision), "a status writes no row");

    replica.patch(A, labels("gold"));
    let patched = replica.row(A);
    assert!(patched.revision > a.revision, "the patch moved the row");
    assert_eq!(says(&ahead, Role::Prefill, a.id), RowLent::Moved);
    let behind = generation();
    assert_eq!(
        says(&behind, Role::Prefill, a.id),
        RowLent::At(patched.revision)
    );
    for generation in [&ahead, &behind] {
        let other = says(generation, Role::Prefill, b.id);
        assert_eq!(other, RowLent::At(b.revision), "nobody wrote it");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn the_holder_keeps_the_last_ring_of_a_few_models() {
    use std::ptr;

    let replica = Replica::new();
    let serving = |name: &str, url: &str| WorkerFacts {
        models: vec![name.to_string()],
        ..facts(url, 1)
    };
    let ring_of = |name: &str| {
        let generation = replica.objects.registry().model_generation(name);
        let generation = generation.expect("the model's generation");
        let ring: *const MembersRing = replica.objects.ring(&generation, name);
        let again: *const MembersRing = replica.objects.ring(&generation, name);
        assert!(ptr::eq(ring, again), "{name}: laid once a generation");
        ring
    };
    let kept = || -> Vec<(String, *const MembersRing)> {
        let rings = replica.objects.rings.lock();
        let kept = rings.iter();
        kept.map(|(name, ring)| (name.to_string(), Arc::as_ptr(ring)))
            .collect()
    };
    let names: Vec<String> = (0..=RINGS_KEPT).map(|at| format!("m{at}")).collect();
    for (at, name) in names.iter().enumerate() {
        replica.write(serving(name, &format!("http://w{at}:8000")));
        let ring = ring_of(name);
        let kept = kept();
        assert_eq!(kept.len(), (at + 1).min(RINGS_KEPT), "{name}");
        assert_eq!(kept.first(), Some(&(name.clone(), ring)), "{name}");
    }
    let (first, last) = (&names[0], &names[RINGS_KEPT]);
    assert!(kept().iter().all(|(name, _)| name != first));

    replica.write(serving(last, "http://joined:8000"));
    let next = ring_of(last);
    let kept = kept();
    assert_eq!(kept.len(), RINGS_KEPT);
    assert_eq!(kept.first(), Some(&(last.clone(), next)));
    assert_eq!(kept.iter().filter(|(name, _)| name == last).count(), 1);
}

#[cfg(feature = "in-process")]
#[test]
fn an_alias_and_its_model_keep_one_ring() {
    use smg_worker::{test_support::worker_with_model_aliases, worker::WorkerType};

    let replica = Replica::new();
    let registry = replica.objects.registry();
    let kept = || -> Vec<String> {
        let rings = replica.objects.rings.lock();
        rings.iter().map(|(name, _)| name.to_string()).collect()
    };
    let lay = |stated: &str| {
        let generation = registry.model_generation(stated);
        let generation = generation.expect("the model's generation");
        replica.objects.ring(&generation, stated);
    };
    for (url, stated) in [("http://w0:8000", "alias"), ("http://w1:8000", "m")] {
        let worker = worker_with_model_aliases(url, "m", &["alias"], WorkerType::Regular);
        registry.register(worker);
        lay(stated);
        assert_eq!(kept(), ["m"], "{stated}: one ring, under the model's name");
    }
}

/// Keep sequence hashes distinct across batches in the same lane.
pub(crate) fn stored_chain(
    tables: &KvTables,
    row: WorkerId,
    sequence: u64,
    contents: &[u64],
) -> BatchOutcome {
    let blocks: Vec<_> = contents
        .iter()
        .map(|&content| kv_tables::StoredBlock {
            seq_hash: kv_tables::SequenceHash(1_000 * sequence + content),
            content_hash: kv_index::ContentHash(content),
        })
        .collect();
    let facts = BatchFacts {
        sequence,
        ..BatchFacts::default()
    };
    tables.admit_through(row, 0, facts, &mut |lane| {
        let mut map = std::mem::take(lane.map());
        let placed = lane.stored(&blocks, None, &mut map);
        *lane.map() = map;
        placed.expect("stored");
    })
}

/// `chain` and `contents` must be the `sequence` and `contents` given to `stored_chain`.
#[cfg(feature = "controller")]
pub(crate) fn stored_state_group(
    tables: &KvTables,
    row: WorkerId,
    sequence: u64,
    (chain, contents): (u64, &[u64]),
    width: u32,
    ends: &[u64],
) -> BatchOutcome {
    let named = |content: &u64| kv_tables::SequenceHash(1_000 * chain + content);
    let main = contents.iter();
    let main: Vec<_> = main
        .map(|content| (named(content), kv_index::ContentHash(*content)))
        .collect();
    let ends: Vec<_> = ends.iter().map(named).collect();
    let facts = BatchFacts {
        sequence,
        ..BatchFacts::default()
    };
    tables.admit_through(row, 0, facts, &mut |lane| {
        let view = lane.groups();
        view.learn(1, Some(kv_index::GroupKind::State), width);
        view.main_stored(None, &main);
        view.group_stored(1, &ends);
    })
}

#[cfg(feature = "in-process")]
#[test]
fn a_stated_block_keeps_its_word_on_references_over_the_labels() {
    use crate::engine::{DemandFacts, Role, WireModes};
    let replica = Replica::new();
    let ready = |key: &str, demand_facts| {
        let stated = WorkerFacts {
            engine_kind: "vllm".to_owned(),
            wire_modes: WireModes::GRPC,
            labels: BTreeMap::from([("mm_processor".to_owned(), "inprocess".to_owned())]),
            demand_facts,
            ..facts(key, 1)
        };
        let id = replica.write(stated);
        let row = replica.objects.read_row(id).expect("the registered row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    };
    let unstated = ready("grpc://a:8000", DemandFacts::default());
    let windowed = DemandFacts {
        window: 8,
        ..DemandFacts::default()
    };
    let refusing = ready("grpc://b:8000", windowed);

    let registry = replica.objects.registry();
    let generation = registry
        .model_generation("m")
        .expect("the model's generation");
    let lent = replica.objects.lent(&generation, Role::Single);
    let lent = lent.facts.expect("the holder lends facts");
    let references = |id| {
        let facts = lent.iter().find(|facts| facts.id == Some(id));
        facts.map(|facts| facts.demands.references)
    };
    assert_eq!(references(unstated), Some(true));
    assert_eq!(references(refusing), Some(false));
}

#[cfg(feature = "controller")]
impl<G> Objects<G> {
    pub(crate) fn lock_staged_for_test(&self) -> impl Drop + '_ {
        self.staged.lock()
    }
}

#[cfg(feature = "controller")]
#[test]
fn warm_all_collect_deduplicates_distinct_rings_sharing_a_non_fleet_subset() {
    let replica = Replica::new();
    let shared_models: Vec<String> = (0..20).map(|i| format!("shared-{i}")).collect();
    for key in [A, B] {
        let id = replica.write(WorkerFacts {
            models: shared_models.clone(),
            ..facts(key, 1)
        });
        let row = replica.objects.read_row(id).expect("registered row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
    }
    let other = replica.write(WorkerFacts {
        models: vec!["other".to_owned()],
        ..facts(C, 1)
    });
    let row = replica.objects.read_row(other).expect("registered row");
    replica
        .objects
        .connect_row(&replica.store, other, row.revision);

    let registry = replica.objects.registry();
    for model in &shared_models {
        let g = registry.model_generation(model).expect("model generation");
        let _ = replica.objects.ring(&g, model);
    }
    let first = registry
        .model_generation(&shared_models[0])
        .expect("first model");
    let second = registry
        .model_generation(&shared_models[1])
        .expect("second model");
    assert!(
        !std::ptr::eq(
            replica.objects.ring(&first, &shared_models[0]),
            replica.objects.ring(&second, &shared_models[1]),
        ),
        "independent cold builds start with distinct Arcs"
    );

    let carried = replica.objects.warm_all(true);
    let max_bucket = carried.strong.values().map(Vec::len).max().unwrap_or(0);
    let total_entries: usize = carried.strong.values().map(Vec::len).sum();
    assert_eq!(
        max_bucket, 1,
        "distinct rings with identical worker membership must not pile up in one carry bucket"
    );
    assert_eq!(
        total_entries, 3,
        "fleet, shared subset, and other subset each occupy one carry entry"
    );
}

#[cfg(feature = "controller")]
#[test]
fn native_realtime_rank_index_is_exact_and_keeps_single_kind_slice() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            records::{DecisionClock, HeldPlaces, PoolRecords},
            view::WireModes,
            Demands, Role,
        },
        store::HealthPolicy,
    };

    let encode = |dp_size: u32, ranks: Vec<u32>| {
        let pcm = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        NativeRealtimeCapabilities {
            protocol_version: REALTIME_PROTOCOL_VERSION,
            min_protocol_version: REALTIME_PROTOCOL_VERSION,
            max_protocol_version: REALTIME_PROTOCOL_VERSION,
            engine: "vllm".to_owned(),
            model_id: "m".to_owned(),
            model_revision: String::new(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm],
            native_input_format: pcm,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 4,
            data_parallel_size: dp_size,
            available_dp_ranks: ranks,
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: false,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: false,
            segment_duration_ms: None,
        }
        .encode_label()
        .expect("valid native capabilities")
    };

    let replica = Replica::new();
    let add = |key: &str, engine: &str, dp_rank: u16, dp_size: u16, label: Option<String>| {
        let mut stated = WorkerFacts {
            key: key.to_owned(),
            engine: engine.to_owned(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            engine_kind: "vllm".to_owned(),
            models: vec!["m".to_owned()],
            dp_rank,
            dp_size,
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..facts(key, 1)
        };
        if let Some(label) = label {
            stated
                .labels
                .insert(REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(), label);
        }
        let id = replica.write(stated);
        let row = replica.objects.read_row(id).expect("row");
        replica
            .objects
            .connect_row(&replica.store, id, row.revision);
        id
    };

    let gap = add(
        "grpc://gap:50051",
        "grpc://gap:50051",
        0,
        3,
        Some(encode(3, vec![0, 2])),
    );
    let empty = add(
        "grpc://empty:50052",
        "grpc://empty:50052",
        0,
        1,
        Some(encode(1, vec![])),
    );
    let r0 = add(
        "grpc://dp:50053@0",
        "grpc://dp:50053",
        0,
        2,
        Some(encode(2, vec![0, 1])),
    );
    let r1 = add(
        "grpc://dp:50053@1",
        "grpc://dp:50053",
        1,
        2,
        Some(encode(2, vec![0, 1])),
    );
    let _plain = add("grpc://plain:50054", "grpc://plain:50054", 0, 1, None);

    let generation = replica
        .objects
        .registry()
        .model_generation("m")
        .expect("generation");
    let lent = replica.objects.lent(&generation, Role::Single);
    let facts_slice = lent.facts.expect("facts");
    let pos_of = |id| {
        u32::try_from(
            facts_slice
                .iter()
                .position(|f| f.id == Some(id))
                .expect("present"),
        )
        .expect("fits u32")
    };
    let (p_gap, p_empty, p_r0, p_r1) = (pos_of(gap), pos_of(empty), pos_of(r0), pos_of(r1));
    let mut want0 = vec![p_gap, p_empty, p_r0];
    want0.sort_unstable();
    assert_eq!(
        replica
            .objects
            .native_realtime_rank_places(&generation, Role::Single, 0),
        want0.as_slice()
    );
    // Unranked `[0, 2]` must NOT match rank 1; only ranked `@1` matches.
    assert_eq!(
        replica
            .objects
            .native_realtime_rank_places(&generation, Role::Single, 1),
        &[p_r1]
    );
    assert_eq!(
        replica
            .objects
            .native_realtime_rank_places(&generation, Role::Single, 2),
        &[p_gap]
    );
    assert!(replica
        .objects
        .native_realtime_rank_places(&generation, Role::Single, 3)
        .is_empty());

    // All 4 native realtime workers share one Kind alongside 1 plain Kind (2 total, not split).
    let mut doc = PolicySpec::preset("random").expect("preset");
    doc.generation = 1;
    let applied = AppliedSpec::validate(&doc).expect("valid spec");
    let clock = DecisionClock::new();
    let mut next = 0usize;
    let records = PoolRecords::with_fixed_facts(lent.workers, &applied, &clock, |_| {
        let f = facts_slice[next];
        next += 1;
        f
    });
    assert_eq!(records.kind_count(), 2);
    let (unmet, places) = records.held_to(Demands {
        native_realtime: true,
        ..Demands::default()
    });
    assert!(unmet.is_some());
    assert!(
        matches!(places, Some(HeldPlaces::Lent(slice)) if slice.len() == 4),
        "unpinned native realtime demand must borrow one single-kind slice: {places:?}"
    );
}
