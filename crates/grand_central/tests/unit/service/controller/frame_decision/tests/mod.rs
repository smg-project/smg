use std::{
    collections::BTreeSet,
    mem,
    panic::resume_unwind,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::load::state::{one_rank_load, LoadSnapshot};

use super::{
    decide, decide_alone, decide_decode, decide_pair,
    filing::{issue, issue_decode, issue_pair},
    generation_of, hands_reports, row_word, Booked, FrameBuffers, HeldPair,
};
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec, SessionsSpec},
    engine::{
        decision::{Decision, ShedReason, Target, Targets, SUBSET_HINT, WIRES},
        decision_engine::{Request, RequestMaker},
        decision_slot::DecisionSlot,
        framework::{DecisionScope, Filter, Picker, TieBand},
        in_process::WorkerLists,
        sticky_sessions::SessionVerdict,
        view::{
            AffinityFacts, AffinityHolder, AffinityRows, Candidate, Constraints, Phase, PoolFacts,
            RequestFacts, Role, Session, WireModes, WorkerId,
        },
        DemandFacts,
    },
    policies::random::Random,
    service::{
        controller::{
            decision_slots::{
                tests::{
                    a_frame_under_the_second_files_watch, fleet, frame_for, holder, pins_of,
                    preset, ready, taken_at, written_ready, KeepsReports, BUDGET, GATEWAY, MODEL,
                },
                Part,
            },
            frame_request::FrameRequest,
            lifecycle::{
                self,
                tests::{a_dispatched, open},
            },
            wire::{Checked, Lists},
        },
        proto,
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{
        pairing::PairingDescriptor, AtWork, DecodeIssue, DecodeMark, GatewayId, Hand, LeaseRecord,
        LeaseState, LookOutcome, MemoryStore, PickRecord, Reachability, WorkerFacts, WorkerStatus,
    },
    tracking::lease::{
        Dispatch, EventKind, EventSet, Lease, LeaseId, Outcome, ReleaseReason, Side, DISPATCH_TTL,
    },
    worker_host::{tests::stand, Members, Objects},
};

mod canary;
mod decode_call;
#[path = "candidates/demands.rs"]
mod demands;
mod encode;
mod estimated;
mod found;
mod held;
#[path = "candidates/labelled.rs"]
mod labelled;
#[path = "candidates/leaving.rs"]
mod leaving;
mod limits;
mod named;
mod named_canary;
mod pair;
mod profiles;
mod ring;
mod sessions;
mod single;
#[path = "candidates/vetoes.rs"]
mod vetoes;
#[path = "candidates/wildcard.rs"]
mod wildcard;

const OTHER: GatewayId = GatewayId(12);

const BOOKED: &str = "model-http";

fn served(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    taken: (Instant, Instant),
    place: Option<&AtWork>,
) -> Decision {
    served_booked(store, objects, frame, gateway, taken, place).0
}

fn served_booked(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    taken: (Instant, Instant),
    place: Option<&AtWork>,
) -> (Decision, Booked) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, gateway, taken, place);
    let mut frames = FrameBuffers::default();
    let own = Part::default();
    let loads = Arc::new(LoadSnapshot::default());
    let decided =
        store.deciding(|world| decide(store, world, objects, &taken, &mut frames, &loads, &own));
    decided.expect("the engine decides")
}

fn member(store: &MemoryStore, objects: &Objects<Members>, i: usize) -> WorkerId {
    let name = format!("h{i}");
    ready(store, objects, &name, BOOKED, Role::Single, WireModes::HTTP)
}

fn first(decision: &Decision) -> Option<WorkerId> {
    let pick = decision.pick()?;
    pick.targets.first().map(|target| target.id)
}

fn staged(document: &PolicySpec, catalog: &StageRegistry) -> AppliedSpec {
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(document, digest, catalog, &[])
        .expect("the catalog holds every stage the document names")
}

fn demanding(mut frame: proto::DecideRequest, demands: proto::Demands) -> proto::DecideRequest {
    frame.demands = Some(demands);
    frame
}

fn keyed(mut frame: proto::DecideRequest, key: u64) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Hash(key)),
    });
    frame
}

fn file(store: &MemoryStore, id: u64, target: WorkerId, now: Instant) {
    file_of(store, id, target, Session::NONE, now);
}

fn file_of(store: &MemoryStore, id: u64, target: WorkerId, session: Session, now: Instant) {
    let leases: &MemoryStore = store;
    let filed = leases.issue(LeaseRecord {
        lease: Lease {
            id: LeaseId(1 << 63 | id),
            session,
            ..Lease::default()
        },
        gateway: GATEWAY,
        request: id,
        target,
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    });
    assert_eq!(filed, Ok(()));
}

fn booked(
    spec: AppliedSpec,
    held: &[u64],
) -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Vec<WorkerId>,
    Instant,
) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(spec).expect("above the unbound start");
    let members: Vec<WorkerId> = (0..held.len())
        .map(|i| member(&store, &objects, i))
        .collect();
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let targets = members.iter().zip(held);
    let targets = targets.flat_map(|(&member, &held)| (0..held).map(move |_| member));
    for (target, id) in targets.zip(1..) {
        file(&store, id, target, now);
    }
    (store, objects, members, now)
}

fn by_id(members: &[WorkerId], held: &[u32]) -> Counts {
    let mut held: Counts = members.iter().copied().zip(held.to_vec()).collect();
    held.sort_unstable();
    held
}

type Counts = Vec<(WorkerId, u32)>;

#[derive(Debug)]
struct Late {
    store: Weak<MemoryStore>,
    late: Arc<Mutex<Vec<WorkerId>>>,
    read: Arc<Mutex<Vec<[Counts; 2]>>>,
}

impl Lifecycle for Late {}

impl DecisionScope for Late {
    fn open(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], _: &PoolFacts<'_>) {
        let read = || -> Counts {
            let counts = candidates.iter();
            let mut counts: Counts = counts.map(|row| (row.id, facts.in_flight(row))).collect();
            counts.sort_unstable();
            counts
        };
        let opening = read();
        let store = self.store.upgrade().expect("the case's store");
        let late = mem::take(&mut *self.late.lock());
        let now = Instant::now();
        for (target, id) in late.into_iter().zip(1_000..) {
            file(&store, id, target, now);
        }
        self.read.lock().push([opening, read()]);
    }

    fn close(&self) {}
}

impl Filter for Late {
    fn name(&self) -> &'static str {
        "late"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

type Did = (u32, &'static str, u64);

#[derive(Debug)]
struct Which {
    made: u32,
    did: Arc<Mutex<Vec<Did>>>,
}

impl Lifecycle for Which {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.did
            .lock()
            .push((self.made, "issued", lease.generation));
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued])
    }
}

impl Picker for Which {
    fn name(&self) -> &'static str {
        "which"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.did.lock().push((self.made, "picked", 0));
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

const PAIRED: &str = "model-paired";

fn pair_plan(catalog: &StageRegistry, filter: &str, picks: [&str; 2]) -> AppliedSpec {
    let [prefill, decode] = picks;
    let document = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{
            "prefills": {{ "filter": {filter}, "pick": "{prefill}" }},
            "decodes": {{ "filter": {filter}, "pick": "{decode}" }}
          }},
          "bindings": [
            {{ "plan": "pd-pair",
              "profile": {{ "prefill": "prefills", "decode": "decodes" }} }},
            {{ "profile": "prefills" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&document).expect("a document of this build");
    staged(&document, catalog)
}

fn stock_pair_plan() -> AppliedSpec {
    let draws = ["random", "random"];
    pair_plan(&StageRegistry::builtin(), r#"["healthy"]"#, draws)
}

fn least_load_pair_plan() -> AppliedSpec {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "side": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
      },
      "bindings": [
        { "plan": "pd-pair",
          "profile": { "prefill": "side", "decode": "side" } }
      ]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    staged(&document, &StageRegistry::builtin())
}

fn load_of(objects: &Objects<Members>, id: WorkerId) -> usize {
    let held = objects
        .object(id)
        .and_then(|object| objects.registry().get(&object));
    held.expect("its object").load()
}

fn side_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    only: Option<GatewayId>,
) -> WorkerId {
    stating_member(store, objects, name, role, only, DemandFacts::default())
}

fn stating_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    only: Option<GatewayId>,
    stated: DemandFacts<()>,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        reachable_from: only.map_or(Reachability::Any, Reachability::Gateway),
        demand_facts: stated,
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

fn seeing_member(
    store: &MemoryStore,
    objects: &Objects<Members>,
    name: &str,
    role: Role,
    vision: bool,
) -> WorkerId {
    let key = format!("http://{name}:8000");
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![PAIRED.to_owned()],
        dp_size: 1,
        max_running: Some(4),
        vision,
        ..WorkerFacts::default()
    };
    written_ready(store, objects, facts)
}

fn at_prefill(n: u8, wires: WireModes, hint: Option<u32>) -> proto::DecideRequest {
    let mut frame = frame_for(PAIRED, n, u64::from(n));
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.phase = proto::Phase::Prefill.into();
    frame.constraints = Some(proto::Constraints {
        wire_modes: u32::from(wires.bits()),
        subset_hint: hint,
        ..proto::Constraints::default()
    });
    frame
}

fn served_pair(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    gateway: GatewayId,
    now: Instant,
) -> Decision {
    let unread = Arc::new(LoadSnapshot::default());
    served_pair_reading(store, objects, frame, (gateway, now), &unread)
}

fn served_pair_reading(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    (gateway, now): (GatewayId, Instant),
    loads: &Arc<LoadSnapshot>,
) -> Decision {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, gateway, (now, now), None);
    let mut frames = FrameBuffers::default();
    let own = Part::default();
    let decided = store
        .deciding(|world| decide_pair(store, world, objects, &taken, &mut frames, loads, &own));
    decided.expect("the engine decides").0
}

fn leased_pair(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Decision, Lease, Option<Lease>) {
    let unread = Arc::new(LoadSnapshot::default());
    leased_pair_reading(store, objects, frame, now, &unread)
}

fn leased_pair_reading(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
    loads: &Arc<LoadSnapshot>,
) -> (Decision, Lease, Option<Lease>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue_pair(store, world, objects, &taken, 1, &decision, booked);
        let (prefill, decode) = filed.expect("the store's own term").expect("a pick");
        (decision, prefill, decode)
    })
}

fn pairs_of(decision: &Decision) -> Vec<(WorkerId, WorkerId)> {
    let targets = decision
        .pick()
        .into_iter()
        .flat_map(|pick| pick.targets.iter());
    let pairs = targets.filter_map(|target| Some((target.id, target.pair?.decode_id)));
    pairs.collect()
}

type Shed = Option<(ShedReason, &'static str)>;

fn shed_of(decision: &Decision) -> Shed {
    match decision {
        Decision::Shed(shed) => Some((shed.reason, shed.emptied_by)),
        Decision::Pick(_) | Decision::Queue(_) => None,
    }
}

fn together<A>(answers: impl Iterator<Item = Result<A, Shed>>) -> Result<Vec<A>, Shed> {
    let (mut picked, mut shed) = (Vec::new(), None);
    for (n, answer) in answers.enumerate() {
        match answer {
            Ok(pick) => picked.push(pick),
            Err(stage) => {
                let same = shed.is_none_or(|before| before == stage);
                assert!(same, "answer {n}: another shed");
                shed = Some(stage);
            }
        }
    }
    let Some(stage) = shed else {
        return Ok(picked);
    };
    assert!(picked.is_empty(), "a pick beside a shed");
    Err(stage)
}

fn alone_at(n: u8, phase: proto::Phase) -> proto::DecideRequest {
    let mut frame = frame_for(PAIRED, n, u64::from(n));
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.phase = phase.into();
    frame
}

fn served_alone(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    (gateway, now): (GatewayId, Instant),
    place: Option<&AtWork>,
) -> Decision {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, gateway, (now, now), place);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store
        .deciding(|world| decide_alone(store, world, objects, &taken, &mut frames, &loads, &own));
    decided.expect("the engine decides").0
}

#[derive(Debug)]
struct ByReports;

impl Lifecycle for ByReports {}

impl Picker for ByReports {
    fn name(&self) -> &'static str {
        "by-reports"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }

    fn refuses_by_reports(&self) -> bool {
        true
    }
}

fn at_call(n: u8, lease: LeaseId, wires: WireModes, hint: Option<u32>) -> proto::DecideRequest {
    let mut frame = at_prefill(n, wires, hint);
    frame.decode_of = Some(lease.0);
    frame
}

fn served_call(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    (gateway, now): (GatewayId, Instant),
    held: (WorkerId, Option<(WorkerId, u16)>),
    (loads, place): (&Arc<LoadSnapshot>, Option<&AtWork>),
) -> Decision {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, gateway, (now, now), place);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let lent = generation_of(objects, request.model());
    let word = lent.and_then(|lent| row_word(objects, &lent, held.0, |_| None));
    let held = HeldPair {
        prefill: held.0,
        decode: held.1,
        claimed: Default::default(),
        issued_micros: 0,
        untold: false,
        canary: false,
        named: request.names_profile(),
        prefill_row: word.unwrap_or(0),
        held_tokens: 0,
    };
    let decided = store.deciding(|world| {
        decide_decode(
            store,
            world,
            objects,
            &taken,
            held,
            &mut frames,
            loads,
            &own,
        )
    });
    decided.expect("the engine decides").0
}

fn leased_call(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Decision, Option<(Lease, DecodeIssue)>) {
    let unread = Arc::new(LoadSnapshot::default());
    leased_call_reading(store, objects, frame, now, &unread)
}

fn leased_call_reading(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
    loads: &Arc<LoadSnapshot>,
) -> (Decision, Option<(Lease, DecodeIssue)>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let lease = request.decode_of().expect("a decode call's frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let held = store.held_pair(GATEWAY, lease);
    let held = held.expect("the lease takes a decode side");
    store.deciding(|world| {
        let decided = decide_decode(
            store,
            world,
            objects,
            &taken,
            held,
            &mut frames,
            loads,
            &own,
        );
        let (decision, booked) = decided.expect("the engine decides");
        let issued = issue_decode(store, world, objects, &taken, lease, &decision, booked);
        (decision, issued.expect("the side stands chosen"))
    })
}

#[derive(Debug)]
struct Told(Arc<Mutex<Vec<Lease>>>);

impl Lifecycle for Told {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(*lease);
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued])
    }
}

impl Picker for Told {
    fn name(&self) -> &'static str {
        "told"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[derive(Debug)]
struct Faulty;

struct Bomb;

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("the case's own panic, at a payload's drop");
    }
}

const FAULTY_TOKENS: u32 = 666;

impl Lifecycle for Faulty {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        if lease.side == Side::Decode && lease.tokens == FAULTY_TOKENS {
            resume_unwind(Box::new(Bomb));
        }
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued])
    }
}

impl Picker for Faulty {
    fn name(&self) -> &'static str {
        "faulty"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

#[derive(Debug)]
struct SideWords(Arc<Mutex<Vec<SideWord>>>);

type SideWord = (&'static str, Side, WorkerId);

impl Lifecycle for SideWords {
    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.0.lock().push(("issued", lease.side, lease.booked));
    }

    fn on_dispatched(&self, _: &Lease, target: &Target, side: Side, _: u32) {
        self.0.lock().push(("dispatched", side, target.id));
    }

    fn on_completed(&self, lease: &Lease, _: &Outcome) {
        self.0.lock().push(("completed", lease.side, lease.booked));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        self.0.lock().push(("released", lease.side, lease.booked));
    }

    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Picker for SideWords {
    fn name(&self) -> &'static str {
        "side-words"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn sent(lease: &Lease, side: proto::Side, index: u32) -> proto::Dispatched {
    proto::Dispatched {
        side: side.into(),
        target_index: index,
        ..a_dispatched(lease.id.0)
    }
}

fn keys_on<const N: usize>(objects: &Objects<Members>, names: [&str; N]) -> [usize; N] {
    names.map(|name| {
        let url = format!("http://{name}:8000");
        let object = objects.registry().get_by_url(&url).expect("its object");
        object.routing_key_load()
    })
}

#[test]
fn a_frame_is_decided_over_rows_that_state_demand_facts_as_over_rows_that_state_none() {
    let now = Instant::now();
    let fleet = |plan: AppliedSpec, stated: DemandFacts<()>| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        store.apply(plan).expect("above the unbound start");
        let roles = [
            ("s0", Role::Single),
            ("p0", Role::Prefill),
            ("d0", Role::Decode),
        ];
        let [_, prefill, _] =
            roles.map(|(name, role)| stating_member(&store, &objects, name, role, None, stated));
        (store, objects, prefill)
    };
    let wide = |mut frame: proto::DecideRequest| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = 4_096;
        frame
    };
    let named = |answer: &Decision| -> Vec<(WorkerId, Option<WorkerId>)> {
        let Decision::Pick(pick) = answer else {
            panic!("no pick: {answer:?}");
        };
        let sides = |target: &Target| (target.id, target.pair.map(|pair| pair.decode_id));
        pick.targets.iter().map(sides).collect()
    };
    let answers = |stated: DemandFacts<()>| {
        let asking = (GATEWAY, now);
        let (store, objects, prefill) = fleet(stock_pair_plan(), stated);
        let frame = wide(frame_for(PAIRED, 1, 1));
        let single = served(&store, &objects, frame, GATEWAY, (now, now), None);
        let frame = wide(at_prefill(2, WireModes::NONE, None));
        let pair = served_pair(&store, &objects, frame, GATEWAY, now);
        let unread = Arc::new(LoadSnapshot::default());
        let frame = wide(at_call(3, LeaseId(1), WireModes::NONE, None));
        let held = (prefill, None);
        let call = served_call(&store, &objects, frame, asking, held, (&unread, None));
        let (store, objects, _) = fleet(preset("random", 1), stated);
        let [ahead, behind] = [proto::Phase::Prefill, proto::Phase::Decode]
            .map(|phase| served_alone(&store, &objects, wide(alone_at(4, phase)), asking, None));
        let (store, objects, _) = fleet(preset("consistent_hashing", 1), stated);
        let mut frame = wide(frame_for(PAIRED, 5, 5));
        frame.named_worker = Some(0);
        let reached = served(&store, &objects, frame, GATEWAY, (now, now), None);
        [single, pair, call, ahead, behind, reached].map(|answer| named(&answer))
    };
    let stated = DemandFacts {
        runtime: 7,
        references: true,
        host_pipeline: true,
        window: 16,
        decoding: 3,
        realtime: true,
        support: (),
    };
    assert_eq!(answers(stated), answers(DemandFacts::default()));
}

thread_local! {
    static PINNED_GENERATION: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

pub(in crate::service::controller) fn on_pinned_generation(hook: impl FnOnce() + 'static) {
    PINNED_GENERATION.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(super) fn after_pinned_generation() {
    let hook = PINNED_GENERATION.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}
