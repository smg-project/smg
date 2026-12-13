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

/// [`facts`] with one label.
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

/// What a registry told since the last read of `events`, in its order.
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

/// One replica with its store and holder. Its registry tells what
/// happened to the objects.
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

    /// Have the holder lay each row written around it, by its pass
    /// over a cut's rows.
    fn lay_standing(&self) {
        lay_standing(&self.objects, &self.store);
    }

    /// Have the store keep the rows its holder wrote: a case's writes
    /// around the holder are decided over them from here.
    fn keep_rows(&self) {
        keep_rows(&self.objects, &self.store);
    }

    /// What the registry told since the last call, in its order.
    fn told(&mut self) -> Vec<(&'static str, ObjectId)> {
        told(&mut self.events)
    }

    fn at(&self, url: &str) -> Arc<dyn Worker> {
        self.objects.registry().get_by_url(url).expect("an object")
    }

    /// A registration's write as a door over the holder makes it,
    /// decided over the object that stands.
    fn write(&self, facts: WorkerFacts) -> WorkerId {
        let store = self.store.as_ref();
        let change = self.objects.upsert(store, facts, Registrant::Control);
        change.expect("the store takes the write").id()
    }

    fn id(&self, url: &str) -> ObjectId {
        self.objects.registry().get_id_by_url(url).expect("an id")
    }

    /// The row under `url`: the one the store kept, where a writer
    /// around the holder laid it, and else the one the holder states.
    fn row(&self, url: &str) -> WorkerRow {
        let kept = self.store.by_key(url);
        let row = kept.or_else(|| self.objects.told_row_under(&self.store, url));
        row.expect("a row")
    }

    /// A patch through the holder.
    fn patch(&self, url: &str, patch: WorkerPatch) {
        let (store, row) = (self.store.as_ref(), self.row(url));
        let change = self.objects.patch(store, row.id, patch, row.revision);
        assert_eq!(change, Some(MembershipChange::Relabelled { id: row.id }));
    }

    /// A removal through the holder.
    fn remove(&self, url: &str) {
        let (store, row) = (self.store.as_ref(), self.row(url));
        let removed = self.objects.remove(store, row.id, row.revision);
        assert!(removed.is_some());
    }

    /// Another writer's patch, around the holder: the store's own entry
    /// over a row the store kept, and over a member the holder wrote the
    /// entry that is handed the row the holder states.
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

    /// Another writer's removal, around the holder, as
    /// [`Self::patch_around`] writes a patch.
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

/// The decision of a retry that demands `runtime`, made by `engine`
/// over the list a holder lends.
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

/// The decision of a request that states `demands`, made by `engine` over
/// the list a holder lends.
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

    /// A request stated ahead, with the list its host hands for it.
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

/// The holder lends what each stored worker states for a request's hard
/// demands, and a decision over its list reads it. A retry that demands
/// a runtime lands on the worker that states that runtime, whichever
/// request it is, and one that demands a runtime no worker states is
/// shed under the stage `wires`. The classic router holds a retry to
/// its first plan's runtime and transport by one test of each worker
/// (`model_gateway/src/routers/common/placement.rs:84-93`).
#[cfg(feature = "in-process")]
#[test]
fn a_stored_workers_demand_facts_are_lent_and_hold_a_retry_to_its_runtime() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Decision, DemandFacts, InProcess, Role, ShedReason},
    };

    let replica = Replica::new();
    // A stored worker that states `runtime`, ready by its connect signal.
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
    // A retry that demands `runtime`, decided over the list lent.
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

/// Whether a stored worker takes a realtime session is no fact its row
/// states: the holder asks the worker's object, by the worker crate's own
/// test of its labels, and lends the answer beside the row's statement.
/// A label of another value states nothing, as that test reads it. A
/// set-up that demands a realtime session lands on the worker that takes
/// one, and over a list no worker of which takes one it is shed under the
/// stage `realtime`.
#[cfg(feature = "in-process")]
#[test]
fn a_stored_workers_object_says_whether_it_takes_a_realtime_session() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{Decision, Demands, InProcess, Role, ShedReason},
    };

    let replica = Replica::new();
    // A stored worker of `model` with the label `realtime` at `value`,
    // ready by its connect signal.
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

/// A registration that changes the runtime a stored worker states is
/// read by the decisions behind it. The door writes the row in place,
/// and the holder lends the new statement under the worker's id, in the
/// registry's next generation and with no publication by the store. A retry
/// that demands the new runtime lands on the worker, and one that demands
/// the old runtime is shed under the stage `wires`, as no worker states
/// it any more. A list cut ahead of the write keeps the old statement.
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
    // The registration of the worker at `A` as one that states `runtime`.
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
    // What the holder lends of the model's workers as they stand: each
    // worker's id and the runtime it states.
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
    // Where a retry that demands `runtime` lands over the list the
    // holder lends now, or the stage it is shed under.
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

    // The same worker registers again and states another runtime: the
    // row is written in place, under the worker's id.
    let world = replica.store.snapshot();
    let wrote = registers(9);
    assert_eq!(wrote, Ok(MembershipWriteOutcome::InPlace(first)));
    assert_eq!(lends(&replica).1, [(Some(first), 9)], "under the same id");
    assert_eq!(retry(&replica, 9), Ok(Some(first)));
    assert_eq!(retry(&replica, 7), unstated);
    // No publication of the store carried the statement to those
    // decisions.
    assert!(Arc::ptr_eq(&replica.store.snapshot(), &world));
    // A list cut ahead of the write keeps what its generation read: a
    // decision that took it there decides over the old statement.
    let kept = replica.objects.lent(&ahead, Role::Single);
    let kept = kept.facts.expect("the holder lends facts");
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].demands.runtime, 7);
}

/// One side alone is no pair: the holder makes no member and does not run
/// the rule, and every worker lent takes class `0`, which is what the rule
/// answers over one side. In a debug build the rule refuses to read a
/// descriptor that stands between blanks, and no write of the store
/// leaves one so. So the case lays such a row by the holder's own step:
/// nobody reads it.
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
        // The side as the rule can read it: two members that report
        // nothing.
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

/// A lent worker says the revision of the row its object was built from,
/// while that object stands for the row. A status its worker takes lays
/// no object and moves no revision. A patch lays another object: the list
/// cut ahead of it says the row moved, and the next generation's list says
/// the patched row's revision. A row nobody wrote says what it said. A
/// list that lends no worker under the id says so, whatever the holder
/// holds for the row.
///
/// The asker states where it holds the worker to stand in the list, and
/// every answer is one whatever it states: no place, the worker's own,
/// another worker's, or one past the list.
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
    // The prefill list holds the two workers, at its places 0 and 1.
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

/// The holder keeps the ring it laid last under a model's name, the
/// latest lay first, for [`RINGS_KEPT`] names: one name more, and the
/// earliest lay falls out. An ask that finds a ring laid keeps nothing
/// again. A name's next generation lays its ring over the kept one, and
/// that ring takes the kept one's place.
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

/// An alias and its model keep one ring: the holder keeps a ring under the
/// name the registry finds the generation by, whichever name a request
/// states.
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

/// One batch of `sequence` that stores a chain of blocks from the root,
/// one for each of `contents`, written through `row`'s lane at rank 0
/// as the body of an admitted batch writes it. A block is named by its
/// batch and its content, so no two blocks of a case read alike.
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

/// One batch of `sequence` that writes `row`'s view of a second cache
/// group, through its lane at rank 0: a state group, number 1, whose
/// blocks are `width` tokens wide. The view names the main blocks that
/// the batch `chain` stored for `contents` ([`stored_chain`]), and the
/// group retains the block that ends on each main block of `ends`. Its one
/// caller is a case of the stock controller, so it is built with that
/// feature alone.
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

/// A row whose block states nothing takes references by its worker's labels.
/// A stated block is the row's word, its `false` on references included.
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
