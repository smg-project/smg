#![cfg(feature = "in-process")]

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    registry::WorkerRegistry,
    test_support::{count_worker_reads, ready_worker},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        records::{decide, Live},
        view::Phase,
        Constraints, InProcess, LendsLists, LentList, Request, RequestFacts, RequestMaker,
        WorkerId, WorkerLists,
    },
    store::{MemoryStore, Reachability, Registrant, WorkerFacts},
    worker_host::Objects,
};

const MODEL: &str = "m";
const SINGLE_0: &str = "http://single-0:8000";
const SINGLE_1: &str = "http://single-1:8000";
const PREFILL: &str = "http://prefill-0:8000";
const DECODE: &str = "http://decode-0:8000";
const ENCODE: &str = "http://encode-0:8000";
const STRAY: &str = "http://stray-0:8000";

struct Replica {
    store: MemoryStore,
    objects: Objects<Members>,
}

impl Replica {
    fn new() -> Self {
        Self {
            store: MemoryStore::new(),
            objects: Objects::new(Arc::new(WorkerRegistry::new())),
        }
    }

    fn write(&self, url: &str, role: Role, vision: bool) -> WorkerId {
        let facts = WorkerFacts {
            key: url.to_string(),
            engine: url.to_string(),
            incarnation: 1,
            role,
            models: vec![MODEL.to_string()],
            dp_size: 1,
            vision,
            ..WorkerFacts::default()
        };
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    fn remove(&self, url: &str) {
        let row = self.objects.read_row_under(url).expect("a row");
        let removed = self.objects.remove(&self.store, row.id, row.revision);
        assert!(removed.is_some());
    }

    /// Tells the row under `url` connected: its worker reads ready.
    fn connect(&self, url: &str) {
        let row = self.objects.read_row_under(url).expect("a row");
        self.objects.connect_row(&self.store, row.id, row.revision);
    }

    /// A worker another writer registers: the holder lays no row for it.
    fn register_stray(&self) {
        let stray = ready_worker(STRAY, MODEL);
        assert!(self.objects.registry().register(stray).is_some());
    }

    fn generation(&self) -> Arc<Members> {
        let registry = self.objects.registry();
        registry
            .model_generation(MODEL)
            .expect("the model's generation")
    }

    fn lent<'a>(&self, generation: &'a Members, role: Role) -> Vec<(&'a str, bool)> {
        let list = self.objects.lent(generation, role);
        let facts = list.facts.expect("the holder lends facts");
        assert_eq!(facts.len(), list.workers.len(), "one fact a worker");
        let urls = list.workers.iter().map(|worker| worker.url());
        urls.zip(facts.iter().map(|fact| fact.vision)).collect()
    }
}

fn engine() -> InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    InProcess::new(AppliedSpec::validate(&document).expect("the preset validates"))
}

struct Asks<'a>(Request<'a>, LentList<'a>);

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
        WorkerLists::Single(self.1)
    }
}

#[test]
fn each_role_is_lent_in_the_registrys_order_with_its_rows_facts() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    replica.write(SINGLE_1, Role::Single, true);
    replica.write(DECODE, Role::Decode, true);
    replica.write(ENCODE, Role::Encode, true);
    let generation = replica.generation();

    let singles = [(SINGLE_0, false), (SINGLE_1, true)];
    assert_eq!(replica.lent(&generation, Role::Single), singles);
    assert_eq!(replica.lent(&generation, Role::Prefill), [(PREFILL, false)]);
    assert_eq!(replica.lent(&generation, Role::Decode), [(DECODE, true)]);
    assert_eq!(replica.lent(&generation, Role::Encode), [(ENCODE, true)]);
    assert_eq!(replica.objects.unstated(), 0);

    let single = replica.objects.lent(&generation, Role::Single);
    let again = replica.objects.lent(&generation, Role::Single);
    assert!(Arc::ptr_eq(single.workers, again.workers), "cut once");
    assert!(ptr::eq(single.cell, again.cell), "one cell a role");
    let prefill = replica.objects.lent(&generation, Role::Prefill);
    assert!(!ptr::eq(single.cell, prefill.cell));

    let engine = engine();
    let records = engine
        .members_of(single)
        .records(engine.standing_spec(), engine.clock());
    let take_images: Vec<bool> = records.fixed().iter().map(|row| row.vision).collect();
    assert_eq!(take_images, [false, true]);
}

/// Zero means no id. Retries skip tried row ids, but positions index the lent list.
#[test]
fn a_decision_over_a_lent_list_names_its_targets_by_their_rows_ids() {
    let replica = Replica::new();
    // Putting the stray first makes registry positions differ from lent positions.
    replica.register_stray();
    let first = replica.write(SINGLE_0, Role::Single, false);
    let second = replica.write(SINGLE_1, Role::Single, false);
    assert!(first != WorkerId(0) && second != WorkerId(0));
    for url in [SINGLE_0, SINGLE_1] {
        let row = replica.objects.read_row_under(url).expect("a row");
        replica
            .objects
            .connect_row(&replica.store, row.id, row.revision);
    }
    let generation = replica.generation();
    let list = replica.objects.lent(&generation, Role::Single);
    let facts = list.facts.expect("the holder lends facts");
    let stated: Vec<Option<WorkerId>> = facts.iter().map(|fact| fact.id).collect();
    assert_eq!(stated, [Some(first), Some(second)]);

    let engine = engine();
    let tried = [first];
    let retry = Request {
        id: b"request",
        facts: RequestFacts {
            model: MODEL,
            seed: 7,
            tried: &tried,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let asks = Asks(retry, list);
    for _ in 0..4 {
        let answered = engine.decide_at(&asks, Instant::now).expect("an answer");
        let (whole, _) = answered.whole().expect("a whole decision");
        let pick = whole.decision.pick().expect("a pick");
        let targets: Vec<(WorkerId, u32)> = pick
            .targets
            .iter()
            .map(|target| (target.id, target.position))
            .collect();
        assert_eq!(targets, [(second, 1)], "the tried row's worker is passed");
    }
}

#[test]
fn a_join_publishes_a_generation_that_lends_the_new_worker() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    let before = replica.generation();
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_0, false)]);

    replica.write(SINGLE_1, Role::Single, true);
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&before, &after), "another generation");
    let joined = [(SINGLE_0, false), (SINGLE_1, true)];
    assert_eq!(replica.lent(&after, Role::Single), joined);
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_0, false)]);
    let cell = |generation: &Members| {
        let list = replica.objects.lent(generation, Role::Single);
        ptr::from_ref(list.cell)
    };
    assert_ne!(cell(&before), cell(&after), "a cell of its own");
    assert_eq!(replica.objects.unstated(), 0);
}

#[test]
fn a_leave_publishes_a_generation_that_lends_the_rest() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, true);
    replica.remove(SINGLE_0);
    let rest = replica.generation();
    assert_eq!(replica.lent(&rest, Role::Single), [(SINGLE_1, true)]);
    assert_eq!(replica.objects.unstated(), 0);
}

#[test]
fn a_replacement_publishes_a_generation_with_the_rows_new_facts() {
    let replica = Replica::new();
    let row = replica.write(SINGLE_0, Role::Single, false);
    let before = replica.generation();
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_0, false)]);

    assert_eq!(replica.write(SINGLE_0, Role::Single, true), row);
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&before, &after), "another generation");
    assert_eq!(replica.lent(&after, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_0, false)]);
    assert_eq!(replica.objects.unstated(), 0);
}

#[test]
fn a_generation_another_writer_published_is_lent_with_the_rows_facts() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, true);
    let before = replica.generation();
    let worker = Arc::clone(&before.members()[0]);
    let cards = vec![ModelCard::new(MODEL), ModelCard::new("another")];
    assert!(replica.objects.registry().refresh_models(&worker, cards));
    let after = replica.generation();
    assert!(!Arc::ptr_eq(&before, &after), "another generation");
    assert_eq!(replica.lent(&after, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.objects.unstated(), 0);
}

#[test]
fn a_member_with_no_row_is_left_out_and_counted() {
    let replica = Replica::new();
    replica.register_stray();
    let row = replica.write(SINGLE_0, Role::Single, true);
    let generation = replica.generation();
    assert_eq!(generation.members().len(), 2);
    let unstated_before = replica.objects.unstated();
    assert!(unstated_before >= 1);
    assert_eq!(replica.lent(&generation, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.objects.unstated(), unstated_before);
    let list = replica.objects.lent(&generation, Role::Single);
    let facts = list.facts.expect("the holder lends facts");
    let ids: Vec<Option<WorkerId>> = facts.iter().map(|fact| fact.id).collect();
    assert_eq!(ids, [Some(row)]);
}

#[test]
fn a_generation_first_asked_once_its_worker_left_is_lent_without_it() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, true);
    replica.write(SINGLE_1, Role::Single, true);
    let before = replica.generation();
    replica.remove(SINGLE_0);
    assert_eq!(before.members().len(), 2);
    assert_eq!(
        replica.lent(&before, Role::Single),
        [(SINGLE_0, true), (SINGLE_1, true)]
    );
    assert_eq!(replica.objects.unstated(), 0);
    let lazy = Members::of(Arc::clone(before.members()));
    assert_eq!(replica.lent(&lazy, Role::Single), [(SINGLE_1, true)]);
    assert_eq!(replica.objects.unstated(), 1);
    let rest = replica.generation();
    assert_eq!(replica.lent(&rest, Role::Single), [(SINGLE_1, true)]);
    assert_eq!(replica.objects.unstated(), 1);
}

#[test]
fn a_generation_first_asked_once_its_worker_was_replaced_is_lent_without_it() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    let before = replica.generation();
    replica.write(SINGLE_0, Role::Single, true);
    assert_eq!(before.members().len(), 1);
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_0, false)]);
    assert_eq!(replica.objects.unstated(), 0);
    let lazy = Members::of(Arc::clone(before.members()));
    assert!(replica.lent(&lazy, Role::Single).is_empty());
    assert_eq!(replica.objects.unstated(), 1);
    let after = replica.generation();
    assert_eq!(replica.lent(&after, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.objects.unstated(), 1);
}

#[test]
fn asks_that_meet_at_a_generations_first_ask_cut_its_lists_once() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, true);
    replica.register_stray();
    let generation = replica.generation();
    let start = Barrier::new(8);
    let ask = || {
        start.wait();
        Arc::clone(replica.objects.lent(&generation, Role::Single).workers)
    };
    let lists: Vec<_> = thread::scope(|scope| {
        let asks: Vec<_> = (0..8).map(|_| scope.spawn(ask)).collect();
        let lent = asks.into_iter().map(|ask| ask.join().expect("an ask"));
        lent.collect()
    });
    assert!(lists.iter().all(|list| Arc::ptr_eq(list, &lists[0])));
    // The stray worker increments the count once per read of the rows.
    assert_eq!(replica.objects.unstated(), 1, "one read of the rows");
}

#[test]
fn facts_of_another_count_than_the_members_are_refused() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, true);
    let generation = Members::of(Arc::clone(replica.generation().members()));
    let short = catch_unwind(AssertUnwindSafe(|| {
        let _ = generation.lent(Role::Single, |_| Box::default());
    }));
    assert!(short.is_err(), "no answer for the one member");
    assert_eq!(replica.lent(&generation, Role::Single), [(SINGLE_0, true)]);
}

#[test]
fn a_generation_of_no_member_lends_empty_lists() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.remove(SINGLE_0);
    let registry = replica.objects.registry();
    assert!(registry.model_generation(MODEL).is_none());
    let empty = Members::of(Arc::new([]));
    assert!(replica.lent(&empty, Role::Single).is_empty());
    assert!(replica.lent(&empty, Role::Decode).is_empty());
    assert_eq!(replica.objects.unstated(), 0);
}

#[cfg(feature = "controller")]
#[test]
fn a_controllers_holder_lends_its_own_number_for_a_row_that_states_no_runtime() {
    use std::collections::BTreeMap;

    use crate::{
        engine::{view::WireModes, DemandFacts},
        worker_host::wire_number,
    };

    let lent_by = |objects: Objects<Members>, told: u32| {
        let store = MemoryStore::new();
        let replica = Replica { store, objects };
        for (url, kind, modes, runtime) in [
            (SINGLE_0, "vllm", WireModes::GRPC, 0),
            (SINGLE_1, "", WireModes::NONE, 0),
            (STRAY, "vllm", WireModes::GRPC, 7),
        ] {
            let facts = WorkerFacts {
                key: url.to_string(),
                engine: url.to_string(),
                incarnation: 1,
                role: Role::Single,
                models: vec![MODEL.to_string()],
                dp_size: 1,
                engine_kind: kind.to_string(),
                wire_modes: modes,
                demand_facts: DemandFacts {
                    runtime,
                    ..DemandFacts::default()
                },
                wire_number: told,
                ..WorkerFacts::default()
            };
            let written = replica
                .objects
                .upsert(&replica.store, facts, Registrant::Control);
            written.expect("the store takes the write");
        }
        let generation = replica.generation();
        let list = replica.objects.lent(&generation, Role::Single);
        let facts = list.facts.expect("the holder lends facts");
        let urls = list.workers.iter().map(|worker| worker.url().to_owned());
        let lent: BTreeMap<String, u32> = urls
            .zip(facts.iter().map(|fact| fact.demands.runtime))
            .collect();
        [SINGLE_0, SINGLE_1, STRAY].map(|url| lent[url])
    };
    let holder = || Objects::new(Arc::new(WorkerRegistry::new()));
    let over_grpc = wire_number("vllm", WireModes::GRPC);
    let unnamed = wire_number("", WireModes::NONE);
    assert_ne!(over_grpc, unnamed);
    assert_eq!(
        lent_by(holder().numbering_wires(), 0),
        [over_grpc, unnamed, 7],
        "a controller's holder"
    );
    assert_eq!(lent_by(holder(), 0), [0, 0, 7], "in a host's own process");
    assert_eq!(lent_by(holder(), over_grpc), [0, 0, 7], "a following host");
}

#[test]
fn a_generations_ring_holds_every_roles_workers_under_their_rows_ids() {
    use crate::policies::consistent_hashing::LentRing;

    let replica = Replica::new();
    replica.register_stray();
    let rows = [
        (SINGLE_0, replica.write(SINGLE_0, Role::Single, false)),
        (PREFILL, replica.write(PREFILL, Role::Prefill, false)),
        (DECODE, replica.write(DECODE, Role::Decode, false)),
        (ENCODE, replica.write(ENCODE, Role::Encode, false)),
    ];
    let generation = replica.generation();
    let ring = replica.objects.ring(&generation, MODEL);
    let again = replica.objects.ring(&generation, MODEL);
    assert!(ptr::eq(ring, again), "laid once a generation");

    let walked = |ring: &MembersRing| {
        let (mut ids, mut urls) = (Vec::new(), Vec::new());
        ring.walk_ids(0, &mut |id| {
            ids.push(id);
            false
        });
        ring.walk(0, &mut |url| {
            urls.push(url.to_owned());
            false
        });
        (ids, urls)
    };
    let (ids, urls) = walked(ring);
    assert_eq!(ids.len(), rows.len(), "the worker with no row is left out");
    for (id, url) in ids.iter().zip(&urls) {
        let row = rows.iter().find(|(address, _)| address == url);
        assert_eq!(row.map(|row| row.1), Some(*id), "{url} by its row's id");
    }

    replica.write(SINGLE_1, Role::Single, false);
    let next = replica.generation();
    let over_kept = replica.objects.ring(&next, MODEL);
    assert_eq!(walked(over_kept).0.len(), rows.len() + 1);
    assert_eq!(walked(ring).0, ids, "the earlier generation keeps its ring");
    let roles = [Role::Single, Role::Prefill, Role::Decode, Role::Encode];
    let lists = roles.map(|role| replica.objects.lent(&next, role));
    let over_none = MembersRing::over(lists.into_iter(), None);
    assert_eq!(walked(over_kept), walked(&over_none), "as laid over none");
}

#[test]
fn a_generations_debug_form_prints_no_credential() {
    let replica = Replica::new();
    replica.write("http://user:secret@single-0:8000", Role::Single, false);
    let generation = replica.generation();
    let shown = || format!("{generation:?}");
    assert!(!shown().contains("secret"), "no ring laid");
    replica.objects.ring(&generation, MODEL);
    assert!(!shown().contains("secret"), "its ring laid");
}

/// A membership change publishes a generation with its summaries built already. Its first lend,
/// cell fill and first question attach no summary, ask no worker, and wait for no runtime lock.
#[test]
fn the_first_lend_after_a_membership_change_asks_no_worker_and_takes_no_runtime_lock() {
    let replica = Replica::new();
    let url = |at: usize| format!("http://single-{at}:8000");
    for at in 0..64 {
        replica.write(&url(at), Role::Single, false);
        replica.connect(&url(at));
    }
    let generation = replica.generation();
    let states: Vec<_> = generation
        .members()
        .iter()
        .map(|member| member.runtime_state().expect("the worker's state"))
        .collect();
    let attached = || -> Vec<usize> {
        let states = states.iter();
        states
            .map(|state| state.live_routing_summary_count())
            .collect()
    };
    let before = attached();
    let engine = engine();

    let held: Vec<_> = states
        .iter()
        .map(|state| state.lock_routing_summaries_for_test())
        .collect();
    let (tell, told) = mpsc::channel();
    let first = thread::scope(|scope| {
        scope.spawn(|| {
            let lent = replica.objects.lent(&generation, Role::Single);
            let members = engine.members_of(lent);
            let (spec, clock) = (engine.standing_spec(), engine.clock());
            let records = members.records(spec, clock);
            let asked = Arc::new(AtomicUsize::new(0));
            let behind = |worker| count_worker_reads(Arc::clone(worker), Arc::clone(&asked));
            let counted: Vec<Arc<dyn Worker>> = lent.workers.iter().map(behind).collect();
            let stands = records.stands();
            let live = Live::at(spec.engine(), clock, Instant::now(), None, None);
            let mut facts = RequestFacts {
                model: MODEL,
                phase: Phase::Single,
                seed: 1,
                ..RequestFacts::default()
            };
            let cx = Constraints::default();
            let decision = decide(spec.engine(), records, &counted, &live, &mut facts, &cx);
            assert!(decision.pick().is_some());
            let summary = lent.summary();
            let summed = summary.map(|summary| (summary.len(), summary.all_available()));
            let said = (asked.load(Ordering::Relaxed), stands, summed);
            tell.send(said).expect("the case waits");
        });
        let first = told.recv_timeout(Duration::from_secs(10));
        drop(held);
        first
    });
    let (asked, stands, summed) = first.expect("the first lend waits for no worker's lock");
    assert_eq!(asked, 0, "workers asked by the generation's first decision");
    assert!(stands, "every worker is available");
    assert_eq!(summed, Some((64, true)), "the list's summary, whole ahead");
    assert_eq!(attached(), before, "the lend attached no summary");
}

/// The first lend, cell fill and `records` read no worker's published state or load. Wrappers
/// count reads from before `lent`; `Members::of` builds the summary from the concrete workers,
/// since `PoolRoutingSummary` and `PoolRecords::states` require concrete `BasicWorker`s.
#[test]
fn the_first_lend_and_fill_read_no_published_state() {
    let url = |at: usize| format!("http://single-{at}:8000");
    let workers: Arc<[Arc<dyn Worker>]> = (0..64).map(|at| ready_worker(&url(at), MODEL)).collect();
    let reads = Arc::new(AtomicUsize::new(0));
    let counted = |worker| count_worker_reads(Arc::clone(worker), Arc::clone(&reads));
    let generation = Members {
        members: workers.iter().map(counted).collect(),
        ..Members::of(Arc::clone(&workers))
    };
    let stated = Stated {
        facts: FixedFacts::default(),
        reach: Reach {
            wires: Default::default(),
            from: Reachability::Any,
        },
    };
    let engine = engine();

    let lent = generation.lent(Role::Single, |members| {
        vec![Some(stated); members.len()].into()
    });
    let summed = lent.summary().map(|summary| summary.len());
    assert_eq!(summed, Some(64), "the list's summary, in its cell");
    let _ = engine
        .members_of(lent)
        .records(engine.standing_spec(), engine.clock());
    let read = || reads.load(Ordering::Relaxed);
    assert_eq!(read(), 0, "reads of a worker's published state or load");
    assert!(lent.workers[0].published_available());
    assert_eq!(read(), 1, "the list's workers count their reads");
}

/// A generation is built with one summary a role, at the registry's write. Every lend hands
/// that one, and so does a generation published again over the same members, whether the
/// first was cut by then or not. No republish attaches another summary to a worker.
#[test]
fn a_generations_summaries_are_built_once_and_shared_by_a_republish() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    let summary = |generation: &Members, role| {
        let lent = replica.objects.lent(generation, role);
        lent.summary().cloned()
    };
    let first = replica.generation();
    let states: Vec<_> = first
        .members()
        .iter()
        .map(|member| member.runtime_state().expect("the worker's state"))
        .collect();
    let attached = || -> Vec<usize> {
        let states = states.iter();
        states
            .map(|state| state.live_routing_summary_count())
            .collect()
    };
    // The model's generation and the fleet's each built one, ahead of any lend.
    assert_eq!(attached(), [2; 3], "built with the generations");

    replica.objects.registry().publish_again();
    let uncut = replica.generation();
    let singles = summary(&first, Role::Single).expect("the singles' summary");
    assert_eq!(singles.len(), 2);
    let prefills = summary(&first, Role::Prefill).expect("the prefill's summary");
    assert_eq!(prefills.len(), 1);
    assert!(
        summary(&first, Role::Decode).is_none(),
        "a role of no member"
    );
    let again = summary(&first, Role::Single).expect("lent again");
    assert!(Arc::ptr_eq(&singles, &again), "one a generation");
    let again = summary(&uncut, Role::Single).expect("published again uncut");
    assert!(
        Arc::ptr_eq(&singles, &again),
        "shared ahead of the first cut"
    );

    // Eight more: past a worker's four inline slots, were each to attach anew.
    let mut last = uncut;
    for _ in 0..8 {
        replica.objects.registry().publish_again();
        let next = replica.generation();
        let (before, after) = (
            replica.objects.lent(&last, Role::Single),
            replica.objects.lent(&next, Role::Single),
        );
        assert!(Arc::ptr_eq(before.workers, after.workers), "the cut shared");
        assert!(!ptr::eq(before.cell, after.cell), "a cell of its own");
        let again = after.summary().expect("published again");
        assert!(Arc::ptr_eq(&singles, again), "the summary shared");
        last = next;
    }
    assert_eq!(attached(), [2; 3], "no republish attached a summary");
    for state in &states {
        assert_eq!(state.routing_summary_overflow_len(), 0);
    }
}

/// A role's summary is of every member of the role. A list the cut leaves a member out of is
/// lent with none: the engine asks that list's workers, as it did. So is that list of a
/// generation published again, which shares the cut.
#[test]
fn a_list_that_leaves_a_member_out_is_lent_with_no_summary() {
    let replica = Replica::new();
    replica.register_stray();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    let check = |generation: &Members| {
        let single = replica.objects.lent(generation, Role::Single);
        assert_eq!(single.workers.len(), 1, "the stray is left out");
        assert!(single.summary().is_none(), "the summary of two members");
        let prefill = replica.objects.lent(generation, Role::Prefill);
        let summary = prefill.summary().cloned().expect("a list left whole");
        assert_eq!(summary.len(), 1, "a list left whole");
        (Arc::clone(single.workers), summary)
    };
    let first = replica.generation();
    let (cut, prefill_summary) = check(&first);
    replica.objects.registry().publish_again();
    let again = replica.generation();
    assert!(!Arc::ptr_eq(&first, &again), "published again");
    let (shared_cut, again_summary) = check(&again);
    assert!(Arc::ptr_eq(&cut, &shared_cut), "the cut shared");
    assert!(
        Arc::ptr_eq(&prefill_summary, &again_summary),
        "the prefill summary kept"
    );
}

/// A summary is of its own generation's members and follows their published states. Behind
/// a join, a replacement in place and a leave, each generation's summary says what the
/// workers of its list say.
#[test]
fn each_membership_change_publishes_summaries_of_its_own_members() {
    let replica = Replica::new();
    let says = |generation: &Members| {
        let lent = replica.objects.lent(generation, Role::Single);
        let summary = lent.summary().expect("the singles' summary");
        assert_eq!(summary.len(), lent.workers.len(), "one count a worker");
        let every = lent
            .workers
            .iter()
            .all(|worker| worker.published_available());
        assert_eq!(summary.all_available(), every, "the workers' own word");
        every
    };
    replica.write(SINGLE_0, Role::Single, false);
    replica.connect(SINGLE_0);
    let alone = replica.generation();
    assert!(says(&alone), "one connected worker");

    replica.write(SINGLE_1, Role::Single, false);
    let joined = replica.generation();
    assert!(!says(&joined), "the worker that joined is not connected");
    replica.connect(SINGLE_1);
    assert!(says(&joined) && says(&alone), "connected");

    // The row's facts move: another object stands in the first one's place.
    replica.write(SINGLE_0, Role::Single, true);
    let replaced = replica.generation();
    let list = replica.objects.lent(&replaced, Role::Single);
    let stands = |worker: &&Arc<dyn Worker>| worker.url() == SINGLE_0;
    let object = Arc::clone(list.workers.iter().find(stands).expect("its object"));
    let moved = joined
        .members()
        .iter()
        .all(|old| !Arc::ptr_eq(old, &object));
    assert!(moved, "another object");
    let was = says(&replaced);
    assert!(object.set_overloaded(true));
    assert!(!says(&replaced), "the standing object overloaded");
    says(&joined);
    assert!(object.set_overloaded(false));
    assert_eq!(says(&replaced), was, "the veto lifted");

    replica.remove(SINGLE_1);
    let rest = replica.generation();
    says(&rest);
    let left = replica.objects.lent(&rest, Role::Single).workers.len();
    assert_eq!(left, 1, "the rest");
}

#[test]
fn the_first_lend_after_a_membership_write_uses_the_precomputed_cut() {
    use crate::worker_host::objects::take_fixed_facts_calls;

    let replica = Replica::new();
    let assert_precomputed = |generation: &Arc<Members>, expected_len: usize, label: &str| {
        assert!(generation.is_cut(), "{label}: by_role cut before lend");
        let held = replica.objects.lock_held_for_test();
        let (tell, told) = mpsc::channel();
        let result = thread::scope(|scope| {
            scope.spawn(|| {
                let _ = take_fixed_facts_calls();
                let lent = replica.objects.lent(generation, Role::Single);
                let reach = replica.objects.reach(generation, Role::Single);
                let calls = take_fixed_facts_calls();
                tell.send((lent.workers.len(), reach.worker_count(), calls))
                    .expect("the case waits");
            });
            let result = told.recv_timeout(Duration::from_secs(5));
            drop(held);
            result
        });
        let (lent_len, reach_len, calls) = result.expect("lent/reach takes no held lock");
        assert_eq!(calls, 0, "{label}: zero fixed_facts calls on lent/reach");
        assert_eq!(
            (lent_len, reach_len),
            (expected_len, expected_len),
            "{label}"
        );
    };

    // 1. Join (put_beside) on two models + fleet generation.
    let write_models = |url: &str, models: Vec<String>, vision: bool| {
        let facts = WorkerFacts {
            key: url.to_string(),
            engine: url.to_string(),
            incarnation: 1,
            role: Role::Single,
            models,
            dp_size: 1,
            vision,
            ..WorkerFacts::default()
        };
        replica
            .objects
            .upsert(&replica.store, facts, Registrant::Control)
            .expect("store takes write");
    };
    write_models(SINGLE_0, vec![MODEL.into(), "m2".into()], false);
    write_models(SINGLE_1, vec![MODEL.into(), "m2".into()], false);
    let gen_m = replica.generation();
    let gen_m2 = replica
        .objects
        .registry()
        .model_generation("m2")
        .expect("m2");
    let fleet = replica.objects.registry().global_generation();
    assert_precomputed(&gen_m, 2, "join model");
    assert_precomputed(&gen_m2, 2, "join second model");
    assert!(!fleet.is_cut(), "join leaves fleet lazy");

    // 2. Replace dropping a model (put_beside): both kept and left model generations precomputed.
    write_models(SINGLE_0, vec![MODEL.into()], true);
    let gen_m_rep = replica.generation();
    let gen_m2_rep = replica
        .objects
        .registry()
        .model_generation("m2")
        .expect("m2");
    let fleet_rep = replica.objects.registry().global_generation();
    assert_precomputed(&gen_m_rep, 2, "replace kept model");
    assert_precomputed(&gen_m2_rep, 1, "replace left model");
    assert!(!fleet_rep.is_cut(), "replace leaves fleet lazy");

    // 3. Remove (end).
    replica.remove(SINGLE_1);
    let gen_end = replica.generation();
    let fleet_end = replica.objects.registry().global_generation();
    assert_precomputed(&gen_end, 1, "remove model");
    assert!(!fleet_end.is_cut(), "remove leaves fleet lazy");

    // 4. Restore / reconcile laying 2 rows inside batch_membership + restate on unchanged row.
    let mut cut = replica.objects.checkpoint(&replica.store);
    cut.rows[0].maker = Registrant::provider("static", "k").expect("provider");
    let mut added = cut.rows[0].clone();
    added.id = WorkerId(99);
    added.facts.key = SINGLE_1.to_string();
    added.facts.engine = SINGLE_1.to_string();
    added.facts.vision = false;
    let mut added2 = added.clone();
    added2.id = WorkerId(100);
    added2.facts.key = "http://single-2:8000".to_string();
    added2.facts.engine = added2.facts.key.clone();
    cut.rows.push(added);
    cut.rows.push(added2);
    assert!(replica.objects.restore_from(&replica.store, cut));
    let gen_rest = replica.generation();
    assert!(
        !Arc::ptr_eq(&gen_rest, &gen_end),
        "restore published a new generation"
    );
    assert_precomputed(&gen_rest, 3, "reconcile model");
    assert!(
        !replica.objects.registry().global_generation().is_cut(),
        "reconcile leaves fleet lazy"
    );
    replica.remove("http://single-2:8000");
    replica.remove(SINGLE_1);

    // 5. Generation::again shares the precomputed cut with a fresh cell.
    let before = replica.generation();
    replica.objects.registry().publish_again();
    let again = replica.generation();
    assert_precomputed(&again, 1, "publish_again");
    let (b_lent, a_lent) = (
        replica.objects.lent(&before, Role::Single),
        replica.objects.lent(&again, Role::Single),
    );
    assert!(Arc::ptr_eq(b_lent.workers, a_lent.workers), "cut shared");
    assert!(!ptr::eq(b_lent.cell, a_lent.cell), "fresh cell");

    // 6. Generation::of takes neither held nor runtime lock (both unstaged and staged paths).
    let held = replica.objects.lock_held_for_test();
    let state = again.members()[0].runtime_state().expect("runtime state");
    let rt = state.lock_routing_summaries_for_test();
    let (tell, told) = mpsc::channel();
    let (unstaged_cut, staged_cut) = thread::scope(|scope| {
        scope.spawn(|| {
            let unstaged = Members::of(Arc::clone(again.members()));
            let local_staged = parking_lot::Mutex::new(Staged::default());
            let local_unstated = AtomicU64::new(0);
            let stated = Stated {
                facts: FixedFacts::default(),
                reach: Reach {
                    wires: Default::default(),
                    from: Reachability::Any,
                },
            };
            let _guard = enter_staged(
                &local_staged,
                &local_unstated,
                None,
                Some((&again.members()[0], stated)),
            );
            let staged = Members::of(Arc::clone(again.members()));
            drop(_guard);
            tell.send((unstaged.is_cut(), staged.is_cut()))
                .expect("the case waits");
        });
        let result = told.recv_timeout(Duration::from_secs(5));
        drop((rt, held));
        result
    })
    .expect("Generation::of takes no held or runtime lock");
    assert!(!unstaged_cut, "unstaged Generation::of stays lazy");
    assert!(staged_cut, "staged Generation::of populates by_role");

    // 7. Stray registry write outside Objects falls back lazily and omits the stray.
    replica.register_stray();
    let stray_gen = replica.generation();
    assert!(!stray_gen.is_cut(), "stray generation stays lazy");
    let _ = take_fixed_facts_calls();
    let stray_lent = replica.objects.lent(&stray_gen, Role::Single);
    assert_eq!(take_fixed_facts_calls(), 1, "lazy fallback runs once");
    assert_eq!(stray_lent.workers.len(), 1, "stray omitted");
    assert!(stray_gen.is_cut(), "cut cached after fallback");
}

#[test]
fn refreshed_worker_removed_or_replaced_precomputes_previously_indexed_models() {
    use crate::worker_host::objects::take_fixed_facts_calls;

    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, false);
    let w0 = Arc::clone(
        replica
            .generation()
            .members()
            .iter()
            .find(|w| w.url() == SINGLE_0)
            .expect("single 0"),
    );
    assert!(replica
        .objects
        .registry()
        .refresh_models(&w0, vec![ModelCard::new("n")]));
    replica.remove(SINGLE_0);

    let after_remove = replica.generation();
    assert!(
        after_remove.is_cut(),
        "model m after removing refreshed worker must be precomputed"
    );
    let _ = take_fixed_facts_calls();
    assert_eq!(
        replica.lent(&after_remove, Role::Single),
        [(SINGLE_1, false)]
    );
    assert_eq!(take_fixed_facts_calls(), 0);

    // Replace case: refresh SINGLE_0 to model "n", then upsert it on model "p".
    replica.write(SINGLE_0, Role::Single, false);
    let w0 = Arc::clone(
        replica
            .generation()
            .members()
            .iter()
            .find(|w| w.url() == SINGLE_0)
            .expect("single 0 again"),
    );
    assert!(replica
        .objects
        .registry()
        .refresh_models(&w0, vec![ModelCard::new("n")]));
    let facts = WorkerFacts {
        key: SINGLE_0.to_string(),
        engine: SINGLE_0.to_string(),
        incarnation: 1,
        role: Role::Single,
        models: vec!["p".into()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    replica
        .objects
        .upsert(&replica.store, facts, Registrant::Control)
        .expect("store takes replace");
    let after_replace = replica.generation();
    assert!(
        after_replace.is_cut(),
        "model m after replacing refreshed worker must be precomputed"
    );
    let _ = take_fixed_facts_calls();
    assert_eq!(
        replica.lent(&after_replace, Role::Single),
        [(SINGLE_1, false)]
    );
    assert_eq!(take_fixed_facts_calls(), 0);

    // Fleet generation stays lazy on unbatched writes and shares cut on publish_again once cut.
    let fleet = replica.objects.registry().global_generation();
    assert!(
        !fleet.is_cut(),
        "fleet generation stays lazy on unbatched writes"
    );
    let _ = take_fixed_facts_calls();
    let f1 = replica.objects.lent(&fleet, Role::Single);
    assert_eq!(take_fixed_facts_calls(), 1, "fleet lazy fallback runs once");
    assert_eq!(f1.workers.len(), 2);
    replica.objects.registry().publish_again();
    let fleet2 = replica.objects.registry().global_generation();
    assert!(fleet2.is_cut(), "publish_again preserves cut fleet");
    let _ = take_fixed_facts_calls();
    let f2 = replica.objects.lent(&fleet2, Role::Single);
    assert_eq!(take_fixed_facts_calls(), 0);
    assert!(Arc::ptr_eq(f1.workers, f2.workers), "fleet cut shared");
    assert!(!ptr::eq(f1.cell, f2.cell), "fleet cell rotated");
}

#[test]
fn restating_an_undialed_row_leaves_no_entry_in_staged() {
    use crate::store::{GatewayId, WorkerStatus};

    let replica = Replica::new();
    replica.objects.follow_as(GatewayId(1));
    let facts = WorkerFacts {
        key: SINGLE_0.to_string(),
        engine: SINGLE_0.to_string(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.into()],
        dp_size: 1,
        reachable_from: Reachability::Gateway(GatewayId(2)),
        ..WorkerFacts::default()
    };
    replica
        .objects
        .upsert(&replica.store, facts, Registrant::Control)
        .expect("store takes undialed row");
    assert_eq!(replica.objects.staged_len(), 0, "put_alone stages nothing");

    for turn in 0..3 {
        let mut cut = replica.objects.checkpoint(&replica.store);
        cut.rows[0].maker = Registrant::provider("static", format!("k{turn}")).expect("provider");
        cut.rows[0].status = if turn % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::Pending
        };
        assert!(replica.objects.restore_from(&replica.store, cut));
        assert_eq!(
            replica.objects.staged_len(),
            0,
            "turn {turn}: undialed restate/status change must not stage"
        );
    }
    replica.remove(SINGLE_0);
    assert_eq!(replica.objects.staged_len(), 0, "no orphaned staged entry");
}

#[test]
fn direct_registry_removal_and_status_restore_leaves_no_staged_entry() {
    use crate::store::WorkerStatus;

    let replica = Replica::new();
    let row = replica.write(SINGLE_0, Role::Single, false);
    assert_eq!(replica.objects.staged_len(), 1, "dialed worker staged");

    let object_id = replica.objects.object(row).expect("object id");
    assert!(replica.objects.registry().remove(&object_id).is_some());

    let mut cut = replica.objects.checkpoint(&replica.store);
    let revision = cut.rows[0].revision;
    cut.rows[0].status = WorkerStatus::Ready;
    assert!(replica.objects.restore_from(&replica.store, cut));
    assert!(replica
        .objects
        .remove(&replica.store, row, revision)
        .is_some());
    assert_eq!(
        replica.objects.staged_len(),
        0,
        "status-only restore after direct registry remove must unstage displaced object"
    );
}

#[cfg(feature = "controller")]
#[test]
fn concurrent_try_cut_staged_and_lent_serialize_initialization() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    replica.write(DECODE, Role::Decode, false);
    let fleet = replica.objects.registry().global_generation();
    assert!(!fleet.is_cut(), "fresh uncarried fleet starts uncut");

    let matching_entries: Box<[Option<Stated>]> = fleet
        .members()
        .iter()
        .map(|member| {
            let row = replica.objects.read_row_under(member.url()).expect("row");
            Some(Stated {
                facts: FixedFacts {
                    id: Some(row.id),
                    ..FixedFacts::default()
                },
                reach: Reach {
                    wires: Default::default(),
                    from: Reachability::Any,
                },
            })
        })
        .collect();
    let matching_stated = || matching_entries.clone();

    // A staging mismatch must leave by_role unfilled so a later matching attempt installs staged.
    let mismatch_calls = AtomicUsize::new(0);
    let _ = fleet.try_cut_staged(
        |members| {
            mismatch_calls.fetch_add(1, Ordering::SeqCst);
            let mut stated = matching_stated();
            stated[0] = None;
            assert_eq!(stated.len(), members.len());
            (stated, 1)
        },
        |_| panic!("mismatch must not commit"),
    );
    assert_eq!(mismatch_calls.load(Ordering::SeqCst), 1);
    assert!(!fleet.is_cut(), "staging mismatch leaves by_role unfilled");

    let calls = AtomicUsize::new(0);
    let commits = AtomicUsize::new(0);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (contender_tx, contender_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let contenders_started = Barrier::new(3);
    let (fleet_ref, calls_ref, commits_ref, matching_ref, started_ref) = (
        &fleet,
        &calls,
        &commits,
        &matching_stated,
        &contenders_started,
    );
    let contender_tx2 = contender_tx.clone();

    thread::scope(|scope| {
        let first = scope.spawn(move || {
            let _ = fleet_ref.try_cut_staged(
                |_| {
                    calls_ref.fetch_add(1, Ordering::SeqCst);
                    entered_tx
                        .send(())
                        .expect("main waits for first initializer");
                    release_rx
                        .recv_timeout(Duration::from_secs(5))
                        .expect("main releases first initializer");
                    (matching_ref(), 0)
                },
                |_| {
                    commits_ref.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first initializer entered");

        let second = scope.spawn(move || {
            started_ref.wait();
            let _ = fleet_ref.try_cut_staged(
                |_| {
                    calls_ref.fetch_add(1, Ordering::SeqCst);
                    let _ = contender_tx.send("try_cut_staged");
                    (matching_ref(), 0)
                },
                |_| {
                    commits_ref.fetch_add(1, Ordering::SeqCst);
                },
            );
        });

        let third = scope.spawn(move || {
            started_ref.wait();
            let _ = fleet_ref.lent(Role::Single, |_| {
                calls_ref.fetch_add(1, Ordering::SeqCst);
                let _ = contender_tx2.send("lent");
                matching_ref()
            });
        });

        started_ref.wait();
        let raced = contender_rx.recv_timeout(Duration::from_millis(50));
        release_tx.send(()).expect("first initializer waits");

        first.join().expect("first thread");
        second.join().expect("second thread");
        third.join().expect("third thread");

        assert!(
            raced.is_err(),
            "concurrent caller entered initializer while first cut was in flight: {raced:?}"
        );
    });

    assert!(fleet.is_staged_cut(), "winner installed staged cut");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "concurrent try_cut_staged and lent must initialize once"
    );
    assert_eq!(
        commits.load(Ordering::SeqCst),
        1,
        "on_commit runs once for the winning initializer"
    );
    let no_lookup = |_: &[Arc<dyn Worker>]| panic!("already cut");
    assert_eq!(fleet.lent(Role::Single, no_lookup).workers.len(), 1);
    assert_eq!(fleet.lent(Role::Prefill, no_lookup).workers.len(), 1);
    assert_eq!(fleet.lent(Role::Decode, no_lookup).workers.len(), 1);
}

#[cfg(feature = "controller")]
#[test]
fn same_generation_staging_mismatch_fallback_looks_up_fleet_once() {
    use crate::worker_host::objects::take_fixed_facts_calls;

    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, false);
    let stale_fleet = replica.objects.registry().global_generation();
    assert!(!stale_fleet.is_cut(), "uncarried fleet starts uncut");

    // Removing SINGLE_1 publishes a new fleet before dropping its by_object entry, leaving
    // stale_fleet uncut so a reload returning stale_fleet exercises the single-lookup fallback.
    replica.remove(SINGLE_1);
    let current_fleet = replica.objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&stale_fleet, &current_fleet));

    let unstated_before = replica.objects.unstated();
    let _ = take_fixed_facts_calls();
    let _ = Members::take_staged_reach_misses();
    let same_gen = replica
        .objects
        .ready_generation(Arc::clone(&stale_fleet), || Some(Arc::clone(&stale_fleet)))
        .expect("bounded fallback returns the same generation");
    assert!(Arc::ptr_eq(&same_gen, &stale_fleet));
    let lent = replica.objects.lent(&same_gen, Role::Single);
    let reach = replica.objects.reach(&same_gen, Role::Single);
    assert_eq!(
        take_fixed_facts_calls(),
        1,
        "same-generation staging mismatch fallback must look up the fleet once"
    );
    assert_eq!(
        lent.workers.iter().map(|w| w.url()).collect::<Vec<_>>(),
        [SINGLE_0]
    );
    assert_eq!(reach.worker_count(), 1);
    assert_eq!(Members::take_staged_reach_misses(), 1);
    assert_eq!(replica.objects.unstated(), unstated_before + 1);

    let again = replica
        .objects
        .ready_generation(Arc::clone(&stale_fleet), || Some(Arc::clone(&stale_fleet)))
        .expect("already-cut fallback generation");
    assert!(Arc::ptr_eq(&again, &stale_fleet));
    let _ = replica.objects.lent(&again, Role::Single);
    assert_eq!(take_fixed_facts_calls(), 0);
    assert_eq!(Members::take_staged_reach_misses(), 0);

    let recovered = replica
        .objects
        .ready_generation(stale_fleet, || {
            Some(replica.objects.registry().global_generation())
        })
        .expect("recovered staged generation");
    assert!(Arc::ptr_eq(&recovered, &current_fleet));
    assert!(recovered.is_staged_cut());
    assert!(recovered.again().is_staged_cut());
    let current_lent = replica.objects.lent(&recovered, Role::Single);
    assert_eq!(current_lent.workers.len(), 1);
    assert_eq!(take_fixed_facts_calls(), 1);
    assert_eq!(Members::take_staged_reach_misses(), 0);
}

#[cfg(feature = "controller")]
#[test]
fn removal_mismatch_skips_cut_parts_and_clones_when_advancing() {
    use crate::worker_host::objects::take_fixed_facts_calls;

    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    replica.write(DECODE, Role::Decode, false);
    let stale_fleet = replica.objects.registry().global_generation();
    assert!(!stale_fleet.is_cut(), "uncarried fleet starts uncut");
    assert_eq!(stale_fleet.members().len(), 4);

    replica.remove(SINGLE_1);
    let current_fleet = replica.objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&stale_fleet, &current_fleet));
    assert_eq!(current_fleet.members().len(), 3);

    let default_stated = Stated {
        facts: FixedFacts::default(),
        reach: Reach {
            wires: Default::default(),
            from: Reachability::Any,
        },
    };
    let counts_before: Vec<usize> = stale_fleet
        .members()
        .iter()
        .map(Arc::strong_count)
        .collect();
    let _ = Members::take_cut_parts_calls();
    let miss = stale_fleet.try_cut_staged(
        |members| {
            let stated = members
                .iter()
                .map(|worker| (worker.url() != SINGLE_1).then_some(default_stated))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            (stated, 1)
        },
        |_| panic!("mismatch must not commit"),
    );
    assert!(matches!(miss, StagedCut::Miss(Some(_))));
    let counts_while_pending: Vec<usize> = stale_fleet
        .members()
        .iter()
        .map(Arc::strong_count)
        .collect();
    assert_eq!(
        (Members::take_cut_parts_calls(), counts_while_pending),
        (0, counts_before),
        "removal mismatch must skip cut_parts and avoid cloning surviving workers"
    );
    drop(miss);
    assert!(!stale_fleet.is_cut());

    let unstated_before = replica.objects.unstated();
    let _ = take_fixed_facts_calls();
    let _ = Members::take_cut_parts_calls();
    let _ = Members::take_staged_reach_misses();
    let recovered = replica
        .objects
        .ready_generation(Arc::clone(&stale_fleet), || {
            Some(replica.objects.registry().global_generation())
        })
        .expect("advances to current staged fleet");
    assert!(Arc::ptr_eq(&recovered, &current_fleet));
    assert!(recovered.is_staged_cut());
    assert!(!stale_fleet.is_cut());
    assert_eq!(
        Members::take_cut_parts_calls(),
        1,
        "only the newer staged generation should run cut_parts"
    );
    assert_eq!(Members::take_staged_reach_misses(), 0);
    assert_eq!(replica.objects.unstated(), unstated_before);
    assert_eq!(
        replica
            .objects
            .lent(&recovered, Role::Single)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [SINGLE_0]
    );
    assert_eq!(
        replica
            .objects
            .lent(&recovered, Role::Prefill)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [PREFILL]
    );
    assert_eq!(
        replica
            .objects
            .lent(&recovered, Role::Decode)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [DECODE]
    );

    let _ = Members::take_cut_parts_calls();
    let _ = Members::take_staged_reach_misses();
    let second = replica
        .objects
        .ready_generation(Arc::clone(&stale_fleet), || {
            Some(replica.objects.registry().global_generation())
        })
        .expect("advances to already-cut current fleet");
    assert!(Arc::ptr_eq(&second, &current_fleet));
    assert!(!stale_fleet.is_cut());
    assert_eq!(
        Members::take_cut_parts_calls(),
        0,
        "advancing to an already-cut generation must run zero cut_parts"
    );
    assert_eq!(Members::take_staged_reach_misses(), 0);

    let _ = take_fixed_facts_calls();
    let _ = Members::take_cut_parts_calls();
    let _ = Members::take_staged_reach_misses();
    let same_gen = replica
        .objects
        .ready_generation(Arc::clone(&stale_fleet), || Some(Arc::clone(&stale_fleet)))
        .expect("same-generation fallback commits deferred cut");
    assert!(Arc::ptr_eq(&same_gen, &stale_fleet));
    assert_eq!(take_fixed_facts_calls(), 1);
    assert_eq!(Members::take_cut_parts_calls(), 1);
    assert_eq!(Members::take_staged_reach_misses(), 1);
    assert_eq!(replica.objects.unstated(), unstated_before + 1);
    assert_eq!(
        replica
            .objects
            .lent(&same_gen, Role::Single)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [SINGLE_0]
    );
    assert_eq!(
        replica
            .objects
            .lent(&same_gen, Role::Prefill)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [PREFILL]
    );
    assert_eq!(
        replica
            .objects
            .lent(&same_gen, Role::Decode)
            .workers
            .iter()
            .map(|w| w.url())
            .collect::<Vec<_>>(),
        [DECODE]
    );
}

#[cfg(feature = "controller")]
#[test]
fn same_count_reach_mismatch_retains_cut_parts_for_fallback() {
    use crate::store::GatewayId;

    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(PREFILL, Role::Prefill, false);
    let fleet = replica.objects.registry().global_generation();
    assert!(!fleet.is_cut(), "uncarried fleet starts uncut");

    let local_reach = Reach {
        wires: Default::default(),
        from: Reachability::Gateway(GatewayId(7)),
    };
    let any_reach = Reach {
        wires: Default::default(),
        from: Reachability::Any,
    };
    let _ = Members::take_cut_parts_calls();
    let _ = Members::take_staged_reach_misses();
    let StagedCut::Miss(Some(pending)) = fleet.try_cut_staged(
        |members| {
            let stated = members
                .iter()
                .map(|worker| {
                    let reach = if worker.url() == SINGLE_0 {
                        local_reach
                    } else {
                        any_reach
                    };
                    Some(Stated {
                        facts: FixedFacts::default(),
                        reach,
                    })
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            (stated, 0)
        },
        |_| panic!("reach mismatch must not commit"),
    ) else {
        panic!("same-count reach mismatch must return pending fallback");
    };
    assert!(!fleet.is_cut());
    assert_eq!(Members::take_cut_parts_calls(), 1);

    let mut committed = None;
    fleet.commit_fallback_cut(pending, |missed| committed = Some(missed));
    assert_eq!(committed, Some(0));
    assert_eq!(
        Members::take_cut_parts_calls(),
        0,
        "committing retained CutParts must not rebuild cut_parts"
    );
    assert_eq!(Members::take_staged_reach_misses(), 1);
    assert!(fleet.is_cut());
    assert!(!fleet.is_staged_cut());
    assert!(!fleet.again().is_staged_cut());
    let no_lookup = |_: &[Arc<dyn Worker>]| panic!("already cut");
    assert_eq!(
        fleet.reach(Role::Single, no_lookup).workers(),
        &[local_reach]
    );
    assert_eq!(
        fleet.reach(Role::Prefill, no_lookup).workers(),
        &[any_reach]
    );
}

#[cfg(all(feature = "controller", debug_assertions))]
#[test]
#[should_panic(expected = "PendingCut must match the generation that built it")]
fn commit_fallback_cut_rejects_pending_cut_from_other_generation() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    let gen_a = replica.objects.registry().global_generation();
    replica.write(SINGLE_1, Role::Single, false);
    let gen_b = replica.objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&gen_a, &gen_b));

    let StagedCut::Miss(Some(pending)) = gen_a.try_cut_staged(
        |members| (vec![None; members.len()].into_boxed_slice(), 1),
        |_| panic!("mismatch must not commit"),
    ) else {
        panic!("expected PendingCut from gen_a");
    };
    gen_b.commit_fallback_cut(pending, |_| {});
}

mod encode;
mod gateway_pairing;
mod pairs;
