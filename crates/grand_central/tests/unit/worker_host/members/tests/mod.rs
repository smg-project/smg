//! A generation keeps the facts from its first successful list build, with one cell per role.
#![cfg(feature = "in-process")]

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    sync::Barrier,
    thread,
    time::Instant,
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{registry::WorkerRegistry, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        Constraints, InProcess, LendsLists, LentList, Request, RequestFacts, RequestMaker,
        WorkerId, WorkerLists,
    },
    store::{MemoryStore, Registrant, WorkerFacts},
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

/// For single workers, the row's vision bit must reach the engine's records in registry order.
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
    // A worker must be ready for this decision.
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

/// With the same members, another writer's generation needs no intervening holder write.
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

/// Omitting workers without rows ensures every worker in the lent list has a row id.
#[test]
fn a_member_with_no_row_is_left_out_and_counted() {
    let replica = Replica::new();
    replica.register_stray();
    let row = replica.write(SINGLE_0, Role::Single, true);
    let generation = replica.generation();
    assert_eq!(generation.members().len(), 2);
    assert_eq!(replica.lent(&generation, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.objects.unstated(), 1);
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
    assert_eq!(replica.lent(&before, Role::Single), [(SINGLE_1, true)]);
    assert_eq!(replica.objects.unstated(), 1);
    let rest = replica.generation();
    assert_eq!(replica.lent(&rest, Role::Single), [(SINGLE_1, true)]);
    assert_eq!(replica.objects.unstated(), 1);
}

/// A first read after replacement must never pair the old object with its successor's facts.
#[test]
fn a_generation_first_asked_once_its_worker_was_replaced_is_lent_without_it() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    let before = replica.generation();
    replica.write(SINGLE_0, Role::Single, true);
    assert_eq!(before.members().len(), 1);
    assert!(replica.lent(&before, Role::Single).is_empty());
    assert_eq!(replica.objects.unstated(), 1);
    let after = replica.generation();
    assert_eq!(replica.lent(&after, Role::Single), [(SINGLE_0, true)]);
    assert_eq!(replica.objects.unstated(), 1);
}

#[test]
fn asks_that_meet_at_a_generations_first_ask_cut_its_lists_once() {
    let replica = Replica::new();
    replica.register_stray();
    replica.write(SINGLE_0, Role::Single, true);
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

/// The builder needs one answer per member. A mismatch must leave the generation free to retry.
#[test]
fn facts_of_another_count_than_the_members_are_refused() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, true);
    let generation = replica.generation();
    let short = catch_unwind(AssertUnwindSafe(|| {
        let _ = generation.lent(Role::Single, |_| Box::default());
    }));
    assert!(short.is_err(), "no answer for the one member");
    assert_eq!(replica.lent(&generation, Role::Single), [(SINGLE_0, true)]);
}

/// The registry drops a model's generation when its last worker leaves.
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

/// A controller fills only unset runtimes with the number it publishes for the runtime and wire.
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
    // Without wire numbering, even a follower lends the row's runtime and ignores the wire number.
    assert_eq!(lent_by(holder(), 0), [0, 0, 7], "in a host's own process");
    assert_eq!(lent_by(holder(), over_grpc), [0, 0, 7], "a following host");
}

/// On first use the ring spans all roles, excluding workers without rows. The holder reuses
/// the model's last ring if it still has it.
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

    // Walks by id and address must visit the same workers in the same order.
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

#[test]
fn cut_builds_pool_summary_once_and_reuses_it_across_republish() {
    let replica = Replica::new();
    replica.write(SINGLE_0, Role::Single, false);
    replica.write(SINGLE_1, Role::Single, false);
    let first = replica.generation();
    let first_lent = replica.objects.lent(&first, Role::Single);
    let first_summary = first_lent
        .summary()
        .expect("single list carries pre-built summary");
    assert_eq!(first_summary.len(), 2);

    replica.objects.registry().publish_again();
    let again = replica.generation();
    let again_lent = replica.objects.lent(&again, Role::Single);
    let again_summary = again_lent
        .summary()
        .expect("republished generation reuses summary");
    assert!(Arc::ptr_eq(first_summary, again_summary));
    for worker in first_lent.workers.iter() {
        let rt = worker.runtime_state().expect("basic worker runtime");
        assert_eq!(rt.live_routing_summary_count(), 1);
    }
}

mod encode;
mod gateway_pairing;
mod pairs;
