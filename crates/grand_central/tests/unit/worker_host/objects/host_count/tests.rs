use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::builder::BasicWorkerBuilder,
    registry::{WorkerId as ObjectId, WorkerRegistry},
};

use super::*;
use crate::{
    engine::view::{Identity, RequestFacts, SessionCountedUnder},
    store::{
        GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord, Registrant, WorkerFacts,
        WorkerPatch,
    },
    tracking::lease::{Lease, LeaseId, Outcome, TransportClass},
    worker_host::{objects::tests::lay_standing, Members},
};

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
const GATEWAY: GatewayId = GatewayId(1);

struct Replica {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
}

impl Replica {
    fn new() -> Self {
        let store = Arc::new(MemoryStore::new());
        store.set_term(1);
        let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
        let counts = Arc::clone(&objects);
        assert!(store.counted_by(move |row| counts.count_of(row)));
        Self { store, objects }
    }

    fn lay_standing(&self) {
        lay_standing(&self.objects, &self.store);
    }

    fn write(&self, url: &str) -> WorkerId {
        self.life(url, 1)
    }

    fn life(&self, url: &str, incarnation: u64) -> WorkerId {
        let facts = Self::facts(url, incarnation);
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    fn row(&self, url: &str, incarnation: u64) -> WorkerId {
        self.store.upsert(Self::facts(url, incarnation)).id()
    }

    fn facts(url: &str, incarnation: u64) -> WorkerFacts {
        WorkerFacts {
            key: url.to_string(),
            engine: url.to_string(),
            incarnation,
            models: vec!["m".to_string()],
            dp_size: 1,
            ..WorkerFacts::default()
        }
    }

    fn at(&self, url: &str) -> Arc<dyn Worker> {
        self.objects.registry().get_by_url(url).expect("an object")
    }

    fn file(&self, id: u64, target: WorkerId) {
        self.file_of(id, target, Session::NONE);
    }

    fn file_of(&self, id: u64, target: WorkerId, session: Session) {
        let now = Instant::now();
        let record = LeaseRecord {
            lease: Lease {
                id: LeaseId(id),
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
            dispatch_deadline: now + Duration::from_secs(1),
            state: LeaseState::ISSUED,
        };
        assert_eq!(self.store.issue(record), Ok(()));
    }

    fn end(&self, id: u64) {
        let outcome = Outcome::reported(200, TransportClass::Ok);
        assert!(self.store.completed(GATEWAY, LeaseId(id), &outcome));
    }

    fn relabel(&self, url: &str) {
        let row = self.objects.read_row_under(url).expect("a row");
        let labels = [("tier".to_string(), "gold".to_string())];
        let patch = WorkerPatch {
            labels: Some(labels.into_iter().collect()),
            ..WorkerPatch::default()
        };
        let (store, objects) = (&self.store, &self.objects);
        assert!(objects.patch(store, row.id, patch, row.revision).is_some());
    }

    fn inside_a_lay<T>(
        &self,
        url: &str,
        before: &Arc<dyn Worker>,
        inside: impl FnOnce() -> T,
    ) -> T {
        let row = self.objects.read_row_under(url).expect("a row");
        let id = self.objects.object(row.id).expect("the object's id");
        let written = || self.objects.standing_of(&id, before).is_none();
        self.between_two_writes((&id, before), || self.relabel(url), written, inside)
    }

    /// The registry's write of a lay waits on that object's mutation lock, so a thread of the case
    /// holds the lock through the registry's own call and the lay stands between its two writes.
    fn between_two_writes<T>(
        &self,
        (id, before): (&ObjectId, &Arc<dyn Worker>),
        lay: impl FnOnce() + Send,
        written: impl Fn() -> bool,
        inside: impl FnOnce() -> T,
    ) -> T {
        let revision = before.revision();
        let (holds, held) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        thread::scope(|scope| {
            // Dropped where the case fails inside: the lock's holder goes on.
            let release = release;
            let registry = self.objects.registry();
            scope.spawn(move || {
                registry.apply_if_revision(id, revision, |_| {
                    holds.send(()).expect("the case waits");
                    (released.recv().is_ok(), None)
                })
            });
            held.recv().expect("the lock is held");
            scope.spawn(lay);
            let deadline = Instant::now() + Duration::from_secs(30);
            while !written() {
                assert!(Instant::now() < deadline, "the lay wrote no entry");
                thread::yield_now();
            }
            let answer = inside();
            release.send(()).expect("the lock's holder waits");
            answer
        })
    }
}

#[test]
fn a_lease_on_file_counts_on_its_workers_object() {
    let replica = Replica::new();
    let (a, b) = (replica.write(A), replica.write(B));
    let loads = || (replica.at(A).load(), replica.at(B).load());
    assert_eq!(loads(), (0, 0));
    replica.file(1, a);
    replica.file(2, a);
    replica.file(3, b);
    assert_eq!(loads(), (2, 1));
    replica.end(1);
    assert_eq!(loads(), (1, 1));
    replica.end(2);
    replica.end(3);
    assert_eq!(loads(), (0, 0));
}

const ONE: Session = Session::from_raw(0x1f);
const TWO: Session = Session::from_raw(u64::MAX);

fn keyed(object: &Arc<dyn Worker>) -> (usize, usize, usize) {
    let (mut one, mut two) = ([0; Session::TEXT_LEN], [0; Session::TEXT_LEN]);
    (
        object.routing_key_inflight(ONE.text(&mut one)),
        object.routing_key_inflight(TWO.text(&mut two)),
        object.routing_key_load(),
    )
}

#[test]
fn a_keyed_lease_counts_on_its_workers_object_under_its_sessions_text() {
    let replica = Replica::new();
    let (a, b) = (replica.write(A), replica.write(B));
    let (at_a, at_b) = (replica.at(A), replica.at(B));
    replica.file_of(1, a, ONE);
    replica.file_of(2, a, ONE);
    replica.file_of(3, a, TWO);
    replica.file_of(4, b, ONE);
    replica.file(5, a);
    assert_eq!((keyed(&at_a), keyed(&at_b)), ((2, 1, 2), (1, 0, 1)));
    assert_eq!((at_a.load(), at_b.load()), (4, 1));
    replica.end(1);
    replica.end(3);
    assert_eq!(
        keyed(&at_a),
        (1, 0, 1),
        "a key leaves with its last request"
    );
    for id in [2, 4, 5] {
        replica.end(id);
    }
    assert_eq!((keyed(&at_a), keyed(&at_b)), ((0, 0, 0), (0, 0, 0)));
}

#[test]
fn an_object_laid_in_anothers_place_reads_the_sessions_that_stand() {
    let replica = Replica::new();
    let a = replica.write(A);
    replica.file_of(1, a, ONE);
    replica.file_of(2, a, ONE);
    replica.file_of(3, a, TWO);
    let before = replica.at(A);
    assert_eq!(keyed(&before), (2, 1, 2), "the leases that stand");

    replica.relabel(A);
    let after = replica.at(A);
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!(keyed(&after), (2, 1, 2), "the sessions that stand");
    replica.end(1);
    replica.end(3);
    assert_eq!(keyed(&after), (1, 0, 1));
    replica.end(2);
    assert_eq!((keyed(&after), keyed(&before)), ((0, 0, 0), (0, 0, 0)));
}

#[test]
fn a_row_that_leaves_keeps_its_sessions_on_its_object_until_they_end() {
    let replica = Replica::new();
    let a = replica.write(A);
    let object = replica.at(A);
    replica.file_of(1, a, ONE);
    replica.file_of(2, a, TWO);
    assert_eq!(keyed(&object), (1, 1, 2));
    let row = replica.objects.read_row_under(A).expect("a row");
    assert!(replica.store.remove_handed(row).is_some());
    assert_eq!(keyed(&object), (1, 1, 2), "the store's write steps none");
    replica.end(1);
    assert_eq!(keyed(&object), (0, 1, 1));
    replica.end(2);
    assert_eq!(keyed(&object), (0, 0, 0));
}

#[test]
fn a_leases_session_is_read_under_the_name_its_requests_facts_make() {
    let replica = Replica::new();
    let a = replica.write(A);
    let object = replica.at(A);
    let plain = RequestFacts {
        model: "model-a",
        session_key: Identity::plain("conversation-7"),
        ..RequestFacts::default()
    };
    let hashed = RequestFacts {
        session_key: Identity::hashed(plain.session_key.hash),
        ..plain
    };
    replica.file_of(1, a, plain.session());
    for facts in [plain, hashed] {
        let mut name = [0; Session::TEXT_LEN];
        let name = SessionCountedUnder::SessionNumber.name(&facts, &mut name);
        let read = name.map(|name| object.routing_key_inflight(name));
        assert_eq!(read, Some(1));
    }
    assert_eq!(object.routing_key_inflight("conversation-7"), 0);
    replica.end(1);
    assert_eq!(object.routing_key_load(), 0);
}

#[test]
fn a_lease_filed_ahead_of_its_workers_object_books_no_count() {
    let replica = Replica::new();
    let a = replica.row(A, 1);
    replica.file(1, a);
    replica.lay_standing();
    let object = replica.at(A);
    assert_eq!(object.load(), 0, "no lease that stood ahead of it");
    replica.file(2, a);
    assert_eq!(object.load(), 1);
    replica.end(1);
    assert_eq!(object.load(), 1, "an end of a lease that booked none");
    replica.end(2);
    assert_eq!(object.load(), 0);
}

#[test]
fn an_object_laid_in_anothers_place_reads_the_leases_that_stand() {
    let replica = Replica::new();
    let a = replica.write(A);
    let before = replica.at(A);
    replica.file(1, a);
    replica.file(2, a);
    assert_eq!(before.load(), 2);

    replica.relabel(A);
    let after = replica.at(A);
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!(after.load(), 2, "the leases that stand");

    replica.end(1);
    assert_eq!(after.load(), 1);
    replica.file(3, a);
    assert_eq!(after.load(), 2);
    replica.end(2);
    replica.end(3);
    assert_eq!((after.load(), before.load()), (0, 0));
}

#[test]
fn a_row_that_leaves_keeps_its_leases_on_its_object_until_they_end() {
    let replica = Replica::new();
    let a = replica.write(A);
    let object = replica.at(A);
    replica.file(1, a);
    replica.file(2, a);
    assert_eq!(object.load(), 2);
    let row = replica.objects.read_row_under(A).expect("a row");
    let (store, objects) = (&replica.store, &replica.objects);
    assert!(objects.remove(store, row.id, row.revision).is_some());
    assert_eq!(object.load(), 2, "the row's leaving steps none");
    assert!(replica.objects.registry().get_by_url(A).is_none());
    assert!(replica.objects.count_of(a).is_none(), "no count to book");

    replica.end(1);
    assert_eq!(object.load(), 1);
    replica.end(2);
    assert_eq!(object.load(), 0);
    assert_eq!(Arc::strong_count(&object), 1, "the last end lets it go");
}

#[test]
fn a_workers_new_life_reads_the_leases_of_the_life_before_it() {
    let replica = Replica::new();
    let old = replica.write(A);
    replica.file(1, old);
    replica.file(2, old);
    let before = replica.at(A);
    assert_eq!(before.load(), 2);

    let new = replica.life(A, 2);
    assert_ne!(old, new);
    let object = replica.at(A);
    assert!(!Arc::ptr_eq(&before, &object), "another object");
    assert_eq!(object.load(), 2, "the leases of the life before it");
    let answers = [old, new].map(|row| replica.objects.count_of(row).is_some());
    assert_eq!(answers, [false, true], "the old row's entry left");
    replica.file(3, new);
    assert_eq!((object.load(), before.load()), (3, 3));
    replica.end(1);
    assert_eq!(
        (object.load(), before.load()),
        (2, 2),
        "an end of the life before it"
    );
    replica.end(3);
    replica.end(2);
    assert_eq!((object.load(), before.load()), (0, 0));
}

#[test]
fn a_lease_filed_ahead_of_an_object_laid_in_anothers_place_reads_on_it() {
    let leader = Replica::new();
    let a = leader.write(A);
    let follower = Replica::new();
    let cut = || leader.objects.checkpoint(&leader.store);
    assert!(follower.objects.restore_from(&follower.store, cut()));
    let before = follower.at(A);

    leader.relabel(A);
    assert!(follower.store.restore_from(cut()));
    follower.store.set_term(1);
    follower.file(1, a);
    follower.lay_standing();
    let after = follower.at(A);
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!(after.load(), 1, "the lease filed ahead of it");
    follower.end(1);
    assert_eq!((after.load(), before.load()), (0, 0));
}

#[test]
fn a_lease_booked_between_the_two_writes_of_a_lay_reads_on_the_new_object() {
    let replica = Replica::new();
    let a = replica.write(A);
    let before = replica.at(A);
    replica.inside_a_lay(A, &before, || {
        replica.file(1, a);
        assert_eq!(before.load(), 1, "the standing object's count answers");
    });
    let after = replica.at(A);
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!(after.load(), 1, "the lease booked between the two writes");
    replica.file(2, a);
    assert_eq!(after.load(), 2);
    replica.end(1);
    replica.end(2);
    assert_eq!((after.load(), before.load()), (0, 0));
}

#[test]
fn a_lease_booked_while_a_row_takes_another_writers_objects_place_loses_no_step() {
    let replica = Replica::new();
    let registry = replica.objects.registry();
    let left: Arc<dyn Worker> = Arc::new(<BasicWorkerBuilder>::new(A).build());
    let id = registry.register(Arc::clone(&left)).expect("a free URL");
    let row = || replica.objects.row_under(A).expect("the row").id;
    let write = || {
        replica.write(A);
    };
    let written = || replica.objects.standing(&id).is_some();
    replica.between_two_writes((&id, &left), write, written, || {
        replica.file(1, row());
        assert_eq!(left.load(), 1, "the count of the object that stands");
    });
    let after = replica.at(A);
    assert!(!Arc::ptr_eq(&left, &after), "the row's object");
    assert_eq!(after.load(), 1, "the lease booked between the two writes");
    replica.file(2, row());
    assert_eq!(after.load(), 2);
    replica.end(1);
    replica.end(2);
    assert_eq!((after.load(), left.load()), (0, 0));
}

#[test]
fn the_holder_answers_a_row_laid_a_row_inside_a_lay_and_none_for_a_row_not_held() {
    let replica = Replica::new();
    let a = replica.write(A);
    let before = replica.at(A);
    let laid = replica.objects.count_of(a).expect("the row's count");
    laid.booked();
    assert_eq!(before.load(), 1, "the object laid for the row");

    let inside = replica.inside_a_lay(A, &before, || {
        let inside = replica.objects.count_of(a).expect("the row's count");
        inside.booked();
        assert_eq!(before.load(), 2, "the standing object's count");
        inside
    });
    let after = replica.at(A);
    assert!(!Arc::ptr_eq(&before, &after), "another object");
    assert_eq!(after.load(), 2, "both steps on the object that stands");
    let behind = replica.objects.count_of(a).expect("the row's count");
    behind.booked();
    assert_eq!((after.load(), before.load()), (3, 3), "one running state");

    let around = replica.row(B, 1);
    assert!(replica.objects.count_of(around).is_none(), "no object laid");
    for count in [laid, inside, behind] {
        count.freed();
    }
    assert_eq!((after.load(), before.load()), (0, 0));
}

#[test]
fn a_cut_read_again_leaves_a_standing_object_its_count() {
    let leader = Replica::new();
    let a = leader.write(A);
    let follower = Replica::new();
    let cut = || leader.objects.checkpoint(&leader.store);
    assert!(follower.objects.restore_from(&follower.store, cut()));
    let object = follower.at(A);
    let held = Arc::strong_count(&object);
    follower.store.set_term(1);
    follower.file(1, a);
    assert_eq!(object.load(), 1);

    assert!(follower.objects.restore_from(&follower.store, cut()));
    assert!(Arc::ptr_eq(&object, &follower.at(A)), "the object stands");
    assert_eq!(object.load(), 0, "the restore ends the lease on its count");
    assert_eq!(Arc::strong_count(&object), held, "no handle more");
    follower.store.set_term(1);
    follower.file(2, a);
    assert_eq!(object.load(), 1, "a lease filed behind the read");
    follower.end(2);
    assert_eq!(object.load(), 0);
}

#[cfg(feature = "in-process")]
#[test]
fn the_engine_over_worker_lists_reads_the_count_at_its_next_decision() {
    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::{
            Constraints, Decided, InProcess, LendsLists, LentList, Request, RequestFacts,
            RequestMaker, Role, WorkerLists,
        },
    };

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

    let replica = Replica::new();
    let rows = [replica.write(A), replica.write(B)];
    for url in [A, B] {
        let row = replica.objects.read_row_under(url).expect("a row");
        replica
            .objects
            .connect_row(&replica.store, row.id, row.revision);
    }
    let registry = replica.objects.registry();
    let generation = registry.model_generation("m").expect("a generation");
    let list = replica.objects.lent(&generation, Role::Single);
    let stated = list.facts.expect("the holder lends facts");
    let ids: Vec<WorkerId> = stated.iter().filter_map(|fact| fact.id).collect();
    assert_eq!(ids, rows, "the list is the two rows' workers");

    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let fewest = r#"{"score":["least-requests"],"pick":"best"}"#;
    let profile = serde_json::from_str(fewest).expect("a profile");
    document.profiles.insert("round_robin".to_string(), profile);
    let engine = InProcess::new(AppliedSpec::validate(&document).expect("it validates"));
    let request = Request {
        id: b"request",
        facts: RequestFacts {
            model: "m",
            seed: 7,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let asks = Asks(request, list);
    let taken = || match engine.decide_at(&asks, Instant::now).expect("an answer") {
        Decided::Alone(pick) => ids[pick.place as usize],
        Decided::Whole(decided, _) => {
            let pick = decided.decision.pick().expect("a pick");
            pick.targets.first().expect("a target").id
        }
    };

    let [a, b] = rows;
    replica.file(1, a);
    assert_eq!(taken(), b, "a lease books the first worker");
    replica.file(2, b);
    replica.file(3, b);
    assert_eq!(taken(), a, "two leases book the second");
    replica.end(1);
    replica.end(2);
    assert_eq!(taken(), a, "one lease books the second yet");
}

fn assert_row_table_parity(objects: &Objects<Members>) {
    let held = objects.held.read();
    let table = objects.published.load();
    assert!(held.objects.shares_root(&table));
    assert_eq!(table.len(), held.objects.len());
    assert_eq!(table.len(), held.rows.len());
    assert_eq!(table.len(), held.by_object.len());
    assert_eq!(table.is_empty(), held.rows.is_empty());
    for (&row, (id, laid)) in table.iter() {
        let by_id = held.rows.get(id).expect("held.rows entry");
        assert!(Arc::ptr_eq(&laid.object, &by_id.object));
        assert!(Arc::ptr_eq(&laid.count, &by_id.count));
        assert!(Arc::ptr_eq(&laid.remainder, &by_id.remainder));
        assert_eq!(
            held.by_object.get(&super::super::place_of(&laid.object)),
            Some(&row)
        );
        assert!(objects.lists_rank(row, laid.remainder.dp_rank));
        assert!(!objects.lists_rank(row, laid.remainder.dp_rank.wrapping_add(1)));
        let found_object = objects.object_of(row).expect("object_of");
        assert!(Arc::ptr_eq(&found_object, &laid.object));
        let found_count = objects.count_of(row).expect("count_of");
        assert!(Arc::ptr_eq(&found_count, &laid.count));
    }
}

#[test]
fn row_table_matches_held_across_add_replace_drain_and_remove_transitions() {
    use smg_worker::worker::WorkerStatus as ObjectStatus;

    use crate::store::{Reachability, WorkerStatus};

    let replica = Replica::new();
    assert_row_table_parity(&replica.objects);
    assert!(replica.objects.count_of(WorkerId(999)).is_none());
    assert!(replica.objects.object_of(WorkerId(999)).is_none());
    assert!(!replica.objects.lists_rank(WorkerId(999), 0));

    let a_facts = WorkerFacts {
        dp_rank: 0,
        dp_size: 2,
        ..Replica::facts(A, 1)
    };
    let b_facts = WorkerFacts {
        engine: A.to_string(),
        dp_rank: 1,
        dp_size: 2,
        ..Replica::facts(B, 1)
    };
    let a = replica
        .objects
        .upsert(&replica.store, a_facts, Registrant::Control)
        .expect("add a")
        .id();
    let b = replica
        .objects
        .upsert(&replica.store, b_facts, Registrant::Control)
        .expect("add b")
        .id();
    assert_row_table_parity(&replica.objects);

    {
        let _write_guard = replica.objects.held.write();
        assert!(replica.objects.count_of(a).is_some());
        assert!(replica.objects.object_of(a).is_some());
        assert!(replica.objects.lists_rank(a, 0));
        assert!(!replica.objects.lists_rank(a, 1));
        assert!(replica.objects.count_of(b).is_some());
        assert!(replica.objects.object_of(b).is_some());
        assert!(replica.objects.lists_rank(b, 1));
        assert!(!replica.objects.lists_rank(b, 0));
    }

    let before_a = replica.at(A);
    replica.inside_a_lay(A, &before_a, || {
        assert_row_table_parity(&replica.objects);
        let mid_count = replica.objects.count_of(a).expect("mid-lay count");
        mid_count.booked();
        assert_eq!(before_a.load(), 1);
        mid_count.freed();
    });
    assert_row_table_parity(&replica.objects);
    let after_a = replica.at(A);
    assert!(!Arc::ptr_eq(&before_a, &after_a));
    assert!(Arc::ptr_eq(
        &replica.objects.object_of(a).expect("after relabel"),
        &after_a
    ));

    let row_a = replica.objects.read_row(a).expect("row a");
    replica
        .objects
        .connect_row(&replica.store, row_a.id, row_a.revision);
    assert!(replica
        .objects
        .drain_row(&replica.store, row_a.id, row_a.revision));
    assert_eq!(
        replica.objects.object_of(a).expect("drained a").status(),
        ObjectStatus::Draining
    );
    assert_row_table_parity(&replica.objects);

    let new_a = replica.life(A, 2);
    assert_ne!(new_a, a);
    assert!(replica.objects.count_of(a).is_none());
    assert!(replica.objects.object_of(a).is_none());
    assert!(!replica.objects.lists_rank(a, 0));
    assert_row_table_parity(&replica.objects);

    let moved_b = replica
        .objects
        .upsert(
            &replica.store,
            WorkerFacts {
                engine: A.to_string(),
                dp_rank: 2,
                dp_size: 3,
                ..Replica::facts(B, 1)
            },
            Registrant::Control,
        )
        .expect("update rank")
        .id();
    assert_eq!(moved_b, b);
    assert!(!replica.objects.lists_rank(b, 1));
    assert!(replica.objects.lists_rank(b, 2));
    assert_row_table_parity(&replica.objects);

    replica.objects.follow_as(GatewayId(9));
    let alone_facts = WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(10)),
        dp_rank: 3,
        dp_size: 4,
        ..Replica::facts("http://c:8000", 1)
    };
    let c = replica
        .objects
        .upsert(&replica.store, alone_facts, Registrant::Control)
        .expect("add alone")
        .id();
    assert!(replica.objects.lists_rank(c, 3));
    assert_row_table_parity(&replica.objects);
    let before_c = replica.objects.object_of(c).expect("alone object");
    let row_c = replica.objects.read_row(c).expect("row c");
    replica.store.status_told(
        c,
        WorkerStatus::Draining,
        row_c.revision,
        crate::store::LeadWord::FREE,
        None,
    );
    replica.objects.copy_status(&replica.store, c);
    let after_c = replica.objects.object_of(c).expect("rebuilt alone object");
    assert!(!Arc::ptr_eq(&before_c, &after_c));
    assert_eq!(after_c.status(), ObjectStatus::Draining);
    assert_row_table_parity(&replica.objects);

    for id in [new_a, b, c] {
        let row = replica.objects.read_row(id).expect("standing row");
        assert!(replica
            .objects
            .remove(&replica.store, row.id, row.revision)
            .is_some());
        assert!(replica.objects.count_of(id).is_none());
        assert!(replica.objects.object_of(id).is_none());
        assert!(!replica.objects.lists_rank(id, row.facts.dp_rank));
        assert_row_table_parity(&replica.objects);
    }
    assert!(replica.objects.published.load().is_empty());
}

#[test]
fn row_map_shares_unrelated_subtrees_and_collapses_deep_collisions() {
    use std::collections::HashMap;

    use super::super::row_map::{hash_key, RowMap};

    fn key_for_hash(mut z: u64) -> WorkerId {
        z ^= z >> 31;
        z = z.wrapping_mul(0x3196_42b2_d24d_8ec3);
        z ^= z >> 27;
        z ^= z >> 54;
        z = z.wrapping_mul(0x96de_1b17_3f11_9089);
        z ^= z >> 30;
        z ^= z >> 60;
        WorkerId(z)
    }

    let empty = RowMap::<u64>::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.get(&WorkerId(1)).is_none());
    assert!(empty.remove(WorkerId(1)).is_none());
    assert_eq!(empty.iter().count(), 0);

    let mut map = empty;
    let mut values = Vec::new();
    for i in 1..=512u64 {
        let v = Arc::new(i);
        let (next, old) = map.insert(WorkerId(i), Arc::clone(&v));
        assert!(old.is_none());
        map = next;
        values.push((WorkerId(i), v));
    }
    assert_eq!(map.len(), 512);
    assert!(!map.is_empty());
    let seen: HashMap<WorkerId, u64> = map.iter().map(|(&k, &v)| (k, v)).collect();
    assert_eq!(seen.len(), 512);
    for (k, v) in &values {
        assert_eq!(map.get(k), Some(v.as_ref()));
        assert_eq!(seen.get(k), Some(&**v));
    }

    let mutated_key = WorkerId(10_000);
    let mutated_nibble = hash_key(mutated_key) & 0xf;
    let (after_insert, old) = map.insert(mutated_key, Arc::new(10_000));
    assert!(old.is_none());
    assert_eq!(after_insert.len(), 513);
    let mut checked_unrelated = 0usize;
    for (k, v) in &values {
        if hash_key(*k) & 0xf != mutated_nibble {
            assert_eq!(Arc::strong_count(v), 2);
            checked_unrelated += 1;
        }
    }
    assert!(checked_unrelated > 400);

    let (after_replace, old) = after_insert.insert(mutated_key, Arc::new(20_000));
    assert_eq!(old.as_deref().copied(), Some(10_000));
    assert_eq!(after_replace.len(), 513);
    assert_eq!(after_replace.get(&mutated_key).copied(), Some(20_000));
    assert!(after_replace.remove(WorkerId(99_999)).is_none());

    let (after_remove, removed) = after_replace.remove(mutated_key).expect("remove hit");
    assert_eq!(*removed, 20_000);
    assert_eq!(after_remove.len(), 512);
    assert!(after_remove.get(&mutated_key).is_none());
    drop((after_insert, after_replace, after_remove));

    let base_hash = 0x0123_4567_89ab_cdef_u64;
    let k1 = key_for_hash(base_hash);
    let k2 = key_for_hash(base_hash ^ (1 << 60));
    let k3 = key_for_hash(base_hash ^ (1 << 56));
    let k4 = key_for_hash(base_hash ^ (1 << 4));
    assert_eq!(hash_key(k1), base_hash);
    assert_eq!(hash_key(k2), base_hash ^ (1 << 60));
    assert_eq!(hash_key(k3), base_hash ^ (1 << 56));
    assert_eq!(hash_key(k4), base_hash ^ (1 << 4));

    let (deep, _) = RowMap::<u64>::default().insert(k1, Arc::new(1));
    let (deep, _) = deep.insert(k2, Arc::new(2));
    let (deep, _) = deep.insert(k3, Arc::new(3));
    let (deep, _) = deep.insert(k4, Arc::new(4));
    assert_eq!(deep.len(), 4);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k2).copied(), Some(2));
    assert_eq!(deep.get(&k3).copied(), Some(3));
    assert_eq!(deep.get(&k4).copied(), Some(4));
    assert!(deep.remove(key_for_hash(base_hash ^ (2 << 60))).is_none());

    let (deep, removed) = deep.remove(k4).expect("remove sibling of branch");
    assert_eq!(*removed, 4);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k2).copied(), Some(2));
    assert_eq!(deep.get(&k3).copied(), Some(3));

    let (deep, removed) = deep.remove(k2).expect("remove deep leaf");
    assert_eq!(*removed, 2);
    assert_eq!(deep.get(&k1).copied(), Some(1));
    assert_eq!(deep.get(&k3).copied(), Some(3));

    let (deep, removed) = deep.remove(k3).expect("collapse to singleton");
    assert_eq!(*removed, 3);
    assert_eq!(deep.len(), 1);
    assert_eq!(deep.get(&k1).copied(), Some(1));

    let (deep, removed) = deep.remove(k1).expect("drain to empty");
    assert_eq!(*removed, 1);
    assert!(deep.is_empty());
    assert_eq!(deep.len(), 0);
}

#[test]
fn concurrent_hot_lookups_stay_consistent_during_membership_churn() {
    use std::sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Barrier,
    };

    struct Finish<'a>(&'a AtomicBool);

    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let replica = Replica::new();
    let urls: Vec<String> = (0..4).map(|i| format!("http://w{i}:8000")).collect();
    let live_ids: [AtomicU64; 4] = std::array::from_fn(|_| AtomicU64::new(0));
    let mut initial_ids = Vec::with_capacity(urls.len());
    for (rank, url) in urls.iter().enumerate() {
        let facts = WorkerFacts {
            dp_rank: rank as u16,
            dp_size: urls.len() as u16,
            ..Replica::facts(url, 1)
        };
        let id = replica
            .objects
            .upsert(&replica.store, facts, Registrant::Control)
            .expect("seed add")
            .id();
        live_ids[rank].store(id.0, Ordering::Release);
        initial_ids.push(id);
    }

    let start = Barrier::new(5);
    let done = AtomicBool::new(false);
    let ready_readers = AtomicUsize::new(0);
    let count_hits = AtomicUsize::new(0);
    let object_hits = AtomicUsize::new(0);
    let rank_hits = AtomicUsize::new(0);

    thread::scope(|scope| {
        for reader in 0..4usize {
            let objects = &replica.objects;
            let urls = &urls;
            let live_ids = &live_ids;
            let start = &start;
            let done = &done;
            let ready_readers = &ready_readers;
            let count_hits = &count_hits;
            let object_hits = &object_hits;
            let rank_hits = &rank_hits;
            scope.spawn(move || {
                let _finish = Finish(done);
                start.wait();
                let mut local_count = 0usize;
                let mut local_object = 0usize;
                let mut local_rank = 0usize;
                let mut signalled = false;
                let mut slot = reader % urls.len();
                while !done.load(Ordering::Acquire) {
                    let raw = live_ids[slot].load(Ordering::Acquire);
                    let row = WorkerId(raw);
                    if let Some(count) = objects.count_of(row) {
                        count.booked();
                        count.freed();
                        local_count += 1;
                    }
                    if let Some(worker) = objects.object_of(row) {
                        assert_eq!(worker.url(), urls[slot]);
                        local_object += 1;
                    }
                    if objects.lists_rank(row, slot as u16) {
                        local_rank += 1;
                    }
                    assert!(!objects.lists_rank(row, (slot + 1) as u16));
                    if !signalled && local_count > 0 && local_object > 0 && local_rank > 0 {
                        ready_readers.fetch_add(1, Ordering::Release);
                        signalled = true;
                    }
                    slot = (slot + 1) % urls.len();
                }
                count_hits.fetch_add(local_count, Ordering::Relaxed);
                object_hits.fetch_add(local_object, Ordering::Relaxed);
                rank_hits.fetch_add(local_rank, Ordering::Relaxed);
            });
        }

        let _finish = Finish(&done);
        start.wait();
        while ready_readers.load(Ordering::Acquire) < 4 && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let mut ids = initial_ids;
        for round in 0..25u64 {
            let inc = round * 2 + 2;
            for url in &urls {
                replica.relabel(url);
            }
            for &id in &ids[..2] {
                let row = replica.objects.read_row(id).expect("row to drain");
                replica
                    .objects
                    .connect_row(&replica.store, row.id, row.revision);
                assert!(replica
                    .objects
                    .drain_row(&replica.store, row.id, row.revision));
            }
            for (rank, url) in urls[..2].iter().enumerate() {
                let facts = WorkerFacts {
                    dp_rank: rank as u16,
                    dp_size: urls.len() as u16,
                    ..Replica::facts(url, inc)
                };
                let replaced = replica
                    .objects
                    .upsert(&replica.store, facts, Registrant::Control)
                    .expect("replace")
                    .id();
                ids[rank] = replaced;
                live_ids[rank].store(replaced.0, Ordering::Release);
            }
            for id in ids.drain(..) {
                let row = replica.objects.read_row(id).expect("row to remove");
                assert!(replica
                    .objects
                    .remove(&replica.store, row.id, row.revision)
                    .is_some());
            }
            if round + 1 < 25 {
                for (rank, url) in urls.iter().enumerate() {
                    let facts = WorkerFacts {
                        dp_rank: rank as u16,
                        dp_size: urls.len() as u16,
                        ..Replica::facts(url, inc + 1)
                    };
                    let id = replica
                        .objects
                        .upsert(&replica.store, facts, Registrant::Control)
                        .expect("add")
                        .id();
                    ids.push(id);
                    live_ids[rank].store(id.0, Ordering::Release);
                }
            }
        }
    });

    assert!(count_hits.load(Ordering::Relaxed) >= 4);
    assert!(object_hits.load(Ordering::Relaxed) >= 4);
    assert!(rank_hits.load(Ordering::Relaxed) >= 4);
    assert_row_table_parity(&replica.objects);
    assert!(replica.objects.published.load().is_empty());
}
