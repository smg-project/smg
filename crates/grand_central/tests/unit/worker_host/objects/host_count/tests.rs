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

/// A holder with the store it writes, under the term its leases state.
/// The store asks the holder for a row's count, as a host that files
/// leases over a holder has it ask.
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

    /// Have the holder lay each row written around it, by its pass over
    /// a cut's rows.
    fn lay_standing(&self) {
        lay_standing(&self.objects, &self.store);
    }

    /// Write the first life of the row at `url` through the holder: the
    /// row's id.
    fn write(&self, url: &str) -> WorkerId {
        self.life(url, 1)
    }

    /// Write the life `incarnation` of the row at `url` through the
    /// holder: the row's id.
    fn life(&self, url: &str, incarnation: u64) -> WorkerId {
        let facts = Self::facts(url, incarnation);
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    /// Write the life `incarnation` of the row at `url` around the
    /// holder, which has not read it yet: the row's id.
    fn row(&self, url: &str, incarnation: u64) -> WorkerId {
        self.store.upsert(Self::facts(url, incarnation)).id()
    }

    /// The facts of the life `incarnation` of the row at `url`.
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

    /// The object the registry holds under `url`.
    fn at(&self, url: &str) -> Arc<dyn Worker> {
        self.objects.registry().get_by_url(url).expect("an object")
    }

    /// File a single's lease under `id` that books `target`.
    fn file(&self, id: u64, target: WorkerId) {
        self.file_of(id, target, Session::NONE);
    }

    /// File a single's lease of `session` under `id` that books
    /// `target`.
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

    /// End the lease under `id`.
    fn end(&self, id: u64) {
        let outcome = Outcome::reported(200, TransportClass::Ok);
        assert!(self.store.completed(GATEWAY, LeaseId(id), &outcome));
    }

    /// Move the facts of the row at `url` through the holder: one label
    /// more.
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

    /// Run `inside` between the two writes of a lay: the row at `url` is
    /// laid again in the place of its object `before`, by a relabel. The
    /// lay has ended when this returns.
    fn inside_a_lay<T>(
        &self,
        url: &str,
        before: &Arc<dyn Worker>,
        inside: impl FnOnce() -> T,
    ) -> T {
        let row = self.objects.read_row_under(url).expect("a row");
        let id = self.objects.object(row.id).expect("the object's id");
        // The lay's first write: the entry names the new object.
        let written = || self.objects.standing_of(&id, before).is_none();
        self.between_two_writes((&id, before), || self.relabel(url), written, inside)
    }

    /// Run `inside` between the two writes of the lay that `lay` makes in
    /// the place of `before`, the object the registry holds under `id`.
    /// The registry's write of a lay waits on that object's mutation lock,
    /// so a thread of the case holds the lock through the registry's own
    /// call and the lay stands between its two writes. `written` says that
    /// the first of them was made. The lay has ended when this returns.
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

/// A lease on file counts on its worker's object from its filing to
/// its end, and on no other object.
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

/// The two sessions of the keyed cases.
const ONE: Session = Session::from_raw(0x1f);
const TWO: Session = Session::from_raw(u64::MAX);

/// What `object` counts of the two sessions' requests, each under its
/// number as text, and how many keys it counts requests of.
fn keyed(object: &Arc<dyn Worker>) -> (usize, usize, usize) {
    let (mut one, mut two) = ([0; Session::TEXT_LEN], [0; Session::TEXT_LEN]);
    (
        object.routing_key_inflight(ONE.text(&mut one)),
        object.routing_key_inflight(TWO.text(&mut two)),
        object.routing_key_load(),
    )
}

/// A lease that names a session counts on its worker's object under
/// the session's number as text, from its filing to its end: the count
/// a capped sessions rule reads there. A lease with no session counts
/// under no key.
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

/// An object laid in another's place reads the sessions of the leases
/// booked on the one before it: it takes that object's running state,
/// the sessions' counts with it, and their ends are taken off both.
#[test]
fn an_object_laid_in_anothers_place_reads_the_sessions_that_stand() {
    let replica = Replica::new();
    let a = replica.write(A);
    replica.file_of(1, a, ONE);
    replica.file_of(2, a, ONE);
    replica.file_of(3, a, TWO);
    let before = replica.at(A);
    assert_eq!(keyed(&before), (2, 1, 2), "the leases that stand");

    // The row's facts move: the holder builds another object for it.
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

/// A row that leaves keeps the sessions of the leases that book it on
/// its object: each leaves at its lease's end, on the count it booked.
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

/// What moves a lease's count onto its worker's object and what reads
/// a record's count write one text. A lease of a request's session is
/// read under the name the request's facts make for a count that
/// stands under the session's number, with the key in either form. The
/// key's own text names no count of a lease.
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

/// A lease filed between a row's write and its object's lay books no
/// count: the holder keeps none for the row yet. The object laid behind
/// it counts the leases booked from then on, and the first lease's end
/// frees nothing on it.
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

/// An object laid in another's place under its id reads the leases
/// booked on the one before it: it takes that object's running state.
/// Their ends are taken off both, and a lease filed behind the lay books
/// the new object's count.
#[test]
fn an_object_laid_in_anothers_place_reads_the_leases_that_stand() {
    let replica = Replica::new();
    let a = replica.write(A);
    let before = replica.at(A);
    replica.file(1, a);
    replica.file(2, a);
    assert_eq!(before.load(), 2);

    // The row's facts move: the holder builds another object for it.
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

/// A row that leaves keeps the leases that book it on its object: each
/// ends on the count it booked. The registry and the holder keep the
/// object no longer, and the last lease's end lets it go.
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

/// A worker's new life reads the leases of the life before it. Its object
/// is laid in the place of that life's and takes its running state, so
/// the two step one number: an end of the life before it is taken off
/// that number, and a lease of the new life books it. The old row's
/// entry leaves with the replacement, so one row answers the number.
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

/// A lease filed ahead of an object that takes a standing one's place
/// books the standing object's count, and reads on the new object: the
/// registry's write hands it the standing one's running state.
#[test]
fn a_lease_filed_ahead_of_an_object_laid_in_anothers_place_reads_on_it() {
    let leader = Replica::new();
    let a = leader.write(A);
    let follower = Replica::new();
    let cut = || leader.objects.checkpoint(&leader.store);
    assert!(follower.objects.restore_from(&follower.store, cut()));
    let before = follower.at(A);

    // The leader's row moves and the follower's store takes its rows
    // again: the row stands at a new place, with another object to lay.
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

/// A lease booked while an object is laid in another's place loses no
/// step. Between the entry's write and the registry's, the standing
/// object's count answers. The new object states the lease once the
/// registry's write handed it the standing one's running state.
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

/// A lease booked while a row's object takes the place of one another
/// writer left under its URL loses no step. The holder holds no entry for
/// that object, so the registry names it: between the entry's write and
/// the registry's, its count answers. The row's object states the lease
/// once the registry's write handed it that object's running state.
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

/// What the holder answers the store for a row ([`Objects::count_of`]),
/// three ways. For a row laid: the count of its object. Between the two
/// writes of a lay in that object's place: the standing object's count
/// still, and the new object's own behind the lay, on the running state
/// it took. For a row the holder holds no object for: none.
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

    // A row written around the holder: no object is laid for it.
    let around = replica.row(B, 1);
    assert!(replica.objects.count_of(around).is_none(), "no object laid");
    for count in [laid, inside, behind] {
        count.freed();
    }
    assert_eq!((after.load(), before.load()), (0, 0));
}

/// A cut read again leaves a standing object its count. The leases on
/// file at the read leave on the count they booked, and a lease filed
/// behind it counts on the same object.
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

    // The same rows again: the object stands, and the lease on file
    // leaves it.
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

/// The engine over worker lists reads the count the leases on file
/// moved: its next decision goes to the worker fewer leases book.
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

    /// A single request with the list its host hands for it.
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

    // A profile that takes the worker with the fewest requests in flight.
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
