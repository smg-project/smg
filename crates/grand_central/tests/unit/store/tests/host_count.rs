//! The count a store's host keeps for a worker ([`HostCount`]): the store
//! asks its host for it where a lease books the worker, steps it at every
//! door of the leases, and ends a lease on the count the lease booked.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicI64, AtomicU32, Ordering::SeqCst},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    booking, chosen_pair, done, facts, followed, issue_pair, on, pair, ready, LeaseRecord, Session,
};
use crate::{
    engine::{
        decision::{Target, Targets},
        view::WorkerId,
    },
    store::{GatewayId, LeaseRefused, MemoryStore, PickRecord, WorkerFacts},
    tracking::{
        lease::{LeaseId, ReleaseReason, Side},
        HostCount,
    },
};

/// What a host counts for one worker, read from outside the store: the
/// leases it holds, the leases of each session among them, and how many
/// of the handles answered over it the store let go.
#[derive(Default)]
struct Kept {
    held: AtomicI64,
    dropped: AtomicU32,
    sessions: Mutex<BTreeMap<u64, i64>>,
}

impl Kept {
    fn held(&self) -> i64 {
        self.held.load(SeqCst)
    }

    fn dropped(&self) -> u32 {
        self.dropped.load(SeqCst)
    }

    /// The leases of `session` it holds.
    fn of(&self, session: Session) -> i64 {
        let sessions = self.sessions.lock();
        sessions.get(&session.get()).copied().unwrap_or(0)
    }
}

/// A handle of a host's count: it takes each step, refuses an end no
/// booking stands for, and says when the store lets it go.
struct Count(Arc<Kept>);

impl HostCount for Count {
    fn booked(&self) {
        self.0.held.fetch_add(1, SeqCst);
    }

    fn freed(&self) {
        let held = self.0.held.fetch_sub(1, SeqCst);
        assert!(held > 0, "an end with no booking under it");
    }

    fn session_booked(&self, session: Session) {
        assert!(!session.is_none(), "a step of no session");
        *self.0.sessions.lock().entry(session.get()).or_default() += 1;
    }

    fn session_freed(&self, session: Session) {
        let mut sessions = self.0.sessions.lock();
        let held = sessions.entry(session.get()).or_default();
        assert!(*held > 0, "a session's end with no booking under it");
        *held -= 1;
    }
}

impl Drop for Count {
    fn drop(&mut self) {
        self.0.dropped.fetch_add(1, SeqCst);
    }
}

/// A host of the cases: the count it keeps for each worker it counts, and
/// the workers the store asked it for, in the order asked. Its reader
/// answers a handle a call, over the count the host keeps for the worker
/// by then, and none for a worker it keeps no count of.
#[derive(Default)]
struct Host {
    kept: Mutex<HashMap<WorkerId, Arc<Kept>>>,
    asked: Mutex<Vec<WorkerId>>,
}

impl Host {
    /// A host that gave `store` its reader: the store's first.
    fn of(store: &MemoryStore) -> Arc<Self> {
        let host = Arc::new(Self::default());
        let reader = Arc::clone(&host);
        assert!(store.counted_by(move |id| reader.answer(id)));
        host
    }

    fn answer(&self, id: WorkerId) -> Option<Arc<dyn HostCount>> {
        self.asked.lock().push(id);
        let kept = Arc::clone(self.kept.lock().get(&id)?);
        Some(Arc::new(Count(kept)))
    }

    /// Keeps a count of its own for `id` from here on, in the place of
    /// any it kept: what that count holds.
    fn counts(&self, id: WorkerId) -> Arc<Kept> {
        let kept = Arc::new(Kept::default());
        self.kept.lock().insert(id, Arc::clone(&kept));
        kept
    }

    /// The workers the store asked for since the last call, taken.
    fn asked(&self) -> Vec<WorkerId> {
        std::mem::take(&mut *self.asked.lock())
    }
}

/// Takes the row `id` out of the store.
fn remove(store: &MemoryStore, id: WorkerId) {
    let revision = store.row(id).expect("the row").revision;
    store.remove(id, revision).expect("removed");
}

/// A store with a host that counts each of its ready workers of `keys`.
fn counted<const N: usize>(
    keys: [&str; N],
) -> (MemoryStore, Arc<Host>, [WorkerId; N], [Arc<Kept>; N]) {
    let store = MemoryStore::new();
    let host = Host::of(&store);
    let workers = keys.map(|key| ready(&store, key));
    let counts = workers.map(|id| host.counts(id));
    (store, host, workers, counts)
}

/// Three ready workers with a count kept for each, and the read of the
/// three counts.
fn fleet() -> (MemoryStore, [WorkerId; 3], impl Fn() -> [i64; 3]) {
    let (store, _, workers, counts) = counted(["http://a:1", "http://b:1", "http://c:1"]);
    let held = move || [0, 1, 2].map(|at: usize| counts[at].held());
    (store, workers, held)
}

/// Every door of the leases steps a host's count: a filing, a dispatch
/// that names another target, a completion, a pair's two sides, a
/// release, the dispatch deadline, a new leader's restore and a gone
/// gateway.
#[test]
fn every_door_of_the_leases_steps_a_hosts_count() {
    let (store, [a, b, c], held) = fleet();
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);

    // A single's lease, sent to its pick's second target, then ended.
    let mut targets = Targets::new();
    for id in [a, b] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let mut single = booking(gateway, 1, a, now);
    single.picked = PickRecord::of(&targets);
    assert_eq!(leases.issue(single), Ok(()));
    assert_eq!(held(), [1, 0, 0], "a filing");
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Single, 1), now));
    assert_eq!(held(), [0, 1, 0], "a dispatch on another target");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!(held(), [0, 0, 0], "a completion");

    // A pair: each side on its own worker, the decode sent to an alternate.
    issue_pair(leases, pair(2, a, &[b, c], now)).expect("the key is free");
    assert_eq!(held(), [1, 1, 0], "a pair's filing");
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Decode, 1), now));
    assert_eq!(held(), [1, 0, 1], "a decode's dispatch on an alternate");
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, LeaseId(2), None, gone));
    assert_eq!(held(), [0, 0, 0], "a release of every side");

    // A lease no dispatch names by its deadline.
    assert_eq!(leases.issue(booking(gateway, 3, c, now)), Ok(()));
    assert_eq!(held(), [0, 0, 1], "a second filing");
    assert_eq!(leases.expire(now + Duration::from_secs(9)).len(), 1);
    assert_eq!(held(), [0, 0, 0], "the dispatch deadline");

    // A new leader's file: what a gateway's pages list, then the gateway gone.
    let pages = [booking(gateway, 4, b, now), booking(gateway, 5, b, now)];
    assert_eq!(leases.restore(gateway, &pages), 2);
    assert_eq!(held(), [0, 2, 0], "a restore");
    assert_eq!(leases.drop_gateways(&[gateway]), [2]);
    assert_eq!(held(), [0, 0, 0], "a gone gateway");
}

/// A side asks the host once, where it books, and its end asks nothing:
/// a filing asks for its worker, a dispatch that moves it asks for the
/// worker it moves to, and a side filed chosen asks for none until the
/// dispatch that books it. The file lets a handle go where its side ends
/// or moves off it.
#[test]
fn a_booking_asks_the_host_once_and_an_end_asks_nothing() {
    let (store, host, [a, b, c], counts) = counted(["http://a:1", "http://b:1", "http://c:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    drop(host.asked());
    let dropped = || counts.each_ref().map(|kept| kept.dropped());

    let mut targets = Targets::new();
    for id in [a, b] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let mut single = booking(gateway, 1, a, now);
    single.picked = PickRecord::of(&targets);
    assert_eq!(leases.issue(single), Ok(()));
    assert_eq!(host.asked(), [a], "a filing");
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Single, 0), now));
    assert!(
        host.asked().is_empty(),
        "a dispatch on the lease's own target"
    );
    // A filing the file refuses asked ahead of the turn: its handle goes
    // unstepped.
    assert_eq!(leases.issue(single), Err(LeaseRefused::Duplicate));
    assert_eq!((host.asked(), dropped()), (vec![a], [1, 0, 0]), "a refusal");
    assert_eq!(counts[0].held(), 1, "the refused filing stepped nothing");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!((host.asked(), dropped()), (vec![], [2, 0, 0]), "an end");

    // A dispatch that moves the lease asks for the worker it moves to,
    // and lets the first one's handle go.
    let mut moved = booking(gateway, 2, a, now);
    moved.picked = PickRecord::of(&targets);
    assert_eq!(leases.issue(moved), Ok(()));
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Single, 1), now));
    assert_eq!((host.asked(), dropped()), (vec![a, b], [3, 0, 0]));
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Single)));
    assert_eq!((host.asked(), dropped()), (vec![], [3, 1, 0]));

    // A pair whose decode side is filed chosen asks for its prefill's
    // worker alone, and the dispatch that books the side asks for its.
    issue_pair(leases, chosen_pair(3, a, &[b, c], now)).expect("the key is free");
    assert_eq!(host.asked(), [a], "a chosen side asks for none");
    assert!(leases.dispatched(gateway, LeaseId(3), on(Side::Decode, 1), now));
    assert_eq!(host.asked(), [c], "the dispatch that books the side");
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, LeaseId(3), None, gone));
    assert_eq!((host.asked(), dropped()), (vec![], [4, 1, 1]));
    assert!(counts.iter().all(|kept| kept.held() == 0));
}

/// A lease filed where the host keeps no count of its worker books
/// nothing, and its end frees nothing: a count the host keeps later takes
/// the leases booked from then on, and none that stood before it.
#[test]
fn a_lease_filed_where_the_host_keeps_no_count_books_none_and_frees_none() {
    let store = MemoryStore::new();
    let host = Host::of(&store);
    let worker = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=2 {
        assert_eq!(leases.issue(booking(gateway, id, worker, now)), Ok(()));
    }
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));

    let kept = host.counts(worker);
    assert_eq!(kept.held(), 0, "the lease that stands is on no count");
    assert_eq!(leases.issue(booking(gateway, 3, worker, now)), Ok(()));
    assert_eq!(kept.held(), 1, "a lease booked behind it");
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Single)));
    assert_eq!(kept.held(), 1, "an end of a lease that booked none");
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Single)));
    assert_eq!((kept.held(), kept.dropped()), (0, 1));
}

/// A lease ends on the count it booked, whatever count its host keeps for
/// the worker by then: the count kept later holds the leases booked on
/// it alone, and each end steps its own.
#[test]
fn a_lease_ends_on_the_count_it_booked_whatever_the_host_keeps_by_then() {
    let (store, host, [worker], [first]) = counted(["http://a:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=2 {
        assert_eq!(leases.issue(booking(gateway, id, worker, now)), Ok(()));
    }
    assert_eq!(first.held(), 2);

    // Another count for the worker: its next object's.
    let second = host.counts(worker);
    assert_eq!((first.held(), second.held()), (2, 0), "no lease moves");
    assert_eq!(leases.issue(booking(gateway, 3, worker, now)), Ok(()));
    assert_eq!((first.held(), second.held()), (2, 1));
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!((first.held(), second.held()), (1, 1), "the count it booked");
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Single)));
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Single)));
    assert_eq!((first.held(), second.held()), (0, 0));
    assert_eq!((first.dropped(), second.dropped()), (2, 1));
}

/// The first reader a store is given stays, and the store says which it
/// kept. A store given none books nothing: its leases are filed, moved and
/// ended all the same, and a reader given behind them steps for none.
#[test]
fn the_first_reader_a_store_is_given_stays() {
    let store = MemoryStore::new();
    let worker = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    assert_eq!(leases.issue(booking(gateway, 1, worker, now)), Ok(()));
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Single, 0), now));

    let first = Host::of(&store);
    let kept = first.counts(worker);
    let second = Arc::new(Host::default());
    let unheard = second.counts(worker);
    let reader = Arc::clone(&second);
    let taken = store.counted_by(move |id| reader.answer(id));
    assert!(!taken, "the first stays");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!(kept.held(), 0, "a lease filed under no reader");
    assert_eq!(leases.issue(booking(gateway, 2, worker, now)), Ok(()));
    assert_eq!((kept.held(), unheard.held()), (1, 0));
    assert!(second.asked().is_empty(), "the second is never asked");
}

/// A row that leaves moves no count: the leases that book it stay on the
/// count they booked, each until it ends, and their sessions with them.
#[test]
fn a_row_that_leaves_keeps_its_leases_on_the_count_they_booked() {
    let (store, _, [idle, busy], [kept_idle, kept_busy]) = counted(["http://a:1", "http://b:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=2 {
        let lease = of_session(booking(gateway, id, busy, now), KEY);
        assert_eq!(leases.issue(lease), Ok(()));
    }
    assert_eq!((kept_idle.held(), kept_busy.held()), (0, 2));

    remove(&store, idle);
    remove(&store, busy);
    assert_eq!((kept_idle.held(), kept_idle.dropped()), (0, 0));
    let read = || (kept_busy.held(), kept_busy.of(KEY), kept_busy.dropped());
    assert_eq!(read(), (2, 2, 0), "the two leases stand on it");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!(read(), (1, 1, 1), "an end behind the row");
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Single)));
    assert_eq!(read(), (0, 0, 2));
}

/// A worker's new life books the count its host keeps for the new row,
/// and the leases of the life before it end on the count they booked.
#[test]
fn a_workers_new_life_books_the_count_its_host_keeps_for_the_new_row() {
    let (store, host, [old], [kept_old]) = counted(["http://a:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=2 {
        assert_eq!(leases.issue(booking(gateway, id, old, now)), Ok(()));
    }

    let new = store.upsert(facts("http://a:1", 2)).id();
    store.publish_now();
    assert_ne!(old, new);
    let kept_new = host.counts(new);
    assert_eq!(leases.issue(booking(gateway, 3, new, now)), Ok(()));
    assert_eq!((kept_old.held(), kept_new.held()), (2, 1));
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert_eq!((kept_old.held(), kept_new.held()), (1, 1));
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Single)));
    assert_eq!((kept_old.held(), kept_new.held()), (1, 0));
}

/// A watch's snapshot moves no count: a lease on a row it drops and a
/// lease on a row it keeps stand on the counts they booked. A restore
/// ends every lease on file, each on the count it booked.
#[test]
fn a_snapshot_leaves_a_lease_on_the_count_it_booked() {
    let (store, _, [left, stays], [kept_left, kept_stays]) = counted(["http://a:1", "http://b:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for (id, target) in [(1, left), (2, stays)] {
        assert_eq!(leases.issue(booking(gateway, id, target, now)), Ok(()));
    }

    let source = MemoryStore::new();
    assert_eq!(ready(&source, "http://b:1"), stays);
    assert!(store.watch_from(source.checkpoint()));
    assert_eq!((kept_left.held(), kept_stays.held()), (1, 1), "a watch");

    assert!(store.restore_from(source.checkpoint()));
    assert_eq!((kept_left.held(), kept_stays.held()), (0, 0), "a restore");
    assert_eq!((kept_left.dropped(), kept_stays.dropped()), (1, 1));
}

/// A follower's store takes its leader's removal and its leader's new
/// incarnation as its own writes take theirs: the leases of the row that
/// left stay on the count they booked.
#[test]
fn a_followed_leaving_leaves_the_leases_on_the_count_they_booked() {
    let (leader, follower) = (MemoryStore::new(), MemoryStore::new());
    let host = Host::of(&follower);
    let join = |facts: WorkerFacts| {
        let change = leader.upsert(facts);
        followed(&leader, &follower, change);
        change.id()
    };
    let (removed, replaced) = (join(facts("http://a:1", 1)), join(facts("http://b:1", 1)));
    follower.publish_now();
    let (kept_removed, kept_replaced) = (host.counts(removed), host.counts(replaced));
    let leases: &MemoryStore = &follower;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for (id, target) in [(1, removed), (2, replaced)] {
        assert_eq!(leases.issue(booking(gateway, id, target, now)), Ok(()));
    }
    assert_eq!((kept_removed.held(), kept_replaced.held()), (1, 1));

    let revision = leader.row(removed).expect("the row").revision;
    let change = leader.remove(removed, revision).expect("removed");
    followed(&leader, &follower, change);
    assert_ne!(join(facts("http://b:1", 2)), replaced);
    assert_eq!((kept_removed.held(), kept_replaced.held()), (1, 1));
    for id in 1..=2 {
        assert!(leases.completed(gateway, LeaseId(id), &done(Side::Single)));
    }
    assert_eq!((kept_removed.held(), kept_replaced.held()), (0, 0));
}

/// The sessions of the keyed cases: the numbers two keys make.
const KEY: Session = Session::from_raw(7);
const OTHER: Session = Session::from_raw(8);

/// `record` as a lease of `session`.
fn of_session(mut record: LeaseRecord, session: Session) -> LeaseRecord {
    record.lease.session = session;
    record
}

/// Every door of the leases steps the count of a lease's session on its
/// worker's count where it steps the lease's own: a filing, a dispatch
/// that names another target, a completion, a pair's two sides, a
/// release, the dispatch deadline, a new leader's restore and a gone
/// gateway. A lease with no session steps no session's count.
#[test]
fn every_door_of_the_leases_steps_a_sessions_count_with_its_lease() {
    let (store, _, [a, b, c], counts) = counted(["http://a:1", "http://b:1", "http://c:1"]);
    let keyed = || counts.each_ref().map(|kept| kept.of(KEY));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);

    // A single's lease, sent to its pick's second target, then ended. A
    // lease with no session stands beside it on its first worker.
    let mut targets = Targets::new();
    for id in [a, b] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let mut single = of_session(booking(gateway, 1, a, now), KEY);
    single.picked = PickRecord::of(&targets);
    assert_eq!(leases.issue(single), Ok(()));
    assert_eq!(keyed(), [1, 0, 0], "a filing");
    assert_eq!(leases.issue(booking(gateway, 9, a, now)), Ok(()));
    assert_eq!((keyed(), counts[0].held()), ([1, 0, 0], 2), "no session");
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Single, 1), now));
    assert_eq!(keyed(), [0, 1, 0], "a dispatch on another target");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert!(leases.completed(gateway, LeaseId(9), &done(Side::Single)));
    assert_eq!(keyed(), [0, 0, 0], "a completion");

    // A pair: each side on its own worker, the decode sent to an alternate.
    let (record, mut decode) = pair(2, a, &[b, c], now);
    decode.session = KEY;
    issue_pair(leases, (of_session(record, KEY), decode)).expect("the key is free");
    assert_eq!(keyed(), [1, 1, 0], "a pair's filing");
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Decode, 1), now));
    assert_eq!(keyed(), [1, 0, 1], "a decode's dispatch on an alternate");
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, LeaseId(2), None, gone));
    assert_eq!(keyed(), [0, 0, 0], "a release of every side");

    // A lease no dispatch names by its deadline.
    let third = of_session(booking(gateway, 3, c, now), KEY);
    assert_eq!(leases.issue(third), Ok(()));
    assert_eq!(keyed(), [0, 0, 1], "a second filing");
    assert_eq!(leases.expire(now + Duration::from_secs(9)).len(), 1);
    assert_eq!(keyed(), [0, 0, 0], "the dispatch deadline");

    // A new leader's file: what a gateway's pages list, then the gateway gone.
    let pages = [4, 5].map(|id| of_session(booking(gateway, id, b, now), KEY));
    assert_eq!(leases.restore(gateway, &pages), 2);
    assert_eq!(keyed(), [0, 2, 0], "a restore");
    assert_eq!(leases.drop_gateways(&[gateway]), [2]);
    assert_eq!(keyed(), [0, 0, 0], "a gone gateway");
    assert!(counts.iter().all(|kept| kept.held() == 0));
}

/// A pair's side steps its session's count where it steps its own. A
/// decode side that stands chosen books no session: its own dispatch
/// books it. One side's end gives up that side's session alone, while the
/// other side stands.
#[test]
fn a_pairs_side_steps_its_sessions_count_at_its_own_dispatch_and_end() {
    let (store, _, workers, counts) = counted(["http://p:1", "http://d:1"]);
    let [p, _] = workers;
    let keyed = || counts.each_ref().map(|kept| kept.of(KEY));
    let leases: &MemoryStore = &store;
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);

    let (record, mut decode) = chosen_pair(id.0, p, &[workers[1]], now);
    decode.session = KEY;
    issue_pair(leases, (of_session(record, KEY), decode)).expect("the key is free");
    assert_eq!(keyed(), [1, 0], "a chosen decode side books no session");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    assert!(leases.dispatched(gateway, id, on(Side::Decode, 0), now));
    assert_eq!(keyed(), [1, 1], "a chosen decode side's own dispatch");
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, id, Some(Side::Decode), gone));
    assert_eq!(keyed(), [1, 0], "the decode side's end");
    assert!(leases.released(gateway, id, Some(Side::Prefill), gone));
    assert_eq!(keyed(), [0, 0], "the prefill side's end");
    assert!(counts.iter().all(|kept| kept.held() == 0));
}

/// A decode call's issue books the side's session on the worker it names,
/// and the issue taken back gives it up: the prefill side's stands.
#[cfg(feature = "controller")]
#[test]
fn a_decode_issue_taken_back_gives_up_its_sessions_count() {
    let (store, _, [p, d, e], counts) = counted(["http://p:1", "http://d:1", "http://e:1"]);
    let keyed = || counts.each_ref().map(|kept| kept.of(KEY));
    let leases: &MemoryStore = &store;
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);

    let (record, mut decode) = chosen_pair(id.0, p, &[d], now);
    decode.session = KEY;
    issue_pair(leases, (of_session(record, KEY), decode)).expect("the key is free");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    let mut issued = super::decode_side(e);
    issued.session = KEY;
    assert_eq!(leases.issue_decode(gateway, id, issued, now), Ok(()));
    assert_eq!(keyed(), [1, 0, 1], "a decode call's issue");
    assert!(store.take_back_decode(gateway, id, ReleaseReason::Abandoned));
    assert_eq!(keyed(), [1, 0, 0], "the issue taken back");
    assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));
    assert_eq!(keyed(), [0, 0, 0], "a release of every side");
    assert!(counts.iter().all(|kept| kept.held() == 0));
}

/// A keyed lease ends its session on the count it booked: a count the
/// host keeps later for the worker holds the sessions of the leases
/// booked on it alone.
#[test]
fn a_keyed_lease_ends_its_session_on_the_count_it_booked() {
    let (store, host, [worker], [first]) = counted(["http://a:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for (id, session) in [(1, KEY), (2, KEY), (3, OTHER)] {
        let lease = of_session(booking(gateway, id, worker, now), session);
        assert_eq!(leases.issue(lease), Ok(()));
    }
    assert_eq!((first.of(KEY), first.of(OTHER)), (2, 1));

    let second = host.counts(worker);
    let fourth = of_session(booking(gateway, 4, worker, now), KEY);
    assert_eq!(leases.issue(fourth), Ok(()));
    assert_eq!((first.of(KEY), second.of(KEY)), (2, 1), "no session moves");
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Single)));
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Single)));
    assert_eq!((first.of(KEY), first.of(OTHER), second.of(KEY)), (1, 0, 1));
    assert!(leases.completed(gateway, LeaseId(4), &done(Side::Single)));
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Single)));
    assert_eq!((first.of(KEY), second.of(KEY)), (0, 0));
    assert_eq!((first.held(), second.held()), (0, 0));
}

/// A lease counts for its session on its worker's count by its issue. One
/// whose decision read no count books its worker alone, whatever session
/// it carries, and its end takes nothing of the session's. One whose
/// decision read the count books its session too, until it leaves the
/// file. A lease with no session books none under either issue.
#[test]
fn a_lease_steps_its_sessions_count_by_its_issue() {
    let (store, _, [worker], [kept]) = counted(["http://a:1"]);
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let decided = |session| of_session(booking(gateway, 0, worker, now), session);
    let minted = "minted under the store's term";
    let unread = store.issue_decided(decided(KEY), |_| ());
    let unread = unread.expect(minted).id;
    assert_eq!((kept.of(KEY), kept.held()), (0, 1), "its worker alone");
    let read = store.issue_keyed(decided(KEY), |_| ());
    let read = read.expect(minted).id;
    let keyless = store.issue_keyed(decided(Session::NONE), |_| ());
    keyless.expect(minted);
    assert_eq!((kept.of(KEY), kept.held()), (1, 3));
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, unread, None, gone));
    assert_eq!((kept.of(KEY), kept.held()), (1, 2), "nothing of the key's");
    assert!(leases.released(gateway, read, None, gone));
    assert_eq!((kept.of(KEY), kept.held()), (0, 1));
}

/// The doors of a pair's decode side that was filed chosen step its
/// session's count where they step the side's own. A dispatch books the
/// chosen side on the target it names, and a release of that side alone
/// frees it and leaves the prefill's. An issue of the chosen side books
/// it, and the issue taken back frees it.
#[test]
fn the_doors_of_a_chosen_decode_side_step_its_sessions_count() {
    let (store, _, [a, b, c], counts) = counted(["http://a:1", "http://b:1", "http://c:1"]);
    let keyed = || counts.each_ref().map(|kept| kept.of(KEY));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let chosen = |id| {
        let (record, mut decode) = chosen_pair(id, a, &[b, c], now);
        decode.session = KEY;
        (of_session(record, KEY), decode)
    };
    let gone = ReleaseReason::ClientGone;

    issue_pair(leases, chosen(1)).expect("the key is free");
    assert_eq!(keyed(), [1, 0, 0], "a chosen side books nothing");
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 1), now));
    assert_eq!(keyed(), [1, 0, 1], "a chosen side's dispatch");
    assert!(leases.released(gateway, LeaseId(1), Some(Side::Decode), gone));
    assert_eq!(keyed(), [1, 0, 0], "a release of the decode side alone");
    assert!(leases.released(gateway, LeaseId(1), None, gone));
    assert_eq!(keyed(), [0, 0, 0], "a release of what is left");

    #[cfg(feature = "controller")]
    {
        issue_pair(leases, chosen(2)).expect("the key is free");
        assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Prefill, 0), now));
        let (_, mut call) = pair(0, a, &[c], now);
        call.session = KEY;
        assert_eq!(leases.issue_decode(gateway, LeaseId(2), call, now), Ok(()));
        assert_eq!(keyed(), [1, 0, 1], "an issue of the chosen side");
        assert!(store.take_back_decode(gateway, LeaseId(2), ReleaseReason::Abandoned));
        assert_eq!(keyed(), [1, 0, 0], "the issue taken back");
        assert!(leases.released(gateway, LeaseId(2), None, gone));
        assert_eq!(keyed(), [0, 0, 0], "the lease's end");
    }
    assert!(counts.iter().all(|kept| kept.held() == 0));
}

/// A pair that a decision issues counts for each side's key, as a pair
/// filed whole does: at its filing, at its decode side's dispatch on
/// another target and at its end, each side's session steps with the
/// side's own count. A single's lease that counts for no key steps no
/// session's count at any door, whatever session it carries: at its
/// filing, at its dispatch on another target and at its completion it
/// books and moves its worker's count alone. One lease that counts for the
/// key stands on each worker throughout, so a step under the key that no
/// door owes reads as a count off one.
#[cfg(feature = "controller")]
#[test]
fn a_decided_pair_counts_each_sides_key_and_an_unkeyed_single_counts_none() {
    let (store, _, workers, counts) = counted(["http://p:1", "http://d:1", "http://e:1"]);
    let [p, d, e] = workers;
    let read = || counts.each_ref().map(|kept| (kept.of(KEY), kept.held()));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let minted = "minted under the store's term";
    for worker in workers {
        let keyed = of_session(booking(gateway, 0, worker, now), KEY);
        let keyed = store.issue_keyed(keyed, |_| ());
        keyed.expect(minted);
    }
    assert_eq!(read(), [(1, 1), (1, 1), (1, 1)], "the leases that count");

    let (mut record, mut decode) = pair(0, p, &[d, e], now);
    record.lease.booked = p;
    record.lease.session = KEY;
    decode.session = KEY;
    let lease = store.issue_decided_pair(record, decode, |_| ());
    let lease = lease.expect(minted).id;
    assert_eq!(read(), [(2, 2), (2, 2), (1, 1)], "a pair's filing");
    assert!(leases.dispatched(gateway, lease, on(Side::Decode, 1), now));
    assert_eq!(
        read(),
        [(2, 2), (1, 1), (2, 2)],
        "its decode on another target"
    );
    assert!(leases.released(gateway, lease, None, ReleaseReason::ClientGone));
    assert_eq!(read(), [(1, 1), (1, 1), (1, 1)], "its end");

    let mut targets = Targets::new();
    for id in [p, d] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let mut single = of_session(booking(gateway, 0, p, now), KEY);
    single.picked = PickRecord::of(&targets);
    let lease = store.issue_decided(single, |_| ());
    let lease = lease.expect(minted).id;
    assert_eq!(read(), [(1, 2), (1, 1), (1, 1)], "a single's filing");
    assert!(leases.dispatched(gateway, lease, on(Side::Single, 1), now));
    assert_eq!(
        read(),
        [(1, 1), (1, 2), (1, 1)],
        "its dispatch on another target"
    );
    assert!(leases.completed(gateway, lease, &done(Side::Single)));
    assert_eq!(read(), [(1, 1), (1, 1), (1, 1)], "its completion");
}

/// The gateways that file at once in a case, and the leases each files.
const WRITERS: u32 = 4;
const LEASES: u64 = 2_000;

/// The session a writer's leases carry: one a writer.
fn session_of(writer: u32) -> Session {
    Session::from_raw(u64::from(writer) + 1)
}

/// Says a writer ended, however it ended.
struct Ended<'a>(&'a AtomicU32);

impl Drop for Ended<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, SeqCst);
    }
}

/// Four gateways file leases on `worker` and end every second one, each
/// on a thread of its own and under a session of its own. `among` runs
/// once leases stand, or once every writer ended.
fn among_filings(store: &MemoryStore, worker: WorkerId, among: impl FnOnce()) {
    let now = Instant::now();
    let (filed, ended) = (AtomicU32::new(0), AtomicU32::new(0));
    thread::scope(|scope| {
        for writer in 0..WRITERS {
            let (filed, ended) = (&filed, &ended);
            scope.spawn(move || {
                let _ended = Ended(ended);
                let gateway = GatewayId(u64::from(writer) + 1);
                for id in 1..=LEASES {
                    let lease = booking(gateway, id, worker, now);
                    let lease = store.issue(of_session(lease, session_of(writer)));
                    assert_eq!(lease, Ok(()));
                    // Every second lease ends, and the others stand.
                    if id % 2 == 0 {
                        assert!(store.completed(gateway, LeaseId(id), &done(Side::Single)));
                    }
                    filed.fetch_add(1, SeqCst);
                }
            });
        }
        while filed.load(SeqCst) < 256 && ended.load(SeqCst) < WRITERS {
            thread::yield_now();
        }
        among();
    });
}

/// Leases filed and ended on several threads while the host takes another
/// count for the worker: no step is lost and none is taken twice, of a
/// lease and of its session, and no end steps a count its lease did not
/// book. The two counts hold the leases that stand between them.
#[test]
fn a_count_the_host_changes_among_filings_loses_no_step() {
    for _ in 0..8 {
        let (store, host, [worker], [first]) = counted(["http://a:1"]);
        MemoryStore::set_term(&store, 1);
        let mut second = None;
        among_filings(&store, worker, || second = Some(host.counts(worker)));
        let second = second.expect("the host took another count");
        let stand = i64::try_from(u64::from(WRITERS) * LEASES / 2).expect("a small count");
        assert_eq!(first.held() + second.held(), stand, "the leases that stand");
        let each = i64::try_from(LEASES / 2).expect("a small count");
        for writer in 0..WRITERS {
            let session = session_of(writer);
            assert_eq!(
                first.of(session) + second.of(session),
                each,
                "writer {writer}'s session"
            );
        }
    }
}
