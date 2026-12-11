use std::sync::{atomic::AtomicU32, mpsc};

use super::*;
use crate::{
    engine::{decision_slot::DecisionSlot, view::WorkerId},
    store::{
        leases::PickRecord,
        workers::{Registrant, WorkerPatch},
    },
    tracking::lease::Lease,
};

/// What the cases read of the store that no entry tells, and how they hold
/// a lock and spend a term's ids.
impl MemoryStore {
    /// Holds the loads' lock: a case keeps an entry waiting where the
    /// store's entry waits last.
    #[cfg(feature = "controller")]
    pub(crate) fn holding_loads(&self) -> impl Drop + '_ {
        self.loads.lock()
    }

    /// How many vetoes the health table holds, over every gateway: a case
    /// asks it to show that a row or a gateway that left took its vetoes
    /// out of the table.
    pub(in crate::store) fn health_entries(&self) -> usize {
        self.health.lock().vetoes.len()
    }

    /// What the store's reader of counts answers for `id` now: the handle
    /// a side that books `id` here would keep. No entry tells it.
    pub(in crate::store) fn asked_count(&self, id: WorkerId) -> Option<Arc<dyn HostCount>> {
        self.counts().of(id)
    }

    /// Whether no lock a journaled write takes is held at this instant:
    /// the membership lock, the turn of the leases' file and the load lock,
    /// each tried.
    pub(crate) fn unlocked(&self) -> bool {
        let free = |file: &turn::File| file.try_take().is_some();
        self.workers.try_lock().is_some()
            && self.files.iter().all(free)
            && self.loads.try_lock().is_some()
    }

    /// Spends the ids of the store's term but for the last `left`: no door
    /// reaches a term's last ids in under 2^32 issues, and their cases
    /// start here.
    pub(crate) fn spend_ids(&self, left: u32) {
        let mut leases = self.turn_of(0);
        leases.minted = self.blocks.spend(leases.term, left, 0);
    }

    /// The terms whose tables the blocks keep, the newest first: no door
    /// tells them.
    pub(in crate::store) fn kept_terms(&self) -> Vec<u64> {
        self.blocks.kept_terms()
    }

    /// The places of the deadline queue: no door tells its length.
    pub(in crate::store) fn queued(&self) -> usize {
        let files = 0..self.files.len();
        files.map(|at| self.turn_of(at).due.len()).sum()
    }

    /// What the files remember behind the ends their dispatch deadlines
    /// gave, summed: the leases, then the places of the ends' order. No
    /// door tells either.
    pub(in crate::store) fn remembered(&self) -> (usize, usize) {
        let files = 0..self.files.len();
        let held = files.map(|at| self.turn_of(at).remembered.held());
        held.fold((0, 0), |sum, held| (sum.0 + held.0, sum.1 + held.1))
    }

    /// The length of the files' lists of places, summed: in each the most
    /// pairs that stood at once.
    pub(in crate::store) fn places(&self) -> usize {
        let files = 0..self.files.len();
        files.map(|at| self.turn_of(at).decodes.places.len()).sum()
    }

    /// The leases whose decode side stands in a place of the file's list,
    /// and the leases whose record carries the mark of a pair's lease,
    /// each in order: one list twice while the records and the places
    /// stand together.
    pub(in crate::store) fn paired(&self) -> [Vec<(GatewayId, u64)>; 2] {
        let id = |key: &Key| (key.0, key.1 .0);
        let marked = |(_, held): &(&Key, &Held)| held.record.decode.is_some();
        let (mut sides, mut marks) = (Vec::new(), Vec::new());
        for at in 0..self.files.len() {
            let leases = self.turn_of(at);
            let places = leases.decodes.places.iter().flatten();
            sides.extend(places.map(|(key, _)| id(key)));
            let records = leases.records.iter().filter(marked);
            marks.extend(records.map(|(key, _)| id(key)));
        }
        sides.sort_unstable();
        marks.sort_unstable();
        [sides, marks]
    }
}

/// The cases' road to the table of records: the five write entries the
/// store's trait held, for a case that fills a store with no holder of
/// worker objects. Each takes the write's hold, decides by the rule
/// every writer decides by and hands the one body the change
/// ([`MemoryStore::decided`]) as a door that hands no row before
/// ([`Door::Bare`]): the store keeps the rows the road lays, and the
/// road's next write reads them back. A write of the road over a member
/// a holder wrote does not fit.
impl MemoryStore {
    /// The cases' road: a registration by a control call.
    pub(crate) fn upsert(&self, facts: WorkerFacts) -> MembershipChange {
        self.upsert_by(facts, Registrant::Control)
    }

    /// The cases' road: a registration or its refresh by `maker`, decided
    /// over the row the store kept.
    pub(crate) fn upsert_by(&self, facts: WorkerFacts, maker: Registrant) -> MembershipChange {
        let workers = self.writing_under(None);
        let standing = workers.by_key.get(&facts.key);
        let standing = standing.and_then(|id| workers.rows.get(id));
        let standing = standing.and_then(Row::kept);
        let now = Instant::now();
        let (change, row) = WorkerRow::laid_over(facts, standing, maker, now);
        let fits = self.decided(workers, now, change, Some(row), None, Door::Bare);
        assert!(fits, "a change decided under the membership lock fits");
        change
    }

    /// The cases' road: a patch of the row `id` where it stands at
    /// `revision` and the store kept it.
    pub(crate) fn patch(
        &self,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
    ) -> Option<MembershipChange> {
        let mut workers = self.writing_under(None);
        let mut row = workers.guarded(id, revision)?.kept()?.clone();
        patch.laid_on(&mut row.facts);
        row.revision += 1;
        let change = MembershipChange::Relabelled { id };
        self.decided(workers, Instant::now(), change, Some(row), None, Door::Bare)
            .then_some(change)
    }

    /// The cases' road: the removal of the row `id` where it stands at
    /// `revision`.
    pub(crate) fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange> {
        let mut workers = self.writing_under(None);
        workers.guarded(id, revision)?;
        let change = MembershipChange::Removed { id };
        self.decided(workers, Instant::now(), change, None, None, Door::Bare)
            .then_some(change)
    }

    /// The cases' road: a status of the row `id` where it stands at
    /// `revision`, as a holder tells one.
    pub(crate) fn set_status(
        &self,
        id: WorkerId,
        status: WorkerStatus,
        revision: u64,
    ) -> Option<MembershipChange> {
        let mut workers = self.writing_under(None);
        let from = workers.guarded(id, revision)?.status();
        // This road hands no models: the journal is told the kept row's.
        match workers.set_status(id, status, None) {
            StatusSet::Moved => Some(MembershipChange::StatusChanged {
                id,
                from,
                to: status,
            }),
            StatusSet::Stood | StatusSet::Refused => None,
        }
    }
}

/// The cases' road around a holder, over a member its holder wrote. The
/// store keeps no row of such a member, so the road above does not fit
/// there. A case that moves a holder's row with no turn of the holder
/// hands the row the holder states, as the holder's own write does
/// ([`MemoryStore::follow_objects`]). The store takes the write, and the
/// holder's object stands as it stood.
#[cfg(feature = "worker-host")]
impl MemoryStore {
    /// Around a holder: a patch of the row `before` states, where the
    /// member stands at that row's revision.
    pub(crate) fn patch_handed(
        &self,
        mut before: WorkerRow,
        patch: WorkerPatch,
    ) -> Option<MembershipChange> {
        let mut row = before.clone();
        patch.laid_on(&mut row.facts);
        row.revision += 1;
        let change = MembershipChange::Relabelled { id: row.id };
        let seen = Some(before.revision);
        let fits = self.follow_objects(change, Some(row), seen, Some(&mut before), None);
        fits.then_some(change)
    }

    /// Around a holder: the removal of the row `before` states, where the
    /// member stands at that row's revision.
    pub(crate) fn remove_handed(&self, mut before: WorkerRow) -> Option<MembershipChange> {
        let change = MembershipChange::Removed { id: before.id };
        let seen = Some(before.revision);
        let fits = self.follow_objects(change, None, seen, Some(&mut before), None);
        fits.then_some(change)
    }

    /// Around a holder: a registration by a control call under the key of
    /// the row `before` states, decided over that row: its refresh in
    /// place, or the key's next life.
    pub(crate) fn upsert_handed(
        &self,
        facts: WorkerFacts,
        mut before: WorkerRow,
    ) -> Option<MembershipChange> {
        let now = Instant::now();
        let (change, row) = WorkerRow::laid_over(facts, Some(&before), Registrant::Control, now);
        let seen = Some(before.revision);
        let fits = self.follow_objects(change, Some(row), seen, Some(&mut before), None);
        fits.then_some(change)
    }
}

/// The cases' road to read the table of records: the three read entries the
/// store's trait held and the store's own cut, for a case that reads the
/// rows a store kept: the ones a door that hands no row before laid
/// ([`Door::Bare`]). A member a holder wrote has no row here: a case reads
/// it by the holder's own reader.
impl MemoryStore {
    /// The cases' road: the row the store kept under `id`, copied whole.
    pub(crate) fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        let workers = self.workers.lock();
        workers.rows.get(&id).and_then(Row::kept).cloned()
    }

    /// The cases' road: the row the store kept under a registration key,
    /// whatever its incarnation.
    pub(crate) fn by_key(&self, key: &str) -> Option<WorkerRow> {
        let workers = self.workers.lock();
        let id = workers.by_key.get(key)?;
        workers.rows.get(id).and_then(Row::kept).cloned()
    }

    /// The cases' road: the id of every member, in id order, whether
    /// the store kept its row or its holder states it. A holder's cases
    /// alone ask it.
    #[cfg(feature = "worker-host")]
    pub(crate) fn members(&self) -> Vec<WorkerId> {
        let workers = self.workers.lock();
        let mut members: Vec<WorkerId> = workers.rows.keys().copied().collect();
        members.sort_unstable_by_key(|id| id.0);
        members
    }

    /// The cases' road: the revision the member under `id` stands at and
    /// the status the store holds for it, whether the store kept its row
    /// or its holder states it.
    pub(crate) fn revision_and_status(&self, id: WorkerId) -> Option<(u64, WorkerStatus)> {
        let workers = self.workers.lock();
        let held = workers.rows.get(&id)?;
        Some((held.revision(), held.status()))
    }

    /// The cases' road: every row the store kept, with the epoch the
    /// store stands at, by registration key.
    pub(crate) fn all_rows(&self) -> (u64, Vec<WorkerRow>) {
        let (epoch, mut rows) = {
            let workers = self.workers.lock();
            let rows = workers.rows.values().filter_map(Row::kept);
            let rows: Vec<WorkerRow> = rows.cloned().collect();
            (workers.epoch, rows)
        };
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        (epoch, rows)
    }

    /// The cases' road: the rows the store kept as one journaled write
    /// left them, with that write's position.
    pub(crate) fn checkpoint(&self) -> StoreCheckpoint {
        let (at, epoch, mut rows) = {
            let workers = self.workers.lock();
            let head = self.journal.as_ref().map(|journal| journal.head());
            let rows = workers.rows.values().filter_map(Row::kept);
            let rows: Vec<WorkerRow> = rows.cloned().collect();
            (head.unwrap_or_default(), workers.epoch, rows)
        };
        rows.sort_by(|a, b| a.facts.key.cmp(&b.facts.key));
        StoreCheckpoint { at, epoch, rows }
    }
}

/// A member's entry is two words in the table, whichever door laid it:
/// the revision and the status a holder's member states, or the box a
/// kept row stands in.
#[test]
fn a_members_entry_is_two_words() {
    assert_eq!(size_of::<Row>(), 16);
}

/// How many files a sweep's first read says yes to at `now`, with the
/// second step declined ([`MemoryStore::sweep_in_steps`]). The first read
/// writes nothing, so a case asks it ahead of a pass and reads what that
/// pass's own first read answers, while nothing moves between the two. It
/// witnesses the first read alone. No case counts the turns a pass takes:
/// that it takes one behind a yes, and not two, is read by eye
/// ([`MemoryStore::sweep_turn`], [`MemoryStore::expire_where`]).
fn asked(store: &MemoryStore, now: Instant) -> usize {
    let files = 0..store.files.len();
    files
        .filter(|&at| matches!(store.sweep_in_steps(at, now, || false), (true, None)))
        .count()
}

/// The sweep's first read says no at every file of a fresh store, and
/// yes at the one file whose lease is due: the count is of files asked
/// ([`asked`]), not of turns taken.
#[test]
fn the_lease_sweep_asks_only_a_file_with_a_due_lease() {
    let store = MemoryStore::new().with_decision_slots(256);
    let now = Instant::now();

    assert_eq!(asked(&store, now), 0, "empty files are asked nothing");
    assert!(MemoryStore::expire(&store, now).is_empty());

    MemoryStore::set_term(&store, 1);
    let record = LeaseRecord {
        lease: Lease::default(),
        gateway: GatewayId(1),
        request: 1,
        target: WorkerId(1),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(1),
        state: LeaseState::ISSUED,
    };
    let _acting = DecisionSlot::new(173).enter();
    let issued = store
        .issue_decided(record, |_| {})
        .expect("the lease is filed");
    let due = record.dispatch_deadline;
    assert_eq!(asked(&store, due), 1, "only the due lease's file is asked");
    let ended = MemoryStore::expire(&store, due);
    assert_eq!(ended.len(), 1);
    assert_eq!(ended[0].record.lease.id, issued.id);
}

/// The sweep takes no turn of a file that its first read passes for
/// holding no work. The case holds the turn of every file of a fresh store
/// and sweeps on its own thread. The witness is the product's own
/// assertion: where debug assertions are on, a take of a turn by its
/// holder panics ([`turn::File::take`]). A build without them holds no
/// such case. It says nothing of a file passed for a thread at work.
#[cfg(debug_assertions)]
#[test]
fn the_sweep_takes_no_turn_of_a_file_its_first_read_passes() {
    let store = MemoryStore::new().with_decision_slots(4);
    let held = store.every_turn();
    assert!(MemoryStore::expire(&store, Instant::now()).is_empty());
    drop(held);
}

/// A lease issued at `now` that waits for its dispatch until `deadline`.
fn waiting(now: Instant, request: u64, deadline: Instant) -> LeaseRecord {
    LeaseRecord {
        lease: Lease::default(),
        gateway: GatewayId(1),
        request,
        target: WorkerId(1),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: deadline,
        state: LeaseState::ISSUED,
    }
}

/// An issue reads no clock for the hint. A new first place asks the
/// sweep once, the sweep reads its deadline, and no sweep asks the
/// file again before it. A place behind the first asks none. The file
/// the sweep emptied is passed. Each count is of the files a pass's
/// first read asks ([`asked`]), read ahead of that pass: not of turns
/// taken.
#[test]
fn a_file_is_asked_once_and_then_at_the_deadline_the_sweep_read() {
    let store = MemoryStore::new().with_decision_slots(256);
    let now = Instant::now();
    let after = |millis: u64| now + Duration::from_millis(millis);
    MemoryStore::set_term(&store, 1);
    let _acting = DecisionSlot::new(173).enter();
    let file = |request: u64, millis: u64| {
        let filed = store.issue_decided(waiting(now, request, after(millis)), |_| {});
        filed.expect("the lease is filed")
    };
    // The files a pass at `at` asks, then the leases that pass ends.
    let pass = |at: Instant| (asked(&store, at), MemoryStore::expire(&store, at));
    file(1, 1_000);
    let (asks, ended) = pass(now);
    assert_eq!(asks, 1, "a new first place asks the sweep once");
    assert!(ended.is_empty());
    let (asks, ended) = pass(after(500));
    assert_eq!(asks, 0, "the sweep waits for the deadline it read");
    assert!(ended.is_empty());
    file(2, 1_500);
    let (asks, ended) = pass(after(500));
    assert_eq!(asks, 0, "a place behind the first asks no sweep");
    assert!(ended.is_empty());
    // A lease filed with an earlier deadline of its own is a new
    // first place: the sweep is asked ahead of the instant it read.
    let earlier = file(3, 600);
    let (asks, ended) = pass(after(700));
    assert_eq!((asks, ended.len()), (1, 1));
    assert_eq!(ended[0].record.lease.id, earlier.id);
    for millis in [1_000, 1_500] {
        let (asks, ended) = pass(after(millis));
        assert_eq!((asks, ended.len()), (1, 1), "at {millis} ms");
    }
    let (asks, ended) = pass(after(2_000));
    assert_eq!(asks, 0, "the emptied file is asked nothing");
    assert!(ended.is_empty());
}

/// The sweep shows a file's deadline ahead of its questions. A file
/// whose host has not settled is asked once before that instant, and
/// from it at every pass until the host settles. Each count is of the
/// files a pass's first read asks ([`asked`]), read ahead of that pass:
/// not of turns taken.
#[test]
fn a_file_its_host_has_not_settled_is_asked_once_before_its_deadline() {
    let store = MemoryStore::new();
    let now = Instant::now();
    let after = |millis: u64| now + Duration::from_millis(millis);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, after(1_000)), |_| {});
    filed.expect("the lease is filed");
    let mut asks = Vec::new();
    for millis in [100, 200, 300, 1_000, 1_100] {
        asks.push(asked(&store, after(millis)));
        assert!(store.expire_where(after(millis), |_| false).is_empty());
    }
    assert_eq!(asks[..3], [1, 0, 0], "asked once before its deadline");
    assert_eq!(asks[3..], [1, 1], "asked at every pass from its deadline");
    assert_eq!(store.expire_where(after(1_200), |_| true).len(), 1);
}

/// The sweep's first read, with no turn held, passes a file where another
/// thread is at work. The sweep takes no turn of that file and ends none
/// of its leases, and it ends the file's due lease once the decider has
/// left. The case is the thread at work, and it holds the file's turn too
/// while the sweep runs on a thread of its own: a sweep that took the turn
/// behind the first read's no would wait there, and the case would see no
/// answer. The first read's own answer is asked on that thread too
/// ([`asked`]).
#[test]
fn the_sweeps_first_read_passes_a_file_whose_decider_works() {
    let store = Arc::new(MemoryStore::new());
    let now = Instant::now();
    let due = now + Duration::from_secs(1);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, due), |_| {});
    filed.expect("the lease is filed");
    let place = store.at_work();
    let held = store.files[0].take();
    let (answer, answered) = mpsc::channel();
    std::thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            let steps = (asked(store, due), MemoryStore::expire(store, due).len());
            answer.send(steps).expect("the case waits for the sweep");
        });
        let steps = answered.recv_timeout(Duration::from_secs(30));
        drop(held);
        assert_eq!(
            steps,
            Ok((0, 0)),
            "the file is its decider's while it works"
        );
    });
    drop(place);
    assert_eq!(asked(&store, due), 1, "the decider left");
    assert_eq!(MemoryStore::expire(&store, due).len(), 1);
}

/// A decider's read of the term takes the turn of its own file and of no
/// other: the term an issue of that decider is judged by. The case holds
/// one file's turn while the decider reads on a thread of its own. Under
/// its own file's turn the read gives no answer while the case watches,
/// and gives the term once the case lets the turn go. Under the other
/// file's turn it gives the term with no wait.
///
/// The watch is the case's ground for the first half: a machine that
/// stalls the read's thread longer than the watch weakens it and fails
/// nothing. How often the read takes its own file's turn is read by eye
/// ([`MemoryStore::acting_term`]).
#[cfg(feature = "controller")]
#[test]
fn a_deciders_read_of_the_term_takes_the_turn_of_its_own_file_alone() {
    let store = MemoryStore::new().with_decision_slots(2);
    MemoryStore::set_term(&store, 3);
    let (answer, answered) = mpsc::channel::<u64>();
    std::thread::scope(|scope| {
        let store = &store;
        // A decider of the second file reads the term on its own thread.
        let read = || {
            let answer = answer.clone();
            scope.spawn(move || {
                let _acting = DecisionSlot::new(1).enter();
                let term = store.acting_term();
                answer.send(term).expect("the case waits for the term");
            });
        };
        let own = store.files[1].take();
        read();
        assert!(
            answered.recv_timeout(WATCHED).is_err(),
            "the read answered while the case held its file's turn"
        );
        drop(own);
        assert_eq!(answered.recv_timeout(Duration::from_secs(30)), Ok(3));
        let other = store.files[0].take();
        read();
        let under_the_other = answered.recv_timeout(Duration::from_secs(30));
        drop(other);
        assert_eq!(
            under_the_other,
            Ok(3),
            "the read waited for another file's turn"
        );
    });
}

/// How long a case watches a thread that waits for a turn the case holds.
const WATCHED: Duration = Duration::from_millis(50);

/// A decider that begins work behind the sweep's first read is read again
/// under the turn, and the sweep passes its file. A thread of the case
/// runs the sweep's admission in its two steps
/// ([`MemoryStore::sweep_in_steps`]). Between them the case takes the
/// file's turn, so the second step waits for it: the case watches a while
/// and sees no answer. Then the decider writes its mark and waits for the
/// turn too. The case lets the turn go once the mark shows
/// ([`MemoryStore::working`]), and the second step answers that it passed
/// the file.
///
/// The watch is the case's ground for two things: that the take waits for
/// a held turn, and that the mark is read behind the take and not ahead of
/// it. A machine that stalls the sweep's thread longer than the watch
/// weakens both and fails neither.
#[test]
fn the_sweep_passes_a_file_whose_decider_began_behind_its_first_read() {
    let store = Arc::new(MemoryStore::new());
    let now = Instant::now();
    let due = now + Duration::from_secs(1);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, due), |_| {});
    filed.expect("the lease is filed");
    let (yes, said_yes) = mpsc::sync_channel::<()>(1);
    let (go, goes) = mpsc::sync_channel::<()>(1);
    let (answer, answered) = mpsc::sync_channel::<(bool, Option<bool>)>(1);
    let (leave, left) = mpsc::sync_channel::<()>(1);
    std::thread::scope(|scope| {
        // The case's own ends go with it where it fails: each thread's
        // wait ends, and the case with it.
        let (go, leave, store) = (go, leave, &store);
        scope.spawn(move || {
            let (first, second) = store.sweep_in_steps(0, due, || {
                yes.send(()).expect("the case waits for the first read");
                goes.recv().expect("the case says when to go on");
                true
            });
            // The second step's answer with no turn kept: whether it gave one.
            let second = second.map(|turn| turn.is_some());
            answer
                .send((first, second))
                .expect("the case waits for the answer");
        });
        said_yes.recv().expect("the first read saw nobody at work");
        // The case's hold: the second step waits behind it.
        let held = store.files[0].take();
        go.send(()).expect("the sweep waits for the word");
        assert!(
            answered.recv_timeout(WATCHED).is_err(),
            "the second step answered while the case held the turn"
        );
        // The decider writes its mark while the sweep waits, and waits for
        // the turn too.
        scope.spawn(move || {
            let place = store.at_work();
            left.recv().expect("the case says when to leave");
            drop(place);
        });
        let end = Instant::now() + Duration::from_secs(30);
        while store.working() == 0 {
            assert!(Instant::now() < end, "the decider's mark never showed");
            std::thread::yield_now();
        }
        drop(held);
        let steps = answered.recv_timeout(Duration::from_secs(30));
        assert_eq!(
            steps,
            Ok((true, Some(false))),
            "the file is its decider's from its mark"
        );
        leave.send(()).expect("the decider waits for the word");
    });
    assert_eq!(MemoryStore::expire(&store, due).len(), 1);
}

/// One count for every worker: what a busy filter reads.
#[derive(Default)]
struct Booked(AtomicU32);

impl HostCount for Booked {
    fn booked(&self) {
        self.0.fetch_add(1, Relaxed);
    }

    fn freed(&self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// Another file's `apply_waiting` leaves the count one high until this file's next apply.
#[test]
fn a_count_lags_after_a_rested_watch_until_the_sweep_or_the_next_hand() {
    let now = Instant::now();
    let store = Arc::new(MemoryStore::new().with_decision_slots(2));
    let count = Arc::new(Booked::default());
    let reader = Arc::clone(&count);
    let kept = store.counted_by(move |_| Some(Arc::clone(&reader) as Arc<dyn HostCount>));
    assert!(kept, "the store's first reader");
    MemoryStore::set_term(&store, 1);
    let booked = || count.0.load(Relaxed);
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    let hand = Hand::new(GatewayId(1));

    // The second file's decider watches three leases, then rests.
    let (ids, mut watching) = {
        let _acting = DecisionSlot::new(1).enter();
        let deadline = now + Duration::from_secs(5);
        let issue = |request| store.issue_decided(waiting(now, request, deadline), |_| {});
        let ids: Vec<_> = (1..=3)
            .map(|request| issue(request).expect("the lease is filed").id)
            .collect();
        (ids, store.at_work())
    };
    assert_eq!(watching.look(), LookOutcome::Quiet);
    watching.rest();
    assert_eq!(store.watches(), 0);
    assert_eq!(booked(), 3);
    assert!(MemoryStore::expire(&store, now).is_empty());
    assert_eq!(
        asked(&store, now),
        0,
        "the sweep spent the first lease's ask"
    );

    let deciding = {
        let _acting = DecisionSlot::new(0).enter();
        store.at_work()
    };
    store.hand_past_a_cleared_watch(&hand, ids[0], gone);
    deciding.apply_waiting();
    assert_eq!(booked(), 3, "the busy filter reads the released lease");
    // The sweep's pass applies it, with no deadline due.
    assert_eq!(
        asked(&store, now),
        1,
        "the waiting frame alone asks the sweep"
    );
    assert!(MemoryStore::expire(&store, now).is_empty());
    assert_eq!(booked(), 2);

    store.hand_past_a_cleared_watch(&hand, ids[1], gone);
    deciding.apply_waiting();
    assert_eq!(booked(), 2, "the busy filter reads the released lease");
    // The next hand to the file applies in place, the waiting frame first.
    store.hand(&hand, ids[2], gone);
    assert_eq!(booked(), 0);
}

/// Indexes that hold no index and name one block size: what a case
/// reads an engine's hold of them by.
#[cfg(feature = "controller")]
struct OneSize(u32);

#[cfg(feature = "controller")]
impl CacheIndexes for OneSize {
    fn index(&self, _: &str) -> Option<Arc<dyn crate::engine::CacheIndex>> {
        None
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(self.0)
    }
}

/// The preset `round_robin` at `generation`.
#[cfg(feature = "controller")]
fn round_robin(generation: u64) -> AppliedSpec {
    use crate::document::spec::PolicySpec;

    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = generation;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The indexes a store is lent reach its engine in that call, and the
/// engine holds them under each policy spec applied later: the store
/// keeps one engine for its life. The first lending stands: a second
/// is ignored, under the policy spec that stands and under the next.
#[cfg(feature = "controller")]
#[test]
fn the_stores_engine_holds_the_lent_indexes_across_applies() {
    let store = MemoryStore::new();
    let size = || store.snapshot().front().affinity().block_size("m");
    store.apply(round_robin(1)).expect("generation 1");
    assert_eq!(size(), None, "lent none yet");
    store.lend_cache_indexes(Arc::new(OneSize(16)));
    assert_eq!(size(), Some(16), "the engine is handed them");
    store.apply(round_robin(2)).expect("generation 2");
    assert_eq!(size(), Some(16), "it holds them under a later policy spec");
    store.lend_cache_indexes(Arc::new(OneSize(32)));
    assert_eq!(size(), Some(16), "the first lending stands");
    store.apply(round_robin(3)).expect("generation 3");
    assert_eq!(size(), Some(16), "under the next policy spec too");
}

/// The side an issue replaced is answered under its place and its
/// lease's key, read and left kept, while the side that the issue laid
/// is issued or dispatched. A place keeps what an issue replaced past
/// its lease's end. So a lease laid in the place later reads none of
/// it: not under another key, and not under the same key until a call
/// issues its side. An issued side that ended answers none.
#[cfg(feature = "controller")]
#[test]
fn the_side_an_issue_replaced_is_read_under_its_place_and_key_while_its_issue_stands() {
    use crate::engine::SessionVerdict;

    let key = |id: u64| (GatewayId(1), LeaseId(id));
    let side = |target: u64, state: LeaseState| DecodeSide {
        target: WorkerId(target),
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    // A side on worker 8 as it stands in `state`, issued by `issues` calls.
    let laid = |issues: u8, state: LeaseState| FiledDecode {
        issues,
        ..FiledDecode::laid(side(8, state), None, UNSAID)
    };
    let first = side(7, LeaseState::Chosen);
    let mut decodes = Decodes::default();
    assert!(!decodes.keeps_any(), "no issue kept a side yet");
    // A lease ahead, so the pair's place is not the list's first.
    decodes.lay(key(1), laid(0, LeaseState::ISSUED));
    let at = decodes.lay(key(2), laid(1, LeaseState::ISSUED));
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "nothing kept yet");

    decodes.keep(at, key(2), (first, Instant::now()));
    assert!(decodes.keeps_any());
    for _ in 0..2 {
        assert_eq!(decodes.replaced_side(at, &key(2)), Some(first));
    }
    assert_eq!(decodes.replaced_side(0, &key(1)), None, "no issue there");

    // The issued side ends where it stands, then stands dispatched.
    let ended = LeaseState::Released(ReleaseReason::Abandoned);
    *decodes.get_mut(at, &key(2)).expect("the pair's side") = laid(1, ended);
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "its side ended");
    let dispatched = LeaseState::Dispatched { at: Instant::now() };
    *decodes.get_mut(at, &key(2)).expect("the pair's side") = laid(1, dispatched);
    assert_eq!(decodes.replaced_side(at, &key(2)), Some(first));

    // The lease leaves, and the next one laid takes its place.
    assert!(decodes.take(at, &key(2)).is_some());
    assert_eq!(decodes.lay(key(3), laid(1, LeaseState::ISSUED)), at);
    assert_eq!(decodes.replaced_side(at, &key(3)), None, "another key's");
    assert!(decodes.take(at, &key(3)).is_some());
    assert_eq!(decodes.lay(key(2), laid(0, LeaseState::ISSUED)), at);
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "never issued");
}
