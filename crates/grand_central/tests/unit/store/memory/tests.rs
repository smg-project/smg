use std::sync::mpsc;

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

#[test]
fn the_lease_sweep_takes_only_a_file_with_a_due_lease() {
    let store = MemoryStore::new().with_decision_slots(256);
    let clear_takes = || store.files.iter().for_each(turn::File::clear_takes);
    let takes = || store.files.iter().map(turn::File::takes).sum::<usize>();
    let now = Instant::now();

    clear_takes();
    assert!(MemoryStore::expire(&store, now).is_empty());
    assert_eq!(takes(), 0, "empty files need no turn");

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
    clear_takes();
    let ended = MemoryStore::expire(&store, record.dispatch_deadline);
    assert_eq!(ended.len(), 1);
    assert_eq!(ended[0].record.lease.id, issued.id);
    assert_eq!(takes(), 1, "only the due lease's file is taken");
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
/// sweep once, the sweep reads its deadline, and no sweep takes the
/// file again before it. A place behind the first asks none. The file
/// the sweep emptied is passed.
#[test]
fn a_file_is_asked_once_and_then_at_the_deadline_the_sweep_read() {
    let store = MemoryStore::new().with_decision_slots(256);
    let clear_takes = || store.files.iter().for_each(turn::File::clear_takes);
    let takes = || store.files.iter().map(turn::File::takes).sum::<usize>();
    let now = Instant::now();
    let after = |millis: u64| now + Duration::from_millis(millis);
    MemoryStore::set_term(&store, 1);
    let _acting = DecisionSlot::new(173).enter();
    let file = |request: u64, millis: u64| {
        let filed = store.issue_decided(waiting(now, request, after(millis)), |_| {});
        filed.expect("the lease is filed")
    };
    file(1, 1_000);
    clear_takes();
    assert!(MemoryStore::expire(&store, now).is_empty());
    assert_eq!(takes(), 1, "a new first place asks the sweep once");
    assert!(MemoryStore::expire(&store, after(500)).is_empty());
    assert_eq!(takes(), 1, "the sweep waits for the deadline it read");
    file(2, 1_500);
    clear_takes();
    assert!(MemoryStore::expire(&store, after(500)).is_empty());
    assert_eq!(takes(), 0, "a place behind the first asks no sweep");
    // A lease filed with an earlier deadline of its own is a new
    // first place: the sweep is asked ahead of the instant it read.
    let earlier = file(3, 600);
    clear_takes();
    let ended = MemoryStore::expire(&store, after(700));
    assert_eq!((ended.len(), takes()), (1, 1));
    assert_eq!(ended[0].record.lease.id, earlier.id);
    let ended = MemoryStore::expire(&store, after(1_000));
    assert_eq!((ended.len(), takes()), (1, 2));
    let ended = MemoryStore::expire(&store, after(1_500));
    assert_eq!((ended.len(), takes()), (1, 3));
    assert!(MemoryStore::expire(&store, after(2_000)).is_empty());
    assert_eq!(takes(), 3, "the emptied file needs no turn");
}

/// The sweep shows a file's deadline ahead of its questions. A file
/// whose host has not settled is asked once before that instant, and
/// from it at every pass until the host settles.
#[test]
fn a_file_its_host_has_not_settled_is_asked_once_before_its_deadline() {
    let store = MemoryStore::new();
    let clear_takes = || store.files.iter().for_each(turn::File::clear_takes);
    let takes = || store.files.iter().map(turn::File::takes).sum::<usize>();
    let now = Instant::now();
    let after = |millis: u64| now + Duration::from_millis(millis);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, after(1_000)), |_| {});
    filed.expect("the lease is filed");
    clear_takes();
    for millis in [100, 200, 300] {
        assert!(store.expire_where(after(millis), |_| false).is_empty());
    }
    assert_eq!(takes(), 1, "asked once before its deadline");
    for millis in [1_000, 1_100] {
        assert!(store.expire_where(after(millis), |_| false).is_empty());
    }
    assert_eq!(takes(), 3, "asked at every pass from its deadline");
    assert_eq!(store.expire_where(after(1_200), |_| true).len(), 1);
}

/// The sweep passes a file whose decider works by its first read, with
/// no turn held: it takes no turn of a thread at work. It ends the
/// file's due lease once the decider has left.
#[test]
fn the_sweep_takes_no_turn_of_a_file_whose_decider_works() {
    let store = Arc::new(MemoryStore::new());
    let now = Instant::now();
    let due = now + Duration::from_secs(1);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, due), |_| {});
    filed.expect("the lease is filed");
    let place = store.at_work();
    store.files[0].clear_takes();
    let swept = std::thread::scope(|scope| {
        let sweep = scope.spawn(|| MemoryStore::expire(&store, due).len());
        sweep.join().expect("the sweep returns")
    });
    assert_eq!(swept, 0, "the file is its decider's while it works");
    assert_eq!(store.files[0].takes(), 0, "no turn of a thread at work");
    drop(place);
    assert_eq!(MemoryStore::expire(&store, due).len(), 1);
}

/// A decider's read of the term takes the turn of its own file and of no
/// other: the term an issue of that decider is judged by.
#[cfg(feature = "controller")]
#[test]
fn a_deciders_read_of_the_term_takes_the_turn_of_its_own_file_alone() {
    let store = MemoryStore::new().with_decision_slots(2);
    MemoryStore::set_term(&store, 3);
    for at in 0..2 {
        store.files[at].clear_takes();
    }
    let read = {
        let _acting = DecisionSlot::new(1).enter();
        store.acting_term()
    };
    assert_eq!(read, 3);
    let takes = [0, 1].map(|at| store.files[at].takes());
    assert_eq!(takes, [0, 1], "its own file's turn once, and no other's");
}

/// Waits until `file`'s turn was taken `count` times since the case
/// cleared its takes. A thread that takes the turn counts first and
/// waits for it then.
fn taken(file: &turn::File, count: usize) {
    let end = Instant::now() + Duration::from_secs(30);
    while file.takes() < count {
        assert!(Instant::now() < end, "take {count} of the turn never came");
        std::thread::yield_now();
    }
}

/// A decider that begins work behind the sweep's first read is read
/// again under the turn, and the sweep passes its file. The case holds
/// the turn while the sweep waits for it and the decider writes its
/// mark.
#[test]
fn the_sweep_passes_a_file_whose_decider_began_behind_its_first_read() {
    let store = Arc::new(MemoryStore::new());
    let now = Instant::now();
    let due = now + Duration::from_secs(1);
    MemoryStore::set_term(&store, 1);
    let filed = store.issue_decided(waiting(now, 1, due), |_| {});
    filed.expect("the lease is filed");
    let file = &store.files[0];
    let held = file.take();
    file.clear_takes();
    let (leave, left) = mpsc::sync_channel::<()>(1);
    let swept = std::thread::scope(|scope| {
        // The case's own end goes with it where it fails: the
        // decider's wait ends, and the case with it.
        let (leave, store) = (leave, &store);
        // The sweep reads nobody at work and waits for the turn.
        let sweep = scope.spawn(move || MemoryStore::expire(store, due).len());
        taken(file, 1);
        // The decider writes its mark, then waits for the turn too.
        let decider = scope.spawn(move || {
            let place = store.at_work();
            left.recv().expect("the case says when to leave");
            drop(place);
        });
        taken(file, 2);
        drop(held);
        let swept = sweep.join().expect("the sweep returns");
        leave.send(()).expect("the decider waits for the word");
        decider.join().expect("the decider leaves");
        swept
    });
    assert_eq!(swept, 0, "the file is its decider's from its mark");
    assert_eq!(MemoryStore::expire(&store, due).len(), 1);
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
