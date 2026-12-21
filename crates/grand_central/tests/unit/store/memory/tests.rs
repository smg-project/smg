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

impl MemoryStore {
    #[cfg(feature = "controller")]
    pub(crate) fn holding_loads(&self) -> impl Drop + '_ {
        self.loads.lock()
    }

    pub(in crate::store) fn health_entries(&self) -> usize {
        self.health.lock().vetoes.len()
    }

    pub(in crate::store) fn asked_count(&self, id: WorkerId) -> Option<Arc<dyn HostCount>> {
        self.counts().of(id)
    }

    pub(crate) fn unlocked(&self) -> bool {
        let free = |file: &turn::File| file.try_take().is_some();
        self.workers.try_lock().is_some()
            && self.files.iter().all(free)
            && self.loads.try_lock().is_some()
    }

    /// Leave `left` ids without issuing nearly 2^32 leases.
    pub(crate) fn spend_ids(&self, left: u32) {
        let mut leases = self.turn_of(0);
        leases.minted = self.blocks.spend(leases.term, left, 0);
    }

    pub(in crate::store) fn kept_terms(&self) -> Vec<u64> {
        self.blocks.kept_terms()
    }

    pub(in crate::store) fn queued(&self) -> usize {
        let files = 0..self.files.len();
        files.map(|at| self.turn_of(at).due.len()).sum()
    }

    pub(in crate::store) fn remembered(&self) -> (usize, usize) {
        let files = 0..self.files.len();
        let held = files.map(|at| self.turn_of(at).remembered.held());
        held.fold((0, 0), |sum, held| (sum.0 + held.0, sum.1 + held.1))
    }

    pub(in crate::store) fn places(&self) -> usize {
        let files = 0..self.files.len();
        files.map(|at| self.turn_of(at).decodes.places.len()).sum()
    }

    /// Occupied decode places and records marked as pairs must yield the same sorted keys.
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

impl MemoryStore {
    pub(crate) fn upsert(&self, facts: WorkerFacts) -> MembershipChange {
        self.upsert_by(facts, Registrant::Control)
    }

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

    pub(crate) fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange> {
        let mut workers = self.writing_under(None);
        workers.guarded(id, revision)?;
        let change = MembershipChange::Removed { id };
        self.decided(workers, Instant::now(), change, None, None, Door::Bare)
            .then_some(change)
    }

    pub(crate) fn set_status(
        &self,
        id: WorkerId,
        status: WorkerStatus,
        revision: u64,
    ) -> Option<MembershipChange> {
        let mut workers = self.writing_under(None);
        let (from, overloaded) = workers.guarded(id, revision)?.health();
        if from == status || !workers.write_status(id, from, (status, overloaded), None) {
            return None;
        }
        Some(MembershipChange::StatusChanged {
            id,
            from,
            to: status,
            overloaded,
        })
    }
}

#[cfg(feature = "worker-host")]
impl MemoryStore {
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

    pub(crate) fn remove_handed(&self, mut before: WorkerRow) -> Option<MembershipChange> {
        let change = MembershipChange::Removed { id: before.id };
        let seen = Some(before.revision);
        let fits = self.follow_objects(change, None, seen, Some(&mut before), None);
        fits.then_some(change)
    }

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

impl MemoryStore {
    pub(crate) fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        let workers = self.workers.lock();
        workers.rows.get(&id).and_then(Row::kept).cloned()
    }

    pub(crate) fn by_key(&self, key: &str) -> Option<WorkerRow> {
        let workers = self.workers.lock();
        let id = workers.by_key.get(key)?;
        workers.rows.get(id).and_then(Row::kept).cloned()
    }

    #[cfg(feature = "worker-host")]
    pub(crate) fn members(&self) -> Vec<WorkerId> {
        let workers = self.workers.lock();
        let mut members: Vec<WorkerId> = workers.rows.keys().copied().collect();
        members.sort_unstable_by_key(|id| id.0);
        members
    }

    pub(crate) fn revision_and_status(&self, id: WorkerId) -> Option<(u64, WorkerStatus)> {
        let workers = self.workers.lock();
        let held = workers.rows.get(&id)?;
        Some((held.revision(), held.status()))
    }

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

    /// With a journal, the position and kept rows must describe the same write.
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

#[test]
fn a_members_entry_is_two_words() {
    assert_eq!(size_of::<Row>(), 16);
}

fn asked(store: &MemoryStore, now: Instant) -> usize {
    let files = 0..store.files.len();
    files
        .filter(|&at| matches!(store.sweep_in_steps(at, now, || false), (true, None)))
        .count()
}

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

#[cfg(debug_assertions)]
#[test]
fn the_sweep_takes_no_turn_of_a_file_its_first_read_passes() {
    let store = MemoryStore::new().with_decision_slots(4);
    let held = store.every_turn();
    assert!(MemoryStore::expire(&store, Instant::now()).is_empty());
    drop(held);
}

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

/// The sweep records the deadline before checking the host. Once due, it retries each pass
/// until the host settles.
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

/// The first check needs no turn. Taking one for the busy file would block the reply.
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

/// An issue uses this term. The timing check cannot count how often `acting_term` takes the turn.
#[cfg(feature = "controller")]
#[test]
fn a_deciders_read_of_the_term_takes_the_turn_of_its_own_file_alone() {
    let store = MemoryStore::new().with_decision_slots(2);
    MemoryStore::set_term(&store, 3);
    let (answer, answered) = mpsc::channel::<u64>();
    std::thread::scope(|scope| {
        let store = &store;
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

/// A shorter wait could miss a read that answers before the turn it must wait for is dropped.
const WATCHED: Duration = Duration::from_millis(50);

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
        let (go, leave, store) = (go, leave, &store);
        scope.spawn(move || {
            let (first, second) = store.sweep_in_steps(0, due, || {
                yes.send(()).expect("the case waits for the first read");
                goes.recv().expect("the case says when to go on");
                true
            });
            let second = second.map(|turn| turn.is_some());
            answer
                .send((first, second))
                .expect("the case waits for the answer");
        });
        said_yes.recv().expect("the first read saw nobody at work");
        let held = store.files[0].take();
        go.send(()).expect("the sweep waits for the word");
        assert!(
            answered.recv_timeout(WATCHED).is_err(),
            "the second step answered while the case held the turn"
        );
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
    store.hand(&hand, ids[2], gone);
    assert_eq!(booked(), 0);
}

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

#[cfg(feature = "controller")]
fn round_robin(generation: u64) -> AppliedSpec {
    use crate::document::spec::PolicySpec;

    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = generation;
    AppliedSpec::validate(&document).expect("the document validates")
}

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
    let laid = |issues: u8, state: LeaseState| FiledDecode {
        issues,
        ..FiledDecode::laid(side(8, state), None, UNSAID)
    };
    let first = side(7, LeaseState::Chosen);
    let mut decodes = Decodes::default();
    assert!(!decodes.keeps_any(), "no issue kept a side yet");
    decodes.lay(key(1), laid(0, LeaseState::ISSUED));
    let at = decodes.lay(key(2), laid(1, LeaseState::ISSUED));
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "nothing kept yet");

    decodes.keep(at, key(2), (first, Instant::now()));
    assert!(decodes.keeps_any());
    for _ in 0..2 {
        assert_eq!(decodes.replaced_side(at, &key(2)), Some(first));
    }
    assert_eq!(decodes.replaced_side(0, &key(1)), None, "no issue there");

    let ended = LeaseState::Released(ReleaseReason::Abandoned);
    *decodes.get_mut(at, &key(2)).expect("the pair's side") = laid(1, ended);
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "its side ended");
    let dispatched = LeaseState::Dispatched { at: Instant::now() };
    *decodes.get_mut(at, &key(2)).expect("the pair's side") = laid(1, dispatched);
    assert_eq!(decodes.replaced_side(at, &key(2)), Some(first));

    assert!(decodes.take(at, &key(2)).is_some());
    assert_eq!(decodes.lay(key(3), laid(1, LeaseState::ISSUED)), at);
    assert_eq!(decodes.replaced_side(at, &key(3)), None, "another key's");
    assert!(decodes.take(at, &key(3)).is_some());
    assert_eq!(decodes.lay(key(2), laid(0, LeaseState::ISSUED)), at);
    assert_eq!(decodes.replaced_side(at, &key(2)), None, "never issued");
}

#[cfg(feature = "controller")]
#[test]
fn asked_again_falls_back_across_files_and_skips_dispatched_missing_or_busy() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    let notified = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&notified);
    store.tell_through(move |_, _, found, _, by| {
        heard.lock().push((found.record.lease.id, by));
    });
    MemoryStore::set_term(&store, 1);
    let now = Instant::now();
    let gateway = GatewayId(7);
    let issue_on = |slot: u8, request: u64| {
        let _acting = DecisionSlot::new(slot).enter();
        let record = LeaseRecord {
            lease: Lease::default(),
            gateway,
            request,
            target: WorkerId(1),
            picked: PickRecord::default(),
            decode: None,
            untold: false,
            term: 1,
            issued_at: now,
            dispatch_deadline: now + Duration::from_secs(5),
            state: LeaseState::ISSUED,
        };
        store
            .issue_decided(record, |_| {})
            .expect("the lease is filed")
            .id
    };

    let cross_id = issue_on(2, 101);
    let own_id = issue_on(0, 102);
    let dispatched_id = issue_on(3, 103);
    let busy_id = issue_on(1, 104);
    assert!(store.dispatched(gateway, dispatched_id, Dispatch::default(), now));

    let _acting = DecisionSlot::new(0).enter();
    assert!(store.asked_again(gateway, 101));
    assert_eq!(MemoryStore::get(&store, gateway, cross_id), None);
    assert!(store.asked_again(gateway, 102));
    assert_eq!(MemoryStore::get(&store, gateway, own_id), None);
    assert!(!store.asked_again(gateway, 103));
    assert!(MemoryStore::get(&store, gateway, dispatched_id).is_some());
    assert!(!store.asked_again(gateway, 999));
    assert_eq!(
        *notified.lock(),
        [
            (cross_id, Some(DecisionSlot::new(2))),
            (own_id, Some(DecisionSlot::new(0))),
        ]
    );

    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let busy_store = Arc::clone(&store);
    let worker = std::thread::spawn(move || {
        let _slot = DecisionSlot::new(1).enter();
        let _at_work = busy_store.at_work();
        ready_tx.send(()).expect("signal active worker");
        done_rx.recv().expect("wait for release");
    });
    ready_rx.recv().expect("worker entered file 1");
    assert!(!store.asked_again(gateway, 104));
    done_tx.send(()).expect("release worker");
    worker.join().expect("worker exits cleanly");
    assert!(store.asked_again(gateway, 104));
    assert_eq!(MemoryStore::get(&store, gateway, busy_id), None);
    assert_eq!(
        notified.lock().last(),
        Some(&(busy_id, Some(DecisionSlot::new(1))))
    );
}
