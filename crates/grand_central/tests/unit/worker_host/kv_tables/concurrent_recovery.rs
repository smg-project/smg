//! Concurrent overlap lookups alongside gap replay, restarts, and snapshot recovery.

use std::collections::BTreeMap;

use parking_lot::{Condvar, Mutex};

use super::{reference::Reference, *};

const READERS: usize = 2;
const MIN_READS_PER_PHASE: usize = 4;

struct GateState {
    arrived: usize,
    phase: usize,
    target: usize,
    reads: Vec<usize>,
    done: bool,
    aborted: bool,
}

struct PhaseGate {
    state: Mutex<GateState>,
    wake: Condvar,
}

impl PhaseGate {
    fn new(readers: usize) -> Self {
        Self {
            state: Mutex::new(GateState {
                arrived: 0,
                phase: 0,
                target: 0,
                reads: vec![0; readers],
                done: false,
                aborted: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn arrive(&self, parties: usize) -> bool {
        let mut state = self.state.lock();
        state.arrived += 1;
        if state.arrived >= parties {
            self.wake.notify_all();
            return !state.aborted;
        }
        while !state.aborted && state.arrived < parties {
            self.wake.wait(&mut state);
        }
        !state.aborted
    }

    fn current_phase(&self) -> Option<usize> {
        let state = self.state.lock();
        (!state.aborted && !state.done).then_some(state.phase)
    }

    fn mark_read(&self, reader: usize, observed_phase: usize) -> (bool, bool) {
        let mut state = self.state.lock();
        if state.aborted || state.done {
            return (false, false);
        }
        let mut yield_turn = false;
        if observed_phase == state.phase {
            state.reads[reader] += 1;
            if state.target > 0 && state.reads[reader] >= state.target {
                yield_turn = true;
                if state.reads.iter().all(|&count| count >= state.target) {
                    self.wake.notify_all();
                }
            }
        }
        (true, yield_turn)
    }

    fn enter_phase_and_wait(&self, min_reads: usize) -> bool {
        let mut state = self.state.lock();
        if state.aborted {
            return false;
        }
        state.phase += 1;
        state.reads.fill(0);
        state.target = min_reads;
        while !state.aborted && state.reads.iter().any(|&count| count < min_reads) {
            self.wake.wait(&mut state);
        }
        state.target = 0;
        !state.aborted
    }

    fn is_aborted(&self) -> bool {
        self.state.lock().aborted
    }

    fn finish(&self) {
        let mut state = self.state.lock();
        state.done = true;
        self.wake.notify_all();
    }

    fn abort(&self) {
        let mut state = self.state.lock();
        state.aborted = true;
        self.wake.notify_all();
    }
}

struct Phases<'a> {
    gate: &'a PhaseGate,
    count: usize,
}

impl Phases<'_> {
    fn next(&mut self) -> Option<()> {
        self.count += 1;
        self.gate
            .enter_phase_and_wait(MIN_READS_PER_PHASE)
            .then_some(())
    }
}

/// Releases peers waiting on the gate if any scoped thread or spawn fails.
struct ReaderGuard<'a>(&'a PhaseGate);

impl Drop for ReaderGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort();
        }
    }
}

struct WriterGuard<'a>(&'a PhaseGate);

impl Drop for WriterGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort();
        } else {
            self.0.finish();
        }
    }
}

struct ScopeAbortGuard<'a> {
    gate: &'a PhaseGate,
    armed: bool,
}

impl<'a> ScopeAbortGuard<'a> {
    fn new(gate: &'a PhaseGate) -> Self {
        Self { gate, armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for ScopeAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.gate.abort();
        }
    }
}

struct TrackedWorker {
    id: WorkerId,
    rank: u16,
    ref_id: u32,
    cursor: RankCursor,
}

impl TrackedWorker {
    fn new(id: WorkerId, rank: u16, ref_id: u32) -> Self {
        Self {
            id,
            rank,
            ref_id,
            cursor: RankCursor::default(),
        }
    }

    fn drive(
        &mut self,
        store: &Kept,
        reference: &mut ReferenceIndexer,
        facts: BatchFacts,
        events: &[Event],
    ) -> BatchOutcome {
        let outcome = store.drive(self.id, self.rank, facts, events);
        let mut target = Reference::new(reference, self.ref_id);
        let expected = match by_cursor(&mut self.cursor, &mut target, header(facts, events)) {
            Ok(_) => {
                write(&mut target, events);
                BatchOutcome::Applied
            }
            Err(other) => other,
        };
        assert_eq!(outcome, expected);
        outcome
    }

    fn apply_all(
        &mut self,
        store: &Kept,
        reference: &mut ReferenceIndexer,
        facts: BatchFacts,
        events: &[Event],
    ) {
        assert_eq!(
            self.drive(store, reference, facts, events),
            BatchOutcome::Applied
        );
    }

    fn reconnected(&mut self, store: &Kept) {
        store.reconnected(self.id);
        self.cursor.reconnected();
    }

    fn resync(
        &mut self,
        store: &Kept,
        reference: &mut ReferenceIndexer,
        rank: Option<u16>,
        reason: ResyncReason,
    ) {
        store.resync(self.id, rank, reason);
        if reason == ResyncReason::SnapshotAbandoned {
            self.cursor.reset_degraded();
        } else {
            self.cursor.reset();
        }
        reference.apply_cleared(self.ref_id);
    }
}

fn snapshot_chunk(sequence: u64) -> BatchFacts {
    BatchFacts {
        sequence,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
        publisher_incarnation: 0,
    }
}

fn assert_cursor(store: &Kept, id: WorkerId, rank: u16, applied: u64) {
    assert_eq!(
        store.cursor(id, rank),
        Some(KvCursor {
            applied,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
}

fn depth_of(overlaps: &[(WorkerId, u32)], worker: WorkerId) -> Option<u32> {
    overlaps
        .binary_search_by_key(&worker, |&(id, _)| id)
        .ok()
        .map(|idx| overlaps[idx].1)
}

fn assert_overlaps_bounds(
    overlaps: &[(WorkerId, u32)],
    steady: Option<(WorkerId, u32)>,
    active: (WorkerId, u32),
) {
    assert!(
        overlaps.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "duplicate or unsorted overlap entries: {overlaps:?}"
    );
    if let Some((steady_id, expected_depth)) = steady {
        assert_eq!(
            depth_of(overlaps, steady_id),
            Some(expected_depth),
            "unaffected worker {steady_id:?} dropped from expected depth {expected_depth}: {overlaps:?}"
        );
    }
    if let Some(depth) = depth_of(overlaps, active.0) {
        assert!(
            (1..=active.1).contains(&depth),
            "active worker {:?} depth {depth} outside 1..={}",
            active.0,
            active.1
        );
    }
}

fn assert_matches_reference(
    store: &Kept,
    reference: &ReferenceIndexer,
    workers: &[&TrackedWorker],
    prompts: &[Vec<u64>],
) {
    for prompt in prompts {
        let hashes: Vec<ContentHash> = prompt.iter().map(|&content| ContentHash(content)).collect();
        let expected: BTreeMap<WorkerId, u32> = reference
            .find_matches(&hashes)
            .into_iter()
            .map(|(ref_worker, depth)| {
                let worker = workers
                    .iter()
                    .find(|worker| worker.ref_id == ref_worker)
                    .expect("tracked worker");
                (worker.id, depth)
            })
            .collect();
        assert_eq!(
            held(store, MODEL, prompt),
            expected,
            "post-recovery overlaps diverged for prompt {prompt:?}"
        );
    }
    for worker in workers {
        assert_eq!(
            store.indexed_blocks(worker.id, worker.rank),
            reference.worker_block_count(worker.ref_id),
            "indexed block count mismatch for rank {}",
            worker.rank
        );
    }
}

fn run_reader_loop(gate: &PhaseGate, reader_idx: usize, parties: usize, mut probe: impl FnMut()) {
    let _guard = ReaderGuard(gate);
    if !gate.arrive(parties) {
        return;
    }
    while let Some(phase) = gate.current_phase() {
        probe();
        let (keep_going, yield_turn) = gate.mark_read(reader_idx, phase);
        if !keep_going {
            break;
        }
        if yield_turn {
            std::thread::yield_now();
        }
    }
}

fn run_scoped_phases(
    probe: &(impl Fn() + Sync),
    write: impl FnOnce(&mut Phases<'_>) -> Option<()> + Send,
) {
    let gate = PhaseGate::new(READERS);
    let parties = READERS + 1;
    let (completed, phases) = std::thread::scope(|scope| {
        let scope_guard = ScopeAbortGuard::new(&gate);
        let mut readers = Vec::with_capacity(READERS);
        for reader_idx in 0..READERS {
            let gate = &gate;
            readers.push(scope.spawn(move || run_reader_loop(gate, reader_idx, parties, probe)));
        }
        let writer = scope.spawn(|| {
            let _guard = WriterGuard(&gate);
            if !gate.arrive(parties) {
                return (false, 0);
            }
            let mut phases = Phases {
                gate: &gate,
                count: 0,
            };
            let completed = write(&mut phases).is_some();
            (completed, phases.count)
        });
        let result = writer.join().expect("writer finished");
        for handle in readers {
            handle.join().expect("reader finished");
        }
        scope_guard.disarm();
        result
    });

    assert!(!gate.is_aborted());
    assert!(completed);
    assert!(phases > 0);
}

#[test]
fn overlaps_stay_live_and_bounded_during_gap_replay_bursts() {
    const ROUNDS: u64 = 6;
    const SHARED: [u64; 4] = [10, 11, 12, 13];
    const SIBLING_PROMPT: [u64; 6] = [10, 11, 12, 13, 14, 15];

    let round_prompt = |round: u64| {
        let base = 100 + round * 10;
        vec![10, 11, 12, 13, base, base + 1, base + 2, base + 3]
    };

    let store = Kept::new();
    let mut affected = TrackedWorker::new(admitted(&store, "affected"), 0, 0);
    let mut sibling = TrackedWorker::new(admitted(&store, "sibling"), 0, 1);
    let mut reference = ReferenceIndexer::new();

    let sib_events = stored(None, &chain(&SIBLING_PROMPT));
    sibling.apply_all(&store, &mut reference, batch(1), &sib_events);

    let initial_full = chain(&round_prompt(0));
    let head = stored(None, &initial_full[..4]);
    let tail = stored(Some(initial_full[3].seq_hash), &initial_full[4..]);
    affected.apply_all(&store, &mut reference, batch(1), &head);
    affected.apply_all(&store, &mut reference, batch(2), &tail);

    let (affected_id, sibling_id) = (affected.id, sibling.id);
    let final_prompt = round_prompt(ROUNDS);
    let mut current_tail = initial_full[4..].to_vec();
    let mut sequence = 2u64;

    run_scoped_phases(
        &|| {
            let sib = store.kv().overlaps(MODEL, &SIBLING_PROMPT);
            assert_overlaps_bounds(&sib, Some((sibling_id, 6)), (affected_id, 4));
            let shared = store.kv().overlaps(MODEL, &SHARED);
            assert_overlaps_bounds(&shared, Some((sibling_id, 4)), (affected_id, 4));
            assert_eq!(
                depth_of(&shared, affected_id),
                Some(4),
                "affected lost untouched SHARED prefix during gap replay: {shared:?}"
            );
            let active = store.kv().overlaps(MODEL, &final_prompt);
            assert_overlaps_bounds(&active, Some((sibling_id, 4)), (affected_id, 8));
        },
        |phases| {
            for round in 1..=ROUNDS {
                let next_full = chain(&round_prompt(round));
                let gap_received = sequence + 6;
                let probe = stored(Some(next_full[6].seq_hash), &next_full[7..8]);
                assert_eq!(
                    affected.drive(&store, &mut reference, batch(gap_received), &probe),
                    BatchOutcome::Gap {
                        expected: sequence + 1,
                        received: gap_received,
                    }
                );
                assert!(store.cursor(affected_id, 0).expect("heard").replay_pending);
                phases.next()?;

                let evict_late =
                    Event::Removed(vec![current_tail[2].seq_hash, current_tail[3].seq_hash]);
                let evict_early =
                    Event::Removed(vec![current_tail[0].seq_hash, current_tail[1].seq_hash]);
                affected.apply_all(&store, &mut reference, batch(sequence + 1), &[evict_late]);
                affected.apply_all(&store, &mut reference, batch(sequence + 2), &[evict_early]);
                assert_eq!(
                    affected.drive(&store, &mut reference, batch(sequence + 2), &[]),
                    BatchOutcome::Skipped
                );

                for offset in 0..4usize {
                    let parent = next_full[3 + offset].seq_hash;
                    let one = stored(Some(parent), &next_full[4 + offset..5 + offset]);
                    affected.apply_all(
                        &store,
                        &mut reference,
                        batch(sequence + 3 + offset as u64),
                        &one,
                    );
                }
                sequence = gap_received;
                current_tail = next_full[4..].to_vec();
                phases.next()?;
            }
            Some(())
        },
    );

    assert_cursor(&store, affected_id, 0, sequence);

    let mut prompts = vec![SIBLING_PROMPT.to_vec(), SHARED.to_vec()];
    for round in 0..=ROUNDS {
        prompts.push(round_prompt(round));
    }
    assert_matches_reference(&store, &reference, &[&affected, &sibling], &prompts);
}

#[test]
fn overlaps_stay_live_and_bounded_during_publisher_restarts() {
    const ROUNDS: u64 = 6;
    const SHARED: [u64; 4] = [30, 31, 32, 33];
    const SIBLING_PROMPT: [u64; 6] = [30, 31, 32, 33, 34, 35];

    let inc_prompt = |inc: u64| {
        let base = 300 + inc * 10;
        vec![30, 31, 32, 33, base, base + 1, base + 2, base + 3]
    };
    let inc_disjoint = |inc: u64| {
        let base = 400 + inc * 10;
        vec![base, base + 1]
    };

    let store = Kept::new();
    let mut affected = TrackedWorker::new(admitted(&store, "affected"), 0, 0);
    let mut sibling = TrackedWorker::new(admitted(&store, "sibling"), 0, 1);
    let mut reference = ReferenceIndexer::new();

    let sib_events = stored(None, &chain(&SIBLING_PROMPT));
    sibling.apply_all(&store, &mut reference, batch(1), &sib_events);

    let seed_full = chain(&inc_prompt(0));
    affected.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &seed_full[..4]),
    );
    for offset in 0..4usize {
        let one = stored(
            Some(seed_full[3 + offset].seq_hash),
            &seed_full[4 + offset..5 + offset],
        );
        affected.apply_all(&store, &mut reference, batch(2 + offset as u64), &one);
    }
    let seed_disjoint = stored(None, &chain(&inc_disjoint(0)));
    affected.apply_all(&store, &mut reference, batch(6), &seed_disjoint);

    let (affected_id, sibling_id) = (affected.id, sibling.id);
    let first_prompt = inc_prompt(0);
    let final_prompt = inc_prompt(ROUNDS);
    let final_disjoint = inc_disjoint(ROUNDS);

    run_scoped_phases(
        &|| {
            let sib = store.kv().overlaps(MODEL, &SIBLING_PROMPT);
            assert_overlaps_bounds(&sib, Some((sibling_id, 6)), (affected_id, 4));
            let shared = store.kv().overlaps(MODEL, &SHARED);
            assert_overlaps_bounds(&shared, Some((sibling_id, 4)), (affected_id, 4));
            let old = store.kv().overlaps(MODEL, &first_prompt);
            assert_overlaps_bounds(&old, Some((sibling_id, 4)), (affected_id, 8));
            let fresh = store.kv().overlaps(MODEL, &final_prompt);
            assert_overlaps_bounds(&fresh, Some((sibling_id, 4)), (affected_id, 8));
            let disjoint = store.kv().overlaps(MODEL, &final_disjoint);
            assert_overlaps_bounds(&disjoint, None, (affected_id, 2));
        },
        |phases| {
            for inc in 1..=ROUNDS {
                let full = chain(&inc_prompt(inc));
                if inc % 2 == 1 {
                    affected.reconnected(&store);
                    let head = stored(None, &full[..4]);
                    affected.apply_all(&store, &mut reference, batch(2), &head);
                } else {
                    let restart_events = vec![
                        Event::Cleared,
                        Event::Stored {
                            parent: None,
                            blocks: full[..4].to_vec(),
                        },
                    ];
                    affected.apply_all(&store, &mut reference, batch(2), &restart_events);
                }
                assert_eq!(store.indexed_blocks(affected_id, 0), 4);
                assert_eq!(held(&store, MODEL, &inc_disjoint(inc - 1)), BTreeMap::new());
                phases.next()?;

                for offset in 0..4usize {
                    let one = stored(
                        Some(full[3 + offset].seq_hash),
                        &full[4 + offset..5 + offset],
                    );
                    affected.apply_all(&store, &mut reference, batch(3 + offset as u64), &one);
                }
                let disjoint = stored(None, &chain(&inc_disjoint(inc)));
                affected.apply_all(&store, &mut reference, batch(7), &disjoint);
                phases.next()?;
            }
            Some(())
        },
    );

    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), ROUNDS);
    assert_cursor(&store, affected_id, 0, 7);

    for stale in 0..ROUNDS {
        assert_eq!(held(&store, MODEL, &inc_disjoint(stale)), BTreeMap::new());
    }
    let mut prompts = vec![SIBLING_PROMPT.to_vec(), SHARED.to_vec()];
    for inc in 0..=ROUNDS {
        prompts.push(inc_prompt(inc));
        prompts.push(inc_disjoint(inc));
    }
    assert_matches_reference(&store, &reference, &[&affected, &sibling], &prompts);
}

#[test]
fn overlaps_keep_rank_zero_intact_during_single_dp_rank_restarts() {
    const ROUNDS: u64 = 6;
    const RANK0_SHARED: [u64; 6] = [50, 51, 52, 53, 54, 55];
    const RANK0_OWN: [u64; 4] = [60, 61, 62, 63];
    const RANK0_EXTRA: [u64; 2] = [64, 65];

    let rank1_prompt = |inc: u64| {
        let base = 500 + inc * 10;
        vec![50, 51, 52, 53, base, base + 1, base + 2]
    };
    let rank1_own = |inc: u64| {
        let base = 600 + inc * 10;
        vec![base, base + 1]
    };

    let store = Kept::new();
    let mut rank0 = TrackedWorker::new(store.upsert(ranked("dp", 0, 2)).id(), 0, 0);
    let mut rank1 = TrackedWorker::new(store.upsert(ranked("dp", 1, 2)).id(), 1, 1);
    let mut reference = ReferenceIndexer::new();

    rank0.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &chain(&RANK0_SHARED)),
    );
    rank0.apply_all(
        &store,
        &mut reference,
        batch(2),
        &stored(None, &chain(&RANK0_OWN)),
    );

    let seed_r1 = chain(&rank1_prompt(0));
    rank1.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &seed_r1[..4]),
    );
    for offset in 0..3usize {
        let one = stored(
            Some(seed_r1[3 + offset].seq_hash),
            &seed_r1[4 + offset..5 + offset],
        );
        rank1.apply_all(&store, &mut reference, batch(2 + offset as u64), &one);
    }
    let seed_own = stored(None, &chain(&rank1_own(0)));
    rank1.apply_all(&store, &mut reference, batch(5), &seed_own);

    let (rank0_id, rank1_id) = (rank0.id, rank1.id);
    let final_r1_prompt = rank1_prompt(ROUNDS);
    let final_r1_own = rank1_own(ROUNDS);

    run_scoped_phases(
        &|| {
            let shared = store.kv().overlaps(MODEL, &RANK0_SHARED);
            assert_overlaps_bounds(&shared, Some((rank0_id, 6)), (rank1_id, 4));
            let own0 = store.kv().overlaps(MODEL, &RANK0_OWN);
            assert_eq!(own0, [(rank0_id, 4)], "only rank 0 holds RANK0_OWN");
            let active = store.kv().overlaps(MODEL, &final_r1_prompt);
            assert_overlaps_bounds(&active, Some((rank0_id, 4)), (rank1_id, 7));
            let own1 = store.kv().overlaps(MODEL, &final_r1_own);
            assert_overlaps_bounds(&own1, None, (rank1_id, 2));
        },
        |phases| {
            for inc in 1..=ROUNDS {
                assert_eq!(
                    store.drive(rank0_id, 1, batch(1), &stored(None, &chain(&[999]))),
                    BatchOutcome::Skipped
                );
                let full = chain(&rank1_prompt(inc));
                let head = stored(None, &full[..4]);
                if inc % 2 == 1 {
                    if inc == 1 {
                        rank0.reconnected(&store);
                    }
                    rank1.reconnected(&store);
                    rank1.apply_all(&store, &mut reference, batch(2), &head);
                    if inc == 1 {
                        rank0.apply_all(
                            &store,
                            &mut reference,
                            batch(3),
                            &stored(None, &chain(&RANK0_EXTRA)),
                        );
                        assert_eq!(store.indexed_blocks(rank0_id, 0), 12);
                        assert_cursor(&store, rank0_id, 0, 3);
                    }
                } else {
                    rank1.resync(&store, &mut reference, Some(1), ResyncReason::OutOfRange);
                    phases.next()?;
                    rank1.apply_all(&store, &mut reference, batch(2), &head);
                }
                assert_eq!(store.indexed_blocks(rank1_id, 1), 4);
                assert_eq!(held(&store, MODEL, &rank1_own(inc - 1)), BTreeMap::new());
                phases.next()?;

                for offset in 0..3usize {
                    let one = stored(
                        Some(full[3 + offset].seq_hash),
                        &full[4 + offset..5 + offset],
                    );
                    rank1.apply_all(&store, &mut reference, batch(3 + offset as u64), &one);
                }
                let own = stored(None, &chain(&rank1_own(inc)));
                rank1.apply_all(&store, &mut reference, batch(6), &own);
                phases.next()?;
            }
            Some(())
        },
    );

    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), ROUNDS / 2);
    assert_eq!(store.resyncs(ResyncReason::OutOfRange), ROUNDS / 2);
    assert_cursor(&store, rank0_id, 0, 3);
    assert_cursor(&store, rank1_id, 1, 6);
    assert_eq!(store.indexed_blocks(rank0_id, 0), 12);
    for stale in 0..ROUNDS {
        assert_eq!(held(&store, MODEL, &rank1_own(stale)), BTreeMap::new());
    }

    let mut prompts = vec![
        RANK0_SHARED.to_vec(),
        RANK0_OWN.to_vec(),
        RANK0_EXTRA.to_vec(),
    ];
    for inc in 0..=ROUNDS {
        prompts.push(rank1_prompt(inc));
        prompts.push(rank1_own(inc));
    }
    assert_matches_reference(&store, &reference, &[&rank0, &rank1], &prompts);
}

#[test]
fn overlaps_stay_live_across_abandoned_and_retried_multi_chunk_snapshots() {
    const ROUNDS: u64 = 4;
    const SHARED: [u64; 4] = [70, 71, 72, 73];
    const SIBLING_PROMPT: [u64; 6] = [70, 71, 72, 73, 74, 75];

    let abandoned_shared = |round: u64| {
        let base = 700 + round * 20;
        vec![70, 71, 72, 73, base, base + 1]
    };
    let abandoned_only = |round: u64| {
        let base = 710 + round * 20;
        vec![base, base + 1]
    };
    let recovery_chain = |round: u64| {
        let base = 800 + round * 20;
        vec![70, 71, 72, 73, base, base + 1, base + 2, base + 3, base + 4]
    };
    let recovery_branch = |round: u64| {
        let base = 810 + round * 20;
        vec![base, base + 1]
    };

    let store = Kept::new();
    let mut affected = TrackedWorker::new(admitted(&store, "affected"), 0, 0);
    let mut sibling = TrackedWorker::new(admitted(&store, "sibling"), 0, 1);
    let mut reference = ReferenceIndexer::new();

    sibling.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &chain(&SIBLING_PROMPT)),
    );
    affected.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &chain(&[70, 71, 72, 73, 790, 791])),
    );

    let (affected_id, sibling_id) = (affected.id, sibling.id);
    let final_abandoned = abandoned_only(ROUNDS);
    let final_recovery = recovery_chain(ROUNDS);

    run_scoped_phases(
        &|| {
            let sib = store.kv().overlaps(MODEL, &SIBLING_PROMPT);
            assert_overlaps_bounds(&sib, Some((sibling_id, 6)), (affected_id, 4));
            let shared = store.kv().overlaps(MODEL, &SHARED);
            assert_overlaps_bounds(&shared, Some((sibling_id, 4)), (affected_id, 4));
            let stale = store.kv().overlaps(MODEL, &final_abandoned);
            assert_overlaps_bounds(&stale, None, (affected_id, 2));
            let fresh = store.kv().overlaps(MODEL, &final_recovery);
            assert_overlaps_bounds(&fresh, Some((sibling_id, 4)), (affected_id, 9));
        },
        |phases| {
            for round in 1..=ROUNDS {
                affected.resync(&store, &mut reference, None, ResyncReason::Snapshot);
                let partial_seq = round * 100;
                let partial_events = vec![
                    Event::Cleared,
                    Event::Stored {
                        parent: None,
                        blocks: chain(&abandoned_shared(round)),
                    },
                    Event::Stored {
                        parent: None,
                        blocks: chain(&abandoned_only(round)),
                    },
                ];
                affected.apply_all(
                    &store,
                    &mut reference,
                    snapshot_chunk(partial_seq),
                    &partial_events,
                );
                assert_cursor(&store, affected_id, 0, partial_seq);
                phases.next()?;

                affected.resync(
                    &store,
                    &mut reference,
                    Some(0),
                    ResyncReason::SnapshotAbandoned,
                );
                assert_eq!(store.cursor(affected_id, 0), Some(ABANDONED_CURSOR));
                assert_eq!(store.indexed_blocks(affected_id, 0), 0);
                phases.next()?;

                affected.resync(&store, &mut reference, None, ResyncReason::Snapshot);
                assert_eq!(store.indexed_blocks(affected_id, 0), 0);
                phases.next()?;

                let full = chain(&recovery_chain(round));
                let branch = chain(&recovery_branch(round));
                let stamp = round * 100 + 50;
                let chunk0 = vec![
                    Event::Cleared,
                    Event::Stored {
                        parent: None,
                        blocks: full[..4].to_vec(),
                    },
                ];
                affected.apply_all(&store, &mut reference, snapshot_chunk(stamp), &chunk0);
                assert_cursor(&store, affected_id, 0, stamp);
                phases.next()?;

                affected.apply_all(
                    &store,
                    &mut reference,
                    snapshot_chunk(stamp + 1),
                    &stored(Some(full[3].seq_hash), &full[4..6]),
                );
                assert_cursor(&store, affected_id, 0, stamp + 1);
                phases.next()?;

                let chunk2 = vec![
                    Event::Stored {
                        parent: Some(full[5].seq_hash),
                        blocks: full[6..8].to_vec(),
                    },
                    Event::Stored {
                        parent: None,
                        blocks: branch.clone(),
                    },
                ];
                affected.apply_all(&store, &mut reference, snapshot_chunk(stamp + 2), &chunk2);
                assert_cursor(&store, affected_id, 0, stamp + 2);
                phases.next()?;

                let live = vec![
                    Event::Stored {
                        parent: Some(full[7].seq_hash),
                        blocks: full[8..9].to_vec(),
                    },
                    Event::Removed(vec![branch[1].seq_hash]),
                ];
                affected.apply_all(&store, &mut reference, batch(stamp + 3), &live);
                assert_cursor(&store, affected_id, 0, stamp + 3);
                phases.next()?;
            }
            Some(())
        },
    );

    assert_eq!(store.resyncs(ResyncReason::SnapshotAbandoned), ROUNDS);
    assert_eq!(store.resyncs(ResyncReason::Snapshot), ROUNDS * 2);
    assert_cursor(&store, affected_id, 0, ROUNDS * 100 + 53);

    let mut prompts = vec![SIBLING_PROMPT.to_vec(), SHARED.to_vec()];
    for round in 1..=ROUNDS {
        assert_eq!(held(&store, MODEL, &abandoned_only(round)), BTreeMap::new());
        prompts.push(abandoned_shared(round));
        prompts.push(abandoned_only(round));
        prompts.push(recovery_chain(round));
        prompts.push(recovery_branch(round));
    }
    assert_matches_reference(&store, &reference, &[&affected, &sibling], &prompts);
}

#[test]
fn overlaps_track_exact_depths_across_multi_chunk_snapshot_and_gap_replay() {
    const SHARED: [u64; 3] = [90, 91, 92];
    const SIBLING_PROMPT: [u64; 5] = [90, 91, 92, 93, 94];
    const ABANDONED: [u64; 3] = [950, 951, 952];
    const BRANCH: [u64; 2] = [960, 961];
    const REPLAY_CHAIN: [u64; 15] = [
        90, 91, 92, 901, 902, 903, 904, 905, 906, 907, 908, 911, 912, 913, 914,
    ];

    let store = Kept::new();
    let mut affected = TrackedWorker::new(admitted(&store, "affected"), 0, 0);
    let mut sibling = TrackedWorker::new(admitted(&store, "sibling"), 0, 1);
    let mut reference = ReferenceIndexer::new();

    sibling.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &chain(&SIBLING_PROMPT)),
    );
    affected.apply_all(
        &store,
        &mut reference,
        batch(1),
        &stored(None, &chain(&[90, 91, 92, 940])),
    );

    let (affected_id, sibling_id) = (affected.id, sibling.id);
    let assert_depths = |expected_chain: Option<u32>, expected_branch: Option<u32>| {
        let mut expected_sib = vec![(sibling_id, 5)];
        let mut expected_active = vec![(sibling_id, 3)];
        if let Some(depth) = expected_chain {
            expected_sib.push((affected_id, depth.min(3)));
            expected_active.push((affected_id, depth));
        }
        expected_sib.sort_unstable();
        expected_active.sort_unstable();
        assert_eq!(store.kv().overlaps(MODEL, &SIBLING_PROMPT), expected_sib);
        assert_eq!(store.kv().overlaps(MODEL, &REPLAY_CHAIN), expected_active);
        let expected_branch_overlaps: Vec<_> = expected_branch
            .into_iter()
            .map(|depth| (affected_id, depth))
            .collect();
        assert_eq!(
            store.kv().overlaps(MODEL, &BRANCH),
            expected_branch_overlaps
        );
    };

    assert_depths(Some(3), None);

    let full = chain(&REPLAY_CHAIN);
    let branch = chain(&BRANCH);

    affected.resync(&store, &mut reference, None, ResyncReason::Snapshot);
    assert_depths(None, None);

    let abandoned_chunk = vec![
        Event::Cleared,
        Event::Stored {
            parent: None,
            blocks: chain(&ABANDONED),
        },
    ];
    affected.apply_all(&store, &mut reference, snapshot_chunk(50), &abandoned_chunk);
    assert_cursor(&store, affected_id, 0, 50);
    assert_eq!(store.kv().overlaps(MODEL, &ABANDONED), [(affected_id, 3)]);
    assert_depths(None, None);

    affected.resync(
        &store,
        &mut reference,
        Some(0),
        ResyncReason::SnapshotAbandoned,
    );
    assert_eq!(store.cursor(affected_id, 0), Some(ABANDONED_CURSOR));
    assert_eq!(store.kv().overlaps(MODEL, &ABANDONED), []);
    assert_depths(None, None);

    affected.resync(&store, &mut reference, None, ResyncReason::Snapshot);
    assert_eq!(store.kv().overlaps(MODEL, &ABANDONED), []);
    assert_depths(None, None);

    let stamp = 92u64;
    let chunk0 = vec![
        Event::Cleared,
        Event::Stored {
            parent: None,
            blocks: full[..3].to_vec(),
        },
        Event::Stored {
            parent: None,
            blocks: branch.clone(),
        },
    ];
    affected.apply_all(&store, &mut reference, snapshot_chunk(stamp), &chunk0);
    assert_cursor(&store, affected_id, 0, stamp);
    assert_depths(Some(3), Some(2));

    for idx in 3..11usize {
        let seq = stamp + (idx - 2) as u64;
        let one = stored(Some(full[idx - 1].seq_hash), &full[idx..idx + 1]);
        affected.apply_all(&store, &mut reference, snapshot_chunk(seq), &one);
        assert_cursor(&store, affected_id, 0, seq);
        assert_depths(Some((idx + 1) as u32), Some(2));
    }
    assert_cursor(&store, affected_id, 0, 100);
    assert_eq!(store.indexed_blocks(affected_id, 0), 13);

    let probe = stored(Some(full[13].seq_hash), &full[14..15]);
    assert_eq!(
        affected.drive(&store, &mut reference, batch(106), &probe),
        BatchOutcome::Gap {
            expected: 101,
            received: 106,
        }
    );
    assert!(store.cursor(affected_id, 0).expect("heard").replay_pending);
    assert_depths(Some(11), Some(2));

    let evict_root = [Event::Removed(vec![branch[0].seq_hash])];
    affected.apply_all(&store, &mut reference, batch(101), &evict_root);
    assert_cursor(&store, affected_id, 0, 101);
    assert_depths(Some(11), None);
    assert_eq!(store.indexed_blocks(affected_id, 0), 12);

    let evict_leaf = [Event::Removed(vec![branch[1].seq_hash])];
    affected.apply_all(&store, &mut reference, batch(102), &evict_leaf);
    assert_cursor(&store, affected_id, 0, 102);
    assert_depths(Some(11), None);
    assert_eq!(store.indexed_blocks(affected_id, 0), 11);

    for offset in 0..3usize {
        let idx = 11 + offset;
        let seq = 103 + offset as u64;
        let one = stored(Some(full[idx - 1].seq_hash), &full[idx..idx + 1]);
        affected.apply_all(&store, &mut reference, batch(seq), &one);
        assert_cursor(&store, affected_id, 0, seq);
        assert_depths(Some((idx + 1) as u32), None);
    }

    affected.apply_all(&store, &mut reference, batch(106), &probe);
    assert_cursor(&store, affected_id, 0, 106);
    assert_depths(Some(15), None);
    assert_eq!(store.indexed_blocks(affected_id, 0), 15);

    assert_eq!(held(&store, MODEL, &ABANDONED), BTreeMap::new());
    assert_eq!(held(&store, MODEL, &BRANCH), BTreeMap::new());
    assert_matches_reference(
        &store,
        &reference,
        &[&affected, &sibling],
        &[
            SIBLING_PROMPT.to_vec(),
            SHARED.to_vec(),
            ABANDONED.to_vec(),
            BRANCH.to_vec(),
            REPLAY_CHAIN.to_vec(),
        ],
    );
}
