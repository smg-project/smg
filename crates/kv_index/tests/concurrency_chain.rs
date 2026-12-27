#![expect(clippy::expect_used)]

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use kv_index::{
    ChainBlockMap, ContentHash, ReferenceIndexer, SequenceHash, ShardedChainIndex, StoredBlock,
};

mod common;
use common::{blocks_of, content, Rng};

fn pool(rng: &mut Rng) -> Vec<Vec<ContentHash>> {
    let mut chains: Vec<Vec<ContentHash>> = Vec::new();
    let mut stream = 1u64;
    for _ in 0..6 {
        stream += 1;
        let prompt: Vec<ContentHash> = (0..rng.range(8, 40)).map(|p| content(stream, p)).collect();
        for _ in 0..12 {
            let base = if chains.is_empty() || rng.below(3) == 0 {
                prompt.clone()
            } else {
                let parent = &chains[chains.len() - 1 - rng.below(chains.len().min(12))];
                parent[..rng.range(1, parent.len())].to_vec()
            };
            stream += 1;
            let mut chain = base;
            chain.extend((0..rng.range(1, 24)).map(|p| content(stream, p)));
            chains.push(chain);
        }
    }
    chains
}

enum Event {
    Stored {
        blocks: Vec<StoredBlock>,
        parent: Option<SequenceHash>,
    },
    Removed(Vec<SequenceHash>),
    Cleared,
    WorkerRemoved,
}

struct Logged {
    seq: u64,
    worker: u32,
    event: Event,
}

struct Lane<'a> {
    index: &'a ShardedChainIndex,
    pool: &'a [Vec<ContentHash>],
    clock: &'a AtomicU64,
    worker: u32,
    name_counter: u64,
    lane: usize,
    map: ChainBlockMap,
    rng: Rng,
    log: Vec<Logged>,
    steps: u32,
}

impl Lane<'_> {
    fn check_count(&self, when: &str) {
        let credited = self.index.worker_block_count(self.worker);
        assert!(
            credited == self.map.len(),
            "lane {} worker {} step {}: the index credits {credited} blocks, the lane map names {} ({when})",
            self.lane,
            self.worker,
            self.steps,
            self.map.len()
        );
    }

    fn record(&mut self, event: Event) {
        let seq = self.clock.fetch_add(1, Ordering::Relaxed);
        self.record_at(seq, event);
    }

    fn record_at(&mut self, seq: u64, event: Event) {
        self.log.push(Logged {
            seq,
            worker: self.worker,
            event,
        });
    }

    fn store(&mut self, contents: &[ContentHash]) {
        let blocks = blocks_of(contents);
        let mut known = 0;
        while known < blocks.len()
            && self
                .index
                .is_held(self.worker, &self.map, blocks[known].seq_hash)
        {
            known += 1;
        }
        let start = if known == blocks.len() {
            blocks.len() - 1
        } else {
            known
        };
        let parent = (start > 0).then(|| blocks[start - 1].seq_hash);
        let outcome = self
            .index
            .apply_stored(self.worker, &blocks[start..], parent, &mut self.map);
        assert!(
            outcome.is_ok(),
            "lane {}: store after a held parent failed: {outcome:?}",
            self.lane
        );
        self.record(Event::Stored {
            blocks: blocks[start..].to_vec(),
            parent,
        });
        self.check_count("after a store");
    }

    fn remove_some(&mut self, contents: &[ContentHash]) {
        let blocks = blocks_of(contents);
        let held: Vec<usize> = (0..blocks.len())
            .filter(|&i| {
                self.index
                    .is_held(self.worker, &self.map, blocks[i].seq_hash)
            })
            .collect();
        if held.is_empty() {
            return;
        }
        let from = self.rng.below(held.len());
        let to = match self.rng.below(4) {
            0 => held.len(),
            _ => (from + self.rng.range(1, 3)).min(held.len()),
        };
        let hashes: Vec<SequenceHash> =
            held[from..to].iter().map(|&i| blocks[i].seq_hash).collect();
        self.index
            .apply_removed(self.worker, &hashes, &mut self.map);
        self.record(Event::Removed(hashes));
        self.check_count("after a removal");
    }

    fn step(&mut self) {
        let chain = self.pool[self.rng.below(self.pool.len())].clone();
        self.steps += 1;
        if self.steps.is_multiple_of(97) {
            self.replace_worker();
            return;
        }
        match self.rng.below(1000) {
            0..=549 => {
                let len = if self.rng.below(2) == 0 {
                    chain.len()
                } else {
                    self.rng.range(1, chain.len())
                };
                self.store(&chain[..len]);
            }
            550..=899 => self.remove_some(&chain),
            900..=984 => {
                let cut = self.rng.range(1, chain.len());
                self.store(&chain[..cut]);
                self.store(&chain);
            }
            985..=989 => {
                self.index.apply_cleared(self.worker, &mut self.map);
                self.record(Event::Cleared);
                self.check_count("after a clear");
            }
            _ => self.replace_worker(),
        }
    }

    fn replace_worker(&mut self) {
        let map = std::mem::take(&mut self.map);
        // Sequenced before the removal: another lane may intern the freed slot and store under
        // the same id before this lane gets to record, and the replay must see the removal first.
        let seq = self.clock.fetch_add(1, Ordering::Relaxed);
        self.index.remove_worker(self.worker, map);
        self.record_at(seq, Event::WorkerRemoved);
        self.name_counter += 1;
        let name = format!("lane-{}-{}", self.lane, self.name_counter);
        self.worker = self.index.intern_worker(&name).expect("worker slot");
        self.check_count("after a worker replacement");
    }
}

fn scores(
    index: &ShardedChainIndex,
    query: &[ContentHash],
    early_exit: bool,
) -> BTreeMap<u32, u32> {
    index
        .find_matches(query, early_exit)
        .scores
        .into_iter()
        .collect()
}

const READERS: usize = 4;
const DEADLINE: Duration = Duration::from_secs(300);
const PHASE_LANES: u8 = 0;
const PHASE_READERS: u8 = 1;
const PHASE_DONE: u8 = 2;

/// Write straight to stderr: the test harness holds back print-macro output until the test ends,
/// and a report before an abort must come out first.
fn shout(message: &str) {
    let line = format!("{message}\n");
    let _ = std::io::stderr().write_all(line.as_bytes());
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "a non-string panic payload".to_string())
}

#[test]
fn concurrent_lanes_and_readers_end_in_the_reference_state() {
    let lanes = 16usize;
    let steps = std::env::var("KV_INDEX_CONCURRENCY_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000usize);
    let mut rng = Rng::new(20261005);
    let pool = pool(&mut rng);
    let shards = std::env::var("KV_INDEX_CONCURRENCY_SHARDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1usize);
    let index = ShardedChainIndex::new(shards, 64);
    let clock = AtomicU64::new(0);
    let stop = Arc::new(AtomicBool::new(false));
    let logs: Mutex<Vec<Logged>> = Mutex::new(Vec::new());
    let reader_lookups = Arc::new(AtomicU64::new(0));
    let lane_steps: Arc<Vec<AtomicU32>> = Arc::new((0..lanes).map(|_| AtomicU32::new(0)).collect());
    let reader_rounds: Arc<Vec<AtomicU64>> =
        Arc::new((0..READERS).map(|_| AtomicU64::new(0)).collect());
    let phase = Arc::new(AtomicU8::new(PHASE_LANES));
    let watchdog = {
        let (lane_steps, reader_rounds, phase) = (
            Arc::clone(&lane_steps),
            Arc::clone(&reader_rounds),
            Arc::clone(&phase),
        );
        thread::spawn(move || {
            let deadline = Instant::now() + DEADLINE;
            while phase.load(Ordering::Relaxed) != PHASE_DONE {
                if Instant::now() >= deadline {
                    let lane_steps: Vec<u32> = lane_steps
                        .iter()
                        .map(|s| s.load(Ordering::Relaxed))
                        .collect();
                    let reader_rounds: Vec<u64> = reader_rounds
                        .iter()
                        .map(|r| r.load(Ordering::Relaxed))
                        .collect();
                    shout(&format!(
                        "concurrency harness: {} s deadline exceeded in phase {} (0 lanes running, 1 lanes joined and readers stopping); steps per lane {lane_steps:?} of {steps}; rounds per reader {reader_rounds:?}; aborting",
                        DEADLINE.as_secs(),
                        phase.load(Ordering::Relaxed)
                    ));
                    std::process::abort();
                }
                thread::sleep(Duration::from_millis(200));
            }
        })
    };

    thread::scope(|scope| {
        let mut lane_threads = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let (index, pool, clock, logs, lane_steps) =
                (&index, &pool, &clock, &logs, &lane_steps);
            let seed = rng.next();
            lane_threads.push(scope.spawn(move || {
                let worker = index
                    .intern_worker(&format!("lane-{lane}-0"))
                    .expect("worker slot");
                let mut state = Lane {
                    index,
                    pool,
                    clock,
                    worker,
                    name_counter: 0,
                    lane,
                    map: ChainBlockMap::default(),
                    rng: Rng::new(seed),
                    log: Vec::new(),
                    steps: 0,
                };
                for _ in 0..steps {
                    state.step();
                    lane_steps[lane].fetch_add(1, Ordering::Relaxed);
                }
                logs.lock().unwrap().extend(state.log);
            }));
        }
        let mut reader_threads = Vec::with_capacity(READERS);
        for reader in 0..READERS {
            let (index, pool, stop, reader_lookups, reader_rounds) =
                (&index, &pool, &stop, &reader_lookups, &reader_rounds);
            let seed = rng.next() ^ reader as u64;
            reader_threads.push(scope.spawn(move || {
                let mut rng = Rng::new(seed);
                while !stop.load(Ordering::Relaxed) {
                    let chain = &pool[rng.below(pool.len())];
                    let mut query = chain.clone();
                    if rng.below(3) == 0 {
                        let at = rng.below(query.len());
                        query[at] = content(u64::MAX - reader as u64, at);
                    }
                    let full = scores(index, &query, false);
                    for (&worker, &score) in &full {
                        assert!(
                            score as usize <= query.len(),
                            "worker {worker} scored {score} on a {}-block request",
                            query.len()
                        );
                        assert!(score > 0, "worker {worker} reported with score 0");
                    }
                    let early = scores(index, &query, true);
                    assert!(early.values().all(|&score| score == 1));
                    reader_lookups.fetch_add(1, Ordering::Relaxed);
                    reader_rounds[reader].fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        // A lane panic is kept, not raised, until the readers are stopped and joined; raising it
        // early leaves the scope waiting on the readers and shows as a hang.
        let mut first_panic = None;
        for (lane, handle) in lane_threads.into_iter().enumerate() {
            if let Err(payload) = handle.join() {
                shout(&format!(
                    "concurrency harness: lane {lane} panicked: {}",
                    panic_text(payload.as_ref())
                ));
                first_panic.get_or_insert(payload);
            }
        }
        phase.store(PHASE_READERS, Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
        for (reader, handle) in reader_threads.into_iter().enumerate() {
            if let Err(payload) = handle.join() {
                shout(&format!(
                    "concurrency harness: reader {reader} panicked: {}",
                    panic_text(payload.as_ref())
                ));
                first_panic.get_or_insert(payload);
            }
        }
        phase.store(PHASE_DONE, Ordering::Relaxed);
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    });
    watchdog.join().expect("the watchdog thread returned");

    let mut logs = logs.into_inner().unwrap();
    logs.sort_by_key(|entry| entry.seq);
    let mut reference = ReferenceIndexer::new();
    for entry in &logs {
        match &entry.event {
            Event::Stored { blocks, parent } => {
                reference
                    .apply_stored(entry.worker, blocks, *parent)
                    .expect("the lane stored after a held parent");
            }
            Event::Removed(hashes) => reference.apply_removed(entry.worker, hashes),
            Event::Cleared => reference.apply_cleared(entry.worker),
            Event::WorkerRemoved => reference.remove_worker(entry.worker),
        }
    }
    assert!(
        reader_lookups.load(Ordering::Relaxed) > 1000,
        "readers barely ran: {} lookups",
        reader_lookups.load(Ordering::Relaxed)
    );

    // Every engine hash here is a prefix hash of its chain, so a block has one place and no
    // hash ever moves: a moved-hash count is a re-store taken for a move.
    assert_eq!(
        index.stats().moved_hashes,
        0,
        "the index released holdings for hashes it took as moved"
    );
    let produced = index.debug_blocks();
    let expected = reference.blocks();
    let missing: Vec<_> = expected.difference(&produced).take(5).collect();
    let phantom: Vec<_> = produced.difference(&expected).take(5).collect();
    assert!(
        missing.is_empty() && phantom.is_empty(),
        "end state differs after {} events: {} reference blocks, {} index blocks; missing e.g. \
         {missing:?}; phantom e.g. {phantom:?}",
        logs.len(),
        expected.len(),
        produced.len()
    );
    let mut checked = 0;
    for chain in &pool {
        for query in [chain.clone(), chain[..chain.len().div_ceil(2)].to_vec()] {
            assert_eq!(
                scores(&index, &query, false),
                reference.find_matches(&query),
                "lookup differs for a {}-block query",
                query.len()
            );
            checked += 1;
        }
    }
    assert!(checked > 100);
    // Distinct blocks are counted per shard: content held on two shards is stored twice.
    assert_eq!(
        index.entry_count(),
        expected
            .iter()
            .map(|(worker, position, content, prefix)| {
                (
                    ShardedChainIndex::shard_of(*worker),
                    *position,
                    *content,
                    *prefix,
                )
            })
            .collect::<BTreeSet<_>>()
            .len(),
        "distinct block counter"
    );
}

mod chain_split_races {
    //! Concurrent run-split and chain-append invariants of `ChainIndex`.

    use std::{
        collections::BTreeMap,
        hint::spin_loop,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        thread,
    };

    use kv_index::{ChainBlockMap, ChainIndex, ContentHash, ReferenceIndexer, StoredBlock};

    use super::common::{blocks_of, content};

    const SKEWS: &[usize] = &[0, 1, 2, 4, 8, 16, 32, 64, 128, 256];
    const SINGLE_ROUNDS: usize = 320;
    const BATCH_ROUNDS: usize = 40;
    const BATCH_SIZE: usize = 8;
    const CONTENDED_ROUNDS: usize = 160;

    // Atomic reusable barrier that releases waiters on abort so a failing assertion never hangs.
    struct SyncGate {
        parties: usize,
        arrived: AtomicUsize,
        phase: AtomicUsize,
        aborted: AtomicBool,
    }

    impl SyncGate {
        fn new(parties: usize) -> Self {
            Self {
                parties,
                arrived: AtomicUsize::new(0),
                phase: AtomicUsize::new(0),
                aborted: AtomicBool::new(false),
            }
        }

        fn abort(&self) {
            self.aborted.store(true, Ordering::Release);
        }

        fn is_aborted(&self) -> bool {
            self.aborted.load(Ordering::Acquire)
        }

        fn wait(&self) -> bool {
            if self.is_aborted() {
                return false;
            }
            let current = self.phase.load(Ordering::Acquire);
            if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.parties {
                self.arrived.store(0, Ordering::Relaxed);
                self.phase.store(current.wrapping_add(1), Ordering::Release);
                return !self.is_aborted();
            }
            let mut spins = 0u32;
            while self.phase.load(Ordering::Acquire) == current {
                if self.is_aborted() {
                    return false;
                }
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(64) {
                    thread::yield_now();
                } else {
                    spin_loop();
                }
            }
            !self.is_aborted()
        }
    }

    struct AbortOnPanic<'a>(&'a SyncGate);

    impl Drop for AbortOnPanic<'_> {
        fn drop(&mut self) {
            if thread::panicking() {
                self.0.abort();
            }
        }
    }

    struct RoundSync {
        gate: SyncGate,
        writers_left: AtomicUsize,
        split_done: AtomicBool,
        append_done: [AtomicBool; 2],
    }

    impl RoundSync {
        fn new(parties: usize) -> Self {
            Self {
                gate: SyncGate::new(parties),
                writers_left: AtomicUsize::new(0),
                split_done: AtomicBool::new(false),
                append_done: [AtomicBool::new(false), AtomicBool::new(false)],
            }
        }

        fn reset_round(&self) {
            self.split_done.store(false, Ordering::Relaxed);
            self.append_done[0].store(false, Ordering::Relaxed);
            self.append_done[1].store(false, Ordering::Relaxed);
            self.writers_left.store(3, Ordering::Relaxed);
        }
    }

    fn spin_skew(round: usize, slot: usize, slots: usize) {
        let iters = if round % slots == slot {
            SKEWS[(round / slots) % SKEWS.len()]
        } else {
            0
        };
        for _ in 0..iters {
            spin_loop();
        }
    }

    fn scores_of(
        index: &ChainIndex,
        contents: &[ContentHash],
        early_exit: bool,
    ) -> BTreeMap<u32, u32> {
        index
            .find_matches(contents, early_exit)
            .scores
            .into_iter()
            .collect()
    }

    struct SplitAppendCase {
        blocks: Vec<StoredBlock>,
        full_query: Vec<ContentHash>,
        truncated_query: Vec<ContentHash>,
    }

    impl SplitAppendCase {
        fn new(stream: u64) -> Self {
            let full_query = vec![
                content(stream, 0),
                content(stream, 1),
                content(stream, 2),
                content(stream, 3),
                content(stream + 1_000_000, 4),
            ];
            let truncated_query = vec![full_query[0], full_query[1], full_query[4]];
            let blocks = blocks_of(&full_query);
            Self {
                blocks,
                full_query,
                truncated_query,
            }
        }
    }

    struct ContendedCase {
        blocks_c: Vec<StoredBlock>,
        blocks_d: Vec<StoredBlock>,
        full_c: Vec<ContentHash>,
        full_d: Vec<ContentHash>,
        truncated_c: Vec<ContentHash>,
        truncated_d: Vec<ContentHash>,
    }

    impl ContendedCase {
        fn new(stream: u64) -> Self {
            let base = [
                content(stream, 0),
                content(stream, 1),
                content(stream, 2),
                content(stream, 3),
            ];
            let tail_c = content(stream + 2_000_000, 4);
            let tail_d = content(stream + 3_000_000, 4);
            let full_c = vec![base[0], base[1], base[2], base[3], tail_c];
            let full_d = vec![base[0], base[1], base[2], base[3], tail_d];
            let truncated_c = vec![base[0], base[1], tail_c];
            let truncated_d = vec![base[0], base[1], tail_d];
            let blocks_c = blocks_of(&full_c);
            let blocks_d = blocks_of(&full_d);
            Self {
                blocks_c,
                blocks_d,
                full_c,
                full_d,
                truncated_c,
                truncated_d,
            }
        }
    }

    fn assert_split_append_case(
        index: &ChainIndex,
        case: &SplitAppendCase,
        w0: u32,
        w1: u32,
        label: &str,
    ) {
        let truncated = scores_of(index, &case.truncated_query, false);
        assert_ne!(
            truncated.get(&w1),
            Some(&3),
            "{label}: appended block attached at the split offset instead of behind block 3"
        );
        assert_eq!(
            truncated,
            BTreeMap::from([(w0, 1), (w1, 2)]),
            "{label}: truncated query scores"
        );
        assert_eq!(
            scores_of(index, &case.full_query, false),
            BTreeMap::from([(w0, 1), (w1, 5)]),
            "{label}: full chain scores"
        );
    }

    fn assert_valid_truncated(
        scores: &BTreeMap<u32, u32>,
        [w0, w1, w2, w3, w4, w5]: [u32; 6],
        split_done: bool,
        round: usize,
        label: &str,
    ) {
        assert_eq!(
            scores.len(),
            6,
            "round {round} {label}: all workers present"
        );
        if split_done {
            assert_eq!(
                scores.get(&w0),
                Some(&1),
                "round {round} {label}: completed split regressed splitter score"
            );
        } else {
            assert!(
                matches!(scores.get(&w0), Some(1 | 2)),
                "round {round} {label}: unexpected splitter score {:?}",
                scores.get(&w0)
            );
        }
        assert_ne!(
            scores.get(&w1),
            Some(&3),
            "round {round} {label}: worker 1 tail attached at truncated run end"
        );
        assert_ne!(
            scores.get(&w2),
            Some(&3),
            "round {round} {label}: worker 2 tail attached at truncated run end"
        );
        assert_eq!(scores.get(&w1), Some(&2), "round {round} {label}: w1");
        assert_eq!(scores.get(&w2), Some(&2), "round {round} {label}: w2");
        assert_eq!(scores.get(&w3), Some(&1), "round {round} {label}: w3");
        assert_eq!(scores.get(&w4), Some(&2), "round {round} {label}: w4");
        assert_eq!(scores.get(&w5), Some(&2), "round {round} {label}: w5");
    }

    fn assert_valid_full(
        scores: &BTreeMap<u32, u32>,
        [splitter, tail_owner, other_appender, w3, w4, w5]: [u32; 6],
        split_done: bool,
        tail_done: bool,
        round: usize,
        label: &str,
    ) {
        assert_eq!(
            scores.len(),
            6,
            "round {round} {label}: all workers present"
        );
        if split_done {
            assert_eq!(
                scores.get(&splitter),
                Some(&1),
                "round {round} {label}: completed split regressed splitter score"
            );
        } else {
            assert!(
                matches!(scores.get(&splitter), Some(1 | 4)),
                "round {round} {label}: unexpected splitter score {:?}",
                scores.get(&splitter)
            );
        }
        if tail_done {
            assert_eq!(
                scores.get(&tail_owner),
                Some(&5),
                "round {round} {label}: completed append regressed tail owner score"
            );
        } else {
            assert!(
                matches!(scores.get(&tail_owner), Some(4 | 5)),
                "round {round} {label}: unexpected tail owner score {:?}",
                scores.get(&tail_owner)
            );
        }
        assert_eq!(
            scores.get(&other_appender),
            Some(&4),
            "round {round} {label}: other appender"
        );
        assert_eq!(scores.get(&w3), Some(&1), "round {round} {label}: w3");
        assert_eq!(scores.get(&w4), Some(&2), "round {round} {label}: w4");
        assert_eq!(scores.get(&w5), Some(&3), "round {round} {label}: w5");
    }

    fn build_contended_reference(workers: [u32; 6], case: &ContendedCase) -> ReferenceIndexer {
        let [w0, w1, w2, w3, w4, w5] = workers;
        let mut reference = ReferenceIndexer::new();
        reference
            .apply_stored(w0, &case.blocks_c[..4], None)
            .expect("reference stores w0 base chain");
        reference.apply_removed(w0, &[case.blocks_c[1].seq_hash]);
        reference
            .apply_stored(w1, &case.blocks_c[..4], None)
            .expect("reference stores w1 base chain");
        reference
            .apply_stored(w1, &case.blocks_c[4..5], Some(case.blocks_c[3].seq_hash))
            .expect("reference appends w1 tail");
        reference
            .apply_stored(w2, &case.blocks_d[..4], None)
            .expect("reference stores w2 base chain");
        reference
            .apply_stored(w2, &case.blocks_d[4..5], Some(case.blocks_d[3].seq_hash))
            .expect("reference appends w2 tail");
        reference
            .apply_stored(w3, &case.blocks_c[..1], None)
            .expect("reference stores w3 prefix");
        reference
            .apply_stored(w4, &case.blocks_c[..2], None)
            .expect("reference stores w4 prefix");
        reference
            .apply_stored(w5, &case.blocks_c[..3], None)
            .expect("reference stores w5 prefix");
        reference
    }

    fn run_contended_appender(
        index: &ChainIndex,
        sync: &RoundSync,
        worker: u32,
        appender_slot: usize,
        cases: &[ContendedCase],
        pick_blocks: fn(&ContendedCase) -> &[StoredBlock],
    ) {
        let _guard = AbortOnPanic(&sync.gate);
        let mut map = ChainBlockMap::default();
        for (round, case) in cases.iter().enumerate() {
            let blocks = pick_blocks(case);
            if !sync.gate.wait() {
                return;
            }
            index
                .apply_stored(worker, &blocks[..4], None, &mut map)
                .expect("appender stores shared 4-block leaf");
            if !sync.gate.wait() {
                return;
            }
            spin_skew(round, appender_slot + 1, 3);
            index
                .apply_stored(worker, &blocks[4..5], Some(blocks[3].seq_hash), &mut map)
                .expect("appender appends tail block during split race");
            sync.append_done[appender_slot].store(true, Ordering::Release);
            sync.writers_left.fetch_sub(1, Ordering::Release);
            if !sync.gate.wait() || !sync.gate.wait() {
                return;
            }
            index.apply_cleared(worker, &mut map);
            if !sync.gate.wait() {
                return;
            }
        }
    }

    #[test]
    fn concurrent_split_and_append_preserves_chain_attachment() {
        let index = ChainIndex::with_max_workers(8);
        let w0 = index.intern_worker("w0").expect("worker 0");
        let w1 = index.intern_worker("w1").expect("worker 1");

        let batch_cases = (0..BATCH_ROUNDS).map(|batch| {
            let base = 10_000 + (batch * BATCH_SIZE) as u64;
            (0..BATCH_SIZE)
                .map(|item| SplitAppendCase::new(base + item as u64))
                .collect()
        });
        let rounds: Vec<Vec<SplitAppendCase>> = (0..SINGLE_ROUNDS)
            .map(|round| vec![SplitAppendCase::new(1 + round as u64)])
            .chain(batch_cases)
            .collect();

        let gate = SyncGate::new(2);
        thread::scope(|scope| {
            let _scope_guard = AbortOnPanic(&gate);
            scope.spawn(|| {
                let _guard = AbortOnPanic(&gate);
                let mut map0 = ChainBlockMap::default();
                for (round, batch) in rounds.iter().enumerate() {
                    for case in batch {
                        index
                            .apply_stored(w0, &case.blocks[..4], None, &mut map0)
                            .expect("splitter stores 4-block leaf");
                    }
                    if !gate.wait() || !gate.wait() {
                        return;
                    }
                    spin_skew(round, 1, 2);
                    for case in batch {
                        index.apply_removed(w0, &[case.blocks[1].seq_hash], &mut map0);
                    }
                    if !gate.wait() {
                        return;
                    }
                    for (item, case) in batch.iter().enumerate() {
                        let label = format!("round {round} item {item}");
                        assert_split_append_case(&index, case, w0, w1, &label);
                    }
                    assert_eq!(
                        index.worker_block_count(w0),
                        3 * batch.len(),
                        "round {round}: w0 block count"
                    );
                    assert_eq!(
                        index.worker_block_count(w1),
                        5 * batch.len(),
                        "round {round}: w1 block count"
                    );
                    if !gate.wait() {
                        return;
                    }
                    index.apply_cleared(w0, &mut map0);
                    if !gate.wait() {
                        return;
                    }
                }
            });

            scope.spawn(|| {
                let _guard = AbortOnPanic(&gate);
                let mut map1 = ChainBlockMap::default();
                for (round, batch) in rounds.iter().enumerate() {
                    if !gate.wait() {
                        return;
                    }
                    // Shared leaf run with no child table forces the append onto the locked walk path.
                    for case in batch {
                        index
                            .apply_stored(w1, &case.blocks[..4], None, &mut map1)
                            .expect("appender stores shared 4-block leaf");
                    }
                    if !gate.wait() {
                        return;
                    }
                    spin_skew(round, 0, 2);
                    for case in batch {
                        index
                            .apply_stored(
                                w1,
                                &case.blocks[4..5],
                                Some(case.blocks[3].seq_hash),
                                &mut map1,
                            )
                            .expect("appender appends tail block during split race");
                    }
                    if !gate.wait() || !gate.wait() {
                        return;
                    }
                    index.apply_cleared(w1, &mut map1);
                    if !gate.wait() {
                        return;
                    }
                }
            });
        });

        assert!(index.is_empty());
    }

    #[test]
    fn concurrent_split_append_and_lookup_keep_consistent_scores() {
        let index = ChainIndex::with_max_workers(16);
        let w0 = index.intern_worker("w0").expect("worker 0");
        let w1 = index.intern_worker("w1").expect("worker 1");
        let w2 = index.intern_worker("w2").expect("worker 2");
        let w3 = index.intern_worker("w3").expect("worker 3");
        let w4 = index.intern_worker("w4").expect("worker 4");
        let w5 = index.intern_worker("w5").expect("worker 5");
        let workers = [w0, w1, w2, w3, w4, w5];
        let early_expected: BTreeMap<u32, u32> = workers.into_iter().map(|w| (w, 1)).collect();

        let cases: Vec<ContendedCase> = (0..CONTENDED_ROUNDS)
            .map(|round| ContendedCase::new(50_000 + round as u64))
            .collect();

        let sync = RoundSync::new(4);

        thread::scope(|scope| {
            let _scope_guard = AbortOnPanic(&sync.gate);
            scope.spawn(|| {
                let _guard = AbortOnPanic(&sync.gate);
                let mut map0 = ChainBlockMap::default();
                let mut map3 = ChainBlockMap::default();
                let mut map4 = ChainBlockMap::default();
                let mut map5 = ChainBlockMap::default();

                for (round, case) in cases.iter().enumerate() {
                    index
                        .apply_stored(w0, &case.blocks_c[..4], None, &mut map0)
                        .expect("splitter stores 4-block leaf");
                    index
                        .apply_stored(w3, &case.blocks_c[..1], None, &mut map3)
                        .expect("setup stores w3 1-block prefix");
                    index
                        .apply_stored(w4, &case.blocks_c[..2], None, &mut map4)
                        .expect("setup stores w4 2-block prefix");
                    index
                        .apply_stored(w5, &case.blocks_c[..3], None, &mut map5)
                        .expect("setup stores w5 3-block prefix");
                    if round == 0 {
                        assert_eq!(index.stats().runs_live, 1);
                    }
                    sync.reset_round();
                    if !sync.gate.wait() || !sync.gate.wait() {
                        return;
                    }
                    spin_skew(round, 0, 3);
                    index.apply_removed(w0, &[case.blocks_c[1].seq_hash], &mut map0);
                    sync.split_done.store(true, Ordering::Release);
                    sync.writers_left.fetch_sub(1, Ordering::Release);
                    if !sync.gate.wait() {
                        return;
                    }

                    let reference = build_contended_reference(workers, case);
                    assert_eq!(
                        index.debug_blocks(),
                        reference.blocks(),
                        "round {round}: post-round blocks diverge from reference"
                    );
                    for query in [
                        &case.truncated_c,
                        &case.truncated_d,
                        &case.full_c,
                        &case.full_d,
                    ] {
                        assert_eq!(
                            scores_of(&index, query, false),
                            reference.find_matches(query),
                            "round {round}: post-round scores diverge from reference"
                        );
                    }
                    for worker in workers {
                        assert_eq!(
                            index.worker_block_count(worker),
                            reference.worker_block_count(worker),
                            "round {round}: worker {worker} block count"
                        );
                    }
                    if !sync.gate.wait() {
                        return;
                    }
                    index.apply_cleared(w0, &mut map0);
                    index.apply_cleared(w3, &mut map3);
                    index.apply_cleared(w4, &mut map4);
                    index.apply_cleared(w5, &mut map5);
                    if !sync.gate.wait() {
                        return;
                    }
                }
            });

            scope.spawn(|| {
                run_contended_appender(&index, &sync, w1, 0, &cases, |case| &case.blocks_c);
            });

            scope.spawn(|| {
                run_contended_appender(&index, &sync, w2, 1, &cases, |case| &case.blocks_d);
            });

            scope.spawn(|| {
                let _guard = AbortOnPanic(&sync.gate);
                for (round, case) in cases.iter().enumerate() {
                    if !sync.gate.wait() || !sync.gate.wait() {
                        return;
                    }
                    loop {
                        if sync.gate.is_aborted() {
                            break;
                        }
                        let done = sync.writers_left.load(Ordering::Acquire) == 0;
                        let split_finished = sync.split_done.load(Ordering::Acquire);
                        let trunc_c = scores_of(&index, &case.truncated_c, false);
                        assert_valid_truncated(
                            &trunc_c,
                            workers,
                            split_finished,
                            round,
                            "truncated_c",
                        );
                        let split_finished = sync.split_done.load(Ordering::Acquire);
                        let trunc_d = scores_of(&index, &case.truncated_d, false);
                        assert_valid_truncated(
                            &trunc_d,
                            workers,
                            split_finished,
                            round,
                            "truncated_d",
                        );
                        let split_finished = sync.split_done.load(Ordering::Acquire);
                        let tail_c_finished = sync.append_done[0].load(Ordering::Acquire);
                        let full_c = scores_of(&index, &case.full_c, false);
                        assert_valid_full(
                            &full_c,
                            [w0, w1, w2, w3, w4, w5],
                            split_finished,
                            tail_c_finished,
                            round,
                            "full_c",
                        );
                        let split_finished = sync.split_done.load(Ordering::Acquire);
                        let tail_d_finished = sync.append_done[1].load(Ordering::Acquire);
                        let full_d = scores_of(&index, &case.full_d, false);
                        assert_valid_full(
                            &full_d,
                            [w0, w2, w1, w3, w4, w5],
                            split_finished,
                            tail_d_finished,
                            round,
                            "full_d",
                        );
                        assert_eq!(
                            scores_of(&index, &case.full_c, true),
                            early_expected,
                            "round {round}: early-exit scores"
                        );
                        if done {
                            break;
                        }
                    }
                    if !sync.gate.wait() || !sync.gate.wait() || !sync.gate.wait() {
                        return;
                    }
                }
            });
        });

        assert!(index.is_empty());
    }
}
