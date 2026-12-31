//! Stores whose engine hashes and contents disagree, against `ReferenceIndexer`: a worker shares a
//! run up to the first other content, and what one worker sends never moves another's scores.

use std::{
    ops::Range,
    sync::{mpsc, Arc, Barrier},
    time::{Duration, Instant},
};

use super::*;
use crate::churn::Rng;

struct Both {
    index: ChainIndex,
    reference: ReferenceIndexer,
    maps: Vec<ChainBlockMap>,
}

impl Both {
    fn new(workers: u32) -> Self {
        let index = ChainIndex::with_max_workers(8);
        for worker in 0..workers {
            assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
        }
        Self {
            index,
            reference: ReferenceIndexer::new(),
            maps: (0..workers).map(|_| ChainBlockMap::default()).collect(),
        }
    }

    fn try_store(
        &mut self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
    ) -> bool {
        let map = &mut self.maps[worker as usize];
        let indexed = self.index.apply_stored(worker, blocks, parent, map);
        let referred = self.reference.apply_stored(worker, blocks, parent);
        indexed.is_ok() && referred.is_ok()
    }

    fn store(&mut self, worker: u32, blocks: &[StoredBlock], parent: Option<SequenceHash>) {
        assert!(
            self.try_store(worker, blocks, parent),
            "a store was refused"
        );
    }

    fn remove(&mut self, worker: u32, hashes: &[SequenceHash]) {
        let map = &mut self.maps[worker as usize];
        self.index.apply_removed(worker, hashes, map);
        self.reference.apply_removed(worker, hashes);
    }

    fn score(&self, worker: u32, prompt: &[ContentHash]) -> u32 {
        let found = self.index.find_matches(prompt, false).scores;
        found.get(&worker).copied().unwrap_or(0)
    }

    fn mismatches(&self) -> usize {
        self.index.landing_mismatches.load(Ordering::Relaxed)
    }

    fn conflicts(&self) -> usize {
        self.index.engine_conflicts.load(Ordering::Relaxed)
    }
}

fn chain(stream: u64, len: usize) -> Vec<ContentHash> {
    (0..len).map(|p| content(stream, p)).collect()
}

/// `blocks` under their right engine hashes, those of `wrong` with contents of `stream`.
fn with_wrong(blocks: &[StoredBlock], wrong: Range<usize>, stream: u64) -> Vec<StoredBlock> {
    let mut blocks = blocks.to_vec();
    for at in wrong {
        blocks[at].content_hash = content(stream, at);
    }
    blocks
}

fn contents(blocks: &[StoredBlock]) -> Vec<ContentHash> {
    blocks.iter().map(|block| block.content_hash).collect()
}

const FAULTY: u32 = 0;
const HONEST: u32 = 1;

#[test]
fn leading_same_contents_end_at_the_first_other_one() {
    let blocks = blocks_of(&chain(1, 26));
    for len in 0..=blocks.len() {
        for first_other in 0..=len {
            for slots in [len, blocks.len()] {
                let slots: Vec<AtomicU64> = (0..slots)
                    .map(|at| {
                        let other = at == first_other && at < len;
                        AtomicU64::new(if other { 0 } else { blocks[at].content_hash.0 })
                    })
                    .collect();
                assert_eq!(leading_same_contents(&blocks[..len], &slots), first_other);
                assert_eq!(leading_same_contents(&blocks, &slots[..len]), first_other);
            }
        }
    }
}

#[test]
fn a_wrong_middle_block_moves_only_its_senders_score_in_either_order() {
    let mut found = Vec::new();
    for (len, wrong) in [(3, 1), (88, 43)] {
        let prompt = chain(1, len);
        let right = blocks_of(&prompt);
        let faulty = with_wrong(&right, wrong..wrong + 1, 2);
        for faulty_first in [true, false] {
            let mut both = Both::new(2);
            if faulty_first {
                both.store(FAULTY, &faulty, None);
                both.store(HONEST, &right, None);
            } else {
                both.store(HONEST, &right, None);
                both.store(FAULTY, &faulty, None);
            }
            found.push([both.score(HONEST, &prompt), both.score(FAULTY, &prompt)]);
            let own = contents(&faulty);
            found.push([both.score(HONEST, &own), both.score(FAULTY, &own)]);
            found.push([u32::from(both.index.debug_blocks() == both.reference.blocks()); 2]);
        }
    }
    let three = [[3, 1], [1, 3], [1, 1]];
    let long = [[88, 43], [43, 88], [1, 1]];
    assert_eq!(found, [three, three, long, long].concat());
}

#[test]
fn a_wrong_block_leaves_no_claim_on_the_right_one_after_the_honest_worker() {
    let prompt = chain(1, 3);
    let right = blocks_of(&prompt);
    let mut both = Both::new(2);
    both.store(HONEST, &right, None);
    both.store(FAULTY, &with_wrong(&right, 1..2, 2), None);
    both.remove(
        HONEST,
        &right.iter().map(|b| b.seq_hash).collect::<Vec<_>>(),
    );
    assert_eq!(both.score(FAULTY, &prompt), 1);
    assert_eq!(both.index.debug_blocks(), both.reference.blocks());
}

/// The 24 children the last loop hangs at one place make their table grow four times.
#[test]
fn a_wrong_block_inside_a_run_is_counted_once_for_any_sender() {
    const LEN: usize = 21;
    let mut both = Both::new(3);
    let (mut stream, mut other) = (100, Vec::new());
    for wrong in 1..LEN {
        for held in [0, 1, wrong, LEN] {
            for (has_child, from_root) in
                [(false, true), (false, false), (true, true), (true, false)]
            {
                stream += 3;
                let right = blocks_of(&chain(stream, LEN));
                both.store(HONEST, &right, None);
                if has_child {
                    both.store(2, &with_wrong(&right, LEN - 1..LEN, stream + 1), None);
                }
                if held > 0 {
                    both.store(FAULTY, &right[..held], None);
                }
                let from = if from_root || held == 0 {
                    0
                } else {
                    held.min(wrong)
                };
                let sent = with_wrong(&right, wrong..wrong + 1, stream + 2);
                // The second time its child is there already.
                for again in [false, true] {
                    let before = both.mismatches();
                    let parent = (from > 0).then(|| right[from - 1].seq_hash);
                    both.store(FAULTY, &sent[from..], parent);
                    let counted = both.mismatches() - before;
                    if counted != 1 {
                        other.push((wrong, held, has_child, from_root, again, counted));
                    }
                }
            }
        }
    }
    assert!(other.is_empty(), "of 640 stores: {other:?}");
    let runs_before = both.index.stats().runs_live;
    let right = blocks_of(&chain(1, LEN));
    both.store(HONEST, &right, None);
    let run_id = both.maps[HONEST as usize]
        .get(right[0].seq_hash)
        .expect("a run")
        .run;
    let mut slots_seen = Vec::new();
    for sibling in 0..24 {
        let wrong = with_wrong(&right, 5..6, 2 + sibling);
        let before = both.mismatches();
        both.store(FAULTY, &wrong, None);
        assert_eq!(both.mismatches() - before, 1, "child {sibling}");
        both.store(2, &blocks_of(&contents(&wrong)), None);
        let table = both.index.slab.run(run_id).children.load(Ordering::Relaxed);
        let slots = both.index.arena.table_slots(table);
        if slots_seen.last() != Some(&slots) {
            slots_seen.push(slots);
        }
    }
    let table = both.index.slab.run(run_id).children.load(Ordering::Relaxed);
    assert_eq!(slots_seen, [2, 4, 8, 16, 32]);
    assert_eq!(both.index.arena.table_live(table), 24);
    assert_eq!(both.index.stats().runs_live - runs_before, 25);
    assert_eq!(both.index.debug_blocks(), both.reference.blocks());
}

/// What `store_in_run` makes of a compare that was made before the run changed.
#[test]
fn a_compare_holds_while_its_run_keeps_its_array_and_is_not_cut() {
    const NEWCOMER: u32 = 2;
    let prompt = chain(1, 40);
    let right = blocks_of(&prompt);
    let mut sent = right[..10].to_vec();
    for block in &mut sent {
        block.seq_hash.0 ^= 0x5bd1_e995;
    }
    let mut parted = right[..10].to_vec();
    parted[9].content_hash = content(2, 9);
    // The run of 8 grows to `Some` length, two of it in its own array, or is cut before its sixth block.
    let cases = [
        (Some(8), &sent[..], Some((8, 8)), 0),
        (Some(9), &sent[..], Some((9, 9)), 0),
        (Some(10), &sent[..], Some((10, 10)), 0),
        (Some(10), &parted[..], Some((9, 0)), 1),
        (Some(9), &parted[..], Some((9, 0)), 0),
        (Some(40), &sent[..], None, 0),
        (None, &sent[..], None, 0),
    ];
    for (case, (grown, sent, expected, mismatches)) in cases.into_iter().enumerate() {
        let mut both = Both::new(3);
        both.store(HONEST, &right[..8], None);
        let run_id = both.maps[HONEST as usize]
            .get(right[0].seq_hash)
            .expect("a run")
            .run;
        let index = &both.index;
        let (run, writer) = index.slab.run_and_writer(run_id);
        let (window, _) = run.snapshot_full(writer);
        let found = index.match_run(sent, &window, 0);
        assert_eq!((found.matched, found.mismatch), (8, false), "case {case}");
        match grown {
            Some(to) if to > 8 => both.store(HONEST, &right[8..to], Some(right[7].seq_hash)),
            Some(_) => {}
            None => both.remove(HONEST, &[right[5].seq_hash]),
        }
        let index = &both.index;
        let (run, writer, coverage) = index.slab.run_writer_and_coverage(run_id);
        let mut pending = PendingRuns::Empty;
        let end = index.store_in_run(
            NEWCOMER,
            run_id,
            run,
            coverage,
            &mut writer.meta.lock(),
            0,
            sent,
            Some(found),
            0,
            &mut pending,
        );
        let placed = pending
            .as_slice()
            .first()
            .map(|placed| (placed.count, placed.conflicts));
        let got_mismatch = usize::from(matches!(end, InRun::ContinueAt(_, _, true)));
        assert_eq!(
            matches!(end, InRun::Again),
            expected.is_none(),
            "case {case}"
        );
        assert_eq!(placed, expected, "case {case}");
        assert_eq!(got_mismatch, mismatches, "case {case}");
    }
}

/// `HONEST` holds the run whose id this gives.
fn long_run(right: &[StoredBlock]) -> (ChainIndex, u32) {
    let index = ChainIndex::with_max_workers(8);
    for worker in 0..3 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let mut map = ChainBlockMap::default();
    index
        .apply_stored(HONEST, right, None, &mut map)
        .expect("a store");
    let run_id = map.get(right[0].seq_hash).expect("a run").run;
    (index, run_id)
}

/// The run's lock is held here until the store has compared all of it.
#[test]
fn a_store_compares_a_run_once_and_without_its_lock() {
    const LEN: usize = 4096;
    let right = blocks_of(&chain(1, LEN));
    let (index, run_id) = long_run(&right);
    let writer = index.slab.writer(run_id);
    let compared = || index.arena.compared.load(Ordering::Relaxed);
    let mut found = Vec::new();
    for held in [0, 1, LEN / 2] {
        let mut map = ChainBlockMap::default();
        if held > 0 {
            index
                .apply_stored(FAULTY, &right[..held], None, &mut map)
                .expect("a store");
        }
        let before = compared();
        let without_lock = std::thread::scope(|scope| {
            let meta = writer.meta.lock();
            let store = scope.spawn(|| index.apply_stored(FAULTY, &right, None, &mut map));
            let deadline = Instant::now() + Duration::from_secs(10);
            while compared() - before < LEN && Instant::now() < deadline {
                std::thread::yield_now();
            }
            let without_lock = compared() - before;
            drop(meta);
            store.join().expect("a thread").expect("the store");
            without_lock
        });
        found.push((without_lock, compared() - before));
        index.apply_cleared(FAULTY, &mut map);
    }
    assert_eq!(found, [(LEN, LEN); 3]);
}

/// The locks of the root and of the run are held here until the stores are done: one of held blocks,
/// one that parts from a run that has a child, and the same again, whose child is there by then.
#[test]
fn a_store_that_only_reads_a_run_waits_for_no_lock() {
    let right = blocks_of(&chain(1, 20));
    let mut both = Both::new(3);
    both.store(HONEST, &right, None);
    both.store(2, &with_wrong(&right, 19..20, 2), None);
    both.store(FAULTY, &right[..10], None);
    let parted = with_wrong(&right[..11], 10..11, 3);
    let run_id = both.maps[HONEST as usize]
        .get(right[0].seq_hash)
        .expect("a run")
        .run;
    let (index, map) = (&both.index, &mut both.maps[FAULTY as usize]);
    let root = root_id(index.root_for(right[0].content_hash.0));
    let (done, finished) = mpsc::channel();
    let without_lock = std::thread::scope(|scope| {
        let locks = [root, run_id].map(|id| index.run_and_writer(id).1.meta.lock());
        scope.spawn(move || {
            for blocks in [&right[..10], &parted, &parted] {
                index
                    .apply_stored(FAULTY, blocks, None, map)
                    .expect("a store");
                let _ = done.send(());
            }
        });
        let limit = Duration::from_secs(10);
        let stores = (0..3)
            .take_while(|_| finished.recv_timeout(limit).is_ok())
            .count();
        drop(locks);
        stores
    });
    assert_eq!(without_lock, 3);
}

/// A worker tells the 4,096 blocks it holds while another stores and removes the first four right
/// before `run.confirm`, forcing every round to retry without re-comparing the 4,096 blocks.
#[test]
fn a_store_of_held_blocks_compares_them_once_however_often_the_run_changes() {
    const LEN: usize = 4096;
    const ROUNDS: usize = 20;
    let right = blocks_of(&chain(1, LEN));
    let names: Vec<SequenceHash> = right[..4].iter().map(|block| block.seq_hash).collect();
    let (index, _) = long_run(&right);
    let (mut map, mut m2) = (ChainBlockMap::default(), ChainBlockMap::default());
    index
        .apply_stored(FAULTY, &right, None, &mut map)
        .expect("a store");
    let before = index.arena.compared.load(Ordering::Relaxed);
    for round in 0..ROUNDS {
        let (pause_tx, pause_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_hook = Arc::clone(&hits);
        std::thread::scope(|scope| {
            let (idx, m2_ref, right_ref, names_ref) = (&index, &mut m2, &right, &names);
            let helper = scope.spawn(move || {
                let notify = done_tx;
                if pause_rx.recv().is_ok() {
                    idx.apply_stored(2, &right_ref[..4], None, m2_ref)
                        .expect("a store");
                    idx.apply_removed(2, names_ref, m2_ref);
                    let _ = notify.send(());
                }
            });
            let _hook = with_walk_hook(move |point| {
                if point == WalkPoint::BeforeConfirm
                    && hits_hook.fetch_add(1, Ordering::Relaxed) == 0
                {
                    let _ = pause_tx.send(());
                    let _ = done_rx.recv();
                }
            });
            index
                .apply_stored(FAULTY, &right, None, &mut map)
                .expect("a store");
            drop(_hook);
            helper.join().expect("helper");
        });
        assert_eq!(
            hits.load(Ordering::Relaxed),
            2,
            "round {round} did not retry confirm"
        );
    }
    let compared = index.arena.compared.load(Ordering::Relaxed) - before;
    assert_eq!(compared, ROUNDS * (LEN + 4));
}

/// A second worker's store parts from a run of 12 in every way: its contents differ from `from` up to
/// `to` and come back, its engine hashes differ from `names` on.
#[test]
fn names_and_contents_that_part_anywhere_are_placed_by_content() {
    const LEN: usize = 12;
    let mut both = Both::new(2);
    let (mut wrong, mut met, mut stream) = (Vec::new(), [0usize; 4], 1000);
    for from in 0..=LEN {
        for to in from + 1..=LEN + usize::from(from == LEN) {
            for names in 0..=LEN {
                stream += 2;
                let right = blocks_of(&chain(stream, LEN + 1));
                both.store(HONEST, &right, None);
                both.store(FAULTY, &right[..1], None);
                let mut other = with_wrong(&right[1..], from..to.min(LEN), stream + 1);
                for block in &mut other[names..] {
                    block.seq_hash.0 ^= 0x5bd1_e995;
                }
                let before = (both.mismatches(), both.conflicts());
                both.store(FAULTY, &other, Some(right[0].seq_hash));
                let counted = (both.mismatches() - before.0, both.conflicts() - before.1);
                let known_name = from < names;
                // A known name on another content, with the run's contents again before the names end;
                // the same without; an own name on the run's content; both part at one block.
                let case = match (known_name && from < LEN, names < from) {
                    (true, _) if to < names => 0,
                    (true, _) => 1,
                    (_, true) => 2,
                    _ => 3,
                };
                met[case] += 1;
                let own = [&right[..1], &other].concat();
                let scores = [
                    both.score(HONEST, &contents(&right)),
                    both.score(FAULTY, &contents(&right)),
                    both.score(HONEST, &contents(&own)),
                    both.score(FAULTY, &contents(&own)),
                ];
                let (whole, shared) = (LEN as u32 + 1, from as u32 + 1);
                let expected = (
                    usize::from(known_name && from < LEN),
                    from.saturating_sub(names),
                );
                if scores != [whole, shared, shared, whole] || counted != expected {
                    wrong.push((from, to, names));
                }
            }
        }
    }
    assert_eq!(met, [286, 364, 298, 79], "stores that meet each case");
    assert!(
        wrong.is_empty(),
        "{} of 1,027 stores: {wrong:?}",
        wrong.len()
    );
    assert_eq!(both.index.debug_blocks(), both.reference.blocks());
}

/// 40 events: workers below `faulty` put wrong contents under right engine hashes, and the last has
/// hashes of its own. Whether the others' scores and blocks were the reference's, how many of their
/// stores met another content under a hash they sent, how many shared three blocks under others.
fn others_keep_their_scores(seed: u64, faulty: u32) -> (bool, [usize; 2]) {
    const WORKERS: u32 = 4;
    let mut rng = Rng::new(seed);
    let mut both = Both::new(WORKERS);
    let mut held: Vec<BTreeSet<SequenceHash>> = vec![BTreeSet::new(); WORKERS as usize];
    let mut prompts: Vec<Vec<ContentHash>> = Vec::new();
    for stream in 0..6 {
        let mut prompt = Vec::new();
        if !prompts.is_empty() {
            let from = &prompts[rng.below(prompts.len())];
            prompt.extend_from_slice(&from[..rng.below(from.len() + 1)]);
        }
        let len = prompt.len().max(1 + rng.below(24));
        prompt.extend((prompt.len()..len).map(|p| content(stream, p)));
        prompts.push(prompt);
    }
    let mut asked = prompts.clone();
    let (mut right, mut met) = (true, [0; 2]);
    for _ in 0..40 {
        let worker = rng.below(WORKERS as usize) as u32;
        let names = &mut held[worker as usize];
        if rng.below(4) == 0 && !names.is_empty() {
            let gone: Vec<SequenceHash> = names
                .iter()
                .copied()
                .filter(|_| rng.below(3) == 0)
                .collect();
            names.retain(|name| !gone.contains(name));
            both.remove(worker, &gone);
        } else {
            let prompt = &prompts[rng.below(prompts.len())];
            let to = 1 + rng.below(prompt.len());
            let mut blocks = blocks_of(&prompt[..to]);
            if worker == WORKERS - 1 {
                for block in &mut blocks {
                    block.seq_hash.0 ^= 0x5bd1_e995;
                }
            }
            if worker < faulty && rng.below(2) == 0 {
                let at = rng.below(to);
                blocks = with_wrong(&blocks, at..at + 1, 100 + rng.below(3) as u64);
                asked.push(contents(&blocks));
            }
            let after = (1..to)
                .rev()
                .find(|&at| names.contains(&blocks[at - 1].seq_hash));
            let from = after.filter(|_| rng.below(2) == 0).unwrap_or(0);
            let parent = (from > 0).then(|| blocks[from - 1].seq_hash);
            names.extend(blocks[from..].iter().map(|block| block.seq_hash));
            let before = (both.mismatches(), both.conflicts());
            if !both.try_store(worker, &blocks[from..], parent) {
                // One hash for two blocks can cost its sender a parent: the program ends there.
                assert!(
                    worker < faulty,
                    "program {seed}: an honest store was refused"
                );
                break;
            }
            if worker >= faulty {
                met[0] += usize::from(both.mismatches() > before.0);
                met[1] += usize::from(both.conflicts() >= before.1 + 3);
            }
        }
        for prompt in &asked {
            let expected = both.reference.find_matches(prompt);
            let found = both.index.find_matches(prompt, false).scores;
            right &= (faulty..WORKERS).all(|w| found.get(&w) == expected.get(&w));
        }
    }
    let of_others = |blocks: BTreeSet<(u32, usize, ContentHash, SequenceHash)>| {
        blocks
            .into_iter()
            .filter(|block| block.0 >= faulty)
            .collect::<Vec<_>>()
    };
    right &= of_others(both.index.debug_blocks()) == of_others(both.reference.blocks());
    (right, met)
}

#[test]
fn wrong_contents_of_one_or_two_workers_never_move_the_scores_of_the_others() {
    let (mut wrong, mut met) = (Vec::new(), [[0; 2]; 2]);
    for faulty in [1, 2] {
        for seed in 1..=100 {
            let (right, stores) = others_keep_their_scores(seed, faulty);
            for (programs, stores) in met[faulty as usize - 1].iter_mut().zip(stores) {
                *programs += usize::from(stores > 0);
            }
            if !right {
                wrong.push((faulty, seed));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 200 programs: {wrong:?}",
        wrong.len()
    );
    let enough = met.iter().all(|met| met[0] >= 20 && met[1] >= 50);
    assert!(
        enough,
        "of 100 programs each, {met:?} met a wrong content, other hashes"
    );
}

/// Lane 0 sends one wrong content a prompt, the others none; all store, cut and leave the same eight
/// prompts for a fixed number of rounds. What the others do must not show in a lane's score or its
/// blocks at the end.
#[test]
fn four_threads_that_share_cut_and_leave_runs_keep_their_own_scores() {
    const LEN: usize = 64;
    const ROUNDS: usize = 250;
    let right: Vec<Vec<StoredBlock>> = (0..8).map(|p| blocks_of(&chain(p, LEN))).collect();
    let faulty: Vec<Vec<StoredBlock>> = (0..8)
        .map(|p| with_wrong(&right[p], 7 * p + 5..7 * p + 6, 100))
        .collect();
    let sent = |lane: u32| if lane == FAULTY { &faulty } else { &right };
    let index = ChainIndex::with_max_workers(8);
    for lane in 0..4 {
        assert_eq!(index.intern_worker(&format!("w{lane}")), Ok(lane));
    }
    let wrong = AtomicUsize::new(0);
    let start = Barrier::new(4);
    let ledgers: Vec<[[bool; LEN]; 8]> = std::thread::scope(|scope| {
        let lanes: Vec<_> = (0..4)
            .map(|lane| {
                let (index, wrong, start) = (&index, &wrong, &start);
                let sent = sent(lane);
                scope.spawn(move || {
                    let mut rng = Rng::new(u64::from(lane) + 1);
                    let (mut map, mut ledger) = (ChainBlockMap::default(), [[false; LEN]; 8]);
                    start.wait();
                    for _ in 0..ROUNDS {
                        let prompt = rng.below(8);
                        let (blocks, held) = (&sent[prompt], &mut ledger[prompt]);
                        let len = [LEN, 1 + rng.below(LEN)][rng.below(2)];
                        index
                            .apply_stored(lane, &blocks[..len], None, &mut map)
                            .expect("a store from the root");
                        held[..len].fill(true);
                        let own = held.iter().take_while(|&&held| held).count() as u32;
                        let found = index.find_matches(&contents(blocks), false).scores;
                        if found.get(&lane) != Some(&own) {
                            wrong.fetch_add(1, Ordering::Relaxed);
                        }
                        let from = rng.below(len);
                        let gone = [from..from + 1, 0..LEN][rng.below(2)].clone();
                        for at in gone {
                            if std::mem::take(&mut held[at]) {
                                index.apply_removed(lane, &[blocks[at].seq_hash], &mut map);
                            }
                        }
                    }
                    ledger
                })
            })
            .collect();
        lanes
            .into_iter()
            .map(|lane| lane.join().expect("a lane"))
            .collect()
    });
    assert_eq!(wrong.into_inner(), 0, "scores that another lane moved");
    // The index names a block by the hash its contents reach, not by its engine's.
    let mut expected = BTreeSet::new();
    for (lane, ledger) in (0..).zip(&ledgers) {
        for (blocks, held) in sent(lane).iter().zip(ledger) {
            let reached = blocks_of(&contents(blocks));
            for (at, block) in reached.iter().enumerate().filter(|&(at, _)| held[at]) {
                expected.insert((lane, at, block.content_hash, block.seq_hash));
            }
        }
    }
    assert_eq!(index.debug_blocks(), expected);
}

fn rehashed(blocks: &[StoredBlock], salt: u64) -> Vec<StoredBlock> {
    blocks
        .iter()
        .map(|block| StoredBlock {
            seq_hash: SequenceHash(block.seq_hash.0 ^ salt),
            content_hash: block.content_hash,
        })
        .collect()
}

#[test]
fn a_run_handoff_to_other_engine_hashes_still_counts_every_conflict() {
    let prompt = chain(1, 4);
    let a = blocks_of(&prompt);
    let b = rehashed(&a, 0x5bd1_e995);
    let mut fork = b.clone();
    fork[3].content_hash = content(2, 3);
    for from_root in [false, true] {
        let mut both = Both::new(3);
        both.store(0, &a[..2], None);
        both.store(1, &b[..2], None);
        both.index.apply_cleared(0, &mut both.maps[0]);
        both.reference.apply_cleared(0);
        if from_root {
            both.store(1, &b, None);
        } else {
            both.store(1, &b[2..], Some(b[1].seq_hash));
        }
        for sent in [&fork[..], &b[..], &b[..3]] {
            let before = both.conflicts();
            both.store(2, sent, None);
            assert_eq!(both.conflicts() - before, 2, "from_root={from_root}");
            both.index.apply_cleared(2, &mut both.maps[2]);
            both.reference.apply_cleared(2);
        }
        assert_eq!(both.index.debug_blocks(), both.reference.blocks());
    }
    let mut from_root_same = Both::new(2);
    let long = blocks_of(&chain(3, 6));
    from_root_same.store(0, &long[..2], None);
    from_root_same.store(0, &long[..4], None);
    assert_eq!(from_root_same.index.stats().runs_live, 1);
    let mut same = Both::new(2);
    same.store(0, &long[..2], None);
    same.store(0, &long[2..4], Some(long[1].seq_hash));
    assert_eq!(same.index.stats().runs_live, 1);
    same.store(1, &long[..4], None);
    same.remove(0, &[long[1].seq_hash]);
    let at = same.maps[0].get(long[2].seq_hash).expect("at");
    let suffix = same.index.resolve(at).expect("suffix").0.run;
    assert!(same.index.slab.run(suffix).base.load(Ordering::Relaxed) > 0);
    same.index.apply_cleared(1, &mut same.maps[1]);
    same.reference.apply_cleared(1);
    let runs = same.index.stats().runs_live;
    same.store(0, &long[4..], Some(long[3].seq_hash));
    assert_eq!(same.index.stats().runs_live, runs);
    let mut hand = Both::new(3);
    let six = blocks_of(&chain(11, 6));
    let six_b = rehashed(&six, 0x9e37_79b9);
    hand.store(0, &six[..4], None);
    hand.store(1, &six_b[..4], None);
    hand.remove(0, &[six[1].seq_hash]);
    let h_at = hand.maps[1].get(six_b[2].seq_hash).expect("at");
    let h_suf = hand.index.resolve(h_at).expect("suffix").0.run;
    assert!(hand.index.slab.run(h_suf).base.load(Ordering::Relaxed) > 0);
    hand.index.apply_cleared(0, &mut hand.maps[0]);
    hand.reference.apply_cleared(0);
    hand.store(1, &six_b[4..], Some(six_b[3].seq_hash));
    let mut fork6 = six_b.clone();
    fork6[5].content_hash = content(12, 5);
    let before = hand.conflicts();
    hand.store(2, &fork6, None);
    assert_eq!(hand.conflicts() - before, 4);
}

#[test]
fn double_run_handoff_back_to_first_engine_still_counts_middle_conflict() {
    let prompt = chain(4, 5);
    let a = blocks_of(&prompt);
    let b = rehashed(&a, 0x5bd1_e995);
    let mut fork_a = a.clone();
    fork_a[4].content_hash = content(5, 4);
    let mut both = Both::new(3);
    both.store(0, &a[..2], None);
    both.store(1, &b[..2], None);
    both.index.apply_cleared(0, &mut both.maps[0]);
    both.reference.apply_cleared(0);
    both.store(1, &b[2..3], Some(b[1].seq_hash));
    let before = both.conflicts();
    both.store(0, &a[..3], None);
    assert_eq!(both.conflicts() - before, 1);
    both.index.apply_cleared(1, &mut both.maps[1]);
    both.reference.apply_cleared(1);
    both.store(0, &a[3..5], Some(a[2].seq_hash));
    let before = both.conflicts();
    both.store(2, &fork_a, None);
    assert_eq!(both.conflicts() - before, 1);
    assert_eq!(both.index.debug_blocks(), both.reference.blocks());
}

#[test]
fn a_store_at_cap_after_a_mismatching_child_counts_the_mismatch() {
    let prompt = chain(6, 10);
    let right = blocks_of(&prompt);
    let wrong4 = content(7, 4);
    let mut child_blocks = right[..4].to_vec();
    child_blocks.push(StoredBlock {
        seq_hash: SequenceHash(0xdead_0004),
        content_hash: wrong4,
    });
    child_blocks.push(StoredBlock {
        seq_hash: SequenceHash(0xdead_0005),
        content_hash: prompt[5],
    });
    child_blocks.push(StoredBlock {
        seq_hash: SequenceHash(0xdead_0006),
        content_hash: prompt[6],
    });
    let mut index = ChainIndex::with_max_workers(8);
    for worker in 0..3 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let (mut m0, mut m1, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    index.apply_stored(0, &right, None, &mut m0).expect("r1");
    index
        .apply_stored(1, &child_blocks, None, &mut m1)
        .expect("r2");
    index.lower_arena_cap(96);
    let mut sent = right[..4].to_vec();
    sent.push(StoredBlock {
        seq_hash: right[4].seq_hash,
        content_hash: wrong4,
    });
    sent.push(StoredBlock {
        seq_hash: SequenceHash(0xbeef_0005),
        content_hash: prompt[5],
    });
    sent.push(StoredBlock {
        seq_hash: SequenceHash(0xbeef_0006),
        content_hash: prompt[6],
    });
    sent.extend(blocks_of(&chain(8, 128)));
    let err = index.apply_stored(2, &sent, None, &mut m2);
    assert!(
        matches!(err, Err(ApplyError::ArenaCapReached { placed: 7 })),
        "{err:?}"
    );
    assert_eq!(index.worker_block_count(2), 7);
    assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 1);
}

struct HookGuard;
impl Drop for HookGuard {
    fn drop(&mut self) {
        WALK_HOOK.with(|slot| *slot.borrow_mut() = None);
    }
}

fn with_walk_hook(hook: impl FnMut(WalkPoint) + 'static) -> HookGuard {
    WALK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    HookGuard
}

#[test]
fn a_zero_placed_cap_refusal_in_a_mismatching_child_counts_no_mismatch() {
    let prompt = chain(17, 2);
    let right = blocks_of(&prompt);
    let branch_b = blocks_of(&[prompt[0], content(18, 1), content(18, 2)]);
    let index = ChainIndex::with_max_workers(8);
    for worker in 0..3 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let (mut ma, mut mb, mut mc) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    index.apply_stored(0, &right, None, &mut ma).expect("a");
    index.apply_stored(1, &branch_b, None, &mut mb).expect("b");
    index
        .apply_stored(2, &branch_b[..2], None, &mut mc)
        .expect("c takes inline partial");
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK) as u64, Ordering::Relaxed);
    let replace_b = StoredBlock {
        seq_hash: right[1].seq_hash,
        content_hash: branch_b[1].content_hash,
    };
    let err = index.apply_stored(0, &[replace_b], Some(right[0].seq_hash), &mut ma);
    assert!(
        matches!(err, Err(ApplyError::ArenaCapReached { placed: 0 })),
        "{err:?}"
    );
    assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 0);
}

#[test]
fn a_store_declined_in_write_placements_counts_no_mismatch() {
    let prompt = chain(15, 3);
    let right = blocks_of(&prompt);
    let branch_b = blocks_of(&[prompt[0], content(16, 1)]);
    let index = ChainIndex::with_max_workers(8);
    for worker in 0..2 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let (mut ma, mut mb) = (ChainBlockMap::default(), ChainBlockMap::default());
    index.apply_stored(0, &right, None, &mut ma).expect("a");
    index.apply_stored(1, &branch_b, None, &mut mb).expect("b");
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    let replace_b = StoredBlock {
        seq_hash: right[1].seq_hash,
        content_hash: branch_b[1].content_hash,
    };
    let err = index.apply_stored(0, &[replace_b], Some(right[0].seq_hash), &mut ma);
    assert!(
        matches!(err, Err(ApplyError::ArenaCapReached { placed: 0 })),
        "{err:?}"
    );
    assert_eq!(index.worker_block_count(0), 0);
    assert_eq!(index.landing_mismatches.load(Ordering::Relaxed), 0);
}

#[test]
fn a_restarted_store_counts_a_mismatch_once() {
    const ROUNDS: usize = 10;
    let right = blocks_of(&chain(9, 20));
    let branch = with_wrong(&right, 5..6, 10);
    let other_branch = blocks_of(&contents(&branch));
    let index = ChainIndex::with_max_workers(8);
    for worker in 0..3 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let (mut mh, mut mf, mut m2) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    index
        .apply_stored(HONEST, &right, None, &mut mh)
        .expect("honest");
    index
        .apply_stored(FAULTY, &right[..5], None, &mut mf)
        .expect("prefix");
    let suffix_names: Vec<SequenceHash> = branch[5..].iter().map(|b| b.seq_hash).collect();
    for round in 0..ROUNDS {
        index
            .apply_stored(2, &other_branch, None, &mut m2)
            .expect("holder");
        let before = index.landing_mismatches.load(Ordering::Relaxed);
        let (descended_tx, descended_rx) = mpsc::channel();
        let (cleared_tx, cleared_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let (idx, m2_ref) = (&index, &mut m2);
            let helper = scope.spawn(move || {
                let notify = cleared_tx;
                if descended_rx.recv().is_ok() {
                    idx.apply_cleared(2, m2_ref);
                    let _ = notify.send(());
                }
            });
            let mut paused = false;
            let _hook = with_walk_hook(move |point| {
                if point == WalkPoint::AfterDescend && !paused {
                    paused = true;
                    let _ = descended_tx.send(());
                    let _ = cleared_rx.recv();
                }
            });
            index
                .apply_stored(FAULTY, &branch, None, &mut mf)
                .expect("faulty");
            drop(_hook);
            helper.join().expect("helper");
        });
        assert_eq!(
            index.landing_mismatches.load(Ordering::Relaxed) - before,
            1,
            "round {round}"
        );
        index.apply_removed(FAULTY, &suffix_names, &mut mf);
    }
    assert_eq!(index.arena.walk_restarts.load(Ordering::Relaxed), ROUNDS);
}

#[test]
fn concurrent_mismatch_inserters_both_count_once() {
    const ROUNDS: usize = 10;
    let right = blocks_of(&chain(13, 20));
    let index = ChainIndex::with_max_workers(8);
    for worker in 0..4 {
        assert_eq!(index.intern_worker(&format!("w{worker}")), Ok(worker));
    }
    let (mut mh, mut mo, mut ma, mut mb) = (
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    );
    index
        .apply_stored(0, &right, None, &mut mh)
        .expect("honest");
    for sibling in 0..13 {
        let other = with_wrong(&right, 19..20, 14 + sibling);
        index
            .apply_stored(1, &blocks_of(&contents(&other)), None, &mut mo)
            .expect("pre-grow child table");
    }
    index
        .apply_stored(2, &right[..5], None, &mut ma)
        .expect("a");
    index
        .apply_stored(3, &right[..5], None, &mut mb)
        .expect("b");
    for round in 0..ROUNDS {
        let branch = with_wrong(&right, 5..6, 100 + round as u64);
        let suffix: Vec<SequenceHash> = branch[5..].iter().map(|b| b.seq_hash).collect();
        let before = index.landing_mismatches.load(Ordering::Relaxed);
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let (idx, br, mb_ref) = (&index, &branch, &mut mb);
            let helper = scope.spawn(move || {
                let notify = done_tx;
                if ready_rx.recv().is_ok() {
                    idx.apply_stored(3, br, None, mb_ref).expect("3");
                    let _ = notify.send(());
                }
            });
            let mut paused = false;
            let _hook = with_walk_hook(move |point| {
                if point == WalkPoint::BeforeInsertChild && !paused {
                    paused = true;
                    let _ = ready_tx.send(());
                    let _ = done_rx.recv();
                }
            });
            index.apply_stored(2, &branch, None, &mut ma).expect("2");
            drop(_hook);
            helper.join().expect("helper");
        });
        assert_eq!(
            index.landing_mismatches.load(Ordering::Relaxed) - before,
            2,
            "round {round}"
        );
        let asked = contents(&branch);
        let score_of = |w: u32| {
            index
                .find_matches(&asked, false)
                .scores
                .get(&w)
                .copied()
                .unwrap_or(0)
        };
        assert_eq!((score_of(2), score_of(3)), (20, 20), "round {round}");
        index.apply_removed(2, &suffix, &mut ma);
        assert_eq!((score_of(2), score_of(3)), (5, 20), "round {round}");
        index.apply_removed(3, &suffix, &mut mb);
    }
    assert_eq!(index.arena.claim_exists.load(Ordering::Relaxed), ROUNDS);
}
