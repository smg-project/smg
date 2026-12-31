//! A fleet behind one system prompt: every conversation starts with the same head; past
//! `PARTIAL_CAP` prefix holders the head must be a run of its own, and the capped lookup must tell
//! the same as for a fleet that stored the head first.
#![expect(clippy::expect_used)]

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread::{self, ScopedJoinHandle},
    time::{Duration, Instant},
};

use kv_index::{
    ChainBlockMap, ChainIndex, ContentHash, ReferenceIndexer, SequenceHash, StoredBlock,
};

mod common;
use common::{blocks_of, content, Rng};

/// Must equal `PARTIAL_CAP` of `src/chain_index.rs`, where the index splits a run.
const PARTIAL_CAP: usize = 16;
const EVERY: [u64; 16] = [u64::MAX; 16];
const HEAD: u64 = 1;
const UNHELD: u64 = 2;
const FIRST: u64 = 3;

struct Fleet {
    index: ChainIndex,
    maps: Vec<ChainBlockMap>,
    reference: ReferenceIndexer,
}

impl Fleet {
    fn new(workers: usize) -> Self {
        let index = ChainIndex::with_max_workers(workers);
        for worker in 0..workers {
            assert_eq!(
                index.intern_worker(&format!("w{worker}")),
                Ok(worker as u32)
            );
        }
        Self {
            index,
            maps: (0..workers).map(|_| ChainBlockMap::default()).collect(),
            reference: ReferenceIndexer::new(),
        }
    }

    fn hold(&mut self, worker: usize, chain: &[StoredBlock]) {
        let (known, parent) = unheld(&self.maps[worker], chain);
        let id = worker as u32;
        self.index
            .apply_stored(id, &chain[known..], parent, &mut self.maps[worker])
            .expect("the index takes the store");
        self.reference
            .apply_stored(id, &chain[known..], parent)
            .expect("the reference takes the store");
    }
}

fn unheld(map: &ChainBlockMap, chain: &[StoredBlock]) -> (usize, Option<SequenceHash>) {
    let known = chain
        .iter()
        .take_while(|block| map.contains_key(block.seq_hash))
        .count();
    (known, known.checked_sub(1).map(|last| chain[last].seq_hash))
}

struct Shape {
    workers: usize,
    head: usize,
    lens: Vec<usize>,
}

impl Shape {
    fn generated(rng: &mut Rng, workers: usize) -> Self {
        let head = rng.range(1, 6);
        let conversations = rng.range(1, 2 * workers);
        Self {
            workers,
            head,
            lens: (0..conversations)
                .map(|_| head + rng.range(2, 24))
                .collect(),
        }
    }

    fn conversation(&self, c: usize) -> Vec<ContentHash> {
        let stream = |position| {
            if position < self.head {
                HEAD
            } else {
                FIRST + c as u64
            }
        };
        (0..self.lens[c])
            .map(|position| content(stream(position), position))
            .collect()
    }

    fn head(&self) -> Vec<ContentHash> {
        (0..self.head)
            .map(|position| content(HEAD, position))
            .collect()
    }

    fn fleet(&self, head_first: bool) -> Fleet {
        let mut fleet = Fleet::new(self.workers);
        let head = blocks_of(&self.head());
        if head_first {
            (0..self.workers).for_each(|worker| fleet.hold(worker, &head));
        }
        for c in 0..self.lens.len() {
            fleet.hold(c % self.workers, &blocks_of(&self.conversation(c)));
        }
        if !head_first {
            (0..self.workers).for_each(|worker| fleet.hold(worker, &head));
        }
        fleet
    }

    fn turns(&self, rng: &mut Rng, c: usize) -> Vec<Vec<ContentHash>> {
        let whole = self.conversation(c);
        let turn = whole[..rng.range(self.head + 1, whole.len())].to_vec();
        let mut longer = whole.clone();
        longer.extend((0..3).map(|position| content(UNHELD, position)));
        vec![whole, turn, longer]
    }

    fn heads(&self, rng: &mut Rng) -> Vec<Vec<ContentHash>> {
        let head = self.head();
        let part = head[..rng.range(1, self.head)].to_vec();
        let mut new = head.clone();
        new.extend((0..5).map(|position| content(UNHELD, position)));
        vec![head, part, new]
    }
}

fn told(
    index: &ChainIndex,
    request: &[ContentHash],
    within: &[u64],
    cap: usize,
    seed: u64,
) -> (Vec<(u32, u32)>, Vec<u32>) {
    let (mut stream, mut asked) = (Rng::new(seed), Vec::new());
    let mut kept = Vec::new();
    index.deepest_into(
        request,
        |content| content.0,
        within,
        cap,
        |under| {
            asked.push(under);
            stream.below(under as usize) as u32
        },
        &mut kept,
    );
    kept.sort_unstable();
    (kept, asked)
}

fn scores(index: &ChainIndex, request: &[ContentHash]) -> BTreeMap<u32, u32> {
    index
        .find_matches(request, false)
        .scores
        .into_iter()
        .collect()
}

fn some_workers(rng: &mut Rng) -> [u64; 16] {
    std::array::from_fn(|_| rng.next())
}

fn assert_told_alike(
    first: &Fleet,
    second: &Fleet,
    request: &[ContentHash],
    rng: &mut Rng,
    what: &str,
) {
    assert_eq!(
        scores(&first.index, request),
        first.reference.find_matches(request),
        "{what}: every holder with its score"
    );
    for within in [EVERY, some_workers(rng)] {
        for cap in [1usize, 3, 16, 40] {
            let seed = rng.next();
            assert_eq!(
                told(&first.index, request, &within, cap, seed),
                told(&second.index, request, &within, cap, seed),
                "{what}, cap {cap}: the workers kept, then the values the draw was asked under"
            );
        }
    }
}

fn assert_capped(fleet: &Fleet, what: &str) {
    let most = fleet.index.stats().max_partials;
    assert!(
        most <= PARTIAL_CAP,
        "{what}: a run carries {most} prefix holders, over the cap of {PARTIAL_CAP}"
    );
}

fn sizes(rng: &mut Rng) -> Vec<usize> {
    let mut sizes = vec![2, 8, PARTIAL_CAP + 1, PARTIAL_CAP + 2, 64, 65, 200, 512];
    sizes.extend((0..12).map(|_| rng.range(2, 90)));
    sizes
}

#[test]
fn a_turn_is_told_the_same_whether_the_fleet_stored_a_conversation_or_the_head_first() {
    let mut rng = Rng::new(0x5ea_1ed);
    for workers in sizes(&mut rng) {
        let shape = Shape::generated(&mut rng, workers);
        let (stored, measure) = (shape.fleet(false), shape.fleet(true));
        let mut requests = shape.heads(&mut rng);
        for c in 1..shape.lens.len() {
            requests.extend(shape.turns(&mut rng, c));
        }
        for request in &requests {
            let what = format!("{workers} workers, a request of {} blocks", request.len());
            assert_told_alike(&stored, &measure, request, &mut rng, &what);
        }
    }
}

#[test]
fn the_conversation_stored_first_is_told_as_any_other_past_the_prefix_holder_cap() {
    let mut rng = Rng::new(0xf1_25_70);
    for workers in sizes(&mut rng) {
        let mut shape = Shape::generated(&mut rng, workers);
        let more = workers.saturating_sub(shape.lens.len());
        shape.lens.extend((0..more).map(|_| shape.head + 2));
        let (stored, measure) = (shape.fleet(false), shape.fleet(true));
        assert_capped(&stored, &format!("{workers} workers"));
        let splits = stored.index.stats().splits_by_prefix_holders;
        if workers <= PARTIAL_CAP + 1 {
            assert_eq!(splits, 0, "{workers} workers");
            continue;
        }
        assert_eq!(splits, 1, "{workers} workers");
        for request in shape.turns(&mut rng, 0) {
            let what = format!(
                "{workers} workers, the first conversation to {} blocks",
                request.len()
            );
            assert_told_alike(&stored, &measure, &request, &mut rng, &what);
            let (kept, asked) = told(&stored.index, &request, &EVERY, 16, 7);
            assert_eq!((kept.len(), asked.len()), (16, 15), "{what}");
        }
    }
}

#[test]
fn the_capped_lookup_keeps_the_deepest_scores_of_the_reference_at_any_shape() {
    let mut rng = Rng::new(0xdee_9e57);
    let mut split = 0;
    for round in 0..24 {
        let workers = rng.range(2, 96);
        let mut fleet = Fleet::new(workers);
        let prompts: Vec<Vec<ContentHash>> = (0..rng.range(1, 3))
            .map(|prompt| {
                let len = rng.range(4, 40);
                (0..len)
                    .map(|position| content(1_000 * (round + 1) + prompt as u64, position))
                    .collect()
            })
            .collect();
        let mut chains: Vec<Vec<ContentHash>> = Vec::new();
        for stored in 0..rng.range(workers, 3 * workers) {
            let prompt = &prompts[rng.below(prompts.len())];
            let mut chain = prompt[..rng.range(1, prompt.len())].to_vec();
            let stream = 1_000 * (round + 1) + 100 + stored as u64;
            chain.extend((0..rng.range(0, 12)).map(|position| content(stream, position)));
            let (worker, blocks) = (rng.below(workers), blocks_of(&chain));
            fleet.hold(worker, &blocks);
            if rng.chance(1, 4) {
                let keep = rng.range(1, blocks.len());
                let gone: Vec<_> = blocks[keep..].iter().map(|block| block.seq_hash).collect();
                let map = &mut fleet.maps[worker];
                fleet.index.apply_removed(worker as u32, &gone, map);
                fleet.reference.apply_removed(worker as u32, &gone);
            }
            chains.push(chain);
        }
        assert_capped(&fleet, &format!("round {round}, {workers} workers"));
        split += fleet.index.stats().splits_by_prefix_holders;
        for chain in chains.iter().chain(&prompts) {
            let expected = fleet.reference.find_matches(chain);
            assert_eq!(scores(&fleet.index, chain), expected, "round {round}");
            let within = [EVERY, some_workers(&mut rng)][rng.below(2)];
            let named = |worker: &u32| within[*worker as usize / 64] >> (worker % 64) & 1 == 1;
            let mut deepest: Vec<u32> = expected
                .iter()
                .filter(|(worker, _)| named(worker))
                .map(|(_, &score)| score)
                .collect();
            deepest.sort_unstable_by(|left, right| right.cmp(left));
            for cap in [1usize, 4, 16, 64] {
                let (kept, asked) = told(&fleet.index, chain, &within, cap, rng.next());
                let mut depths: Vec<u32> = kept.iter().map(|&(_, score)| score).collect();
                depths.sort_unstable_by(|left, right| right.cmp(left));
                assert_eq!(
                    depths,
                    deepest[..cap.min(deepest.len())],
                    "round {round}, cap {cap}: the deepest scores"
                );
                assert!(
                    kept.iter()
                        .all(|(worker, score)| named(worker) && expected.get(worker) == Some(score)),
                    "round {round}, cap {cap}: {kept:?} of {expected:?}"
                );
                assert!(
                    kept.windows(2).all(|pair| pair[0].0 < pair[1].0),
                    "round {round}, cap {cap}: a worker is kept once: {kept:?}"
                );
                assert!(
                    deepest.len() > cap || asked.is_empty(),
                    "round {round}, cap {cap}: {} holders fit, the draw was asked {asked:?}",
                    deepest.len()
                );
            }
        }
    }
    assert!(split > 0, "no round split a run at its prefix holders");
}

#[test]
fn lanes_that_store_behind_one_head_at_once_end_with_the_head_a_run_of_its_own() {
    const LANES: usize = 40;
    const CONVERSATIONS: usize = 12;
    for round in 0..8u64 {
        let shape = Shape {
            workers: LANES,
            head: 1 + round as usize % 4,
            lens: vec![12; LANES * CONVERSATIONS],
        };
        let mut fleet = Fleet::new(LANES);
        let index = &fleet.index;
        let (start, done) = (AtomicBool::new(false), AtomicBool::new(false));
        let stored: Vec<AtomicUsize> = (0..LANES).map(|_| AtomicUsize::new(0)).collect();
        let looked = AtomicUsize::new(0);
        thread::scope(|scope| {
            let _ends = Ends(&done);
            let reader = scope.spawn(|| {
                if !begins(&start, &done) {
                    return;
                }
                for c in (0..shape.lens.len()).cycle() {
                    let ended = done.load(Ordering::Acquire);
                    let request = shape.conversation(c);
                    let whole = ((c % LANES) as u32, request.len() as u32);
                    let held = c / LANES < stored[c % LANES].load(Ordering::Acquire);
                    let fits = |holders: &[(u32, u32)]| {
                        let head = shape.head as u32;
                        let each = holders
                            .iter()
                            .all(|holder| *holder == whole || holder.1 == head);
                        each && (!held || holders.contains(&whole))
                    };
                    let every: Vec<(u32, u32)> = scores(index, &request).into_iter().collect();
                    assert!(fits(&every), "conversation {c}, stored {held}: {every:?}");
                    let (kept, _) = told(index, &request, &EVERY, 16, c as u64);
                    assert!(fits(&kept), "conversation {c}, stored {held}: {kept:?}");
                    looked.fetch_add(1, Ordering::Relaxed);
                    if ended {
                        return;
                    }
                }
            });
            let lanes: Vec<_> = fleet
                .maps
                .iter_mut()
                .enumerate()
                .map(|(lane, map)| {
                    let (shape, start, done, stored) = (&shape, &start, &done, &stored);
                    scope.spawn(move || {
                        if !begins(start, done) {
                            return;
                        }
                        for c in (lane..shape.lens.len()).step_by(LANES) {
                            let chain = blocks_of(&shape.conversation(c));
                            let (known, parent) = unheld(map, &chain);
                            index
                                .apply_stored(lane as u32, &chain[known..], parent, map)
                                .expect("the index takes the store");
                            stored[lane].fetch_add(1, Ordering::Release);
                        }
                    })
                })
                .collect();
            start.store(true, Ordering::Release);
            join_all(lanes, &done, vec![reader]);
        });
        let looked = looked.load(Ordering::Relaxed);
        assert!(looked > 0, "round {round}: the reader looked nothing up");
        for c in 0..shape.lens.len() {
            let chain = blocks_of(&shape.conversation(c));
            fleet
                .reference
                .apply_stored((c % LANES) as u32, &chain, None)
                .expect("the reference takes the store");
        }
        assert_eq!(fleet.index.debug_blocks(), fleet.reference.blocks());
        assert_capped(&fleet, &format!("round {round}, {LANES} lanes"));
        assert!(
            fleet.index.stats().splits_by_prefix_holders >= 1,
            "round {round}"
        );
        let measure = shape.fleet(true);
        let mut rng = Rng::new(round + 1);
        for c in [0, 1, LANES, shape.lens.len() - 1] {
            for request in shape.turns(&mut rng, c) {
                let what = format!("round {round}, conversation {c}");
                assert_told_alike(&fleet, &measure, &request, &mut rng, &what);
            }
        }
    }
}

/// Sets `done` where it is dropped. A spawn that the OS refuses panics ahead of [`join_all`],
/// and the scope then waits for every thread it started: this is what ends them.
struct Ends<'a>(&'a AtomicBool);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn begins(start: &AtomicBool, done: &AtomicBool) -> bool {
    while !start.load(Ordering::Acquire) {
        if done.load(Ordering::Acquire) {
            return start.load(Ordering::Acquire);
        }
        thread::yield_now();
    }
    true
}

/// Joins the writers, stops and joins the readers, and only then raises the first panic among
/// them: raised while a reader runs, it would leave the scope waiting for that reader.
fn join_all<'scope>(
    writers: Vec<ScopedJoinHandle<'scope, ()>>,
    done: &AtomicBool,
    readers: Vec<ScopedJoinHandle<'scope, ()>>,
) {
    let mut joined: Vec<thread::Result<()>> =
        writers.into_iter().map(ScopedJoinHandle::join).collect();
    done.store(true, Ordering::Release);
    joined.extend(readers.into_iter().map(ScopedJoinHandle::join));
    if let Some(Err(panic)) = joined.into_iter().find(Result::is_err) {
        std::panic::resume_unwind(panic);
    }
}

#[derive(Clone, Copy, Debug)]
enum Seventeenth {
    LeavesTheRun,
    EndsInTheRun,
    EvictsItsTail,
}

impl Seventeenth {
    const HEAD: usize = 4;
    const WATCHED: u32 = 16;

    fn run(round: usize) -> Vec<ContentHash> {
        (0..24)
            .map(|position| content(Self::stream(round), position))
            .collect()
    }

    fn stream(round: usize) -> u64 {
        (1 << 32) + 32 * round as u64
    }

    fn stores(self, run: &[ContentHash], round: usize, worker: u32) -> (Vec<ContentHash>, usize) {
        let head = &run[..Self::HEAD];
        match self {
            Self::LeavesTheRun => {
                let stream = Self::stream(round) + u64::from(worker);
                let own = (0..8).map(|position| content(stream, position));
                (head.iter().copied().chain(own).collect(), Self::HEAD + 8)
            }
            _ if (9..=Self::WATCHED).contains(&worker) => (run[..16].to_vec(), 16),
            Self::EvictsItsTail if worker == 17 => (run.to_vec(), Self::HEAD),
            _ => (head.to_vec(), Self::HEAD),
        }
    }
}

fn a_lookup_beside_the_split_scores_a_holder_all_it_stored(last: Seventeenth) {
    const ROUNDS: usize = 200;
    let Fleet {
        index, mut maps, ..
    } = Fleet::new(18);
    let requests: Vec<Vec<ContentHash>> = (0..ROUNDS)
        .map(|round| {
            last.stores(&Seventeenth::run(round), round, Seventeenth::WATCHED)
                .0
        })
        .collect();
    let (watched, looked) = (AtomicUsize::new(usize::MAX), AtomicUsize::new(0));
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let (index, requests, watched, looked, done) =
            (&index, &requests, &watched, &looked, &done);
        let _ends = Ends(done);
        let readers = (0..2)
            .map(|_| {
                scope.spawn(move || loop {
                    let ended = done.load(Ordering::Acquire);
                    let round = watched.load(Ordering::Acquire);
                    if let Some(request) = requests.get(round) {
                        let whole = (Seventeenth::WATCHED, request.len() as u32);
                        let every = scores(index, request);
                        assert_eq!(
                            every.get(&whole.0),
                            Some(&whole.1),
                            "{last:?}, round {round}: the score of worker {} among {every:?}",
                            whole.0
                        );
                        let (kept, _) = told(index, request, &EVERY, 16, round as u64);
                        assert!(
                            kept.contains(&whole),
                            "{last:?}, round {round}: {whole:?} is not among the kept {kept:?}"
                        );
                        looked.fetch_max(round + 1, Ordering::AcqRel);
                    }
                    if ended {
                        return;
                    }
                })
            })
            .collect();
        let writer = scope.spawn(move || {
            let mut hold = |worker: u32, chain: &[ContentHash], keep: usize| {
                let (blocks, map) = (blocks_of(chain), &mut maps[worker as usize]);
                index
                    .apply_stored(worker, &blocks, None, map)
                    .expect("the index takes the store");
                let gone: Vec<_> = blocks[keep..].iter().map(|block| block.seq_hash).collect();
                index.apply_removed(worker, &gone, map);
            };
            for round in 0..ROUNDS {
                let run = Seventeenth::run(round);
                hold(0, &run, run.len());
                for worker in 1..=17 {
                    if worker == 17 {
                        watched.store(round, Ordering::Release);
                        let until = Instant::now() + Duration::from_millis(10);
                        while looked.load(Ordering::Acquire) <= round && Instant::now() < until {
                            std::hint::spin_loop();
                        }
                    }
                    let (chain, keep) = last.stores(&run, round, worker);
                    hold(worker, &chain, keep);
                }
            }
        });
        join_all(vec![writer], done, readers);
    });
    assert_eq!(
        index.stats().splits_by_prefix_holders,
        ROUNDS,
        "{last:?}: one split a round"
    );
}

#[test]
fn a_lookup_beside_the_split_scores_a_holder_all_it_stored_when_a_store_leaves_the_run() {
    a_lookup_beside_the_split_scores_a_holder_all_it_stored(Seventeenth::LeavesTheRun);
}

#[test]
fn a_lookup_beside_the_split_scores_a_holder_all_it_stored_when_a_store_ends_in_the_run() {
    a_lookup_beside_the_split_scores_a_holder_all_it_stored(Seventeenth::EndsInTheRun);
}

#[test]
fn a_lookup_beside_the_split_scores_a_holder_all_it_stored_when_a_tail_is_evicted() {
    a_lookup_beside_the_split_scores_a_holder_all_it_stored(Seventeenth::EvictsItsTail);
}

/// Lookup and capped-selection invariants of [`kv_index::ChainIndex`]: partial-holder scoring,
/// draw clamping, reservoir tracking across partial ties and floor rises, and whole-word group
/// settlement.
mod chain_walk_invariants {
    use std::collections::BTreeMap;

    use kv_index::{ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

    use super::{
        common::{blocks_of, content},
        scores, EVERY,
    };

    fn chain_contents(stream: u64, len: usize) -> Vec<ContentHash> {
        (0..len).map(|pos| content(stream, pos)).collect()
    }

    fn seq_hashes(blocks: &[StoredBlock]) -> Vec<SequenceHash> {
        blocks.iter().map(|block| block.seq_hash).collect()
    }

    fn sorted_kept(kept: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut out = kept.to_vec();
        out.sort_unstable();
        out
    }

    fn fleet_index(workers: usize) -> (ChainIndex, Vec<ChainBlockMap>) {
        let index = ChainIndex::with_max_workers(workers);
        for worker in 0..workers {
            assert_eq!(
                index.intern_worker(&format!("w{worker}")),
                Ok(worker as u32)
            );
        }
        let maps = (0..workers).map(|_| ChainBlockMap::default()).collect();
        (index, maps)
    }

    fn store_prefix(
        index: &ChainIndex,
        maps: &mut [ChainBlockMap],
        worker: usize,
        blocks: &[StoredBlock],
    ) {
        let result = index.apply_stored(worker as u32, blocks, None, &mut maps[worker]);
        assert!(result.is_ok(), "prefix store failed: {result:?}");
    }

    #[test]
    fn partial_holder_is_scored_when_alive_and_full_holders_partition_word() {
        // One partial holder stays inline; two promote to a table and hit the `alive & !held` check.
        for partial_holders in [1usize, 2] {
            let (index, mut maps) = fleet_index(64);
            let contents = chain_contents(1, 4);
            let blocks = blocks_of(&contents);

            for worker in 0..partial_holders {
                store_prefix(&index, &mut maps, worker, &blocks[..2]);
            }
            for worker in partial_holders..64 {
                store_prefix(&index, &mut maps, worker, &blocks);
            }
            for (worker, map) in maps.iter_mut().enumerate().take(partial_holders) {
                index
                    .apply_stored(worker as u32, &blocks[2..3], Some(blocks[1].seq_hash), map)
                    .expect("partial child store");
            }

            let head = seq_hashes(&blocks[..2]);
            for (worker, map) in maps.iter_mut().enumerate().skip(partial_holders) {
                index.apply_removed(worker as u32, &head, map);
            }

            let stats = index.stats();
            assert_eq!(stats.runs_live, 2);
            assert_eq!(stats.partial_entries, partial_holders);
            let expected: BTreeMap<u32, u32> =
                (0..partial_holders as u32).map(|w| (w, 3)).collect();
            assert_eq!(scores(&index, &contents), expected);

            let mut kept = Vec::new();
            index.deepest_into(&contents, |c| c.0, &EVERY, 4, |_| 0, &mut kept);
            kept.sort_unstable();
            let expected_kept: Vec<(u32, u32)> =
                (0..partial_holders as u32).map(|w| (w, 3)).collect();
            assert_eq!(kept, expected_kept);
        }
    }

    #[test]
    fn deepest_into_clamps_out_of_range_draw_answers_to_last() {
        let (index, mut maps) = fleet_index(66);
        let full_contents = chain_contents(10, 4);
        let full_blocks = blocks_of(&full_contents);
        for worker in 0..4 {
            store_prefix(&index, &mut maps, worker, &full_blocks);
        }

        let mut kept = Vec::new();
        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &full_contents,
                |c| c.0,
                &EVERY,
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![4, 3]);
            assert_eq!(kept, vec![(3, 4), (2, 4)]);
        }

        let multi_contents = chain_contents(11, 4);
        let multi_blocks = blocks_of(&multi_contents);
        for worker in [0, 1, 64, 65] {
            store_prefix(&index, &mut maps, worker, &multi_blocks);
        }
        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &multi_contents,
                |c| c.0,
                &EVERY,
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![4, 3]);
            assert_eq!(kept, vec![(65, 4), (64, 4)]);
        }

        let partial_contents = chain_contents(12, 10);
        let partial_blocks = blocks_of(&partial_contents);
        store_prefix(&index, &mut maps, 0, &partial_blocks);
        store_prefix(&index, &mut maps, 1, &partial_blocks[..2]);
        store_prefix(&index, &mut maps, 2, &partial_blocks[..2]);
        store_prefix(&index, &mut maps, 3, &partial_blocks[..5]);

        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &partial_contents,
                |c| c.0,
                &[!1u64],
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![2]);
            assert_eq!(sorted_kept(&kept), vec![(1, 2), (3, 5)]);
        }
    }

    #[test]
    fn deepest_into_partial_single_slot_ties_grow_the_draw_domain() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(20, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        store_prefix(&index, &mut maps, 1, &blocks[..5]);
        store_prefix(&index, &mut maps, 2, &blocks[..2]);
        store_prefix(&index, &mut maps, 3, &blocks[..2]);
        store_prefix(&index, &mut maps, 4, &blocks[..2]);
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 4);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            2,
            |under| {
                asked.push(under);
                if under == 2 {
                    0
                } else {
                    1
                }
            },
            &mut kept,
        );
        assert_eq!(asked, vec![2, 3]);
        assert_eq!(sorted_kept(&kept), vec![(1, 5), (3, 2)]);
    }

    #[test]
    fn deepest_into_partial_eviction_keeps_the_draw_domain_while_floor_stays() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(21, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        for worker in 1..=4 {
            store_prefix(&index, &mut maps, worker, &blocks[..2]);
        }
        store_prefix(&index, &mut maps, 5, &blocks[..5]);
        store_prefix(&index, &mut maps, 6, &blocks[..2]);
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 6);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            3,
            |under| {
                asked.push(under);
                if under == 5 {
                    2
                } else {
                    0
                }
            },
            &mut kept,
        );
        assert_eq!(asked, vec![4, 3, 5]);
        assert_eq!(sorted_kept(&kept), vec![(2, 2), (3, 2), (5, 5)]);
    }

    #[test]
    fn deepest_into_partial_eviction_resets_the_draw_domain_when_floor_rises() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(22, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        store_prefix(&index, &mut maps, 1, &blocks[..2]);
        store_prefix(&index, &mut maps, 2, &blocks[..5]);
        store_prefix(&index, &mut maps, 3, &blocks[..5]);
        store_prefix(&index, &mut maps, 4, &blocks[..8]);
        store_prefix(&index, &mut maps, 5, &blocks[..5]);
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 5);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            3,
            |under| {
                asked.push(under);
                under - 1
            },
            &mut kept,
        );
        assert_eq!(asked, vec![3]);
        assert_eq!(sorted_kept(&kept), vec![(2, 5), (3, 5), (4, 8)]);
    }

    #[test]
    fn deepest_into_settle_replaces_shallower_kept_entries_without_spurious_draws() {
        let (index, mut maps) = fleet_index(16);
        let contents = chain_contents(40, 8);
        let blocks = blocks_of(&contents);

        for worker in 2..6 {
            store_prefix(&index, &mut maps, worker, &blocks);
        }
        for worker in 0..2 {
            store_prefix(&index, &mut maps, worker, &blocks[..4]);
        }
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 2);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert!(asked.is_empty());
        assert_eq!(sorted_kept(&kept), vec![(2, 8), (3, 8), (4, 8), (5, 8)]);

        for worker in 6..14 {
            store_prefix(&index, &mut maps, worker, &blocks);
        }
        asked.clear();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert_eq!(asked, vec![12, 11, 10, 9]);
        assert_eq!(kept, vec![(2, 8), (3, 8), (4, 8), (5, 8)]);
    }

    #[test]
    fn deepest_into_settle_counts_deeper_partial_entries_against_the_cap() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(50, 24);
        let blocks = blocks_of(&contents);

        for worker in 0..3 {
            store_prefix(&index, &mut maps, worker, &blocks[..8]);
        }
        store_prefix(&index, &mut maps, 5, &blocks);
        for worker in 3..5 {
            store_prefix(&index, &mut maps, worker, &blocks[..12]);
        }
        let stats = index.stats();
        assert_eq!(stats.runs_live, 2);
        assert_eq!(stats.partial_entries, 2);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert_eq!(asked, vec![3]);
        assert_eq!(sorted_kept(&kept), vec![(0, 8), (3, 12), (4, 12), (5, 24)]);

        asked.clear();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            5,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert_eq!(asked, vec![3, 2]);
        assert_eq!(
            sorted_kept(&kept),
            vec![(0, 8), (1, 8), (3, 12), (4, 12), (5, 24)]
        );
    }
}
