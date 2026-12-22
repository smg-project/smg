use std::{
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::Instant,
};

use kv_index::{
    ChainBlockMap, ContentHash, GroupKind, GroupViews, SequenceHash, ShardedChainIndex, StoredBlock,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::port::{BatchFacts, BatchOutcome},
    registry::WorkerRegistry,
    test_support::ready_worker,
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Shed, ShedReason, Trace},
        overlap,
        view::{AffinityHolder, RequestFacts, WorkerId},
        Affinity, PoolAffinity,
    },
    store::{MemoryStore, Registrant, Signals, WorkerFacts},
    worker_host::{
        objects::tests::{stored_chain, stored_state_group},
        Members,
    },
};

const MODEL: &str = "m";
const OTHER: &str = "another";
const A: &str = "http://a:8000";
const B: &str = "http://b:8000";
const C: &str = "http://c:8000";
/// The instant every request of a case is decided at, in microseconds.
const NOW: u64 = 10_000_000;

struct Bed {
    store: MemoryStore,
    objects: Arc<Objects<Members>>,
    tables: Arc<KvTables>,
    trees: Arc<SentTrees>,
    indexes: EventIndexes<Members>,
}

impl Bed {
    fn new() -> Self {
        let tables = Arc::new(KvTables::default());
        let registry = Arc::new(WorkerRegistry::<Members>::new());
        let trees = Arc::new(SentTrees::default());
        let objects = Objects::new(registry)
            .with_kv_tables(Arc::clone(&tables))
            .with_sent_trees(Arc::clone(&trees));
        let objects = Arc::new(objects);
        let indexes = EventIndexes::new(Arc::clone(&tables), &objects, Arc::clone(&trees));
        Self {
            store: MemoryStore::new(),
            objects,
            tables,
            trees,
            indexes,
        }
    }

    fn row(&self, key: &str, model: &str) -> WorkerId {
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec![model.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    fn leaves(&self, id: WorkerId) {
        let row = self.objects.read_row(id).expect("the row stands");
        let removed = self.objects.remove(&self.store, id, row.revision);
        assert!(removed.is_some());
    }

    fn stores(&self, id: WorkerId, contents: &[u64]) {
        let outcome = stored_chain(&self.tables, id, 1, contents);
        assert_eq!(outcome, BatchOutcome::Applied);
    }

    fn index(&self) -> Arc<dyn CacheIndex> {
        self.indexes.index(MODEL).expect("the model's index")
    }

    fn list(&self) -> List {
        let affinity = Affinity::default();
        let (tables, trees) = (Arc::clone(&self.tables), Arc::clone(&self.trees));
        let indexes = EventIndexes::new(tables, &self.objects, trees);
        affinity.set_indexes(Arc::new(indexes));
        let mut document = PolicySpec::preset("cache_aware").expect("the preset");
        document.generation = 1;
        List {
            affinity,
            pool: PoolAffinity::default(),
            spec: AppliedSpec::validate(&document).expect("the preset validates"),
            workers: [A, B, C].map(|address| ready_worker(address, MODEL)).into(),
            ids: (1..=3).map(WorkerId).collect(),
        }
    }
}

struct List {
    affinity: Affinity,
    pool: PoolAffinity,
    spec: AppliedSpec,
    workers: Vec<Arc<dyn Worker>>,
    ids: Vec<WorkerId>,
}

impl List {
    fn holders(&self, hashes: &[u64]) -> Vec<(u32, u32)> {
        let mut facts = RequestFacts {
            model: MODEL,
            block_hashes: hashes,
            now_micros: NOW,
            ..RequestFacts::default()
        };
        let held = |holder: &AffinityHolder| (holder.row, holder.overlap_blocks);
        let mut named = Vec::new();
        overlap::decide(
            &self.affinity,
            &self.pool,
            &self.spec,
            &self.workers,
            &self.ids,
            &mut facts,
            None,
            |_| None,
            || None,
            |_| true,
            |request| {
                let rows = request.named.expect("the preset is named its rows");
                named = rows.holders.iter().map(held).collect();
                Decision::Shed(Shed {
                    reason: ShedReason::PolicyDeclined,
                    emptied_by: "a case",
                    retry_after_secs: 0,
                    wait_allowed: false,
                    amount: None,
                    side: None,
                    trace: Trace::default(),
                })
            },
        );
        named
    }
}

fn deepest(index: &dyn CacheIndex, hashes: &[u64], within: u64, cap: usize) -> Vec<(u32, u32)> {
    let mut kept = Vec::new();
    index.deepest_into(hashes, 1, &[within], cap, &mut |_| 0, &mut kept);
    kept.sort_unstable();
    kept
}

#[test]
fn a_stored_chain_is_named_under_its_workers_number_within_the_cap() {
    let bed = Bed::new();
    let (a, b) = (bed.row(A, MODEL), bed.row(B, MODEL));
    bed.stores(a, &[1, 2, 3]);
    bed.stores(b, &[1, 2]);
    let index = bed.index();
    let first = index.worker_number(A).expect("a's number");
    let second = index.worker_number(B).expect("b's number");
    assert_ne!(first, second);
    assert_eq!(index.worker_blocks(first), 3);
    assert_eq!(index.worker_blocks(second), 2);
    let request = [1, 2, 3, 4];
    let both = (1 << first) | (1 << second);
    let mut whole = vec![(first, 3), (second, 2)];
    whole.sort_unstable();
    assert_eq!(deepest(&*index, &request, both, 8), whole);
    assert_eq!(deepest(&*index, &request, 1 << second, 8), [(second, 2)]);
    assert_eq!(deepest(&*index, &request, both, 1), [(first, 3)]);
}

#[test]
fn a_row_with_a_place_and_no_batch_has_its_number_and_no_block() {
    let bed = Bed::new();
    let (a, b) = (bed.row(A, MODEL), bed.row(B, MODEL));
    let empty = bed.index();
    assert!(!empty.holds_a_block(), "no block yet");
    bed.stores(a, &[1]);
    assert!(
        empty.holds_a_block(),
        "the same lending says the first block"
    );
    let index = bed.index();
    let quiet = index.worker_number(B).expect("its place stands");
    assert_eq!(index.worker_blocks(quiet), 0);
    assert_eq!(bed.tables.cursor(b, 0), None, "no batch ran through it");
    assert_eq!(deepest(&*index, &[1], 1 << quiet, 8), []);
    bed.leaves(a);
    assert!(!index.holds_a_block(), "its last block left");
    assert!(!empty.holds_a_block());
}

#[test]
fn a_number_taken_again_names_the_worker_that_took_it() {
    let bed = Bed::new();
    let (a, b) = (bed.row(A, MODEL), bed.row(B, MODEL));
    bed.stores(a, &[1, 2]);
    bed.stores(b, &[9]);
    let list = bed.list();
    assert_eq!(list.holders(&[5, 6, 7]), []);
    let older = bed.index();
    let number = older.worker_number(A).expect("a's number");
    let reused = older.numbers_reused();
    bed.leaves(a);
    assert_eq!(older.worker_blocks(number), 0, "its blocks left with it");
    assert_eq!(older.numbers_reused(), reused, "a removal alone");
    let c = bed.row(C, MODEL);
    bed.stores(c, &[5, 6, 7]);
    let newer = bed.index();
    assert_eq!(newer.worker_number(C), Some(number), "the freed number");
    assert_eq!(newer.worker_number(A), None);
    assert_eq!(list.holders(&[5, 6, 7]), [(2, 3)]);
    assert_eq!(older.worker_blocks(number), 3);
    assert_eq!(deepest(&*older, &[5, 6, 7], 1 << number, 8), [(number, 3)]);
    assert_eq!(older.numbers_reused(), reused + 1);
    assert_eq!(newer.numbers_reused(), reused + 1);
}

#[test]
fn a_row_of_another_model_and_a_row_that_left_have_no_number() {
    let bed = Bed::new();
    let (a, b) = (bed.row(A, MODEL), bed.row(B, OTHER));
    bed.stores(a, &[1]);
    bed.stores(b, &[1]);
    let index = bed.index();
    assert!(index.worker_number(A).is_some());
    assert_eq!(index.worker_number(B), None, "another model's lane");
    assert_eq!(index.worker_number("http://nobody:8000"), None);
    bed.leaves(a);
    assert_eq!(index.worker_number(A), None);
    assert!(bed.indexes.index(MODEL).is_none(), "its last row left");
    assert!(bed.indexes.index(OTHER).is_some());
}

#[test]
fn a_lent_index_holds_the_worker_objects_weakly() {
    let bed = Bed::new();
    let a = bed.row(A, MODEL);
    bed.stores(a, &[1]);
    let index = bed.index();
    let number = index.worker_number(A).expect("a's number");
    let Bed {
        objects, indexes, ..
    } = bed;
    let held = Arc::downgrade(&objects);
    drop(objects);
    assert!(held.upgrade().is_none(), "nothing lent holds the holder");
    assert_eq!(index.worker_number(A), None, "no holder is left to ask");
    assert_eq!(index.worker_blocks(number), 1, "the tables' own count");
    drop(indexes);
}

#[test]
fn the_block_size_is_the_tables_of_record() {
    let bed = Bed::new();
    assert_eq!(bed.indexes.block_size(MODEL), None);
    bed.tables.set_block_size(MODEL, 16);
    assert_eq!(bed.indexes.block_size(MODEL), Some(16));
    assert_eq!(bed.indexes.block_size(OTHER), None);
}

#[test]
fn a_single_requests_phase_is_lent_the_models_tree_and_a_side_none() {
    let bed = Bed::new();
    let lent = bed.indexes.token_tree(MODEL, Phase::Single);
    let lent = lent.expect("a single request's tree");
    assert_eq!(lent.page_size(), 2, "a block hash is a page");
    let again = bed.indexes.token_tree(MODEL, Phase::Single);
    assert!(Arc::ptr_eq(&lent, &again.expect("the same tree")));
    assert!(Arc::ptr_eq(&lent, &bed.trees.token_tree(MODEL)));
    let other = bed.indexes.token_tree(OTHER, Phase::Single);
    assert!(!Arc::ptr_eq(&lent, &other.expect("another model's tree")));
    for phase in [Phase::Prefill, Phase::Decode, Phase::Encode, Phase::Single] {
        let side = phase != Phase::Single;
        assert_eq!(bed.indexes.token_tree(MODEL, phase).is_none(), side);
        assert!(bed.indexes.string_tree(MODEL, phase).is_none());
    }
}

#[test]
fn a_row_that_leaves_is_taken_out_of_the_trees_at_their_next_pass() {
    let bed = Bed::new();
    let (a, _b) = (bed.row(A, MODEL), bed.row(B, MODEL));
    let trees = [MODEL, OTHER].map(|model| bed.trees.token_tree(model));
    for tree in &trees {
        tree.insert_tokens(&[1, 2, 3, 4], A);
        tree.insert_tokens(&[1, 2, 5, 6], B);
    }
    let spec = AppliedSpec::unbound();
    let now = Instant::now();
    assert!(bed.trees.due(&spec, now).is_none(), "nobody left yet");
    bed.leaves(a);
    let sizes = |worker: &str| {
        trees
            .clone()
            .map(|tree| tree.tenant_token_size(&worker.into()))
    };
    assert_eq!(sizes(A), [4, 4], "the turn walks no tree");
    bed.trees.due(&spec, now).expect("a worker left").run();
    assert_eq!((sizes(A), sizes(B)), ([0, 0], [4, 4]));
    assert!(bed.trees.due(&spec, now).is_none(), "told once");
}

#[test]
fn multi_shard_event_index_lookup_and_reuse_stay_dense_across_shards() {
    let bed = Bed::new();
    let mut rows = Vec::new();
    let mut nums = Vec::new();
    for at in 0..72usize {
        let addr = format!("http://w{at}:8000");
        let id = bed.row(&addr, MODEL);
        let depth = if at % 18 == 0 { 3 } else { 2 };
        bed.stores(id, &[11, 22, 33][..depth]);
        rows.push(id);
    }
    let index = bed.index();
    for at in 0..72usize {
        let num = index
            .worker_number(&format!("http://w{at}:8000"))
            .expect("indexed worker");
        assert!(num < 1_024, "dense worker number {num}");
        nums.push(num);
    }
    assert_eq!(index.worker_blocks(1_024), 0);
    assert_eq!(index.worker_blocks(u32::MAX), 0);
    assert_eq!(bed.tables.index_entries(), [(MODEL.into(), 20)]);

    let mask_of = |ids: &[u32]| {
        let top = ids.iter().copied().max().map_or(0, |id| id as usize + 1);
        let mut mask = vec![0u64; top.div_ceil(64)];
        for &id in ids {
            mask[id as usize / 64] |= 1u64 << (id % 64);
        }
        mask
    };
    let deepest_ids = [nums[0], nums[18], nums[36], nums[54]];

    // Short slice (3 words): shard 1 has only 1 word, exercising `.min(within.len())`.
    let short_ids = [nums[0], nums[1], nums[8]];
    let short_mask = mask_of(&short_ids);
    assert_eq!(short_mask.len(), 3);
    let mut kept = Vec::new();
    index.deepest_into(&[11, 22, 33], 4, &short_mask, 4, &mut |_| 0, &mut kept);
    kept.sort_unstable();
    let mut short_expected = vec![(nums[0], 3), (nums[1], 2), (nums[8], 2)];
    short_expected.sort_unstable();
    assert_eq!(kept, short_expected);

    // Cap 2 fills `kept` with depths 2 and 3, so raising the cut keeps `nums[0]` while `nums[8]` joins.
    for (pick, tie) in [(0u32, nums[1]), (1u32, nums[8])] {
        let mut asked = Vec::new();
        let mut ask = |n: u32| {
            asked.push(n);
            pick
        };
        index.deepest_into(&[11, 22, 33], 4, &short_mask, 2, &mut ask, &mut kept);
        assert_eq!(kept, [(nums[0], 3), (tie, 2)]);
        assert_eq!(asked, [2], "drawn between the two depth-2 workers");
    }

    let all_mask = mask_of(&nums);
    let mut winners = Vec::with_capacity(deepest_ids.len());
    for pick in 0..4u32 {
        let mut one = Vec::new();
        let mut asked = Vec::new();
        let mut draw = |n: u32| {
            assert_eq!(n, 4, "drawn among the four depth-3 workers");
            asked.push(n);
            pick
        };
        index.deepest_into(&[11, 22, 33], 4, &all_mask, 1, &mut draw, &mut one);
        assert_eq!(asked, [4]);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].1, 3);
        assert!(
            one.capacity() <= 8,
            "bounded cap=1 buffer: {}",
            one.capacity()
        );
        winners.push(one[0].0);
    }
    winners.sort_unstable();
    let mut expected_deepest = deepest_ids;
    expected_deepest.sort_unstable();
    assert_eq!(winners, expected_deepest);

    index.deepest_into(&[999], 4, &mask_of(&nums), 4, &mut |_| 0, &mut kept);
    assert!(kept.is_empty());

    assert_eq!(
        stored_chain(&bed.tables, rows[10], 2, &[77, 88]),
        BatchOutcome::Applied
    );
    index.deepest_into(&[77, 88], 4, &mask_of(&nums), 4, &mut |_| 0, &mut kept);
    assert_eq!(kept, [(nums[10], 2)]);

    for draw_last in [false, true] {
        index.deepest_into(
            &[11, 22, 33],
            4,
            &mask_of(&nums),
            6,
            &mut |n| if draw_last { n - 1 } else { 0 },
            &mut kept,
        );
        assert_eq!(kept.len(), 6);
        assert_eq!(kept.iter().filter(|&&(_, d)| d == 3).count(), 4);
        assert_eq!(kept.iter().filter(|&&(_, d)| d == 2).count(), 2);
        for &id in &deepest_ids {
            assert!(kept.contains(&(id, 3)), "missing depth-3 worker {id}");
        }
        let mut ids: Vec<u32> = kept.iter().map(|&(w, _)| w).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 6);
        assert!(ids.iter().all(|id| nums.contains(id)));
    }

    let tied: Vec<u32> = nums
        .iter()
        .copied()
        .filter(|&n| n != nums[0] && n != nums[18] && n != nums[36] && n != nums[54])
        .collect();
    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&tied),
        4,
        &mut |n| n - 1,
        &mut kept,
    );
    assert_eq!(kept.len(), 4);
    assert!(kept.iter().all(|&(_, d)| d == 2));

    let shard1: Vec<u32> = nums
        .iter()
        .copied()
        .filter(|&n| (128..256).contains(&n))
        .collect();
    assert!(!shard1.is_empty());
    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&shard1),
        4,
        &mut |_| 0,
        &mut kept,
    );
    assert_eq!(kept.len(), 4);
    assert!(kept.iter().all(|&(w, _)| shard1.contains(&w)));

    assert!(nums[18] >= 128, "expected shard > 0 worker");
    assert_eq!(
        stored_state_group(&bed.tables, rows[18], 2, (1, &[11, 22, 33]), 4, &[11]),
        BatchOutcome::Applied
    );
    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&[nums[18]]),
        4,
        &mut |_| 0,
        &mut kept,
    );
    assert_eq!(kept, [(nums[18], 1)]);

    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&[nums[0], nums[8], nums[18]]),
        2,
        &mut |_| 0,
        &mut kept,
    );
    kept.sort_unstable();
    let mut top_two = vec![(nums[0], 3), (nums[8], 2)];
    top_two.sort_unstable();
    assert_eq!(kept, top_two);

    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&[nums[0], nums[8], nums[18]]),
        3,
        &mut |_| 0,
        &mut kept,
    );
    kept.sort_unstable();
    let mut all_three = vec![(nums[0], 3), (nums[8], 2), (nums[18], 1)];
    all_three.sort_unstable();
    assert_eq!(kept, all_three);

    index.deepest_into(
        &[11, 22, 33],
        4,
        &mask_of(&nums),
        6,
        &mut |n| n - 1,
        &mut kept,
    );
    assert_eq!(kept.len(), 6);
    assert_eq!(kept.iter().filter(|&&(_, d)| d == 3).count(), 3);
    assert_eq!(kept.iter().filter(|&&(_, d)| d == 2).count(), 3);
    for id in [nums[0], nums[36], nums[54]] {
        assert!(kept.contains(&(id, 3)), "missing depth-3 worker {id}");
    }

    index.deepest_into(&[11, 22, 33], 4, &mask_of(&nums), 0, &mut |_| 0, &mut kept);
    assert!(kept.is_empty());

    let departed = *nums.last().expect("last worker number");
    let reused_before = index.numbers_reused();
    bed.leaves(*rows.last().expect("last row"));
    let fresh_row = bed.row("http://replacement:8000", MODEL);
    bed.stores(fresh_row, &[11]);
    let fresh = index
        .worker_number("http://replacement:8000")
        .expect("replacement number");
    assert_eq!(fresh, departed);
    assert_eq!(index.numbers_reused(), reused_before + 1);
    index.deepest_into(&[11, 22], 4, &mask_of(&[fresh]), 4, &mut |_| 0, &mut kept);
    assert_eq!(kept, [(fresh, 1)]);
    let peer = nums
        .iter()
        .copied()
        .find(|&id| id != fresh && id % 128 == fresh % 128)
        .expect("same local id on another shard");
    assert_ne!(peer / 128, fresh / 128);
    index.deepest_into(&[11, 22], 4, &mask_of(&[peer]), 4, &mut |_| 0, &mut kept);
    assert_eq!(kept, [(peer, 2)]);
}

fn blk(h: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    }
}

fn sharded_deepest(
    index: &ShardedChainIndex,
    groups: &GroupViews,
    hashes: &[u64],
    within: &[u64],
    cap: usize,
    shard_gen: impl FnMut(usize) -> (u64, bool),
) -> Vec<(u32, u32)> {
    let mut kept = Vec::new();
    overlap::deepest_sharded_within_groups(
        index,
        2,
        groups,
        shard_gen,
        hashes,
        4,
        within,
        cap,
        &mut |_| 0,
        &mut kept,
    );
    kept
}

fn add_state_cap(groups: &GroupViews, worker: u32, main: &[u64], kept: &[u64]) {
    let view = groups.get_or_create(worker);
    view.learn(1, Some(GroupKind::State), 4);
    let main_pairs: Vec<_> = main
        .iter()
        .map(|&h| (SequenceHash(h), ContentHash(h)))
        .collect();
    let kept_seqs: Vec<_> = kept.iter().map(|&h| SequenceHash(h)).collect();
    view.main_stored(None, &main_pairs);
    view.group_stored(1, &kept_seqs);
}

fn clear_lane(tables: &KvTables, row: WorkerId, seq: u64) {
    let facts = BatchFacts {
        sequence: seq,
        ..BatchFacts::default()
    };
    let outcome = tables.admit_through(row, 0, facts, &mut |lane| {
        let mut map = std::mem::take(lane.map());
        lane.cleared(&mut map);
        *lane.map() = map;
    });
    assert_eq!(outcome, BatchOutcome::Applied);
}

#[test]
fn cross_shard_handoff_keeps_holds_a_block_true() {
    use std::sync::Barrier;

    let bed = Bed::new();
    let rows: Vec<_> = (0..9usize)
        .map(|at| bed.row(&format!("http://h{at}:8000"), MODEL))
        .collect();
    let index = bed.index();
    let n0 = index.worker_number("http://h0:8000").expect("shard 0");
    let n8 = index.worker_number("http://h8:8000").expect("shard 1");
    assert!(n0 < 128 && (128..256).contains(&n8));
    assert!(!index.holds_a_block());

    let remove_one = |row: WorkerId, seq: u64, stored_seq: u64, content: u64| {
        let facts = BatchFacts {
            sequence: seq,
            ..BatchFacts::default()
        };
        let outcome = bed.tables.admit_through(row, 0, facts, &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.removed(&[SequenceHash(1_000 * stored_seq + content)], &mut map);
            *lane.map() = map;
        });
        assert_eq!(outcome, BatchOutcome::Applied);
    };

    assert_eq!(
        stored_chain(&bed.tables, rows[0], 1, &[11, 22]),
        BatchOutcome::Applied
    );
    assert!(index.holds_a_block());
    assert_eq!(
        stored_chain(&bed.tables, rows[0], 2, &[33]),
        BatchOutcome::Applied
    );
    assert!(index.holds_a_block());
    remove_one(rows[0], 3, 1, 22);
    assert!(index.holds_a_block());
    remove_one(rows[0], 4, 2, 33);
    assert!(index.holds_a_block());

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let started = Barrier::new(2);
    let done = AtomicBool::new(false);
    let reads = AtomicUsize::new(0);
    let (mut seq0, mut seq8) = (4u64, 0u64);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        scope.spawn(|| {
            started.wait();
            loop {
                assert!(index.holds_a_block());
                reads.fetch_add(1, Ordering::Relaxed);
                if done.load(Ordering::Acquire) {
                    break;
                }
            }
        });
        started.wait();
        for _ in 0..500 {
            seq8 += 1;
            assert_eq!(
                stored_chain(&bed.tables, rows[8], seq8, &[44]),
                BatchOutcome::Applied
            );
            seq0 += 1;
            clear_lane(&bed.tables, rows[0], seq0);

            seq0 += 1;
            assert_eq!(
                stored_chain(&bed.tables, rows[0], seq0, &[11]),
                BatchOutcome::Applied
            );
            seq8 += 1;
            remove_one(rows[8], seq8, seq8 - 1, 44);
        }
    });
    assert!(reads.load(Ordering::Relaxed) > 0);
    assert!(index.holds_a_block());

    let started = Barrier::new(3);
    let done = AtomicBool::new(false);
    let concurrent_reads = AtomicUsize::new(0);
    let turn = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        scope.spawn(|| {
            let _stop = Stop(&done);
            started.wait();
            for step in 0..200usize {
                while !done.load(Ordering::Acquire) && turn.load(Ordering::Acquire) != step * 3 {
                    std::hint::spin_loop();
                }
                if done.load(Ordering::Acquire) {
                    break;
                }
                seq8 += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[8], seq8, &[44]),
                    BatchOutcome::Applied
                );
                assert!(index.worker_blocks(n8) > 0);
                turn.store(step * 3 + 1, Ordering::Release);
                while !done.load(Ordering::Acquire) && turn.load(Ordering::Acquire) != step * 3 + 2
                {
                    std::hint::spin_loop();
                }
                if done.load(Ordering::Acquire) {
                    break;
                }
                seq8 += 1;
                remove_one(rows[8], seq8, seq8 - 1, 44);
                turn.store((step + 1) * 3, Ordering::Release);
            }
        });
        scope.spawn(|| {
            let _stop = Stop(&done);
            started.wait();
            loop {
                assert!(index.holds_a_block());
                concurrent_reads.fetch_add(1, Ordering::Relaxed);
                if done.load(Ordering::Acquire) {
                    break;
                }
            }
        });
        started.wait();
        for step in 0..200usize {
            while !done.load(Ordering::Acquire) && turn.load(Ordering::Acquire) != step * 3 + 1 {
                std::hint::spin_loop();
            }
            if done.load(Ordering::Acquire) {
                break;
            }
            seq0 += 1;
            clear_lane(&bed.tables, rows[0], seq0);
            seq0 += 1;
            assert_eq!(
                stored_chain(&bed.tables, rows[0], seq0, &[11]),
                BatchOutcome::Applied
            );
            assert!(index.worker_blocks(n0) > 0);
            turn.store(step * 3 + 2, Ordering::Release);
        }
        while !done.load(Ordering::Acquire) && turn.load(Ordering::Acquire) != 200 * 3 {
            std::hint::spin_loop();
        }
    });
    assert!(concurrent_reads.load(Ordering::Relaxed) > 0);
    assert!(index.holds_a_block());

    seq0 += 1;
    remove_one(rows[0], seq0, seq0 - 1, 11);
    assert!(!index.holds_a_block());
    seq0 += 1;
    remove_one(rows[0], seq0, 99, 99);
    assert!(!index.holds_a_block());
    bed.leaves(rows[1]);
    assert!(!index.holds_a_block());

    seq8 += 1;
    assert_eq!(
        stored_chain(&bed.tables, rows[8], seq8, &[55]),
        BatchOutcome::Applied
    );
    assert!(index.holds_a_block());
    bed.leaves(rows[8]);
    assert!(!index.holds_a_block());
}

fn run_coordinated_rounds<S>(
    rounds: usize,
    state: &mut S,
    mut writer_step: impl FnMut(&mut S, usize),
    mut cleanup: impl FnMut(&mut S, usize),
    mut reader_round: impl FnMut(&AtomicBool) + Send,
) {
    use std::sync::mpsc;

    struct Finish<'a>(&'a AtomicBool);
    impl Drop for Finish<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let round_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (go_tx, go_rx) = mpsc::sync_channel::<()>(0);
        let (settle_tx, settle_rx) = mpsc::sync_channel::<()>(0);
        let _finish = Finish(&round_done);
        let round_done_ref = &round_done;
        scope.spawn(move || {
            while go_rx.recv().is_ok() {
                reader_round(round_done_ref);
                if settle_tx.send(()).is_err() {
                    break;
                }
            }
        });
        for round in 0..rounds {
            round_done.store(false, Ordering::Release);
            if go_tx.send(()).is_err() {
                break;
            }
            writer_step(state, round);
            round_done.store(true, Ordering::Release);
            if settle_rx.recv().is_err() {
                break;
            }
            cleanup(state, round);
        }
    });
}

#[test]
fn cross_shard_prefix_handoff_never_false_misses() {
    let bed = Bed::new();
    let rows: Vec<_> = (0..10usize)
        .map(|at| bed.row(&format!("http://p{at}:8000"), MODEL))
        .collect();
    let index = bed.index();
    let n0 = index.worker_number("http://p0:8000").expect("shard 0");
    let n8 = index.worker_number("http://p8:8000").expect("shard 1");
    assert!(n0 < 128 && (128..256).contains(&n8));

    // Anchor both shards nonempty throughout the handoff.
    assert_eq!(
        stored_chain(&bed.tables, rows[1], 1, &[99]),
        BatchOutcome::Applied
    );
    assert_eq!(
        stored_chain(&bed.tables, rows[9], 1, &[88]),
        BatchOutcome::Applied
    );
    assert_eq!(
        stored_chain(&bed.tables, rows[0], 1, &[11, 22]),
        BatchOutcome::Applied
    );

    let remove_pair = |row: WorkerId, seq: u64, stored_seq: u64| {
        let facts = BatchFacts {
            sequence: seq,
            ..BatchFacts::default()
        };
        let outcome = bed.tables.admit_through(row, 0, facts, &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.removed(
                &[
                    SequenceHash(1_000 * stored_seq + 11),
                    SequenceHash(1_000 * stored_seq + 22),
                ],
                &mut map,
            );
            *lane.map() = map;
        });
        assert_eq!(outcome, BatchOutcome::Applied);
    };

    let mut both = vec![0u64; (n8 as usize + 1).div_ceil(64)];
    both[n0 as usize / 64] |= 1u64 << (n0 % 64);
    both[n8 as usize / 64] |= 1u64 << (n8 % 64);

    // One single-direction handoff per coordinated round settles well below the 16-pass bound.
    let reads = AtomicUsize::new(0);
    let (mut seq0, mut seq8) = (1u64, 0u64);
    run_coordinated_rounds(
        500,
        &mut (),
        |(), round| {
            if round % 2 == 0 {
                seq8 += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[8], seq8, &[11, 22]),
                    BatchOutcome::Applied
                );
                seq0 += 1;
                clear_lane(&bed.tables, rows[0], seq0);
            } else {
                seq0 += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[0], seq0, &[11, 22]),
                    BatchOutcome::Applied
                );
                seq8 += 1;
                remove_pair(rows[8], seq8, seq8 - 1);
            }
        },
        |(), _| {},
        |round_done| {
            let mut kept = Vec::new();
            loop {
                index.deepest_into(&[11, 22], 4, &both, 4, &mut |_| 0, &mut kept);
                assert!(
                    !kept.is_empty() && kept.iter().all(|&(_, d)| d == 2),
                    "false miss during cross-shard prefix handoff: {kept:?}"
                );
                reads.fetch_add(1, Ordering::Relaxed);
                if round_done.load(Ordering::Acquire) {
                    break;
                }
            }
        },
    );
    assert!(reads.load(Ordering::Relaxed) > 0);

    let extend_22 = |row: WorkerId, seq: u64, base_seq: u64| {
        let block = StoredBlock {
            seq_hash: SequenceHash(1_000 * seq + 22),
            content_hash: ContentHash(22),
        };
        let facts = BatchFacts {
            sequence: seq,
            ..BatchFacts::default()
        };
        let outcome = bed.tables.admit_through(row, 0, facts, &mut |lane| {
            let mut map = std::mem::take(lane.map());
            let placed = lane.stored(
                &[block],
                Some(SequenceHash(1_000 * base_seq + 11)),
                &mut map,
            );
            *lane.map() = map;
            placed.expect("extend");
        });
        assert_eq!(outcome, BatchOutcome::Applied);
    };
    let drop_22 = |row: WorkerId, seq: u64, stored_seq: u64| {
        let facts = BatchFacts {
            sequence: seq,
            ..BatchFacts::default()
        };
        let outcome = bed.tables.admit_through(row, 0, facts, &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.removed(&[SequenceHash(1_000 * stored_seq + 22)], &mut map);
            *lane.map() = map;
        });
        assert_eq!(outcome, BatchOutcome::Applied);
    };
    let base0 = seq0;
    seq8 += 1;
    let base8 = seq8;
    assert_eq!(
        stored_chain(&bed.tables, rows[8], base8, &[11]),
        BatchOutcome::Applied
    );
    let mut seq0_22 = base0;
    let mut seq8_22 = 0u64;
    let suffix_reads = AtomicUsize::new(0);
    run_coordinated_rounds(
        500,
        &mut (),
        |(), round| {
            if round % 2 == 0 {
                seq8 += 1;
                seq8_22 = seq8;
                extend_22(rows[8], seq8_22, base8);
                seq0 += 1;
                drop_22(rows[0], seq0, seq0_22);
            } else {
                seq0 += 1;
                seq0_22 = seq0;
                extend_22(rows[0], seq0_22, base0);
                seq8 += 1;
                drop_22(rows[8], seq8, seq8_22);
            }
        },
        |(), _| {},
        |round_done| {
            let mut kept = Vec::new();
            loop {
                index.deepest_into(&[11, 22], 4, &both, 1, &mut |_| 0, &mut kept);
                assert!(
                    kept.len() == 1 && kept[0].1 == 2,
                    "partial depth drop during cross-shard suffix handoff: {kept:?}"
                );
                suffix_reads.fetch_add(1, Ordering::Relaxed);
                if round_done.load(Ordering::Acquire) {
                    break;
                }
            }
        },
    );
    assert!(suffix_reads.load(Ordering::Relaxed) > 0);
}

#[test]
fn deepest_sharded_retries_negative_probe_when_generation_changes() {
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    index
        .apply_stored(w0, &[blk(99)], None, &mut m0)
        .expect("anchor shard 0");
    index
        .apply_stored(w1, &[blk(88)], None, &mut m1)
        .expect("anchor shard 1");

    let groups = GroupViews::new();
    let both = [1u64, 0, 1u64, 0];

    let mut calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 4, |_| {
        calls += 1;
        (7, false)
    });
    assert!(kept.is_empty());
    assert_eq!(calls, 4, "before + after across 2 shards with no retry");

    let mut single_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &[1u64, 0], 4, |_| {
        single_calls += 1;
        (0, false)
    });
    assert!(kept.is_empty());
    assert_eq!(single_calls, 0, "single shard skips generation checks");

    let mut tick = 0u64;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 4, |_| {
        tick += 1;
        (tick, false)
    });
    assert!(kept.is_empty());
    assert_eq!(
        tick,
        2 + 2 * 15,
        "both shards read once, then after passes 1..15 (pass 16 returns)"
    );

    let mut handoff_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 4, |shard| {
        handoff_calls += 1;
        if handoff_calls == 3 && shard == 0 {
            index
                .apply_stored(w0, &[blk(11), blk(22)], None, &mut m0)
                .expect("handoff store");
        }
        (u64::from(handoff_calls >= 3 && shard == 0), false)
    });
    assert_eq!(kept, [(0, 2)]);
    assert_eq!(handoff_calls, 6);

    // Retry from the `holding == 1` per-shard walk (prefix held on shard 1 outside `within`).
    let w1_other = index.intern_worker_in(1, "w1_other").expect("w1_other");
    let mut m1_other = ChainBlockMap::new();
    index
        .apply_stored(w1_other, &[blk(31), blk(32)], None, &mut m1_other)
        .expect("outside within");
    let mut walk_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[31, 32], &both, 4, |shard| {
        walk_calls += 1;
        if walk_calls == 4 && shard == 1 {
            index
                .apply_stored(w0, &[blk(31), blk(32)], None, &mut m0)
                .expect("walk handoff");
        }
        (u64::from(walk_calls >= 4 && shard == 1), false)
    });
    assert_eq!(kept, [(0, 2)]);

    // Retry a partial multi-shard hit when a deeper suffix moves across shards.
    index
        .apply_stored(w0, &[blk(61)], None, &mut m0)
        .expect("shallow shard 0");
    index
        .apply_stored(w1, &[blk(61)], None, &mut m1)
        .expect("shallow shard 1");
    let mut partial_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[61, 62], &both, 1, |shard| {
        partial_calls += 1;
        if partial_calls == 3 && shard == 0 {
            index
                .apply_stored(w0, &[blk(62)], Some(SequenceHash(61)), &mut m0)
                .expect("deeper handoff");
        }
        (u64::from(partial_calls >= 3 && shard == 0), false)
    });
    assert_eq!(kept, [(0, 2)]);
    assert_eq!(
        partial_calls, 6,
        "pass 2 also validates post-pass gens before returning"
    );

    // Retry from the `active == 0` empty-index path.
    let empty_index = ShardedChainIndex::new(2, 128);
    let ew0 = empty_index.intern_worker_in(0, "ew0").expect("ew0");
    let mut em0 = ChainBlockMap::new();
    let mut empty_calls = 0usize;
    let kept = sharded_deepest(&empty_index, &groups, &[41], &both, 4, |shard| {
        empty_calls += 1;
        if empty_calls == 4 && shard == 1 {
            empty_index
                .apply_stored(ew0, &[blk(41)], None, &mut em0)
                .expect("active-0 handoff");
        }
        (u64::from(empty_calls >= 4 && shard == 1), false)
    });
    assert_eq!(kept, [(0, 1)]);

    // Retry from the `score_into` path when `groups` is non-empty, including when the only
    // pre-cap holder observed was capped to depth 0 by its cache-group view.
    let _ = groups.get_or_create(1);
    let mut score_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[51, 52], &both, 4, |shard| {
        score_calls += 1;
        if score_calls == 4 && shard == 1 {
            index
                .apply_stored(w0, &[blk(51), blk(52)], None, &mut m0)
                .expect("score_into handoff");
        }
        (u64::from(score_calls >= 4 && shard == 1), false)
    });
    assert_eq!(kept, [(0, 2)]);

    add_state_cap(&groups, 0, &[99], &[99]);
    index
        .apply_stored(w0, &[blk(71), blk(72)], None, &mut m0)
        .expect("zero-capped holder");
    let mut capped_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[71, 72], &both, 4, |shard| {
        capped_calls += 1;
        if capped_calls == 4 && shard == 1 {
            index
                .apply_stored(w1, &[blk(71), blk(72)], None, &mut m1)
                .expect("uncapped handoff");
        }
        (u64::from(capped_calls >= 4 && shard == 1), false)
    });
    assert_eq!(kept, [(128, 2)]);
    assert_eq!(capped_calls, 6);
}

#[test]
fn first_stores_after_clear_never_select_shallower_prefix() {
    let bed = Bed::new();
    let rows: Vec<_> = (0..9usize)
        .map(|at| bed.row(&format!("http://f{at}:8000"), MODEL))
        .collect();
    let index = bed.index();
    let n0 = index.worker_number("http://f0:8000").expect("shard 0");
    let n8 = index.worker_number("http://f8:8000").expect("shard 1");
    assert!(n0 < 128 && (128..256).contains(&n8));

    // Prime and clear both lanes so both remain in the cached eligibility mask while empty.
    assert_eq!(
        stored_chain(&bed.tables, rows[0], 1, &[11, 22]),
        BatchOutcome::Applied
    );
    assert_eq!(
        stored_chain(&bed.tables, rows[8], 1, &[11]),
        BatchOutcome::Applied
    );
    clear_lane(&bed.tables, rows[8], 2);
    clear_lane(&bed.tables, rows[0], 2);
    assert!(!index.holds_a_block());

    let mut both = vec![0u64; (n8 as usize + 1).div_ceil(64)];
    both[n0 as usize / 64] |= 1u64 << (n0 % 64);
    both[n8 as usize / 64] |= 1u64 << (n8 % 64);

    let reads = AtomicUsize::new(0);
    let (mut seq0, mut seq8) = (2u64, 2u64);
    run_coordinated_rounds(
        500,
        &mut (),
        |(), round| {
            // Invariant at every instant: either empty or n0 holds depth 2 (never n8 alone at 1).
            if round % 2 == 0 {
                seq0 += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[0], seq0, &[11, 22]),
                    BatchOutcome::Applied
                );
                seq8 += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[8], seq8, &[11]),
                    BatchOutcome::Applied
                );
            } else {
                seq8 += 1;
                clear_lane(&bed.tables, rows[8], seq8);
                seq0 += 1;
                clear_lane(&bed.tables, rows[0], seq0);
            }
        },
        |(), _| {},
        |round_done| {
            let mut kept = Vec::new();
            loop {
                index.deepest_into(&[11, 22], 4, &both, 1, &mut |_| 0, &mut kept);
                assert!(
                    kept.is_empty() || kept == [(n0, 2)],
                    "first stores after clear exposed shallower prefix: {kept:?}"
                );
                reads.fetch_add(1, Ordering::Relaxed);
                if round_done.load(Ordering::Acquire) {
                    break;
                }
            }
        },
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
}

#[test]
fn discarded_passes_do_not_consume_rng_and_hits_bound_retries() {
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    index
        .apply_stored(w0, &[blk(11), blk(22)], None, &mut m0)
        .expect("w0");
    index
        .apply_stored(w1, &[blk(11), blk(22)], None, &mut m1)
        .expect("w1");

    let both = [1u64, 0, 1u64, 0];
    let empty_groups = GroupViews::new();
    let non_empty_groups = GroupViews::new();
    let _ = non_empty_groups.get_or_create(9);
    let run_draw =
        |groups: &GroupViews, hashes: &[u64], gen_fn: &mut dyn FnMut(usize) -> (u64, bool)| {
            let (mut draws, mut seq, mut kept) = (0u32, [0u32, 1].into_iter(), Vec::new());
            overlap::deepest_sharded_within_groups(
                &index,
                2,
                groups,
                gen_fn,
                hashes,
                4,
                &both,
                1,
                &mut |n| {
                    assert_eq!(n, 2);
                    draws += 1;
                    seq.next().expect("draw")
                },
                &mut kept,
            );
            (kept, draws)
        };

    // Partial hit (&[11, 22, 33], depth 2 < 3) with two tied holders and cap 1:
    // a retry on pass 1 must not consume the RNG stream before pass 2 is accepted.
    for groups in [&empty_groups, &non_empty_groups] {
        let (expected, stable_draws) = run_draw(groups, &[11, 22, 33], &mut |_| (0, false));
        assert_eq!(stable_draws, 1);

        let mut tick = 0u64;
        let (kept, retried_draws) = run_draw(groups, &[11, 22, 33], &mut |_| {
            tick += 1;
            (tick, false)
        });
        assert_eq!(retried_draws, 1, "discarded pass must not consume RNG");
        assert_eq!(kept, expected, "seeded pick matches no-retry replay");
        assert_eq!(
            tick,
            2 + 2 * 15,
            "partial hit validates generations until stable or the 16-pass bound"
        );

        let mut full_calls = 0u64;
        let (kept, full_draws) = run_draw(groups, &[11, 22], &mut |_| {
            full_calls += 1;
            (full_calls, false)
        });
        assert_eq!(
            full_calls,
            2 + 2 * 15,
            "full hit validates generations until stable or the 16-pass bound"
        );
        assert_eq!(full_draws, 1);
        assert_eq!(kept, expected);
    }
}

#[test]
fn first_store_publishes_holds_only_after_worker_credit() {
    let bed = Bed::new();
    let rows: Vec<_> = (0..9usize)
        .map(|at| bed.row(&format!("http://c{at}:8000"), MODEL))
        .collect();
    let index = bed.index();
    let n0 = index.worker_number("http://c0:8000").expect("shard 0");
    let n8 = index.worker_number("http://c8:8000").expect("shard 1");
    assert!(n0 < 128 && (128..256).contains(&n8));

    let mut seq = 0u64;
    assert!(!index.holds_a_block() && index.worker_blocks(n0) == 0);
    run_coordinated_rounds(
        1_000,
        &mut seq,
        |seq, _| {
            *seq += 1;
            assert_eq!(
                stored_chain(&bed.tables, rows[0], *seq, &[11, 22, 33, 44]),
                BatchOutcome::Applied
            );
        },
        |seq, _| {
            *seq += 1;
            clear_lane(&bed.tables, rows[0], *seq);
            assert!(!index.holds_a_block() && index.worker_blocks(n0) == 0);
        },
        |round_done| {
            while !index.holds_a_block() && !round_done.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            if index.holds_a_block() {
                assert!(
                    index.worker_blocks(n0) > 0,
                    "holds_a_block became true before worker was credited"
                );
            }
        },
    );

    // Debit transition: once the sole worker's block count reads zero, holds_a_block is false.
    seq += 1;
    assert_eq!(
        stored_chain(&bed.tables, rows[0], seq, &[11, 22]),
        BatchOutcome::Applied
    );
    run_coordinated_rounds(
        1_000,
        &mut seq,
        |seq, _| {
            *seq += 1;
            clear_lane(&bed.tables, rows[0], *seq);
        },
        |seq, round| {
            if round + 1 < 1_000 {
                *seq += 1;
                assert_eq!(
                    stored_chain(&bed.tables, rows[0], *seq, &[11, 22]),
                    BatchOutcome::Applied
                );
            }
        },
        |round_done| {
            while index.worker_blocks(n0) != 0 && !round_done.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            if index.worker_blocks(n0) == 0 {
                assert!(
                    !index.holds_a_block(),
                    "holds_a_block stayed true after sole worker debited to zero"
                );
            }
        },
    );

    // Multi-worker credit/debit transitions keep holds_a_block accurate across shards.
    seq += 1;
    assert_eq!(
        stored_chain(&bed.tables, rows[0], seq, &[11, 22]),
        BatchOutcome::Applied
    );
    assert!(index.holds_a_block());
    assert_eq!(
        stored_chain(&bed.tables, rows[8], 1, &[33]),
        BatchOutcome::Applied
    );
    assert!(index.holds_a_block());
    seq += 1;
    clear_lane(&bed.tables, rows[0], seq);
    assert!(index.holds_a_block());
    clear_lane(&bed.tables, rows[8], 2);
    assert!(!index.holds_a_block());
}

#[test]
fn deepest_sharded_validates_partial_full_and_appearing_groups() {
    use std::sync::{
        atomic::{fence, AtomicU64},
        mpsc,
    };

    // Thread 3: second partial hit must validate generations instead of returning a torn depth.
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    index
        .apply_stored(w0, &[blk(11), blk(22)], None, &mut m0)
        .expect("w0");
    index
        .apply_stored(w1, &[blk(11)], None, &mut m1)
        .expect("w1");
    let both = [1u64, 0, 1u64, 0];
    let groups = GroupViews::new();
    let mut calls = 0usize;
    let mut g0 = 0u64;
    let kept = sharded_deepest(&index, &groups, &[11, 22, 33], &both, 1, |shard| {
        calls += 1;
        if calls == 3 && shard == 0 {
            index.apply_removed(w0, &[SequenceHash(22)], &mut m0);
            g0 += 1;
        } else if calls == 5 && shard == 0 {
            index
                .apply_stored(w0, &[blk(22)], Some(SequenceHash(11)), &mut m0)
                .expect("extend");
            g0 += 1;
        }
        (if shard == 0 { g0 } else { 0 }, false)
    });
    assert_eq!(kept, [(0, 2)]);
    assert_eq!(calls, 8, "initial + 3 post-pass gen checks");

    // Thread 4: multi-holder full-depth hit must validate generations before drawing.
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(0, "w1").expect("w1");
    let w128 = index.intern_worker_in(1, "w128").expect("w128");
    let (mut m0, mut m1, mut m128) = (
        ChainBlockMap::new(),
        ChainBlockMap::new(),
        ChainBlockMap::new(),
    );
    for (w, m) in [(w0, &mut m0), (w1, &mut m1), (w128, &mut m128)] {
        index
            .apply_stored(w, &[blk(11), blk(22)], None, m)
            .expect("store");
    }
    let three = [0b11u64, 0, 1u64, 0];
    let mut full_calls = 0usize;
    let mut draws = 0usize;
    let mut kept = Vec::new();
    overlap::deepest_sharded_within_groups(
        &index,
        2,
        &groups,
        |shard| {
            full_calls += 1;
            if full_calls == 3 && shard == 0 {
                index.apply_cleared(w1, &mut m1);
            }
            (u64::from(full_calls >= 3 && shard == 0), false)
        },
        &[11, 22],
        4,
        &three,
        2,
        &mut |_| {
            draws += 1;
            1
        },
        &mut kept,
    );
    kept.sort_unstable();
    assert_eq!(kept, [(0, 2), (128, 2)]);
    assert_eq!(draws, 0, "revalidated exact pair needs no draw");
    assert_eq!(full_calls, 6);

    // Thread 5a: retry re-evaluates groups when a cache-group view appears before the retry.
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    index
        .apply_stored(w1, &[blk(99)], None, &mut m1)
        .expect("anchor");
    let groups = GroupViews::new();
    let mut g_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 2, |shard| {
        g_calls += 1;
        if g_calls == 3 && shard == 0 {
            add_state_cap(&groups, 0, &[11, 22], &[11]);
            index
                .apply_stored(w0, &[blk(11), blk(22)], None, &mut m0)
                .expect("hybrid store");
        }
        (u64::from(g_calls >= 3 && shard == 0), false)
    });
    assert_eq!(kept, [(0, 1)], "newly created state group caps depth at 1");

    // Thread 5b: view created concurrently between pruning decision and group recheck reruns unpruned.
    const ACTIVE_MASK: u64 = (1 << 20) - 1;
    const ROUNDS: usize = 40;
    for within in [&[1u64, 0][..], &both[..]] {
        let index = ShardedChainIndex::new(2, 128);
        let w0 = index.intern_worker_in(0, "w0").expect("w0");
        let w1 = index.intern_worker_in(1, "w1").expect("w1");
        let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
        index
            .apply_stored(w1, &[blk(99)], None, &mut m1)
            .expect("anchor");
        let groups = GroupViews::new();
        let gens = [AtomicU64::new(0), AtomicU64::new(0)];
        let reads = AtomicUsize::new(0);
        let (gate_tx, gate_rx) = mpsc::sync_channel::<mpsc::SyncSender<()>>(0);
        let (index_r, groups_r, gens_r, reads_r) = (&index, &groups, &gens, &reads);
        run_coordinated_rounds(
            ROUNDS,
            &mut m0,
            |m0, _| {
                let done_tx = gate_rx.recv().expect("reader past pruning decision");
                add_state_cap(&groups, 0, &[11, 22], &[11]);
                gens[0].fetch_add(1, Ordering::AcqRel);
                fence(Ordering::Release);
                index
                    .apply_stored(w0, &[blk(11), blk(22)], None, m0)
                    .expect("store");
                gens[0].fetch_add(ACTIVE_MASK, Ordering::Release);
                done_tx.send(()).expect("release reader");
            },
            |m0, _| {
                index.apply_cleared(w0, m0);
                groups.remove(0);
            },
            move |_| {
                let tx = gate_tx.clone();
                let (done_tx, done_rx) = mpsc::sync_channel::<()>(0);
                overlap::on_sharded_scan(move || {
                    tx.send(done_tx).expect("signal writer");
                    done_rx.recv().expect("writer inserted group view");
                });
                let local_kept = sharded_deepest(index_r, groups_r, &[11, 22], within, 2, |s| {
                    let raw = gens_r[s].load(Ordering::Acquire);
                    (raw >> 20, raw & ACTIVE_MASK != 0)
                });
                assert_eq!(
                    local_kept,
                    [(0, 1)],
                    "uncapped depth leaked when group view appeared"
                );
                reads_r.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert_eq!(reads.load(Ordering::Relaxed), ROUNDS);
    }
}

#[test]
fn deepest_sharded_retries_busy_active_writers_with_equal_generations() {
    let groups = GroupViews::new();
    let both = [1u64, 0, 1u64, 0];

    // Equal generations while writers remain active across both shards must still retry.
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w1 = index.intern_worker_in(1, "w1").expect("w1");
    let (mut m0, mut m1) = (ChainBlockMap::new(), ChainBlockMap::new());
    index
        .apply_stored(w0, &[blk(11)], None, &mut m0)
        .expect("w0");
    index
        .apply_stored(w1, &[blk(11)], None, &mut m1)
        .expect("w1");
    let mut calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 1, |shard| {
        calls += 1;
        if calls == 4 {
            index
                .apply_stored(w0, &[blk(22)], Some(SequenceHash(11)), &mut m0)
                .expect("handoff finish");
        }
        if calls <= 4 {
            (0, true)
        } else {
            (u64::from(shard == 0), false)
        }
    });
    assert_eq!(kept, [(0, 2)]);
    assert_eq!(
        calls, 8,
        "initial busy + post-pass1 busy + post-pass2 settled + post-pass3 clean"
    );

    // Post-pass busy with an equal generation must retry until the writer finishes.
    index.apply_removed(w0, &[SequenceHash(22)], &mut m0);
    let mut post_busy_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 1, |shard| {
        post_busy_calls += 1;
        if post_busy_calls == 4 && shard == 1 {
            index
                .apply_stored(w1, &[blk(22)], Some(SequenceHash(11)), &mut m1)
                .expect("shard 1 store");
        }
        match post_busy_calls {
            1..=2 => (0, false),
            3..=4 => (0, shard == 1),
            _ => (u64::from(shard == 1), false),
        }
    });
    assert_eq!(kept, [(128, 2)]);
    assert_eq!(post_busy_calls, 8);

    // Persistent active writer exhausts at the 16-pass bound and draws RNG at most once.
    index
        .apply_stored(w0, &[blk(22)], Some(SequenceHash(11)), &mut m0)
        .expect("tie w0");
    let mut kept = Vec::new();
    let mut exhaust_calls = 0usize;
    let mut draws = 0usize;
    let mut seq = [0u32, 1].into_iter();
    overlap::deepest_sharded_within_groups(
        &index,
        2,
        &groups,
        |_| {
            exhaust_calls += 1;
            (0, true)
        },
        &[11, 22],
        4,
        &both,
        1,
        &mut |n| {
            assert_eq!(n, 2);
            draws += 1;
            seq.next().expect("draw")
        },
        &mut kept,
    );
    assert_eq!(exhaust_calls, 2 + 2 * 15);
    assert_eq!(draws, 1);
    assert_eq!(kept, [(0, 2)]);
}

fn tied_three_index() -> ShardedChainIndex {
    let index = ShardedChainIndex::new(2, 128);
    for (s, name) in [(0, "w0"), (0, "w1"), (1, "w128")] {
        let w = index.intern_worker_in(s, name).expect(name);
        index
            .apply_stored(w, &[blk(11), blk(22)], None, &mut ChainBlockMap::new())
            .expect("store");
    }
    index
}

#[test]
fn single_shard_discarded_pass_never_advances_rng_when_group_view_appears() {
    let index = tied_three_index();
    let single = [0b11u64, 0];
    let groups = GroupViews::new();
    let draw_cap1 = |within: &[u64],
                     first: u32,
                     gen_fn: &mut dyn FnMut(usize) -> (u64, bool)|
     -> (Vec<(u32, u32)>, usize) {
        let (mut draws, mut seq, mut kept) = (0usize, [first, 1 - first].into_iter(), Vec::new());
        overlap::deepest_sharded_within_groups(
            &index,
            2,
            &groups,
            gen_fn,
            &[11, 22],
            4,
            within,
            1,
            &mut |n| {
                assert_eq!(n, 2);
                draws += 1;
                seq.next().expect("draw")
            },
            &mut kept,
        );
        (kept, draws)
    };

    // Single-shard tied lookup with empty or unrelated group views draws exactly once.
    for with_group in [false, true] {
        if with_group {
            let _ = groups.get_or_create(9);
        } else {
            groups.remove(9);
        }
        for (first, expected) in [(0u32, (0, 2)), (1u32, (1, 2))] {
            let mut gen_calls = 0usize;
            let (kept, draws) = draw_cap1(&single, first, &mut |_| {
                gen_calls += 1;
                (0, false)
            });
            assert_eq!((gen_calls, draws, kept), (0, 1, vec![expected]));
        }
    }
    groups.remove(9);

    // Concurrent unrelated group insertion during single-shard lookup never double-draws RNG.
    let reads = AtomicUsize::new(0);
    run_coordinated_rounds(
        1_000,
        &mut (),
        |(), _| {
            let _ = groups.get_or_create(9);
        },
        |(), _| {
            groups.remove(9);
        },
        |round_done| loop {
            let (kept, draws) = draw_cap1(&single, 0, &mut |_| (0, false));
            assert_eq!(draws, 1, "discarded single-shard pass must not consume RNG");
            assert_eq!(kept, [(0, 2)]);
            reads.fetch_add(1, Ordering::Relaxed);
            if round_done.load(Ordering::Acquire) {
                break;
            }
        },
    );
    assert!(reads.load(Ordering::Relaxed) > 0);

    // Deterministic multi-shard equivalent: unrelated group view appears during pass 1.
    let both = [1u64, 0, 1u64, 0];
    let mut g_calls = 0usize;
    let (kept, draws) = draw_cap1(&both, 0, &mut |shard| {
        g_calls += 1;
        if g_calls == 3 && shard == 0 {
            let _ = groups.get_or_create(9);
        }
        (u64::from(g_calls >= 3 && shard == 0), false)
    });
    assert_eq!((draws, kept), (1, vec![(0, 2)]));
}

#[test]
fn transient_group_view_preserves_seeded_cap2_winners() {
    const HOLDERS_STREAM: u64 = 0x3c6e_f372_fe94_f82b;
    let index = tied_three_index();
    let groups = Arc::new(GroupViews::new());
    let run = |hashes: &[u64],
               within: &[u64],
               cap: usize,
               gen_fn: &mut dyn FnMut(usize) -> (u64, bool)| {
        let mut draw = crate::Draw::new(3 ^ HOLDERS_STREAM);
        let (mut draws, mut kept) = (Vec::new(), Vec::new());
        overlap::deepest_sharded_within_groups(
            &index,
            2,
            &groups,
            gen_fn,
            hashes,
            4,
            within,
            cap,
            &mut |n| {
                let pick = ((u128::from(draw.next_u64()) * u128::from(n)) >> 64) as u32;
                draws.push((n, pick));
                pick
            },
            &mut kept,
        );
        (kept, draws)
    };
    let three = [0b11u64, 0, 1u64, 0];
    let (baseline, base_draws) = run(&[11, 22], &three, 2, &mut |_| (0, false));
    assert_eq!(base_draws, [(3, 2), (2, 0)]);
    assert_eq!(baseline, [(128, 2), (0, 2)]);

    let g_hook = Arc::clone(&groups);
    overlap::on_sharded_scan(move || {
        let _ = g_hook.get_or_create(9);
    });
    let mut g_calls = 0usize;
    let (raced, raced_draws) = run(&[11, 22], &three, 2, &mut |_| {
        g_calls += 1;
        if g_calls == 3 {
            assert!(!groups.is_empty(), "transient view must trigger restart");
            groups.remove(9);
        }
        (0, false)
    });
    assert_eq!(g_calls, 6);
    assert_eq!((raced, raced_draws), (baseline.clone(), base_draws.clone()));

    let _ = groups.get_or_create(9);
    assert_eq!(
        run(&[11, 22], &three, 2, &mut |_| (0, false)),
        (baseline, base_draws)
    );

    let w129 = index.intern_worker_in(1, "w129").expect("w129");
    index
        .apply_stored(
            w129,
            &[blk(11), blk(22), blk(33)],
            None,
            &mut ChainBlockMap::new(),
        )
        .expect("deeper");
    let four = [0b11u64, 0, 0b11u64, 0];
    let mixed_unpruned = run(&[11, 22, 33], &four, 3, &mut |_| (0, false)).0;
    groups.remove(9);
    let mixed_pruned = run(&[11, 22, 33], &four, 3, &mut |_| (0, false)).0;
    assert_eq!(mixed_pruned, [(129, 3), (128, 2), (0, 2)]);
    assert_eq!(mixed_unpruned, mixed_pruned);
}

#[test]
fn appearing_group_view_respects_16_pass_bound_on_early_and_final_passes() {
    let index = ShardedChainIndex::new(2, 128);
    let w0 = index.intern_worker_in(0, "w0").expect("w0");
    let w128 = index.intern_worker_in(1, "w128").expect("w128");
    index
        .apply_stored(
            w0,
            &[blk(11), blk(22), blk(33)],
            None,
            &mut ChainBlockMap::new(),
        )
        .expect("w0");
    index
        .apply_stored(w128, &[blk(11), blk(22)], None, &mut ChainBlockMap::new())
        .expect("w128");
    let both = [1u64, 0, 1u64, 0];

    for trigger_call in [0usize, 30, 32] {
        let groups = Arc::new(GroupViews::new());
        if trigger_call == 0 {
            let g = Arc::clone(&groups);
            overlap::on_sharded_scan(move || add_state_cap(&g, 0, &[11, 22, 33], &[11]));
        }
        let (mut calls, mut draws, mut kept) = (0usize, 0usize, Vec::new());
        overlap::deepest_sharded_within_groups(
            &index,
            2,
            &groups,
            |_| {
                calls += 1;
                if trigger_call != 0 && calls == trigger_call {
                    let g = Arc::clone(&groups);
                    overlap::on_sharded_scan(move || add_state_cap(&g, 0, &[11, 22, 33], &[11]));
                }
                (0, true)
            },
            &[11, 22, 33],
            4,
            &both,
            1,
            &mut |_| {
                draws += 1;
                0
            },
            &mut kept,
        );
        assert_eq!(calls, 2 + 2 * 15, "trigger_call={trigger_call}");
        assert_eq!(draws, 0);
        assert_eq!(kept, [(128, 2)], "trigger_call={trigger_call}");
    }
}

#[test]
fn pick_shard_follows_band_and_least_loaded_order() {
    use crate::worker_host::kv_tables::{pick_shard, INDEX_SHARDS, INDEX_WORKERS, WORDS_PER_SHARD};

    let live_with = |counts: [usize; INDEX_SHARDS]| {
        let mut live = [0u64; INDEX_WORKERS / 64];
        for (shard, count) in counts.into_iter().enumerate() {
            let base = shard * WORDS_PER_SHARD;
            let lo = count.min(64);
            let hi = count.saturating_sub(64);
            live[base] = if lo == 64 { u64::MAX } else { (1u64 << lo) - 1 };
            live[base + 1] = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
        }
        live
    };
    let cases = [
        ([0; 8], Some(0)),
        ([7, 0, 0, 0, 0, 0, 0, 0], Some(0)),
        ([8, 0, 0, 0, 0, 0, 0, 0], Some(1)),
        ([8, 8, 8, 7, 0, 0, 0, 0], Some(3)),
        ([8; 8], Some(0)),
        ([9, 8, 8, 8, 8, 8, 8, 8], Some(1)),
        ([128, 128, 128, 128, 128, 127, 128, 128], Some(5)),
        ([128; 8], None),
    ];
    for (counts, expected) in cases {
        assert_eq!(pick_shard(&live_with(counts)), expected, "{counts:?}");
    }
}

#[test]
fn dense_sharded_tracks_nonempty_and_shard_gens() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use kv_index::ApplyError;

    use crate::worker_host::kv_tables::{to_sharded, DenseSharded};

    let sharded = DenseSharded::new_for_test();
    let w0 = sharded.intern_worker("w0").expect("w0");
    let mut map = ChainBlockMap::new();
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded.apply_removed(w0, &[SequenceHash(9)], &mut map);
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded
        .apply_stored(w0, &[], None, &mut map)
        .expect("empty store");
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (0, false));

    sharded
        .apply_stored(w0, &[blk(1)], None, &mut map)
        .expect("first store");
    assert!(!sharded.is_empty());
    assert_eq!(
        sharded.shard_gen(0),
        (1, false),
        "first store advances shard_gen"
    );

    sharded
        .apply_stored(w0, &[blk(2)], None, &mut map)
        .expect("second store");
    assert_eq!(sharded.shard_gen(0), (2, false));

    sharded.apply_removed(w0, &[SequenceHash(999)], &mut map);
    assert_eq!(sharded.shard_gen(0), (2, false));

    sharded.apply_removed(w0, &[SequenceHash(2)], &mut map);
    assert!(!sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (3, false));

    sharded.apply_removed(w0, &[SequenceHash(1)], &mut map);
    assert!(sharded.is_empty());
    assert!(map.is_empty() && map.capacity() > 0);
    assert_eq!(sharded.shard_gen(0), (4, false));
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(map.capacity(), 0, "clear frees drained map storage");
    assert_eq!(sharded.shard_gen(0), (4, false));
    assert_eq!(sharded.shard_gen(1), (0, false));

    let refused = sharded.apply_stored(w0, &[blk(3)], Some(SequenceHash(7)), &mut map);
    assert!(matches!(refused, Err(ApplyError::WorkerNotTracked)));
    assert!(sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (4, false));

    let id0 = to_sharded(w0).expect("sharded id");
    sharded.bump_gen(id0, || {
        assert!(sharded.is_empty(), "empty until credited");
        assert_eq!(sharded.shard_gen(0), (4, true));
        sharded
            .index
            .apply_stored(id0, &[blk(6)], None, &mut map)
            .expect("credit inside op");
        assert!(!sharded.is_empty(), "nonempty once credited");
    });
    assert!(!sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (5, false));
    sharded.apply_cleared(w0, &mut map);
    assert!(sharded.is_empty());
    assert_eq!(map.capacity(), 0);
    assert_eq!(sharded.shard_gen(0), (6, false));

    let mut w8 = 0;
    for at in 1..=8 {
        w8 = sharded.intern_worker(&format!("w{at}")).expect("interned");
    }
    assert!((128..256).contains(&w8), "the ninth worker opens shard 1");
    let mut map8 = ChainBlockMap::new();
    for hash in [4, 5] {
        sharded
            .apply_stored(w8, &[blk(hash)], None, &mut map8)
            .expect("shard 1 store");
    }
    let ((g0, b0), (g1, b1)) = (sharded.shard_gen(0), sharded.shard_gen(1));
    assert!(!b0 && !b1);
    assert_eq!(g1, 2, "first and second stores each advance shard 1 once");
    let id8 = to_sharded(w8).expect("sharded id");
    sharded.bump_gen(id8, || {
        assert_eq!(sharded.shard_gen(1), (g1, true));
        sharded.bump_gen(id8, || assert_eq!(sharded.shard_gen(1), (g1, true)));
        assert_eq!(
            sharded.shard_gen(1),
            (g1 + 1, true),
            "still busy while outer writer holds guard"
        );
    });
    assert_eq!(sharded.shard_gen(1), (g1 + 2, false));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        sharded.bump_gen(id8, || panic!("simulated op failure"));
    }));
    assert!(unwound.is_err());
    assert_eq!(sharded.shard_gen(1), (g1 + 3, false));
    assert_eq!(sharded.shard_gen(0), (g0, false));
}
