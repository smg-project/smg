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
        let (mut one, mut asked) = (Vec::new(), Vec::new());
        let mut draw = |n: u32| {
            assert_eq!(n, 4, "drawn among the four depth-3 workers");
            asked.push(n);
            pick
        };
        index.deepest_into(&[11, 22, 33], 4, &all_mask, 1, &mut draw, &mut one);
        assert_eq!((asked, one.len(), one[0].1), (vec![4], 1, 3));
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

    let ask = |hs: &[u64], ids: &[u32], cap: usize, draw: &mut dyn FnMut(u32) -> u32| {
        let mut out = Vec::new();
        index.deepest_into(hs, 4, &mask_of(ids), cap, draw, &mut out);
        out
    };
    assert!(ask(&[999], &nums, 4, &mut |_| 0).is_empty());
    assert_eq!(
        stored_chain(&bed.tables, rows[10], 2, &[77, 88]),
        BatchOutcome::Applied
    );
    assert_eq!(ask(&[77, 88], &nums, 4, &mut |_| 0), [(nums[10], 2)]);

    for draw_last in [false, true] {
        kept = ask(&[11, 22, 33], &nums, 6, &mut |n| {
            if draw_last {
                n - 1
            } else {
                0
            }
        });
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
        .filter(|n| !deepest_ids.contains(n))
        .collect();
    kept = ask(&[11, 22, 33], &tied, 4, &mut |n| n - 1);
    assert!(kept.len() == 4 && kept.iter().all(|&(_, d)| d == 2));

    let shard1: Vec<u32> = nums
        .iter()
        .copied()
        .filter(|n| (128..256).contains(n))
        .collect();
    assert!(!shard1.is_empty());
    kept = ask(&[11, 22, 33], &shard1, 4, &mut |_| 0);
    assert!(kept.len() == 4 && kept.iter().all(|&(w, _)| shard1.contains(&w)));

    assert!(nums[18] >= 128, "expected shard > 0 worker");
    assert_eq!(
        stored_state_group(&bed.tables, rows[18], 2, (1, &[11, 22, 33]), 4, &[11]),
        BatchOutcome::Applied
    );
    assert_eq!(
        ask(&[11, 22, 33], &[nums[18]], 4, &mut |_| 0),
        [(nums[18], 1)]
    );

    let trio = [nums[0], nums[8], nums[18]];
    let (mut k2, mut top_two) = (
        ask(&[11, 22, 33], &trio, 2, &mut |_| 0),
        vec![(nums[0], 3), (nums[8], 2)],
    );
    k2.sort_unstable();
    top_two.sort_unstable();
    assert_eq!(k2, top_two);

    let (mut k3, mut all_three) = (
        ask(&[11, 22, 33], &trio, 3, &mut |_| 0),
        vec![(nums[0], 3), (nums[8], 2), (nums[18], 1)],
    );
    k3.sort_unstable();
    all_three.sort_unstable();
    assert_eq!(k3, all_three);

    kept = ask(&[11, 22, 33], &nums, 6, &mut |n| n - 1);
    assert_eq!(
        (
            kept.len(),
            kept.iter().filter(|&&(_, d)| d == 3).count(),
            kept.iter().filter(|&&(_, d)| d == 2).count()
        ),
        (6, 3, 3)
    );
    for id in [nums[0], nums[36], nums[54]] {
        assert!(kept.contains(&(id, 3)), "missing depth-3 worker {id}");
    }
    assert!(ask(&[11, 22, 33], &nums, 0, &mut |_| 0).is_empty());

    let departed = *nums.last().expect("last worker number");
    let reused_before = index.numbers_reused();
    bed.leaves(*rows.last().expect("last row"));
    let fresh_row = bed.row("http://replacement:8000", MODEL);
    bed.stores(fresh_row, &[11]);
    let fresh = index
        .worker_number("http://replacement:8000")
        .expect("replacement number");
    assert_eq!(
        (fresh, index.numbers_reused()),
        (departed, reused_before + 1)
    );
    assert_eq!(ask(&[11, 22], &[fresh], 4, &mut |_| 0), [(fresh, 1)]);
    let peer = nums
        .iter()
        .copied()
        .find(|&id| id != fresh && id % 128 == fresh % 128)
        .expect("same local id on another shard");
    assert_ne!(peer / 128, fresh / 128);
    assert_eq!(ask(&[11, 22], &[peer], 4, &mut |_| 0), [(peer, 2)]);
}

fn blk(h: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash(h),
        content_hash: ContentHash(h),
    }
}

fn sharded_asked(
    index: &ShardedChainIndex,
    groups: &GroupViews,
    hashes: &[u64],
    within: &[u64],
    cap: usize,
    shard_gen: impl FnMut(usize) -> (u64, bool),
    mut pick: impl FnMut(u32) -> u32,
) -> (Vec<u32>, Vec<(u32, u32)>) {
    let (mut asked, mut kept) = (Vec::new(), Vec::new());
    overlap::deepest_sharded_within_groups(
        index,
        2,
        groups,
        shard_gen,
        hashes,
        4,
        within,
        cap,
        &mut |n| {
            asked.push(n);
            pick(n)
        },
        &mut kept,
    );
    (asked, kept)
}

fn sharded_deepest(
    index: &ShardedChainIndex,
    groups: &GroupViews,
    hashes: &[u64],
    within: &[u64],
    cap: usize,
    shard_gen: impl FnMut(usize) -> (u64, bool),
) -> Vec<(u32, u32)> {
    sharded_asked(index, groups, hashes, within, cap, shard_gen, |_| 0).1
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

fn put(idx: &ShardedChainIndex, w: u32, hs: &[u64], parent: Option<u64>, m: &mut ChainBlockMap) {
    let blks: Vec<_> = hs.iter().map(|&h| blk(h)).collect();
    idx.apply_stored(w, &blks, parent.map(SequenceHash), m)
        .expect("store");
}

fn two_shard_bed(tag: &str, count: usize) -> (Bed, Vec<WorkerId>, Arc<dyn CacheIndex>, u32, u32) {
    let bed = Bed::new();
    let rows: Vec<_> = (0..count)
        .map(|at| bed.row(&format!("http://{tag}{at}:8000"), MODEL))
        .collect();
    let index = bed.index();
    let n0 = index
        .worker_number(&format!("http://{tag}0:8000"))
        .expect("shard 0");
    let n8 = index
        .worker_number(&format!("http://{tag}8:8000"))
        .expect("shard 1");
    assert!(n0 < 128 && (128..256).contains(&n8));
    (bed, rows, index, n0, n8)
}

fn two_shard_index() -> (ShardedChainIndex, u32, u32, ChainBlockMap, ChainBlockMap) {
    let idx = ShardedChainIndex::new(2, 128);
    let (w0, w1) = (
        idx.intern_worker_in(0, "w0").expect("w0"),
        idx.intern_worker_in(1, "w1").expect("w1"),
    );
    (idx, w0, w1, ChainBlockMap::new(), ChainBlockMap::new())
}

fn fill_shard(
    idx: &ShardedChainIndex,
    s: usize,
    n: usize,
    blks: &[StoredBlock],
) -> Vec<(u32, ChainBlockMap)> {
    (0..n)
        .map(|l| {
            let id = idx
                .intern_worker_in(s, &format!("w-{s}-{l}"))
                .expect("intern");
            let mut m = ChainBlockMap::new();
            idx.apply_stored(id, blks, None, &mut m).expect("store");
            (id, m)
        })
        .collect()
}

fn store_ok(tables: &KvTables, row: WorkerId, seq: u64, hs: &[u64]) {
    assert_eq!(stored_chain(tables, row, seq, hs), BatchOutcome::Applied);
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

    let (bed, rows, index, n0, n8) = two_shard_bed("h", 9);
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

    let store = |row: WorkerId, seq: u64, hs: &[u64]| {
        assert_eq!(
            stored_chain(&bed.tables, row, seq, hs),
            BatchOutcome::Applied
        );
    };
    store(rows[0], 1, &[11, 22]);
    assert!(index.holds_a_block());
    store(rows[0], 2, &[33]);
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
            store(rows[8], seq8, &[44]);
            seq0 += 1;
            clear_lane(&bed.tables, rows[0], seq0);
            seq0 += 1;
            store(rows[0], seq0, &[11]);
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
    let wait_turn = |want: usize| -> bool {
        while !done.load(Ordering::Acquire) && turn.load(Ordering::Acquire) != want {
            std::hint::spin_loop();
        }
        !done.load(Ordering::Acquire)
    };
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        scope.spawn(|| {
            let _stop = Stop(&done);
            started.wait();
            for step in 0..200usize {
                if !wait_turn(step * 3) {
                    break;
                }
                seq8 += 1;
                store(rows[8], seq8, &[44]);
                assert!(index.worker_blocks(n8) > 0);
                turn.store(step * 3 + 1, Ordering::Release);
                if !wait_turn(step * 3 + 2) {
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
            if !wait_turn(step * 3 + 1) {
                break;
            }
            seq0 += 1;
            clear_lane(&bed.tables, rows[0], seq0);
            seq0 += 1;
            store(rows[0], seq0, &[11]);
            assert!(index.worker_blocks(n0) > 0);
            turn.store(step * 3 + 2, Ordering::Release);
        }
        let _ = wait_turn(200 * 3);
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
    store(rows[8], seq8, &[55]);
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

fn run_gated_rounds<S>(
    rounds: usize,
    after_probe: bool,
    state: &mut S,
    mut writer_step: impl FnMut(&mut S, usize),
    cleanup: impl FnMut(&mut S, usize),
    mut reader_step: impl FnMut() + Send,
) {
    use std::sync::mpsc;
    let (gate_tx, gate_rx) = mpsc::sync_channel::<mpsc::SyncSender<()>>(0);
    let reads = AtomicUsize::new(0);
    run_coordinated_rounds(
        rounds,
        state,
        |s, round| {
            let Ok(done_tx) = gate_rx.recv() else {
                return;
            };
            writer_step(s, round);
            let _ = done_tx.send(());
        },
        cleanup,
        |_| {
            let tx = gate_tx.clone();
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(0);
            let fire = move || {
                if tx.send(done_tx).is_ok() {
                    let _ = done_rx.recv();
                }
            };
            if after_probe {
                overlap::on_after_shard_probe(move |s| {
                    assert_eq!(s, 0);
                    fire();
                });
            } else {
                overlap::on_sharded_scan(fire);
            }
            reader_step();
            reads.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert_eq!(reads.load(Ordering::Relaxed), rounds);
}

#[test]
fn cross_shard_prefix_handoff_never_false_misses() {
    let (bed, rows, index, n0, n8) = two_shard_bed("p", 10);

    // Anchor both shards nonempty throughout the handoff.
    store_ok(&bed.tables, rows[1], 1, &[99]);
    store_ok(&bed.tables, rows[9], 1, &[88]);
    store_ok(&bed.tables, rows[0], 1, &[11, 22]);

    let admit_rm = |row: WorkerId, seq: u64, keys: &[SequenceHash]| {
        let facts = BatchFacts {
            sequence: seq,
            ..BatchFacts::default()
        };
        let outcome = bed.tables.admit_through(row, 0, facts, &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.removed(keys, &mut map);
            *lane.map() = map;
        });
        assert_eq!(outcome, BatchOutcome::Applied);
    };
    let remove_pair = |row, seq, s| {
        admit_rm(
            row,
            seq,
            &[SequenceHash(1_000 * s + 11), SequenceHash(1_000 * s + 22)],
        );
    };

    let mut both = vec![0u64; (n8 as usize + 1).div_ceil(64)];
    both[n0 as usize / 64] |= 1u64 << (n0 % 64);
    both[n8 as usize / 64] |= 1u64 << (n8 % 64);

    // Deterministic handoff between pass 1's shard probes must retry and keep depth 2.
    let mut seqs = (1u64, 0u64);
    let do_handoff = |(seq0, seq8): &mut (u64, u64), round: usize| {
        if round.is_multiple_of(2) {
            *seq8 += 1;
            store_ok(&bed.tables, rows[8], *seq8, &[11, 22]);
            *seq0 += 1;
            clear_lane(&bed.tables, rows[0], *seq0);
        } else {
            *seq0 += 1;
            store_ok(&bed.tables, rows[0], *seq0, &[11, 22]);
            *seq8 += 1;
            remove_pair(rows[8], *seq8, *seq8 - 1);
        }
    };
    run_gated_rounds(
        40,
        true,
        &mut seqs,
        do_handoff,
        |_, _| {},
        || {
            let mut kept = Vec::new();
            index.deepest_into(&[11, 22], 4, &both, 4, &mut |_| 0, &mut kept);
            assert!(
                !kept.is_empty() && kept.iter().all(|&(_, d)| d == 2),
                "false miss during coordinated cross-shard prefix handoff: {kept:?}"
            );
        },
    );

    // Concurrent stress: keep probing during handoffs, then assert strictly once settled.
    let reads = AtomicUsize::new(0);
    run_coordinated_rounds(
        500,
        &mut seqs,
        do_handoff,
        |_, _| {},
        |round_done| {
            let mut kept = Vec::new();
            loop {
                index.deepest_into(&[11, 22], 4, &both, 4, &mut |_| 0, &mut kept);
                reads.fetch_add(1, Ordering::Relaxed);
                if round_done.load(Ordering::Acquire) {
                    index.deepest_into(&[11, 22], 4, &both, 4, &mut |_| 0, &mut kept);
                    assert!(
                        !kept.is_empty() && kept.iter().all(|&(_, d)| d == 2),
                        "false miss after settled cross-shard prefix handoff: {kept:?}"
                    );
                    break;
                }
            }
        },
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
    let (mut seq0, mut seq8) = seqs;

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
    let drop_22 = |row, seq, s| admit_rm(row, seq, &[SequenceHash(1_000 * s + 22)]);
    let base0 = seq0;
    seq8 += 1;
    let base8 = seq8;
    store_ok(&bed.tables, rows[8], base8, &[11]);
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
                suffix_reads.fetch_add(1, Ordering::Relaxed);
                if round_done.load(Ordering::Acquire) {
                    index.deepest_into(&[11, 22], 4, &both, 1, &mut |_| 0, &mut kept);
                    assert!(
                        kept.len() == 1 && kept[0].1 == 2,
                        "partial depth drop after settled cross-shard suffix handoff: {kept:?}"
                    );
                    break;
                }
            }
        },
    );
    assert!(suffix_reads.load(Ordering::Relaxed) > 0);
}

#[test]
fn deepest_sharded_retries_negative_probe_when_generation_changes() {
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[99], None, &mut m0);
    put(&index, w1, &[88], None, &mut m1);

    let (groups, both) = (GroupViews::new(), [1u64, 0, 1u64, 0]);
    let (mut calls, mut single_calls, mut tick) = (0usize, 0usize, 0u64);
    let r = sharded_deepest(&index, &groups, &[11, 22], &both, 4, |_| {
        calls += 1;
        (7, false)
    });
    assert_eq!((r.is_empty(), calls), (true, 4));
    let r = sharded_deepest(&index, &groups, &[11, 22], &[1u64, 0], 4, |_| {
        single_calls += 1;
        (0, false)
    });
    assert_eq!((r.is_empty(), single_calls), (true, 1));
    let r = sharded_deepest(&index, &groups, &[11, 22], &both, 4, |_| {
        tick += 1;
        (tick, false)
    });
    assert_eq!((r.is_empty(), tick), (true, 2 + 2 * 15));

    let store_on =
        |idx: &ShardedChainIndex,
         g: &GroupViews,
         (hs, cap, at, trig): (&[u64], usize, usize, usize),
         (w, blks, parent, map): (u32, &[u64], Option<u64>, &mut ChainBlockMap)| {
            let mut n = 0usize;
            let kept = sharded_deepest(idx, g, hs, &both, cap, |shard| {
                n += 1;
                if n == at && shard == trig {
                    put(idx, w, blks, parent, map);
                }
                (u64::from(n >= at && shard == trig), false)
            });
            (kept, n)
        };
    let r = store_on(
        &index,
        &groups,
        (&[11, 22], 4, 3, 0),
        (w0, &[11, 22], None, &mut m0),
    );
    assert_eq!(r, (vec![(0, 2)], 6));

    // Retry from the `holding == 1` per-shard walk (prefix held on shard 1 outside `within`).
    let w1_other = index.intern_worker_in(1, "w1_other").expect("w1_other");
    put(&index, w1_other, &[31, 32], None, &mut ChainBlockMap::new());
    assert_eq!(
        store_on(
            &index,
            &groups,
            (&[31, 32], 4, 4, 1),
            (w0, &[31, 32], None, &mut m0)
        )
        .0,
        [(0, 2)]
    );

    // Retry a partial multi-shard hit when a deeper suffix moves across shards.
    put(&index, w0, &[61], None, &mut m0);
    put(&index, w1, &[61], None, &mut m1);
    let r = store_on(
        &index,
        &groups,
        (&[61, 62], 1, 3, 0),
        (w0, &[62], Some(61), &mut m0),
    );
    assert_eq!(r, (vec![(0, 2)], 6));

    // Retry from the `active == 0` empty-index path.
    let (empty_index, ew0, _, mut em0, _) = two_shard_index();
    assert_eq!(
        store_on(
            &empty_index,
            &groups,
            (&[41], 4, 4, 1),
            (ew0, &[41], None, &mut em0)
        )
        .0,
        [(0, 1)]
    );

    // Retry from the `score_into` path when `groups` is non-empty, including when the only
    // pre-cap holder observed was capped to depth 0 by its cache-group view.
    let _ = groups.get_or_create(1);
    assert_eq!(
        store_on(
            &index,
            &groups,
            (&[51, 52], 4, 4, 1),
            (w0, &[51, 52], None, &mut m0)
        )
        .0,
        [(0, 2)]
    );

    add_state_cap(&groups, 0, &[99], &[99]);
    put(&index, w0, &[71, 72], None, &mut m0);
    let r = store_on(
        &index,
        &groups,
        (&[71, 72], 4, 4, 1),
        (w1, &[71, 72], None, &mut m1),
    );
    assert_eq!(r, (vec![(128, 2)], 6));
}

#[test]
fn first_stores_after_clear_never_select_shallower_prefix() {
    let (bed, rows, index, n0, n8) = two_shard_bed("f", 9);

    // Prime and clear both lanes so both remain in the cached eligibility mask while empty.
    store_ok(&bed.tables, rows[0], 1, &[11, 22]);
    store_ok(&bed.tables, rows[8], 1, &[11]);
    clear_lane(&bed.tables, rows[8], 2);
    clear_lane(&bed.tables, rows[0], 2);
    assert!(!index.holds_a_block());

    let mut both = vec![0u64; (n8 as usize + 1).div_ceil(64)];
    both[n0 as usize / 64] |= 1u64 << (n0 % 64);
    both[n8 as usize / 64] |= 1u64 << (n8 % 64);

    // Coordinate both stores between pass 1's shard 0 (empty) and shard 1 probes so pass 1 sees
    // [(n8, 1)], invalidates via shard_gen, and retries cleanly to [(n0, 2)].
    let mut seqs = (2u64, 2u64);
    run_gated_rounds(
        40,
        true,
        &mut seqs,
        |(seq0, seq8), _| {
            *seq0 += 1;
            store_ok(&bed.tables, rows[0], *seq0, &[11, 22]);
            *seq8 += 1;
            store_ok(&bed.tables, rows[8], *seq8, &[11]);
        },
        |(seq0, seq8), _| {
            *seq8 += 1;
            clear_lane(&bed.tables, rows[8], *seq8);
            *seq0 += 1;
            clear_lane(&bed.tables, rows[0], *seq0);
            assert!(!index.holds_a_block());
        },
        || {
            let mut kept = Vec::new();
            index.deepest_into(&[11, 22], 4, &both, 1, &mut |_| 0, &mut kept);
            assert_eq!(
                kept,
                [(n0, 2)],
                "first stores between shard probes must retry cleanly to n0: {kept:?}"
            );
        },
    );
}

#[test]
fn discarded_passes_do_not_consume_rng_and_hits_bound_retries() {
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[11, 22], None, &mut m0);
    put(&index, w1, &[11, 22], None, &mut m1);

    let both = [1u64, 0, 1u64, 0];
    let empty_groups = GroupViews::new();
    let non_empty_groups = GroupViews::new();
    let _ = non_empty_groups.get_or_create(9);
    let run_draw =
        |groups: &GroupViews, hashes: &[u64], gen_fn: &mut dyn FnMut(usize) -> (u64, bool)| {
            let mut seq = [0u32, 1].into_iter();
            let (asked, kept) = sharded_asked(&index, groups, hashes, &both, 1, gen_fn, |n| {
                assert_eq!(n, 2);
                seq.next().expect("draw")
            });
            (kept, asked.len() as u32)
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
    let (bed, rows, index, n0, _n8) = two_shard_bed("c", 9);

    let mut seq = 0u64;
    assert!(!index.holds_a_block() && index.worker_blocks(n0) == 0);
    run_coordinated_rounds(
        1_000,
        &mut seq,
        |seq, _| {
            *seq += 1;
            store_ok(&bed.tables, rows[0], *seq, &[11, 22, 33, 44]);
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
    store_ok(&bed.tables, rows[0], seq, &[11, 22]);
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
                store_ok(&bed.tables, rows[0], *seq, &[11, 22]);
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
    store_ok(&bed.tables, rows[0], seq, &[11, 22]);
    assert!(index.holds_a_block());
    store_ok(&bed.tables, rows[8], 1, &[33]);
    assert!(index.holds_a_block());
    seq += 1;
    clear_lane(&bed.tables, rows[0], seq);
    assert!(index.holds_a_block());
    clear_lane(&bed.tables, rows[8], 2);
    assert!(!index.holds_a_block());
}

#[test]
fn deepest_sharded_validates_partial_full_and_appearing_groups() {
    use std::sync::atomic::{fence, AtomicU64};

    // Thread 3: second partial hit must validate generations instead of returning a torn depth.
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[11, 22], None, &mut m0);
    put(&index, w1, &[11], None, &mut m1);
    let (both, groups) = ([1u64, 0, 1u64, 0], GroupViews::new());
    let (mut calls, mut g0) = (0usize, 0u64);
    let kept = sharded_deepest(&index, &groups, &[11, 22, 33], &both, 1, |shard| {
        calls += 1;
        if calls == 3 && shard == 0 {
            index.apply_removed(w0, &[SequenceHash(22)], &mut m0);
            g0 += 1;
        } else if calls == 5 && shard == 0 {
            put(&index, w0, &[22], Some(11), &mut m0);
            g0 += 1;
        }
        (if shard == 0 { g0 } else { 0 }, false)
    });
    assert_eq!((kept, calls), (vec![(0, 2)], 8));

    // Thread 4: multi-holder full-depth hit must validate generations before drawing.
    let (index, w0, w128, mut m0, mut m128) = two_shard_index();
    let (w1, mut m1) = (
        index.intern_worker_in(0, "w0b").expect("w0b"),
        ChainBlockMap::new(),
    );
    for (w, m) in [(w0, &mut m0), (w1, &mut m1), (w128, &mut m128)] {
        put(&index, w, &[11, 22], None, m);
    }
    let three = [0b11u64, 0, 1u64, 0];
    let mut full_calls = 0usize;
    let (asked, mut kept) = sharded_asked(
        &index,
        &groups,
        &[11, 22],
        &three,
        2,
        |shard| {
            full_calls += 1;
            if full_calls == 3 && shard == 0 {
                index.apply_cleared(w1, &mut m1);
            }
            (u64::from(full_calls >= 3 && shard == 0), false)
        },
        |_| 1,
    );
    kept.sort_unstable();
    assert_eq!(
        (kept, asked.len(), full_calls),
        (vec![(0, 2), (128, 2)], 0, 6)
    );

    // Thread 5a: retry re-evaluates groups when a cache-group view appears before the retry.
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w1, &[99], None, &mut m1);
    let (groups, mut g_calls) = (GroupViews::new(), 0usize);
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 2, |shard| {
        g_calls += 1;
        if g_calls == 3 && shard == 0 {
            add_state_cap(&groups, 0, &[11, 22], &[11]);
            put(&index, w0, &[11, 22], None, &mut m0);
        }
        (u64::from(g_calls >= 3 && shard == 0), false)
    });
    assert_eq!(kept, [(0, 1)], "newly created state group caps depth at 1");

    // Thread 5b: view created concurrently between pruning decision and group recheck reruns unpruned.
    const ACTIVE_MASK: u64 = (1 << 20) - 1;
    for within in [&[1u64, 0][..], &both[..]] {
        let (index, w0, w1, mut m0, mut m1) = two_shard_index();
        put(&index, w1, &[99], None, &mut m1);
        let groups = GroupViews::new();
        let gens = [AtomicU64::new(0), AtomicU64::new(0)];
        let (index_r, groups_r, gens_r) = (&index, &groups, &gens);
        run_gated_rounds(
            40,
            false,
            &mut m0,
            |m0, _| {
                add_state_cap(&groups, 0, &[11, 22], &[11]);
                gens[0].fetch_add(1, Ordering::AcqRel);
                fence(Ordering::Release);
                index
                    .apply_stored(w0, &[blk(11), blk(22)], None, m0)
                    .expect("store");
                gens[0].fetch_add(ACTIVE_MASK, Ordering::Release);
            },
            |m0, _| {
                index.apply_cleared(w0, m0);
                groups.remove(0);
            },
            move || {
                let local_kept = sharded_deepest(index_r, groups_r, &[11, 22], within, 2, |s| {
                    let raw = gens_r[s].load(Ordering::Acquire);
                    (raw >> 20, raw & ACTIVE_MASK != 0)
                });
                assert_eq!(
                    local_kept,
                    [(0, 1)],
                    "uncapped depth leaked when group view appeared"
                );
            },
        );
    }
}

#[test]
fn deepest_sharded_retries_busy_active_writers_with_equal_generations() {
    let groups = GroupViews::new();
    let both = [1u64, 0, 1u64, 0];

    // Equal generations while writers remain active across both shards must still retry.
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[11], None, &mut m0);
    put(&index, w1, &[11], None, &mut m1);
    let mut calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 1, |shard| {
        calls += 1;
        if calls == 4 {
            put(&index, w0, &[22], Some(11), &mut m0);
        }
        if calls <= 4 {
            (0, true)
        } else {
            (u64::from(shard == 0), false)
        }
    });
    assert_eq!((kept, calls), (vec![(0, 2)], 8));

    // Post-pass busy with an equal generation must retry until the writer finishes.
    index.apply_removed(w0, &[SequenceHash(22)], &mut m0);
    let mut post_busy_calls = 0usize;
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 1, |shard| {
        post_busy_calls += 1;
        if post_busy_calls == 4 && shard == 1 {
            put(&index, w1, &[22], Some(11), &mut m1);
        }
        match post_busy_calls {
            1..=2 => (0, false),
            3..=4 => (0, shard == 1),
            _ => (u64::from(shard == 1), false),
        }
    });
    assert_eq!((kept, post_busy_calls), (vec![(128, 2)], 8));

    // Persistent active writer exhausts at the 16-pass bound and draws RNG at most once.
    put(&index, w0, &[22], Some(11), &mut m0);
    let (mut exhaust_calls, mut seq) = (0usize, [0u32, 1].into_iter());
    let (asked, kept) = sharded_asked(
        &index,
        &groups,
        &[11, 22],
        &both,
        1,
        |_| {
            exhaust_calls += 1;
            (0, true)
        },
        |n| {
            assert_eq!(n, 2);
            seq.next().expect("draw")
        },
    );
    assert_eq!(
        (exhaust_calls, asked.len(), kept),
        (2 + 2 * 15, 1, vec![(0, 2)])
    );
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
    let groups = Arc::new(GroupViews::new());
    let draw_cap1 = |within: &[u64],
                     first: u32,
                     gen_fn: &mut dyn FnMut(usize) -> (u64, bool)|
     -> (Vec<(u32, u32)>, usize) {
        let mut seq = [first, 1 - first].into_iter();
        let (asked, kept) = sharded_asked(&index, &groups, &[11, 22], within, 1, gen_fn, |n| {
            assert_eq!(n, 2);
            seq.next().expect("draw")
        });
        (kept, asked.len())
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
            assert_eq!(
                (gen_calls, draws, kept),
                (usize::from(!with_group), 1, vec![expected])
            );
        }
    }
    groups.remove(9);

    // Deterministic single-shard discard: insert unrelated view after pruning is chosen.
    for (first, expected) in [(0u32, (0, 2)), (1u32, (1, 2))] {
        assert!(groups.is_empty());
        let g = Arc::clone(&groups);
        overlap::on_sharded_scan(move || {
            let _ = g.get_or_create(9);
        });
        let mut gen_calls = 0usize;
        let (kept, draws) = draw_cap1(&single, first, &mut |_| {
            gen_calls += 1;
            (0, false)
        });
        assert!(!groups.is_empty(), "hook must install group view mid-pass");
        assert_eq!((gen_calls, draws, kept), (1, 1, vec![expected]));
        groups.remove(9);
    }

    // Coordinated concurrent single-shard discard across threads guarantees every round discards.
    run_gated_rounds(
        40,
        false,
        &mut (),
        |(), _| {
            let _ = groups.get_or_create(9);
        },
        |(), _| {
            groups.remove(9);
            assert!(groups.is_empty());
        },
        || {
            let (kept, draws) = draw_cap1(&single, 0, &mut |_| (0, false));
            assert_eq!(draws, 1, "discarded single-shard pass must not consume RNG");
            assert_eq!(kept, [(0, 2)]);
        },
    );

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
        let mut draws = Vec::new();
        let (_, kept) = sharded_asked(&index, &groups, hashes, within, cap, gen_fn, |n| {
            let pick = ((u128::from(draw.next_u64()) * u128::from(n)) >> 64) as u32;
            draws.push((n, pick));
            pick
        });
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
    put(&index, w129, &[11, 22, 33], None, &mut ChainBlockMap::new());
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
    put(&index, w0, &[11, 22, 33], None, &mut ChainBlockMap::new());
    put(&index, w128, &[11, 22], None, &mut ChainBlockMap::new());
    let both = [1u64, 0, 1u64, 0];

    for trigger_call in [0usize, 30, 32] {
        let groups = Arc::new(GroupViews::new());
        if trigger_call == 0 {
            let g = Arc::clone(&groups);
            overlap::on_sharded_scan(move || add_state_cap(&g, 0, &[11, 22, 33], &[11]));
        }
        let mut calls = 0usize;
        let (asked, kept) = sharded_asked(
            &index,
            &groups,
            &[11, 22, 33],
            &both,
            1,
            |_| {
                calls += 1;
                if trigger_call != 0 && calls == trigger_call {
                    let g = Arc::clone(&groups);
                    overlap::on_sharded_scan(move || add_state_cap(&g, 0, &[11, 22, 33], &[11]));
                }
                (0, true)
            },
            |_| 0,
        );
        assert_eq!(
            (calls, asked.len(), kept),
            (2 + 2 * 15, 0, vec![(128, 2)]),
            "trigger_call={trigger_call}"
        );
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
    assert_eq!(
        (sharded.is_empty(), sharded.shard_gen(0)),
        (true, (0, false))
    );

    let st = || (sharded.is_empty(), sharded.shard_gen(0));
    sharded.apply_removed(w0, &[SequenceHash(9)], &mut map);
    sharded.apply_cleared(w0, &mut map);
    sharded
        .apply_stored(w0, &[], None, &mut map)
        .expect("empty");
    assert_eq!(st(), (true, (0, false)));

    sharded
        .apply_stored(w0, &[blk(1)], None, &mut map)
        .expect("1");
    assert_eq!(st(), (false, (1, false)));

    sharded
        .apply_stored(w0, &[blk(2)], None, &mut map)
        .expect("2");
    assert_eq!(sharded.shard_gen(0), (2, false));

    sharded.apply_removed(w0, &[SequenceHash(999)], &mut map);
    assert_eq!(sharded.shard_gen(0), (2, false));

    sharded.apply_removed(w0, &[SequenceHash(2)], &mut map);
    assert_eq!(st(), (false, (3, false)));

    sharded.apply_removed(w0, &[SequenceHash(1)], &mut map);
    assert!(sharded.is_empty() && map.is_empty() && map.capacity() > 0);
    assert_eq!(sharded.shard_gen(0), (4, false));
    sharded.apply_cleared(w0, &mut map);
    assert_eq!(
        (st(), map.capacity(), sharded.shard_gen(1)),
        ((true, (4, false)), 0, (0, false))
    );

    let refused = sharded.apply_stored(w0, &[blk(3)], Some(SequenceHash(7)), &mut map);
    assert!(matches!(refused, Err(ApplyError::WorkerNotTracked)) && sharded.is_empty());
    assert_eq!(sharded.shard_gen(0), (4, false));

    let id0 = to_sharded(w0).expect("sharded id");
    sharded.bump_gen(id0, || {
        assert_eq!(st(), (true, (4, true)));
        put(&sharded.index, id0, &[6], None, &mut map);
        assert!(!sharded.is_empty(), "nonempty once credited");
    });
    assert_eq!(st(), (false, (5, false)));
    sharded.apply_cleared(w0, &mut map);
    assert_eq!((st(), map.capacity()), ((true, (6, false)), 0));

    let mut w8 = 0;
    for at in 1..=8 {
        w8 = sharded.intern_worker(&format!("w{at}")).expect("interned");
    }
    assert!((128..256).contains(&w8), "the ninth worker opens shard 1");
    let mut map8 = ChainBlockMap::new();
    for hash in [4, 5] {
        sharded
            .apply_stored(w8, &[blk(hash)], None, &mut map8)
            .expect("s1");
    }
    let ((g0, b0), (g1, b1)) = (sharded.shard_gen(0), sharded.shard_gen(1));
    assert_eq!((b0, b1, g1), (false, false, 2));
    let id8 = to_sharded(w8).expect("sharded id");
    sharded.bump_gen(id8, || {
        assert_eq!(sharded.shard_gen(1), (g1, true));
        sharded.bump_gen(id8, || assert_eq!(sharded.shard_gen(1), (g1, true)));
        assert_eq!(sharded.shard_gen(1), (g1 + 1, true));
    });
    assert_eq!(sharded.shard_gen(1), (g1 + 2, false));
    assert!(catch_unwind(AssertUnwindSafe(|| sharded.bump_gen(id8, || panic!("op")))).is_err());
    assert_eq!(
        (sharded.shard_gen(1), sharded.shard_gen(0)),
        ((g1 + 3, false), (g0, false))
    );
}

#[test]
fn multi_shard_word_level_tie_selection_matches_dense_order_and_falls_back_cleanly() {
    let (empty_g, unrel_g) = (GroupViews::new(), GroupViews::new());
    let _ = unrel_g.get_or_create(999);
    let q = |idx: &ShardedChainIndex,
             g: &GroupViews,
             hs: &[u64],
             w: &[u64],
             cap,
             p: &mut dyn FnMut(u32) -> u32| {
        sharded_asked(idx, g, hs, w, cap, |_| (0, false), p)
    };

    // 1. All 1,024 workers across 8 shards holding a shared prefix at cap 1, 2, and mixed cap 6.
    let full = ShardedChainIndex::new(8, 128);
    let mut maps: Vec<_> = (0..8)
        .flat_map(|s| fill_shard(&full, s, 128, &[blk(11), blk(22)]))
        .collect();
    let all = [u64::MAX; 16];
    for pick in [0u32, 127, 128, 513, 1023] {
        assert_eq!(
            q(&full, &empty_g, &[11, 22], &all, 1, &mut |_| pick),
            (vec![1024], vec![(pick, 2)])
        );
    }
    let mut seq = [513u32, 513].into_iter();
    assert_eq!(
        q(&full, &empty_g, &[11, 22], &all, 2, &mut |_| seq
            .next()
            .expect("draw")),
        (vec![1024, 1023], vec![(513, 2), (514, 2)])
    );
    for s in [0usize, 2, 4, 6] {
        let (id, m) = &mut maps[s * 128];
        full.apply_stored(*id, &[blk(33)], Some(SequenceHash(22)), m)
            .expect("extend");
    }
    let (ap, mut kp) = q(&full, &empty_g, &[11, 22, 33], &all, 6, &mut |n| n - 1);
    let (au, mut ku) = q(&full, &unrel_g, &[11, 22, 33], &all, 6, &mut |n| n - 1);
    assert_eq!(
        (&ap, &kp[4..], &ku[4..]),
        (&vec![1020, 1019], &[(1023, 2), (1022, 2)][..], &kp[4..])
    );
    assert_eq!(ap, au);
    kp.sort_unstable();
    ku.sort_unstable();
    assert_eq!(kp, ku);

    // 2. Mixed exact shards (0 and 2) with a clean-tie shard (1) at cap 3.
    let mixed = ShardedChainIndex::new(3, 128);
    for (s, n) in [(0, 1), (1, 10), (2, 2)] {
        let _ = fill_shard(&mixed, s, n, &[blk(11), blk(22)]);
    }
    let mask3 = [1u64, 0, (1u64 << 10) - 1, 0, 0b11u64, 0];
    for draws in [[0u32, 0, 0], [12, 11, 0], [5, 5, 10], [0, 11, 5]] {
        let (mut i1, mut i2) = (draws.into_iter(), draws.into_iter());
        assert_eq!(
            q(&mixed, &empty_g, &[11, 22], &mask3, 3, &mut |_| i1
                .next()
                .expect("draw")),
            q(&mixed, &unrel_g, &[11, 22], &mask3, 3, &mut |_| i2
                .next()
                .expect("draw"))
        );
    }

    // 3. Partial holders + small (<= cap + 1) tie mixed with shallower workers.
    let partial = ShardedChainIndex::new(2, 128);
    for (s, n, deep) in [(0, 7, 2..7), (1, 12, 0..2)] {
        for l in 0..n {
            let id = partial
                .intern_worker_in(s, &format!("p{s}-{l}"))
                .expect("intern");
            let hs: &[u64] = if deep.contains(&l) {
                &[11, 22, 33]
            } else {
                &[11]
            };
            put(&partial, id, hs, None, &mut ChainBlockMap::new());
        }
    }
    let mask2 = [(1u64 << 7) - 1, 0, (1u64 << 12) - 1, 0];
    for cap in [1usize, 2] {
        for pick in 0..7u32 {
            assert_eq!(
                q(&partial, &empty_g, &[11, 22, 33], &mask2, cap, &mut |n| {
                    pick.min(n - 1)
                }),
                q(&partial, &unrel_g, &[11, 22, 33], &mask2, cap, &mut |n| {
                    pick.min(n - 1)
                })
            );
        }
    }

    // 4. Phase 2 extraction falls back to Pass 1's validated sample when shard_gen moves.
    let fb = ShardedChainIndex::new(2, 128);
    let _ = fill_shard(&fb, 0, 10, &[blk(11), blk(22)]);
    let mut s1_maps = fill_shard(&fb, 1, 10, &[blk(11), blk(22)]);
    let fb_mask = [(1u64 << 10) - 1, 0, (1u64 << 10) - 1, 0];
    let mut gen_calls = 0usize;
    let (asked, kept) = sharded_asked(
        &fb,
        &empty_g,
        &[11, 22],
        &fb_mask,
        1,
        |s| {
            gen_calls += 1;
            if gen_calls == 5 && s == 1 {
                s1_maps
                    .iter_mut()
                    .for_each(|(id, m)| fb.apply_cleared(*id, m));
                return (1, false);
            }
            (0, false)
        },
        |_| 15,
    );
    assert_eq!((gen_calls, asked, kept), (5, vec![20], vec![(128, 2)]));
}

#[test]
fn probe_shard_cap2_floor_keeps_all_whole_word_winners_past_partial_draws() {
    let idx = ShardedChainIndex::new(2, 128);
    let _ = fill_shard(&idx, 0, 4, &[blk(11), blk(22), blk(33)]);
    for i in 4..10 {
        let id = idx.intern_worker_in(0, &format!("p-{i}")).expect("intern");
        let hs: &[u64] = if i < 6 { &[11] } else { &[11, 22] };
        put(&idx, id, hs, None, &mut ChainBlockMap::new());
    }
    let (empty_g, unrel_g, mask) = (GroupViews::new(), GroupViews::new(), [(1u64 << 10) - 1, 0]);
    let _ = unrel_g.get_or_create(999);
    let run = |g: &GroupViews| {
        let (a, mut k) = sharded_asked(&idx, g, &[11, 22, 33], &mask, 4, |_| (0, false), |_| 0);
        k.sort_unstable();
        (a, k)
    };
    let expected = (vec![], vec![(0, 3), (1, 3), (2, 3), (3, 3)]);
    assert_eq!(run(&empty_g), expected);
    assert_eq!(run(&unrel_g), expected);
}

#[test]
fn single_shard_phase2_validates_shard_gen_on_concurrent_eviction() {
    use crate::worker_host::kv_tables::DenseSharded;

    let sharded = DenseSharded::new_for_test();
    let mut maps: Vec<_> = (0..6)
        .map(|i| {
            let (w, mut m) = (
                sharded.intern_worker(&format!("s-{i}")).expect("w"),
                ChainBlockMap::new(),
            );
            sharded
                .apply_stored(w, &[blk(11), blk(22)], None, &mut m)
                .expect("store");
            (w, m)
        })
        .collect();
    let (w0, ref mut m0) = maps[0];
    sharded
        .apply_stored(w0, &[blk(33)], Some(SequenceHash(22)), m0)
        .expect("ext");

    let (empty_g, single) = (GroupViews::new(), [(1u64 << 6) - 1, 0]);
    let run = |on_draw: &mut dyn FnMut() -> u32| {
        let mut gen_calls = 0usize;
        let gen_fn = |s| {
            gen_calls += 1;
            sharded.shard_gen(s)
        };
        let (asked, kept) = sharded_asked(
            &sharded.index,
            &empty_g,
            &[11, 22, 33],
            &single,
            2,
            gen_fn,
            |_| on_draw(),
        );
        (gen_calls, asked, kept)
    };
    assert_eq!(run(&mut || 2), (2, vec![5], vec![(0, 3), (3, 2)]));
    assert_eq!(
        run(&mut || {
            sharded.apply_removed(w0, &[SequenceHash(33)], m0);
            2
        }),
        (2, vec![5], vec![(0, 3), (1, 2)])
    );
}
