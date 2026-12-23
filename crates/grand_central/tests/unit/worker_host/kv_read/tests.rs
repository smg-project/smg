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
        kv_tables::LaneWriter,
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

fn mask_of(ids: &[u32]) -> Vec<u64> {
    let top = ids.iter().copied().max().map_or(0, |id| id as usize + 1);
    let mut mask = vec![0u64; top.div_ceil(64)];
    for &id in ids {
        mask[id as usize / 64] |= 1u64 << (id % 64);
    }
    mask
}

#[test]
fn multi_shard_event_index_lookup_and_reuse_stay_dense_across_shards() {
    let bed = Bed::new();
    let rows: Vec<_> = (0..72usize)
        .map(|at| {
            let id = bed.row(&format!("http://w{at}:8000"), MODEL);
            bed.stores(
                id,
                &[11, 22, 33][..if at.is_multiple_of(18) { 3 } else { 2 }],
            );
            id
        })
        .collect();
    let index = bed.index();
    let nums: Vec<_> = (0..72usize)
        .map(|at| {
            let num = index
                .worker_number(&format!("http://w{at}:8000"))
                .expect("w");
            assert!(num < 1_024, "dense worker number {num}");
            num
        })
        .collect();
    assert_eq!(
        (index.worker_blocks(1_024), index.worker_blocks(u32::MAX)),
        (0, 0)
    );
    assert_eq!(bed.tables.index_entries(), [(MODEL.into(), 20)]);

    let deepest_ids = [nums[0], nums[18], nums[36], nums[54]];

    // Short slice (3 words): shard 1 has only 1 word, exercising `.min(within.len())`.
    let short_mask = mask_of(&[nums[0], nums[1], nums[8]]);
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
        index.deepest_into(
            &[11, 22, 33],
            4,
            &short_mask,
            2,
            &mut |n| {
                asked.push(n);
                pick
            },
            &mut kept,
        );
        assert_eq!(
            (&kept[..], &asked[..]),
            (&[(nums[0], 3), (tie, 2)][..], &[2][..])
        );
    }

    let all_mask = mask_of(&nums);
    let mut winners: Vec<_> = (0..4u32)
        .map(|pick| {
            let (mut one, mut asked) = (Vec::new(), Vec::new());
            index.deepest_into(
                &[11, 22, 33],
                4,
                &all_mask,
                1,
                &mut |n| {
                    asked.push(n);
                    pick
                },
                &mut one,
            );
            let stats = overlap::take_lookup_stats();
            assert_eq!(
                (
                    asked,
                    one.len(),
                    one[0].1,
                    stats.peak_buffer,
                    stats.peak_heap,
                    stats.candidate_visits
                ),
                (vec![4], 1, 3, 1, 1, 72)
            );
            one[0].0
        })
        .collect();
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
    store_ok(&bed.tables, rows[10], 2, &[77, 88]);
    assert_eq!(ask(&[77, 88], &nums, 4, &mut |_| 0), [(nums[10], 2)]);

    let d3 = |k: &[(u32, u32)], d: u32| k.iter().filter(|&&(_, x)| x == d).count();
    for draw_last in [false, true] {
        kept = ask(&[11, 22, 33], &nums, 6, &mut |n| {
            if draw_last {
                n - 1
            } else {
                0
            }
        });
        assert_eq!((kept.len(), d3(&kept, 3), d3(&kept, 2)), (6, 4, 2));
        assert!(deepest_ids.iter().all(|&id| kept.contains(&(id, 3))));
        let mut ids: Vec<u32> = kept.iter().map(|&(w, _)| w).collect();
        ids.sort_unstable();
        ids.dedup();
        assert!(ids.len() == 6 && ids.iter().all(|id| nums.contains(id)));
    }

    let tied: Vec<_> = nums
        .iter()
        .copied()
        .filter(|n| !deepest_ids.contains(n))
        .collect();
    kept = ask(&[11, 22, 33], &tied, 4, &mut |n| n - 1);
    assert!(kept.len() == 4 && kept.iter().all(|&(_, d)| d == 2));

    let shard1: Vec<_> = nums
        .iter()
        .copied()
        .filter(|n| (128..256).contains(n))
        .collect();
    kept = ask(&[11, 22, 33], &shard1, 4, &mut |_| 0);
    assert!(
        !shard1.is_empty() && kept.len() == 4 && kept.iter().all(|&(w, _)| shard1.contains(&w))
    );

    assert!(nums[18] >= 128);
    assert_eq!(
        stored_state_group(&bed.tables, rows[18], 2, (1, &[11, 22, 33]), 4, &[11]),
        BatchOutcome::Applied
    );
    assert_eq!(
        ask(&[11, 22, 33], &[nums[18]], 4, &mut |_| 0),
        [(nums[18], 1)]
    );

    let trio = [nums[0], nums[8], nums[18]];
    for (cap, mut exp) in [
        (2, vec![(nums[0], 3), (nums[8], 2)]),
        (3, vec![(nums[0], 3), (nums[8], 2), (nums[18], 1)]),
    ] {
        let mut k = ask(&[11, 22, 33], &trio, cap, &mut |_| 0);
        k.sort_unstable();
        exp.sort_unstable();
        assert_eq!(k, exp);
    }

    kept = ask(&[11, 22, 33], &nums, 6, &mut |n| n - 1);
    assert_eq!((kept.len(), d3(&kept, 3), d3(&kept, 2)), (6, 3, 3));
    assert!([nums[0], nums[36], nums[54]]
        .iter()
        .all(|&id| kept.contains(&(id, 3))));
    assert!(ask(&[11, 22, 33], &nums, 0, &mut |_| 0).is_empty());

    let (departed, reused_before) = (*nums.last().expect("last"), index.numbers_reused());
    bed.leaves(*rows.last().expect("last row"));
    let fresh_row = bed.row("http://replacement:8000", MODEL);
    bed.stores(fresh_row, &[11]);
    let fresh = index
        .worker_number("http://replacement:8000")
        .expect("fresh");
    assert_eq!(
        (fresh, index.numbers_reused()),
        (departed, reused_before + 1)
    );
    assert_eq!(ask(&[11, 22], &[fresh], 4, &mut |_| 0), [(fresh, 1)]);
    let peer = nums
        .iter()
        .copied()
        .find(|&id| id != fresh && id % 128 == fresh % 128)
        .expect("peer");
    assert_ne!(peer / 128, fresh / 128);
    assert_eq!(ask(&[11, 22], &[peer], 4, &mut |_| 0), [(peer, 2)]);
}

fn draw_below(draw: &mut crate::Draw, n: u32) -> u32 {
    ((u128::from(draw.next_u64()) * u128::from(n)) >> 64) as u32
}

fn wait_val(slot: &AtomicUsize, done: &AtomicBool, want: usize) -> bool {
    while !done.load(Ordering::Acquire) && slot.load(Ordering::Acquire) != want {
        std::hint::spin_loop();
    }
    !done.load(Ordering::Acquire)
}

struct Stop<'a>(&'a AtomicBool);
impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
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

fn admit_op(
    tables: &KvTables,
    row: WorkerId,
    seq: u64,
    mut op: impl FnMut(&mut LaneWriter<'_>, &mut ChainBlockMap),
) {
    let facts = BatchFacts {
        sequence: seq,
        ..BatchFacts::default()
    };
    let out = tables.admit_through(row, 0, facts, &mut |lane| {
        let mut map = std::mem::take(lane.map());
        op(lane, &mut map);
        *lane.map() = map;
    });
    assert_eq!(out, BatchOutcome::Applied);
}

fn remove_keys(tables: &KvTables, row: WorkerId, seq: u64, keys: &[SequenceHash]) {
    admit_op(tables, row, seq, |lane, map| lane.removed(keys, map));
}

fn clear_lane(tables: &KvTables, row: WorkerId, seq: u64) {
    admit_op(tables, row, seq, |lane, map| lane.cleared(map));
}

#[test]
fn cross_shard_handoff_keeps_holds_a_block_true() {
    use std::sync::Barrier;

    let (bed, rows, index, n0, n8) = two_shard_bed("h", 9);
    assert!(!index.holds_a_block());

    let rm1 = |r, s, k, c| remove_keys(&bed.tables, r, s, &[SequenceHash(1_000 * k + c)]);
    let st = |r, s, hs: &[u64]| store_ok(&bed.tables, r, s, hs);
    for (seq, hs) in [(1, &[11u64, 22][..]), (2, &[33][..])] {
        st(rows[0], seq, hs);
        assert!(index.holds_a_block());
    }
    for (seq, k, c) in [(3, 1, 22), (4, 2, 33)] {
        rm1(rows[0], seq, k, c);
        assert!(index.holds_a_block());
    }

    let read = |started: &Barrier, done: &AtomicBool, s: &[AtomicUsize; 3]| {
        let (_stop, mut acked) = (Stop(done), 0usize);
        started.wait();
        while !done.load(Ordering::Acquire) {
            let ep = s[1].load(Ordering::Acquire);
            assert!(index.holds_a_block());
            s[0].fetch_add(1, Ordering::Relaxed);
            if ep > acked {
                acked = ep;
                s[2].store(ep, Ordering::Release);
            }
        }
    };
    let ack = |step: usize, done: &AtomicBool, s: &[AtomicUsize; 3]| {
        step >= 10 || {
            assert!(index.worker_blocks(n0) == 0 && index.worker_blocks(n8) > 0);
            s[1].store(step + 1, Ordering::Release);
            wait_val(&s[2], done, step + 1)
        }
    };
    let (started, done) = (Barrier::new(2), AtomicBool::new(false));
    let (sync, mut seq0, mut seq8) = ([const { AtomicUsize::new(0) }; 3], 4u64, 0u64);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        scope.spawn(|| read(&started, &done, &sync));
        started.wait();
        for round in 0..500usize {
            (seq8, seq0) = (seq8 + 1, seq0 + 1);
            st(rows[8], seq8, &[44]);
            clear_lane(&bed.tables, rows[0], seq0);
            if !ack(round, &done, &sync) {
                break;
            }
            (seq0, seq8) = (seq0 + 1, seq8 + 1);
            st(rows[0], seq0, &[11]);
            rm1(rows[8], seq8, seq8 - 1, 44);
        }
    });
    assert!(sync[2].load(Ordering::Acquire) == 10 && sync[0].load(Ordering::Relaxed) >= 10);
    assert!(index.holds_a_block());

    let (started, done, turn) = (Barrier::new(3), AtomicBool::new(false), AtomicUsize::new(0));
    let sync = [const { AtomicUsize::new(0) }; 3];
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        scope.spawn(|| {
            let _stop = Stop(&done);
            started.wait();
            for step in 0..200usize {
                if !wait_val(&turn, &done, step * 3) {
                    break;
                }
                seq8 += 1;
                st(rows[8], seq8, &[44]);
                assert!(index.worker_blocks(n8) > 0);
                turn.store(step * 3 + 1, Ordering::Release);
                if !wait_val(&turn, &done, step * 3 + 2) {
                    break;
                }
                seq8 += 1;
                rm1(rows[8], seq8, seq8 - 1, 44);
                turn.store((step + 1) * 3, Ordering::Release);
            }
        });
        scope.spawn(|| read(&started, &done, &sync));
        started.wait();
        for step in 0..200usize {
            if !wait_val(&turn, &done, step * 3 + 1) {
                break;
            }
            clear_lane(&bed.tables, rows[0], seq0 + 1);
            if !ack(step, &done, &sync) {
                break;
            }
            st(rows[0], seq0 + 2, &[11]);
            seq0 += 2;
            assert!(index.worker_blocks(n0) > 0);
            turn.store(step * 3 + 2, Ordering::Release);
        }
        let _ = wait_val(&turn, &done, 200 * 3);
    });
    assert!(sync[2].load(Ordering::Acquire) == 10 && sync[0].load(Ordering::Relaxed) >= 10);
    assert!(index.holds_a_block());

    rm1(rows[0], seq0 + 1, seq0, 11);
    assert!(!index.holds_a_block());
    rm1(rows[0], seq0 + 2, 99, 99);
    bed.leaves(rows[1]);
    assert!(!index.holds_a_block());
    st(rows[8], seq8 + 1, &[55]);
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

    let round_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (go_tx, go_rx) = mpsc::sync_channel::<()>(0);
        let (settle_tx, settle_rx) = mpsc::sync_channel::<()>(0);
        let (_finish, round_done_ref) = (Stop(&round_done), &round_done);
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

    struct ClearHook<'a>(bool, &'a AtomicBool);
    impl Drop for ClearHook<'_> {
        fn drop(&mut self) {
            if !self.1.load(Ordering::Acquire) {
                if self.0 {
                    overlap::on_after_shard_probe(|_| {});
                } else {
                    overlap::on_sharded_scan(|| {});
                }
            }
        }
    }

    let (gate_tx, gate_rx) = mpsc::sync_channel::<mpsc::SyncSender<()>>(0);
    let reads = AtomicUsize::new(0);
    let reads_ref = &reads;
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
        move |_| {
            let fired = Arc::new(AtomicBool::new(false));
            let _clear = ClearHook(after_probe, &fired);
            let (tx, fired_hook) = (gate_tx.clone(), Arc::clone(&fired));
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(0);
            let fire = move || {
                fired_hook.store(true, Ordering::Release);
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
            assert!(fired.load(Ordering::Acquire), "gated hook did not fire");
            reads_ref.fetch_add(1, Ordering::Relaxed);
        },
    );
    assert_eq!(reads.load(Ordering::Relaxed), rounds);
}

#[test]
fn cross_shard_prefix_handoff_never_false_misses() {
    let (bed, rows, index, n0, n8) = two_shard_bed("p", 10);
    // Anchor both shards nonempty throughout the handoff.
    for (r, hs) in [
        (rows[1], &[99u64][..]),
        (rows[9], &[88]),
        (rows[0], &[11, 22]),
    ] {
        store_ok(&bed.tables, r, 1, hs);
    }
    let both = mask_of(&[n0, n8]);
    let mut seqs = (1u64, 0u64);
    let do_handoff = |(s0, s8): &mut (u64, u64), round: usize| {
        (*s0, *s8) = (*s0 + 1, *s8 + 1);
        if round.is_multiple_of(2) {
            store_ok(&bed.tables, rows[8], *s8, &[11, 22]);
            clear_lane(&bed.tables, rows[0], *s0);
        } else {
            store_ok(&bed.tables, rows[0], *s0, &[11, 22]);
            let ks = [
                SequenceHash(1_000 * (*s8 - 1) + 11),
                SequenceHash(1_000 * (*s8 - 1) + 22),
            ];
            remove_keys(&bed.tables, rows[8], *s8, &ks);
        }
    };
    let check2 = |cap: usize, k: &mut Vec<(u32, u32)>| {
        index.deepest_into(&[11, 22], 4, &both, cap, &mut |_| 0, k);
        assert!(!k.is_empty() && k.iter().all(|&(_, d)| d == 2), "{k:?}");
    };
    // Deterministic handoff between pass 1's shard probes must retry and keep depth 2.
    run_gated_rounds(
        40,
        true,
        &mut seqs,
        do_handoff,
        |_, _| {},
        || check2(4, &mut Vec::new()),
    );

    // Concurrent stress: keep probing during handoffs, then assert strictly once settled.
    let reads = AtomicUsize::new(0);
    run_coordinated_rounds(
        500,
        &mut seqs,
        do_handoff,
        |_, _| {},
        |done| {
            let mut kept = Vec::new();
            loop {
                index.deepest_into(&[11, 22], 4, &both, 4, &mut |_| 0, &mut kept);
                reads.fetch_add(1, Ordering::Relaxed);
                if done.load(Ordering::Acquire) {
                    check2(4, &mut kept);
                    break;
                }
            }
        },
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
    let extend_22 = |row: WorkerId, seq: u64, base: u64| {
        let block = StoredBlock {
            seq_hash: SequenceHash(1_000 * seq + 22),
            content_hash: ContentHash(22),
        };
        admit_op(&bed.tables, row, seq, |l, m| {
            l.stored(&[block], Some(SequenceHash(1_000 * base + 11)), m)
                .expect("ext");
        });
    };
    let drop_22 = |row: WorkerId, seq: u64, key_seq: u64| {
        remove_keys(&bed.tables, row, seq, &[SequenceHash(1_000 * key_seq + 22)]);
    };
    let blocks = || (index.worker_blocks(n0), index.worker_blocks(n8));
    let (base0, base8) = (seqs.0, seqs.1 + 1);
    store_ok(&bed.tables, rows[8], base8, &[11]);
    let mut suffix_state = (base0 + 1, base8 + 1, 0u64, base8 + 1);
    extend_22(rows[8], suffix_state.3, base8);
    drop_22(rows[0], suffix_state.0, base0);
    assert_eq!(blocks(), (1, 2));
    // Gate each transfer of block 22 from n8 to n0 after shard 0's probe and assert the original lookup.
    run_gated_rounds(
        40,
        true,
        &mut suffix_state,
        |(s0, s8, s0_22, s8_22), _| {
            assert_eq!(blocks(), (1, 2));
            (*s0, *s8, *s0_22) = (*s0 + 1, *s8 + 1, *s0 + 1);
            extend_22(rows[0], *s0_22, base0);
            drop_22(rows[8], *s8, *s8_22);
            assert_eq!(blocks(), (2, 1));
        },
        |(s0, s8, s0_22, s8_22), _| {
            (*s0, *s8, *s8_22) = (*s0 + 1, *s8 + 1, *s8 + 1);
            extend_22(rows[8], *s8_22, base8);
            drop_22(rows[0], *s0, *s0_22);
            assert_eq!(blocks(), (1, 2));
        },
        || {
            let mut kept = Vec::new();
            let mut no_tie = |_| panic!("unexpected tie draw");
            index.deepest_into(&[11, 22], 4, &both, 1, &mut no_tie, &mut kept);
            assert_eq!(
                (kept, overlap::take_lookup_stats().scans),
                (vec![(n0, 2)], 2)
            );
        },
    );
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
    assert_eq!((r.is_empty(), single_calls), (true, 0));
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
    let (h11, h31, h51, h71) = (
        &[11u64, 22][..],
        &[31, 32][..],
        &[51, 52][..],
        &[71, 72][..],
    );
    assert_eq!(
        store_on(&index, &groups, (h11, 4, 3, 0), (w0, h11, None, &mut m0)),
        (vec![(0, 2)], 6)
    );

    // Retry from the `holding == 1` per-shard walk (prefix held on shard 1 outside `within`).
    let w1_other = index.intern_worker_in(1, "w1_other").expect("w1_other");
    put(&index, w1_other, h31, None, &mut ChainBlockMap::new());
    assert_eq!(
        store_on(&index, &groups, (h31, 4, 4, 1), (w0, h31, None, &mut m0)).0,
        [(0, 2)]
    );

    // Retry a partial multi-shard hit when a deeper suffix moves across shards.
    put(&index, w0, &[61], None, &mut m0);
    put(&index, w1, &[61], None, &mut m1);
    assert_eq!(
        store_on(
            &index,
            &groups,
            (&[61, 62], 1, 3, 0),
            (w0, &[62], Some(61), &mut m0)
        ),
        (vec![(0, 2)], 6)
    );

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

    // Retry from the `score_into` path when `groups` is non-empty, including depth-0 cap.
    let _ = groups.get_or_create(1);
    assert_eq!(
        store_on(&index, &groups, (h51, 4, 4, 1), (w0, h51, None, &mut m0)).0,
        [(0, 2)]
    );

    add_state_cap(&groups, 0, &[99], &[99]);
    put(&index, w0, h71, None, &mut m0);
    assert_eq!(
        store_on(&index, &groups, (h71, 4, 4, 1), (w1, h71, None, &mut m1)),
        (vec![(128, 2)], 6)
    );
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

    let (both, mut seqs) = (mask_of(&[n0, n8]), (2u64, 2u64));
    // Coordinate stores between pass 1's shard 0 (empty) and shard 1 probes so retry picks n0.
    run_gated_rounds(
        40,
        true,
        &mut seqs,
        |(s0, s8), _| {
            (*s0, *s8) = (*s0 + 1, *s8 + 1);
            store_ok(&bed.tables, rows[0], *s0, &[11, 22]);
            store_ok(&bed.tables, rows[8], *s8, &[11]);
        },
        |(s0, s8), _| {
            (*s0, *s8) = (*s0 + 1, *s8 + 1);
            clear_lane(&bed.tables, rows[8], *s8);
            clear_lane(&bed.tables, rows[0], *s0);
            assert!(!index.holds_a_block());
        },
        || {
            let mut kept = Vec::new();
            index.deepest_into(&[11, 22], 4, &both, 1, &mut |_| 0, &mut kept);
            assert_eq!(kept, [(n0, 2)]);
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

    for groups in [&empty_groups, &non_empty_groups] {
        let (expected, stable_draws) = run_draw(groups, &[11, 22, 33], &mut |_| (0, false));
        assert_eq!(stable_draws, 1);
        for hs in [&[11u64, 22, 33][..], &[11, 22][..]] {
            let mut tick = 0u64;
            let (kept, draws) = run_draw(groups, hs, &mut |_| {
                tick += 1;
                (tick, false)
            });
            assert_eq!((draws, kept, tick), (1, expected.clone(), 2 + 2 * 15));
        }
    }
}

#[test]
fn first_store_publishes_holds_only_after_worker_credit() {
    let (bed, rows, index, n0, _n8) = two_shard_bed("c", 9);
    let mut seq = 0u64;
    let put0 = |s: &mut u64, hs: &[u64]| {
        *s += 1;
        store_ok(&bed.tables, rows[0], *s, hs);
    };
    let clr0 = |s: &mut u64| {
        *s += 1;
        clear_lane(&bed.tables, rows[0], *s);
    };
    assert!(!index.holds_a_block() && index.worker_blocks(n0) == 0);
    run_coordinated_rounds(
        1_000,
        &mut seq,
        |s, _| put0(s, &[11, 22, 33, 44]),
        |s, _| {
            clr0(s);
            assert!(!index.holds_a_block() && index.worker_blocks(n0) == 0);
        },
        |done| {
            while !index.holds_a_block() && !done.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            assert!(!index.holds_a_block() || index.worker_blocks(n0) > 0);
        },
    );
    put0(&mut seq, &[11, 22]);
    run_coordinated_rounds(
        1_000,
        &mut seq,
        |s, _| clr0(s),
        |s, r| {
            if r + 1 < 1_000 {
                put0(s, &[11, 22]);
            }
        },
        |done| {
            while index.worker_blocks(n0) != 0 && !done.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            assert!(index.worker_blocks(n0) != 0 || !index.holds_a_block());
        },
    );
    put0(&mut seq, &[11, 22]);
    assert!(index.holds_a_block());
    store_ok(&bed.tables, rows[8], 1, &[33]);
    assert!(index.holds_a_block());
    clr0(&mut seq);
    assert!(index.holds_a_block());
    clear_lane(&bed.tables, rows[8], 2);
    assert!(!index.holds_a_block());
}

#[test]
fn deepest_sharded_validates_partial_full_and_appearing_groups() {
    // Thread 3: second partial hit must validate generations instead of returning a torn depth.
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[11, 22], None, &mut m0);
    put(&index, w1, &[11], None, &mut m1);
    let (both, groups, mut calls, mut g0) = ([1u64, 0, 1u64, 0], GroupViews::new(), 0usize, 0u64);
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
    let mut fc = 0usize;
    let (asked, mut kept) = sharded_asked(
        &index,
        &groups,
        &[11, 22],
        &[0b11, 0, 1, 0],
        2,
        |s| {
            fc += 1;
            if fc == 3 && s == 0 {
                index.apply_cleared(w1, &mut m1);
            }
            (u64::from(fc >= 3 && s == 0), false)
        },
        |_| 1,
    );
    kept.sort_unstable();
    assert_eq!((kept, asked.len(), fc), (vec![(0, 2), (128, 2)], 0, 6));

    // Thread 5a: retry re-evaluates groups when a cache-group view appears before the retry.
    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    put(&index, w1, &[99], None, &mut m1);
    let (groups, mut gc) = (GroupViews::new(), 0usize);
    let kept = sharded_deepest(&index, &groups, &[11, 22], &both, 2, |s| {
        gc += 1;
        if gc == 3 && s == 0 {
            add_state_cap(&groups, 0, &[11, 22], &[11]);
            put(&index, w0, &[11, 22], None, &mut m0);
        }
        (u64::from(gc >= 3 && s == 0), false)
    });
    assert_eq!(kept, [(0, 1)]);

    // Mid-pass view insertion after shard 0 probe forces a group-aware rescan without gen changes.
    for within in [&[1u64, 0][..], &both[..]] {
        let (index, w0, w1, mut m0, mut m1) = two_shard_index();
        put(&index, w0, &[11, 22], None, &mut m0);
        put(&index, w1, &[99], None, &mut m1);
        let groups = GroupViews::new();
        let (ir, gr) = (&index, &groups);
        run_gated_rounds(
            40,
            true,
            &mut (),
            |(), _| add_state_cap(&groups, 0, &[11, 22], &[11]),
            |(), _| {
                groups.remove(0);
                assert!(groups.is_empty());
            },
            move || {
                let k = sharded_deepest(ir, gr, &[11, 22], within, 2, |_| (0, false));
                assert_eq!((k, overlap::take_lookup_stats().scans), (vec![(0, 1)], 2));
            },
        );
    }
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
    let (index, single, groups) = (
        tied_three_index(),
        [0b11u64, 0],
        Arc::new(GroupViews::new()),
    );
    let draw1 = |w: &[u64], first: u32, g: &mut dyn FnMut(usize) -> (u64, bool)| {
        let mut seq = [first, 1 - first].into_iter();
        let (a, k) = sharded_asked(&index, &groups, &[11, 22], w, 1, g, |n| {
            assert_eq!(n, 2);
            seq.next().expect("draw")
        });
        (k, a.len())
    };
    let cap01 = |g: &GroupViews| {
        add_state_cap(g, 0, &[11, 22], &[11]);
        add_state_cap(g, 1, &[11, 22], &[11]);
    };
    let clear_g = || [0, 1, 9].into_iter().for_each(|w| groups.remove(w));
    for mode in 0..3u8 {
        for first in [0u32, 1] {
            clear_g();
            if mode == 1 {
                let _ = groups.get_or_create(9);
            } else if mode == 2 {
                let g = Arc::clone(&groups);
                overlap::on_after_shard_probe(move |s| {
                    assert_eq!(s, 0);
                    cap01(&g);
                });
            }
            let mut gen_calls = 0usize;
            let (k, d) = draw1(&single, first, &mut |_| {
                gen_calls += 1;
                (0, false)
            });
            let (wd, ws) = if mode == 2 { (1, 2) } else { (2, 1) };
            let scans = overlap::take_lookup_stats().scans;
            assert_eq!(
                (gen_calls, d, k, scans, groups.is_empty()),
                (0, 1, vec![(first, wd)], ws, mode == 0)
            );
        }
    }
    clear_g();
    run_gated_rounds(
        40,
        true,
        &mut (),
        |(), _| cap01(&groups),
        |(), _| {
            clear_g();
            assert!(groups.is_empty());
        },
        || {
            assert_eq!(draw1(&single, 0, &mut |_| (0, false)), (vec![(0, 1)], 1));
            assert_eq!(overlap::take_lookup_stats().scans, 2);
        },
    );
    let (both, mut g_calls) = ([1u64, 0, 1u64, 0], 0usize);
    let (k, d) = draw1(&both, 0, &mut |s| {
        g_calls += 1;
        if g_calls == 3 && s == 0 {
            let _ = groups.get_or_create(9);
        }
        (u64::from(g_calls >= 3 && s == 0), false)
    });
    assert_eq!((d, k), (1, vec![(0, 2)]));
}

#[test]
fn transient_group_view_preserves_seeded_cap2_winners() {
    let (index, groups) = (tied_three_index(), Arc::new(GroupViews::new()));
    let run = |hs: &[u64], w: &[u64], cap, g: &mut dyn FnMut(usize) -> (u64, bool)| {
        let (mut draw, mut draws) = (crate::Draw::new(3 ^ 0x3c6e_f372_fe94_f82b), Vec::new());
        let (_, k) = sharded_asked(&index, &groups, hs, w, cap, g, |n| {
            let p = draw_below(&mut draw, n);
            draws.push((n, p));
            p
        });
        (k, draws)
    };
    let three = [0b11u64, 0, 1u64, 0];
    let baseline = run(&[11, 22], &three, 2, &mut |_| (0, false));
    assert_eq!(baseline, (vec![(128, 2), (0, 2)], vec![(3, 2), (2, 0)]));

    let g_hook = Arc::clone(&groups);
    overlap::on_sharded_scan(move || {
        let _ = g_hook.get_or_create(9);
    });
    let mut gc = 0usize;
    let raced = run(&[11, 22], &three, 2, &mut |_| {
        gc += 1;
        if gc == 3 {
            assert!(!groups.is_empty());
            groups.remove(9);
        }
        (u64::from(gc >= 3), false)
    });
    assert_eq!((gc, raced), (6, baseline.clone()));

    let _ = groups.get_or_create(9);
    assert_eq!(run(&[11, 22], &three, 2, &mut |_| (0, false)), baseline);

    let w129 = index.intern_worker_in(1, "w129").expect("w129");
    put(&index, w129, &[11, 22, 33], None, &mut ChainBlockMap::new());
    let four = [0b11u64, 0, 0b11u64, 0];
    let want = vec![(129, 3), (128, 2), (0, 2)];
    assert_eq!(run(&[11, 22, 33], &four, 3, &mut |_| (0, false)).0, want);
    groups.remove(9);
    assert_eq!(run(&[11, 22, 33], &four, 3, &mut |_| (0, false)).0, want);
}

#[test]
fn appearing_group_view_respects_16_pass_bound_on_early_and_final_passes() {
    let (index, w0, w128, mut m0, mut m1) = two_shard_index();
    put(&index, w0, &[11, 22, 33], None, &mut m0);
    put(&index, w128, &[11, 22], None, &mut m1);
    let cases = [
        (false, 0usize, 1usize, 0u32, vec![(128, 2)]),
        (false, 30, 1, 0, vec![(128, 2)]),
        (false, 32, 1, 0, vec![(128, 2)]),
        (true, 0, 1, 0, vec![(128, 2)]),
        (true, 30, 1, 0, vec![(128, 2)]),
        (true, 32, 1, 0, vec![(0, 3)]),
        // Pass 16 is group-aware from the outset: mid-pass 16 view caps shard 1 without scan 17.
        (true, 32, 2, 128, vec![(0, 3), (128, 1)]),
    ];
    for (after_probe, trig, cap, target, want) in cases {
        let (groups, mut calls) = (Arc::new(GroupViews::new()), 0usize);
        let cap_hs = &[11, 22, 33][..if target == 0 { 3 } else { 2 }];
        let arm = |g: &Arc<GroupViews>| {
            let g = Arc::clone(g);
            if after_probe {
                overlap::on_after_shard_probe(move |s| {
                    assert_eq!(s, 0);
                    add_state_cap(&g, target, cap_hs, &[11]);
                });
            } else {
                overlap::on_sharded_scan(move || add_state_cap(&g, target, cap_hs, &[11]));
            }
        };
        if trig == 0 {
            arm(&groups);
        }
        let (a, mut k) = sharded_asked(
            &index,
            &groups,
            &[11, 22, 33],
            &[1, 0, 1, 0],
            cap,
            |_| {
                calls += 1;
                if trig != 0 && calls == trig {
                    arm(&groups);
                }
                (0, true)
            },
            |_| 0,
        );
        k.sort_unstable();
        assert_eq!(
            (calls, overlap::take_lookup_stats().scans, a.len(), k),
            (32, 16, 0, want),
            "after_probe={after_probe} trig={trig} target={target}"
        );
    }
}

#[test]
fn multi_shard_tie_selection_matches_dense_order_and_resolves_from_pass1() {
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

    // 1. All 1,024 workers across 8 shards: bounded peak, 64-draw Ref equivalence, and room == 0.
    let seeded_ref = |seed: u64, room: usize| -> Vec<(u32, u32)> {
        let (mut pool, mut d): (Vec<u32>, _) = ((0..1024).collect(), crate::Draw::new(seed));
        (0..room)
            .map(|_| {
                let p = draw_below(&mut d, pool.len() as u32) as usize;
                (pool.remove(p), 2)
            })
            .collect()
    };
    let full = ShardedChainIndex::new(8, 128);
    let mut maps: Vec<_> = (0..8)
        .flat_map(|s| fill_shard(&full, s, 128, &[blk(11), blk(22)]))
        .collect();
    let all = [u64::MAX; 16];
    let st =
        |s: overlap::LookupStats| [s.peak_buffer, s.peak_heap, s.candidate_visits, s.heap_steps];
    let q_st = |g, hs: &[u64], cap, p: &mut dyn FnMut(u32) -> u32| {
        let res = q(&full, g, hs, &all, cap, p);
        (res, st(overlap::take_lookup_stats()))
    };
    for g in [&empty_g, &unrel_g] {
        for pick in [0u32, 127, 128, 513, 1023] {
            let want = ((vec![1024], vec![(pick, 2)]), [1, 1, 1_024, 0]);
            assert_eq!(q_st(g, &[11, 22], 1, &mut |_| pick), want);
        }
    }
    let mut seq = [513u32, 513].into_iter();
    let want2 = (
        (vec![1024, 1023], vec![(513, 2), (514, 2)]),
        [2, 2, 1_024, 0],
    );
    assert_eq!(
        q_st(&empty_g, &[11, 22], 2, &mut |_| seq.next().expect("d")),
        want2
    );

    let last64: Vec<(u32, u32)> = (0..64).map(|i| (1023 - i, 2)).collect();
    let asked64: Vec<u32> = (0..64).map(|i| 1024 - i).collect();
    let s64 = [64, 64, 1_024, 62];
    for g in [&empty_g, &unrel_g] {
        let w1 = ((asked64.clone(), last64.clone()), s64);
        assert_eq!(q_st(g, &[11, 22], 64, &mut |n| n - 1), w1);
        let mut d = crate::Draw::new(77);
        let w2 = ((asked64.clone(), seeded_ref(77, 64)), s64);
        assert_eq!(q_st(g, &[11, 22], 64, &mut |n| draw_below(&mut d, n)), w2);
    }

    let unsharded = kv_index::ChainIndex::with_max_workers(1_024);
    let mut u_maps: Vec<_> = (0..1_024u32)
        .map(|i| {
            let (id, mut m) = (
                unsharded.intern_worker(&format!("u-{i}")).expect("u"),
                ChainBlockMap::new(),
            );
            unsharded
                .apply_stored(id, &[blk(11), blk(22)], None, &mut m)
                .expect("u");
            (id, m)
        })
        .collect();
    let u_ask = |hs: &[u64], cap, p: &mut dyn FnMut(u32) -> u32| {
        let (mut a, mut k) = (Vec::new(), Vec::new());
        overlap::deepest_within_groups(
            &unsharded,
            &unrel_g,
            hs,
            4,
            &all,
            cap,
            &mut |n| {
                a.push(n);
                p(n)
            },
            &mut k,
        );
        (a, k)
    };
    assert_eq!(
        u_ask(&[11, 22], 64, &mut |n| n - 1),
        (asked64.clone(), last64)
    );
    let mut d = crate::Draw::new(99);
    assert_eq!(
        u_ask(&[11, 22], 64, &mut |n| draw_below(&mut d, n)),
        (asked64, seeded_ref(99, 64))
    );
    // Unsharded group lookup buffers 1,024 holders, then caps and pushes them into `Top` in one pass.
    let u1 = (vec![1024], vec![(513, 2)]);
    assert_eq!(u_ask(&[11, 22], 1, &mut |_| 513), u1);
    assert_eq!(st(overlap::take_lookup_stats()), [1_024, 1, 2_048, 0]);

    for s in [0usize, 2, 4, 6] {
        let ((id, m), (uid, um)) = (&mut maps[s * 128], &mut u_maps[s * 128]);
        put(&full, *id, &[33], Some(22), m);
        unsharded
            .apply_stored(*uid, &[blk(33)], Some(SequenceHash(22)), um)
            .expect("u ext");
    }
    let top4 = vec![(0, 3), (256, 3), (512, 3), (768, 3)];
    for g in [&empty_g, &unrel_g] {
        let ((a4, mut k4), [b4, h4, v4, _]) =
            q_st(g, &[11, 22, 33], 4, &mut |_| panic!("room == 0"));
        k4.sort_unstable();
        assert!(b4 <= 4 && h4 <= 4 && v4 == 1_024 && a4.is_empty() && k4 == top4);
    }
    let ((ap, mut kp), [b1, h1, _, _]) = q_st(&empty_g, &[11, 22, 33], 6, &mut |n| n - 1);
    let ((au, mut ku), [b2, h2, _, _]) = q_st(&unrel_g, &[11, 22, 33], 6, &mut |n| n - 1);
    assert!(b1 <= 6 && h1 <= 6 && b2 <= 6 && h2 <= 6);
    assert_eq!(
        (&ap, &kp[4..], &ku[4..]),
        (&vec![1020, 1019], &[(1023, 2), (1022, 2)][..], &kp[4..])
    );
    kp.sort_unstable();
    ku.sort_unstable();
    assert_eq!((ap, kp), (au, ku));

    let wide = ShardedChainIndex::new(2, 16);
    for s in [0, 1] {
        let _ = fill_shard(&wide, s, 2, &[blk(11), blk(22)]);
    }
    for (w0, cap, wa_want, wk_want) in [
        (
            0b11u64,
            2usize,
            vec![4u32, 3],
            vec![(1089u32, 2u32), (1088, 2)],
        ),
        (0, 1, vec![2], vec![(1089, 2)]),
    ] {
        let (mut wm, mut wk, mut wa) = (vec![0u64; 34], Vec::new(), Vec::new());
        (wm[0], wm[17]) = (w0, 0b11);
        overlap::deepest_sharded_within_groups(
            &wide,
            17,
            &empty_g,
            |_| (0, false),
            &[11, 22],
            4,
            &wm,
            cap,
            &mut |n| {
                wa.push(n);
                n - 1
            },
            &mut wk,
        );
        assert_eq!((wa, wk), (wa_want, wk_want));
    }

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
                .expect("d")),
            q(&mixed, &unrel_g, &[11, 22], &mask3, 3, &mut |_| i2
                .next()
                .expect("d"))
        );
    }

    // 3. Partial holders + small (<= cap + 1) tie mixed with shallower workers.
    let partial = ShardedChainIndex::new(2, 128);
    for (s, n, deep) in [(0, 7, 2..7), (1, 12, 0..2)] {
        for l in 0..n {
            let id = partial
                .intern_worker_in(s, &format!("p{s}-{l}"))
                .expect("i");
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

    // 4. Drawn ranks resolve from Pass 1's snapshot even if shard 1 mutates during draw.
    let fb = ShardedChainIndex::new(2, 128);
    let _ = fill_shard(&fb, 0, 10, &[blk(11), blk(22)]);
    let mut s1_maps = fill_shard(&fb, 1, 10, &[blk(11), blk(22)]);
    let (fb_mask, mut gen_calls) = ([(1u64 << 10) - 1, 0, (1u64 << 10) - 1, 0], 0usize);
    let (asked, kept) = sharded_asked(
        &fb,
        &empty_g,
        &[11, 22],
        &fb_mask,
        1,
        |_| {
            gen_calls += 1;
            (0, false)
        },
        |_| {
            s1_maps
                .iter_mut()
                .for_each(|(id, m)| fb.apply_cleared(*id, m));
            15
        },
    );
    assert_eq!((gen_calls, asked, kept), (4, vec![20], vec![(133, 2)]));

    // 5. Whole-word winners at cap 4 stay intact past partial holders.
    let cap4 = ShardedChainIndex::new(2, 128);
    let _ = fill_shard(&cap4, 0, 4, &[blk(11), blk(22), blk(33)]);
    for i in 4..10 {
        let id = cap4.intern_worker_in(0, &format!("p-{i}")).expect("i");
        put(
            &cap4,
            id,
            if i < 6 { &[11] } else { &[11, 22] },
            None,
            &mut ChainBlockMap::new(),
        );
    }
    let m10 = [(1u64 << 10) - 1, 0];
    for g in [&empty_g, &unrel_g] {
        let (a, mut k) = q(&cap4, g, &[11, 22, 33], &m10, 4, &mut |_| 0);
        k.sort_unstable();
        assert_eq!((a, k), (vec![], vec![(0, 3), (1, 3), (2, 3), (3, 3)]));
    }
}

#[test]
fn single_shard_tie_draws_ignore_unrelated_writes_growth_and_gated_panics() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::worker_host::kv_tables::DenseSharded;

    let seed3 = |n: u32| draw_below(&mut crate::Draw::new(3 ^ 0x3c6e_f372_fe94_f82b), n);
    let (sharded, empty_g) = (DenseSharded::new_for_test(), GroupViews::new());
    let mut maps: Vec<_> = (0..6)
        .map(|i| {
            let (w, mut m) = (
                sharded.intern_worker(&format!("s-{i}")).expect("w"),
                ChainBlockMap::new(),
            );
            sharded
                .apply_stored(w, &[blk(11), blk(22)], None, &mut m)
                .expect("s");
            (w, m)
        })
        .collect();
    let ask = |hs: &[u64], w: &[u64], cap, p: &mut dyn FnMut(u32) -> u32| {
        let mut g = 0usize;
        let (a, k) = sharded_asked(
            &sharded.index,
            &empty_g,
            hs,
            w,
            cap,
            |s| {
                g += 1;
                sharded.shard_gen(s)
            },
            p,
        );
        (g, a, k)
    };
    let (w0, ref mut m0) = maps[0];

    // Unrelated write during draw still returns seed 3's rank-2 pick (worker 2) with 0 gen reads.
    let res = ask(&[11, 22], &[0b111, 0], 1, &mut |n| {
        sharded.apply_stored(w0, &[blk(999)], None, m0).expect("u");
        seed3(n)
    });
    assert_eq!(res, (0, vec![3], vec![(2, 2)]));

    sharded
        .apply_stored(w0, &[blk(33)], Some(SequenceHash(22)), m0)
        .expect("ext");
    for evict in [false, true] {
        let res = ask(&[11, 22, 33], &[(1u64 << 6) - 1, 0], 2, &mut |_| {
            if evict {
                sharded.apply_removed(w0, &[SequenceHash(33)], m0);
            }
            2
        });
        assert_eq!(res, (0, vec![5], vec![(0, 3), (3, 2)]));
    }

    // Growing single-shard tie [2, 3] -> [1, 2, 3] -> [0, 1, 2, 3]: gate against in-flight lookups.
    let (s_ref, g_ref) = (&sharded, &empty_g);
    let clear01 = |ms: &mut Vec<(u32, ChainBlockMap)>| {
        for (w, m) in &mut ms[..2] {
            s_ref.apply_cleared(*w, m);
        }
    };
    let lookup_seed3 = || {
        sharded_asked(
            &s_ref.index,
            g_ref,
            &[11, 22],
            &[0b1111, 0],
            1,
            |_| (0, false),
            seed3,
        )
    };
    clear01(&mut maps);
    assert_eq!(lookup_seed3(), (vec![2], vec![(3, 2)]));
    for (i, want_n) in [(1usize, 3u32), (0, 4)] {
        let (w, ref mut m) = maps[i];
        sharded
            .apply_stored(w, &[blk(11), blk(22)], None, m)
            .expect("step");
        assert_eq!(lookup_seed3(), (vec![want_n], vec![(3, 2)]));
    }
    clear01(&mut maps);
    for after_probe in [false, true] {
        let round_idx = AtomicUsize::new(0);
        let ri = &round_idx;
        run_gated_rounds(
            20,
            after_probe,
            &mut maps,
            |ms, round| {
                let ids: &[usize] = if round.is_multiple_of(2) {
                    &[1]
                } else {
                    &[1, 0]
                };
                for &i in ids {
                    let (w, ref mut m) = ms[i];
                    s_ref
                        .apply_stored(w, &[blk(11), blk(22)], None, m)
                        .expect("grow");
                }
            },
            |ms, _| clear01(ms),
            move || {
                let r = ri.fetch_add(1, Ordering::Relaxed);
                let post = if r.is_multiple_of(2) { 3u32 } else { 4u32 };
                let want = if after_probe { 2 } else { post };
                assert_eq!(lookup_seed3(), (vec![want], vec![(3, 2)]));
                assert_eq!(lookup_seed3(), (vec![post], vec![(3, 2)]));
            },
        );
    }

    // Gated harness unwinds cleanly on unfired hook or failed shard assertion instead of hanging.
    let (idx, _, w1, _, mut m1) = two_shard_index();
    put(&idx, w1, &[11], None, &mut m1);
    for (after, hit) in [(false, false), (true, true)] {
        let step = || {
            if hit {
                let _ = sharded_deepest(&idx, &empty_g, &[11], &[0, 0, 1, 0], 1, |_| (0, false));
            }
        };
        let f =
            AssertUnwindSafe(|| run_gated_rounds(1, after, &mut (), |(), _| {}, |(), _| {}, step));
        assert!(catch_unwind(f).is_err());
    }
}

#[test]
fn sharded_zero_crossing_credit_debit_never_reports_empty() {
    use std::sync::Barrier;

    let (index, w0, w1, mut m0, mut m1) = two_shard_index();
    // [0]=reads, [1]=handoff_reads, [2]=phase, [3]=reader_ready, [4]=reader_ack, [5]=w1_done
    let (rounds, done, start) = (1_000usize, AtomicBool::new(false), Barrier::new(3));
    let sync = [const { AtomicUsize::new(0) }; 6];
    let clear_after = |w_wait: u32, w_drop: u32, r: usize, m: &mut ChainBlockMap| {
        while !done.load(Ordering::Acquire) && index.worker_block_count(w_wait) == 0 {
            std::hint::spin_loop();
        }
        if done.load(Ordering::Acquire) {
            return;
        }
        if r < 4 {
            let seen = sync[1].load(Ordering::Acquire);
            while !done.load(Ordering::Acquire) && sync[1].load(Ordering::Acquire) < seen + 2 {
                std::hint::spin_loop();
            }
        }
        if r % 4 < 2 {
            index.apply_cleared(w_drop, m);
        } else {
            index.apply_removed(w_drop, &[SequenceHash(22 + (r - 1) as u64)], m);
        }
    };
    put(&index, w0, &[11], None, &mut m0);
    assert!(index.worker_block_count(w0) > 0);
    std::thread::scope(|scope| {
        let _stop = Stop(&done);
        let (idx, sync_r, done_r, start_r, m1_ref) = (&index, &sync, &done, &start, &mut m1);
        scope.spawn(move || {
            let _stop = Stop(done_r);
            start_r.wait();
            for r in 0..rounds {
                if !wait_val(&sync_r[2], done_r, r * 3 + 2) {
                    return;
                }
                if r.is_multiple_of(2) {
                    put(idx, w1, &[22 + r as u64], None, m1_ref);
                    assert!(idx.worker_block_count(w1) > 0);
                } else {
                    clear_after(w0, w1, r, m1_ref);
                }
                sync_r[5].store(r + 1, Ordering::Release);
            }
        });
        scope.spawn(move || {
            let _stop = Stop(done_r);
            start_r.wait();
            for r in 0..rounds {
                if !wait_val(&sync_r[2], done_r, r * 3 + 1) {
                    return;
                }
                assert!(!idx.is_empty(), "transient false empty");
                sync_r[0].fetch_add(1, Ordering::Relaxed);
                sync_r[3].store(r + 1, Ordering::Release);
                while !done_r.load(Ordering::Acquire)
                    && sync_r[2].load(Ordering::Acquire) < r * 3 + 3
                {
                    let in_handoff = sync_r[2].load(Ordering::Acquire) == r * 3 + 2;
                    assert!(!idx.is_empty(), "transient false empty");
                    sync_r[0].fetch_add(1, Ordering::Relaxed);
                    if in_handoff {
                        sync_r[1].fetch_add(1, Ordering::Release);
                    }
                }
                if done_r.load(Ordering::Acquire) {
                    return;
                }
                let (even, c0, c1) = (
                    r.is_multiple_of(2),
                    idx.worker_block_count(w0),
                    idx.worker_block_count(w1),
                );
                assert!(!idx.is_empty() && (c0 > 0, c1 > 0) == (!even, even));
                sync_r[0].fetch_add(1, Ordering::Relaxed);
                sync_r[4].store(r + 1, Ordering::Release);
            }
        });
        start.wait();
        for r in 0..rounds {
            sync[2].store(r * 3 + 1, Ordering::Release);
            if !wait_val(&sync[3], &done, r + 1) {
                break;
            }
            sync[2].store(r * 3 + 2, Ordering::Release);
            if r.is_multiple_of(2) {
                clear_after(w1, w0, r, &mut m0);
            } else {
                put(&index, w0, &[22 + r as u64], None, &mut m0);
                assert!(index.worker_block_count(w0) > 0);
            }
            if !wait_val(&sync[5], &done, r + 1) {
                break;
            }
            sync[2].store(r * 3 + 3, Ordering::Release);
            if !wait_val(&sync[4], &done, r + 1) {
                break;
            }
        }
        done.store(true, Ordering::Release);
    });
    let (r0, r1) = (
        sync[0].load(Ordering::Relaxed),
        sync[1].load(Ordering::Relaxed),
    );
    assert!(r0 >= rounds * 2 && r1 >= 4 && !index.is_empty());
    index.apply_cleared(w0, &mut m0);
    index.apply_cleared(w1, &mut m1);
    assert!(index.is_empty());
}
