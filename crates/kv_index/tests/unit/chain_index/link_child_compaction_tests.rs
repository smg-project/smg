use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
};

use parking_lot::Condvar;

use super::*;

fn free_table_for_class(index: &ChainIndex, slots: usize) -> Option<u32> {
    index.arena.free_tables[table_class(slots)].pop()
}

// Reusable abortable barrier so a thread panic wakes all waiters immediately.
struct SyncGate {
    parties: usize,
    state: Mutex<(usize, usize, bool)>,
    changed: Condvar,
}

impl SyncGate {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            state: Mutex::new((0, 0, false)),
            changed: Condvar::new(),
        }
    }

    fn abort(&self) {
        self.state.lock().2 = true;
        self.changed.notify_all();
    }

    fn is_aborted(&self) -> bool {
        self.state.lock().2
    }

    fn wait(&self) -> bool {
        let mut state = self.state.lock();
        if state.2 {
            return false;
        }
        let phase = state.1;
        state.0 += 1;
        if state.0 == self.parties {
            state.0 = 0;
            state.1 = phase.wrapping_add(1);
            self.changed.notify_all();
            return !state.2;
        }
        while state.1 == phase && !state.2 {
            self.changed.wait(&mut state);
        }
        !state.2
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

#[test]
fn compaction_at_end_of_arena_inserts_into_two_slot_table_on_first_call() {
    let index = ChainIndex::with_max_workers(8);
    let a = index.intern_worker("a").expect("a");
    let b = index.intern_worker("b").expect("b");
    let mut map_a = ChainBlockMap::default();
    let mut map_b = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(1, p)).collect();
    index
        .apply_stored(a, &blocks_of(&first), None, &mut map_a)
        .expect("store parent");
    let parent_run = map_a
        .get(blocks_of(&first)[0].seq_hash)
        .expect("parent")
        .run;

    let c1 = child_of_the_first_run(902);
    let c2 = child_of_the_first_run(903);
    let c3 = child_of_the_first_run(904);
    let c4 = child_of_the_first_run(905);
    index.apply_stored(a, &c1, None, &mut map_a).expect("c1");
    index.apply_stored(a, &c2, None, &mut map_a).expect("c2");
    let table_before = index.slab.run(parent_run).children.load(Ordering::Acquire);
    assert_eq!(index.arena.table_slots(table_before), 2);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (2, 0)
    );

    index.apply_removed(a, &tail_of(&c1), &mut map_a);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (1, 1)
    );

    // Store both spares before removing either so at least two free pairs stand ready for c3 and c4.
    let spares: Vec<Vec<StoredBlock>> = [950u64, 951]
        .into_iter()
        .map(|s| blocks_of(&[content(s, 0), content(s, 1)]))
        .collect();
    for spare in &spares {
        index
            .apply_stored(b, spare, None, &mut map_b)
            .expect("spare");
    }
    for spare in &spares {
        let gone: Vec<SequenceHash> = spare.iter().map(|block| block.seq_hash).collect();
        index.apply_removed(b, &gone, &mut map_b);
    }

    let pair_class = array_class(capacity_for(2));
    assert!(
        index.arena.free_arrays[ARRAY_CLASSES + pair_class].len() >= 2,
        "c3 and c4 both need reusable pairs from the free list"
    );

    end_the_arena_keeping_free_arrays(&index);
    // 6 words fit a 2-slot compacted table (2 + 2*2) but not a 4-slot grown table (2 + 2*4 = 10).
    index
        .arena
        .next
        .store((WORD_DIR * WORD_CHUNK - 6) as u64, Ordering::Relaxed);
    let version_before = index.slab.run(parent_run).version.load(Ordering::Relaxed);

    index
        .apply_stored(a, &c3, None, &mut map_a)
        .expect("compaction frees a slot in the 2-slot table on first call");

    let stats_after_c3 = index.stats();
    assert_eq!(
        (
            stats_after_c3.child_entries,
            stats_after_c3.child_tombstones,
            stats_after_c3.cap_refusals
        ),
        (2, 0, 0)
    );
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(parent_run).children.load(Ordering::Acquire)),
        2
    );
    assert_eq!(
        index.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 2
    );
    assert!(
        !index.arena.free_arrays[ARRAY_CLASSES + pair_class].is_empty(),
        "a reusable pair must remain so c4 reaches link_child"
    );
    assert!(
        stats_after_c3.runs_free >= 1,
        "a free run slot must remain so c4 reaches link_child"
    );
    let query_of = |bs: &[StoredBlock]| -> Vec<ContentHash> {
        bs.iter().map(|block| block.content_hash).collect()
    };
    assert_eq!(scores(&index, &query_of(&c1)), vec![(a, 2)]);
    assert_eq!(scores(&index, &query_of(&c2)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c3)), vec![(a, 4)]);

    // Now the 2-slot table has 2 live children, 0 tombstones, and 0 arena words left: link_child refuses c4.
    assert!(matches!(
        index.apply_stored(a, &c4, None, &mut map_a),
        Err(ApplyError::ArenaCapReached { placed: 2 })
    ));
    let stats_after_c4 = index.stats();
    assert_eq!(
        (
            stats_after_c4.child_entries,
            stats_after_c4.child_tombstones,
            stats_after_c4.cap_refusals
        ),
        (2, 0, 1)
    );
    assert_eq!(
        stats_after_c4.runs_died,
        stats_after_c3.runs_died + 2,
        "c4 must try lock-free insert_child and locked link_child, discarding both runs"
    );
    assert_eq!(
        index.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 4,
        "c4 must enter link_child's locked grow/compact check on the full 2-slot table"
    );
    assert_eq!(scores(&index, &query_of(&c2)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c3)), vec![(a, 4)]);
    assert_eq!(scores(&index, &query_of(&c4)), vec![(a, 2)]);
}

#[test]
fn compaction_of_full_eight_slot_table_still_returns_at_cap_in_one_version_step() {
    // Case A: capped at 8 slots (cap_words = 18 -> table_can_grow == false).
    let mut capped = ChainIndex::with_max_workers(8);
    capped.lower_arena_cap(18);
    assert_eq!(capped.arena.largest_table_slots(), 8);
    let w = capped.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent = content(920, 0);
    let chains: Vec<[ContentHash; 2]> = (0..9).map(|i| [parent, content(921, i)]).collect();
    for chain in &chains[..7] {
        capped
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("6 live children fill 3/4 of 8 slots");
    }
    assert_eq!(capped.stats().child_entries, 6);
    capped.apply_removed(w, &[blocks_of(&chains[1])[1].seq_hash], &mut map);
    capped
        .apply_stored(w, &blocks_of(&chains[7]), None, &mut map)
        .expect("refill to 6 live, 1 tombstone");
    assert_eq!(
        (
            capped.stats().child_entries,
            capped.stats().child_tombstones
        ),
        (6, 1)
    );
    let parent_run = capped.head_entry(parent.0).expect("parent").0;
    let version_before = capped.slab.run(parent_run).version.load(Ordering::Relaxed);
    assert!(matches!(
        capped.apply_stored(w, &blocks_of(&chains[8]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = capped.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 1)
    );
    assert_eq!(
        capped.slab.run(parent_run).version.load(Ordering::Relaxed),
        version_before + 2
    );

    // Case B: table_can_grow == true, arena exhausted, only an 8-slot free table available.
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent_a = content(922, 0);
    let chains_a: Vec<[ContentHash; 2]> = (0..9).map(|i| [parent_a, content(923, i)]).collect();
    for chain in &chains_a[..7] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("parent A 6 live");
    }
    index.apply_removed(w, &[blocks_of(&chains_a[1])[1].seq_hash], &mut map);
    index
        .apply_stored(w, &blocks_of(&chains_a[7]), None, &mut map)
        .expect("parent A 6 live + 1 tombstone");
    let run_a = index.head_entry(parent_a.0).expect("parent A").0;
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        8
    );

    let parent_b = content(924, 0);
    let chains_b: Vec<[ContentHash; 2]> = (0..7).map(|i| [parent_b, content(925, i)]).collect();
    for chain in &chains_b {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("parent B 8-slot table");
    }
    for chain in &chains_b[1..] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    let spare_8 = free_table_for_class(&index, 8).expect("freed 8-slot table");
    end_the_arena_keeping_free_arrays(&index);
    index.arena.free_tables[table_class(8)].push(spare_8);

    let version_before = index.slab.run(run_a).version.load(Ordering::Relaxed);
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&chains_a[8]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 1)
    );
    assert_eq!(
        index.slab.run(run_a).version.load(Ordering::Relaxed),
        version_before + 2
    );
    for idx in [0, 2, 3, 4, 5, 6, 7] {
        assert_eq!(scores(&index, &chains_a[idx]), vec![(w, 2)]);
    }
    assert_eq!(scores(&index, &chains_a[8]), vec![(w, 1)]);
}

#[test]
fn compaction_at_end_of_arena_inserts_into_sixteen_slot_table_when_smaller_class_missing() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("w");
    let mut map = ChainBlockMap::default();
    let parent_a = content(930, 0);
    let chains_a: Vec<[ContentHash; 2]> = (0..16).map(|i| [parent_a, content(931, i)]).collect();
    for chain in &chains_a[..13] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("12 live children in 16-slot table");
    }
    let run_a = index.head_entry(parent_a.0).expect("parent A").0;
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        16
    );
    for chain in &chains_a[1..=8] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    for chain in &chains_a[13..15] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("bring claimed to 14 (6 live, 8 tombstones)");
    }
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (6, 8)
    );

    let parent_b = content(932, 0);
    let chains_b: Vec<[ContentHash; 2]> = (0..13).map(|i| [parent_b, content(933, i)]).collect();
    for chain in &chains_b {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("grow parent B to 16-slot table");
    }
    for chain in &chains_b[1..] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    let spare_16 = free_table_for_class(&index, 16).expect("freed 16-slot table");
    end_the_arena_keeping_free_arrays(&index);
    index.arena.free_tables[table_class(16)].push(spare_16);

    // 9th tombstone leaves 5 live, 9 dead: unlink_child's 8-slot shrink fails with empty 8-slot free list.
    index.apply_removed(w, &[blocks_of(&chains_a[9])[1].seq_hash], &mut map);
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (5, 9)
    );

    index
        .apply_stored(w, &blocks_of(&chains_a[15]), None, &mut map)
        .expect("compacting into freed 16-slot table inserts 6th live child on first call");
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (6, 0, 0)
    );
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        16
    );
    for idx in [0, 10, 11, 12, 13, 14, 15] {
        assert_eq!(scores(&index, &chains_a[idx]), vec![(w, 2)]);
    }
}

#[test]
fn concurrent_capped_compaction_succeeds_for_racing_writers_and_keeps_surviving_children_visible() {
    let mut index = ChainIndex::with_max_workers(8);
    index.lower_arena_cap(10);
    assert_eq!(index.arena.largest_table_slots(), 4);
    let anchor = index.intern_worker("anchor").expect("anchor");
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut anchor_map = ChainBlockMap::default();
    let parent = content(940, 0);
    let pinned: Vec<[ContentHash; 2]> = (0..5).map(|i| [parent, content(941, i)]).collect();
    for chain in &pinned[..4] {
        index
            .apply_stored(anchor, &blocks_of(chain), None, &mut anchor_map)
            .expect("seed 3 live children in 4-slot table");
    }
    index.apply_removed(
        anchor,
        &[blocks_of(&pinned[1])[1].seq_hash],
        &mut anchor_map,
    );
    index
        .apply_stored(anchor, &blocks_of(&pinned[4]), None, &mut anchor_map)
        .expect("fill 4th slot leaving 3 live and 1 tombstone");
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (3, 1)
    );

    let rounds = 40usize;
    let fresh_chains: Vec<[ContentHash; 2]> =
        (0..rounds).map(|r| [parent, content(942, r)]).collect();
    // Only the three children hanging off the compacted child table (excluding parent run pinned[0]).
    let surviving_children = [pinned[2], pinned[3], pinned[4]];
    let parent_run = index.head_entry(parent.0).expect("parent").0;
    let initial_table = index.slab.run(parent_run).children.load(Ordering::Acquire);
    for child in &surviving_children {
        assert!(
            index
                .arena
                .table_find(initial_table, index.child_key(1, child[1].0))
                .is_some(),
            "surviving_children must reside in the compacted child table"
        );
    }
    let gate = SyncGate::new(4);
    let writers_left = AtomicUsize::new(0);
    let child_reads = AtomicUsize::new(0);
    let index = Arc::new(index);
    let mut round_failures = Vec::new();

    let (errs0, errs1) = thread::scope(|scope| {
        let _main_abort = AbortOnPanic(&gate);
        let reader = {
            let index = Arc::clone(&index);
            let gate = &gate;
            let writers_left = &writers_left;
            let child_reads = &child_reads;
            scope.spawn(move || {
                let _abort = AbortOnPanic(gate);
                for _ in 0..rounds {
                    if !gate.wait() {
                        break;
                    }
                    let mut passes = 0usize;
                    while !gate.is_aborted()
                        && (passes == 0 || writers_left.load(Ordering::Acquire) > 0)
                    {
                        for (idx, query) in surviving_children.iter().enumerate() {
                            let found = index.find_matches(query, false);
                            assert_eq!(
                                found.scores.get(&anchor).copied(),
                                Some(2),
                                "surviving child {idx} disappeared during compaction"
                            );
                            child_reads.fetch_add(1, Ordering::Relaxed);
                        }
                        passes += 1;
                    }
                    if !gate.wait() || !gate.wait() || !gate.wait() {
                        break;
                    }
                }
            })
        };

        let spawn_writer = |wid: u32| {
            let index = Arc::clone(&index);
            let fresh_chains = &fresh_chains;
            let gate = &gate;
            let writers_left = &writers_left;
            scope.spawn(move || {
                let _abort = AbortOnPanic(gate);
                let mut map = ChainBlockMap::default();
                let mut refused = Vec::new();
                for chain in fresh_chains {
                    let blocks = blocks_of(chain);
                    if !gate.wait() {
                        break;
                    }
                    let stored = index.apply_stored(wid, &blocks, None, &mut map);
                    writers_left.fetch_sub(1, Ordering::Release);
                    if let Err(err) = stored {
                        refused.push(err);
                        gate.abort();
                    }
                    if !gate.wait() || !gate.wait() {
                        break;
                    }
                    index.apply_removed(wid, &[blocks[1].seq_hash], &mut map);
                    if !gate.wait() {
                        break;
                    }
                }
                refused
            })
        };

        let t0 = spawn_writer(w0);
        let t1 = spawn_writer(w1);

        for (r, chain) in fresh_chains.iter().enumerate() {
            let pre = (index.stats().child_entries, index.stats().child_tombstones);
            writers_left.store(2, Ordering::Release);
            if !gate.wait() || !gate.wait() {
                break;
            }
            let stats = index.stats();
            let got_scores = scores(&index, chain);
            if pre != (3, 1)
                || (
                    stats.child_entries,
                    stats.child_tombstones,
                    stats.cap_refusals,
                ) != (4, 0, 0)
                || got_scores != vec![(anchor, 1), (w0, 2), (w1, 2)]
            {
                round_failures.push((r, pre, stats, got_scores));
            }
            if !gate.wait() || !gate.wait() {
                break;
            }
            if r % 8 == 0 {
                thread::yield_now();
            }
        }

        let errs0 = t0.join().expect("writer 0");
        let errs1 = t1.join().expect("writer 1");
        reader.join().expect("reader");
        (errs0, errs1)
    });

    assert!(errs0.is_empty(), "writer 0 refused: {errs0:?}");
    assert!(errs1.is_empty(), "writer 1 refused: {errs1:?}");
    assert!(
        round_failures.is_empty(),
        "round failures: {round_failures:?}"
    );
    assert!(
        child_reads.load(Ordering::Acquire) >= rounds * surviving_children.len(),
        "reader must query all surviving children during every writer round"
    );
    let mut reference = ReferenceIndexer::new();
    for chain in &pinned[..4] {
        reference
            .apply_stored(anchor, &blocks_of(chain), None)
            .expect("ref seed");
    }
    reference.apply_removed(anchor, &[blocks_of(&pinned[1])[1].seq_hash]);
    reference
        .apply_stored(anchor, &blocks_of(&pinned[4]), None)
        .expect("ref refill");
    for wid in [w0, w1] {
        for chain in &fresh_chains {
            let blocks = blocks_of(chain);
            reference
                .apply_stored(wid, &blocks, None)
                .expect("ref store");
            reference.apply_removed(wid, &[blocks[1].seq_hash]);
        }
    }
    for query in pinned.iter().chain(fresh_chains.iter()) {
        let mut expected: Vec<(u32, u32)> = reference.find_matches(query).into_iter().collect();
        expected.sort_unstable();
        assert_eq!(scores(&index, query), expected);
    }
}
