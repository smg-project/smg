#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hash::BuildHasher,
    sync::{Mutex, MutexGuard, PoisonError},
};

use kv_index::{
    snapshot::TreeSnapshot, ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock,
    TokenTree, Tree,
};

const MATCHED_TENANTS_CAP: usize = 8;

const LARGE: usize = 1024;

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static LARGE_CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
    static RUNS_ALONE: Cell<bool> = const { Cell::new(false) };
}

struct Counting;

// SAFETY: every call is handed to the system allocator unchanged; the counters are plain
// thread-local cells with no destructor, so counting allocates nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        BYTES.with(|bytes| bytes.set(bytes.get() + layout.size() as u64));
        if layout.size() >= LARGE {
            LARGE_CALLS.with(|calls| calls.set(calls.get() + 1));
        }
        // SAFETY: the caller upholds the contract of `GlobalAlloc::alloc` for `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System.alloc` or `System.realloc` with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        BYTES.with(|bytes| bytes.set(bytes.get() + new_size as u64));
        if new_size >= LARGE {
            LARGE_CALLS.with(|calls| calls.set(calls.get() + 1));
        }
        // SAFETY: `ptr` came from `System.alloc` or `System.realloc` with this `layout`; the
        // caller upholds the contract of `GlobalAlloc::realloc` for `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Every test holds one from its first line on, so no two run at once. All trees intern tenants in
/// one process-wide map, and a thread that has to wait for one of its locks may allocate the lock
/// library's parking table: inside a count, that looks like an allocation of the code under test.
struct Alone(#[expect(dead_code, reason = "held until the test ends")] MutexGuard<'static, ()>);

fn alone() -> Alone {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    RUNS_ALONE.set(true);
    Alone(turn)
}

impl Drop for Alone {
    fn drop(&mut self) {
        RUNS_ALONE.set(false);
    }
}

fn counted(work: impl FnOnce()) -> (u64, u64) {
    assert!(RUNS_ALONE.get(), "a count in a test without `alone()`");
    let before = (CALLS.get(), LARGE_CALLS.get());
    work();
    (CALLS.get() - before.0, LARGE_CALLS.get() - before.1)
}

fn counted_bytes(work: impl FnOnce()) -> (u64, u64) {
    assert!(RUNS_ALONE.get(), "a count in a test without `alone()`");
    let before = (CALLS.get(), BYTES.get());
    work();
    (CALLS.get() - before.0, BYTES.get() - before.1)
}

fn mix(mut word: u64) -> u64 {
    word ^= word >> 33;
    word = word.wrapping_mul(0xff51_afd7_ed55_8ccd);
    word ^= word >> 33;
    word
}

fn blocks(stream: u64, from: usize, len: usize) -> Vec<StoredBlock> {
    (from..from + len)
        .map(|position| {
            let content = mix((stream << 32) + position as u64 + 1);
            StoredBlock {
                seq_hash: SequenceHash(mix(content)),
                content_hash: ContentHash(content),
            }
        })
        .collect()
}

fn fewest_calls(events: &[Vec<StoredBlock>], mut store: impl FnMut(&[StoredBlock])) -> Option<u64> {
    events.iter().map(|event| counted(|| store(event)).0).min()
}

#[test]
fn an_event_that_opens_a_chain_builds_no_list_of_its_hashes() {
    let _alone = alone();
    let fewest = [1, 16, 256].map(|len| {
        let index = ChainIndex::new();
        let worker = index.intern_worker("http://w1:8000").unwrap();
        let mut map = ChainBlockMap::new();
        let events: Vec<_> = (0..64).map(|stream| blocks(stream, 0, len)).collect();
        fewest_calls(&events, |event| {
            index.apply_stored(worker, event, None, &mut map).unwrap();
        })
        .unwrap()
    });
    assert!(
        fewest.iter().all(|&calls| calls <= 1),
        "events of 1, 16 and 256 blocks that open a chain asked the heap {fewest:?} times"
    );
}

#[test]
fn an_event_that_continues_a_shared_run_builds_no_list_of_its_hashes() {
    let _alone = alone();
    let fewest = [1, 16, 256].map(|len| {
        let index = ChainIndex::new();
        let worker = index.intern_worker("http://w1:8000").unwrap();
        let other = index.intern_worker("http://w2:8000").unwrap();
        let (mut map, mut other_map) = (ChainBlockMap::new(), ChainBlockMap::new());
        let trunks: Vec<_> = (0..64).map(|stream| blocks(stream, 0, 32)).collect();
        for trunk in &trunks {
            index.apply_stored(worker, trunk, None, &mut map).unwrap();
            index
                .apply_stored(other, trunk, None, &mut other_map)
                .unwrap();
        }
        trunks
            .iter()
            .zip(64u64..)
            .map(|(trunk, stream)| {
                let event = blocks(stream, 32, len);
                let parent = Some(trunk[31].seq_hash);
                counted(|| {
                    index
                        .apply_stored(worker, &event, parent, &mut map)
                        .unwrap();
                })
                .0
            })
            .min()
            .unwrap()
    });
    assert!(
        fewest.iter().all(|&calls| calls <= 1),
        "events of 1, 16 and 256 blocks that continue a shared run asked the heap {fewest:?} times"
    );
}

#[test]
fn a_leaf_grown_block_by_block_moves_with_no_copy_on_the_heap() {
    let _alone = alone();
    const EVENTS: usize = 4096;
    let index = ChainIndex::new();
    let worker = index.intern_worker("http://w1:8000").unwrap();
    let chain = blocks(0, 0, EVENTS + 1);
    let mut map = ChainBlockMap::new();
    index
        .apply_stored(worker, &chain[..1], None, &mut map)
        .unwrap();
    let (calls, large) = counted(|| {
        for at in 1..=EVENTS {
            let parent = Some(chain[at - 1].seq_hash);
            index
                .apply_stored(worker, &chain[at..=at], parent, &mut map)
                .unwrap();
        }
    });
    assert!(
        calls < 2 * EVENTS as u64 && large < 16,
        "{EVENTS} appends of one block asked the heap {calls} times, {large} of them for {LARGE} bytes or more"
    );
}

#[test]
fn a_new_index_lays_out_no_slot_for_every_chunk_it_may_make() {
    let _alone = alone();
    let (_, made) = counted_bytes(|| drop(ChainIndex::new()));
    assert!(
        made < 2 << 20,
        "a new index asked the heap for {made} bytes"
    );
}

/// `find_matches` allocates its score map once across dense, multi-word, early-exit, partial,
/// and run-boundary-drop lookups while `score_into` and pre-sized `deepest_into` allocate nothing.
#[test]
fn a_lookup_sizes_its_score_map_once() {
    let _alone = alone();
    const EVERY: [u64; 16] = [u64::MAX; 16];
    let chain = blocks(0, 0, 88);
    let request: Vec<ContentHash> = chain.iter().map(|block| block.content_hash).collect();

    for holders in [1usize, 2, 3, 4, 20, 64, 512] {
        let index = ChainIndex::with_max_workers(1024);
        for w in 0..holders {
            let worker = index.intern_worker(&format!("http://w{w}:8000")).unwrap();
            index
                .apply_stored(worker, &chain, None, &mut ChainBlockMap::new())
                .unwrap();
        }
        let mut kept = Vec::with_capacity(holders);
        let warm = index.find_matches(&request, false);
        assert_eq!(warm.scores.len(), holders);
        assert!(warm.scores.values().all(|&score| score == 88));
        let map_calls = counted(|| drop(index.find_matches(&request, false))).0;
        let early_calls = counted(|| drop(index.find_matches(&request, true))).0;
        let report_calls = counted(|| {
            index.score_into(&request, |content| content.0, false, |_, _| {});
        })
        .0;
        let deepest_calls = counted(|| {
            index.deepest_into(
                &request,
                |content| content.0,
                &EVERY,
                holders,
                |under| under - 1,
                &mut kept,
            );
        })
        .0;
        assert_eq!(
            (map_calls, early_calls, report_calls, deepest_calls),
            (1, 1, 0, 0),
            "{holders} holders asked the heap (find_matches, early_exit, score_into, deepest_into)"
        );
    }

    let split_words = ChainIndex::with_max_workers(1024);
    let mut ids = Vec::with_capacity(74);
    for w in 0..74 {
        ids.push(
            split_words
                .intern_worker(&format!("http://w{w}:8000"))
                .unwrap(),
        );
    }
    for w in (0..10).chain(64..74) {
        split_words
            .apply_stored(ids[w], &chain, None, &mut ChainBlockMap::new())
            .unwrap();
    }
    let split_res = split_words.find_matches(&request, false);
    assert_eq!(split_res.scores.len(), 20);
    for w in (0..10).chain(64..74) {
        assert_eq!(split_res.scores.get(&ids[w]), Some(&88));
    }
    assert_eq!(
        counted(|| drop(split_words.find_matches(&request, false))).0,
        1
    );
    assert_eq!(counted(|| drop(split_words.find_matches(&[], false))).0, 0);
    assert_eq!(
        counted(|| drop(split_words.find_matches(&[ContentHash(0xBAD)], false))).0,
        0
    );

    let lone_then_dense = ChainIndex::with_max_workers(1024);
    let mut sparse_ids = Vec::with_capacity(193);
    for w in 0..193 {
        sparse_ids.push(
            lone_then_dense
                .intern_worker(&format!("http://s{w}:8000"))
                .unwrap(),
        );
    }
    for w in std::iter::once(0).chain(64..74) {
        lone_then_dense
            .apply_stored(sparse_ids[w], &chain, None, &mut ChainBlockMap::new())
            .unwrap();
    }
    let sparse_res = lone_then_dense.find_matches(&request, false);
    assert_eq!(sparse_res.scores.len(), 11);
    for w in std::iter::once(0).chain(64..74) {
        assert_eq!(sparse_res.scores.get(&sparse_ids[w]), Some(&88));
    }
    assert_eq!(
        counted(|| drop(lone_then_dense.find_matches(&request, false))).0,
        1
    );
    assert_eq!(
        counted(|| drop(lone_then_dense.find_matches(&request, true))).0,
        1
    );

    let one_per_word_chain = blocks(1, 0, 16);
    let one_per_word_req: Vec<ContentHash> = one_per_word_chain
        .iter()
        .map(|block| block.content_hash)
        .collect();
    for w in [0usize, 64, 128, 192] {
        lone_then_dense
            .apply_stored(
                sparse_ids[w],
                &one_per_word_chain,
                None,
                &mut ChainBlockMap::new(),
            )
            .unwrap();
    }
    assert_eq!(
        lone_then_dense
            .find_matches(&one_per_word_req, false)
            .scores
            .len(),
        4
    );
    assert_eq!(
        counted(|| drop(lone_then_dense.find_matches(&one_per_word_req, false))).0,
        1
    );

    let forked = ChainIndex::with_max_workers(1024);
    let mut shallow_ids = Vec::with_capacity(20);
    for w in 0..20 {
        let worker = forked.intern_worker(&format!("http://p{w}:8000")).unwrap();
        forked
            .apply_stored(worker, &chain[..8], None, &mut ChainBlockMap::new())
            .unwrap();
        shallow_ids.push(worker);
    }
    let mut deep_ids = Vec::with_capacity(20);
    for w in 0..20 {
        let worker = forked.intern_worker(&format!("http://d{w}:8000")).unwrap();
        forked
            .apply_stored(worker, &chain[..16], None, &mut ChainBlockMap::new())
            .unwrap();
        deep_ids.push(worker);
    }
    let forked_res = forked.find_matches(&request[..16], false);
    assert_eq!(forked_res.scores.len(), 40);
    for worker in &shallow_ids {
        assert_eq!(forked_res.scores.get(worker), Some(&8));
    }
    for worker in &deep_ids {
        assert_eq!(forked_res.scores.get(worker), Some(&16));
    }
    assert_eq!(
        counted(|| drop(forked.find_matches(&request[..16], false))).0,
        1
    );

    let partials = ChainIndex::with_max_workers(1024);
    let full = partials.intern_worker("http://full:8000").unwrap();
    let mut full_map = ChainBlockMap::new();
    partials
        .apply_stored(full, &chain[..16], None, &mut full_map)
        .unwrap();
    let mut partial_ids = Vec::with_capacity(10);
    for w in 0..3 {
        let worker = partials
            .intern_worker(&format!("http://part{w}:8000"))
            .unwrap();
        partials
            .apply_stored(worker, &chain[..8], None, &mut ChainBlockMap::new())
            .unwrap();
        partial_ids.push(worker);
    }
    let partial_four = partials.find_matches(&request[..16], false);
    assert_eq!(partial_four.scores.len(), 4);
    assert_eq!(partial_four.scores.get(&full), Some(&16));
    for worker in &partial_ids {
        assert_eq!(partial_four.scores.get(worker), Some(&8));
    }
    assert_eq!(
        counted(|| drop(partials.find_matches(&request[..16], false))).0,
        1
    );
    assert_eq!(
        counted(|| drop(partials.find_matches(&request[..16], true))).0,
        1
    );

    let full_seq: Vec<SequenceHash> = chain[..16].iter().map(|b| b.seq_hash).collect();
    let w3 = partials.intern_worker("http://part3:8000").unwrap();
    partials
        .apply_stored(w3, &chain[..8], None, &mut ChainBlockMap::new())
        .unwrap();
    partial_ids.push(w3);
    partials.apply_removed(full, &full_seq, &mut full_map);
    let only_four = partials.find_matches(&request[..16], false);
    assert_eq!(only_four.scores.len(), 4);
    for worker in &partial_ids {
        assert_eq!(only_four.scores.get(worker), Some(&8));
    }
    assert_eq!(
        counted(|| drop(partials.find_matches(&request[..16], false))).0,
        1
    );

    for w in 4..10 {
        let worker = partials
            .intern_worker(&format!("http://part{w}:8000"))
            .unwrap();
        partials
            .apply_stored(worker, &chain[..8], None, &mut ChainBlockMap::new())
            .unwrap();
        partial_ids.push(worker);
    }
    let only_ten = partials.find_matches(&request[..16], false);
    assert_eq!(only_ten.scores.len(), 10);
    for worker in &partial_ids {
        assert_eq!(only_ten.scores.get(worker), Some(&8));
    }
    assert_eq!(
        counted(|| drop(partials.find_matches(&request[..16], false))).0,
        1
    );
    assert_eq!(
        counted(|| drop(partials.find_matches(&request[..16], true))).0,
        1
    );
}

#[test]
fn a_token_tree_fused_hit_allocates_no_map_shard_guards() {
    let _alone = alone();
    let tree = TokenTree::new();
    let shared: Vec<u32> = (0..64).collect();
    let mut leaf = shared.clone();
    leaf.extend(100..116);
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_tokens(&shared, &format!("http://tok-pin-{i}:8000"));
    }
    let owner = "http://tok-pin-0:8000";
    tree.insert_tokens(&leaf, owner);
    let _ = tree.match_and_insert_with(&leaf, |_| Some(owner));
    let _ = tree.match_and_insert_with(&shared, |_| Some(owner));

    let single = counted(|| {
        let res = tree.match_and_insert_with(&leaf, |_| Some(owner));
        assert_eq!(res.matched_tenants.len(), 1);
    })
    .0;
    let capped = counted(|| {
        let res = tree.match_and_insert_with(&shared, |_| Some(owner));
        assert_eq!(res.matched_tenants.len(), MATCHED_TENANTS_CAP);
    })
    .0;
    assert!(
        single <= 2 && capped <= 2,
        "token fused hit asked the heap ({single}, {capped}) times, expected <= 2"
    );

    let cached_root = tree.match_prefix_with_counts(&[]).tenant;
    tree.remove_tenant_all(&cached_root);
    let stale_root = counted(|| {
        let res = tree.match_prefix_with_counts(&[]);
        assert_ne!(res.tenant, cached_root);
    })
    .0;
    assert_eq!(
        stale_root, 0,
        "token stale cached root owner asked the heap {stale_root} times, expected 0"
    );
}

#[test]
fn a_token_tree_fused_hit_uses_inline_path_without_path_heap_alloc() {
    let _alone = alone();

    // 0-hop miss with no insert allocates nothing on the heap once `"empty"` is interned.
    let empty = TokenTree::new();
    let miss_prompt: Vec<u32> = (1..=32).collect();
    let _ = empty.match_and_insert_with(&miss_prompt, |_| None);
    let (miss_calls, miss_bytes) = counted_bytes(|| {
        let res = empty.match_and_insert_with(&miss_prompt, |_| None);
        assert_eq!(res.matched_token_count, 0);
    });
    assert_eq!(
        (miss_calls, miss_bytes),
        (0, 0),
        "0-hop miss allocated {miss_calls} times ({miss_bytes} bytes), expected 0"
    );

    // Build single-page chains covering the 2-hop inline cap and the 18-hop single-spill ceiling.
    let make_chain = |hops: usize, branch_base: u32| -> (TokenTree, Vec<u32>) {
        let tree = TokenTree::new();
        let mut prompt = Vec::with_capacity(hops * 16);
        for hop in 0..hops {
            let base = (hop as u32) * 16 + 1;
            prompt.extend(base..base + 16);
            if hop > 0 {
                let mut fork = prompt[..hop * 16].to_vec();
                let fbase = (branch_base + hop as u32) * 16 + 1;
                fork.extend(fbase..fbase + 16);
                tree.insert_tokens(&fork, "http://inline-0:8000");
            }
        }
        tree.insert_tokens(&prompt, "http://inline-0:8000");
        (tree, prompt)
    };

    let owner = "http://inline-0:8000";
    for hops in [1usize, 2] {
        let (tree, prompt) = make_chain(hops, 1000);
        let _ = tree.match_and_insert_with(&prompt, |_| Some(owner));
        let (calls, bytes) = counted_bytes(|| {
            let res = tree.match_and_insert_with(&prompt, |_| Some(owner));
            assert_eq!(res.matched_token_count, hops * 16);
            assert_eq!(res.matched_tenants.len(), 1);
        });
        assert!(
            calls <= 1 && bytes < 256,
            "{hops}-hop warm hit allocated {calls} times ({bytes} bytes), expected <= 1 call and < 256 B (no path Vec)"
        );
    }

    // 2-hop warm hit with > MATCHED_TENANTS_CAP owners also allocates only matched_tenants.
    let (multi_tree, multi_prompt) = make_chain(2, 2000);
    for i in 1..(MATCHED_TENANTS_CAP + 4) {
        multi_tree.insert_tokens(&multi_prompt, &format!("http://inline-{i}:8000"));
    }
    let _ = multi_tree.match_and_insert_with(&multi_prompt, |_| Some(owner));
    let (multi_calls, multi_bytes) = counted_bytes(|| {
        let res = multi_tree.match_and_insert_with(&multi_prompt, |_| Some(owner));
        assert_eq!(res.matched_token_count, 2 * 16);
        assert_eq!(res.matched_tenants.len(), MATCHED_TENANTS_CAP);
    });
    assert!(
        multi_calls <= 1 && multi_bytes < 256,
        "2-hop multi-owner warm hit allocated {multi_calls} times ({multi_bytes} bytes), expected <= 1 call and < 256 B"
    );

    // 17- and 18-hop warm hits stay within the 2 + 16 single-spill ceiling (<= 2 allocs total:
    // matched_tenants + one overflow Vec without reallocation).
    for (hops, branch_base) in [(17usize, 3000u32), (18, 4000)] {
        let (deep_tree, deep_prompt) = make_chain(hops, branch_base);
        let _ = deep_tree.match_and_insert_with(&deep_prompt, |_| Some(owner));
        let (deep_calls, _) = counted_bytes(|| {
            let deep = deep_tree.match_and_insert_with(&deep_prompt, |_| Some(owner));
            assert_eq!(deep.matched_token_count, hops * 16);
        });
        assert!(
            deep_calls <= 2,
            "{hops}-hop warm hit allocated {deep_calls} times, expected <= 2 (single overflow Vec + matched_tenants)"
        );
    }
}

#[test]
fn a_token_tree_multi_owner_internal_eviction_allocates_one_holder_buffer() {
    let _alone = alone();
    let owners = 128usize;
    let prefix: Vec<u32> = (0..16).collect();
    let child: Vec<u32> = (0..32).collect();
    let setup = |with_child: bool| {
        let tree = TokenTree::new();
        for i in 0..owners {
            tree.insert_tokens(&prefix, &format!("http://evict-pin-{i}:8000"));
        }
        if with_child {
            tree.insert_tokens(&child, "http://evict-pin-0:8000");
        }
        tree
    };

    let leaf_tree = setup(false);
    let leaf_target = leaf_tree.total_token_size() - 1;
    let (_, leaf_large) = counted(|| leaf_tree.evict_tenant_by_size(leaf_target));

    let internal_tree = setup(true);
    let internal_target = internal_tree.total_token_size() - 1;
    let (_, internal_large) = counted(|| internal_tree.evict_tenant_by_size(internal_target));
    assert_eq!(
        internal_large, leaf_large,
        "128-owner internal eviction made {internal_large} large allocs vs {leaf_large} for leaf"
    );

    let demote_tree = setup(false);
    for i in 1..owners {
        demote_tree.remove_tenant_all(&format!("http://evict-pin-{i}:8000").into());
    }
    let (demoted_calls, demoted_large) = counted(|| {
        let res = demote_tree.match_prefix_with_counts(&prefix);
        assert_eq!(res.matched_tenants.len(), 1);
        assert_eq!(res.matched_tenants[0].as_ref(), "http://evict-pin-0:8000");
    });
    assert!(
        demoted_calls <= 1 && demoted_large == 0,
        "demoted singleton node asked the heap ({demoted_calls} calls, {demoted_large} large)"
    );
}

#[test]
fn removing_many_unknown_hashes_stays_bounded_by_map() {
    let _alone = alone();
    const UNKNOWN: usize = 65_536;
    let index = ChainIndex::new();
    let worker = index.intern_worker("http://w1:8000").unwrap();
    let mut map = ChainBlockMap::new();
    let unknown: Vec<SequenceHash> = (0..UNKNOWN as u64)
        .map(|i| SequenceHash(mix((1u64 << 48) + i + 1)))
        .collect();

    let (calls, bytes) = counted_bytes(|| index.apply_removed(worker, &unknown, &mut map));
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "removing {UNKNOWN} unknown hashes from an empty map allocated {calls} times ({bytes} bytes)"
    );

    let small = blocks(100, 0, 4);
    index.apply_stored(worker, &small, None, &mut map).unwrap();
    let (calls, bytes) = counted_bytes(|| index.apply_removed(worker, &unknown, &mut map));
    assert!(
        bytes <= 4 * 8,
        "removing {UNKNOWN} unknown hashes from a 4-block map allocated {bytes} bytes ({calls} calls)"
    );
    assert_eq!(map.len(), 4);

    let large = blocks(101, 0, 2_048);
    index.apply_stored(worker, &large, None, &mut map).unwrap();
    let (calls, bytes) = counted_bytes(|| index.apply_removed(worker, &unknown, &mut map));
    assert!(
        calls <= 1 && bytes <= 2_052 * 8,
        "removing {UNKNOWN} unknown hashes from a 2052-block map allocated {bytes} bytes ({calls} calls)"
    );
    let (small_calls, small_bytes) =
        counted_bytes(|| index.apply_removed(worker, &unknown[..4], &mut map));
    assert!(
        small_calls <= 1 && small_bytes <= 4 * 8,
        "removing 4 unknown hashes from a 2052-block map allocated {small_bytes} bytes ({small_calls} calls)"
    );
    assert_eq!(map.len(), 2_052);
}

#[test]
fn removing_few_held_blocks_in_a_large_batch_stays_bounded() {
    let _alone = alone();
    const TOTAL: usize = 65_536;
    let index = ChainIndex::new();
    let worker = index.intern_worker("http://w1:8000").unwrap();
    let mut map = ChainBlockMap::new();
    let held = blocks(200, 0, 4);
    index.apply_stored(worker, &held, None, &mut map).unwrap();

    let mut batch: Vec<SequenceHash> = (0..TOTAL as u64)
        .map(|i| SequenceHash(mix((2u64 << 48) + i + 1)))
        .collect();
    batch[100] = held[1].seq_hash;
    batch[TOTAL - 1] = held[3].seq_hash;

    let (calls, bytes) = counted_bytes(|| index.apply_removed(worker, &batch, &mut map));
    assert!(
        bytes < 1024,
        "removing 2 held blocks in a {TOTAL}-hash batch allocated {bytes} bytes ({calls} calls)"
    );
    assert_eq!(map.len(), 2);
    assert_eq!(index.worker_block_count(worker), 2);
    assert!(index.is_held(&map, held[0].seq_hash));
    assert!(!index.is_held(&map, held[1].seq_hash));
    assert!(index.is_held(&map, held[2].seq_hash));
    assert!(!index.is_held(&map, held[3].seq_hash));
}

#[test]
fn a_string_tree_fused_hit_allocates_no_map_shard_guards() {
    let _alone = alone();
    let tree = Tree::new();
    let shared = "system prompt shared across tenants ";
    let leaf = format!("{shared}unique turn suffix");
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_text(shared, &format!("http://str-pin-{i}:8000"));
    }
    let owner = "http://str-pin-0:8000";
    tree.insert_text(&leaf, owner);
    let _ = tree.match_and_insert_with(&leaf, |_| Some(owner));
    let _ = tree.match_and_insert_with(shared, |_| Some(owner));

    let single = counted(|| {
        let res = tree.match_and_insert_with(&leaf, |_| Some(owner));
        assert_eq!(res.matched_tenants.len(), 1);
    })
    .0;
    let capped = counted(|| {
        let res = tree.match_and_insert_with(shared, |_| Some(owner));
        assert_eq!(res.matched_tenants.len(), MATCHED_TENANTS_CAP);
    })
    .0;
    assert!(
        single <= 1 && capped <= 1,
        "string fused hit asked the heap ({single}, {capped}) times, expected <= 1"
    );

    let cached = tree.match_prefix_with_counts(shared).tenant;
    tree.remove_tenant_all(&cached);
    let stale_hit = counted(|| {
        let res = tree.match_prefix_with_counts(shared);
        assert_ne!(res.tenant, cached);
        assert_eq!(res.matched_tenants.len(), MATCHED_TENANTS_CAP);
    })
    .0;
    let cached_root = tree.match_prefix_with_counts("").tenant;
    tree.remove_tenant_all(&cached_root);
    let stale_root = counted(|| {
        let res = tree.match_prefix_with_counts("");
        assert_ne!(res.tenant, cached_root);
    })
    .0;
    assert!(
        stale_hit <= 1 && stale_root == 0,
        "string stale cached owner asked the heap ({stale_hit}, {stale_root}) times, expected (<= 1, 0)"
    );
}

#[test]
fn a_string_tree_fused_hit_uses_inline_path_without_path_heap_alloc() {
    let _alone = alone();
    let owner = "http://str-inline-pin-0:8000";

    let empty = Tree::new();
    let _ = empty.match_and_insert_with("unseen prompt", |_| None);
    let (miss_calls, miss_bytes) = counted_bytes(|| {
        let res = empty.match_and_insert_with("unseen prompt", |_| None);
        assert_eq!(res.matched_char_count, 0);
    });
    assert_eq!(
        (miss_calls, miss_bytes),
        (0, 0),
        "0-hop miss allocated {miss_calls} times ({miss_bytes} B), expected 0"
    );

    let make_chain = |hops: usize, tag: &str| -> (Tree, String) {
        let tree = Tree::new();
        let mut prompt = String::new();
        for h in 0..hops {
            let branch = format!("{prompt}{tag}{h:02}");
            prompt.push_str(&format!("p{h:02}_"));
            tree.insert_text(&prompt, owner);
            tree.insert_text(&branch, owner);
        }
        (tree, prompt)
    };

    for hops in [1usize, 2, 4, 8] {
        let (tree, prompt) = make_chain(hops, "b");
        let _ = tree.match_and_insert_with(&prompt, |_| Some(owner));
        let (calls, bytes) = counted_bytes(|| {
            let res = tree.match_and_insert_with(&prompt, |_| Some(owner));
            assert_eq!(res.matched_char_count, prompt.len());
        });
        assert!(
            calls <= 1 && bytes < 256,
            "{hops}-hop warm hit allocated {calls} times ({bytes} B), expected <= 1 call and < 256 B"
        );
    }

    for (hops, tag) in [(9usize, "s"), (24, "d")] {
        let (deep_tree, deep_prompt) = make_chain(hops, tag);
        let _ = deep_tree.match_and_insert_with(&deep_prompt, |_| Some(owner));
        let (deep_calls, _) = counted_bytes(|| {
            let res = deep_tree.match_and_insert_with(&deep_prompt, |_| Some(owner));
            assert_eq!(res.matched_char_count, deep_prompt.len());
        });
        assert!(
            deep_calls <= 2,
            "{hops}-hop warm hit allocated {deep_calls} times, expected <= 2 (matched_tenants + single spill Vec)"
        );
    }
}

#[test]
fn a_string_tree_multi_owner_split_allocates_only_the_cloned_tenant_map() {
    let _alone = alone();
    let setup = |owners: usize, prefix: &str| {
        let tree = Tree::new();
        let edge = format!("{prefix}-shared-edge-tail-a");
        for i in 0..owners {
            tree.insert_text(&edge, &format!("http://split-pin-{i}:8000"));
        }
        tree
    };

    let single_tree = setup(1, "s");
    let split_s = "s-shared-edge-tail-b";
    let (single_calls, single_large) =
        counted(|| single_tree.insert_text(split_s, "http://split-pin-0:8000"));

    let owners = 64usize;
    let multi_tree = setup(owners, "m");
    let before_owner = multi_tree.get_used_size_per_tenant()["http://split-pin-1:8000"];
    let split_m = "m-shared-edge-tail-b";
    let (multi_calls, multi_large) =
        counted(|| multi_tree.insert_text(split_m, "http://split-pin-0:8000"));

    assert_eq!(
        multi_calls,
        single_calls + 1,
        "64-owner split asked the heap {multi_calls} times vs {single_calls} for 1 owner (expected +1 for cloned map only)"
    );
    assert_eq!(
        multi_large,
        single_large + 1,
        "64-owner split made {multi_large} large allocs vs {single_large} for 1 owner (expected +1 for cloned map only)"
    );
    let after_multi = multi_tree.get_used_size_per_tenant();
    assert_eq!(after_multi.len(), owners);
    assert!(after_multi["http://split-pin-1:8000"] > before_owner);

    let merge_local = setup(owners, "g");
    let before_merge_owner = merge_local.get_used_size_per_tenant()["http://split-pin-1:8000"];
    let merge_remote = Tree::new();
    merge_remote.insert_text("g-shared-edge-tail-b", "http://split-pin-0:8000");
    let (_, merge_large) = counted(|| merge_local.merge_tree(&merge_remote));
    assert_eq!(
        merge_large, 1,
        "64-owner merge split made {merge_large} large allocs, expected 1 for cloned map only"
    );
    let after_merge = merge_local.get_used_size_per_tenant();
    assert_eq!(after_merge.len(), owners);
    assert!(after_merge["http://split-pin-1:8000"] > before_merge_owner);
}

#[test]
fn a_repair_snapshot_allocates_one_holder_buffer_per_multi_owner_node() {
    let _alone = alone();
    let owners = 1_024usize;
    let prefix: Vec<u32> = (0..16).collect();
    let hash = kv_index::hash_token_path(&prefix);
    let tree = TokenTree::new();
    for i in 0..owners {
        tree.insert_tokens_with_hash(&prefix, &format!("http://repair-pin-{i}:8000"), hash);
    }

    let (_, ebh_large) = counted(|| {
        let entry = tree.entry_by_hash(hash).expect("hashed entry");
        assert_eq!(entry.1.len(), owners);
    });
    assert_eq!(
        ebh_large, 1,
        "1,024-owner entry_by_hash made {ebh_large} large allocs, expected 1 holder buffer"
    );

    let (_, iter_large) = counted(|| {
        let entries: Vec<_> = tree.iter_entries().collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].1.len(), owners);
    });
    assert_eq!(
        iter_large, 2,
        "1,024-owner iter_entries (root + leaf) made {iter_large} large allocs, expected 2 (1/node)"
    );

    let stree = Tree::new();
    for i in 0..owners {
        stree.insert_text(
            "shared-repair-prefix",
            &format!("http://repair-pin-{i}:8000"),
        );
    }
    let (_, str_iter_large) = counted(|| {
        let entries: Vec<_> = stree.iter_entries().collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].1.len(), owners);
    });
    assert_eq!(
        str_iter_large, 2,
        "1,024-owner StringTree iter_entries made {str_iter_large} large allocs, expected 2 (1/node)"
    );
}

#[test]
fn a_sparse_node_tenants_table_shrinks_without_threshold_thrashing() {
    let _alone = alone();
    let spread: Vec<String> = (0..64)
        .map(|i| format!("http://hyst-pin-{i}:8000"))
        .collect();
    // Hashes that agree in the low 7 bits probe one run of slots in every table up to 128 buckets,
    // so a removal inside the run leaves a tombstone.
    let clustered: Vec<String> = (0..)
        .map(|i| format!("http://hyst-cluster-{i}:8000"))
        .filter(|name| rustc_hash::FxBuildHasher.hash_one(name) & 0x7f == 0)
        .take(64)
        .collect();
    for names in [spread, clustered] {
        assert_table_resizes_once_per_swing(&names);
    }
}

fn assert_table_resizes_once_per_swing(names: &[String]) {
    let prefix: Vec<u32> = (1000..1016).collect();
    let keep: Vec<u32> = (2000..2016).collect();
    let tids: Vec<std::sync::Arc<str>> = names
        .iter()
        .map(|name| std::sync::Arc::from(name.as_str()))
        .collect();
    let warm = TokenTree::new();
    for name in names {
        warm.insert_tokens(&keep, name);
    }
    drop(warm);

    let measure_band = |init_peak: usize, low: usize, high: usize| -> (u64, u64, u64, u64) {
        let tree = TokenTree::new();
        for name in names {
            tree.insert_tokens(&keep, name);
        }
        for name in &names[..init_peak] {
            tree.insert_tokens(&prefix, name);
            tree.insert_tokens(&keep, name);
        }
        for tid in &tids[low..init_peak] {
            tree.evict_tenant(tid, 16);
        }

        let (base_ins, base_ins_large) = counted(|| {
            tree.insert_tokens(&prefix, &names[low]);
            tree.insert_tokens(&keep, &names[low]);
        });
        let (base_evict, base_evict_large) = counted(|| tree.evict_tenant(&tids[low], 16));
        assert_eq!(
            (base_ins, base_ins_large, base_evict_large),
            (0, 0, 0),
            "single {low}<->{} step made unexpected allocs",
            low + 1
        );

        let (boundary_calls, boundary_large) = counted(|| {
            for _ in 0..32 {
                tree.insert_tokens(&prefix, &names[low]);
                tree.insert_tokens(&keep, &names[low]);
                tree.evict_tenant(&tids[low], 16);
            }
        });
        assert_eq!(
            (boundary_calls, boundary_large),
            (32 * base_evict, 0),
            "alternating {low}<->{} at shrink threshold made extra table allocs",
            low + 1
        );

        let (grow_calls, grow_large) = counted(|| {
            for name in &names[low..high] {
                tree.insert_tokens(&prefix, name);
                tree.insert_tokens(&keep, name);
            }
        });
        let (evict_calls, evict_large) = counted(|| {
            for tid in &tids[low..high] {
                tree.evict_tenant(tid, 16);
            }
        });
        let steps = (high - low) as u64;
        let steady = steps * base_evict;
        assert!(evict_calls >= steady, "evictions fell below steady state");
        (grow_calls, evict_calls - steady, grow_large, evict_large)
    };

    // The smallest shrink band (6 -> 15 -> 6, cap 14 <-> 28, 18 steps) is the worst oscillation:
    // the smallest table pays a grow and a shrink (2 allocs, both < 1 KiB) in the fewest steps
    // (0.1111/step); 13 -> 29 -> 13 (32 steps) and 27 -> 57 -> 27 (60 steps) spread 2 over more.
    assert_eq!(
        measure_band(16, 6, 15),
        (1, 1, 0, 0),
        "6->15->6 swing must make exactly 1 grow (<1 KiB) + 1 shrink (<1 KiB) table alloc"
    );
    assert_eq!(
        measure_band(30, 13, 29),
        (1, 1, 1, 0),
        "13->29->13 swing must make exactly 1 grow (>=1 KiB) + 1 shrink (<1 KiB) table alloc"
    );
    assert_eq!(
        measure_band(58, 27, 57),
        (1, 1, 1, 1),
        "27->57->27 swing must make exactly 1 grow (>=1 KiB) + 1 shrink (>=1 KiB) table alloc"
    );
}

#[test]
fn snapshot_from_bytes_rejects_inflated_length_prefixes_without_allocating() {
    let _alone = alone();

    let huge_nodes = u64::MAX.to_le_bytes();
    let mut huge_tenants = Vec::new();
    huge_tenants.extend_from_slice(&1u64.to_le_bytes());
    huge_tenants.extend_from_slice(&0u64.to_le_bytes());
    huge_tenants.extend_from_slice(&u64::MAX.to_le_bytes());
    huge_tenants.extend_from_slice(&0u32.to_le_bytes());

    let mut missing_child_count = Vec::new();
    missing_child_count.extend_from_slice(&1u64.to_le_bytes());
    missing_child_count.extend_from_slice(&4u64.to_le_bytes());
    missing_child_count.extend_from_slice(b"abcd");
    missing_child_count.extend_from_slice(&0u64.to_le_bytes());

    let mut missing_epoch = Vec::new();
    missing_epoch.extend_from_slice(&1u64.to_le_bytes());
    missing_epoch.extend_from_slice(&0u64.to_le_bytes());
    missing_epoch.extend_from_slice(&1u64.to_le_bytes());
    missing_epoch.extend_from_slice(&8u64.to_le_bytes());
    missing_epoch.extend_from_slice(b"worker-1");

    let mut valid_first_bad_second = Vec::new();
    valid_first_bad_second.extend_from_slice(&2u64.to_le_bytes());
    // Node 1: valid 256-byte edge (> 128-byte budget), 0 tenants, child_count = 0.
    valid_first_bad_second.extend_from_slice(&256u64.to_le_bytes());
    valid_first_bad_second.extend_from_slice(&[b'a'; 256]);
    valid_first_bad_second.extend_from_slice(&0u64.to_le_bytes());
    valid_first_bad_second.extend_from_slice(&0u32.to_le_bytes());
    // Node 2: empty edge, inflated tenant count.
    valid_first_bad_second.extend_from_slice(&0u64.to_le_bytes());
    valid_first_bad_second.extend_from_slice(&u64::MAX.to_le_bytes());
    valid_first_bad_second.extend_from_slice(&0u32.to_le_bytes());

    for (label, bytes) in [
        ("huge_nodes", huge_nodes.as_slice()),
        ("huge_tenants", huge_tenants.as_slice()),
        ("missing_child_count", missing_child_count.as_slice()),
        ("missing_epoch", missing_epoch.as_slice()),
        (
            "valid_first_node_then_bad_second_node",
            valid_first_bad_second.as_slice(),
        ),
    ] {
        let (calls, allocated) = counted_bytes(|| {
            assert!(TreeSnapshot::from_bytes(bytes).is_err());
        });
        assert!(
            allocated <= 128,
            "{label} allocated {allocated} bytes ({calls} calls) before rejecting"
        );
    }
}

#[test]
fn unsorted_small_media_spans_sort_on_the_stack_without_extra_allocation() {
    use kv_index::salt::{fold_multimodal_key, request_content_hashes_with_media, MediaSpan};

    let _alone = alone();
    let ids: Vec<String> = (0..17).map(|i| format!("img-{i:02}-digest")).collect();
    let short_tokens = [1u32, 2, 3];
    let full_tokens: Vec<u32> = (0..64).collect();

    for len in [0, 64, 223, 224, 512] {
        let id: String = "x".repeat(len);
        let (calls, _) = counted(|| {
            let _ = std::hint::black_box(fold_multimodal_key(1337, &id, -4));
        });
        assert_eq!(calls, 0, "fold_multimodal_key len={len} must not allocate");
    }

    for count in [2usize, 8, 15, 16] {
        let unsorted: Vec<MediaSpan<'_>> = (0..count)
            .rev()
            .map(|i| MediaSpan {
                identifier: &ids[i],
                offset: i * 4,
                length: 3,
            })
            .collect();
        let (zero_block_calls, _) = counted(|| {
            let out = request_content_hashes_with_media(&short_tokens, 8, 1337, &unsorted);
            assert!(out.is_empty());
        });
        assert_eq!(
            zero_block_calls, 0,
            "unsorted {count} spans with no full block must make 0 heap allocs"
        );
        let (full_block_calls, _) = counted(|| {
            let out = request_content_hashes_with_media(&full_tokens, 8, 1337, &unsorted);
            assert_eq!(out.len(), 8);
        });
        assert_eq!(
            full_block_calls, 1,
            "unsorted {count} spans must allocate only the returned Vec<ContentHash>"
        );
    }

    let spill: Vec<MediaSpan<'_>> = (0..17)
        .rev()
        .map(|i| MediaSpan {
            identifier: &ids[i],
            offset: i * 3,
            length: 2,
        })
        .collect();
    let sorted_spill: Vec<MediaSpan<'_>> = spill.iter().copied().rev().collect();
    assert_eq!(
        request_content_hashes_with_media(&full_tokens, 8, 1337, &spill),
        request_content_hashes_with_media(&full_tokens, 8, 1337, &sorted_spill)
    );
}
