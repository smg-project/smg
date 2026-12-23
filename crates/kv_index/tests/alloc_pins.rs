#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::HashMap,
};

use kv_index::{
    ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock, TokenTree, Tree,
};

const LARGE: usize = 1024;

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static LARGE_CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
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

fn counted(work: impl FnOnce()) -> (u64, u64) {
    let before = (CALLS.get(), LARGE_CALLS.get());
    work();
    (CALLS.get() - before.0, LARGE_CALLS.get() - before.1)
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
    let before = BYTES.get();
    let index = ChainIndex::new();
    let made = BYTES.get() - before;
    drop(index);
    assert!(
        made < 2 << 20,
        "a new index asked the heap for {made} bytes"
    );
}

/// `find_matches` allocates its score map once across dense, multi-word, early-exit, partial,
/// and run-boundary-drop lookups while `score_into` and pre-sized `deepest_into` allocate nothing.
#[test]
fn a_lookup_sizes_its_score_map_once() {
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
fn a_fused_walk_of_a_warm_token_tree_allocates_no_path_list() {
    const TENANTS: usize = 8;
    const DEEP_LEVELS: usize = 16;
    let tree = TokenTree::new();
    let page_size = tree.page_size();
    let empty_page = vec![7u32; page_size];
    let _ = tree.match_and_insert_with(&empty_page, |_| None);
    let empty_calls = counted(|| {
        let _ = tree.match_and_insert_with(&empty_page, |_| None);
    })
    .0;
    assert_eq!(
        empty_calls, 0,
        "empty token tree fused walk asked the heap {empty_calls} times"
    );

    let tenants: Vec<String> = (0..TENANTS)
        .map(|i| format!("http://alloc-pin-token-{i:03}:8000"))
        .collect();
    let shared: Vec<u32> = (0..512u32).map(|i| mix(u64::from(i)) as u32).collect();
    let prompts: Vec<Vec<u32>> = (0..TENANTS)
        .map(|t| {
            let mut tokens = shared.clone();
            tokens.extend((0..64u32).map(|i| mix(((t as u64 + 1) << 20) | u64::from(i)) as u32));
            tokens
        })
        .collect();
    for (prompt, tenant) in prompts.iter().zip(&tenants) {
        tree.insert_tokens(prompt, tenant);
    }
    for prompt in &prompts {
        let res = tree.match_prefix_with_counts(prompt);
        assert!(res.matched_token_count >= shared.len());
    }
    let names: HashMap<&str, &str> = tenants.iter().map(|t| (t.as_str(), t.as_str())).collect();
    let next_names: HashMap<&str, &str> = tenants
        .iter()
        .zip(tenants.iter().cycle().skip(1))
        .map(|(t, next)| (t.as_str(), next.as_str()))
        .collect();

    for (idx, prompt) in prompts.iter().enumerate() {
        let calls = counted(|| {
            let res = tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
            assert!(res.matched_token_count >= shared.len());
        })
        .0;
        assert!(
            calls <= 3,
            "warm token tree same-owner walk {idx} asked the heap {calls} times (expected <= 3)"
        );
    }
    let mut min_other = u64::MAX;
    for (idx, prompt) in prompts.iter().enumerate() {
        let calls = counted(|| {
            let res =
                tree.match_and_insert_with(prompt, |r| next_names.get(r.tenant.as_ref()).copied());
            assert!(res.matched_token_count >= shared.len());
        })
        .0;
        assert!(
            calls <= 4,
            "warm token tree other-owner walk {idx} asked the heap {calls} times (expected <= 4)"
        );
        min_other = min_other.min(calls);
    }
    assert!(
        min_other <= 3,
        "warm token tree other-owner walks all asked the heap > 3 times (min {min_other})"
    );

    let deep_tree = TokenTree::new();
    let owner = tenants[0].as_str();
    let mut chain = Vec::with_capacity(DEEP_LEVELS * 64);
    for level in 0..DEEP_LEVELS {
        let base = 100_000 + (level as u32) * 1_000;
        chain.extend(base..base + 64);
        let mut fork = chain.clone();
        let fork_base = 1_000_000 + (level as u32) * 1_000;
        fork.extend(fork_base..fork_base + 64);
        deep_tree.insert_tokens(&fork, owner);
    }
    deep_tree.insert_tokens(&chain, owner);
    let _ = deep_tree.match_prefix_with_counts(&chain);
    let deep_calls = counted(|| {
        let res = deep_tree.match_and_insert_with(&chain, |_| Some(owner));
        assert_eq!(res.matched_token_count, chain.len());
    })
    .0;
    assert!(
        deep_calls <= 3,
        "16-level warm token tree walk asked the heap {deep_calls} times (expected <= 3)"
    );
}

#[test]
fn a_fused_walk_of_a_warm_string_tree_allocates_no_path_lists() {
    const TENANTS: usize = 8;
    const DEEP_LEVELS: usize = 16;
    let tree = Tree::new();
    let tenants: Vec<String> = (0..TENANTS)
        .map(|i| format!("http://alloc-pin-string-{i:03}:8000"))
        .collect();
    let shared = "system prompt ".repeat(128);
    let prompts: Vec<String> = (0..TENANTS)
        .map(|t| format!("{shared}turn-{t}-{}", "x".repeat(64)))
        .collect();
    for (prompt, tenant) in prompts.iter().zip(&tenants) {
        tree.insert_text(prompt, tenant);
    }
    for prompt in &prompts {
        let res = tree.match_prefix_with_counts(prompt);
        assert!(res.matched_char_count >= shared.len());
    }
    let names: HashMap<&str, &str> = tenants.iter().map(|t| (t.as_str(), t.as_str())).collect();
    let next_names: HashMap<&str, &str> = tenants
        .iter()
        .zip(tenants.iter().cycle().skip(1))
        .map(|(t, next)| (t.as_str(), next.as_str()))
        .collect();

    for (idx, prompt) in prompts.iter().enumerate() {
        let calls = counted(|| {
            let res = tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
            assert!(res.matched_char_count >= shared.len());
        })
        .0;
        assert!(
            calls <= 3,
            "warm string tree same-owner walk {idx} asked the heap {calls} times (expected <= 3)"
        );
    }
    let mut min_other = u64::MAX;
    for (idx, prompt) in prompts.iter().enumerate() {
        let calls = counted(|| {
            let res =
                tree.match_and_insert_with(prompt, |r| next_names.get(r.tenant.as_ref()).copied());
            assert!(res.matched_char_count >= shared.len());
        })
        .0;
        assert!(
            calls <= 4,
            "warm string tree other-owner walk {idx} asked the heap {calls} times (expected <= 4)"
        );
        min_other = min_other.min(calls);
    }
    assert!(
        min_other <= 3,
        "warm string tree other-owner walks all asked the heap > 3 times (min {min_other})"
    );

    let deep_tree = Tree::new();
    let owner = tenants[0].as_str();
    let mut chain = String::with_capacity(DEEP_LEVELS * 64);
    for level in 0..DEEP_LEVELS {
        let seg = if level % 2 == 0 { "a" } else { "b" }.repeat(64);
        chain.push_str(&seg);
        let fork = format!("{chain}z");
        deep_tree.insert_text(&fork, owner);
    }
    deep_tree.insert_text(&chain, owner);
    let _ = deep_tree.match_prefix_with_counts(&chain);
    let deep_calls = counted(|| {
        let res = deep_tree.match_and_insert_with(&chain, |_| Some(owner));
        assert_eq!(res.matched_char_count, chain.len());
    })
    .0;
    assert!(
        deep_calls <= 3,
        "16-level warm string tree walk asked the heap {deep_calls} times (expected <= 3)"
    );
}
