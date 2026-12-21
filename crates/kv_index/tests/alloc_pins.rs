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

#[test]
fn a_fused_walk_of_a_warm_token_tree_allocates_no_path_list() {
    const TENANTS: usize = 8;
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
    let names: HashMap<&str, &str> = tenants.iter().map(|t| (t.as_str(), t.as_str())).collect();
    let next_names: HashMap<&str, &str> = tenants
        .iter()
        .zip(tenants.iter().cycle().skip(1))
        .map(|(t, next)| (t.as_str(), next.as_str()))
        .collect();

    let hit = prompts
        .iter()
        .map(|prompt| {
            counted(|| {
                let res =
                    tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
                assert!(res.matched_token_count >= shared.len());
            })
            .0
        })
        .min()
        .unwrap();
    let hit_other = prompts
        .iter()
        .map(|prompt| {
            counted(|| {
                let res = tree
                    .match_and_insert_with(prompt, |r| next_names.get(r.tenant.as_ref()).copied());
                assert!(res.matched_token_count >= shared.len());
            })
            .0
        })
        .min()
        .unwrap();
    assert!(
        hit <= 3 && hit_other <= 3,
        "warm token tree fused walk asked the heap [{hit}, {hit_other}] times (expected <= 3)"
    );
}

#[test]
fn a_fused_walk_of_a_warm_string_tree_allocates_no_path_lists() {
    const TENANTS: usize = 8;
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
    let names: HashMap<&str, &str> = tenants.iter().map(|t| (t.as_str(), t.as_str())).collect();
    let next_names: HashMap<&str, &str> = tenants
        .iter()
        .zip(tenants.iter().cycle().skip(1))
        .map(|(t, next)| (t.as_str(), next.as_str()))
        .collect();

    let hit = prompts
        .iter()
        .map(|prompt| {
            counted(|| {
                let res =
                    tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
                assert!(res.matched_char_count >= shared.len());
            })
            .0
        })
        .min()
        .unwrap();
    let hit_other = prompts
        .iter()
        .map(|prompt| {
            counted(|| {
                let res = tree
                    .match_and_insert_with(prompt, |r| next_names.get(r.tenant.as_ref()).copied());
                assert!(res.matched_char_count >= shared.len());
            })
            .0
        })
        .min()
        .unwrap();
    assert!(
        hit <= 3 && hit_other <= 3,
        "warm string tree fused walk asked the heap [{hit}, {hit_other}] times (expected <= 3)"
    );
}
