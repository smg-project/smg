#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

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

/// `find_matches` allocates its score map once across dense, multi-word, early-exit, and
/// run-boundary-drop lookups while `score_into` and pre-sized `deepest_into` allocate nothing.
#[test]
fn a_lookup_sizes_its_score_map_once() {
    const EVERY: [u64; 16] = [u64::MAX; 16];
    let chain = blocks(0, 0, 88);
    let request: Vec<ContentHash> = chain.iter().map(|block| block.content_hash).collect();

    for holders in [1usize, 4, 20, 64, 512] {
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
    for &w in &(0..10).chain(64..74).collect::<Vec<_>>() {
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

    let forked = ChainIndex::with_max_workers(1024);
    for w in 0..20 {
        let worker = forked.intern_worker(&format!("http://p{w}:8000")).unwrap();
        forked
            .apply_stored(worker, &chain[..8], None, &mut ChainBlockMap::new())
            .unwrap();
    }
    let deep = forked.intern_worker("http://deep:8000").unwrap();
    forked
        .apply_stored(deep, &chain[..16], None, &mut ChainBlockMap::new())
        .unwrap();
    let forked_res = forked.find_matches(&request[..16], false);
    assert_eq!(forked_res.scores.len(), 21);
    assert_eq!(forked_res.scores.get(&deep), Some(&16));
    assert_eq!(
        counted(|| drop(forked.find_matches(&request[..16], false))).0,
        1
    );
}
