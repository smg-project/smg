//! Allocation pins of the chain index: a stored event hands its hashes to the arena where they
//! lie. An event builds no list of its hashes on the heap, and a leaf that outgrows its array
//! moves to a larger one with no copy of the run on the heap.

#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use kv_index::{ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

/// An allocation of at least this many bytes is counted as a large one.
const LARGE: usize = 1024;

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
    static LARGE_CALLS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Counts the allocation calls of the calling thread and the bytes they ask for; a growth in
/// place counts as a call of its whole new size.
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

/// The allocation calls of `work` on this thread: all of them, and the large ones.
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

/// `len` blocks of the chain `stream`, from the position `from`.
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

/// The fewest allocation calls of one of `events`, each handed to `store`. The fewest is the
/// cost of the event itself: an event that also grows a table or the block map asks for more.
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
        // Two workers hold each trunk, so the first blocks one of them stores behind its end
        // open a run of their own.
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
    // The first block stands before the count: it opens the chain and the arena.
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
    // An append that built its two lists asked three times an event; a move that copied the
    // run through the heap asked for two large lists at every eighth of its length.
    assert!(
        calls < 2 * EVENTS as u64 && large < 16,
        "{EVENTS} appends of one block asked the heap {calls} times, {large} of them for {LARGE} bytes or more"
    );
}

/// A new index lays out the chunk of its root and the block of the run directory that holds it,
/// not a slot for each of the 65,536 chunks it may make (40 bytes a slot, 2.5 MiB an index).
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
