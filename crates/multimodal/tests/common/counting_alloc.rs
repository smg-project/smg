//! A counting global allocator for the pins and benches that read what a path allocates.
//! The binary that measures declares it as its allocator
//! (`#[global_allocator] static GLOBAL: Counting = Counting;`) and reads the
//! counters it needs; a bench takes this file by `#[path]`.

#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    marker::PhantomData,
    sync::atomic::{AtomicUsize, Ordering},
};

/// An allocation at or above this size is a buffer of the image's own scale (a decoded
/// frame, a resized plane, a wire), not bookkeeping.
pub const LARGE: usize = 256 * 1024;

/// Allocation and reallocation calls so far.
pub static CALLS: AtomicUsize = AtomicUsize::new(0);

/// Bytes requested so far; a reallocation counts its new size.
pub static BYTES: AtomicUsize = AtomicUsize::new(0);

/// Calls of [`LARGE`] bytes or more so far.
pub static LARGE_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Bytes of buffers of [`LARGE`] bytes or more currently held across all threads.
pub static PROCESS_HELD_BYTES: AtomicUsize = AtomicUsize::new(0);

/// High-water mark of [`PROCESS_HELD_BYTES`] across all threads since the last reset.
pub static PROCESS_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Resets [`PROCESS_PEAK_BYTES`] to the current process-wide held bytes and returns that baseline.
pub fn reset_process_peak() -> usize {
    let cur = PROCESS_HELD_BYTES.load(Ordering::SeqCst);
    PROCESS_PEAK_BYTES.store(cur, Ordering::SeqCst);
    cur
}

/// Returns the peak process-wide large-buffer bytes observed since [`reset_process_peak`].
pub fn process_peak_bytes() -> usize {
    PROCESS_PEAK_BYTES.load(Ordering::SeqCst)
}

thread_local! {
    /// What the calling thread alone has allocated so far: its calls, its bytes and its
    /// calls of [`LARGE`] bytes or more. The counters above take every thread of the
    /// process, the test harness and the tests that start and end beside a measured
    /// one among them; a window that pins an exact count of work done on its own
    /// thread reads this.
    pub static OWN: Cell<[usize; 3]> = const { Cell::new([0; 3]) };

    /// The buffers of [`LARGE`] bytes or more the calling thread holds now, and the most
    /// it has held at once since a window set the second to the first. A buffer counts
    /// on the thread that takes it and on the one that lets it go, so a window reads a
    /// path that runs on its own thread.
    pub static HELD: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    /// The bytes of the buffers of [`LARGE`] bytes or more the calling thread holds now,
    /// and the most it has held at once since a window set the second to the first;
    /// counted as [`HELD`] counts its buffers.
    pub static HELD_BYTES: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    /// The one request size the calling thread's allocations are refused at while a
    /// [`Refusal`] lives, 0 for none.
    static REFUSED: Cell<usize> = const { Cell::new(0) };

    /// Whether a [`Recording`] lives on the calling thread.
    static RECORDING: Cell<bool> = const { Cell::new(false) };

    /// The sizes of the calling thread's requests of [`LARGE`] bytes or more while a
    /// [`Recording`] lived (the first 32 of them), and how many there were.
    static RECORDED: Cell<([usize; 32], usize)> = const { Cell::new(([0; 32], 0)) };
}

/// While it lives, the allocator answers null (as `GlobalAlloc` may) to every request
/// of exactly its size made on the thread that made it: through `alloc`, through
/// `alloc_zeroed` (whose default form calls `alloc`, as `vec![0u8; n]` does) and a
/// `realloc` to that size. Dropping it, also while a panic unwinds, ends the refusal.
/// It is neither `Send` nor `Sync`, so it drops on the thread whose refusal it set.
pub struct Refusal(PhantomData<*const ()>);

/// Refuses requests of `size` bytes on the calling thread until the guard drops.
pub fn refuse(size: usize) -> Refusal {
    REFUSED.set(size);
    Refusal(PhantomData)
}

impl Drop for Refusal {
    fn drop(&mut self) {
        REFUSED.set(0);
    }
}

/// While it lives, the sizes of the calling thread's requests of [`LARGE`] bytes or
/// more are kept; [`recorded`] reads them. It is neither `Send` nor `Sync`, so it
/// drops on the thread it records.
pub struct Recording(PhantomData<*const ()>);

/// Starts keeping the calling thread's large request sizes, from none.
pub fn record() -> Recording {
    RECORDED.set(([0; 32], 0));
    RECORDING.set(true);
    Recording(PhantomData)
}

impl Drop for Recording {
    fn drop(&mut self) {
        RECORDING.set(false);
    }
}

/// The large request sizes the calling thread's last [`Recording`] kept (the first 32),
/// and how many such requests there were.
pub fn recorded() -> (Vec<usize>, usize) {
    let (sizes, seen) = RECORDED.get();
    (sizes[..seen.min(32)].to_vec(), seen)
}

/// Whether the calling thread refuses a request of `size` bytes now; a large one is
/// kept while a [`Recording`] lives. A thread being torn down refuses nothing.
fn refused(size: usize) -> bool {
    if size >= LARGE && RECORDING.try_with(Cell::get).unwrap_or(false) {
        let _ = RECORDED.try_with(|recorded| {
            let (mut sizes, seen) = recorded.get();
            if let Some(slot) = sizes.get_mut(seen) {
                *slot = size;
            }
            recorded.set((sizes, seen + 1));
        });
    }
    REFUSED
        .try_with(|refused| size != 0 && refused.get() == size)
        .unwrap_or(false)
}

/// Adds one call of `size` bytes to the calling thread's own counts.
fn count_own(size: usize) {
    OWN.with(|own| {
        let [calls, bytes, large] = own.get();
        own.set([calls + 1, bytes + size, large + usize::from(size >= LARGE)]);
    });
}

/// Moves the calling thread's [`HELD`] count by a buffer of `size` bytes, taken or let go.
fn hold(size: usize, taken: bool) {
    if size < LARGE {
        return;
    }
    HELD.with(|held| {
        let [now, most] = held.get();
        let now = if taken {
            now + 1
        } else {
            now.saturating_sub(1)
        };
        held.set([now, most.max(now)]);
    });
    HELD_BYTES.with(|held| {
        let [now, most] = held.get();
        let now = if taken {
            now + size
        } else {
            now.saturating_sub(size)
        };
        held.set([now, most.max(now)]);
    });
    if taken {
        let now = PROCESS_HELD_BYTES.fetch_add(size, Ordering::Relaxed) + size;
        let _ = PROCESS_PEAK_BYTES.fetch_max(now, Ordering::Relaxed);
    } else {
        let mut cur = PROCESS_HELD_BYTES.load(Ordering::Relaxed);
        while let Err(next) = PROCESS_HELD_BYTES.compare_exchange_weak(
            cur,
            cur.saturating_sub(size),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }
}

/// The allocator: the system allocator, counted. A refused request counts as a call
/// of its size like any other, and is not held.
pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        if layout.size() >= LARGE {
            LARGE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        count_own(layout.size());
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        hold(layout.size(), true);
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        hold(layout.size(), false);
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size, Ordering::Relaxed);
        if new_size >= LARGE {
            LARGE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        count_own(new_size);
        if refused(new_size) {
            // The old block stays the caller's, as a failed `realloc` leaves it.
            return std::ptr::null_mut();
        }
        hold(layout.size(), false);
        hold(new_size, true);
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
