//! A counting global allocator for the pins and benches that read what a path allocates.
//! The binary that measures declares it as its allocator
//! (`#[global_allocator] static GLOBAL: Counting = Counting;`) and reads the
//! counters it needs; a bench takes this file by `#[path]`.

#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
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
}

/// The allocator: the system allocator, counted.
pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        if layout.size() >= LARGE {
            LARGE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        count_own(layout.size());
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
        hold(layout.size(), false);
        hold(new_size, true);
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
