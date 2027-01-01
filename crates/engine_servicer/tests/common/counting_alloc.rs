#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to count what a path allocates"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

pub static CALLS_TOTAL: AtomicUsize = AtomicUsize::new(0);
pub static BYTES_TOTAL: AtomicUsize = AtomicUsize::new(0);
pub static BYTES_FREED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    pub static THREAD_CALLS: Cell<usize> = const { Cell::new(0) };
}

pub fn total_calls() -> usize {
    CALLS_TOTAL.load(Ordering::Relaxed)
}

fn count_call(bytes: usize) {
    CALLS_TOTAL.fetch_add(1, Ordering::Relaxed);
    BYTES_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    let _ = THREAD_CALLS.try_with(|calls| calls.set(calls.get() + 1));
}

pub struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_call(layout.size());
        // SAFETY: the same layout contract as the caller's, forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        BYTES_FREED.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        BYTES_FREED.fetch_add(layout.size(), Ordering::Relaxed);
        count_call(new_size);
        // SAFETY: `ptr` came from `alloc` with this layout; the caller upholds `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
