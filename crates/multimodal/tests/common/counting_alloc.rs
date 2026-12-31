#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    marker::PhantomData,
    sync::atomic::{AtomicUsize, Ordering},
};

pub const LARGE: usize = 256 * 1024;

pub static CALLS: AtomicUsize = AtomicUsize::new(0);

pub static BYTES: AtomicUsize = AtomicUsize::new(0);

pub static LARGE_CALLS: AtomicUsize = AtomicUsize::new(0);

pub static PROCESS_HELD_BYTES: AtomicUsize = AtomicUsize::new(0);

pub static PROCESS_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

pub fn reset_process_peak() -> usize {
    let cur = PROCESS_HELD_BYTES.load(Ordering::SeqCst);
    PROCESS_PEAK_BYTES.store(cur, Ordering::SeqCst);
    cur
}

pub fn process_peak_bytes() -> usize {
    PROCESS_PEAK_BYTES.load(Ordering::SeqCst)
}

thread_local! {
    pub static OWN: Cell<[usize; 3]> = const { Cell::new([0; 3]) };

    pub static HELD: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    pub static HELD_BYTES: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    pub static ALL_HELD_BYTES: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    static REFUSED: Cell<usize> = const { Cell::new(0) };

    static REFUSE_SKIP: Cell<usize> = const { Cell::new(0) };

    static RECORDING: Cell<bool> = const { Cell::new(false) };

    static RECORDED: Cell<([usize; 32], usize)> = const { Cell::new(([0; 32], 0)) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    pub calls: usize,
    pub bytes: usize,
    pub large: usize,
}

pub fn counted<T>(work: impl FnOnce() -> T) -> (T, Count) {
    let [calls, bytes, large] = OWN.get();
    let value = work();
    let [calls_after, bytes_after, large_after] = OWN.get();
    (
        value,
        Count {
            calls: calls_after - calls,
            bytes: bytes_after - bytes,
            large: large_after - large,
        },
    )
}

pub struct Refusal(PhantomData<*const ()>);

pub fn refuse(size: usize) -> Refusal {
    refuse_nth(size, 1)
}

/// Refuses the `nth` (1-indexed) allocation of `size` bytes on this thread and any subsequent ones.
pub fn refuse_nth(size: usize, nth: usize) -> Refusal {
    REFUSED.set(size);
    REFUSE_SKIP.set(nth.saturating_sub(1));
    Refusal(PhantomData)
}

impl Drop for Refusal {
    fn drop(&mut self) {
        REFUSED.set(0);
        REFUSE_SKIP.set(0);
    }
}

pub struct Recording(PhantomData<*const ()>);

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

pub fn recorded() -> (Vec<usize>, usize) {
    let (sizes, seen) = RECORDED.get();
    (sizes[..seen.min(32)].to_vec(), seen)
}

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
        .try_with(|refused| {
            if size == 0 || refused.get() != size {
                return false;
            }
            let skip = REFUSE_SKIP.get();
            if skip > 0 {
                REFUSE_SKIP.set(skip - 1);
                false
            } else {
                true
            }
        })
        .unwrap_or(false)
}

fn count_own(size: usize) {
    OWN.with(|own| {
        let [calls, bytes, large] = own.get();
        own.set([
            calls + 1,
            bytes.saturating_add(size),
            large + usize::from(size >= LARGE),
        ]);
    });
}

fn hold(size: usize, taken: bool) {
    let _ = ALL_HELD_BYTES.try_with(|held| {
        let [now, most] = held.get();
        let now = if taken {
            now.saturating_add(size)
        } else {
            now.saturating_sub(size)
        };
        held.set([now, most.max(now)]);
    });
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
            now.saturating_add(size)
        } else {
            now.saturating_sub(size)
        };
        held.set([now, most.max(now)]);
    });
    if taken {
        let mut cur = PROCESS_HELD_BYTES.load(Ordering::Relaxed);
        let now = loop {
            let next = cur.saturating_add(size);
            match PROCESS_HELD_BYTES.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break next,
                Err(actual) => cur = actual,
            }
        };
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
