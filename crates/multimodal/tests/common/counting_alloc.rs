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

    pub static OWN_ZEROED: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    pub static OWN_PLAIN_SIZES: Cell<([usize; 2], [usize; 2])> =
        const { Cell::new(([0; 2], [0; 2])) };

    pub static HELD: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    pub static HELD_BYTES: Cell<[usize; 2]> = const { Cell::new([0; 2]) };

    static REFUSED: Cell<usize> = const { Cell::new(0) };

    static RECORDING: Cell<bool> = const { Cell::new(false) };

    static RECORDED: Cell<([usize; 32], usize)> = const { Cell::new(([0; 32], 0)) };
}

pub struct Refusal(PhantomData<*const ()>);

pub fn refuse(size: usize) -> Refusal {
    REFUSED.set(size);
    Refusal(PhantomData)
}

impl Drop for Refusal {
    fn drop(&mut self) {
        REFUSED.set(0);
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
        .try_with(|refused| size != 0 && refused.get() == size)
        .unwrap_or(false)
}

fn count_own(size: usize) {
    OWN.with(|own| {
        let [calls, bytes, large] = own.get();
        own.set([calls + 1, bytes + size, large + usize::from(size >= LARGE)]);
    });
}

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

pub struct Counting;

impl Counting {
    unsafe fn alloc_inner(layout: Layout, zeroed: bool) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        if layout.size() >= LARGE {
            LARGE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        count_own(layout.size());
        if !zeroed && layout.size() != 0 {
            let _ = OWN_PLAIN_SIZES.try_with(|p| {
                let ([t0, t1], [mut c0, mut c1]) = p.get();
                if layout.size() == t0 {
                    c0 += 1;
                }
                if layout.size() == t1 {
                    c1 += 1;
                }
                p.set(([t0, t1], [c0, c1]));
            });
        }
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        hold(layout.size(), true);
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwards to the shared counting allocation path for plain allocations.
        unsafe { Self::alloc_inner(layout, false) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        OWN_ZEROED.with(|z| {
            let [calls, bytes] = z.get();
            z.set([calls + 1, bytes + layout.size()]);
        });
        // SAFETY: matches `GlobalAlloc::alloc_zeroed`'s default behavior.
        let ptr = unsafe { Self::alloc_inner(layout, true) };
        if !ptr.is_null() {
            // SAFETY: `ptr` is non-null and valid for `layout.size()` bytes.
            unsafe { std::ptr::write_bytes(ptr, 0, layout.size()) };
        }
        ptr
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
