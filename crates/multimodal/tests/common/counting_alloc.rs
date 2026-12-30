#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::{Cell, RefCell},
    marker::PhantomData,
    sync::atomic::{AtomicUsize, Ordering},
};

pub const LARGE: usize = 256 * 1024;

pub const WINDOW_SLOTS: usize = 2048;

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

    static REFUSED: Cell<usize> = const { Cell::new(0) };

    static REFUSE_SKIP: Cell<usize> = const { Cell::new(0) };

    static LARGE_BUDGET: Cell<usize> = const { Cell::new(0) };

    static ALL_HELD: Cell<usize> = const { Cell::new(0) };

    static ALL_PEAK: Cell<usize> = const { Cell::new(0) };

    static ALL_BUDGET: Cell<usize> = const { Cell::new(0) };

    static WINDOW_ACTIVE: Cell<bool> = const { Cell::new(false) };

    static WINDOW_OVERFLOW: Cell<bool> = const { Cell::new(false) };

    // Fixed open-addressing table of live (addr, size) pairs allocated since the window started.
    // Slot state: addr == 0 empty, addr == 1 tombstone, addr > 1 live block.
    static WINDOW_TABLE: RefCell<[(usize, usize); WINDOW_SLOTS]> =
        const { RefCell::new([(0, 0); WINDOW_SLOTS]) };

    static FAIL_NTH: Cell<usize> = const { Cell::new(0) };

    static FAIL_SEEN: Cell<usize> = const { Cell::new(0) };

    static FAIL_MIN_SIZE: Cell<usize> = const { Cell::new(0) };

    static FAIL_HIT_SIZE: Cell<usize> = const { Cell::new(0) };

    static RECORDING: Cell<bool> = const { Cell::new(false) };

    static RECORDED: Cell<([usize; 32], usize)> = const { Cell::new(([0; 32], 0)) };

    static RECORDING_ALL: Cell<bool> = const { Cell::new(false) };

    static RECORDED_ALL: RefCell<([usize; 128], usize)> = const { RefCell::new(([0; 128], 0)) };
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

pub struct LargeBudget(PhantomData<*const ()>);

/// Refuses any `>= LARGE` allocation on this thread that would push `HELD_BYTES` above `limit`.
pub fn budget_large(limit: usize) -> LargeBudget {
    LARGE_BUDGET.set(limit);
    LargeBudget(PhantomData)
}

impl Drop for LargeBudget {
    fn drop(&mut self) {
        LARGE_BUDGET.set(0);
    }
}

fn window_slot(addr: usize) -> usize {
    (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) & (WINDOW_SLOTS - 1)
}

fn window_start() {
    WINDOW_TABLE.with(|t| t.borrow_mut().fill((0, 0)));
    WINDOW_OVERFLOW.set(false);
    ALL_HELD.set(0);
    ALL_PEAK.set(0);
    WINDOW_ACTIVE.set(true);
}

fn window_end() {
    WINDOW_ACTIVE.set(false);
    let overflowed = WINDOW_OVERFLOW.replace(false);
    if !std::thread::panicking() {
        assert!(
            !overflowed,
            "counting_alloc window table ({WINDOW_SLOTS} slots) overflowed"
        );
    }
}

fn window_insert(addr: usize, size: usize) {
    if addr <= 1 {
        return;
    }
    let _ = WINDOW_TABLE.try_with(|cell| {
        let Ok(mut table) = cell.try_borrow_mut() else {
            return;
        };
        let start = window_slot(addr);
        let mut first_tomb = None;
        for step in 0..WINDOW_SLOTS {
            let idx = (start + step) & (WINDOW_SLOTS - 1);
            let key = table[idx].0;
            if key == addr {
                table[idx].1 = size;
                return;
            }
            if key == 1 && first_tomb.is_none() {
                first_tomb = Some(idx);
            } else if key == 0 {
                let dst = first_tomb.unwrap_or(idx);
                table[dst] = (addr, size);
                return;
            }
        }
        if let Some(dst) = first_tomb {
            table[dst] = (addr, size);
        } else {
            let _ = WINDOW_OVERFLOW.try_with(|f| f.set(true));
        }
    });
}

fn window_remove(addr: usize) -> Option<usize> {
    if addr <= 1 {
        return None;
    }
    WINDOW_TABLE
        .try_with(|cell| {
            let Ok(mut table) = cell.try_borrow_mut() else {
                return None;
            };
            let start = window_slot(addr);
            for step in 0..WINDOW_SLOTS {
                let idx = (start + step) & (WINDOW_SLOTS - 1);
                let key = table[idx].0;
                if key == addr {
                    let size = table[idx].1;
                    table[idx] = (1, 0);
                    return Some(size);
                }
                if key == 0 {
                    return None;
                }
            }
            None
        })
        .unwrap_or(None)
}

fn window_lookup(addr: usize) -> usize {
    if addr <= 1 {
        return 0;
    }
    WINDOW_TABLE
        .try_with(|cell| {
            let Ok(table) = cell.try_borrow() else {
                return 0;
            };
            let start = window_slot(addr);
            for step in 0..WINDOW_SLOTS {
                let idx = (start + step) & (WINDOW_SLOTS - 1);
                let key = table[idx].0;
                if key == addr {
                    return table[idx].1;
                }
                if key == 0 {
                    return 0;
                }
            }
            0
        })
        .unwrap_or(0)
}

pub struct AllBudget(PhantomData<*const ()>);

/// Refuses any allocation on this thread that pushes live bytes since entry above `limit`.
pub fn budget_all(limit: usize) -> AllBudget {
    window_start();
    ALL_BUDGET.set(limit);
    AllBudget(PhantomData)
}

impl Drop for AllBudget {
    fn drop(&mut self) {
        ALL_BUDGET.set(0);
        window_end();
    }
}

/// Measures peak live bytes allocated on this thread across all allocation sizes during `work`.
pub fn peak_all<T>(work: impl FnOnce() -> T) -> (T, usize) {
    window_start();
    let value = work();
    let peak = ALL_PEAK.get();
    window_end();
    (value, peak)
}

/// Measures peak additional live bytes (`>= LARGE`) allocated on this thread during `work`.
pub fn peak_large<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let [base, _] = HELD_BYTES.get();
    HELD_BYTES.set([base, base]);
    let value = work();
    let [_, peak] = HELD_BYTES.get();
    (value, peak.saturating_sub(base))
}

pub struct FailNth(PhantomData<*const ()>);

/// Fails only the `k`-th (1-indexed) allocation of at least `min_size` bytes on this thread.
pub fn fail_nth_above(k: usize, min_size: usize) -> FailNth {
    FAIL_SEEN.set(0);
    FAIL_HIT_SIZE.set(0);
    FAIL_MIN_SIZE.set(min_size);
    FAIL_NTH.set(k);
    FailNth(PhantomData)
}

pub fn fail_nth_hit_size() -> usize {
    FAIL_HIT_SIZE.get()
}

impl Drop for FailNth {
    fn drop(&mut self) {
        FAIL_NTH.set(0);
        FAIL_MIN_SIZE.set(0);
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

/// Records every allocation size (`>= 1 B`) on this thread during `work` (up to 128 entries).
pub fn record_all<T>(work: impl FnOnce() -> T) -> (T, Vec<usize>, usize) {
    RECORDED_ALL.with(|c| *c.borrow_mut() = ([0; 128], 0));
    RECORDING_ALL.set(true);
    let value = work();
    RECORDING_ALL.set(false);
    let (sizes, seen) = RECORDED_ALL.with(|c| *c.borrow());
    (value, sizes[..seen.min(128)].to_vec(), seen)
}

fn refused_delta(old_all: usize, old_large: usize, size: usize) -> bool {
    if RECORDING_ALL.try_with(Cell::get).unwrap_or(false) {
        let _ = RECORDED_ALL.try_with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                let seen = guard.1;
                if let Some(slot) = guard.0.get_mut(seen) {
                    *slot = size;
                }
                guard.1 = seen + 1;
            }
        });
    }
    if size >= LARGE && RECORDING.try_with(Cell::get).unwrap_or(false) {
        let _ = RECORDED.try_with(|recorded| {
            let (mut sizes, seen) = recorded.get();
            if let Some(slot) = sizes.get_mut(seen) {
                *slot = size;
            }
            recorded.set((sizes, seen + 1));
        });
    }
    let hit_nth = FAIL_NTH
        .try_with(|nth| {
            let target = nth.get();
            if target == 0 || size < FAIL_MIN_SIZE.get() {
                return false;
            }
            let seen = FAIL_SEEN.get() + 1;
            FAIL_SEEN.set(seen);
            if seen == target {
                FAIL_HIT_SIZE.set(size);
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    if hit_nth {
        return true;
    }
    let over_all = ALL_BUDGET
        .try_with(|limit| {
            let cap = limit.get();
            cap > 0 && ALL_HELD.get().saturating_sub(old_all).saturating_add(size) > cap
        })
        .unwrap_or(false);
    if over_all {
        return true;
    }
    if size >= LARGE {
        let over_budget = LARGE_BUDGET
            .try_with(|limit| {
                let cap = limit.get();
                cap > 0
                    && HELD_BYTES.get()[0]
                        .saturating_sub(old_large)
                        .saturating_add(size)
                        > cap
            })
            .unwrap_or(false);
        if over_budget {
            return true;
        }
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
        own.set([calls + 1, bytes + size, large + usize::from(size >= LARGE)]);
    });
}

fn hold_window(addr: usize, size: usize, taken: bool) {
    let active = WINDOW_ACTIVE.try_with(Cell::get).unwrap_or(false);
    if !active {
        return;
    }
    if taken {
        window_insert(addr, size);
        let _ = ALL_HELD.try_with(|h| {
            let next = h.get().saturating_add(size);
            h.set(next);
            let _ = ALL_PEAK.try_with(|p| p.set(p.get().max(next)));
        });
    } else if let Some(recorded_size) = window_remove(addr) {
        let _ = ALL_HELD.try_with(|h| h.set(h.get().saturating_sub(recorded_size)));
    }
}

fn hold_large(size: usize, taken: bool) {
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

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        if layout.size() >= LARGE {
            LARGE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        count_own(layout.size());
        if refused_delta(0, 0, layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            hold_window(ptr as usize, layout.size(), true);
            hold_large(layout.size(), true);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        hold_window(ptr as usize, layout.size(), false);
        hold_large(layout.size(), false);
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
        let old_all = if WINDOW_ACTIVE.try_with(Cell::get).unwrap_or(false) {
            window_lookup(ptr as usize)
        } else {
            layout.size()
        };
        let old_large = if layout.size() >= LARGE {
            layout.size()
        } else {
            0
        };
        if refused_delta(old_all, old_large, new_size) {
            // The old block stays the caller's, as a failed `realloc` leaves it.
            return std::ptr::null_mut();
        }
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        let new_ptr = System.realloc(ptr, layout, new_size);
        if !new_ptr.is_null() {
            hold_window(ptr as usize, layout.size(), false);
            hold_large(layout.size(), false);
            hold_window(new_ptr as usize, new_size, true);
            hold_large(new_size, true);
        }
        new_ptr
    }
}
