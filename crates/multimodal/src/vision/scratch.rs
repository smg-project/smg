//! Recycling pools for the large per-image vision buffers, which keep pages mapped instead of
//! paying minor page faults on fresh allocations.

use std::{
    cell::RefCell,
    collections::TryReserveError,
    mem,
    sync::{Mutex, MutexGuard, PoisonError},
};

use crate::buffer_pool;

const MAX_THREAD_POOLED: usize = 2;

const THREAD_BUFFER_BOUND: usize = 64 << 20;

const SHELF_FLOOR: usize = 1 << 20;

pub(crate) const SHELF_BOUND: usize = buffer_pool::BOUND;

pub(crate) struct Shelf<T> {
    kept: Mutex<Shelved<T>>,
}

struct Shelved<T> {
    came_back: Vec<Vec<T>>,
    aside: Vec<Vec<T>>,
    held: usize,
}

/// One of at most twice `cap`: a short take leaves a long buffer for a take that needs it.
fn fit<T>(buffers: &[Vec<T>], cap: usize) -> Option<usize> {
    buffers
        .iter()
        .enumerate()
        .filter(|(_, buffer)| buffer.capacity() >= cap && buffer.capacity() / 2 <= cap)
        .min_by_key(|(_, buffer)| buffer.capacity())
        .map(|(at, _)| at)
}

impl<T> Shelf<T> {
    pub(crate) const fn new() -> Self {
        Self {
            kept: Mutex::new(Shelved {
                came_back: Vec::new(),
                aside: Vec::new(),
                held: 0,
            }),
        }
    }

    fn kept(&self) -> MutexGuard<'_, Shelved<T>> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    const fn bytes(cap: usize) -> usize {
        cap.saturating_mul(size_of::<T>())
    }

    fn take(&self, cap: usize) -> Option<Vec<T>> {
        if Self::bytes(cap) < SHELF_FLOOR {
            return None;
        }
        let buffer = {
            let mut kept = self.kept();
            let Shelved {
                came_back,
                aside,
                held,
            } = &mut *kept;
            let buffer = match fit(came_back, cap) {
                Some(at) => came_back.swap_remove(at),
                None => aside.swap_remove(fit(aside, cap)?),
            };
            *held -= Self::bytes(buffer.capacity());
            buffer
        };
        #[cfg(test)]
        SHELF_TAKES.with(|c| c.set(c.get() + 1));
        Some(buffer)
    }

    /// A buffer the shelf turns away is dropped after the lock is released.
    fn give(&self, buffer: Vec<T>) {
        let bytes = Self::bytes(buffer.capacity());
        if bytes < SHELF_FLOOR {
            return;
        }
        let turned_away = {
            let mut kept = self.kept();
            if kept.held + bytes > SHELF_BOUND || kept.came_back.try_reserve(1).is_err() {
                Some(buffer)
            } else {
                kept.held += bytes;
                kept.came_back.push(buffer);
                None
            }
        };
        #[cfg(test)]
        if turned_away.is_none() {
            SHELF_RETURNS.with(|c| c.set(c.get() + 1));
        }
        drop(turned_away);
    }

    fn trim_if_quiet(&self) -> usize {
        let stale = {
            let mut kept = self.kept();
            let Shelved {
                came_back,
                aside,
                held,
            } = &mut *kept;
            let stale = mem::take(aside);
            mem::swap(came_back, aside);
            *held -= stale
                .iter()
                .map(|buffer| Self::bytes(buffer.capacity()))
                .sum::<usize>();
            stale
        };
        stale
            .iter()
            .map(|buffer| Self::bytes(buffer.capacity()))
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.kept().held
    }
}

static F32_SHELF: Shelf<f32> = Shelf::new();

#[cfg(test)]
thread_local! {
    static ACTIVE_F32_SHELF: std::cell::Cell<Option<&'static Shelf<f32>>> =
        const { std::cell::Cell::new(None) };
    static SHELF_TAKES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SHELF_RETURNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SHELF_LEASE_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn active_f32_shelf() -> &'static Shelf<f32> {
    #[cfg(test)]
    if let Some(shelf) = ACTIVE_F32_SHELF.with(std::cell::Cell::get) {
        return shelf;
    }
    &F32_SHELF
}

#[cfg(test)]
pub(crate) fn with_f32_shelf<R>(shelf: &'static Shelf<f32>, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<&'static Shelf<f32>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE_F32_SHELF.with(|slot| slot.set(self.0));
        }
    }
    let prev = ACTIVE_F32_SHELF.with(|slot| slot.replace(Some(shelf)));
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
pub(crate) fn take_f32_shelf_counts() -> (usize, usize) {
    (
        SHELF_TAKES.with(|c| c.replace(0)),
        SHELF_RETURNS.with(|c| c.replace(0)),
    )
}

#[cfg(test)]
pub(crate) fn take_f32_shelf_lease_attempts() -> usize {
    SHELF_LEASE_ATTEMPTS.with(|c| c.replace(0))
}

pub(crate) fn trim_shelf_if_quiet() -> usize {
    active_f32_shelf().trim_if_quiet()
}

#[cfg(test)]
pub(crate) fn give_f32_to_shelf(v: Vec<f32>) {
    active_f32_shelf().give(v);
}

/// Owned handle to a buffer taken from the `f32` shelf (or reserved fresh on a miss). Dropping
/// before [`Self::into_vec`] returns shelf-sourced buffers to the shelf and drops fresh ones.
/// Callers mutate the buffer in place through [`Self::as_mut`] and transfer ownership only
/// through [`Self::into_vec`], never moving out or replacing the `Vec` behind `as_mut`.
pub(crate) struct F32ShelfLease {
    buf: Vec<f32>,
    shelf: Option<&'static Shelf<f32>>,
}

impl F32ShelfLease {
    #[inline]
    pub(crate) fn fresh(buf: Vec<f32>) -> Self {
        Self { buf, shelf: None }
    }

    #[inline]
    pub(crate) fn as_mut(&mut self) -> &mut Vec<f32> {
        &mut self.buf
    }

    #[inline]
    pub(crate) fn into_vec(mut self) -> Vec<f32> {
        self.shelf = None;
        mem::take(&mut self.buf)
    }
}

impl Drop for F32ShelfLease {
    #[inline]
    fn drop(&mut self) {
        if let Some(shelf) = self.shelf.take() {
            if self.buf.capacity() > 0 {
                shelf.give(mem::take(&mut self.buf));
            }
        }
    }
}

thread_local! {
    /// The thread's kept buffers: `None` until its first take, so a thread
    /// that only consumes tensors made elsewhere keeps nothing.
    static F32_LOCAL: RefCell<Option<Vec<Vec<f32>>>> = const { RefCell::new(None) };
}

macro_rules! pool_impl {
    ($take_kept:ident, $take_as_given:ident, $take_cap:ident, $give:ident, $held:ident, $ty:ty, $local:ident, $shelf:ident) => {
        pub(crate) fn $take_kept(cap: usize) -> Vec<$ty> {
            let mut v = $take_as_given(cap);
            v.clear();
            v
        }

        /// The buffer comes back at the length and with the values it was given back with: only for
        /// a taker that writes every value it hands on.
        fn $take_as_given(cap: usize) -> Vec<$ty> {
            let kept = $local.with(|p| {
                let mut p = p.borrow_mut();
                let kept = p.get_or_insert_with(Vec::new);
                let fit = kept
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.capacity() >= cap)
                    .min_by_key(|(_, v)| v.capacity())
                    .map(|(at, _)| at);
                fit.map(|at| kept.swap_remove(at))
            });
            kept.unwrap_or_else(|| $shelf().take(cap).unwrap_or_default())
        }

        /// Take an empty `Vec` with at least `cap` capacity, reusing pooled storage.
        pub fn $take_cap(cap: usize) -> Vec<$ty> {
            let mut v = $take_kept(cap);
            v.reserve_exact(cap);
            v
        }

        /// Return a buffer for reuse by a later take.
        pub fn $give(v: Vec<$ty>) {
            if v.capacity() == 0 {
                return;
            }
            // Behind the destruction of this thread's slot there is no pool:
            // the closure is dropped unrun, and the buffer with it.
            let _ = $local.try_with(|p| {
                let mut p = p.borrow_mut();
                let fits = Shelf::<$ty>::bytes(v.capacity()) <= THREAD_BUFFER_BOUND;
                let Some(kept) = p.as_mut().filter(|_| fits) else {
                    $shelf().give(v);
                    return;
                };
                if kept.len() < MAX_THREAD_POOLED {
                    kept.push(v);
                } else if let Some(smallest) =
                    kept.iter_mut().min_by_key(|buffer| buffer.capacity())
                {
                    if smallest.capacity() < v.capacity() {
                        *smallest = v;
                    }
                }
            });
        }

        #[cfg(test)]
        fn $held() -> usize {
            $local.with(|p| p.borrow().as_ref().map_or(0, Vec::len))
        }
    };
}

pool_impl!(
    take_kept_f32,
    take_as_given_f32,
    take_f32_cap,
    give_f32,
    held_f32,
    f32,
    F32_LOCAL,
    active_f32_shelf
);

/// Take a zero-filled `Vec<f32>` of exactly `len`, reusing pooled storage.
pub fn take_f32(len: usize) -> Vec<f32> {
    let mut v = take_f32_cap(len);
    v.resize(len, 0.0);
    v
}

/// A value the taker leaves unwritten is a float of an earlier use: a taker that cannot show it
/// writes every value takes [`take_f32`].
pub(crate) fn take_f32_for_whole_write(len: usize) -> Vec<f32> {
    let mut v = take_as_given_f32(len);
    if v.len() >= len {
        v.truncate(len);
    } else {
        v.reserve_exact(len - v.len());
        v.resize(len, 0.0);
    }
    v
}

pub(crate) fn try_take_f32_cap(cap: usize) -> Result<Vec<f32>, TryReserveError> {
    let mut v = take_kept_f32(cap);
    v.try_reserve(cap)?;
    Ok(v)
}

/// Returned elements up to `len` may hold stale values: whole-write callers truncate/resize and
/// append callers clear.
pub(crate) fn try_take_f32_from_shelf(cap: usize) -> Result<Vec<f32>, TryReserveError> {
    try_take_f32_from(active_f32_shelf(), cap)
}

/// Like [`try_take_f32_from_shelf`], returning an [`F32ShelfLease`] that returns shelf-sourced
/// buffers on early drop and drops fresh miss reservations.
#[inline]
pub(crate) fn try_take_f32_from_shelf_lease(cap: usize) -> Result<F32ShelfLease, TryReserveError> {
    #[cfg(test)]
    SHELF_LEASE_ATTEMPTS.with(|c| c.set(c.get() + 1));
    let shelf = active_f32_shelf();
    if let Some(buf) = shelf.take(cap) {
        return Ok(F32ShelfLease {
            buf,
            shelf: Some(shelf),
        });
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap)?;
    Ok(F32ShelfLease { buf, shelf: None })
}

fn try_take_f32_from(shelf: &Shelf<f32>, cap: usize) -> Result<Vec<f32>, TryReserveError> {
    let mut v = shelf.take(cap).unwrap_or_default();
    if v.capacity() < cap {
        v.try_reserve_exact(cap - v.len())?;
    }
    Ok(v)
}

/// Take a pooled `Vec<f32>` as given and reserve `len` elements without zero-filling yet.
///
/// Truncate or zero-fill to `len` after input validation so refused batches pay no cold fill.
pub(crate) fn try_reserve_f32_for_whole_write(len: usize) -> Result<Vec<f32>, TryReserveError> {
    let mut v = take_as_given_f32(len);
    if v.len() < len {
        v.try_reserve_exact(len - v.len())?;
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_producer_thread_keeps_what_it_gives_back_up_to_the_cap() {
        std::thread::spawn(|| {
            let taken = take_f32(16);
            give_f32(taken);
            assert_eq!(held_f32(), 1);
            let again = take_f32(16);
            assert_eq!(held_f32(), 0);
            give_f32(again);
            give_f32(vec![0.0; 16]);
            give_f32(vec![0.0; 16]);
            assert_eq!(held_f32(), MAX_THREAD_POOLED, "the cap holds");
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_thread_keeps_no_buffer_above_its_bound() {
        std::thread::spawn(|| {
            drop(take_f32(16));
            // The bound by its number, 64 MiB, so a bound that moves fails here.
            let floats = (64 << 20) / size_of::<f32>();
            give_f32(Vec::with_capacity(floats));
            assert_eq!(held_f32(), 1, "a buffer of the bound is kept");
            give_f32(Vec::with_capacity(floats + 1));
            assert_eq!(held_f32(), 1, "a buffer above the bound is not");
            // The shelf took it: take it back, so the shelf is left as this test found it.
            drop(take_f32_cap(floats + 1));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_thread_that_never_took_keeps_nothing() {
        std::thread::spawn(|| {
            give_f32(vec![0.0; 16]);
            assert_eq!(held_f32(), 0, "a give before any take is a plain drop");
            let _ = take_f32(16);
            give_f32(vec![0.0; 16]);
            assert_eq!(held_f32(), 1, "after its first take the thread keeps");
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_take_no_kept_buffer_holds_leaves_the_kept_buffers_kept() {
        std::thread::spawn(|| {
            let mut kept = take_f32_cap(1_000);
            kept.push(1.0);
            give_f32(kept);
            let large = take_f32_cap(2_000);
            assert!(large.capacity() >= 2_000);
            assert_eq!(held_f32(), 1, "the kept buffer waits for a take it holds");
            let small = take_f32_cap(1_000);
            assert_eq!(held_f32(), 0, "and serves it");
            assert!(small.is_empty() && small.capacity() >= 1_000);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_take_gets_the_smallest_kept_buffer_that_holds_it() {
        std::thread::spawn(|| {
            for (first, second) in [(1_000, 3_000), (3_000, 1_000)] {
                let (first, second) = (take_f32_cap(first), take_f32_cap(second));
                give_f32(first);
                give_f32(second);
                let small = take_f32_cap(500);
                assert!(small.capacity() < 3_000, "the large buffer is left");
                let _large = take_f32_cap(2_000);
                assert_eq!(held_f32(), 0, "for the large take, which it serves");
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_full_pool_gives_up_its_smallest_buffer_for_a_larger_one() {
        std::thread::spawn(|| {
            let buffers = [1_000, 2_000, 3_000, 500].map(take_f32_cap);
            for buffer in buffers {
                give_f32(buffer);
            }
            assert_eq!(held_f32(), MAX_THREAD_POOLED);
            let _large = take_f32_cap(3_000);
            assert_eq!(held_f32(), 1, "the largest buffer given back was kept");
            let _middle = take_f32_cap(2_000);
            assert_eq!(held_f32(), 0, "beside the next largest");
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_fallible_take_no_kept_buffer_holds_leaves_the_kept_buffers_kept() {
        std::thread::spawn(|| {
            give_f32(take_f32_cap(1_000));
            let large = try_take_f32_cap(2_000).unwrap();
            assert!(large.capacity() >= 2_000);
            assert_eq!(held_f32(), 1, "the kept buffer waits for a take it holds");
            give_f32(large);
            let small = try_take_f32_cap(500).unwrap();
            assert!(small.capacity() < 2_000, "the smallest that holds it");
            assert_eq!(held_f32(), 1, "and leaves the large one");
        })
        .join()
        .unwrap();
    }

    /// Cold takes reserve without zero-filling; reused buffers keep elements; overflow errors.
    #[test]
    fn try_reserve_f32_for_whole_write_skips_cold_fill_and_refuses_overflow() {
        std::thread::spawn(|| {
            let mut buf = try_reserve_f32_for_whole_write(16).unwrap();
            assert_eq!(buf.len(), 0);
            assert!(buf.capacity() >= 16);
            buf.resize(16, 7.5);
            give_f32(buf);
            assert!(try_reserve_f32_for_whole_write(usize::MAX).is_err());
            assert_eq!(held_f32(), 1, "refusal leaves the kept buffer");
            let mut reused = try_reserve_f32_for_whole_write(8).unwrap();
            assert_eq!(reused.len(), 16);
            assert!(reused[..8].iter().all(|&v| v == 7.5));
            reused.truncate(4);
            give_f32(reused);
            let partial = try_reserve_f32_for_whole_write(8).unwrap();
            assert_eq!(partial.len(), 4);
            assert!(partial.capacity() >= 8);
        })
        .join()
        .unwrap();
    }

    /// A buffer another local's destructor gives behind the pool's destruction is dropped:
    /// `LocalKey::with` panics there, and a panic in a local's destructor ends the process.
    #[test]
    fn a_give_behind_the_thread_s_pool_is_a_plain_drop() {
        struct GivesAtExit(RefCell<Vec<f32>>);
        impl Drop for GivesAtExit {
            fn drop(&mut self) {
                give_f32(mem::take(self.0.get_mut()));
            }
        }
        thread_local! {
            static LATE: GivesAtExit = const { GivesAtExit(RefCell::new(Vec::new())) };
        }
        std::thread::spawn(|| {
            // Locals are destroyed in the reverse of their first use: `LATE`
            // comes first here, so its destructor runs behind the pool's.
            LATE.with(|late| late.0.borrow_mut().reserve(1_024));
            give_f32(take_f32_cap(16));
            assert_eq!(held_f32(), 1, "this thread has a pool");
        })
        .join()
        .unwrap();
    }

    const MIB: usize = 1 << 20;

    const fn floats(mib: usize) -> usize {
        mib * MIB / size_of::<f32>()
    }

    fn buffer(mib: usize) -> Vec<f32> {
        Vec::with_capacity(floats(mib))
    }

    #[test]
    fn the_shelf_hands_out_the_smallest_buffer_of_at_most_twice_the_ask() {
        let shelf = Shelf::new();
        let mut written = buffer(4);
        written.push(1.0);
        for given in [buffer(8), buffer(2), written] {
            shelf.give(given);
        }
        let four = shelf.take(floats(3)).expect("the 4 MiB buffer holds 3 MiB");
        assert_eq!(
            four.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [1.0_f32.to_bits()],
            "a buffer is handed out as it was given back"
        );
        assert_eq!(
            four.capacity(),
            floats(4),
            "the smallest that holds the ask"
        );
        assert!(
            shelf.take(floats(3)).is_none(),
            "8 MiB is more than twice the ask and 2 MiB does not hold it"
        );
        assert_eq!(shelf.take(floats(8)).map(|b| b.capacity()), Some(floats(8)));
        assert_eq!(shelf.held(), 2 * MIB, "the 2 MiB buffer stays");
    }

    #[test]
    fn the_shelf_keeps_its_bound_of_bytes_and_no_buffer_below_its_floor() {
        let shelf = Shelf::new();
        shelf.give(Vec::<f32>::with_capacity(floats(1) - 1));
        assert_eq!(shelf.held(), 0, "a buffer below the floor is dropped");
        shelf.give(buffer(1));
        assert!(
            shelf.take(floats(1) - 1).is_none(),
            "an ask below the floor reads no buffer"
        );
        assert!(shelf.take(floats(1)).is_some(), "an ask at the floor does");
        for _ in 0..SHELF_BOUND / (64 * MIB) {
            shelf.give(buffer(64));
        }
        assert_eq!(shelf.held(), SHELF_BOUND, "the bound is reached");
        shelf.give(buffer(1));
        assert_eq!(shelf.held(), SHELF_BOUND, "a buffer beyond it is dropped");
        assert!(shelf.take(floats(64)).is_some());
        shelf.give(buffer(1));
        assert_eq!(
            shelf.held(),
            SHELF_BOUND - 63 * MIB,
            "a take made room for the next give"
        );
    }

    #[test]
    fn a_trim_frees_the_shelved_buffers_no_take_needed_for_a_period() {
        let shelf = Shelf::new();
        shelf.give(buffer(2));
        shelf.give(buffer(4));
        assert_eq!(shelf.trim_if_quiet(), 0, "the first trim sets aside");
        assert_eq!(shelf.held(), 6 * MIB, "what is set aside is kept");
        let two = shelf
            .take(floats(2))
            .expect("a take reads a buffer set aside");
        shelf.give(two);
        assert_eq!(shelf.trim_if_quiet(), 4 * MIB, "the buffer no take needed");
        assert_eq!(shelf.held(), 2 * MIB);
        shelf.give(buffer(2));
        drop(shelf.take(floats(2)).expect("the buffer that came back"));
        assert_eq!(shelf.trim_if_quiet(), 2 * MIB, "the one set aside is freed");
        assert_eq!(shelf.held(), 0, "the shelf at rest is empty");
        assert_eq!(shelf.trim_if_quiet(), 0);
    }
    #[test]
    fn shelf_take_reuses_dirty_buffer_without_zero_fill() {
        let shelf = Shelf::<f32>::new();
        let len = (SHELF_FLOOR / size_of::<f32>()) + 32_771;
        let fresh = try_take_f32_from(&shelf, len).unwrap();
        assert!(fresh.is_empty() && fresh.capacity() >= len);

        let dirty = vec![f32::NAN; len];
        let dirty_ptr = dirty.as_ptr() as usize;
        shelf.give(dirty);

        let reused = try_take_f32_from(&shelf, len).unwrap();
        assert_eq!(
            reused.as_ptr() as usize,
            dirty_ptr,
            "must reuse shelf buffer"
        );
        assert_eq!(reused.len(), len);
        assert!(
            reused[0].is_nan(),
            "shelf take must not zero-fill dirty storage"
        );

        shelf.give(reused);
        let short_len = len - 16_000;
        let shorter = try_take_f32_from(&shelf, short_len).unwrap();
        assert_eq!(shorter.as_ptr() as usize, dirty_ptr);
        assert!(shorter.len() >= short_len && shorter[0].is_nan());
    }

    #[test]
    fn shelf_take_leaves_thread_pool_uninitialized() {
        std::thread::spawn(|| {
            let small = try_take_f32_from_shelf(16).unwrap();
            assert!(small.capacity() >= 16);
            assert!(
                F32_LOCAL.with(|p| p.borrow().is_none()),
                "below-floor shelf take must not initialize F32_LOCAL"
            );
            let large = try_take_f32_from_shelf(floats(1)).unwrap();
            assert!(large.capacity() >= floats(1));
            assert!(
                F32_LOCAL.with(|p| p.borrow().is_none()),
                "above-floor shelf take must not initialize F32_LOCAL"
            );
        })
        .join()
        .unwrap();
    }

    #[test]
    fn shelf_take_below_floor_never_locks_shelf() {
        use std::{
            sync::{mpsc, Arc},
            time::Duration,
        };

        let shelf = Arc::new(Shelf::<f32>::new());
        let held = shelf.kept();
        let (tx, rx) = mpsc::channel();
        let shelf_t = Arc::clone(&shelf);
        let jh = std::thread::spawn(move || {
            let v = try_take_f32_from(&shelf_t, 16).unwrap();
            assert!(v.capacity() >= 16);
            assert!(F32_LOCAL.with(|p| p.borrow().is_none()));
            let _ = tx.send(());
        });
        // Long bound avoids scheduling flakes while the guard still catches locking.
        let finished = rx.recv_timeout(Duration::from_secs(10)).is_ok();
        drop(held);
        jh.join().unwrap();
        assert!(finished, "take below SHELF_FLOOR must not lock Shelf");
    }

    #[test]
    fn f32_shelf_lease_returns_to_origin_shelf_on_drop_and_drops_misses() {
        static ORIGIN_SHELF: Shelf<f32> = Shelf::new();
        static OTHER_SHELF: Shelf<f32> = Shelf::new();

        let _ = ORIGIN_SHELF.trim_if_quiet() + ORIGIN_SHELF.trim_if_quiet();
        let _ = OTHER_SHELF.trim_if_quiet() + OTHER_SHELF.trim_if_quiet();

        ORIGIN_SHELF.give(buffer(1));
        assert_eq!(ORIGIN_SHELF.held(), MIB);
        let lease = with_f32_shelf(&ORIGIN_SHELF, || {
            try_take_f32_from_shelf_lease(floats(1)).unwrap()
        });
        assert_eq!(ORIGIN_SHELF.held(), 0);
        with_f32_shelf(&OTHER_SHELF, || drop(lease));
        assert_eq!(
            ORIGIN_SHELF.held(),
            MIB,
            "dropping a lease after override ends must return to origin shelf"
        );
        assert_eq!(
            OTHER_SHELF.held(),
            0,
            "dropping a lease must not park into a different active shelf"
        );

        let _ = ORIGIN_SHELF.trim_if_quiet() + ORIGIN_SHELF.trim_if_quiet();
        assert_eq!(ORIGIN_SHELF.held(), 0);
        let miss = with_f32_shelf(&ORIGIN_SHELF, || {
            try_take_f32_from_shelf_lease(floats(1)).unwrap()
        });
        drop(miss);
        assert_eq!(
            ORIGIN_SHELF.held(),
            0,
            "dropping a cold-miss lease must not park on the shelf"
        );

        let planted = buffer(1);
        let planted_ptr = planted.as_ptr() as usize;
        let planted_cap = planted.capacity();
        ORIGIN_SHELF.give(planted);
        let hit = with_f32_shelf(&ORIGIN_SHELF, || {
            try_take_f32_from_shelf_lease(floats(1)).unwrap()
        });
        let moved = hit.into_vec();
        assert_eq!(ORIGIN_SHELF.held(), 0, "into_vec must not return to shelf");
        assert_eq!(moved.capacity(), planted_cap);
        assert_eq!(moved.as_ptr() as usize, planted_ptr);
        drop(moved);
        assert_eq!(ORIGIN_SHELF.held(), 0);
    }
}
