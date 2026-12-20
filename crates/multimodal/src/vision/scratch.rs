//! Recycling pools for the large per-image vision buffers.
//!
//! The preprocess pipeline allocates tens of MB per image (the [C, H, W] f32 tensor and the
//! batched patch buffer are each large). Freshly allocated buffers of this size bypass the
//! allocator's reuse paths (glibc caps non-main-arena chunks at 64 MB and mmaps anything larger or
//! colder), so every image pays tens of thousands of minor page faults; the fault path serializes
//! process-wide and caps the data plane's effective parallelism. Recycling keeps the pages mapped
//! and hot.
//!
//! - Thread pool: lock-free and thread-local, serves same-thread take/give (preprocess internals
//!   run on blocking-pool threads). Capped in buffers and in the bytes of each: buffers beyond the
//!   cap are dropped, and one above [`THREAD_BUFFER_BOUND`] goes to the shelf below.
//! - A thread keeps buffers only once it has taken from the pool: a tensor's consuming write may
//!   run on a thread that never preprocesses (a runtime worker), and a pool there would hold the
//!   storage for the life of the thread without ever handing it out.
//! - Shelf: a give on such a thread lays a buffer of [`SHELF_FLOOR`] bytes or more on one shelf
//!   the process shares, and a take that its own thread's pool does not serve reads the shelf
//!   before it allocates, so a tensor preprocessed on one thread and sent from another goes
//!   round. The shelf keeps at most [`SHELF_BOUND`] bytes, beside what the buffer pool keeps, and
//!   is emptied by the same call ([`trim_if_quiet`](crate::buffer_pool::trim_if_quiet)): a buffer
//!   no take needed for a whole period is freed. A shorter buffer never reaches the shelf's lock:
//!   its give on such a thread is a plain drop.

use std::{
    cell::RefCell,
    collections::TryReserveError,
    mem,
    sync::{Mutex, MutexGuard, PoisonError},
};

use crate::buffer_pool;

/// Max recycled buffers kept per thread per class; excess is dropped. The vision path holds at
/// most a couple of live tensors per request, so a small cap captures same-thread reuse.
const MAX_THREAD_POOLED: usize = 2;

/// The largest buffer a thread keeps for itself, in bytes of capacity; a larger one goes to the
/// shelf. With [`MAX_THREAD_POOLED`] it bounds what a thread keeps for its life.
const THREAD_BUFFER_BOUND: usize = 64 << 20;

/// The shortest buffer the shelf keeps or hands out, in bytes: below it a
/// take and a give stay on their thread and take no lock.
const SHELF_FLOOR: usize = 1 << 20;

/// The bytes of capacity the shelf keeps at most: the bound of the buffer
/// pool beside it.
pub(crate) const SHELF_BOUND: usize = buffer_pool::BOUND;

/// Buffers given on a thread that keeps none, for the takes of the threads
/// that do: one for the process, behind one lock held for a search over the
/// kept buffers' handles (at most [`SHELF_BOUND`] over [`SHELF_FLOOR`] of
/// them) and a push or a removal.
pub(crate) struct Shelf<T> {
    kept: Mutex<Shelved<T>>,
}

struct Shelved<T> {
    /// The buffers given since the last call of [`Shelf::trim_if_quiet`].
    came_back: Vec<Vec<T>>,
    /// The buffers that call set aside: a take reads them when none that
    /// came back since fits, and the next call frees what is left.
    aside: Vec<Vec<T>>,
    /// The bytes of capacity both lists hold together.
    held: usize,
}

/// Where the smallest of `buffers` that holds `cap` stands, one of at most
/// twice `cap`: a short take leaves a long buffer for a take that needs it.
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

    /// The smallest kept buffer that holds `cap` elements and at most twice
    /// as many, at the length and with the values it was given back with:
    /// one that came back since the last trim or, where none of those fits,
    /// one that trim set aside.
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
        Some(buffer)
    }

    /// `buffer` for a later take of any thread: kept where it holds [`SHELF_FLOOR`] bytes or more
    /// and the bound has room, dropped otherwise, after the lock is released.
    fn give(&self, buffer: Vec<T>) {
        let bytes = Self::bytes(buffer.capacity());
        if bytes < SHELF_FLOOR {
            return;
        }
        let turned_away = {
            let mut kept = self.kept();
            if kept.held + bytes > SHELF_BOUND {
                Some(buffer)
            } else {
                kept.held += bytes;
                kept.came_back.push(buffer);
                None
            }
        };
        drop(turned_away);
    }

    /// Frees the buffers the call before this one set aside that no take
    /// needed since, sets the buffers kept now aside in their place and
    /// returns the bytes of capacity freed. The buffers are freed after the
    /// lock is released.
    fn trim_if_quiet(&self) -> usize {
        let stale = {
            let mut kept = self.kept();
            let Shelved {
                came_back,
                aside,
                held,
            } = &mut *kept;
            let stale = mem::take(aside);
            // The list that came back is set aside with its room; the next
            // gives fill the empty one.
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

    /// The bytes of capacity the shelf keeps.
    #[cfg(test)]
    fn held(&self) -> usize {
        self.kept().held
    }
}

/// The process's shelf of float buffers.
static F32_SHELF: Shelf<f32> = Shelf::new();

/// The shelf's part of [`buffer_pool::trim_if_quiet`]: the bytes of capacity
/// it freed.
pub(crate) fn trim_shelf_if_quiet() -> usize {
    F32_SHELF.trim_if_quiet()
}

thread_local! {
    /// The thread's kept buffers: `None` until its first take, so a thread
    /// that only consumes tensors made elsewhere keeps nothing.
    static F32_LOCAL: RefCell<Option<Vec<Vec<f32>>>> = const { RefCell::new(None) };
}

macro_rules! pool_impl {
    ($take_kept:ident, $take_as_given:ident, $take_cap:ident, $give:ident, $held:ident, $ty:ty, $local:ident, $shelf:ident) => {
        /// The smallest buffer this thread keeps that holds `cap`, emptied,
        /// else one of the process's shelf, else a `Vec` without storage:
        /// the one selection every take shares, so the kept buffers stay for
        /// the takes they hold.
        pub(crate) fn $take_kept(cap: usize) -> Vec<$ty> {
            let mut v = $take_as_given(cap);
            v.clear();
            v
        }

        /// The buffer the take above selects, at the length and with the
        /// values it was given back with: for a taker that writes every value
        /// it hands on.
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
            kept.unwrap_or_else(|| $shelf.take(cap).unwrap_or_default())
        }

        /// Take an empty `Vec` with at least `cap` capacity: the smallest kept
        /// buffer that holds it, or new storage when none does.
        pub fn $take_cap(cap: usize) -> Vec<$ty> {
            let mut v = $take_kept(cap);
            v.reserve_exact(cap);
            v
        }

        /// Return a buffer for reuse by a later take. This thread keeps it only where it has taken
        /// from the pool (one of its producers); on any other thread nothing would ever take it
        /// there, so it goes to the process's shelf for the takes of the threads that do, or is
        /// dropped where the shelf keeps no buffer of its size or has no room. A buffer of more
        /// than [`THREAD_BUFFER_BOUND`] bytes takes the same road on a producer. A full pool gives
        /// up its smallest buffer for a larger one. A give that runs while the thread's locals are
        /// being destroyed, behind the pool's own slot (a buffer dropped by another local's
        /// destructor), drops the buffer.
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
                    $shelf.give(v);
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

        /// How many buffers this thread keeps.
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
    F32_SHELF
);

/// Take a zero-filled `Vec<f32>` of exactly `len`, reusing pooled storage.
pub fn take_f32(len: usize) -> Vec<f32> {
    let mut v = take_f32_cap(len);
    v.resize(len, 0.0);
    v
}

/// Take a `Vec<f32>` of exactly `len` for a taker that writes every one of
/// its values before it hands the buffer on: pooled storage as it was given
/// back, cut to `len` or zero-filled from its own length up to `len`, so a
/// kept buffer of the size pays no fill. A value the taker left unwritten
/// would be a float of an earlier use: a taker that cannot show it writes
/// every value takes [`take_f32`].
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

/// [`take_f32_cap`] for a producer that reports a refused allocation.
pub(crate) fn try_take_f32_cap(cap: usize) -> Result<Vec<f32>, TryReserveError> {
    // The kept buffer `take_f32_cap` would hand out, else a `Vec` without
    // storage: reserving on it is one new allocation, never a regrowth.
    let mut v = take_kept_f32(cap);
    v.try_reserve(cap)?;
    Ok(v)
}

/// Takes a `Vec<f32>` of at least `cap` capacity from [`F32_SHELF`] without
/// touching `F32_LOCAL`, or reserves fresh storage. Returned elements up to
/// `len` may hold stale values: whole-write callers truncate/resize and append
/// callers clear.
pub(crate) fn try_take_f32_from_shelf(cap: usize) -> Result<Vec<f32>, TryReserveError> {
    try_take_f32_from(&F32_SHELF, cap)
}

/// Takes a `Vec<f32>` of at least `cap` capacity from `shelf` without touching
/// `F32_LOCAL`, or reserves fresh storage without zero-filling reused elements.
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

    /// The floats `mib` MiB hold.
    const fn floats(mib: usize) -> usize {
        mib * MIB / size_of::<f32>()
    }

    /// A float buffer of `mib` MiB of capacity, no page of it written.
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
        // A take reads what came back before what is set aside, so the
        // buffer set aside stays unneeded and the next trim frees it.
        shelf.give(buffer(2));
        drop(shelf.take(floats(2)).expect("the buffer that came back"));
        assert_eq!(shelf.trim_if_quiet(), 2 * MIB, "the one set aside is freed");
        assert_eq!(shelf.held(), 0, "the shelf at rest is empty");
        assert_eq!(shelf.trim_if_quiet(), 0);
    }
    /// Pins local-shelf reuse without zero-fill and exact capacity on a miss.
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

        // Returning to the shelf feeds a shorter take without zero-fill.
        shelf.give(reused);
        let short_len = len - 16_000;
        let shorter = try_take_f32_from(&shelf, short_len).unwrap();
        assert_eq!(shorter.as_ptr() as usize, dirty_ptr);
        assert!(shorter.len() >= short_len && shorter[0].is_nan());
    }

    /// Pins that `try_take_f32_from_shelf` never initializes `F32_LOCAL`.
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

    /// Pins that a shelf take below [`SHELF_FLOOR`] never acquires the shelf lock.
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
}
