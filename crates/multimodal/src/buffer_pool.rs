//! Process-wide pool of large per-request buffers; a producer that may leave a byte unwritten uses
//! `take_zeroed`, as any other take may hand back a previous request's bytes.

use std::{
    borrow::Cow,
    collections::TryReserveError,
    convert::Infallible,
    sync::{Mutex, MutexGuard, PoisonError},
};

use bytes::Bytes;
use image::DynamicImage;

use crate::vision::scratch;

/// The shortest buffer the pool serves from a class; a shorter one is allocated directly, except
/// that `take_kept`, `take_kept_plain`, and non-zero `try_take_kept_at_least` round it up here.
pub const SMALLEST: usize = 256 << 10;
/// The longest buffer the pool serves; a longer one is allocated directly.
pub const LARGEST: usize = 128 << 20;
/// Most idle bytes the pool holds across the classes between the lowest and the top one, plus a
/// waiting buffer beyond the top class.
pub const BOUND: usize = 256 << 20;
/// Fills a plain take in a debug build instead of a previous request's bytes, so an unwritten byte
/// shows in tests that compare with a reference; a cleared take reads zero in every build.
pub const SENTINEL: u8 = 0xA5;

const CLASSES: usize = (LARGEST / SMALLEST).trailing_zeros() as usize + 1;
const LOWEST_BOUND: usize = 64 << 20;
// A buffer beyond the top class is longer than half of `BOUND`, so the bound
// lets at most one of them wait.
const _: () = assert!(2 * LARGEST >= BOUND);

/// Upper bound on idle capacity in the process-wide byte pool and float shelf.
pub const fn idle_capacity_bytes() -> usize {
    LOWEST_BOUND + BOUND + LARGEST + scratch::SHELF_BOUND
}

pub(crate) struct BufferPool {
    inner: Mutex<Idle>,
}

struct Idle {
    classes: [Vec<Vec<u8>>; CLASSES],
    aside: [Vec<Vec<u8>>; CLASSES],
    held: usize,
    over: Option<Vec<u8>>,
    out_over: usize,
}

impl Idle {
    /// One buffer above the top class fewer out, by a return or a refused take. Where none is out
    /// then, gives the waiting one for the caller to free once the lock is released.
    fn back_over(&mut self) -> Option<Vec<u8>> {
        self.out_over = self.out_over.saturating_sub(1);
        if self.out_over > 0 {
            return None;
        }
        let gone = self.over.take()?;
        self.held -= gone.capacity();
        Some(gone)
    }
}

static POOL: BufferPool = BufferPool::new();

#[cfg(test)]
thread_local! {
    static TEST_POOL: std::cell::Cell<Option<&'static BufferPool>> =
        const { std::cell::Cell::new(None) };
}

fn shared() -> &'static BufferPool {
    #[cfg(test)]
    if let Some(pool) = TEST_POOL.with(std::cell::Cell::get) {
        return pool;
    }
    &POOL
}

#[cfg(test)]
pub(crate) fn with_pool<T>(pool: &'static BufferPool, work: impl FnOnce() -> T) -> T {
    TEST_POOL.with(|cell| cell.set(Some(pool)));
    let result = work();
    TEST_POOL.with(|cell| cell.set(None));
    result
}

fn class_capacity(len: usize) -> Option<usize> {
    (SMALLEST..=LARGEST)
        .contains(&len)
        .then(|| len.next_power_of_two())
}

/// The capacity a buffer of `len` bytes will retain. Kept takes under [`SMALLEST`] (`take_kept`,
/// `take_kept_plain`, and non-zero `try_take_kept_at_least`) retain [`SMALLEST`] instead.
pub fn allocation_capacity(len: usize) -> usize {
    class_capacity(len).unwrap_or(len)
}

fn class_index(capacity: usize) -> Option<usize> {
    (capacity.is_power_of_two() && (SMALLEST..=LARGEST).contains(&capacity))
        .then(|| (capacity / SMALLEST).trailing_zeros() as usize)
}

const fn own_count(index: usize) -> Option<usize> {
    match index {
        0 => Some(LOWEST_BOUND / SMALLEST),
        _ if index + 1 == CLASSES => Some(1),
        _ => None,
    }
}

fn zeroed(len: usize) -> Result<Vec<u8>, TryReserveError> {
    bytemuck::try_zeroed_vec(len).or_else(|()| {
        // That refusal carries no value: the reserve asks again and gives
        // the error, or the buffer after all.
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)?;
        buf.resize(len, 0);
        Ok(buf)
    })
}

/// Newest idle entries inspected for an exact-length match before falling back to LIFO; covers an
/// 8-thread decode+wire burst in one class while keeping the lock-held scan O(1).
const MATCH_SCAN: usize = 16;

/// Cleared takes pass `prefer_len == 0`: any idle buffer costs them the same, so an empty one
/// goes to them first and the initialized ones stay for sized takes.
fn pop_best(slot: &mut Vec<Vec<u8>>, prefer_len: usize) -> Option<Vec<u8>> {
    let floor = slot.len().saturating_sub(MATCH_SCAN);
    for index in (floor..slot.len()).rev() {
        if slot[index].len() == prefer_len {
            if index + 1 == slot.len() {
                return slot.pop();
            }
            return Some(slot.remove(index));
        }
    }
    slot.pop()
}

impl BufferPool {
    pub(crate) const fn new() -> Self {
        Self {
            inner: Mutex::new(Idle {
                classes: [const { Vec::new() }; CLASSES],
                aside: [const { Vec::new() }; CLASSES],
                held: 0,
                over: None,
                out_over: 0,
            }),
        }
    }

    fn idle(&self) -> MutexGuard<'_, Idle> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Its bytes are a previous request's (the [`SENTINEL`] in a debug build), zeros only when it
    /// is fresh or shorter than [`SMALLEST`].
    pub(crate) fn take(&self, len: usize) -> Vec<u8> {
        self.infallible(len, class_capacity(len), |capacity| vec![0u8; capacity])
    }

    pub(crate) fn take_kept(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len.max(SMALLEST));
        self.infallible(len, class, |capacity| vec![0u8; capacity])
    }

    /// A fresh buffer is allocated plain: asked zeroed, an allocator that clears a region it hands
    /// out again by giving its pages back has the producer fault each of them in anew.
    pub(crate) fn take_kept_plain(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len.max(SMALLEST));
        self.infallible(len, class, Vec::with_capacity)
    }

    /// A pooled buffer of at least `min_len` initialized bytes, its capacity the class of
    /// `min_len.max(SMALLEST)` (`0` for `min_len == 0`) and its length kept when a warm buffer is
    /// longer; its bytes are a previous request's (the debug sentinel over the whole returned
    /// length), so only a producer that writes every byte it reads may call it.
    pub(crate) fn try_take_kept_at_least(
        &self,
        min_len: usize,
    ) -> Result<Vec<u8>, TryReserveError> {
        if min_len == 0 {
            return Ok(Vec::new());
        }
        let class = class_capacity(min_len.max(SMALLEST));
        let mut buf = match self.kept_for(min_len, class, min_len) {
            Some(buf) => buf,
            None => {
                let mut fresh = Vec::new();
                if let Err(refused) = fresh.try_reserve_exact(class.unwrap_or(min_len)) {
                    if min_len > LARGEST {
                        self.refused_over();
                    }
                    return Err(refused);
                }
                fresh
            }
        };
        if buf.len() < min_len {
            buf.resize(min_len, 0);
        }
        #[cfg(debug_assertions)]
        buf.fill(SENTINEL);
        Ok(buf)
    }

    fn infallible(
        &self,
        len: usize,
        class: Option<usize>,
        fresh: impl Fn(usize) -> Vec<u8>,
    ) -> Vec<u8> {
        let Ok(buf) = self.sized(
            len,
            class,
            |capacity| Ok::<_, Infallible>(fresh(capacity)),
            |len| Ok(vec![0u8; len]),
        );
        buf
    }

    pub(crate) fn try_take(&self, len: usize) -> Result<Vec<u8>, TryReserveError> {
        let reserved = |capacity| {
            let mut buf = Vec::new();
            buf.try_reserve_exact(capacity).map(|()| buf)
        };
        self.sized(len, class_capacity(len), reserved, zeroed)
    }

    pub(crate) fn take_zeroed(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len);
        let Some(mut buf) = self.kept_for(len, class, 0) else {
            let mut buf = vec![0u8; class.unwrap_or(len)];
            buf.truncate(len);
            return buf;
        };
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    fn sized<E>(
        &self,
        len: usize,
        class: Option<usize>,
        fresh: impl Fn(usize) -> Result<Vec<u8>, E>,
        outside: impl Fn(usize) -> Result<Vec<u8>, E>,
    ) -> Result<Vec<u8>, E> {
        let Some(capacity) = class else {
            if len <= LARGEST {
                return outside(len);
            }
            let buf = match self.take_over(len) {
                Some(mut buf) => {
                    buf.resize(len, 0);
                    #[cfg(debug_assertions)]
                    buf.fill(SENTINEL);
                    buf
                }
                None => outside(len).inspect_err(|_| self.refused_over())?,
            };
            return Ok(buf);
        };
        let mut buf = match self.kept(capacity, len) {
            Some(buf) => buf,
            None => fresh(capacity)?,
        };
        buf.resize(len, 0);
        #[cfg(debug_assertions)]
        buf.fill(SENTINEL);
        Ok(buf)
    }

    pub(crate) fn take_empty(&self, len: usize) -> Result<Vec<u8>, TryReserveError> {
        let class = class_capacity(len);
        let mut buf = self.kept_for(len, class, 0).unwrap_or_default();
        buf.clear();
        if let Err(refused) = buf.try_reserve_exact(class.unwrap_or(len)) {
            if len > LARGEST {
                self.refused_over();
            }
            return Err(refused);
        }
        Ok(buf)
    }

    fn kept_for(&self, len: usize, class: Option<usize>, prefer_len: usize) -> Option<Vec<u8>> {
        match class {
            Some(capacity) => self.kept(capacity, prefer_len),
            None if len > LARGEST => self.take_over(len),
            None => None,
        }
    }

    fn kept(&self, capacity: usize, prefer_len: usize) -> Option<Vec<u8>> {
        let index = (capacity / SMALLEST).trailing_zeros() as usize;
        let in_bound = own_count(index).is_none();
        let mut idle = self.idle();
        let mut kept = pop_best(&mut idle.classes[index], prefer_len);
        if kept.is_some() {
            if in_bound {
                idle.held -= capacity;
            }
        } else {
            kept = pop_best(&mut idle.aside[index], prefer_len);
            if kept.is_some() && in_bound {
                idle.held -= capacity;
            }
        }
        kept
    }

    pub(crate) fn recycle(&self, buf: Vec<u8>) {
        let capacity = buf.capacity();
        let Some(index) = class_index(capacity) else {
            if capacity > LARGEST {
                self.recycle_over(buf);
            }
            return;
        };
        // A buffer turned away is freed after the lock is released.
        let turned_away = {
            let mut idle = self.idle();
            let own = own_count(index);
            let full = match own {
                Some(most) => idle.classes[index].len() + idle.aside[index].len() >= most,
                None => idle.held + capacity > BOUND,
            };
            if full {
                Some(buf)
            } else {
                if own.is_none() {
                    idle.held += capacity;
                }
                idle.classes[index].push(buf);
                None
            }
        };
        drop(turned_away);
    }

    /// A take of `len` bytes above the top class, counted out under the same
    /// lock that hands it the waiting buffer, when one waits that takes them.
    fn take_over(&self, len: usize) -> Option<Vec<u8>> {
        let mut idle = self.idle();
        idle.out_over += 1;
        let buf = idle.over.take_if(|buf| buf.capacity() >= len)?;
        idle.held -= buf.capacity();
        Some(buf)
    }

    fn refused_over(&self) {
        let gone = self.idle().back_over();
        drop(gone);
    }

    fn recycle_over(&self, buf: Vec<u8>) {
        let capacity = buf.capacity();
        let turned_away = {
            let mut guard = self.idle();
            let idle = &mut *guard;
            let gone = idle.back_over();
            if idle.out_over > 0 && idle.over.is_none() && idle.held + capacity <= BOUND {
                idle.held += capacity;
                idle.over = Some(buf);
                (gone, None)
            } else {
                (gone, Some(buf))
            }
        };
        drop(turned_away);
    }

    pub(crate) fn trim_if_quiet(&self) -> usize {
        let stale = {
            let mut idle = self.idle();
            let Idle {
                classes,
                aside,
                held,
                over,
                out_over,
            } = &mut *idle;
            let waiting = over.take();
            let mut stale = Vec::with_capacity(
                aside.iter().map(Vec::len).sum::<usize>() + usize::from(waiting.is_some()),
            );
            if let Some(buf) = waiting {
                *held -= buf.capacity();
                stale.push(buf);
            }
            // A buffer counted out that never comes back would keep the
            // count above zero: it starts again here.
            *out_over = 0;
            for (index, (came_back, left)) in classes.iter_mut().zip(aside).enumerate() {
                if own_count(index).is_none() {
                    *held -= left.len() * (SMALLEST << index);
                }
                stale.append(left);
                std::mem::swap(came_back, left);
            }
            stale
        };
        stale.iter().map(Vec::capacity).sum()
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        let idle = self.idle();
        idle.held + (idle.classes[0].len() + idle.aside[0].len()) * SMALLEST
    }
}

pub(crate) fn take(len: usize) -> Vec<u8> {
    shared().take(len)
}

pub(crate) fn take_kept(len: usize) -> Vec<u8> {
    shared().take_kept(len)
}

pub(crate) fn take_kept_plain(len: usize) -> Vec<u8> {
    shared().take_kept_plain(len)
}

pub(crate) fn try_take_kept_at_least(min_len: usize) -> Result<Vec<u8>, TryReserveError> {
    shared().try_take_kept_at_least(min_len)
}

pub(crate) fn try_take(len: usize) -> Result<Vec<u8>, TryReserveError> {
    shared().try_take(len)
}

pub(crate) fn take_zeroed(len: usize) -> Vec<u8> {
    shared().take_zeroed(len)
}

pub(crate) fn take_empty(len: usize) -> Result<Vec<u8>, TryReserveError> {
    shared().take_empty(len)
}

/// Returns a buffer to the process's pool, which keeps it for a later take of its class (beyond the
/// top class, only while another such buffer is out) and frees it when it has no room.
pub fn recycle(buf: Vec<u8>) {
    shared().recycle(buf);
}

/// Frees the idle buffers the previous call set aside that no take needed since, and sets the idle
/// ones aside; two calls in a row are read as a period apart, so call this from one place.
pub fn trim_if_quiet() -> usize {
    shared().trim_if_quiet() + scratch::trim_shelf_if_quiet()
}

pub(crate) fn recycle_image(image: DynamicImage) {
    match image {
        DynamicImage::ImageRgb8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageRgba8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageLuma8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageLumaA8(pixels) => recycle(pixels.into_raw()),
        _ => {}
    }
}

/// A buffer that is neither a class's nor beyond the top class is wrapped with `Bytes::from` and
/// not returned to the pool.
pub fn recycled_bytes(buf: Vec<u8>) -> Bytes {
    if class_index(buf.capacity()).is_none() && buf.capacity() <= LARGEST {
        return Bytes::from(buf);
    }
    Bytes::from_owner(Recycled {
        buf,
        pool: shared(),
    })
}

/// Returns its buffer to the pool on drop unless taken with [`Self::take`].
pub(crate) struct PooledFrame(pub(crate) Vec<u8>);

impl PooledFrame {
    pub(crate) fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for PooledFrame {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.0));
    }
}

/// Borrowed-or-owned frame bytes or a pooled frame returned to the pool on drop.
pub(crate) enum FrameBytes<'a> {
    Unpooled(Cow<'a, [u8]>),
    Pooled(PooledFrame),
}

impl std::ops::Deref for FrameBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Unpooled(bytes) => bytes,
            Self::Pooled(frame) => &frame.0,
        }
    }
}

struct Recycled {
    buf: Vec<u8>,
    pool: &'static BufferPool,
}

impl AsRef<[u8]> for Recycled {
    fn as_ref(&self) -> &[u8] {
        &self.buf
    }
}

impl Drop for Recycled {
    fn drop(&mut self) {
        self.pool.recycle(std::mem::take(&mut self.buf));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_frame_recycles_on_drop_and_is_noop_after_take() {
        static GUARD_POOL: BufferPool = BufferPool::new();
        let len = SMALLEST;
        let cap = allocation_capacity(len);

        with_pool(&GUARD_POOL, || {
            let _ = GUARD_POOL.trim_if_quiet() + GUARD_POOL.trim_if_quiet();
            assert_eq!(GUARD_POOL.held(), 0);

            drop(PooledFrame(take(len)));
            assert_eq!(
                GUARD_POOL.held(),
                cap,
                "dropping PooledFrame must recycle its buffer once"
            );

            let _ = GUARD_POOL.trim_if_quiet() + GUARD_POOL.trim_if_quiet();
            assert_eq!(GUARD_POOL.held(), 0);

            let mut guard = PooledFrame(take(len));
            let taken = guard.take();
            assert_eq!(taken.len(), len);
            assert!(guard.0.is_empty(), "take must leave the guard empty");
            drop(guard);
            assert_eq!(
                GUARD_POOL.held(),
                0,
                "dropping PooledFrame after take must be a no-op"
            );
            drop(taken);

            let _ = GUARD_POOL.trim_if_quiet() + GUARD_POOL.trim_if_quiet();
            assert_eq!(GUARD_POOL.trim_if_quiet(), 0);
            assert_eq!(GUARD_POOL.held(), 0);
        });
    }

    #[test]
    fn idle_capacity_includes_the_cross_thread_float_shelf() {
        let byte_pool = LOWEST_BOUND + BOUND + LARGEST;
        assert_eq!(idle_capacity_bytes() - byte_pool, scratch::SHELF_BOUND);
    }

    #[test]
    fn a_length_in_range_takes_its_class_and_one_outside_is_allocated_as_before() {
        let pool = BufferPool::new();
        let exact = pool.take(SMALLEST);
        assert_eq!((exact.len(), exact.capacity()), (SMALLEST, SMALLEST));
        let above = pool.take(SMALLEST + 1);
        assert_eq!(
            (above.len(), above.capacity()),
            (SMALLEST + 1, 2 * SMALLEST)
        );
        let largest = pool.take(LARGEST);
        assert_eq!((largest.len(), largest.capacity()), (LARGEST, LARGEST));
        let below = pool.take(SMALLEST - 1);
        assert_eq!(
            (below.len(), below.capacity()),
            (SMALLEST - 1, SMALLEST - 1)
        );
        assert!(
            below.iter().all(|&byte| byte == 0),
            "allocated as before: zeroed"
        );
        let beyond = pool.take(LARGEST + 1);
        assert_eq!(
            (beyond.len(), beyond.capacity()),
            (LARGEST + 1, LARGEST + 1)
        );
        assert!(pool.take(0).is_empty());
    }

    #[test]
    fn an_empty_buffer_that_cannot_be_reserved_is_an_error() {
        let pool = BufferPool::new();
        assert!(pool.take_empty(usize::MAX).is_err());
        let outside = pool.take_empty(SMALLEST - 1).unwrap();
        assert_eq!((outside.len(), outside.capacity()), (0, SMALLEST - 1));
        let class = pool.take_empty(SMALLEST + 1).unwrap();
        assert_eq!((class.len(), class.capacity()), (0, 2 * SMALLEST));
    }

    #[test]
    fn the_smallest_image_wire_is_served_from_the_pool() {
        let wire = 3 * 336 * 336 * 2;
        assert_eq!(class_capacity(wire), Some(1 << 20));
        let pool = BufferPool::new();
        let first = pool.take(wire);
        let address = first.as_ptr();
        pool.recycle(first);
        let again = pool.take(wire);
        assert_eq!(again.as_ptr(), address);
    }

    #[test]
    fn a_buffer_between_64_and_128_mib_is_kept_and_handed_out_again() {
        let len = (64 << 20) + 1;
        let pool = BufferPool::new();
        let first = pool.take(len);
        let address = first.as_ptr();
        assert_eq!(first.capacity(), 128 << 20);
        pool.recycle(first);
        let again = pool.take(len);
        assert_eq!(again.as_ptr(), address);
    }

    #[test]
    fn a_recycled_buffer_serves_the_next_take_of_its_class_at_the_new_length() {
        let pool = BufferPool::new();
        let first = pool.take(3 * SMALLEST / 2);
        let address = first.as_ptr();
        pool.recycle(first);
        assert_eq!(pool.held(), 2 * SMALLEST);
        let second = pool.take(2 * SMALLEST - 7);
        assert_eq!(second.as_ptr(), address);
        assert_eq!(second.len(), 2 * SMALLEST - 7);
        assert_eq!(pool.held(), 0);
        pool.recycle(second);
        let other = pool.take(SMALLEST);
        assert_ne!(other.as_ptr(), address);
        assert_eq!(pool.held(), 2 * SMALLEST);
    }

    #[test]
    fn a_zeroed_take_clears_a_kept_buffer() {
        let pool = BufferPool::new();
        let mut buf = pool.take(2 * SMALLEST);
        buf.fill(0x17);
        let address = buf.as_ptr();
        pool.recycle(buf);
        let again = pool.take_zeroed(SMALLEST + 1);
        assert_eq!(again.as_ptr(), address);
        assert_eq!(again.len(), SMALLEST + 1);
        assert!(again.iter().all(|&byte| byte == 0));
        assert!(pool.take_zeroed(SMALLEST).iter().all(|&byte| byte == 0));
        assert!(pool.take_zeroed(SMALLEST - 1).iter().all(|&byte| byte == 0));
    }

    #[test]
    fn a_debug_build_hands_a_buffer_out_filled_with_the_sentinel() {
        let pool = BufferPool::new();
        let mut buf = pool.take(SMALLEST);
        buf.fill(0x17);
        pool.recycle(buf);
        let again = pool.take(SMALLEST);
        if cfg!(debug_assertions) {
            assert!(again.iter().all(|&byte| byte == SENTINEL));
        } else {
            assert!(again.iter().all(|&byte| byte == 0x17));
        }
    }

    #[test]
    fn a_buffer_of_another_capacity_is_freed_as_before() {
        let pool = BufferPool::new();
        pool.recycle(Vec::with_capacity(SMALLEST + 1));
        pool.recycle(Vec::with_capacity(SMALLEST / 2));
        pool.recycle(Vec::with_capacity(2 * LARGEST));
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn a_buffer_beyond_the_top_class_is_kept_only_while_another_is_out() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let first = pool.take(len);
        let second = pool.take(len);
        let at = first.as_ptr();
        pool.recycle(first);
        assert_eq!(pool.held(), len);
        let again = pool.take(len);
        assert_eq!((again.as_ptr(), again.len()), (at, len));
        assert_eq!(pool.held(), 0);
        pool.recycle(again);
        assert_eq!(pool.held(), len);
        pool.recycle(second);
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn buffers_beyond_the_top_class_stay_inside_the_bound_and_go_at_a_trim() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let mut out: Vec<_> = (0..3).map(|_| pool.take(len)).collect();
        pool.recycle(out.pop().expect("three are out"));
        pool.recycle(out.pop().expect("two are out"));
        assert_eq!(pool.held(), len);
        assert_eq!(pool.trim_if_quiet(), len);
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn a_payload_beyond_the_top_class_comes_back_to_the_pool() {
        static MINE: BufferPool = BufferPool::new();
        with_pool(&MINE, || {
            let len = LARGEST + 1;
            let out = take(len);
            drop(recycled_bytes(take(len)));
            assert_eq!(MINE.held(), len);
            recycle(out);
            assert_eq!(MINE.held(), 0);
        });
    }

    #[test]
    fn empty_and_cleared_takes_beyond_the_top_class_count_and_take_a_waiting_buffer() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let mut plain = pool.take(len);
        plain[0] = 1;
        let at = plain.as_ptr();
        let empty = pool.take_empty(len).expect("the reservation holds");
        pool.recycle(plain);
        assert_eq!(pool.held(), len);
        let zeroed = pool.take_zeroed(len);
        assert_eq!((zeroed.as_ptr(), zeroed.len(), zeroed[0]), (at, len, 0));
        assert_eq!(pool.held(), 0);
        let (at, capacity) = (empty.as_ptr(), empty.capacity());
        pool.recycle(empty);
        assert_eq!(pool.held(), capacity);
        let again = pool.take_empty(len).expect("the waiting buffer holds it");
        assert_eq!((again.as_ptr(), again.len()), (at, 0));
        assert_eq!(pool.held(), 0);
        pool.recycle(again);
        pool.recycle(zeroed);
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn a_count_left_by_a_buffer_that_never_comes_back_ends_at_the_next_trim() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let lost = pool.take(len);
        let back = pool.take(len);
        drop(lost);
        pool.recycle(back);
        assert_eq!(pool.held(), len);
        assert_eq!(pool.trim_if_quiet(), len);
        pool.recycle(pool.take(len));
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn a_refused_take_beyond_the_top_class_is_counted_back_like_a_return() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let out = pool.take(len);
        assert!(pool.try_take(usize::MAX).is_err());
        assert!(pool.take_empty(usize::MAX).is_err());
        assert!(pool.try_take_kept_at_least(usize::MAX).is_err());
        pool.recycle(out);
        assert_eq!(pool.held(), 0);
        let out = pool.take(len);
        assert_eq!(pool.take_over(len), None);
        pool.recycle(out);
        assert_eq!(pool.held(), len);
        pool.refused_over();
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn a_length_no_allocation_can_hold_is_refused() {
        let pool = BufferPool::new();
        assert!(pool.try_take(usize::MAX).is_err());
    }

    #[test]
    fn a_fresh_fallible_take_holds_its_class_and_serves_the_next_take() {
        let pool = BufferPool::new();
        let mut fresh = pool.try_take(SMALLEST + 1).unwrap();
        assert_eq!(
            (fresh.len(), fresh.capacity()),
            (SMALLEST + 1, 2 * SMALLEST)
        );
        fresh.fill(0x17);
        let address = fresh.as_ptr();
        pool.recycle(fresh);
        assert_eq!(pool.held(), 2 * SMALLEST);
        let kept = pool.try_take(2 * SMALLEST).unwrap();
        assert_eq!((kept.as_ptr(), kept.len()), (address, 2 * SMALLEST));
        if !cfg!(debug_assertions) {
            assert!(kept[..=SMALLEST].iter().all(|&byte| byte == 0x17));
        }
        let outside = pool.try_take(SMALLEST - 1).unwrap();
        assert_eq!(
            (outside.len(), outside.capacity()),
            (SMALLEST - 1, SMALLEST - 1)
        );
        assert!(outside.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn the_bound_turns_a_buffer_away() {
        let pool = BufferPool::new();
        let class = LARGEST / 2;
        let short = 2 * SMALLEST;
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        assert_eq!(pool.held(), BOUND);
        pool.recycle(Vec::with_capacity(short));
        assert_eq!(pool.held(), BOUND);
        drop(pool.take(class));
        assert_eq!(pool.held(), BOUND - class);
        pool.recycle(Vec::with_capacity(short));
        assert_eq!(pool.held(), BOUND - class + short);
    }

    #[test]
    fn the_top_class_keeps_one_idle_buffer_outside_the_bound() {
        let pool = BufferPool::new();
        pool.recycle(Vec::with_capacity(LARGEST));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.idle().classes[CLASSES - 1].len(), 1);
        let short = 2 * SMALLEST;
        for _ in 0..BOUND / short {
            pool.recycle(Vec::with_capacity(short));
        }
        assert_eq!(pool.idle().classes[1].len(), BOUND / short);
    }

    #[test]
    fn the_lowest_class_keeps_its_own_count_of_idle_buffers() {
        let pool = BufferPool::new();
        let most = LOWEST_BOUND / SMALLEST;
        for _ in 0..=most {
            pool.recycle(Vec::with_capacity(SMALLEST));
        }
        assert_eq!(pool.idle().classes[0].len(), most);
        assert_eq!(pool.held(), LOWEST_BOUND);
        assert_eq!(pool.trim_if_quiet(), 0);
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert!(pool.idle().classes[0].is_empty(), "set aside, they count");
        drop(pool.take(SMALLEST));
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.idle().classes[0].len(), 1);
        assert_eq!(pool.held(), LOWEST_BOUND);
        assert_eq!(pool.trim_if_quiet(), LOWEST_BOUND - SMALLEST);
        assert_eq!(pool.held(), SMALLEST);
    }

    #[test]
    fn a_longer_buffer_is_kept_while_the_lowest_class_is_full() {
        let pool = BufferPool::new();
        let most = LOWEST_BOUND / SMALLEST;
        for _ in 0..most {
            pool.recycle(Vec::with_capacity(SMALLEST));
        }
        let class = LARGEST / 2;
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        assert_eq!(pool.idle().classes[CLASSES - 2].len(), BOUND / class);
        assert_eq!(pool.held(), BOUND + LOWEST_BOUND);
        pool.recycle(Vec::with_capacity(class));
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.held(), BOUND + LOWEST_BOUND);
        let reverse = BufferPool::new();
        for _ in 0..BOUND / class {
            reverse.recycle(Vec::with_capacity(class));
        }
        for _ in 0..most {
            reverse.recycle(Vec::with_capacity(SMALLEST));
        }
        assert_eq!(reverse.idle().classes[0].len(), most);
        assert_eq!(reverse.held(), BOUND + LOWEST_BOUND);
    }

    #[test]
    fn two_trims_with_no_take_between_them_free_the_idle_buffers() {
        let pool = BufferPool::new();
        drop(pool.take(SMALLEST));
        pool.recycle(Vec::with_capacity(SMALLEST));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), SMALLEST);
        assert_eq!(pool.trim_if_quiet(), SMALLEST + LARGEST);
        assert_eq!(pool.held(), 0);
        assert!(pool.idle().classes.iter().all(Vec::is_empty));
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.take(SMALLEST).len(), SMALLEST);
    }

    #[test]
    fn a_light_stream_behind_a_burst_keeps_its_buffer_and_the_rest_is_freed() {
        let pool = BufferPool::new();
        let burst: Vec<_> = (0..8).map(|_| pool.take(SMALLEST)).collect();
        burst.into_iter().for_each(|buf| pool.recycle(buf));
        assert_eq!(pool.held(), 8 * SMALLEST);
        assert_eq!(pool.trim_if_quiet(), 0);
        for _ in 0..4 {
            pool.recycle(pool.take(SMALLEST));
        }
        assert_eq!(pool.trim_if_quiet(), 7 * SMALLEST);
        assert_eq!(pool.held(), SMALLEST);
        for _ in 0..3 {
            let served = pool.take(SMALLEST);
            assert_eq!(pool.held(), 0);
            pool.recycle(served);
            assert_eq!(pool.trim_if_quiet(), 0);
            assert_eq!(pool.held(), SMALLEST);
        }
    }

    #[test]
    fn a_buffer_out_with_a_request_is_kept_through_the_trims_of_its_use() {
        let pool = BufferPool::new();
        pool.recycle(Vec::with_capacity(SMALLEST));
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.trim_if_quiet(), 0);
        let out = pool.take(SMALLEST);
        assert_eq!(pool.trim_if_quiet(), SMALLEST);
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), 0);
        let address = out.as_ptr();
        pool.recycle(out);
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), SMALLEST);
        let again = pool.take(SMALLEST);
        assert_eq!(again.as_ptr(), address);
    }

    #[test]
    fn the_buffers_set_aside_count_in_the_bound_and_in_the_top_class() {
        let pool = BufferPool::new();
        let class = LARGEST / 2;
        let short = 2 * SMALLEST;
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), BOUND);
        pool.recycle(Vec::with_capacity(short));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.held(), BOUND);
        assert!(pool.idle().classes.iter().all(Vec::is_empty));
        drop(pool.take(class));
        pool.recycle(Vec::with_capacity(short));
        assert_eq!(pool.held(), BOUND - class + short);
        drop(pool.take(LARGEST));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.idle().classes[CLASSES - 1].len(), 1);
    }

    #[test]
    fn a_payload_returns_its_buffer_when_the_last_reference_drops() {
        static MINE: BufferPool = BufferPool::new();
        with_pool(&MINE, || {
            let buf = take(SMALLEST + 3);
            let address = buf.as_ptr();
            let payload = recycled_bytes(buf);
            assert_eq!(payload.len(), SMALLEST + 3);
            let copy = payload.clone();
            drop(payload);
            assert_eq!(MINE.held(), 0, "a reference is still out");
            assert_eq!(copy.as_ptr(), address, "the payload is the buffer itself");
            drop(copy);
            assert_eq!(MINE.held(), 2 * SMALLEST);
            let again = take(SMALLEST + 3);
            assert_eq!(again.as_ptr(), address);
        });
    }

    #[test]
    fn a_payload_over_a_buffer_of_another_capacity_is_a_plain_bytes() {
        static MINE: BufferPool = BufferPool::new();
        with_pool(&MINE, || {
            drop(recycled_bytes(vec![1, 2, 3]));
            drop(recycled_bytes(Vec::with_capacity(SMALLEST + 1)));
            assert_eq!(MINE.held(), 0);
        });
    }

    #[test]
    fn an_eight_bit_image_returns_its_pixels_and_a_wider_one_is_freed_as_before() {
        static MINE: BufferPool = BufferPool::new();
        with_pool(&MINE, || {
            let pixels = take(1024 * 1024 * 3);
            let address = pixels.as_ptr();
            let rgb = image::RgbImage::from_raw(1024, 1024, pixels).expect("sized");
            recycle_image(DynamicImage::ImageRgb8(rgb));
            assert_eq!(MINE.held(), 4 << 20);
            let again = take(1024 * 1024 * 3);
            assert_eq!(again.as_ptr(), address);
            let wide = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(1024, 1024);
            recycle_image(DynamicImage::ImageRgb16(wide));
            assert_eq!(MINE.held(), 0);
        });
    }

    #[test]
    fn a_kept_take_serves_a_length_under_the_floor_from_the_lowest_class() {
        let pool = BufferPool::new();
        let short = pool.take_kept(30_000);
        assert_eq!((short.len(), short.capacity()), (30_000, SMALLEST));
        let address = short.as_ptr();
        pool.recycle(short);
        assert_eq!(pool.held(), SMALLEST);

        let plain = pool.take(30_000);
        assert_eq!(plain.capacity(), 30_000);
        pool.recycle(plain);
        assert_eq!(pool.held(), SMALLEST, "a plain short buffer is not kept");

        let again = pool.take_kept(100_000);
        assert_eq!((again.len(), again.as_ptr()), (100_000, address));
        assert_eq!(pool.held(), 0);
        assert_eq!(pool.take_kept(SMALLEST + 1).capacity(), 2 * SMALLEST);
    }

    #[test]
    fn kept_at_least_preserves_high_water_length_across_class_thresholds() {
        let pool = BufferPool::new();
        assert_eq!(pool.try_take_kept_at_least(0).unwrap().capacity(), 0);
        assert_eq!(pool.held(), 0);

        let full = pool.try_take_kept_at_least(SMALLEST).unwrap();
        assert_eq!((full.len(), full.capacity()), (SMALLEST, SMALLEST));
        let ptr = full.as_ptr();
        pool.recycle(full);
        assert_eq!(pool.held(), SMALLEST);

        let below = pool.try_take_kept_at_least(SMALLEST - 1).unwrap();
        assert_eq!(
            (below.len(), below.capacity(), below.as_ptr()),
            (SMALLEST, SMALLEST, ptr)
        );
        pool.recycle(below);

        let one = pool.try_take_kept_at_least(1).unwrap();
        assert_eq!(
            (one.len(), one.capacity(), one.as_ptr()),
            (SMALLEST, SMALLEST, ptr)
        );
        pool.recycle(one);

        let above = pool.try_take_kept_at_least(SMALLEST + 1).unwrap();
        assert_eq!(
            (above.len(), above.capacity()),
            (SMALLEST + 1, 2 * SMALLEST)
        );
        let above_ptr = above.as_ptr();
        pool.recycle(above);

        let grown = pool.try_take_kept_at_least(2 * SMALLEST).unwrap();
        assert_eq!(
            (grown.len(), grown.capacity(), grown.as_ptr()),
            (2 * SMALLEST, 2 * SMALLEST, above_ptr)
        );
        pool.recycle(grown);
        assert_eq!(pool.held(), 3 * SMALLEST);

        assert!(pool.try_take_kept_at_least(usize::MAX).is_err());
        let _ = pool.trim_if_quiet();
        assert_eq!(pool.trim_if_quiet(), 3 * SMALLEST);
        assert_eq!(pool.held(), 0);

        // Warm high-water reuse above LARGEST (kept in `over` while another over-class buffer is out).
        let peer = pool.take(LARGEST + 1);
        let big = pool.try_take_kept_at_least(LARGEST + 2).unwrap();
        assert_eq!(big.len(), LARGEST + 2);
        let big_ptr = big.as_ptr();
        pool.recycle(big);
        assert_eq!(pool.held(), LARGEST + 2);
        let reused_big = pool.try_take_kept_at_least(LARGEST + 1).unwrap();
        assert_eq!(
            (reused_big.len(), reused_big.as_ptr()),
            (LARGEST + 2, big_ptr)
        );
        pool.recycle(reused_big);
        pool.recycle(peer);
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn kept_at_least_cold_sub_floor_take_returns_exact_min_len_and_smallest_capacity() {
        let pool = BufferPool::new();
        let cold = pool.try_take_kept_at_least(1).unwrap();
        assert_eq!((cold.len(), cold.capacity()), (1, SMALLEST));
        pool.recycle(cold);
        assert_eq!(pool.held(), SMALLEST);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn kept_at_least_fills_past_min_len_with_sentinel_in_debug() {
        let pool = BufferPool::new();
        let mut full = pool.try_take_kept_at_least(SMALLEST).unwrap();
        full.fill(0x11);
        let ptr = full.as_ptr();
        pool.recycle(full);

        let min_len = 64;
        let shorter = pool.try_take_kept_at_least(min_len).unwrap();
        assert_eq!(shorter.as_ptr(), ptr);
        assert_eq!(shorter.len(), SMALLEST);
        assert!(
            shorter[..min_len].iter().all(|&b| b == SENTINEL),
            "bytes in 0..min_len must hold SENTINEL in debug"
        );
        assert!(
            shorter[min_len..].iter().all(|&b| b == SENTINEL),
            "bytes in min_len..len must also hold SENTINEL in debug"
        );
    }

    #[test]
    fn shorter_take_preserves_longer_warm_buffer_in_the_same_class() {
        static MATCH_POOL: BufferPool = BufferPool::new();
        let short_len = 1024 * 768 * 3;
        let long_len = 2520 * 768 * 2;
        let cap = class_capacity(short_len).unwrap();
        assert_eq!(Some(cap), class_capacity(long_len));

        with_pool(&MATCH_POOL, || {
            let _ = MATCH_POOL.trim_if_quiet() + MATCH_POOL.trim_if_quiet();

            let short = take_kept(short_len);
            let mut long = try_take(long_len).unwrap();
            long[short_len..].fill(0x5A);
            let (short_ptr, long_ptr) = (short.as_ptr(), long.as_ptr());
            recycle(short);
            recycle(long);
            assert_eq!(MATCH_POOL.held(), 2 * cap);

            let decode = take_kept(short_len);
            assert_eq!(
                (decode.as_ptr(), decode.len(), decode.capacity()),
                (short_ptr, short_len, cap),
                "exact-length match preferred over newer non-matching top buffer"
            );
            assert_eq!(
                MATCH_POOL.held(),
                cap,
                "mid-list remove decrements held by one class capacity"
            );
            let wire = try_take(long_len).unwrap();
            assert_eq!(
                (wire.as_ptr(), wire.len(), wire.capacity()),
                (long_ptr, long_len, cap)
            );
            assert_eq!(MATCH_POOL.held(), 0);
            if !cfg!(debug_assertions) {
                assert!(wire[short_len..].iter().all(|&b| b == 0x5A));
            }

            recycle(decode);
            recycle(wire);
            assert_eq!(MATCH_POOL.trim_if_quiet(), 0);
            assert_eq!(MATCH_POOL.held(), 2 * cap);
            let aside_short = take_kept(short_len);
            assert_eq!(
                (
                    aside_short.as_ptr(),
                    aside_short.len(),
                    aside_short.capacity()
                ),
                (short_ptr, short_len, cap),
                "aside list still prefers exact-length match after one quiet trim"
            );
            assert_eq!(MATCH_POOL.held(), cap);
            let aside_long = try_take(long_len).unwrap();
            assert_eq!(
                (aside_long.as_ptr(), aside_long.len(), aside_long.capacity()),
                (long_ptr, long_len, cap)
            );
            assert_eq!(MATCH_POOL.held(), 0);

            let short2 = take_kept(short_len);
            let short2_ptr = short2.as_ptr();
            recycle(aside_short);
            recycle(short2);
            recycle(aside_long);
            let newest_short = take_kept(short_len);
            assert_eq!(
                newest_short.as_ptr(),
                short2_ptr,
                "ties pick the newest matching buffer"
            );
            let older_short = take_kept(short_len);
            assert_eq!(older_short.as_ptr(), short_ptr);
            let kept_wire = try_take(long_len).unwrap();
            assert_eq!(kept_wire.as_ptr(), long_ptr);

            recycle(older_short);
            recycle(kept_wire);
            let unmatched_len = short_len + 4096;
            let lifo = try_take(unmatched_len).unwrap();
            assert_eq!(
                (lifo.as_ptr(), lifo.len(), lifo.capacity()),
                (long_ptr, unmatched_len, cap),
                "no match falls back to LIFO top with exact len and capacity"
            );
            recycle(lifo);
            recycle(newest_short);
            let _ = MATCH_POOL.trim_if_quiet() + MATCH_POOL.trim_if_quiet();

            let target_len = SMALLEST - 17;
            let filler_len = SMALLEST - 3;
            let target = take_kept(target_len);
            let target_ptr = target.as_ptr();
            let fillers: Vec<_> = (0..MATCH_SCAN).map(|_| take_kept(filler_len)).collect();
            let top_ptr = fillers.last().unwrap().as_ptr();
            recycle(target);
            let mut fillers_iter = fillers.into_iter();
            for _ in 0..MATCH_SCAN - 1 {
                recycle(fillers_iter.next().unwrap());
            }
            let at_bound = take_kept(target_len);
            assert_eq!(
                (at_bound.as_ptr(), at_bound.len()),
                (target_ptr, target_len),
                "match at depth MATCH_SCAN is found"
            );
            let extra = fillers_iter.next().unwrap();
            let mut under = Vec::with_capacity(MATCH_SCAN);
            for _ in 0..MATCH_SCAN - 1 {
                under.push(take_kept(filler_len));
            }
            under.push(extra);
            recycle(at_bound);
            for b in under {
                recycle(b);
            }
            let past_bound = take_kept(target_len);
            assert_eq!(
                (past_bound.as_ptr(), past_bound.len(), past_bound.capacity()),
                (top_ptr, target_len, SMALLEST),
                "depth MATCH_SCAN + 1 falls back to LIFO top"
            );
            recycle(past_bound);
            let _ = MATCH_POOL.trim_if_quiet() + MATCH_POOL.trim_if_quiet();
        });
    }

    #[test]
    fn cleared_takes_prefer_empty_buffer_over_newer_exact_length() {
        static CLEARED_POOL: BufferPool = BufferPool::new();
        let len = SMALLEST + 37;
        let cap = 2 * SMALLEST;
        with_pool(&CLEARED_POOL, || {
            let _ = CLEARED_POOL.trim_if_quiet() + CLEARED_POOL.trim_if_quiet();
            let empty = take_empty(len).unwrap();
            let mut warm = take_kept(len);
            warm.fill(0x3C);
            let (empty_ptr, warm_ptr) = (empty.as_ptr(), warm.as_ptr());
            assert_ne!(empty_ptr, warm_ptr);
            assert_eq!((empty.len(), empty.capacity()), (0, cap));
            assert_eq!((warm.len(), warm.capacity()), (len, cap));

            recycle(empty);
            recycle(warm);
            let mut z = take_zeroed(len);
            assert_eq!(
                (z.as_ptr(), z.len(), z.capacity()),
                (empty_ptr, len, cap),
                "take_zeroed must pick the empty buffer and spare the exact-length one"
            );
            assert!(z.iter().all(|&b| b == 0));
            let s1 = try_take(len).unwrap();
            assert_eq!(
                (s1.as_ptr(), s1.len(), s1.capacity()),
                (warm_ptr, len, cap),
                "following sized take must receive the spared exact-length buffer"
            );
            #[cfg(not(debug_assertions))]
            assert_eq!((s1[0], s1[len - 1]), (0x3C, 0x3C));

            z.clear();
            recycle(z);
            recycle(s1);
            let e = take_empty(len).unwrap();
            assert_eq!(
                (e.as_ptr(), e.len(), e.capacity()),
                (empty_ptr, 0, cap),
                "take_empty must pick the empty buffer and spare the exact-length one"
            );
            let s2 = try_take(len).unwrap();
            assert_eq!(
                (s2.as_ptr(), s2.len(), s2.capacity()),
                (warm_ptr, len, cap),
                "following sized take must receive the spared exact-length buffer"
            );
            #[cfg(not(debug_assertions))]
            assert_eq!((s2[0], s2[len - 1]), (0x3C, 0x3C));
            recycle(e);
            recycle(s2);
            let _ = CLEARED_POOL.trim_if_quiet() + CLEARED_POOL.trim_if_quiet();
            assert_eq!(CLEARED_POOL.held(), 0);
        });
    }

    #[test]
    fn poisoned_pool_keeps_wire_and_decode_buffers_paired_and_exact_len() {
        use crate::{
            encoder_inputs::{EncoderDtype, EncoderInput},
            vision::{
                execution::on_caller,
                preprocessor_config::PreProcessorConfig,
                processors::{Gemma4Processor, LlavaNextProcessor, Phi3VisionProcessor},
                VisionPreProcessor,
            },
        };

        let (w, h) = (1024u32, 768u32);
        let decode_len = (w as usize) * (h as usize) * 3;
        let pixels: Vec<u8> = (0..decode_len)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, pixels).unwrap());

        let gemma4 = Gemma4Processor::default();
        let llava_next = LlavaNextProcessor::default();
        let phi3_v = Phi3VisionProcessor::from_preprocessor_config(&PreProcessorConfig {
            num_crops: Some(4),
            ..Default::default()
        });
        let processors: [&dyn VisionPreProcessor; 3] = [&gemma4, &llava_next, &phi3_v];
        static CLEAN: BufferPool = BufferPool::new();
        static POISONED: BufferPool = BufferPool::new();

        for processor in processors {
            let want_bytes = on_caller(|| {
                processor
                    .preprocess(&[&image])
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap()
            });
            let (wire_len, clean_cap, clean_internal) = on_caller(|| {
                with_pool(&CLEAN, || {
                    let _ = CLEAN.trim_if_quiet() + CLEAN.trim_if_quiet();
                    let out = processor
                        .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                        .unwrap()
                        .unwrap();
                    let internal = CLEAN.held();
                    let _ = CLEAN.trim_if_quiet() + CLEAN.trim_if_quiet();
                    match out.encoder_input {
                        EncoderInput::Wire { bytes, .. } => {
                            let (len, cap) = (bytes.len(), bytes.capacity());
                            (len, cap, internal)
                        }
                        other => panic!("expected Wire, got {other:?}"),
                    }
                })
            });
            assert_eq!(wire_len, want_bytes.len());
            assert_eq!(class_capacity(decode_len), class_capacity(wire_len));

            on_caller(|| {
                with_pool(&POISONED, || {
                    let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                    let mut d = take_kept(decode_len);
                    d.fill(SENTINEL);
                    let mut wbuf = try_take(wire_len).unwrap();
                    wbuf.fill(SENTINEL);
                    let (d_ptr, w_ptr) = (d.as_ptr(), wbuf.as_ptr());
                    recycle(d);
                    recycle(wbuf);
                    let held_before = POISONED.held();
                    assert_eq!(held_before, 2 * clean_cap);

                    for round in 0..2 {
                        let mut dec = take_kept(decode_len);
                        assert_eq!((dec.as_ptr(), dec.len()), (d_ptr, decode_len));
                        let out = processor
                            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                            .unwrap()
                            .unwrap();
                        let mut bytes = match out.encoder_input {
                            EncoderInput::Wire { bytes, .. } => bytes,
                            other => panic!("expected Wire, got {other:?}"),
                        };
                        assert_eq!(bytes.as_ptr(), w_ptr);
                        assert_eq!((bytes.len(), bytes.capacity()), (wire_len, clean_cap));
                        assert_eq!(
                            bytes, want_bytes,
                            "poisoned buffer must match independent preprocess on round {round}"
                        );
                        dec.fill(0x5A);
                        bytes.fill(0x5A);
                        recycle(dec);
                        recycle(bytes);
                        assert_eq!(
                            POISONED.held(),
                            held_before + clean_internal,
                            "exact pool held bytes after round {round}"
                        );
                    }
                    let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                    assert_eq!(POISONED.held(), 0);
                });
            });
        }
    }
}
