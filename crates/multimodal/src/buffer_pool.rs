//! Large per-request buffers kept between requests.
//!
//! An image request builds its pixels in a few buffers of megabytes: the
//! decoded frame, the patch tensor, the tensor's wire encoding. Allocated
//! zero-filled per request (`vec![0u8; n]`), each came back from the
//! allocator as fresh pages (a zeroed allocation of that size is a new
//! mapping, or pages the allocator had given back), so every request faulted
//! them in page by page and the kernel zeroed each page right before the
//! producer overwrote it: about 5,200 minor faults and 20 MB of page zeroing
//! per 1024x768 request. Most producers write every byte they ask for, so
//! nothing in their buffers has to be zero: this pool keeps them. A producer
//! takes a buffer of the length it needs and fills it (one that may leave a
//! byte unwritten takes its buffer cleared, `take_zeroed`); the buffer
//! comes back when the request is done with it: the frame dropped
//! ([`ImageFrame`](crate::types::ImageFrame) returns its pixels), the wire
//! payload sent ([`recycled_bytes`]), the patches written in another dtype
//! ([`EncoderInput::into_bytes_as`](crate::encoder_inputs::EncoderInput::into_bytes_as)).
//!
//! Geometry: a length between [`SMALLEST`] and [`LARGEST`] is served from the
//! class of its next power of two (ten classes, 256 KiB to 128 MiB), so one
//! class serves every length up to its size and the pages past the length
//! are never touched; a length outside the range is allocated as before. The
//! pool holds at most [`BOUND`] bytes of capacity in the classes below the
//! top one, and one idle buffer of the top class beside them, process-wide;
//! a buffer offered beyond that is freed as before. Resident memory grows by
//! at most the bytes requests wrote into the kept buffers, so by at most the
//! bound and that one buffer: a 1024x768 request writes 2.4 MB into a
//! 4 MiB-class frame and 18.9 MB into a 32 MiB-class `float32` wire, and the
//! bound holds seven such pairs; at eight runtime threads the steady state
//! is the in-flight count's worth of them.
//!
//! One pool for the process rather than one per thread: a buffer is taken on
//! the thread that decodes or preprocesses and comes back from the thread
//! that finishes the request, so a per-thread pool would never see its
//! buffers again. The lock is held for one push or pop per buffer.
//!
//! Behind a burst: the pool has no clock and no task of its own. A host
//! calls [`trim_if_quiet`] on a period; each call sets the buffers idle at
//! that moment aside and frees the ones the call before it set aside that no
//! take needed since. So a buffer no request needed for a whole period is
//! given back at the next call: behind a burst of images the pool comes down
//! to what the requests of the last period used, and a process at rest gives
//! back everything at the second call. A take pays nothing for this while
//! its class holds a buffer; one that finds its class empty takes a buffer
//! set aside before it allocates. A host that never calls it keeps the idle
//! buffers for the life of the process.
//!
//! In a debug build a plain take is handed out filled with [`SENTINEL`]
//! rather than a previous request's bytes, so a producer that left a byte
//! unwritten shows it in every test that compares its output with a
//! reference; a cleared take reads zero in every build.

use std::{
    collections::TryReserveError,
    convert::Infallible,
    sync::{Mutex, MutexGuard, PoisonError},
};

use bytes::Bytes;
use image::DynamicImage;

/// The shortest buffer the pool serves; a shorter one is allocated as before.
/// The smallest image wire a processor emits per request, a single 336x336
/// tile in bfloat16 (677,376 bytes), sits in the 1 MiB class above this floor.
pub const SMALLEST: usize = 256 << 10;
/// The longest buffer the pool serves; a longer one is allocated as before.
/// Ten 1024x768 images on `llama4`, 130 tiles of 336x336, write one bfloat16
/// wire of 88 MB, which sits in this top class; the pool keeps one idle
/// buffer of it, outside [`BOUND`].
pub const LARGEST: usize = 128 << 20;
/// The capacity the pool holds below the top class, the idle buffers of
/// those classes together.
pub const BOUND: usize = 256 << 20;
/// What a buffer holds when handed out in a debug build.
pub const SENTINEL: u8 = 0xA5;

/// One class per power of two from [`SMALLEST`] to [`LARGEST`].
const CLASSES: usize = (LARGEST / SMALLEST).trailing_zeros() as usize + 1;

/// The idle buffers, by class.
pub(crate) struct BufferPool {
    inner: Mutex<Idle>,
}

struct Idle {
    /// The idle buffers of each class that came back since the last call of
    /// [`BufferPool::trim_if_quiet`], each with the class's capacity.
    classes: [Vec<Vec<u8>>; CLASSES],
    /// The idle buffers that call set aside, by class: a take reads them
    /// when its class holds none, and the next call frees what is left.
    aside: [Vec<Vec<u8>>; CLASSES],
    /// The capacity of every idle buffer below the top class together, the
    /// ones set aside among them.
    held: usize,
}

/// The process's pool.
static POOL: BufferPool = BufferPool::new();

#[cfg(test)]
thread_local! {
    /// The pool the seams use on this thread under [`with_pool`]: a test's
    /// own instance, out of reach of the other tests' traffic.
    static TEST_POOL: std::cell::Cell<Option<&'static BufferPool>> =
        const { std::cell::Cell::new(None) };
}

/// The pool the crate's seams use.
fn shared() -> &'static BufferPool {
    #[cfg(test)]
    if let Some(pool) = TEST_POOL.with(std::cell::Cell::get) {
        return pool;
    }
    &POOL
}

/// Run `work` with every seam on this thread using `pool`.
#[cfg(test)]
pub(crate) fn with_pool<T>(pool: &'static BufferPool, work: impl FnOnce() -> T) -> T {
    TEST_POOL.with(|cell| cell.set(Some(pool)));
    let result = work();
    TEST_POOL.with(|cell| cell.set(None));
    result
}

/// The class capacity a length is served with: its next power of two, or
/// `None` for a length outside the pooled range.
fn class_capacity(len: usize) -> Option<usize> {
    (SMALLEST..=LARGEST)
        .contains(&len)
        .then(|| len.next_power_of_two())
}

/// The capacity a buffer of `len` bytes will retain.
pub fn allocation_capacity(len: usize) -> usize {
    class_capacity(len).unwrap_or(len)
}

/// The class of a buffer, by its capacity: `None` unless the capacity is a
/// class's.
fn class_index(capacity: usize) -> Option<usize> {
    (capacity.is_power_of_two() && (SMALLEST..=LARGEST).contains(&capacity))
        .then(|| (capacity / SMALLEST).trailing_zeros() as usize)
}

/// A zeroed buffer of `len` bytes, or the allocator's refusal.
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

impl BufferPool {
    pub(crate) const fn new() -> Self {
        Self {
            inner: Mutex::new(Idle {
                classes: [const { Vec::new() }; CLASSES],
                aside: [const { Vec::new() }; CLASSES],
                held: 0,
            }),
        }
    }

    fn idle(&self) -> MutexGuard<'_, Idle> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A buffer of `len` bytes for a producer that writes every one of them.
    /// Its bytes are a previous request's (the [`SENTINEL`] in a debug
    /// build), zeros only when it is fresh or outside the pooled range.
    pub(crate) fn take(&self, len: usize) -> Vec<u8> {
        // A refused allocation ends the process, as before.
        let Ok(buf) = self.sized(len, |len| Ok::<_, Infallible>(vec![0u8; len]));
        buf
    }

    /// [`Self::take`] for a producer that reports a refused allocation.
    pub(crate) fn try_take(&self, len: usize) -> Result<Vec<u8>, TryReserveError> {
        self.sized(len, zeroed)
    }

    /// A buffer of `len` zero bytes, for a producer that may leave some of
    /// them unwritten. A kept buffer is cleared here; a fresh one is the
    /// zeroed allocation the producer had without the pool, of the whole
    /// class as in [`Self::take`].
    pub(crate) fn take_zeroed(&self, len: usize) -> Vec<u8> {
        let Some(capacity) = class_capacity(len) else {
            return vec![0u8; len];
        };
        let Some(mut buf) = self.kept(capacity) else {
            let mut buf = vec![0u8; capacity];
            buf.truncate(len);
            return buf;
        };
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    /// The buffer of both takes; `fresh` allocates a zeroed one.
    fn sized<E>(
        &self,
        len: usize,
        fresh: impl Fn(usize) -> Result<Vec<u8>, E>,
    ) -> Result<Vec<u8>, E> {
        let Some(capacity) = class_capacity(len) else {
            return fresh(len);
        };
        // A fresh buffer is a zeroed allocation of the whole class: the pages
        // past `len` stay untouched, the ones below it are faulted in by the
        // producer's first write, once in the buffer's life.
        let mut buf = match self.kept(capacity) {
            Some(buf) => buf,
            None => fresh(capacity)?,
        };
        buf.resize(len, 0);
        #[cfg(debug_assertions)]
        buf.fill(SENTINEL);
        Ok(buf)
    }

    /// An empty buffer with room for `len` bytes, for a producer that appends
    /// them: nothing is filled here. A fresh one is reserved fallibly, with
    /// the class's capacity or, outside the pooled range, `len` bytes.
    pub(crate) fn take_empty(&self, len: usize) -> Result<Vec<u8>, TryReserveError> {
        let class = class_capacity(len);
        let mut buf = class
            .and_then(|capacity| self.kept(capacity))
            .unwrap_or_default();
        buf.clear();
        // Empty, so nothing to zero: the producer writes what it appends.
        buf.try_reserve_exact(class.unwrap_or(len))?;
        Ok(buf)
    }

    /// The idle buffer of the class of `capacity`, when it keeps one: the
    /// one that came back last or, where none came back since the last trim,
    /// one that trim set aside.
    fn kept(&self, capacity: usize) -> Option<Vec<u8>> {
        let index = (capacity / SMALLEST).trailing_zeros() as usize;
        let mut idle = self.idle();
        // Two arms, so that a take whose class holds a buffer runs what it
        // ran before a trim set buffers aside: the second list is read only
        // where the class holds none.
        let mut kept = idle.classes[index].pop();
        if kept.is_some() {
            if capacity != LARGEST {
                idle.held -= capacity;
            }
        } else {
            kept = idle.aside[index].pop();
            if kept.is_some() && capacity != LARGEST {
                idle.held -= capacity;
            }
        }
        kept
    }

    /// `buf` back for the next request: kept when it is a class's buffer and
    /// the bound has room (in the top class, when none of it is idle), freed
    /// as before otherwise. Any buffer may be offered.
    pub(crate) fn recycle(&self, buf: Vec<u8>) {
        let capacity = buf.capacity();
        let Some(index) = class_index(capacity) else {
            return;
        };
        // A buffer turned away is freed after the lock is released.
        let turned_away = {
            let mut idle = self.idle();
            // The top class stays out of the bound, where one of its buffers
            // would take the room of many smaller ones, and keeps a single
            // idle buffer, set aside or not: a second one would stand for a
            // whole period before a trim frees it.
            let top = capacity == LARGEST;
            let full = if top {
                !idle.classes[index].is_empty() || !idle.aside[index].is_empty()
            } else {
                idle.held + capacity > BOUND
            };
            if full {
                Some(buf)
            } else {
                if !top {
                    idle.held += capacity;
                }
                idle.classes[index].push(buf);
                None
            }
        };
        drop(turned_away);
    }

    /// Frees the idle buffers the call before this one set aside that no
    /// take needed since, sets the buffers idle now aside in their place and
    /// returns the bytes of capacity freed: 0 at the first call and whenever
    /// every buffer set aside was taken again.
    pub(crate) fn trim_if_quiet(&self) -> usize {
        // The lock is held for moving the buffers' handles; the buffers are
        // freed after it is released.
        let stale = {
            let mut idle = self.idle();
            let Idle {
                classes,
                aside,
                held,
            } = &mut *idle;
            let mut stale = Vec::with_capacity(aside.iter().map(Vec::len).sum());
            for (index, (came_back, left)) in classes.iter_mut().zip(aside).enumerate() {
                if index + 1 != CLASSES {
                    *held -= left.len() * (SMALLEST << index);
                }
                stale.append(left);
                // The two lists change places with their room, so a buffer
                // that comes back behind this call allocates no entry.
                std::mem::swap(came_back, left);
            }
            stale
        };
        stale.iter().map(Vec::capacity).sum()
    }

    /// The capacity held below the top class.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.idle().held
    }
}

/// [`BufferPool::take`] on the process's pool.
pub(crate) fn take(len: usize) -> Vec<u8> {
    shared().take(len)
}

/// [`BufferPool::try_take`] on the process's pool.
pub(crate) fn try_take(len: usize) -> Result<Vec<u8>, TryReserveError> {
    shared().try_take(len)
}

/// [`BufferPool::take_zeroed`] on the process's pool.
pub(crate) fn take_zeroed(len: usize) -> Vec<u8> {
    shared().take_zeroed(len)
}

/// [`BufferPool::take_empty`] on the process's pool.
pub(crate) fn take_empty(len: usize) -> Result<Vec<u8>, TryReserveError> {
    shared().take_empty(len)
}

/// A buffer back to the process's pool: kept for the next request of its
/// class, or freed when it is outside the classes or the pool has no room.
pub fn recycle(buf: Vec<u8>) {
    shared().recycle(buf);
}

/// Frees what the process's pool holds idle and no request needed for a
/// whole period, for a host to call on a period. Each call sets the buffers
/// idle at that moment aside and frees the ones the call before it set aside
/// that no take needed since, the top class's one too; it returns the bytes
/// of capacity freed, 0 at the first call. So behind a burst the pool comes
/// down to what the requests of the last period used, and a process at rest
/// gives back every idle buffer at the second call. A take of a pooled
/// length reads no clock and counts nothing for this: it takes a buffer set
/// aside only when its class holds none, where it would allocate otherwise.
/// A buffer a later, higher peak needs again is allocated fresh once. The
/// buffers set aside count in what the pool keeps (up to [`BOUND`] below the
/// top class and one buffer of it). A host that never calls this keeps the
/// idle buffers for the life of the process.
///
/// Two calls in a row are read as a period apart whoever makes them, so a
/// process calls this from one place: a second caller on a period of its own
/// would cut the period of the first short.
pub fn trim_if_quiet() -> usize {
    shared().trim_if_quiet()
}

/// The pixel buffer of `image` back to the pool: the eight-bit layouts own a
/// byte vector, any other layout is freed as before.
pub(crate) fn recycle_image(image: DynamicImage) {
    match image {
        DynamicImage::ImageRgb8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageRgba8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageLuma8(pixels) => recycle(pixels.into_raw()),
        DynamicImage::ImageLumaA8(pixels) => recycle(pixels.into_raw()),
        _ => {}
    }
}

/// `buf` as a payload: a `Bytes` over it whose buffer returns to the pool
/// when the last reference drops (the request encoded and sent), where
/// `Bytes::from(buf)` would free it. A buffer that is not a class's is
/// wrapped as before.
pub fn recycled_bytes(buf: Vec<u8>) -> Bytes {
    if class_index(buf.capacity()).is_none() {
        return Bytes::from(buf);
    }
    Bytes::from_owner(Recycled {
        buf,
        pool: shared(),
    })
}

/// A pooled buffer behind a [`Bytes`]: its drop is the buffer's return.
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
        // No allocator gives this length: the refusal reaches the caller.
        assert!(pool.take_empty(usize::MAX).is_err());
        let outside = pool.take_empty(SMALLEST - 1).unwrap();
        assert_eq!((outside.len(), outside.capacity()), (0, SMALLEST - 1));
        let class = pool.take_empty(SMALLEST + 1).unwrap();
        assert_eq!((class.len(), class.capacity()), (0, 2 * SMALLEST));
    }

    #[test]
    fn the_smallest_image_wire_is_served_from_the_pool() {
        // A single 336x336 tile on the bfloat16 wire, the smallest image wire
        // a processor emits per request; below the former 1 MiB floor it was
        // allocated zero-filled on every request.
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
        // The first length of the top class: one byte past 64 MiB sits in
        // the 128 MiB class.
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
        // A longer length of the same class: the same buffer, resized.
        let second = pool.take(2 * SMALLEST - 7);
        assert_eq!(second.as_ptr(), address);
        assert_eq!(second.len(), 2 * SMALLEST - 7);
        assert_eq!(pool.held(), 0);
        // Another class misses it.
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
        // A shorter length of the same class: the same buffer, zero in
        // every byte handed out.
        let again = pool.take_zeroed(SMALLEST + 1);
        assert_eq!(again.as_ptr(), address);
        assert_eq!(again.len(), SMALLEST + 1);
        assert!(again.iter().all(|&byte| byte == 0));
        // A fresh buffer of a class and one outside the pooled range are
        // zeroed allocations.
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
    fn a_length_no_allocation_can_hold_is_refused() {
        let pool = BufferPool::new();
        assert!(pool.try_take(usize::MAX).is_err());
    }

    #[test]
    fn the_bound_turns_a_buffer_away() {
        let pool = BufferPool::new();
        // The largest class the bound counts.
        let class = LARGEST / 2;
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        assert_eq!(pool.held(), BOUND);
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.held(), BOUND);
        drop(pool.take(class));
        assert_eq!(pool.held(), BOUND - class);
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.held(), BOUND - class + SMALLEST);
    }

    #[test]
    fn the_top_class_keeps_one_idle_buffer_outside_the_bound() {
        let pool = BufferPool::new();
        pool.recycle(Vec::with_capacity(LARGEST));
        // A second one that comes back while the first is idle is freed.
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.idle().classes[CLASSES - 1].len(), 1);
        // The classes below keep their whole bound beside it.
        for _ in 0..BOUND / SMALLEST {
            pool.recycle(Vec::with_capacity(SMALLEST));
        }
        assert_eq!(pool.idle().classes[0].len(), BOUND / SMALLEST);
    }

    #[test]
    fn two_trims_with_no_take_between_them_free_the_idle_buffers() {
        let pool = BufferPool::new();
        drop(pool.take(SMALLEST));
        pool.recycle(Vec::with_capacity(SMALLEST));
        pool.recycle(Vec::with_capacity(LARGEST));
        // The first call only sets them aside.
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), SMALLEST);
        assert_eq!(pool.trim_if_quiet(), SMALLEST + LARGEST);
        assert_eq!(pool.held(), 0);
        assert!(pool.idle().classes.iter().all(Vec::is_empty));
        // Nothing is left for a third, and the next take is a fresh buffer.
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.take(SMALLEST).len(), SMALLEST);
    }

    #[test]
    fn a_light_stream_behind_a_burst_keeps_its_buffer_and_the_rest_is_freed() {
        let pool = BufferPool::new();
        // What a burst left idle: eight buffers of one class.
        let burst: Vec<_> = (0..8).map(|_| pool.take(SMALLEST)).collect();
        burst.into_iter().for_each(|buf| pool.recycle(buf));
        assert_eq!(pool.held(), 8 * SMALLEST);
        assert_eq!(pool.trim_if_quiet(), 0);
        // One request at a time goes on: it needs one buffer.
        for _ in 0..4 {
            pool.recycle(pool.take(SMALLEST));
        }
        // The seven no take needed since the last trim are freed; the one in
        // use stays and serves the stream on, whatever the trims after it.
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
        // One of the two is out for longer than two periods.
        let out = pool.take(SMALLEST);
        assert_eq!(pool.trim_if_quiet(), SMALLEST);
        assert_eq!(pool.trim_if_quiet(), 0);
        assert_eq!(pool.held(), 0);
        // It comes back and is kept: only a whole period with no take that
        // needs it frees it.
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
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.trim_if_quiet(), 0);
        // Set aside, they still fill the bound and the top class.
        assert_eq!(pool.held(), BOUND);
        pool.recycle(Vec::with_capacity(SMALLEST));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.held(), BOUND);
        assert!(pool.idle().classes.iter().all(Vec::is_empty));
        // A take of one makes its room.
        drop(pool.take(class));
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.held(), BOUND - class + SMALLEST);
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
            // The 4 MiB class of a 3 MiB buffer, whatever the floor.
            assert_eq!(MINE.held(), 4 << 20);
            let again = take(1024 * 1024 * 3);
            assert_eq!(again.as_ptr(), address);
            let wide = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(1024, 1024);
            recycle_image(DynamicImage::ImageRgb16(wide));
            assert_eq!(MINE.held(), 0);
        });
    }
}
