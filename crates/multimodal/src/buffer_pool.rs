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
//! are never touched; a length outside the range is allocated as before.
//! A buffer beyond the top class that comes back while another one is out
//! waits, inside the bound, for the next take it fits: a burst of long wires
//! maps fewer of them. Each is longer than half the bound, so at most one
//! waits, and while it waits the classes between the lowest and the top one
//! have the rest of the bound. It goes the moment none is out or at the next
//! [`trim_if_quiet`]: nothing waits at rest once every buffer counted out is
//! back, and one that never comes back (a wire dropped on an error) leaves
//! the next one waiting until that trim. The
//! pool holds at most [`BOUND`] bytes of capacity in the classes between the
//! lowest and the top one, and beside them 64 MiB of idle buffers of the
//! lowest class and one idle buffer of the top class, process-wide; a buffer
//! offered beyond that is freed as before. Resident memory grows by at most
//! the bytes requests wrote into the kept buffers, so by at most the bound,
//! those 64 MiB and that one buffer: a 1024x768 request writes 2.4 MB into a
//! 4 MiB-class frame and 18.9 MB into a 32 MiB-class `float32` wire, and the
//! bound holds seven such pairs; at eight runtime threads the steady state
//! is the in-flight count's worth of them.
//!
//! Five producers take their short buffers from the pool too: a decoded JPEG,
//! PNG or WebP frame and a pooled resize's output (`take_kept`) and a
//! processor's batch of two or more images' bytes (`take_kept_plain`) under
//! [`SMALLEST`] are served from the lowest class, where a zeroed allocation
//! handed the 192 KiB frame of a 256x256 image 48 fresh pages in every
//! request. Such a buffer holds the class's 256 KiB of capacity while its
//! request runs; the pages past its length stay untouched.
//! The lowest class counts its idle buffers on their own, 256 of them at
//! most, so the short buffers of a burst take no room in the bound from the
//! longer buffers.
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

use crate::vision::scratch;

/// The shortest buffer the pool serves. A shorter one is allocated as before,
/// except a decoded JPEG, PNG or WebP frame, a pooled resize's output and a
/// processor's batch of two or more images' bytes, which this lowest class
/// serves and keeps.
/// The smallest image wire a processor emits per request, a single 336x336
/// tile in bfloat16 (677,376 bytes), sits in the 1 MiB class above this floor.
/// The pool keeps at most 64 MiB of idle buffers of this lowest class,
/// outside [`BOUND`].
pub const SMALLEST: usize = 256 << 10;
/// The longest buffer the pool serves; a longer one is allocated as before.
/// Ten 1024x768 images on `llama4`, 130 tiles of 336x336, write one bfloat16
/// wire of 88 MB, which sits in this top class; the pool keeps one idle
/// buffer of it, outside [`BOUND`].
pub const LARGEST: usize = 128 << 20;
/// The capacity the pool holds in the classes between the lowest and the top
/// one, the idle buffers of those classes and a waiting buffer beyond the top
/// class together.
pub const BOUND: usize = 256 << 20;
/// What a buffer holds when handed out in a debug build.
pub const SENTINEL: u8 = 0xA5;

/// One class per power of two from [`SMALLEST`] to [`LARGEST`].
const CLASSES: usize = (LARGEST / SMALLEST).trailing_zeros() as usize + 1;
/// The capacity the lowest class holds idle at most, beside [`BOUND`].
const LOWEST_BOUND: usize = 64 << 20;
// A buffer beyond the top class is longer than half of `BOUND`, so the bound
// lets at most one of them wait.
const _: () = assert!(2 * LARGEST >= BOUND);

/// Upper bound on idle capacity in the process-wide byte pool and float shelf.
pub const fn idle_capacity_bytes() -> usize {
    LOWEST_BOUND + BOUND + LARGEST + scratch::SHELF_BOUND
}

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
    /// The capacity of every idle buffer that shares [`BOUND`] together (the
    /// classes between the lowest and the top one), the ones set aside among
    /// them.
    held: usize,
    /// The buffer above the top class that came back while another one was
    /// out, kept inside [`BOUND`] for the next take above the top class it
    /// fits; freed the moment none is out. Each is longer than half the
    /// bound, so one waits at most.
    over: Option<Vec<u8>>,
    /// The buffers above the top class handed out by any take and not back
    /// yet; a trim starts it again.
    out_over: usize,
}

impl Idle {
    /// One buffer above the top class fewer out, by a return or a refused
    /// take: where none is out then, the waiting one, for the caller to free
    /// once the lock is released.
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

/// The capacity a buffer of `len` bytes will retain. A decoded JPEG, PNG or
/// WebP frame, a pooled resize's output or a processor's batch of two or more
/// images' bytes under [`SMALLEST`] is the exception: it retains
/// [`SMALLEST`].
pub fn allocation_capacity(len: usize) -> usize {
    class_capacity(len).unwrap_or(len)
}

/// The class of a buffer, by its capacity: `None` unless the capacity is a
/// class's.
fn class_index(capacity: usize) -> Option<usize> {
    (capacity.is_power_of_two() && (SMALLEST..=LARGEST).contains(&capacity))
        .then(|| (capacity / SMALLEST).trailing_zeros() as usize)
}

/// The idle buffers a class keeps by a count of its own, outside [`BOUND`]:
/// the lowest class [`LOWEST_BOUND`] of capacity, the top class one buffer.
/// `None` for the classes between them, which share the bound.
const fn own_count(index: usize) -> Option<usize> {
    match index {
        0 => Some(LOWEST_BOUND / SMALLEST),
        _ if index + 1 == CLASSES => Some(1),
        _ => None,
    }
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
                over: None,
                out_over: 0,
            }),
        }
    }

    fn idle(&self) -> MutexGuard<'_, Idle> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A buffer of `len` bytes for a producer that writes every one of them.
    /// Its bytes are a previous request's (the [`SENTINEL`] in a debug
    /// build), zeros only when it is fresh or shorter than [`SMALLEST`].
    pub(crate) fn take(&self, len: usize) -> Vec<u8> {
        self.infallible(len, class_capacity(len), |capacity| vec![0u8; capacity])
    }

    /// [`Self::take`] with the lowest class as the floor: a length under
    /// [`SMALLEST`] is served from that class too and kept between requests,
    /// for a producer that takes such a length in every request. The buffer
    /// holds the class's capacity while it is out and is one of the class's
    /// idle buffers once it is back, outside [`BOUND`].
    pub(crate) fn take_kept(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len.max(SMALLEST));
        self.infallible(len, class, |capacity| vec![0u8; capacity])
    }

    /// [`Self::take_kept`] with a fresh buffer allocated plain, with the
    /// class's capacity, and cleared here over `len` alone. Asked zeroed, an
    /// allocator that clears a region it hands out again by giving its pages
    /// back has the producer fault each of them in anew.
    pub(crate) fn take_kept_plain(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len.max(SMALLEST));
        self.infallible(len, class, Vec::with_capacity)
    }

    /// The takes that end the process on a refused allocation, as before:
    /// `fresh` allocates a buffer of a class.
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

    /// [`Self::take`] for a producer that reports a refused allocation, with
    /// a fresh buffer reserved plain and cleared over `len` alone, as in
    /// [`Self::take_kept_plain`].
    pub(crate) fn try_take(&self, len: usize) -> Result<Vec<u8>, TryReserveError> {
        let reserved = |capacity| {
            let mut buf = Vec::new();
            buf.try_reserve_exact(capacity).map(|()| buf)
        };
        self.sized(len, class_capacity(len), reserved, zeroed)
    }

    /// A buffer of `len` zero bytes, for a producer that may leave some of
    /// them unwritten. A kept buffer is cleared here; a fresh one is the
    /// zeroed allocation the producer had without the pool, of the whole
    /// class as in [`Self::take`].
    pub(crate) fn take_zeroed(&self, len: usize) -> Vec<u8> {
        let class = class_capacity(len);
        let Some(mut buf) = self.kept_for(len, class) else {
            let mut buf = vec![0u8; class.unwrap_or(len)];
            buf.truncate(len);
            return buf;
        };
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    /// The buffer of the plain takes: `len` bytes out of `class` (the
    /// capacity of the class that serves it) or, with none, a buffer beyond
    /// the top class kept for it, else allocated.
    /// `fresh` allocates a buffer of a class, zeroed or empty with the class's
    /// capacity; `outside` a zeroed one of a length no class serves.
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
        // A fresh buffer is an allocation of the whole class. Zeroed, its
        // pages past `len` stay untouched and the ones below it are faulted
        // in by the producer's first write, once in the buffer's life; empty,
        // it is cleared below over `len` alone.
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
        let mut buf = self.kept_for(len, class).unwrap_or_default();
        buf.clear();
        // Empty, so nothing to zero: the producer writes what it appends.
        if let Err(refused) = buf.try_reserve_exact(class.unwrap_or(len)) {
            if len > LARGEST {
                self.refused_over();
            }
            return Err(refused);
        }
        Ok(buf)
    }

    /// The kept buffer a take of `len` bytes out of `class` (as in
    /// [`Self::sized`]) reads first: the class's idle one or, beyond the top
    /// class, the waiting one, the take counted out there.
    fn kept_for(&self, len: usize, class: Option<usize>) -> Option<Vec<u8>> {
        match class {
            Some(capacity) => self.kept(capacity),
            None if len > LARGEST => self.take_over(len),
            None => None,
        }
    }

    /// The idle buffer of the class of `capacity`, when it keeps one: the
    /// one that came back last or, where none came back since the last trim,
    /// one that trim set aside.
    fn kept(&self, capacity: usize) -> Option<Vec<u8>> {
        let index = (capacity / SMALLEST).trailing_zeros() as usize;
        let in_bound = own_count(index).is_none();
        let mut idle = self.idle();
        // Two arms, so that a take whose class holds a buffer runs what it
        // ran before a trim set buffers aside: the second list is read only
        // where the class holds none.
        let mut kept = idle.classes[index].pop();
        if kept.is_some() {
            if in_bound {
                idle.held -= capacity;
            }
        } else {
            kept = idle.aside[index].pop();
            if kept.is_some() && in_bound {
                idle.held -= capacity;
            }
        }
        kept
    }

    /// `buf` back for the next request: kept when it is a class's buffer and
    /// the bound has room (in the lowest and the top class, when the class
    /// holds fewer idle buffers than its own count), or a buffer beyond the
    /// top class while another such buffer is out and the bound has room;
    /// freed as before otherwise. Any buffer may be offered.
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
            // The top class stays out of the bound, where one of its buffers
            // would take the room of many smaller ones, and keeps a single
            // idle buffer, set aside or not: a second one would stand for a
            // whole period before a trim frees it. The lowest class stays
            // out too, where the short frames of a burst would take the room
            // of the longer buffers, and keeps its own count of them.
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

    /// A take [`Self::take_over`] counted out that its allocation refused,
    /// counted back as a return is: a buffer that came back meanwhile goes
    /// where none is out now.
    fn refused_over(&self) {
        let gone = self.idle().back_over();
        drop(gone);
    }

    /// `buf`, above the top class, back: kept while another such buffer is
    /// out and the bound has room for it; freed otherwise, and with it the
    /// waiting one when none is out.
    fn recycle_over(&self, buf: Vec<u8>) {
        let capacity = buf.capacity();
        // What is turned away is freed after the lock is released.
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

    /// Frees the idle buffers the call before this one set aside that no
    /// take needed since, sets the buffers idle now aside in their place and
    /// returns the bytes of capacity freed: 0 at the first call and whenever
    /// every buffer set aside was taken again, beside the waiting buffer
    /// beyond the top class, which a trim frees at once.
    pub(crate) fn trim_if_quiet(&self) -> usize {
        // The lock is held for moving the buffers' handles; the buffers are
        // freed after it is released.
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
                // The two lists change places with their room, so a buffer
                // that comes back behind this call allocates no entry.
                std::mem::swap(came_back, left);
            }
            stale
        };
        stale.iter().map(Vec::capacity).sum()
    }

    /// The capacity held in the bound and in the lowest class: every idle
    /// buffer but the top class's.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        let idle = self.idle();
        idle.held + (idle.classes[0].len() + idle.aside[0].len()) * SMALLEST
    }
}

/// [`BufferPool::take`] on the process's pool.
pub(crate) fn take(len: usize) -> Vec<u8> {
    shared().take(len)
}

/// [`BufferPool::take_kept`] on the process's pool.
pub(crate) fn take_kept(len: usize) -> Vec<u8> {
    shared().take_kept(len)
}

/// [`BufferPool::take_kept_plain`] on the process's pool.
pub(crate) fn take_kept_plain(len: usize) -> Vec<u8> {
    shared().take_kept_plain(len)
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
/// class or, beyond the top class, while another such buffer is out; freed
/// otherwise, or when the pool has no room.
pub fn recycle(buf: Vec<u8>) {
    shared().recycle(buf);
}

/// Frees what the process's pool holds idle and no request needed for a
/// whole period, for a host to call on a period. Each call sets the buffers
/// idle at that moment aside and frees the ones the call before it set aside
/// that no take needed since, the top class's one too, and at once a waiting
/// buffer beyond the top class; it returns the bytes of capacity freed, 0 at
/// the first call unless such a buffer waits. So behind a burst the pool comes
/// down to what the requests of the last period used, and a process at rest
/// gives back every idle buffer at the second call. A take of a pooled
/// length reads no clock and counts nothing for this: it takes a buffer set
/// aside only when its class holds none, where it would allocate otherwise.
/// A buffer a later, higher peak needs again is allocated fresh once. The
/// buffers set aside count in what the pool keeps (up to [`BOUND`] between
/// the lowest class and the top one, 64 MiB of the lowest and one buffer of
/// the top). A host that never calls this keeps the idle buffers for the
/// life of the process.
///
/// Two calls in a row are read as a period apart whoever makes them, so a
/// process calls this from one place: a second caller on a period of its own
/// would cut the period of the first short.
///
/// The same call trims the shelf of float buffers beside the pool by the
/// same rule (a float tensor given back on a thread that keeps none waits
/// there for the next take): the bytes it frees count in what this returns.
pub fn trim_if_quiet() -> usize {
    shared().trim_if_quiet() + scratch::trim_shelf_if_quiet()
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
/// wrapped as before, but for one beyond the top class, which comes back.
pub fn recycled_bytes(buf: Vec<u8>) -> Bytes {
    if class_index(buf.capacity()).is_none() && buf.capacity() <= LARGEST {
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

    /// Idle float storage can coexist with a full byte pool.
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
    fn a_buffer_beyond_the_top_class_is_kept_only_while_another_is_out() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let first = pool.take(len);
        let second = pool.take(len);
        let at = first.as_ptr();
        // It comes back while the second is out: kept, inside the bound.
        pool.recycle(first);
        assert_eq!(pool.held(), len);
        let again = pool.take(len);
        assert_eq!((again.as_ptr(), again.len()), (at, len));
        assert_eq!(pool.held(), 0);
        pool.recycle(again);
        assert_eq!(pool.held(), len);
        // The last one out frees every one kept.
        pool.recycle(second);
        assert_eq!(pool.held(), 0);
    }

    #[test]
    fn buffers_beyond_the_top_class_stay_inside_the_bound_and_go_at_a_trim() {
        let pool = BufferPool::new();
        let len = LARGEST + 1;
        let mut out: Vec<_> = (0..3).map(|_| pool.take(len)).collect();
        pool.recycle(out.pop().expect("three are out"));
        // A second one beside the first would pass the bound: freed.
        pool.recycle(out.pop().expect("two are out"));
        assert_eq!(pool.held(), len);
        // The trim frees it although one is still out.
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
        // The empty take is still out: the plain one waits for the next take.
        pool.recycle(plain);
        assert_eq!(pool.held(), len);
        let zeroed = pool.take_zeroed(len);
        assert_eq!((zeroed.as_ptr(), zeroed.len(), zeroed[0]), (at, len, 0));
        assert_eq!(pool.held(), 0);
        // The cleared take is still out: the empty one waits for the next.
        let (at, capacity) = (empty.as_ptr(), empty.capacity());
        pool.recycle(empty);
        assert_eq!(pool.held(), capacity);
        let again = pool.take_empty(len).expect("the waiting buffer holds it");
        assert_eq!((again.as_ptr(), again.len()), (at, 0));
        assert_eq!(pool.held(), 0);
        // The last one out frees the one that waits.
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
        // Freed as a plain vector, never offered back: it stays counted out.
        drop(lost);
        pool.recycle(back);
        assert_eq!(pool.held(), len);
        // The trim frees the waiting one and starts the count again: the next
        // one out is the only one, so it is freed when it comes back.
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
        // Neither refusal is out: the one take out is the last, so it is freed.
        pool.recycle(out);
        assert_eq!(pool.held(), 0);
        // One comes back while a take is still allocating, so it waits; the
        // refusal of that allocation leaves none out, so it goes.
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

    /// A fresh fallible take holds its class's capacity, so it goes back to
    /// the pool and serves the next take of the class unfilled; a length
    /// outside the pooled range is a zeroed allocation of that length.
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
        // The largest class the bound counts, and the shortest: the lowest
        // class keeps a count of its own.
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
        // A second one that comes back while the first is idle is freed.
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.idle().classes[CLASSES - 1].len(), 1);
        // The classes that share the bound keep the whole of it beside that
        // buffer: the shortest of them here, the lowest class keeps a count
        // of its own.
        let short = 2 * SMALLEST;
        for _ in 0..BOUND / short {
            pool.recycle(Vec::with_capacity(short));
        }
        assert_eq!(pool.idle().classes[1].len(), BOUND / short);
    }

    /// The lowest class keeps its own count of idle buffers, the ones set
    /// aside among them: one more that comes back is freed, and a take makes
    /// its room.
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
        // The ones no take needed since the first trim are freed as before.
        assert_eq!(pool.trim_if_quiet(), LOWEST_BOUND - SMALLEST);
        assert_eq!(pool.held(), SMALLEST);
    }

    /// A full lowest class takes no room from the longer buffers, and a full
    /// bound none from the lowest class: each keeps its whole beside the
    /// other.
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
        // One more of either is turned away.
        pool.recycle(Vec::with_capacity(class));
        pool.recycle(Vec::with_capacity(SMALLEST));
        assert_eq!(pool.held(), BOUND + LOWEST_BOUND);
        // And the other way around: the bound full first.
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
        // The shortest class the bound counts: the lowest class keeps a
        // count of its own.
        let short = 2 * SMALLEST;
        for _ in 0..BOUND / class {
            pool.recycle(Vec::with_capacity(class));
        }
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.trim_if_quiet(), 0);
        // Set aside, they still fill the bound and the top class.
        assert_eq!(pool.held(), BOUND);
        pool.recycle(Vec::with_capacity(short));
        pool.recycle(Vec::with_capacity(LARGEST));
        assert_eq!(pool.held(), BOUND);
        assert!(pool.idle().classes.iter().all(Vec::is_empty));
        // A take of one makes its room.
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
            // The 4 MiB class of a 3 MiB buffer, whatever the floor.
            assert_eq!(MINE.held(), 4 << 20);
            let again = take(1024 * 1024 * 3);
            assert_eq!(again.as_ptr(), address);
            let wide = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(1024, 1024);
            recycle_image(DynamicImage::ImageRgb16(wide));
            assert_eq!(MINE.held(), 0);
        });
    }

    /// A kept take serves a length under the floor from the lowest class at
    /// the length asked, and that buffer comes back to the pool; a plain take
    /// of the same length is allocated as before, and a length in the range
    /// takes its own class from either.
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
}
