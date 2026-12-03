//! In-flight request bookkeeping for the priority scheduler.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_auth::RequestId;
use tokio_util::sync::CancellationToken;

use super::Class;

/// Tracks a single admitted request from admission until its response body
/// finishes draining (or the scheduler preempts it).
///
/// The central race resolver is `first_byte_at`: it encodes three states
/// in one `AtomicU64`, using a sentinel for "preempted" so that the
/// admission side and the body-wrapping side can resolve their race with a
/// single compare-and-swap each.
///
/// State encoding for `first_byte_at`:
///
/// | Value         | Meaning                                                   |
/// |---------------|-----------------------------------------------------------|
/// | `0`           | No first-byte emitted yet and not preempted (initial)     |
/// | `u64::MAX`    | Scheduler preempted this request before TTFT (sentinel)   |
/// | anything else | Millis-since-admit of the first response byte (TTFT)      |
///
/// `try_mark_first_byte` clamps `now_ms` to `[1, u64::MAX - 1]` so a
/// TTFT measurement can never collide with either the unset state or
/// the preempt sentinel.
#[derive(Debug)]
pub struct InflightHandle {
    class: Class,
    request_id: RequestId,
    /// When this request was admitted. Used as the preemption victim
    /// tiebreaker (prefer the most-recently-admitted within a class, to
    /// waste the least upstream work) and as the epoch for TTFT.
    admitted_at: Instant,
    first_byte_at: AtomicU64,
    /// Scheduler-owned cancellation token, fired by `try_mark_preempted`'s
    /// caller when this request is chosen as a preemption victim. Handed
    /// to the handler via [`super::SchedulerPermit::cancel_token`] (which
    /// the admission middleware inserts into request extensions) so the
    /// handler can `select!` against it and unwind. Distinct from the
    /// client-disconnect token `admit` waits on during queueing.
    cancel: CancellationToken,
    /// Whether the scheduler still counts this request among its class's
    /// requests ahead of their first byte. See [`Self::leave_ahead_count`].
    counted_ahead: AtomicBool,
}

impl InflightHandle {
    /// Sentinel stored in `first_byte_at` once the scheduler has selected
    /// this request for preemption.
    const PREEMPTED_SENTINEL: u64 = u64::MAX;

    /// Construct a handle for a freshly admitted request. The scheduler
    /// inserts the resulting `Arc<Self>` into its inflight registry, keyed
    /// by `request_id`, so per-class iteration (preemption, metrics)
    /// can find it.
    pub fn new(class: Class, request_id: RequestId) -> Self {
        Self {
            class,
            request_id,
            admitted_at: Instant::now(),
            first_byte_at: AtomicU64::new(0),
            cancel: CancellationToken::new(),
            counted_ahead: AtomicBool::new(true),
        }
    }

    /// Class this admission consumed a slot under.
    pub fn class(&self) -> Class {
        self.class
    }

    /// Request id this handle tracks (registry key).
    pub fn request_id(&self) -> &RequestId {
        &self.request_id
    }

    /// When this request was admitted (preemption tiebreaker + TTFT epoch).
    pub fn admitted_at(&self) -> Instant {
        self.admitted_at
    }

    /// Clone of the scheduler-owned cancel token for this request.
    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Fire the scheduler-owned cancel token. Called only after a
    /// successful [`Self::try_mark_preempted`], so a handler is never asked to
    /// unwind a request that has already started streaming output.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Whether this request is still a valid preemption victim: it has
    /// neither emitted its first byte nor already been preempted (both
    /// move `first_byte_at` off `0`). A single `Acquire` load.
    pub fn is_preemptible(&self) -> bool {
        self.first_byte_at.load(Ordering::Acquire) == 0
    }

    /// Attempt to mark this request as preempted. Returns `true` on the
    /// first successful CAS; subsequent calls (or any call after TTFT was
    /// marked) return `false`.
    ///
    /// The caller fires the cancellation token only after a `true` return,
    /// so preemption never races with a response that already started
    /// streaming bytes to the client.
    pub fn try_mark_preempted(&self) -> bool {
        self.first_byte_at
            .compare_exchange(
                0,
                Self::PREEMPTED_SENTINEL,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Attempt to mark the first response byte at `now_ms` millis-since-
    /// admit. Returns `true` on the first successful CAS; subsequent calls
    /// (or any call after preemption was marked) return `false`.
    ///
    /// `now_ms` is clamped to `[1, PREEMPTED_SENTINEL - 1]`. The upper
    /// bound avoids colliding with the preempt sentinel; the lower bound
    /// avoids colliding with the "unset" state (`0`), which would let a
    /// subsequent `try_mark_preempted` succeed even though TTFT has
    /// already happened.
    ///
    /// The scheduler takes a request out of its count of requests ahead
    /// of their first byte in
    /// [`super::SchedulerPermit::try_mark_first_byte`], not here: a mark
    /// made on the handle alone leaves the request counted until its
    /// release, so the victim search still reads its class, where it
    /// passes this request once and never picks it.
    pub fn try_mark_first_byte(&self, now_ms: u64) -> bool {
        let value = now_ms.clamp(1, Self::PREEMPTED_SENTINEL - 1);
        self.first_byte_at
            .compare_exchange(0, value, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Take this request out of the scheduler's count of requests ahead of
    /// their first byte. `true` for the first caller alone, so the count
    /// drops once whether the first-byte mark, a preemption or the release
    /// comes first.
    pub(super) fn leave_ahead_count(&self) -> bool {
        self.counted_ahead.swap(false, Ordering::AcqRel)
    }

    /// Test-only raw read of the underlying atomic. Production callers
    /// should compare against the sentinel via the type's API rather than
    /// reading the raw value.
    #[cfg(test)]
    fn first_byte_at_raw(&self, ord: Ordering) -> u64 {
        self.first_byte_at.load(ord)
    }
}

/// Ends a chain of places.
const NO_PLACE: usize = usize::MAX;

/// The in-flight handles of one class in the order they were admitted.
///
/// A handle sits in a place (an index into `places`) from its registration
/// to its release. The places are linked both ways in admission order and
/// `newest` heads the order. The handles [`Self::newest_kept`] passes are
/// cut off the order in one step: they keep their places, linked to each
/// other alone, until their release. A place a handle leaves joins the
/// free chain, where the next registration takes it. So the structure
/// holds at most one place per request the class had in flight at its
/// busiest.
#[derive(Debug)]
pub(super) struct AdmissionOrder {
    places: Vec<Place>,
    /// The place admitted last among those still in the order.
    newest: usize,
    /// Head of the free chain, linked through `older`.
    free: usize,
}

#[derive(Debug)]
struct Place {
    /// `None` while the place is free.
    handle: Option<Arc<InflightHandle>>,
    older: usize,
    newer: usize,
}

impl AdmissionOrder {
    pub(super) const fn new() -> Self {
        Self {
            places: Vec::new(),
            newest: NO_PLACE,
            free: NO_PLACE,
        }
    }

    /// Register `handle` as the newest of its class and return its place.
    pub(super) fn push(&mut self, handle: Arc<InflightHandle>) -> usize {
        let entry = Place {
            handle: Some(handle),
            older: self.newest,
            newer: NO_PLACE,
        };
        let place = match self.places.get_mut(self.free) {
            Some(freed) => {
                let place = self.free;
                self.free = freed.older;
                *freed = entry;
                place
            }
            None => {
                self.places.push(entry);
                self.places.len() - 1
            }
        };
        if let Some(previous) = self.places.get_mut(self.newest) {
            previous.newer = place;
        }
        self.newest = place;
        place
    }

    /// Release `place` if it holds `handle`; any other place is left as it
    /// is.
    pub(super) fn remove(&mut self, place: usize, handle: &InflightHandle) {
        let holds = |held: &Arc<InflightHandle>| std::ptr::eq(Arc::as_ptr(held), handle);
        let held = self.places.get(place).and_then(|live| live.handle.as_ref());
        if held.is_some_and(holds) {
            self.unlink(place);
        }
    }

    /// The newest handle `keep` accepts. The newer handles, which `keep`
    /// refused, leave the order here in one cut, so no later call passes
    /// them again: the caller refuses only a handle it can never accept
    /// later. They keep their places until their release.
    pub(super) fn newest_kept(
        &mut self,
        mut keep: impl FnMut(&InflightHandle) -> bool,
    ) -> Option<&Arc<InflightHandle>> {
        let mut kept = self.newest;
        let mut last_refused = NO_PLACE;
        while let Some(live) = self.places.get(kept) {
            if live.handle.as_deref().is_some_and(&mut keep) {
                break;
            }
            last_refused = kept;
            kept = live.older;
        }
        if let Some(refused) = self.places.get_mut(last_refused) {
            refused.older = NO_PLACE;
            if let Some(live) = self.places.get_mut(kept) {
                live.newer = NO_PLACE;
            }
            self.newest = kept;
        }
        self.newest_handle()
    }

    fn newest_handle(&self) -> Option<&Arc<InflightHandle>> {
        self.places.get(self.newest)?.handle.as_ref()
    }

    /// Take `place` out of its chain and onto the free chain.
    fn unlink(&mut self, place: usize) {
        let Some(freed) = self.places.get_mut(place) else {
            return;
        };
        freed.handle = None;
        let (older, newer) = (freed.older, freed.newer);
        freed.older = self.free;
        self.free = place;
        match self.places.get_mut(newer) {
            Some(next) => next.older = older,
            // The head of the order. The head of a run `newest_kept` cut off
            // has no newer place either and leaves `newest` as it is.
            None if self.newest == place => self.newest = older,
            None => {}
        }
        if let Some(previous) = self.places.get_mut(older) {
            previous.newer = newer;
        }
    }

    /// The handles the order holds, from the one admitted last to the
    /// oldest. The cases read the order by it.
    #[cfg(test)]
    pub(super) fn newest_first(&self) -> impl Iterator<Item = &Arc<InflightHandle>> + '_ {
        let mut place = self.newest;
        std::iter::from_fn(move || {
            let live = self.places.get(place)?;
            place = live.older;
            live.handle.as_ref()
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/inflight/tests.rs"]
mod tests;
