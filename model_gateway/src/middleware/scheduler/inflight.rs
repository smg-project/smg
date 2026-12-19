use std::{
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_auth::RequestId;
use tokio_util::sync::CancellationToken;

use super::Class;

/// `first_byte_at` settles the race between preemption and the first data frame with one
/// CAS per contender. Only the transition from zero (pending) can succeed. `u64::MAX`
/// means preempted. Other nonzero values are TTFT in milliseconds since admission,
/// clamped to `1..=u64::MAX - 1` to avoid both sentinels.
#[derive(Debug)]
pub struct InflightHandle {
    class: Class,
    request_id: RequestId,
    /// TTFT starts here. Victim selection uses admission order, independent of this instant.
    admitted_at: Instant,
    first_byte_at: AtomicU64,
    /// Scheduler preemption token, distinct from the client cancellation token `admit` waits on.
    cancel: CancellationToken,
    counted_ahead: AtomicBool,
}

impl InflightHandle {
    const PREEMPTED_SENTINEL: u64 = u64::MAX;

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

    pub fn class(&self) -> Class {
        self.class
    }

    pub fn request_id(&self) -> &RequestId {
        &self.request_id
    }

    pub fn admitted_at(&self) -> Instant {
        self.admitted_at
    }

    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Call only if your [`Self::try_mark_preempted`] returned `true`, so a request that
    /// already started streaming won't be cancelled.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Eligible until either the first byte or preemption wins.
    pub fn is_preemptible(&self) -> bool {
        self.first_byte_at.load(Ordering::Acquire) == 0
    }

    /// Returns `true` only for the winning CAS. Never roll back the mark, since a first byte
    /// could arrive concurrently. See [`Self::cancel`].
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

    /// Pass milliseconds since admission. Returns `true` only if this call wins the race.
    /// A successful direct mark leaves the request counted until release. Victim search may
    /// visit it once but cannot select it. Use [`super::SchedulerPermit::try_mark_first_byte`]
    /// to update the count too.
    pub fn try_mark_first_byte(&self, now_ms: u64) -> bool {
        let value = now_ms.clamp(1, Self::PREEMPTED_SENTINEL - 1);
        self.first_byte_at
            .compare_exchange(0, value, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Only the first call decrements the class's count in `ahead_of_first_byte`, whether
    /// the first byte is marked through the permit, the request is preempted or it is released.
    pub(super) fn leave_ahead_count(&self, ahead_of_first_byte: &[AtomicU32; 4]) {
        if self.counted_ahead.swap(false, Ordering::AcqRel) {
            ahead_of_first_byte[self.class as usize].fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Production code should use the handle's methods to interpret the sentinels.
    #[cfg(test)]
    fn first_byte_at_raw(&self, ord: Ordering) -> u64 {
        self.first_byte_at.load(ord)
    }
}

/// Ends a chain of places.
const NO_PLACE: usize = usize::MAX;

/// One doubly linked admission order per class, newest first. A handle keeps its index
/// until release, even when [`Self::newest_kept`] detaches a run into a separate chain.
/// Reusing released places bounds the vector length by peak class inflight count.
#[derive(Debug)]
pub(super) struct AdmissionOrder {
    places: Vec<Place>,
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

    /// Release `place` only if it still holds this exact handle.
    pub(super) fn remove(&mut self, place: usize, handle: &InflightHandle) {
        let holds = |held: &Arc<InflightHandle>| std::ptr::eq(Arc::as_ptr(held), handle);
        let held = self.places.get(place).and_then(|live| live.handle.as_ref());
        if held.is_some_and(holds) {
            self.unlink(place);
        }
    }

    /// Return the newest accepted handle. Reject only permanently ineligible handles because
    /// the rejected prefix is detached in one cut and never searched again.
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
            // A detached chain's head also lacks a newer place and must not move `newest`.
            None if self.newest == place => self.newest = older,
            None => {}
        }
        if let Some(previous) = self.places.get_mut(older) {
            previous.newer = newer;
        }
    }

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
