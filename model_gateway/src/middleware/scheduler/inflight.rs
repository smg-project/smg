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

/// In `first_byte_at` only the transition from zero (pending) can succeed; `u64::MAX` means
/// preempted, other nonzero values are TTFT in ms since admission.
#[derive(Debug)]
pub struct InflightHandle {
    class: Class,
    request_id: RequestId,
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

    /// Formats the request's class and id as the `Debug` of `owner`, such as its permit.
    pub(super) fn fmt_as(&self, owner: &str, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(owner)
            .field("class", &self.class)
            .field("request_id", &self.request_id)
            .finish()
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

    /// Returns whether the request can still be preempted: neither its first byte nor a
    /// preemption has been marked.
    pub fn is_preemptible(&self) -> bool {
        self.first_byte_at.load(Ordering::Acquire) == 0
    }

    /// Never roll back the mark, since a first byte could arrive concurrently.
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

    /// Pass milliseconds since admission; use [`super::SchedulerPermit::try_mark_first_byte`] to
    /// update the count too.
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

    #[cfg(test)]
    fn first_byte_at_raw(&self, ord: Ordering) -> u64 {
        self.first_byte_at.load(ord)
    }
}

const NO_PLACE: usize = usize::MAX;

#[derive(Debug)]
pub(super) struct AdmissionOrder {
    places: Vec<Place>,
    newest: usize,
    /// Head of the free chain, linked through `older`.
    free: usize,
}

#[derive(Debug)]
struct Place {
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
