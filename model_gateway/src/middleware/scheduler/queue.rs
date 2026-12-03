//! Per-class waiter queue used by [`super::engine`] to hold admission
//! candidates while their class is at capacity.

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_auth::RequestId;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::{engine::SchedulerPermit, Class};

/// A request waiting for admission in a class queue.
///
/// Carries the class lane to admit under, the wait-start instant (used
/// by the dispatcher's starvation override), the request id (carried
/// so admit can build the inflight handle after dequeue), the
/// cancellation token the client owns (a waiter whose token has fired
/// is dropped at the head, never admitted, in the time before its
/// guard takes it out of the queue), and the oneshot the dispatcher
/// uses to hand back the [`SchedulerPermit`] when this waiter is
/// admitted. Rejections (queue full, queue timeout, client cancelled)
/// are returned synchronously from `admit` and never go through the
/// channel, so this carries only the success case.
#[derive(Debug)]
pub struct Waiter {
    pub class: Class,
    pub queued_at: Instant,
    pub cancel: CancellationToken,
    pub request_id: RequestId,
    pub permit_tx: oneshot::Sender<SchedulerPermit>,
}

impl Waiter {
    pub fn new(
        class: Class,
        cancel: CancellationToken,
        request_id: RequestId,
        permit_tx: oneshot::Sender<SchedulerPermit>,
    ) -> Self {
        Self {
            class,
            queued_at: Instant::now(),
            cancel,
            request_id,
            permit_tx,
        }
    }
}

/// Per-class waiter queue.
///
/// Implemented as a trait so the v1 FIFO impl can be swapped for a
/// per-tenant fair-queue implementation without touching the scheduler.
/// All methods are sync; the queue is a contention point on slot release
/// and admission, so it uses `parking_lot::Mutex` rather than an async
/// mutex.
pub trait ClassQueue: Send + Sync {
    /// Append a waiter and return its ticket, the handle
    /// [`ClassQueue::leave`] takes. Returns `Err(waiter)` when the queue
    /// is at its configured limit so the caller can convert the rejection
    /// into a 429 response.
    fn try_enqueue(&self, waiter: Waiter) -> Result<u64, Waiter>;

    /// Pop the next waiter, or `None` when empty.
    fn pop_eligible(&self) -> Option<Waiter>;

    /// Wall-clock age of the head waiter (used by the dispatcher's
    /// starvation override). `None` when empty.
    fn head_age(&self) -> Option<Duration>;

    /// Current depth: the waiters that still wait. A waiter counts until
    /// it is popped or leaves.
    fn depth(&self) -> usize;

    /// Configured maximum depth (the queue-size limit), for metrics.
    fn capacity(&self) -> usize;

    /// Take the waiter of `ticket` out of the queue if it still waits
    /// there: its wait ended without an admission (the client walked
    /// away, the queue timeout fired). The depth falls at once, wherever
    /// the waiter stands; the ticket of a waiter that was already popped
    /// is ignored.
    fn leave(&self, ticket: u64);

    /// Drain any leading run of waiters whose cancel token has fired
    /// and that have not left yet (a wait that ends takes its waiter
    /// out by [`ClassQueue::leave`]; this covers the time between the
    /// token and that leave). One call removes every consecutive
    /// cancelled head in a single lock acquisition; the first
    /// non-cancelled or empty position stops the scan.
    fn drop_cancelled_head(&self);
}

/// First-in, first-out per-class queue with a fixed maximum depth.
pub struct FifoClassQueue {
    fifo: Mutex<Fifo>,
    max: usize,
}

/// The places of a queue, in ticket order. A waiter that leaves empties
/// its place where it stands, so the places behind it do not shift. An
/// empty place is dropped when it reaches the head or when the empty
/// places outnumber the waiting ones: every place is dropped once, the
/// head is never empty and the queue holds at most twice its waiters.
struct Fifo {
    places: VecDeque<(u64, Option<Waiter>)>,
    waiting: usize,
    next_ticket: u64,
}

impl Fifo {
    fn pop(&mut self) -> Option<Waiter> {
        let waiter = self.places.pop_front()?.1?;
        self.waiting -= 1;
        self.settle();
        Some(waiter)
    }

    /// Drop the empty places a pop or a leave may have left over.
    fn settle(&mut self) {
        if self.places.len() > 2 * self.waiting {
            self.places.retain(|(_, waiter)| waiter.is_some());
        }
        while self
            .places
            .front()
            .is_some_and(|(_, waiter)| waiter.is_none())
        {
            self.places.pop_front();
        }
    }
}

impl FifoClassQueue {
    pub fn new(max: usize) -> Self {
        Self {
            fifo: Mutex::new(Fifo {
                places: VecDeque::with_capacity(max.min(64)),
                waiting: 0,
                next_ticket: 0,
            }),
            max,
        }
    }

    /// The places the queue holds, the empty ones among them.
    #[cfg(test)]
    fn places(&self) -> usize {
        self.fifo.lock().places.len()
    }
}

impl ClassQueue for FifoClassQueue {
    fn try_enqueue(&self, waiter: Waiter) -> Result<u64, Waiter> {
        let mut fifo = self.fifo.lock();
        if fifo.waiting >= self.max {
            return Err(waiter);
        }
        let ticket = fifo.next_ticket;
        fifo.next_ticket += 1;
        fifo.places.push_back((ticket, Some(waiter)));
        fifo.waiting += 1;
        Ok(ticket)
    }

    fn pop_eligible(&self) -> Option<Waiter> {
        self.fifo.lock().pop()
    }

    fn head_age(&self) -> Option<Duration> {
        let fifo = self.fifo.lock();
        let (_, head) = fifo.places.front()?;
        head.as_ref().map(|waiter| waiter.queued_at.elapsed())
    }

    fn depth(&self) -> usize {
        self.fifo.lock().waiting
    }

    fn capacity(&self) -> usize {
        self.max
    }

    fn leave(&self, ticket: u64) {
        let mut fifo = self.fifo.lock();
        let left = fifo
            .places
            .binary_search_by_key(&ticket, |(ticket, _)| *ticket)
            .ok()
            .and_then(|at| fifo.places.get_mut(at))
            .and_then(|(_, place)| place.take());
        if left.is_some() {
            fifo.waiting -= 1;
            fifo.settle();
        }
    }

    fn drop_cancelled_head(&self) {
        let mut fifo = self.fifo.lock();
        while fifo.places.front().is_some_and(|(_, head)| {
            head.as_ref()
                .is_some_and(|waiter| waiter.cancel.is_cancelled())
        }) {
            fifo.pop();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/queue/tests.rs"]
mod tests;
