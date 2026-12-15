use std::time::{Duration, Instant};

use parking_lot::Mutex;
use smg_auth::RequestId;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::{engine::SchedulerPermit, Class};
use crate::middleware::fifo::Fifo;

/// `admit` returns rejections directly. Only a permit crosses the oneshot, and `request_id`
/// identifies the inflight handle after dequeue.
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

/// The trait hides queue discipline from the scheduler. Admission and dispatch on slot release
/// contend for the queue, so methods are synchronous and the FIFO uses `parking_lot::Mutex`.
pub trait ClassQueue: Send + Sync {
    /// Append and return a ticket for [`ClassQueue::leave`], or `Err(waiter)` at the limit
    /// so the caller can return HTTP 429.
    fn try_enqueue(&self, waiter: Waiter) -> Result<u64, Waiter>;

    /// Pop the next waiter, or `None` when empty.
    fn pop_eligible(&self) -> Option<Waiter>;

    /// Elapsed wait of the head for starvation checks, or `None` if empty.
    fn head_age(&self) -> Option<Duration>;

    /// Count each waiter until it leaves or is popped.
    fn depth(&self) -> usize;

    /// Configured maximum depth (the queue-size limit), for metrics.
    fn capacity(&self) -> usize;

    /// If admission ends unsuccessfully, remove the waiter wherever it still sits so depth
    /// falls immediately. Ignore tickets already popped.
    fn leave(&self, ticket: u64);

    /// Discard the entire cancelled prefix under one lock, stopping at the first live waiter
    /// or an empty queue. This covers the gap between cancellation and [`ClassQueue::leave`].
    fn drop_cancelled_head(&self);
}

/// First-in, first-out per-class queue with a fixed maximum depth.
pub struct FifoClassQueue {
    fifo: Mutex<Fifo<Waiter>>,
    max: usize,
}

impl FifoClassQueue {
    pub fn new(max: usize) -> Self {
        Self {
            fifo: Mutex::new(Fifo::with_capacity(max.min(64))),
            max,
        }
    }

    /// The places the queue holds, the empty ones among them.
    #[cfg(test)]
    fn places(&self) -> usize {
        self.fifo.lock().places().len()
    }
}

impl ClassQueue for FifoClassQueue {
    fn try_enqueue(&self, waiter: Waiter) -> Result<u64, Waiter> {
        let mut fifo = self.fifo.lock();
        if fifo.waiting() >= self.max {
            return Err(waiter);
        }
        Ok(fifo.push(waiter))
    }

    fn pop_eligible(&self) -> Option<Waiter> {
        self.fifo.lock().pop().map(|(_, waiter)| waiter)
    }

    fn head_age(&self) -> Option<Duration> {
        let fifo = self.fifo.lock();
        let (_, head) = fifo.front()?;
        Some(head.queued_at.elapsed())
    }

    fn depth(&self) -> usize {
        self.fifo.lock().waiting()
    }

    fn capacity(&self) -> usize {
        self.max
    }

    fn leave(&self, ticket: u64) {
        let mut fifo = self.fifo.lock();
        if let Ok(at) = fifo
            .places()
            .binary_search_by_key(&ticket, |(ticket, _)| *ticket)
        {
            fifo.leave_at(at);
        }
    }

    fn drop_cancelled_head(&self) {
        let mut fifo = self.fifo.lock();
        while fifo
            .front()
            .is_some_and(|(_, head)| head.cancel.is_cancelled())
        {
            fifo.pop();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/queue/tests.rs"]
mod tests;
