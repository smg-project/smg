use std::time::{Duration, Instant};

use parking_lot::Mutex;
use smg_auth::RequestId;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::Class;
use crate::middleware::fifo::Fifo;

/// A request waiting in a class queue; only a granted permit `P` is sent on `permit_tx`, since
/// `admit` returns rejections directly.
#[derive(Debug)]
pub struct Waiter<P> {
    pub class: Class,
    pub queued_at: Instant,
    pub cancel: CancellationToken,
    pub request_id: RequestId,
    pub permit_tx: oneshot::Sender<P>,
}

impl<P> Waiter<P> {
    pub fn new(
        class: Class,
        cancel: CancellationToken,
        request_id: RequestId,
        permit_tx: oneshot::Sender<P>,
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
pub trait ClassQueue<P>: Send + Sync {
    /// Append and return a ticket for [`ClassQueue::leave`], or `Err(waiter)` at the limit so the
    /// caller can return HTTP 429.
    fn try_enqueue(&self, waiter: Waiter<P>) -> Result<u64, Waiter<P>>;

    /// Pop the next waiter, or `None` when empty.
    fn pop_eligible(&self) -> Option<Waiter<P>>;

    /// Elapsed wait of the head for starvation checks, or `None` if empty.
    fn head_age(&self) -> Option<Duration>;

    /// The number of waiters in the queue, each counted until it leaves or is popped.
    fn depth(&self) -> usize;

    /// Configured maximum depth (the queue-size limit), for metrics.
    fn capacity(&self) -> usize;

    /// If admission ends unsuccessfully, remove the waiter wherever it still sits so depth
    /// falls immediately. Ignore tickets already popped.
    fn leave(&self, ticket: u64);

    /// Drop every cancelled waiter at the head, covering the gap between cancellation and
    /// [`ClassQueue::leave`].
    fn drop_cancelled_head(&self);
}

/// First-in, first-out per-class queue with a fixed maximum depth.
pub struct FifoClassQueue<P> {
    fifo: Mutex<Fifo<Waiter<P>>>,
    max: usize,
}

impl<P> FifoClassQueue<P> {
    pub fn new(max: usize) -> Self {
        Self {
            fifo: Mutex::new(Fifo::with_capacity(max.min(64))),
            max,
        }
    }

    #[cfg(test)]
    fn places(&self) -> usize {
        self.fifo.lock().places().len()
    }
}

impl<P: Send> ClassQueue<P> for FifoClassQueue<P> {
    fn try_enqueue(&self, waiter: Waiter<P>) -> Result<u64, Waiter<P>> {
        let mut fifo = self.fifo.lock();
        if fifo.waiting() >= self.max {
            return Err(waiter);
        }
        Ok(fifo.push(waiter))
    }

    fn pop_eligible(&self) -> Option<Waiter<P>> {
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
