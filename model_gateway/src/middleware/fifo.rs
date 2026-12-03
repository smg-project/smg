//! The places of a waiter queue, shared by the admission queues of the
//! middleware: the class queues of the scheduler and the token bucket.

use std::collections::VecDeque;

#[cfg(test)]
thread_local! {
    /// Places `Fifo::settle` passed over on this thread while it dropped the
    /// empty ones from the middle of a queue, for the tests that count them.
    pub(super) static SETTLED_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The places of a queue, in ticket order. A waiter that leaves empties
/// its place where it stands, so the places behind it do not shift. An
/// empty place is dropped when it reaches the head or when the empty
/// places outnumber the waiting ones: every place is dropped once, the
/// head is never empty and the queue holds at most twice its waiters.
pub(super) struct Fifo<W> {
    places: VecDeque<(u64, Option<W>)>,
    /// The empty places among them. While there is none, a pop has nothing
    /// to settle.
    empty: usize,
    next_ticket: u64,
}

impl<W> Fifo<W> {
    /// An empty queue with room for `capacity` places.
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            places: VecDeque::with_capacity(capacity),
            empty: 0,
            next_ticket: 0,
        }
    }

    /// Queue `waiter` behind every other and hand back its ticket.
    #[inline]
    pub(super) fn push(&mut self, waiter: W) -> u64 {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.places.push_back((ticket, Some(waiter)));
        ticket
    }

    /// Take the oldest waiter out, with its ticket.
    #[inline]
    pub(super) fn pop(&mut self) -> Option<(u64, W)> {
        let (ticket, waiter) = self.places.pop_front()?;
        let Some(waiter) = waiter else {
            // The head is never empty; a place that was is counted out.
            self.empty = self.empty.saturating_sub(1);
            return None;
        };
        if self.empty != 0 {
            self.settle();
        }
        Some((ticket, waiter))
    }

    /// The oldest waiter and its ticket.
    #[inline]
    pub(super) fn front(&self) -> Option<(u64, &W)> {
        let (ticket, waiter) = self.places.front()?;
        waiter.as_ref().map(|waiter| (*ticket, waiter))
    }

    /// The waiters in the queue.
    #[inline]
    pub(super) fn waiting(&self) -> usize {
        self.places.len() - self.empty
    }

    /// Whether no waiter is in the queue.
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// The places in ticket order, the empty ones among them: what a search
    /// for the place of a ticket reads.
    #[inline]
    pub(super) fn places(&self) -> &VecDeque<(u64, Option<W>)> {
        &self.places
    }

    /// Empty the place at `at` and hand back the waiter that stood there.
    /// `None`, and nothing changes, where the place is empty already or
    /// there is no such place.
    #[inline]
    pub(super) fn leave_at(&mut self, at: usize) -> Option<W> {
        let left = self.places.get_mut(at)?.1.take()?;
        self.empty += 1;
        self.settle();
        Some(left)
    }

    /// Drop the empty places a leave left over: every one of them once they
    /// outnumber the waiting ones, else those that reached the head.
    fn settle(&mut self) {
        if 2 * self.empty > self.places.len() {
            #[cfg(test)]
            SETTLED_PLACES.set(SETTLED_PLACES.get() + self.places.len());
            self.places.retain(|(_, waiter)| waiter.is_some());
            self.empty = 0;
            return;
        }
        while self
            .places
            .front()
            .is_some_and(|(_, waiter)| waiter.is_none())
        {
            self.places.pop_front();
            self.empty -= 1;
        }
    }
}
