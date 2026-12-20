use std::collections::VecDeque;

#[cfg(test)]
thread_local! {
    pub(super) static SETTLED_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A waiter that leaves empties its place, so places behind it do not shift; empty places are
/// dropped at the head or once they outnumber the waiting ones.
pub(super) struct Fifo<W> {
    places: VecDeque<(u64, Option<W>)>,
    empty: usize,
    next_ticket: u64,
}

impl<W> Fifo<W> {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            places: VecDeque::with_capacity(capacity),
            empty: 0,
            next_ticket: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, waiter: W) -> u64 {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.places.push_back((ticket, Some(waiter)));
        ticket
    }

    #[inline]
    pub(super) fn pop(&mut self) -> Option<(u64, W)> {
        let (ticket, waiter) = self.places.pop_front()?;
        let Some(waiter) = waiter else {
            self.empty = self.empty.saturating_sub(1);
            return None;
        };
        if self.empty != 0 {
            self.settle();
        }
        Some((ticket, waiter))
    }

    #[inline]
    pub(super) fn front(&self) -> Option<(u64, &W)> {
        let (ticket, waiter) = self.places.front()?;
        waiter.as_ref().map(|waiter| (*ticket, waiter))
    }

    #[inline]
    pub(super) fn waiting(&self) -> usize {
        self.places.len() - self.empty
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// The places in ticket order, the empty ones among them.
    #[inline]
    pub(super) fn places(&self) -> &VecDeque<(u64, Option<W>)> {
        &self.places
    }

    #[inline]
    pub(super) fn leave_at(&mut self, at: usize) -> Option<W> {
        let left = self.places.get_mut(at)?.1.take()?;
        self.empty += 1;
        self.settle();
        Some(left)
    }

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
