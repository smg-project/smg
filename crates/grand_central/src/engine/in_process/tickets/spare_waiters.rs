use std::sync::Arc;

use super::Waiter;

const MOST: usize = 64;

#[derive(Debug, Default)]
pub(super) struct SpareWaiters(Vec<Arc<Waiter>>);

impl SpareWaiters {
    /// Keeps `waiter` only if nothing else holds it, as a host's wait or hint may.
    pub(super) fn keep(&mut self, mut waiter: Arc<Waiter>) {
        if self.0.len() < MOST && Arc::get_mut(&mut waiter).is_some() {
            self.0.push(waiter);
        }
    }

    pub(super) fn take(&mut self, waiter: Waiter) -> Arc<Waiter> {
        if let Some(mut spare) = self.0.pop() {
            if let Some(slot) = Arc::get_mut(&mut spare) {
                *slot = waiter;
                return spare;
            }
        }
        Arc::new(waiter)
    }

    #[cfg(test)]
    pub(super) fn count(&self) -> usize {
        self.0.len()
    }
}
