use std::fmt;

use crate::{engine::WorkerId, policies::prefix_hash::Head};

/// Never use `Self::position` for heads; store `ring_positions` deepest first.
pub trait LentRing: fmt::Debug + Send + Sync {
    fn position(&self, key: &str) -> u64;

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        let _ = head;
        None
    }

    /// Visit each worker's registered address once clockwise from `position`, stopping
    /// when `take` returns true or the ring is exhausted.
    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool);

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk(position, &mut |address| {
            take(WorkerId::from_address(address))
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/consistent_hashing/lent_ring/tests.rs"]
pub(super) mod tests;
