use std::fmt;

use crate::{engine::WorkerId, policies::prefix_hash::Head};

/// Never use `Self::position` for heads; store `ring_positions` deepest first.
pub trait LentRing: fmt::Debug + Send + Sync {
    /// Return the ring's hash of the key text even on an empty ring.
    fn position(&self, key: &str) -> u64;

    /// The ring position of `head` by the lender's recipe, even on an empty ring; `None` (the
    /// default) when the lender does not place heads.
    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        let _ = head;
        None
    }

    /// Visit each worker's registered address once clockwise from `position`, stopping
    /// when `take` returns true or the ring is exhausted.
    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool);

    /// Visits the same workers in the same order as [`Self::walk`], with the same stopping rule.
    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk(position, &mut |address| {
            take(WorkerId::from_address(address))
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/consistent_hashing/lent_ring/tests.rs"]
pub(super) mod tests;
