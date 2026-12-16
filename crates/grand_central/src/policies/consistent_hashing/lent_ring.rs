//! The caller lends its ring through [`RequestFacts::ring`](crate::engine::RequestFacts::ring).
//! The scorer follows the caller's walk without hashing positions or storing ring points.

use std::fmt;

use crate::{engine::WorkerId, policies::prefix_hash::Head};

/// One ring can serve several worker lists. The decision skips workers absent from its
/// list and matches the rest by ID (see [`Self::walk_ids`]).
///
/// For prefixes, call [`Self::head_position`] once for a leading routing value or once per
/// prompt head under each rule, in any order. Never use [`Self::position`] for heads.
/// Store [`ring_positions`](crate::engine::RequestFacts::ring_positions) deepest first.
/// For in-process pairs with different forms or head rules, compute each side's positions
/// separately (see [`decode_ring_positions`](crate::engine::RequestFacts::decode_ring_positions)).
pub trait LentRing: fmt::Debug + Send + Sync {
    /// Return the ring's hash of the key text even on an empty ring. The caller supplies
    /// this position for plain placement. If the ring is empty but rows survive, plain
    /// placement tries the position modulo their count and prefixes defer to later stages.
    fn position(&self, key: &str) -> u64;

    /// Use the lender's recipe even on an empty ring. The gateway hashes the head's bytes
    /// and looks up the result as 16 lowercase hex digits. The default `None` means the
    /// lender does not place heads. On `None`, stop asking for heads and discard this rule's
    /// positions so its stage uses its own ring. Lend no ring unless the other side of a
    /// pair has a position. A plain side with a key keeps both its position and the ring.
    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        let _ = head;
        None
    }

    /// Visit each worker's registered address once clockwise from `position`, stopping
    /// when `take` returns true or the ring is exhausted.
    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool);

    /// Visit the same workers in the same order as [`Self::walk`] with the same stopping rule.
    /// The default hashes each address with [`WorkerId::from_address`]. A ring may supply
    /// stored IDs to avoid hashing. If the lists specify their own IDs, use those
    /// ([`FixedFacts::id`](crate::engine::FixedFacts::id)).
    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk(position, &mut |address| {
            take(WorkerId::from_address(address))
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/consistent_hashing/lent_ring/tests.rs"]
pub(super) mod tests;
