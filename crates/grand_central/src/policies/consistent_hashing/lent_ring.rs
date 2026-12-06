//! The hash ring a request's caller keeps, as a decision asks it
//! ([`RequestFacts::ring`]). The consistent-hash scorer asks the ring which
//! workers the request's key reaches, in the ring's order: a key has the
//! owner its caller's own walk finds. Nothing of such a ring is made here:
//! no position is hashed and no point is kept.
//!
//! [`RequestFacts::ring`]: crate::engine::RequestFacts::ring

use std::fmt;

use crate::{engine::WorkerId, policies::prefix_hash::Head};

/// A hash ring of workers that a request's caller keeps and lends to a
/// decision. It names a worker by the address it is registered at, and a
/// decision finds the worker's row by the id a gateway's list states for
/// that address ([`WorkerId::from_address`]): one ring serves every list
/// of its workers, and an address no row of a list is at is passed over.
///
/// [`WorkerId::from_address`]: crate::engine::WorkerId::from_address
pub trait LentRing: fmt::Debug + Send + Sync {
    /// Where `key` stands on the ring: the ring's own hash of the key's
    /// text. A caller states it for the request's key. A ring that holds
    /// no worker answers too: the plain ring places its key by the
    /// position alone, and the prefix form leaves it to the stages behind
    /// the ring.
    fn position(&self, key: &str) -> u64;

    /// Where `head` stands on the ring, by the lender's own recipe for a
    /// head, and `None` from a lender whose program places no request by
    /// one. The gateway's own `prefix_hash` takes a hash of the head's
    /// bytes, spells it as sixteen lowercase hex digits and asks its ring
    /// where that text stands (`model_gateway/src/policies/prefix_hash.rs`,
    /// lines 223 to 229 and 291 to 293 at 882be6f4f): a lender that answers
    /// by its program's recipe gives a prompt the owner its own walk finds.
    /// No part of a recipe is held here, and nothing is hashed for one.
    ///
    /// What makes a request under the prefix form asks once for each head
    /// of the prompt, or once for the routing value, under each rule a
    /// request is cut by, and states the answers as the request's places,
    /// the deepest head's first ([`RequestFacts::ring_positions`]). The
    /// order of the asks is its own. Under `None` the request is lent no
    /// ring and states no place, so the stage's own ring places it. The
    /// lender is then asked about no further head, and [`Self::position`]
    /// is asked nothing for a head: one recipe's place is never read under
    /// the other form. A ring that holds no worker answers too, as
    /// [`Self::position`] does.
    ///
    /// A pair whose two sides read the ring by two forms is asked both
    /// questions, each for the side of its form
    /// ([`RequestFacts::decode_ring_positions`]). Under `None` the side of
    /// the prefix form states no place and its stage's own ring places it:
    /// the other side keeps its key's place, and the ring stays lent.
    ///
    /// [`RequestFacts::decode_ring_positions`]: crate::engine::RequestFacts::decode_ring_positions
    ///
    /// [`RequestFacts::ring_positions`]: crate::engine::RequestFacts::ring_positions
    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        let _ = head;
        None
    }

    /// The walk from `position`: `take` is asked about the ring's workers,
    /// each by its address and each once, in the ring's order clockwise
    /// from the position, until it takes one or every worker was asked.
    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool);

    /// The walk of [`Self::walk`] with each worker named by the id a
    /// decision finds the worker's row by: its address's id
    /// ([`WorkerId::from_address`]) over a list that states none of its
    /// own. As provided, the id is hashed from the address at each
    /// worker asked about. A ring that keeps its workers' ids answers from
    /// them, the workers and the order those of [`Self::walk`], and a
    /// decision then hashes no address. A lender whose lists state ids of
    /// their own ([`FixedFacts::id`](crate::engine::FixedFacts::id))
    /// answers with those, as a host that decides for gateways does.
    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        self.walk(position, &mut |address| {
            take(WorkerId::from_address(address))
        });
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/policies/consistent_hashing/lent_ring/tests.rs"]
pub(super) mod tests;
