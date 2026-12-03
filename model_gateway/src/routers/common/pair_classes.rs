//! The pair classes of a snapshot's prefill and decode pools, as Grand
//! Central reads them.
//!
//! Which prefill pairs with which decode is decided once a membership by the
//! snapshot's pair index ([`PdPairIndex`]). The engine's pair decision reads
//! that as a class on each worker's record and a table of the classes that
//! pair. The crate numbers the classes from the index's partner lists
//! ([`PartnerClasses::of_worker_lists`]), so the pairing rule is written
//! once, in the index, whoever places the pair. It says too which partners
//! a prefill is paired with first, by the order the classic selection gives
//! its candidates on the index's wire.

use smg_grand_central::engine::PartnerClasses;
use tracing::warn;

use super::pair_index::PdPairIndex;

/// The class of every worker of `index`'s two pools, in each pool's order,
/// and the table of the classes that pair, with the partners each prefill
/// is paired with first.
///
/// On a wire that carries one runtime's request
/// ([`PdWire::runtime_specific`](super::pair_index::PdWire::runtime_specific))
/// a prefill of a known runtime is paired first with its partners on that
/// runtime: a pair on one known runtime goes ahead of a pair with a worker
/// whose runtime is unknown, as the classic selection orders its candidates
/// (`placement.rs:2479-2502`, and the pick's decode at `:2615-2618`, on main
/// `30f636706`). The other wire states no first partner, and neither does a
/// prefill of no known runtime.
///
/// Called once an index, at Grand Central's first pair decision over it
/// ([`PdPairIndex::lent`]).
pub(super) fn of(index: &PdPairIndex) -> PartnerClasses {
    let classes = PartnerClasses::of_worker_lists(
        &index.prefill_pool,
        &index.decode_pool,
        index.prefill.iter().zip(&index.partners),
        index.wire.runtime_specific(),
    );
    // Asked once, where the table is built, in every build: a decision of a
    // release build checks none.
    if let Err(clause) = classes.table().validate() {
        warn!(
            %clause,
            "The pair classes' table is not one Grand Central honours whole"
        );
    }
    if let Err(clause) = classes.first().within(&classes.table()) {
        warn!(
            %clause,
            "The pair classes' first partners do not stand within their table"
        );
    }
    classes
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pair_classes/tests.rs"]
mod tests;
