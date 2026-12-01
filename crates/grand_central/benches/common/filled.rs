//! Where a bench's fill ends: the fill named no member twice.
//!
//! A fill that names a member twice writes one row for the two, and no
//! failure would say that the bench times a shorter list. A bench that
//! fills a store through its doors ends the fill here.
//!
//! A store gives its host no read of a row. That each write of a fill
//! landed is the fill's own word: the store's epoch counts the writes it
//! took. A holder of worker objects cuts the rows that it and the store
//! both hold.

use std::collections::BTreeSet;

use smg_grand_central::engine::WorkerId;

/// No id of the fill of `model` is named twice.
pub fn filled(ids: &[WorkerId], model: &str) {
    let distinct: BTreeSet<WorkerId> = ids.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        ids.len(),
        "the fill of {model} names a member twice"
    );
}
