//! How a record of sent prefixes is keyed: the depths a hash index keys a
//! request at, and what a record keyed another way keeps of the one it
//! replaces.

use super::*;

/// The depths a hash index keys a request at are the whole blocks under
/// each boundary, each depth once. A boundary under one block is no depth,
/// and two boundaries that end in one block are one depth: the same fold
/// is keyed once.
#[test]
fn two_boundaries_that_end_in_one_block_are_one_depth() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, hashed_at(&[2 * BLOCK, 4 * BLOCK], 60), 4);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let list = Asked {
        affinity: &bed.affinity,
        spec: &bed.spec,
        workers: &bed.workers,
        ids: &bed.ids,
        model: MODEL,
        phase: Phase::Single,
        now: NOW,
    };
    // Half a block, one block, a block and a half, three blocks.
    let boundaries = [BLOCK / 2, BLOCK, BLOCK + BLOCK / 2, 3 * BLOCK];
    let depths: Vec<usize> = bed
        .pool
        .with_table(&list, |table| table.depths(&boundaries, &facts).collect());
    assert_eq!(depths, [1, 3]);
}

/// A record keyed another way takes the place of its model's record, as at
/// a reload to another kind of index. What the old record left out stays
/// in the total ([`Affinity::left_out`]), and the new one begins its count
/// of leaves past the old one's, so a write that read the old count names
/// no worker of the new record.
#[test]
fn a_record_keyed_anew_counts_on_from_the_one_it_replaces() {
    let (affinity, _, _) = hosted(false);
    // A record of blocks that saw three workers leave and left two writes
    // out.
    let old = affinity.record_of(MODEL, 8, 1, false, None);
    for worker in 1..=3 {
        affinity.forget(WorkerId(worker));
    }
    old.left_out.store(2, Ordering::Relaxed);
    drop(old);
    // The same model, keyed at a view's boundaries.
    let boundaries = [2 * BLOCK, 4 * BLOCK];
    let anew = affinity.record_of(MODEL, 8, 1, false, Some(&boundaries[..]));
    let leaves = anew.left.load(Ordering::Relaxed);
    assert_eq!(leaves, 4, "past the three leaves of the record it replaces");
    assert_eq!(affinity.left_out(), 2, "what that record left out is kept");
}
