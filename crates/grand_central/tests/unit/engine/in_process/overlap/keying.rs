//! How a record of sent prefixes is keyed: the depths it keys a request at
//! under a hash index, and what a record keyed another way keeps of the one
//! it replaces.

use super::*;

/// Under a hash index the record of sent prefixes keys a request at the
/// whole blocks under each boundary of the view, each depth once
/// ([`Table::depths`]). A boundary under one block is no depth, and two
/// boundaries that end in one block are one depth, whichever block it is:
/// the same fold is keyed once. Two of the view's boundaries here end in
/// the first block and two in the third.
#[test]
fn two_boundaries_that_end_in_one_block_are_one_depth() {
    let (affinity, _, _) = hosted(false);
    // Half a block, one block, a block and a half, three blocks, three and
    // a half.
    let boundaries = [
        BLOCK / 2,
        BLOCK,
        BLOCK + BLOCK / 2,
        3 * BLOCK,
        3 * BLOCK + BLOCK / 2,
    ];
    let bed = Bed::new(affinity, hashed_at(&boundaries, 60), 4);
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
    let depths: Vec<usize> = bed.pool.with_table(&list, |table| {
        let keyed = table.boundaries.as_deref().expect("a hash index's table");
        assert_eq!(keyed, boundaries, "the view's own boundaries");
        table.depths(keyed, &facts).collect()
    });
    assert_eq!(depths, [1, 3]);
}

/// A record keyed another way takes the place of its model's record, as at
/// a reload to another kind of index or to other boundaries
/// ([`Affinity::record_of`]). What the old record left out stays in the
/// total ([`Affinity::left_out`]), and the new one begins its count of
/// leaves past the old one's, so a write that read the old count names no
/// worker of the new record.
#[test]
fn a_record_keyed_anew_counts_on_from_the_one_it_replaces() {
    let affinity = Affinity::default();
    // A record of blocks that was told three leaves, with two writes
    // counted as left out.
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
    // The same model, keyed at other boundaries: another way too.
    anew.left_out.store(1, Ordering::Relaxed);
    drop(anew);
    let moved = [BLOCK, 3 * BLOCK];
    let again = affinity.record_of(MODEL, 8, 1, false, Some(&moved[..]));
    let leaves = again.left.load(Ordering::Relaxed);
    assert_eq!(leaves, 5, "past the count of the record keyed at the first");
    assert_eq!(affinity.left_out(), 3, "and what that record left out too");
}
