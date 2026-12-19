//! With no replay asked, the first batch after a reconnect empties the rank only below the cursor;
//! at it and past it the old blocks stay. A restarted servicer's relay past the cursor reads here
//! as a resume: its batch carries no incarnation for the tables to tell its life by.

use std::collections::BTreeMap;

use smg_worker::kv_events::port::BatchOutcome;

use super::{batch, chain, held, publishing, stored, Drive, Kept, MODEL};

/// Batches 1 to 3 store blocks 1 to 3; after a reconnect, batch `seq` stores block `10 * seq`.
fn after_a_reconnect(seq: u64, outcome: BatchOutcome, keeps_old_blocks: bool) {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(id, 0, batch(old), &stored(None, &chain(&[old]))),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    let own = 10 * seq;
    assert_eq!(
        store.drive(id, 0, batch(seq), &stored(None, &chain(&[own]))),
        outcome,
        "batch {seq}"
    );
    let on_the_rank = |kept: bool| {
        if kept {
            BTreeMap::from([(id, 1)])
        } else {
            BTreeMap::new()
        }
    };
    for old in 1..=3 {
        assert_eq!(
            held(&store, MODEL, &[old]),
            on_the_rank(keeps_old_blocks),
            "batch {seq}, old block {old}"
        );
    }
    assert_eq!(
        held(&store, MODEL, &[own]),
        on_the_rank(outcome == BatchOutcome::Applied),
        "batch {seq}, its own block"
    );
}

#[test]
fn a_first_batch_after_a_reconnect_empties_the_rank_only_below_the_cursor() {
    let gap = BatchOutcome::Gap {
        expected: 4,
        received: 5,
    };
    for (seq, outcome, keeps_old_blocks) in [
        (2, BatchOutcome::Applied, false),
        (3, BatchOutcome::Skipped, true),
        (4, BatchOutcome::Applied, true),
        (5, gap, true),
    ] {
        after_a_reconnect(seq, outcome, keeps_old_blocks);
    }
}
