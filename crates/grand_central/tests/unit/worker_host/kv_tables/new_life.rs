//! After a reconnect, a batch below the cursor starts a new life and the next batch resumes the
//! old one; a new life past the cursor reads as a resume until the relay states its incarnation.

use std::collections::BTreeMap;

use smg_worker::kv_events::port::BatchOutcome;

use super::{batch, chain, held, publishing, stored, Drive, Kept, MODEL};

/// Batches 1 to 3 store blocks 1 to 3, then a new connection's first batch `seq` stores block
/// `content`; the old blocks stay only if the rank `keeps_old_life`.
fn after_a_reconnect(seq: u64, content: u64, keeps_old_life: bool) {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(id, 0, batch(old), &stored(None, &chain(&[old]))),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    assert_eq!(
        store.drive(id, 0, batch(seq), &stored(None, &chain(&[content]))),
        BatchOutcome::Applied,
        "batch {seq}"
    );
    let old_life = if keeps_old_life {
        BTreeMap::from([(id, 1)])
    } else {
        BTreeMap::new()
    };
    for old in 1..=3 {
        assert_eq!(
            held(&store, MODEL, &[old]),
            old_life,
            "batch {seq}, block {old} of the old life"
        );
    }
    assert_eq!(
        held(&store, MODEL, &[content]),
        BTreeMap::from([(id, 1)]),
        "batch {seq}, its own block"
    );
}

#[test]
fn a_reconnect_starts_over_below_the_cursor_and_resumes_at_the_next_batch() {
    after_a_reconnect(2, 20, false);
    after_a_reconnect(4, 4, true);
}

/// A restarted servicer's relay past the old cursor serves the batch after it, as a resume does.
#[test]
#[ignore = "finding: a restarted servicer past the old cursor keeps the old life's blocks"]
fn a_new_life_past_the_old_cursor_holds_no_block_of_the_old_life() {
    after_a_reconnect(4, 40, false);
}
