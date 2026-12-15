//! A worker whose servicer restarted, met by the cursor of its last life.

use smg_worker::kv_events::port::BatchOutcome;

use super::{batch, one_block, publishing, Kept};

/// A relay that started over numbers from zero, and one over a single rank
/// serves a cursor inside its window from the batch after it. Once the new
/// life has passed the old cursor, that batch reads as the old life's next.
#[test]
#[ignore = "finding: a restarted servicer past the old cursor keeps the old life's blocks"]
fn a_new_life_past_the_old_cursor_holds_no_block_of_the_old_life() {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for seq in 1..=3 {
        assert_eq!(
            store.admit_through(id, 0, batch(seq), &mut one_block(seq)),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    assert_eq!(
        store.admit_through(id, 0, batch(4), &mut one_block(40)),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.indexed_blocks(id, 0),
        1,
        "the new life holds one block; the old life's three are gone"
    );
}
