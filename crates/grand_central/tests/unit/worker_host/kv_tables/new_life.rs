//! A non-zero publisher incarnation clears old-life blocks across a reconnect at any sequence
//! (below, at, or past the old cursor), while matching incarnations resume incrementally and
//! legacy `incarnation == 0` preserves sequence-only rules.

use std::collections::BTreeMap;

use smg_worker::kv_events::port::{BatchFacts, BatchOutcome, ResyncReason};

use super::{batch, chain, held, publishing, stored, Drive, Kept, MODEL};

fn batch_with_incarnation(sequence: u64, publisher_incarnation: u64) -> BatchFacts {
    BatchFacts {
        publisher_incarnation,
        ..batch(sequence)
    }
}

fn after_a_reconnect_with_incarnations(
    old_incarnation: u64,
    new_incarnation: u64,
    seq: u64,
    outcome: BatchOutcome,
    keeps_old_blocks: bool,
) {
    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(
                id,
                0,
                batch_with_incarnation(old, old_incarnation),
                &stored(None, &chain(&[old])),
            ),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    let own = 10 * seq;
    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(seq, new_incarnation),
            &stored(None, &chain(&[own])),
        ),
        outcome,
        "batch {seq} ({old_incarnation} -> {new_incarnation})"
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
        after_a_reconnect_with_incarnations(0, 0, seq, outcome, keeps_old_blocks);
    }
}

#[test]
fn a_matching_nonzero_incarnation_resumes_incrementally_without_clearing() {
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
        after_a_reconnect_with_incarnations(101, 101, seq, outcome, keeps_old_blocks);
    }
}

#[test]
fn a_new_life_past_the_old_cursor_holds_no_block_of_the_old_life() {
    for seq in [2, 3, 4, 5] {
        after_a_reconnect_with_incarnations(101, 202, seq, BatchOutcome::Applied, false);
    }

    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    for old in 1..=3 {
        assert_eq!(
            store.drive(
                id,
                0,
                batch_with_incarnation(old, 101),
                &stored(None, &chain(&[old])),
            ),
            BatchOutcome::Applied
        );
    }
    store.reconnected(id);
    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(4, 202),
            &stored(None, &chain(&[40])),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        store.indexed_blocks(id, 0),
        1,
        "the new life holds one block; the old life's three are gone"
    );
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation)),
        Some((4, 202))
    );
}

#[test]
fn an_abandoned_snapshot_preserves_incarnation_and_clears_partial_blocks_on_new_life() {
    use smg_worker::kv_events::port::SnapshotChunk;

    let store = Kept::new();
    let id = publishing(&store, "w", 0);
    let partial = BatchFacts {
        sequence: 9,
        clears: false,
        snapshot: Some(SnapshotChunk {
            unknown_before: false,
        }),
        publisher_incarnation: 77,
    };
    store.resync(id, None, ResyncReason::Snapshot);
    assert_eq!(
        store.drive(id, 0, partial, &stored(None, &chain(&[1, 2, 3]))),
        BatchOutcome::Applied
    );

    store.resync(id, Some(0), ResyncReason::SnapshotAbandoned);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation)),
        Some((0, 77)),
        "abandoned snapshot resets sequence while retaining publisher_incarnation"
    );
    assert_eq!(held(&store, MODEL, &[1, 2, 3]), BTreeMap::from([(id, 3)]));

    assert_eq!(
        store.drive(
            id,
            0,
            batch_with_incarnation(1, 99),
            &stored(None, &chain(&[7, 8])),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        held(&store, MODEL, &[1, 2, 3]),
        BTreeMap::new(),
        "new-life batch after abandoned snapshot clears partial old-life blocks"
    );
    assert_eq!(held(&store, MODEL, &[7, 8]), BTreeMap::from([(id, 2)]));
    assert_eq!(store.resyncs(ResyncReason::PublisherRestart), 1);
    assert_eq!(
        store
            .cursor(id, 0)
            .map(|c| (c.applied, c.publisher_incarnation)),
        Some((1, 99))
    );
}
