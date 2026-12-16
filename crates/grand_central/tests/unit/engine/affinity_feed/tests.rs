//! The cases of the feed's own cursor: what a walk's two fields say of the
//! reads of one pass.

use super::*;

/// Where a pass's cursor stands: the entry it is at, and the row it was
/// asked last. A column keeps no cursor.
fn cursor(reads: &Reads<'_>) -> Option<(usize, u32)> {
    match reads {
        Reads::Named(NamedWalk(walk)) => Some((walk.at, walk.last)),
        Reads::Column(_) => None,
    }
}

/// Behind a draw a pass reads the rows named by a search: each row reads
/// as the walk of a whole read reads it, and the pass's cursor stays as
/// it was made. The walk asked in that order moves its cursor, and a row
/// behind the row asked last starts the cursor over where a search finds
/// that row.
///
/// The cursor's two fields witness which form read. `last` is the row a
/// walk was asked last, and `at` is the first entry at or past that row.
/// A search writes neither.
#[test]
fn a_read_behind_a_draw_searches_the_rows_named_and_keeps_no_cursor() {
    let holders = [(1, 4), (4, 9), (9, 3)].map(|(row, overlap_blocks)| AffinityHolder {
        row,
        overlap_blocks,
        predicted_blocks: 0,
    });
    let whole = AffinityRows {
        holders: &holders,
        ..AffinityRows::default()
    };
    let drawn = AffinityRows {
        mean_in_flight: Some(1.0),
        ..whole
    };
    assert!(drawn.drawn() && !whole.drawn());
    let feed = Feed::Named(drawn);
    let order = [9, 0, 4, 4, 1, 10, 9];
    let mut reads = feed.reads();
    assert_eq!(cursor(&reads), Some((0, 0)), "a cursor as it is made");
    for row in order {
        assert_eq!(
            feed.read::<true>(&mut reads, row),
            whole.entry(row),
            "row {row}"
        );
        assert_eq!(
            cursor(&reads),
            Some((0, 0)),
            "row {row}: a search moved the cursor"
        );
    }
    // The walk, asked in the same order: where its cursor stands behind
    // each read. Rows 0, 1 and the last 9 are behind the row before them.
    let stands = [(2, 9), (0, 0), (1, 4), (1, 4), (0, 1), (3, 10), (2, 9)];
    for (row, stands) in order.into_iter().zip(stands) {
        assert_eq!(
            feed.read::<false>(&mut reads, row),
            whole.entry(row),
            "row {row}"
        );
        assert_eq!(cursor(&reads), Some(stands), "row {row}");
    }
}
