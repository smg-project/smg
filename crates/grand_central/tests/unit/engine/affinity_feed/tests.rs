use super::*;

fn cursor(reads: &Reads<'_>) -> Option<(usize, u32)> {
    match reads {
        Reads::Named(NamedWalk(walk, _)) => Some((walk.at, walk.last)),
        Reads::Column(_) => None,
    }
}

#[test]
fn a_holder_the_index_alone_names_is_not_cut_beside_one_of_the_record() {
    let holders =
        [(1, 4, 0), (4, 0, 4), (9, 7, 4)].map(|(row, overlap_blocks, predicted_blocks)| {
            AffinityHolder {
                row,
                overlap_blocks,
                predicted_blocks,
            }
        });
    let rows = AffinityRows {
        holders: &holders,
        cut: true,
        ..AffinityRows::default()
    };
    let mut walk = rows.walk();
    for (row, cut) in [(0, false), (1, false), (4, true), (9, true), (10, false)] {
        assert_eq!(rows.entry(row).cut, cut, "row {row}, searched");
        assert_eq!(walk.entry(row).cut, cut, "row {row}, walked");
    }
}

#[test]
fn a_read_behind_a_draw_searches_the_rows_named_and_keeps_no_cursor() {
    let holders = [(1, 4), (4, 9), (9, 3)].map(|(row, overlap_blocks)| AffinityHolder {
        row,
        overlap_blocks,
        predicted_blocks: u32::from(row == 4),
    });
    let whole = AffinityRows {
        holders: &holders,
        cut: true,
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
