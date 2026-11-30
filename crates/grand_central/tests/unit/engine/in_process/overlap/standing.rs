//! A thread's copy of a list's column from one decision to the next: what a
//! copy that stands reads beside one made anew, when the column is copied
//! again, and whose holders a copy that stands holds.

use super::*;

/// Fills `filled` for `facts`, at the prefills' phase, from the first
/// `workers` of the bed's list.
fn fill(
    bed: &Bed,
    workers: usize,
    facts: &RequestFacts<'_>,
    filled: &mut Column,
) -> Option<PrefixRead> {
    column(
        &bed.affinity,
        &bed.pool,
        &bed.spec,
        &bed.workers[..workers],
        &bed.ids[..workers],
        Phase::Prefill,
        facts,
        filled,
    )
}

/// What the first `workers` of the bed's list hold of `facts` by `copy`, a
/// thread's copy as its fills before left it: entry for entry what a copy
/// made anew for the same request holds.
fn holds(
    bed: &Bed,
    workers: usize,
    facts: &RequestFacts<'_>,
    copy: &mut Column,
) -> Vec<(u32, u32)> {
    fill(bed, workers, facts, copy);
    let mut anew = Column::default();
    fill(bed, workers, facts, &mut anew);
    assert_eq!(copy.rows(), anew.rows(), "at {}", facts.now_micros);
    held(copy.rows())
}

/// A copy that stands reads as one made anew at the same instant, entry
/// for entry: over tables, list lengths, instants and holders drawn at
/// random, ages near the largest among them, and a side shown no row now
/// and then. A write is given the entry of a row that both the table's
/// column and the list hold, and of no other row.
#[test]
fn a_copy_that_stands_reads_as_one_made_anew() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut standing = Column::default();
    // The table, the list's length and the instant of the fill before.
    let (mut serial, mut table) = (0u64, Vec::new());
    let (mut rows, mut later) = (0usize, 0u32);
    // The rounds a copy made anew is due at, then the rounds it stands at.
    let mut reached = [0u32; 2];
    for round in 0..6_000u32 {
        // One round in eight reads a table again: a quarter of the tables
        // hold ages that an instant or two bring to the largest.
        let read = round == 0 || next(8) == 0;
        if read {
            serial += 1;
            let old = next(4) == 0;
            table = (0..next(10))
                .map(|_| AffinityFacts {
                    admitted_age_ms: if old {
                        u32::MAX - next(3_000) as u32
                    } else {
                        next(100_000) as u32
                    },
                    indexed_blocks: next(50) as u32,
                    indexed_growth: next(50) as u32,
                    ..AffinityFacts::default()
                })
                .collect();
        }
        // One round in six hands a list of another length than the table's.
        let asked = if next(6) == 0 {
            next(11) as usize
        } else {
            table.len()
        };
        // One round in ten is asked at an earlier instant, three at the same.
        let at = match next(10) {
            0 => later.saturating_sub(1 + next(50) as u32),
            1..=3 => later,
            _ => later.saturating_add(next(4_000) as u32),
        };
        let stands = !read && asked == rows && at >= later;
        reached[usize::from(stands)] += 1;

        standing.stand(serial, &table, asked, at);
        let mut anew = Column::default();
        anew.stand(serial, &table, asked, at);
        assert_eq!(standing.rows(), anew.rows(), "round {round}");
        assert_eq!(standing.rows().len(), asked, "round {round}");

        // Up to three holders, rows past the list and the table among them.
        for _ in 0..next(4) {
            let (row, blocks) = (next(12) as u32, 1 + next(30) as u32);
            let held = (row as usize) < table.len().min(asked);
            for column in [&mut standing, &mut anew] {
                let entry = column.write(row);
                assert_eq!(entry.is_some(), held, "round {round}, row {row}");
                if let Some(entry) = entry {
                    entry.overlap_blocks = blocks;
                    entry.predicted_blocks = blocks / 2;
                }
            }
        }
        assert_eq!(standing.rows(), anew.rows(), "round {round}, written");
        if next(7) == 0 {
            standing.rest();
            assert!(standing.rows().is_empty(), "round {round}");
        }
        (rows, later) = (asked, at);
    }
    assert!(reached.iter().all(|&rounds| rounds > 1_000), "{reached:?}");
}

/// A list's column is copied once a thread while its table stands: a
/// decision over the same table, the same list and no earlier instant
/// keeps the copy, whatever it asks, and so does a side shown no row
/// between two of them. An earlier instant, a list of another length and
/// a table read again copy the column anew. A mark that no fill writes
/// tells a copy kept from one made anew.
#[test]
fn a_column_is_copied_once_a_thread_while_its_table_stands() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&asked)[..2]);
    let bed = Bed::new(affinity, paired(), 4);
    let at = |micros: u64| request(&asked, 7, NOW + micros);
    // The last row holds nothing of the request: no fill writes it.
    let mark = |copy: &mut Column| copy.entries[3].overlap_blocks = 77;
    let marked = |copy: &Column| copy.rows()[3].overlap_blocks == 77;

    let mut copy = Column::default();
    fill(&bed, 4, &at(2_000), &mut copy);
    mark(&mut copy);
    fill(&bed, 4, &at(2_000), &mut copy);
    assert!(marked(&copy), "the same instant");
    fill(&bed, 4, &at(5_000), &mut copy);
    assert!(marked(&copy), "a later instant");
    let bare = RequestFacts {
        model: MODEL,
        now_micros: NOW + 5_000,
        ..RequestFacts::default()
    };
    fill(&bed, 4, &bare, &mut copy);
    assert!(marked(&copy), "a request hashed by nothing");
    copy.rest();
    assert!(copy.rows().is_empty(), "a side shown no row");
    fill(&bed, 4, &at(6_000), &mut copy);
    assert!(marked(&copy), "behind a side shown no row");

    // An earlier instant than the copy's ages stand at.
    fill(&bed, 4, &at(3_000), &mut copy);
    assert!(!marked(&copy), "an earlier instant");
    mark(&mut copy);
    // A list of another length, by the table that stands.
    fill(&bed, 3, &at(3_000), &mut copy);
    assert_eq!(copy.rows().len(), 3);
    fill(&bed, 4, &at(3_000), &mut copy);
    assert!(!marked(&copy), "a list of another length");
    mark(&mut copy);
    // The table read again, a second behind its read. The copy's ages are
    // first brought back to the instant of that read, so the new table's
    // own instant is no earlier than they stand at: the table's number
    // alone tells that the copy is another table's.
    fill(&bed, 4, &at(2_000), &mut copy);
    assert!(!marked(&copy), "the instant of the table's read");
    mark(&mut copy);
    fill(&bed, 4, &at(2_000 + SECOND), &mut copy);
    assert!(!marked(&copy), "a table read again");
}

/// A copy that stands holds the holders of its own request alone: the rows
/// written for the request before are put back, by the index's word and by
/// the record's, and the copy notes the rows of its last fill alone. A list
/// longer than its table's column reads its last workers as holding
/// nothing, just admitted, at every instant.
#[test]
fn a_copy_that_stands_holds_its_own_requests_holders_alone() {
    let (first, second, third) = (prompt(1_000, 4), prompt(5_000, 3), prompt(9_000, 2));
    let nobody = [(0, 0); 4];

    // By the index: two workers hold the first prompt, another the second.
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    store(&index, 0, &hashes_of(&first)[..2]);
    store(&index, 2, &hashes_of(&first));
    store(&index, 1, &hashes_of(&second));
    let bed = Bed::new(affinity, paired(), 5);
    let mut copy = Column::default();
    let by_first = [(2, 0), (0, 0), (4, 0), (0, 0)];
    assert_eq!(
        holds(&bed, 4, &request(&first, 7, NOW), &mut copy),
        by_first
    );
    assert_eq!(copy.wrote.len(), 2, "the two holders' rows");
    let by_second = [(0, 0), (3, 0), (0, 0), (0, 0)];
    let later = request(&second, 7, NOW + 3_000);
    assert_eq!(holds(&bed, 4, &later, &mut copy), by_second);
    let later = request(&third, 7, NOW + 3_000);
    assert_eq!(holds(&bed, 4, &later, &mut copy), nobody);
    assert!(copy.wrote.is_empty(), "nobody holds the third prompt");
    let later = request(&first, 7, NOW + 8_000);
    assert_eq!(holds(&bed, 4, &later, &mut copy), by_first);
    // The table was read over four workers: a fifth holds nothing, just
    // admitted, while the four grow older.
    for micros in [8_000, 20_000] {
        let later = request(&first, 7, NOW + micros);
        let longer = holds(&bed, 5, &later, &mut copy);
        assert_eq!((&longer[..4], longer[4]), (&by_first[..], (0, 0)));
        assert_eq!(copy.rows()[4], AffinityFacts::default());
    }

    // By the record: the worker a pick was written for holds the prompt.
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, paired(), 4);
    let mut copy = Column::default();
    let facts = request(&first, 7, NOW);
    let read = fill(&bed, 4, &facts, &mut copy).expect("the record speaks for the prefills");
    assert_eq!(held(copy.rows()), nobody);
    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &facts,
        read,
        copy.rows(),
        bed.ids[1],
    );
    let sent = [(0, 0), (0, 4), (0, 0), (0, 0)];
    assert_eq!(holds(&bed, 4, &facts, &mut copy), sent);
    let other = request(&second, 7, NOW + 2_000);
    assert_eq!(holds(&bed, 4, &other, &mut copy), nobody);
    let later = request(&first, 7, NOW + 4_000);
    assert_eq!(holds(&bed, 4, &later, &mut copy), sent);
}
