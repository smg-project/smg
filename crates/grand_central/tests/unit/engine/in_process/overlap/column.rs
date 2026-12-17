//! A side's column follows list order. With no index, both sides share a model's sent-prefix
//! record but each list sees only its own workers.

use super::*;

/// Growth counts blocks gained since admission. Age is measured at the request instant.
#[test]
fn a_sides_column_holds_each_workers_facts_and_what_it_holds_of_the_request() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let hashes = hashes_of(&asked);
    store(&index, 0, &hashes[..2]);
    store(&index, 2, &hashes);
    store(&index, 2, &hashes_of(&prompt(9_000, 3)));
    let bed = Bed::new(affinity, paired(), 4);
    let indexed = |column: &[AffinityFacts]| -> Vec<(u32, u32)> {
        let indexed = |row: &AffinityFacts| (row.indexed_blocks, row.indexed_growth);
        column.iter().map(indexed).collect()
    };
    let (first, _) = bed.column(&request(&asked, 7, NOW), Phase::Prefill);
    assert_eq!(held(&first), [(2, 0), (0, 0), (4, 0), (0, 0)]);
    assert_eq!(indexed(&first), [(2, 0), (0, 0), (7, 0), (0, 0)]);
    // Age advances even while the table stays the same.
    let (second, _) = bed.column(&request(&asked, 7, NOW + SECOND / 2), Phase::Prefill);
    for (then, later) in first.iter().zip(&second) {
        assert_eq!(later.admitted_age_ms, then.admitted_age_ms + 500);
    }
    store(&index, 0, &hashes_of(&prompt(5_000, 5)));
    let (third, _) = bed.column(&request(&asked, 7, NOW + SECOND), Phase::Prefill);
    assert_eq!(indexed(&third), [(7, 5), (0, 0), (7, 0), (0, 0)]);
    assert_eq!(held(&third), held(&first));
    let bare = RequestFacts {
        model: MODEL,
        now_micros: NOW + SECOND,
        ..RequestFacts::default()
    };
    assert_eq!(held(&bed.column(&bare, Phase::Prefill).0), [(0, 0); 4]);
}

#[test]
fn a_sides_pick_is_recorded_and_its_next_column_holds_it() {
    let (affinity, _, _) = hosted(false);
    let prefills = Bed::new(affinity, paired(), 4);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let (column_of, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&column_of), [(0, 0); 4]);
    let read = read.expect("the record speaks for the prefills");
    record_by_column(
        &prefills.pool,
        Phase::Prefill,
        &facts,
        read,
        &column_of,
        prefills.ids[1],
    );
    let sent_to_one = [(0, 0), (0, 4), (0, 0), (0, 0)];
    let (column_of, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&column_of), sent_to_one);
    // The worker must be on the list and the table must match both model and phase.
    let read = read.expect("the record speaks for the prefills");
    let (list, stranger) = (&prefills.pool, WorkerId(999));
    record_by_column(list, Phase::Prefill, &facts, read, &column_of, stranger);
    record_by_column(
        list,
        Phase::Decode,
        &facts,
        read,
        &column_of,
        prefills.ids[2],
    );
    assert_eq!(
        held(&prefills.column(&facts, Phase::Prefill).0),
        sent_to_one
    );
    let decode_pool = PoolAffinity::default();
    let (decodes, _) = pool(3);
    let decode_ids: Vec<WorkerId> = (100..103).map(WorkerId).collect();
    let mut filled = Column::default();
    let decode_column = |filled: &mut Column| {
        let read = column(
            &prefills.affinity,
            &decode_pool,
            &prefills.spec,
            &decodes,
            &decode_ids,
            Phase::Decode,
            &facts,
            filled,
        );
        (held(filled.rows()), read)
    };
    let (holds, read) = decode_column(&mut filled);
    assert_eq!(holds, [(0, 0); 3]);
    let read = read.expect("the record speaks for the decodes");
    record_by_column(
        &decode_pool,
        Phase::Decode,
        &facts,
        read,
        filled.rows(),
        decode_ids[2],
    );
    assert_eq!(decode_column(&mut filled).0, [(0, 0), (0, 0), (0, 4)]);
    assert_eq!(
        held(&prefills.column(&facts, Phase::Prefill).0),
        sent_to_one
    );
    assert_eq!(prefills.affinity.left_out(), 0);
}

/// Only the pick's own entry can make a whole match last used this tick count as a repeat.
#[test]
fn a_write_handed_no_entry_for_its_worker_is_no_repeat() {
    let (affinity, _, _) = hosted(false);
    let prefills = Bed::new(affinity, paired(), 3);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    let write_for = |column: &[AffinityFacts], read: PrefixRead, at: usize| {
        let (list, id) = (&prefills.pool, prefills.ids[at]);
        record_by_column(list, Phase::Prefill, &facts, read, column, id);
    };
    let holds = || held(&prefills.column(&facts, Phase::Prefill).0);
    let (filled, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&filled), [(0, 0); 3]);
    let read = read.expect("the record speaks for the prefills");
    write_for(&filled, read, 0);

    let (filled, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&filled), [(0, 4), (0, 0), (0, 0)]);
    let read = read.expect("the record speaks for the prefills");
    assert!(read.read.whole && read.read.fresh, "{read:?}");
    write_for(&filled, read, 1);
    assert_eq!(holds(), [(0, 4), (0, 4), (0, 0)]);
    // An engine fill covers the list. The empty column tests the writer in isolation.
    write_for(&[], read, 2);
    assert_eq!(holds(), [(0, 4); 3]);
    assert_eq!(prefills.affinity.left_out(), 0);
}

/// Text bypasses the block index even if it covers every worker, as in Classic's per-side trees.
#[test]
fn a_sides_column_holds_a_text_sent_to_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let tokens = prompt(1_000, 4);
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &hashes_of(&tokens)[..2]);
    let prefills = Bed::new(affinity, paired(), 3);
    let said = text(1_000, 4);
    let asked = worded(&said);

    let facts = request(&asked, 7, NOW);
    let (column_of, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&column_of), [(0, 0); 3]);
    let read = read.expect("the record speaks for the prefills");
    record_by_column(
        &prefills.pool,
        Phase::Prefill,
        &facts,
        read,
        &column_of,
        prefills.ids[1],
    );
    let sent_to_one = [(0, 0), (0, 4), (0, 0)];
    assert_eq!(
        held(&prefills.column(&facts, Phase::Prefill).0),
        sent_to_one
    );
    let by_tokens = request(&tokens, 7, NOW);
    let by_index = [(0, 0), (2, 0), (0, 0)];
    let (column_of, read) = prefills.column(&by_tokens, Phase::Prefill);
    assert_eq!(held(&column_of), by_index);
    let read = read.expect("the record speaks for the third prefill");
    record_by_column(
        &prefills.pool,
        Phase::Prefill,
        &by_tokens,
        read,
        &column_of,
        prefills.ids[1],
    );
    assert_eq!(
        held(&prefills.column(&by_tokens, Phase::Prefill).0),
        by_index
    );

    // The table read a second on finds a block for every prefill.
    store(&index, 2, &other);
    let later = NOW + SECOND;
    let (column_of, read) = prefills.column(&request(&asked, 7, later), Phase::Prefill);
    assert_eq!(held(&column_of), sent_to_one);
    assert!(read.is_some(), "a request of text reads the record");
    let (column_of, read) = prefills.column(&request(&tokens, 7, later), Phase::Prefill);
    assert_eq!(held(&column_of), by_index);
    assert!(read.is_none(), "a token request reads none");
    assert_eq!(prefills.affinity.left_out(), 0);
}

/// Here token reads and writes use the record only for workers with no indexed blocks.
#[test]
fn a_sides_column_keeps_the_record_beside_an_index() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 0, &hashes_of(&asked)[..2]);
    let prefills = Bed::new(affinity, paired(), 4);
    let facts = request(&asked, 7, NOW);
    let (column_of, read) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&column_of), [(2, 0), (0, 0), (0, 0), (0, 0)]);
    let read = read.expect("the record speaks for the other prefills");
    record_by_column(
        &prefills.pool,
        Phase::Prefill,
        &facts,
        read,
        &column_of,
        prefills.ids[1],
    );
    let (column_of, _) = prefills.column(&facts, Phase::Prefill);
    assert_eq!(held(&column_of), [(2, 0), (0, 4), (0, 0), (0, 0)]);
}

/// A standalone decode uses its own phase. Here the index and record both contribute.
#[test]
fn a_decode_request_asked_alone_writes_nothing_for_a_worker_the_index_holds_blocks_for() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    store(&index, 1, &hashes_of(&asked)[..2]);
    let decode = || RequestFacts {
        phase: Phase::Decode,
        ..request(&asked, 7, NOW)
    };
    let handed = |bed: &Bed| {
        let mut seen = None;
        decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut decode(),
            None,
            |_| None,
            || None,
            |_| true,
            |facts| {
                seen = Some(held(facts.affinity));
                shed()
            },
        );
        seen.expect("a decision")
    };
    let by_index = [(0, 0), (2, 0), (0, 0), (0, 0)];
    let merged = Bed::new(affinity, handed_whole(), 4);
    assert!(merged.decide(&decode(), Some(1)).is_none());
    assert_eq!(handed(&merged), by_index);
    // Reading sent prefixes alone exposes any stray write for the indexed worker.
    let alone = Bed {
        pool: PoolAffinity::default(),
        spec: named_no_row(reading_alone),
        ..merged
    };
    assert_eq!(handed(&alone), by_index);
    let merged = Bed {
        pool: PoolAffinity::default(),
        spec: handed_whole(),
        ..alone
    };
    assert!(merged.decide(&decode(), Some(3)).is_none());
    assert_eq!(handed(&merged), [(0, 0), (2, 0), (0, 0), (0, 4)]);
}

/// Duplicate ids must resolve in one lookup to the same row as binary search on sorted ids.
#[test]
fn a_list_finds_a_recorded_workers_row_by_its_id() {
    let ids = [WorkerId(40), WorkerId(7), WorkerId(13), WorkerId(2)];
    let rows = rows_by_id(&ids);
    let row_of = |id: u64| rows.get(&WorkerId(id)).copied();
    assert_eq!(
        [row_of(40), row_of(7), row_of(13), row_of(2)],
        [Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(row_of(8), None, "a worker of another list has no row");
    assert!(rows_by_id(&[]).is_empty());
    let twice = [
        WorkerId(40),
        WorkerId(7),
        WorkerId(40),
        WorkerId(13),
        WorkerId(40),
    ];
    let mut ascending: Vec<(WorkerId, u32)> = twice.iter().copied().zip(0u32..).collect();
    ascending.sort_unstable_by_key(|&(id, _)| id);
    let searched = ascending
        .binary_search_by_key(&WorkerId(40), |&(id, _)| id)
        .expect("an id of the list");
    let rows = rows_by_id(&twice);
    assert_eq!(rows.get(&WorkerId(40)), Some(&ascending[searched].1));
    assert_eq!(rows.len(), 3);
}
