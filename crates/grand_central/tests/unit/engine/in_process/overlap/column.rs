use super::*;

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

/// The record keys four blocks of a prompt.
#[test]
fn a_match_is_cut_where_the_prompt_goes_on_behind_the_last_block_of_the_record() {
    let (affinity, _, _) = hosted(false);
    let spec = paired_as(|mut document| {
        document.view.max_block_hashes = 4;
        document
    });
    let bed = Bed::new(affinity, spec, 2);
    let hashed = |ids: &[u32]| {
        PromptHashes::under_document(&bed.spec, Some(BLOCK), Some(ids), None, HashSeeds::PLAIN)
    };
    let sent = tokens(1_000, 20);
    let asked = hashed(&sent);
    let facts = request(&asked, 7, NOW);
    let (column, read) = bed.column(&facts, Phase::Prefill);
    let read = read.expect("the record speaks for the prefills");
    record_by_column(&bed.pool, Phase::Prefill, &facts, read, &column, bed.ids[1]);
    let stated = |ids: &[u32]| {
        let (column, _) = bed.column(&request(&hashed(ids), 7, NOW), Phase::Prefill);
        assert_eq!((column[0].predicted_blocks, column[0].cut), (0, false));
        (column[1].predicted_blocks, column[1].cut)
    };
    assert_eq!(stated(&sent), (4, true));
    assert_eq!(stated(&sent[..80]), (4, true), "one block goes on");
    assert_eq!(stated(&sent[..79]), (4, false), "no whole block does");
    assert_eq!(
        stated(&sent[..48]),
        (3, false),
        "a short prompt ends itself"
    );
    let parted = [&sent[..48], &tokens(9_000, 17)[..]].concat();
    assert_eq!(stated(&parted), (3, false), "it ends ahead of the last");
}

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

#[test]
fn a_sides_column_tracks_deepest_overlap_within_eligible_places() {
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let asked = prompt(1_000, 4);
    let hashes = hashes_of(&asked);
    store(&index, 0, &hashes[..2]);
    store(&index, 2, &hashes);
    let bed = Bed::new(affinity, paired(), 4);
    let facts = request(&asked, 7, NOW);
    let list = Asked {
        affinity: &bed.affinity,
        spec: &bed.spec,
        workers: &bed.workers,
        ids: &bed.ids,
        model: MODEL,
        phase: Phase::Prefill,
        now: NOW,
    };
    let fill_deepest =
        |bed: &Bed, list: &Asked<'_>, facts: &RequestFacts<'_>, eligible: Eligible<'_>, rows| {
            bed.pool.with_table(list, |table| {
                let (mut buffers, mut col) = (Buffers::new(), Column::default());
                table.fill(facts, None, (true, eligible), &mut buffers, &mut col, rows);
                (col.deepest(), held(col.rows()))
            })
        };
    let mask_of = |places: &[u32]| {
        let mut word = 0u64;
        for &row in places {
            word |= 1 << row;
        }
        [word]
    };
    let full = [(2, 0), (0, 0), (4, 0), (0, 0)];
    let (deepest, rows) = fill_deepest(&bed, &list, &facts, Eligible::All, 4);
    assert_eq!(deepest, 4, "index fill with Eligible::All");
    assert_eq!(rows, full);
    for (places, want) in [
        (&[][..], 0),
        (&[1, 3][..], 0),
        (&[0][..], 2),
        (&[0, 1, 3][..], 2),
        (&[0, 2][..], 4),
        (&[2][..], 4),
    ] {
        let bits = mask_of(places);
        for eligible in [Eligible::Places(places), Eligible::Bits(&bits)] {
            let (deepest, rows) = fill_deepest(&bed, &list, &facts, eligible, 4);
            assert_eq!(deepest, want, "index fill with {eligible:?}");
            assert_eq!(rows, full, "filtering deepest must keep full column rows");
        }
    }

    let (affinity, _, wide_index) = hosted(true);
    let wide_index = wide_index.expect("the wide index");
    store(&wide_index, 64, &hashes[..2]);
    store(&wide_index, 65, &hashes);
    let wide = Bed::new(affinity, paired(), 70);
    let wide_list = Asked {
        affinity: &wide.affinity,
        spec: &wide.spec,
        workers: &wide.workers,
        ids: &wide.ids,
        model: MODEL,
        phase: Phase::Prefill,
        now: NOW,
    };
    let word1 = [0u64, 1u64];
    for eligible in [Eligible::Bits(&word1), Eligible::Places(&[64])] {
        let (deepest, rows) = fill_deepest(&wide, &wide_list, &facts, eligible, 70);
        assert_eq!(deepest, 2, "word-boundary fill with {eligible:?}");
        assert_eq!(rows[64], (2, 0));
        assert_eq!(rows[65], (4, 0));
    }

    let (affinity, _, _) = hosted(false);
    let rec = Bed::new(affinity, paired(), 4);
    let (column_of, read) = rec.column(&facts, Phase::Prefill);
    let read = read.expect("the record speaks for the prefills");
    record_by_column(
        &rec.pool,
        Phase::Prefill,
        &facts,
        read,
        &column_of,
        rec.ids[1],
    );
    let rec_list = Asked {
        affinity: &rec.affinity,
        spec: &rec.spec,
        workers: &rec.workers,
        ids: &rec.ids,
        model: MODEL,
        phase: Phase::Prefill,
        now: NOW,
    };
    let rec_full = [(0, 0), (0, 4), (0, 0), (0, 0)];
    let (deepest, rows) = fill_deepest(&rec, &rec_list, &facts, Eligible::All, 4);
    assert_eq!(deepest, 4, "record fill with Eligible::All");
    assert_eq!(rows, rec_full);
    for (places, want) in [
        (&[][..], 0),
        (&[0, 2, 3][..], 0),
        (&[1][..], 4),
        (&[0, 1, 2][..], 4),
    ] {
        let bits = mask_of(places);
        for eligible in [Eligible::Places(places), Eligible::Bits(&bits)] {
            let (deepest, rows) = fill_deepest(&rec, &rec_list, &facts, eligible, 4);
            assert_eq!(deepest, want, "record fill with {eligible:?}");
            assert_eq!(rows, rec_full);
        }
    }
}

#[test]
fn direct_column_tracks_deepest_within_eligible_and_hard_excluded_sets() {
    // Indexed overlap: excluding a deeper holder surfaces the shallower eligible holder.
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let long_asked = prompt(1_000, 4);
    let hashes = hashes_of(&long_asked);
    store(&index, 0, &hashes[..2]);
    store(&index, 1, &hashes);
    let idx_bed = Bed::new(affinity, handed_whole(), 4);
    let idx_list = Asked {
        affinity: &idx_bed.affinity,
        spec: &idx_bed.spec,
        workers: &idx_bed.workers,
        ids: &idx_bed.ids,
        model: MODEL,
        phase: Phase::Single,
        now: NOW,
    };
    let mut candidates = records(&idx_bed.ids);
    for (idx, c) in candidates.iter_mut().enumerate() {
        c.engine = idx as u32;
    }
    let long_facts = request(&long_asked, 7, NOW);
    let run_direct = |bed: &Bed, list: &Asked<'_>, filter: ColumnFilter<'_>| {
        bed.pool.with_table(list, |table| {
            let (mut buffers, mut col) = (Buffers::new(), Column::default());
            table.fill_direct(&long_facts, &filter, &mut buffers, &mut col, 4);
            (col.deepest(), held(col.rows()))
        })
    };

    let (unfiltered_deepest, _) = run_direct(
        &idx_bed,
        &idx_list,
        ColumnFilter {
            eligible: Eligible::All,
            excluded: None,
        },
    );
    assert_eq!(unfiltered_deepest, 4);

    let hard_place = HardExclusions {
        places: &[1],
        ..HardExclusions::default()
    };
    let (place_deepest, place_rows) = run_direct(
        &idx_bed,
        &idx_list,
        ColumnFilter {
            eligible: Eligible::All,
            excluded: Some((&hard_place, &candidates)),
        },
    );
    assert_eq!(place_deepest, 2);
    assert_eq!(place_rows[0], (2, 0));

    let hard_engine = HardExclusions {
        engines: &[1],
        ..HardExclusions::default()
    };
    let (engine_deepest, engine_rows) = run_direct(
        &idx_bed,
        &idx_list,
        ColumnFilter {
            eligible: Eligible::All,
            excluded: Some((&hard_engine, &candidates)),
        },
    );
    assert_eq!(engine_deepest, 2);
    assert_eq!(engine_rows[0], (2, 0));

    // Record overlap matches `fill`'s `Eligible` contract: `deepest` excludes filtered holders.
    let (affinity, _, _) = hosted(false);
    let rec_bed = Bed::new(affinity, handed_whole(), 4);
    let (col_long, read_long) = rec_bed.column(&long_facts, Phase::Single);
    let read_long = read_long.expect("record speaks for long prompt");
    record_by_column(
        &rec_bed.pool,
        Phase::Single,
        &long_facts,
        read_long,
        &col_long,
        rec_bed.ids[1],
    );
    let rec_list = Asked {
        affinity: &rec_bed.affinity,
        spec: &rec_bed.spec,
        workers: &rec_bed.workers,
        ids: &rec_bed.ids,
        model: MODEL,
        phase: Phase::Single,
        now: NOW,
    };
    assert_eq!(
        run_direct(
            &rec_bed,
            &rec_list,
            ColumnFilter {
                eligible: Eligible::All,
                excluded: None,
            },
        )
        .0,
        4
    );
    assert_eq!(
        run_direct(
            &rec_bed,
            &rec_list,
            ColumnFilter {
                eligible: Eligible::All,
                excluded: Some((&hard_place, &candidates)),
            },
        )
        .0,
        0
    );
    assert_eq!(
        run_direct(
            &rec_bed,
            &rec_list,
            ColumnFilter {
                eligible: Eligible::All,
                excluded: Some((&hard_engine, &candidates)),
            },
        )
        .0,
        0
    );
}
