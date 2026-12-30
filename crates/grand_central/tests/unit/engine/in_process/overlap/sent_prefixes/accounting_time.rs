use super::*;

fn sibling(first: u32, shared: u32, more: u32) -> PromptHashes {
    hashed(&[tokens(first, shared), tokens(first + 500_000, more)].concat())
}

#[test]
fn with_no_accounting_time_the_index_decides_alone_and_the_record_stands_empty() {
    let asked = prompt(1_000, 4);
    for time in [None, Some(0)] {
        let bed = accounting_bed(time);
        assert_eq!(bed.spec.engine().sample_for(MODEL, Phase::Single), 16);
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert!(bed.holders(&asked, NOW + MS).is_empty(), "{time:?}");
        assert_eq!(recorded_blocks(&bed), 0, "{time:?}: nothing was written");
        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        assert_eq!(table.reader, Reader::EVENTS, "{time:?}");
    }
}

#[test]
fn under_an_accounting_time_an_equal_prompt_names_the_first_ones_worker() {
    let bed = accounting_bed(Some(200));
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(recorded_blocks(&bed), 4);
    assert_eq!(bed.holders(&asked, NOW + 100 * MS), [(2, 0, 4)]);
    assert_eq!(bed.holders(&asked, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    let named = bed.decide(&request(&asked, 7, NOW + 150 * MS), Some(2));
    assert_eq!(named.expect("rows").holders, [(2, 0, 4)]);
    assert_eq!(bed.holders(&asked, NOW + 350 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 351 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn under_an_accounting_time_a_prompt_names_the_worker_at_the_blocks_it_shares() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 6), 7, NOW), Some(2));
    assert_eq!(
        bed.holders(&sibling(1_000, 4, 2), NOW + 50 * MS),
        [(2, 0, 4)]
    );
    assert_eq!(
        bed.holders(&sibling(1_000, 1, 5), NOW + 50 * MS),
        [(2, 0, 1)]
    );
    assert!(bed.holders(&prompt(7_000, 6), NOW + 50 * MS).is_empty());
    let (affinity, _, index) = hosted(true);
    let whole = prompt(1_000, 6);
    let index = index.expect("the index");
    store(&index, 0, &hashes_of(&whole)[..2]);
    store(&index, 2, &hashes_of(&whole)[..1]);
    let bed = Bed::new(affinity, accounted(Some(200)), 4);
    bed.decide(&request(&whole, 7, NOW), Some(2));
    assert_eq!(
        bed.holders(&whole, NOW + 50 * MS),
        [(0, 2, 0), (2, 1, 6)],
        "the index's two holders, and the worker sent the prompt"
    );
    assert_eq!(bed.holders(&whole, NOW + 201 * MS), [(0, 2, 0), (2, 1, 0)]);
}

#[test]
fn under_an_accounting_time_a_spill_names_the_new_worker_over_blocks_that_stood() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    let later = NOW + 10 * SECOND;
    assert!(
        bed.holders(&prompt(1_000, 4), later).is_empty(),
        "the first placement lies behind the time"
    );
    bed.decide(&request(&prompt(1_000, 6), 7, later), Some(3));
    let shares_four = sibling(1_000, 4, 2);
    assert_eq!(
        bed.holders(&shares_four, later + 100 * MS),
        [(1, 0, 4), (3, 0, 4)]
    );
    assert!(bed.holders(&shares_four, later + 201 * MS).is_empty());
}

#[test]
fn under_an_accounting_time_a_write_stamps_the_block_it_starts_behind() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(1));
    let named = bed.decide(&request(&prompt(1_000, 6), 7, NOW + 150 * MS), Some(1));
    assert_eq!(named.expect("rows").holders, [(1, 0, 4)]);
    assert_eq!(recorded_blocks(&bed), 6);
    let (four, two) = (sibling(1_000, 4, 2), sibling(1_000, 2, 4));
    assert_eq!(bed.holders(&four, NOW + 300 * MS), [(1, 0, 4)]);
    assert!(bed.holders(&two, NOW + 300 * MS).is_empty());
    assert_eq!(bed.holders(&two, NOW + 200 * MS), [(1, 0, 2)]);
}

#[test]
fn under_an_accounting_time_a_kept_write_speaks_by_its_picks_instant() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(7_000, 4), 7, NOW), Some(0));
    assert_eq!(recorded_blocks(&bed), 4);
    let asked = prompt(1_000, 4);
    bed.affinity.while_held(|| {
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert_eq!(recorded_blocks(&bed), 4, "the write is kept, not made");
        assert_eq!(bed.holders(&asked, NOW + 100 * MS), [(2, 0, 4)]);
        assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    });
    bed.decide(&request(&prompt(5_000, 4), 7, NOW + 150 * MS), Some(3));
    assert_eq!(recorded_blocks(&bed), 12);
    assert_eq!(bed.holders(&asked, NOW + 200 * MS), [(2, 0, 4)]);
    assert!(bed.holders(&asked, NOW + 201 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn under_an_accounting_time_a_kept_write_moves_no_later_stamp_back() {
    let bed = accounting_bed(Some(200));
    bed.decide(&request(&prompt(7_000, 4), 7, NOW), Some(0));
    let asked = prompt(1_000, 4);
    bed.affinity.while_held(|| {
        bed.decide(&request(&asked, 7, NOW), Some(2));
        assert_eq!(recorded_blocks(&bed), 4, "the write is kept, not made");
    });
    bed.decide(&request(&asked, 7, NOW + 100 * MS), Some(3));
    assert_eq!(
        recorded_blocks(&bed),
        12,
        "the pick's write, then the kept one"
    );
    assert_eq!(
        bed.holders(&asked, NOW + 300 * MS),
        [(2, 0, 4), (3, 0, 4)],
        "the later stamp stands"
    );
    assert!(bed.holders(&asked, NOW + 301 * MS).is_empty());
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn under_an_accounting_time_a_request_hashed_by_its_text_is_named_nobody() {
    let said = text(1_000, 4);
    let asked = worded(&said);
    for time in [None, Some(200)] {
        let bed = accounting_bed(time);
        let facts = request(&asked, 7, NOW);
        assert_eq!(facts.hash_kind, HashKind::Text);
        bed.decide(&facts, Some(2));
        assert!(bed.holders(&asked, NOW + MS).is_empty(), "{time:?}");
        assert_eq!(recorded_blocks(&bed), 0, "{time:?}: nothing was written");
    }
}

#[test]
fn under_an_accounting_time_a_pairs_side_reads_what_it_sent_inside_the_time() {
    use crate::document::spec::{Bounds, ScoreSpec};

    let asked = prompt(1_000, 4);
    let nobody = [(0, 0); 3];
    for (time, by_size) in [(None, false), (Some(200), false), (Some(200), true)] {
        let spec = paired_as(|mut document| {
            document.bindings[0].matcher.prompt_tokens = by_size.then_some(Bounds {
                min: Some(1),
                max: None,
            });
            for profile in document.profiles.values_mut() {
                for stage in &mut profile.score {
                    if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                        prefix.accounting_ttl_ms = time;
                    }
                }
            }
            document
        });
        let (affinity, _, index) = hosted(true);
        let index = index.expect("the index");
        let other = hashes_of(&prompt(9_000, 1));
        store(&index, 0, &other);
        store(&index, 1, &other);
        let bed = Bed::new(affinity, spec, 3);
        let facts = request(&asked, 7, NOW);
        let (filled, read) = bed.column(&facts, Phase::Prefill);
        assert_eq!(held(&filled), nobody, "{time:?}");
        let read = read.expect("the record speaks for a prefill");
        record_by_column(&bed.pool, Phase::Prefill, &facts, read, &filled, bed.ids[1]);
        let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
        let sent = [(0, 0), (0, 4), (0, 0)];
        match time {
            Some(_) => {
                assert_eq!(side(NOW + 200 * MS), sent, "inside the time");
                assert_eq!(side(NOW + 201 * MS), nobody, "behind the time");
            }
            None => assert_eq!(side(NOW + MS), nobody, "the index speaks for it"),
        }
        let standing = bed.pool.table.load();
        let table = standing.as_deref().expect("the list's table");
        assert_eq!(table.side_reader.timed(), time.is_some());
    }
}

#[test]
fn under_an_accounting_time_the_profile_keeps_its_sample_and_is_named_every_holder() {
    let timed = accounted(Some(200));
    assert_eq!(timed.engine().sample_for(MODEL, Phase::Single), 16);
    let cap = timed.engine().affinity_rows_cap(MODEL, Phase::Single);
    assert_eq!(
        cap,
        u32::MAX,
        "the sample stands, and every holder is named"
    );
    let bed = accounting_bed(Some(200));
    let standing = {
        bed.holders(&prompt(1_000, 4), NOW);
        bed.pool.table.load()
    };
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader(200));
    let (affinity, _, index) = hosted(true);
    store(
        &index.expect("the index"),
        0,
        &hashes_of(&prompt(900_000, 4)),
    );
    let hash = keyed_by_block(accounted_document(Some(200)));
    let hash = AppliedSpec::validate(&hash).expect("the document validates");
    let bed = Bed::new(affinity, hash, 4);
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(2));
    assert!(bed.holders(&prompt(1_000, 4), NOW + MS).is_empty());
    assert_eq!(recorded_blocks(&bed), 0);
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader::EVENTS);
}

#[test]
fn a_model_whose_index_holds_no_block_reads_no_accounting_time() {
    let (affinity, _, _) = hosted(true);
    let bed = Bed::new(affinity, accounted(Some(200)), 4);
    bed.decide(&request(&prompt(1_000, 4), 7, NOW), Some(2));
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list's table");
    assert_eq!(table.reader, Reader::EVENTS);
    assert!(!table.named_by_record());
}

fn paired_accounting_bed(time: Option<u64>) -> Bed {
    use crate::document::spec::ScoreSpec;

    let spec = paired_as(|mut document| {
        for profile in document.profiles.values_mut() {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    prefix.accounting_ttl_ms = time;
                }
            }
        }
        document
    });
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(9_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    Bed::new(affinity, spec, 3)
}

#[test]
fn under_an_accounting_time_an_older_write_preserves_a_newer_queued_stamp() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = paired_accounting_bed(Some(200));
                let asked = prompt(1_000, 4);
                let early = request(&asked, 7, NOW);
                let (early_col, early_read) = bed.column(&early, Phase::Prefill);
                let early_read = early_read.expect("the record speaks for a prefill");
                let late = request(&asked, 7, NOW + 100 * MS);
                let (late_col, late_read) = bed.column(&late, Phase::Prefill);
                let late_read = late_read.expect("the record speaks for a prefill");
                bed.affinity.while_held(|| {
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &late,
                        late_read,
                        &late_col,
                        bed.ids[1],
                    );
                });
                record_by_column(
                    &bed.pool,
                    Phase::Prefill,
                    &early,
                    early_read,
                    &early_col,
                    bed.ids[1],
                );
                let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
                let sent = [(0, 0), (0, 4), (0, 0)];
                assert_eq!(side(NOW + 201 * MS), sent);
                assert_eq!(side(NOW + 300 * MS), sent);
                assert_eq!(side(NOW + 301 * MS), [(0, 0); 3]);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_longer_write_preserves_a_shorter_queued_prefix_stamp() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&three, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW + 210 * MS), Some(1));
                });
                bed.decide(&request(&four, 7, NOW + 220 * MS), Some(1));
                assert_eq!(bed.holders(&two, NOW + 231 * MS), [(1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 410 * MS), [(1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 411 * MS).is_empty());
                assert_eq!(bed.holders(&four, NOW + 420 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 421 * MS).is_empty());
                assert!(bed.holders(&prompt(1_000, 1), NOW + 231 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_delayed_fresh_write_moves_no_later_stamp_back() {
    let bed = paired_accounting_bed(Some(200));
    let asked = prompt(1_000, 4);
    let early = request(&asked, 7, NOW);
    let (early_col, early_read) = bed.column(&early, Phase::Prefill);
    let early_read = early_read.expect("the record speaks for a prefill");
    let late = request(&asked, 7, NOW + 100 * MS);
    let (late_col, late_read) = bed.column(&late, Phase::Prefill);
    let late_read = late_read.expect("the record speaks for a prefill");
    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &late,
        late_read,
        &late_col,
        bed.ids[1],
    );
    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &early,
        early_read,
        &early_col,
        bed.ids[0],
    );
    let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
    let both = [(0, 4), (0, 4), (0, 0)];
    assert_eq!(side(NOW + 201 * MS), both);
    assert_eq!(side(NOW + 300 * MS), both);
    assert_eq!(side(NOW + 301 * MS), [(0, 0); 3]);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn under_an_accounting_time_chained_held_merges_preserve_prefix_stamps() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&three, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW + 210 * MS), Some(1));
                    bed.decide(&request(&four, 7, NOW + 220 * MS), Some(1));
                    assert_eq!(bed.holders(&two, NOW + 410 * MS), [(1, 0, 2)]);
                    assert_eq!(bed.holders(&four, NOW + 420 * MS), [(1, 0, 4)]);
                });
                bed.decide(&request(&prompt(5_000, 2), 7, NOW + 225 * MS), Some(3));
                assert_eq!(bed.holders(&two, NOW + 231 * MS), [(1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 410 * MS), [(1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 411 * MS).is_empty());
                assert_eq!(bed.holders(&four, NOW + 420 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 421 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_longer_older_write_keeps_a_shorter_queued_prefix_live() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = paired_accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let four = prompt(1_000, 4);
                let early = request(&four, 7, NOW);
                let (early_col, early_read) = bed.column(&early, Phase::Prefill);
                let early_read = early_read.expect("the record speaks for a prefill");
                let late = request(&two, 7, NOW + 100 * MS);
                let (late_col, late_read) = bed.column(&late, Phase::Prefill);
                let late_read = late_read.expect("the record speaks for a prefill");
                let unheard = prompt(3_000, 4);
                let unheard_early = request(&unheard, 7, NOW);
                let (unheard_col, unheard_read) = bed.column(&unheard_early, Phase::Prefill);
                let unheard_read = unheard_read.expect("the record speaks for a prefill");
                let side = |asked: &PromptHashes, now: u64| {
                    held(&bed.column(&request(asked, 7, now), Phase::Prefill).0)
                };
                bed.affinity.while_held(|| {
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &late,
                        late_read,
                        &late_col,
                        bed.ids[1],
                    );
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &early,
                        early_read,
                        &early_col,
                        bed.ids[1],
                    );
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &unheard_early,
                        unheard_read,
                        &unheard_col,
                        bed.ids[2],
                    );
                    assert_eq!(side(&four, NOW + 200 * MS), [(0, 0), (0, 4), (0, 0)]);
                    assert_eq!(side(&four, NOW + 201 * MS), [(0, 0); 3]);
                    assert_eq!(side(&four, NOW + 250 * MS), [(0, 0); 3]);
                    assert_eq!(side(&two, NOW + 300 * MS), [(0, 0), (0, 2), (0, 0)]);
                    assert_eq!(side(&two, NOW + 301 * MS), [(0, 0); 3]);
                    assert_eq!(side(&unheard, NOW + 250 * MS), [(0, 0), (0, 0), (0, 4)]);
                });
                let other = prompt(5_000, 2);
                let flush = request(&other, 7, NOW + 120 * MS);
                let (flush_col, flush_read) = bed.column(&flush, Phase::Prefill);
                let flush_read = flush_read.expect("the record speaks for a prefill");
                record_by_column(
                    &bed.pool,
                    Phase::Prefill,
                    &flush,
                    flush_read,
                    &flush_col,
                    bed.ids[0],
                );
                assert_eq!(side(&two, NOW + 300 * MS), [(0, 0), (0, 2), (0, 0)]);
                assert_eq!(side(&two, NOW + 301 * MS), [(0, 0); 3]);
                assert_eq!(side(&four, NOW + 200 * MS), [(0, 0), (0, 4), (0, 0)]);
                assert_eq!(side(&four, NOW + 201 * MS), [(0, 0); 3]);
                assert_eq!(side(&unheard, NOW + 250 * MS), [(0, 0), (0, 0), (0, 4)]);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_multi_slice_writes_drain_carried_prefix_stamps() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let twenty_four = prompt(1_000, 24);
                let twenty_two = prompt(1_000, 22);
                let twenty_one = prompt(1_000, 21);
                let two = prompt(1_000, 2);
                bed.decide(&request(&twenty_two, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW + 210 * MS), Some(1));
                    bed.decide(&request(&twenty_one, 7, NOW + 215 * MS), Some(1));
                });
                bed.decide(&request(&twenty_four, 7, NOW + 220 * MS), Some(1));
                assert_eq!(bed.holders(&two, NOW + 410 * MS), [(1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 411 * MS).is_empty());
                assert_eq!(bed.holders(&twenty_one, NOW + 415 * MS), [(1, 0, 21)]);
                assert!(bed.holders(&twenty_one, NOW + 416 * MS).is_empty());
                assert_eq!(bed.holders(&twenty_four, NOW + 420 * MS), [(1, 0, 24)]);
                assert!(bed.holders(&twenty_four, NOW + 421 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_queued_repeat_refreshes_only_its_deepest_block() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let four = prompt(1_000, 4);
                bed.decide(&request(&four, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&two, NOW + 200 * MS), [(1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 201 * MS).is_empty());
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                    assert!(bed.holders(&four, NOW + 351 * MS).is_empty());
                });
                bed.decide(&request(&prompt(5_000, 2), 7, NOW + 160 * MS), Some(3));
                assert_eq!(bed.holders(&two, NOW + 200 * MS), [(1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 201 * MS).is_empty());
                assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 351 * MS).is_empty());

                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 400 * MS), Some(1));
                    assert!(bed.holders(&two, NOW + 410 * MS).is_empty());
                    assert_eq!(bed.holders(&four, NOW + 600 * MS), [(1, 0, 4)]);
                    assert!(bed.holders(&four, NOW + 601 * MS).is_empty());
                });
                bed.decide(&request(&prompt(6_000, 2), 7, NOW + 410 * MS), Some(3));
                assert!(bed.holders(&two, NOW + 410 * MS).is_empty());
                assert_eq!(bed.holders(&four, NOW + 600 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 601 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_overflowing_carried_ends_stay_queued_and_account_evictions() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let ten = prompt(1_000, 10);
                let refresh = NOW + 250 * MS;
                bed.decide(&request(&ten, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    for depth in 2..=9 {
                        bed.decide(&request(&prompt(1_000, depth), 7, refresh), Some(1));
                    }
                    bed.decide(&request(&prompt(1_000, 1), 7, refresh), Some(1));
                });
                bed.decide(&request(&ten, 7, refresh), Some(1));
                for depth in 1..=10 {
                    let prefix = prompt(1_000, depth);
                    assert_eq!(
                        bed.holders(&prefix, refresh + 200 * MS),
                        [(1, 0, depth)],
                        "depth {depth} refreshed"
                    );
                    assert!(
                        bed.holders(&prefix, refresh + 201 * MS).is_empty(),
                        "depth {depth} expired"
                    );
                }
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let ten = prompt(1_000, 10);
                let refresh = NOW + 250 * MS;
                bed.decide(&request(&ten, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    for depth in 2..=9 {
                        bed.decide(&request(&prompt(1_000, depth), 7, refresh), Some(1));
                    }
                    bed.decide(&request(&prompt(1_000, 1), 7, refresh), Some(1));
                    bed.decide(&request(&ten, 7, refresh), Some(1));
                    assert_eq!(bed.affinity.left_out(), 0);
                    for more in 2..9 {
                        bed.decide(&request(&prompt(1_000 * more, 2), 7, refresh), Some(1));
                    }
                    assert_eq!(bed.affinity.left_out(), 1);
                });
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_concurrent_commit_does_not_hide_a_queued_prefix() {
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let wait_for = |cell: &AtomicUsize, want: usize, stop: &AtomicBool| -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut spins = 0u32;
        while cell.load(Ordering::Acquire) != want {
            if stop.load(Ordering::Acquire) {
                return cell.load(Ordering::Acquire) == want;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) {
                assert!(Instant::now() < deadline, "timed out waiting for peer");
                thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        true
    };

    let bed = accounting_bed(Some(200));
    assert!(bed.holders(&prompt(9_000, 1), NOW).is_empty());
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list table");
    let record = table.record.as_deref().expect("the prefix record");
    record.bound_to(100_000);
    let rounds: Vec<(PromptHashes, PromptHashes, Vec<u64>)> = (0..16u32)
        .map(|round| {
            let base = 10_000 + round * 16;
            let three = prompt(base, 3);
            let two = prompt(base, 2);
            let mut folded = Vec::new();
            table.fold_keys(&mut folded, &request(&three, 7, NOW));
            (three, two, folded)
        })
        .collect();
    let turn = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let _stop = Stop(&stop);
            for (round, (_, _, folded)) in rounds.iter().enumerate() {
                let want = round * 2 + 1;
                if !wait_for(&turn, want, &stop) {
                    return;
                }
                turn.store(want + 1, Ordering::Release);
                for _ in 0..(round * 2) {
                    std::hint::spin_loop();
                }
                record.predictor.write().record_stamped(
                    folded,
                    folded.len(),
                    0,
                    bed.ids[1],
                    tick_of(NOW),
                    (stamp_of(NOW), &[]),
                );
                done.store(round + 1, Ordering::Release);
            }
        });
        let reader = scope.spawn(|| {
            let _stop = Stop(&stop);
            let mut keys = Vec::new();
            let mut deepest = Vec::new();
            for (round, (three, two, folded)) in rounds.iter().enumerate() {
                {
                    let mut predictor = record.predictor.write();
                    for extra in 0..2_000u64 {
                        predictor.record_behind(&folded[..2], 0, WorkerId(10_000 + extra), 1);
                    }
                }
                with_buffers(|buffers| buffers.waiting.writes.clear());
                bed.affinity.while_held(|| {
                    bed.decide(&request(three, 7, NOW), Some(1));
                });
                let facts = request(two, 7, NOW + 50 * MS);
                let signal = round * 2 + 1;
                turn.store(signal, Ordering::Release);
                if !wait_for(&turn, signal + 1, &stop) {
                    return;
                }
                let (blocks, _) = with_buffers(|buffers| {
                    table.read_written(
                        record,
                        &facts,
                        table.reader,
                        (&mut keys, &mut deepest),
                        &buffers.waiting,
                    )
                });
                if !wait_for(&done, round + 1, &stop) {
                    return;
                }
                assert_eq!(blocks, 2, "round {round}: queued hit turned into miss");
                assert!(
                    deepest.contains(&bed.ids[1]),
                    "round {round}: worker 1 missing from deepest"
                );
                completed.store(round + 1, Ordering::Release);
            }
            with_buffers(|buffers| buffers.waiting.writes.clear());
        });
        writer.join().expect("the writer");
        reader.join().expect("the reader");
    });
    assert_eq!(completed.load(Ordering::Acquire), rounds.len());
}

#[test]
fn under_an_accounting_time_an_expired_seventeen_block_repeat_agrees_at_the_slice_boundary() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let sixteen = prompt(1_000, 16);
                let seventeen = prompt(1_000, 17);
                bed.decide(&request(&seventeen, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&seventeen, 7, NOW + 250 * MS), Some(1));
                    assert!(bed.holders(&sixteen, NOW + 300 * MS).is_empty());
                    assert_eq!(bed.holders(&seventeen, NOW + 450 * MS), [(1, 0, 17)]);
                    assert!(bed.holders(&seventeen, NOW + 451 * MS).is_empty());
                });
                bed.decide(&request(&prompt(5_000, 2), 7, NOW + 260 * MS), Some(3));
                assert!(bed.holders(&sixteen, NOW + 300 * MS).is_empty());
                assert_eq!(bed.holders(&seventeen, NOW + 450 * MS), [(1, 0, 17)]);
                assert!(bed.holders(&seventeen, NOW + 451 * MS).is_empty());

                let carried_sixteen = prompt(2_000, 16);
                let carried_seventeen = prompt(2_000, 17);
                bed.decide(&request(&carried_seventeen, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&carried_sixteen, 7, NOW + 240 * MS), Some(1));
                    bed.decide(&request(&carried_seventeen, 7, NOW + 250 * MS), Some(1));
                    assert_eq!(bed.holders(&carried_sixteen, NOW + 440 * MS), [(1, 0, 16)]);
                    assert!(bed.holders(&carried_sixteen, NOW + 441 * MS).is_empty());
                    assert_eq!(
                        bed.holders(&carried_seventeen, NOW + 450 * MS),
                        [(1, 0, 17)]
                    );
                });
                bed.decide(&request(&prompt(6_000, 2), 7, NOW + 260 * MS), Some(3));
                assert_eq!(bed.holders(&carried_sixteen, NOW + 440 * MS), [(1, 0, 16)]);
                assert!(bed.holders(&carried_sixteen, NOW + 441 * MS).is_empty());
                assert_eq!(
                    bed.holders(&carried_seventeen, NOW + 450 * MS),
                    [(1, 0, 17)]
                );
                assert!(bed.holders(&carried_seventeen, NOW + 451 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_queued_live_stamp_names_the_whole_block_group() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let four = prompt(1_000, 4);
                bed.decide(&request(&four, 7, NOW), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 150 * MS), Some(0));
                    bed.decide(&request(&two, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                bed.decide(&request(&prompt(5_000, 2), 7, NOW + 160 * MS), Some(3));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());

                let fresh = prompt(2_000, 2);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&fresh, 7, NOW), Some(0));
                    bed.decide(&request(&fresh, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&fresh, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                });
                bed.decide(&request(&prompt(6_000, 2), 7, NOW + 160 * MS), Some(3));
                assert_eq!(bed.holders(&fresh, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_held_before_caps_inferred_depth_to_predictor_bound() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let four = prompt(1_000, 4);
                let five = prompt(1_000, 5);
                let six = prompt(1_000, 6);
                bed.decide(&request(&four, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&six, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&five, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&four, NOW + 250 * MS), [(1, 0, 4)]);
                    assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                    assert!(bed.holders(&four, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&four, NOW + 250 * MS), [(1, 0, 4)]);
                assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let four = prompt(1_000, 4);
                let five = prompt(1_000, 5);
                let six = prompt(1_000, 6);
                bed.decide(&request(&four, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(5);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&six, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&five, 7, NOW + 150 * MS), Some(1));
                    assert!(bed.holders(&four, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&five, NOW + 350 * MS), [(1, 0, 5)]);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&four, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&five, NOW + 350 * MS), [(1, 0, 5)]);
                assert!(bed.holders(&five, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_held_before_accounts_for_protected_shared_prefix_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(5);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&three, NOW + 350 * MS), [(0, 0, 3)]);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&three, NOW + 350 * MS), [(0, 0, 3)]);
                assert!(bed.holders(&three, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&two, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                bed.decide(&request(&four, 7, NOW), Some(1));
                bed.decide(&request(&two, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(6);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_live_committed_match_names_queued_holders_at_the_same_depth() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let four = prompt(1_000, 4);
                bed.decide(&request(&four, 7, NOW), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 150 * MS), Some(0));
                    bed.decide(&request(&two, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&two, NOW + 200 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 201 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                bed.decide(&request(&prompt(5_000, 2), 7, NOW + 160 * MS), Some(3));
                assert_eq!(bed.holders(&two, NOW + 200 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 201 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());

                let fresh = prompt(2_000, 2);
                bed.decide(&request(&fresh, 7, NOW + 100 * MS), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&fresh, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&fresh, NOW + 200 * MS), [(0, 0, 2), (1, 0, 2)]);
                });
                bed.decide(&request(&prompt(6_000, 2), 7, NOW + 160 * MS), Some(3));
                assert_eq!(bed.holders(&fresh, NOW + 200 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&fresh, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&fresh, NOW + 351 * MS).is_empty());

                let (affinity, _, _) = hosted(false);
                let untimed = Bed::new(affinity, recorded("cache_aware"), 4);
                untimed.decide(&request(&two, 7, NOW), Some(0));
                untimed.affinity.while_held(|| {
                    untimed.decide(&request(&two, 7, NOW), Some(1));
                    assert_eq!(untimed.holders(&two, NOW), [(0, 0, 2), (1, 0, 2)]);
                });
                untimed.decide(&request(&prompt(7_000, 2), 7, NOW), Some(3));
                assert_eq!(untimed.holders(&two, NOW), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.affinity.left_out(), 0);
                assert_eq!(untimed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_held_before_accounts_for_earlier_queued_evictions() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                let other = prompt(9_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(1));
                bed.decide(&request(&two, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(6);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&three, NOW + 250 * MS), [(0, 0, 3), (1, 0, 3)]);
                    assert_eq!(bed.holders(&three, NOW + 350 * MS), [(0, 0, 3), (1, 0, 3)]);
                    assert!(bed.holders(&three, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&three, NOW + 250 * MS), [(0, 0, 3)]);
                assert_eq!(bed.holders(&three, NOW + 350 * MS), [(0, 0, 3)]);
                assert!(bed.holders(&three, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let four = prompt(1_000, 4);
                let other = prompt(9_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&four, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                let other = prompt(9_000, 2);
                bed.decide(&request(&two, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&other, 7, NOW + 50 * MS), Some(1));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_multiple_standing_writes_build_at_most_one_replay_window() {
    use crate::tracking::prefix_predictor::{
        tests::{replay_window_stats, reset_replay_window_stats},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                let other = prompt(9_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(12);
                for w in [1, 2] {
                    bed.decide(&request(&four, 7, NOW), Some(w));
                }
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW + 10 * MS), Some(3));
                    for w in [0, 1, 2] {
                        bed.decide(&request(&four, 7, NOW + 150 * MS), Some(w));
                    }
                    reset_replay_window_stats();
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 1, "expected at most one replay window per read");
                    assert_eq!(built, 1);
                    assert!(work <= PrefixPredictor::REPLAY_WINDOW_CAP);

                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(3));
                    reset_replay_window_stats();
                    assert_eq!(
                        bed.holders(&two, NOW + 250 * MS),
                        [(0, 0, 2), (1, 0, 2), (2, 0, 2), (3, 0, 2)]
                    );
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 1, "expected at most one replay window per read");
                    assert_eq!(built, 1);
                    assert!(work <= PrefixPredictor::REPLAY_WINDOW_CAP);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(
                    bed.holders(&two, NOW + 250 * MS),
                    [(0, 0, 2), (1, 0, 2), (2, 0, 2), (3, 0, 2)]
                );
                assert_eq!(
                    bed.holders(&two, NOW + 350 * MS),
                    [(0, 0, 2), (1, 0, 2), (2, 0, 2), (3, 0, 2)]
                );
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_oversized_standing_write_caps_replay_and_falls_back() {
    use crate::tracking::prefix_predictor::{
        tests::{replay_window_stats, reset_replay_window_stats},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                for k in 0..499u32 {
                    let filler = prompt(2_000_000 + k * 1_000, 4);
                    bed.decide(&request(&filler, 7, NOW), Some(1));
                }
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(2_000);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let oversized = prompt(5_000_000, 400);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&oversized, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    reset_replay_window_stats();
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 0, "oversized standing write must bypass replay");
                    assert_eq!(built, 0);
                    assert_eq!(work, 0);

                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(3));
                    reset_replay_window_stats();
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (3, 0, 2)]);
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 0, "oversized standing write must bypass replay");
                    assert_eq!(built, 0);
                    assert_eq!(work, 0);
                });
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                let other = prompt(9_000, 4);
                for k in 0..50u32 {
                    let deep = prompt(2_000_000 + k * 1_000, 40);
                    bed.decide(&request(&deep, 7, NOW), Some(2));
                }
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(2_008);
                bed.decide(&request(&four, 7, NOW), Some(0));
                bed.decide(&request(&four, 7, NOW), Some(1));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW + 10 * MS), Some(3));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(1));
                    reset_replay_window_stats();
                    assert!(bed.holders(&two, NOW + 250 * MS).is_empty());
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 1, "capped window must not retry per standing write");
                    assert_eq!(built, 0, "oversized predictor window must fall back");
                    assert!(work <= PrefixPredictor::REPLAY_WINDOW_CAP);
                });
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_replay_restricts_inferred_holdings_to_achievable_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let four = prompt(1_000, 4);
                let five = prompt(1_000, 5);
                let sixty_four = prompt(1_000, 64);
                bed.decide(&request(&four, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&sixty_four, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&five, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&four, NOW + 250 * MS), [(1, 0, 4)]);
                    assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                    assert!(bed.holders(&four, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&four, NOW + 250 * MS), [(1, 0, 4)]);
                assert_eq!(bed.holders(&four, NOW + 350 * MS), [(1, 0, 4)]);
                assert!(bed.holders(&four, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let four = prompt(1_000, 4);
                let five = prompt(1_000, 5);
                let sixty_four = prompt(1_000, 64);
                bed.decide(&request(&four, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(5);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&sixty_four, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&five, 7, NOW + 150 * MS), Some(1));
                    assert!(bed.holders(&four, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&five, NOW + 350 * MS), [(1, 0, 5)]);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&four, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&five, NOW + 350 * MS), [(1, 0, 5)]);
                assert!(bed.holders(&five, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let sixty_four = prompt(1_000, 64);
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&sixty_four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&two, NOW + 250 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                let four = prompt(1_000, 4);
                let sixty_four = prompt(1_000, 64);
                bed.decide(&request(&four, 7, NOW), Some(2));
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(8);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(2));
                    bed.decide(&request(&sixty_four, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&three, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(
                        bed.holders(&two, NOW + 250 * MS),
                        [(0, 0, 2), (1, 0, 2), (2, 0, 2)]
                    );
                    assert_eq!(
                        bed.holders(&two, NOW + 350 * MS),
                        [(0, 0, 2), (1, 0, 2), (2, 0, 2)]
                    );
                    assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(
                    bed.holders(&two, NOW + 250 * MS),
                    [(0, 0, 2), (1, 0, 2), (2, 0, 2)]
                );
                assert_eq!(
                    bed.holders(&two, NOW + 350 * MS),
                    [(0, 0, 2), (1, 0, 2), (2, 0, 2)]
                );
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_long_chain_probe_preserves_eviction_aware_refresh() {
    use crate::tracking::prefix_predictor::{
        tests::{replay_window_stats, reset_replay_window_stats},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let chain = prompt(1_000, 257);
                let prefix = prompt(1_000, 256);
                let unrelated = prompt(9_000, 1);
                bed.decide(&request(&chain, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(257);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&unrelated, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&chain, 7, NOW + 150 * MS), Some(0));
                    reset_replay_window_stats();
                    assert_eq!(bed.holders(&prefix, NOW + 250 * MS), [(0, 0, 256)]);
                    let (calls, built, work) = replay_window_stats();
                    assert_eq!(calls, 1);
                    assert_eq!(built, 1);
                    assert!(work <= PrefixPredictor::REPLAY_WINDOW_CAP);
                    assert_eq!(bed.holders(&prefix, NOW + 350 * MS), [(0, 0, 256)]);
                    assert!(bed.holders(&prefix, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&prefix, NOW + 250 * MS), [(0, 0, 256)]);
                assert_eq!(bed.holders(&prefix, NOW + 350 * MS), [(0, 0, 256)]);
                assert!(bed.holders(&prefix, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let chain = prompt(1_000, 257);
                let prefix = prompt(1_000, 256);
                let oversized = prompt(9_000, 64);
                bed.decide(&request(&chain, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(257);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&oversized, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&chain, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&prefix, NOW + 250 * MS), [(0, 0, 256)]);
                    assert_eq!(bed.holders(&prefix, NOW + 350 * MS), [(0, 0, 256)]);
                    assert!(bed.holders(&prefix, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&prefix, NOW + 250 * MS), [(0, 0, 256)]);
                assert_eq!(bed.holders(&prefix, NOW + 350 * MS), [(0, 0, 256)]);
                assert!(bed.holders(&prefix, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_mid_read_flush_of_uncommitted_worker_uses_one_snapshot() {
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let wait_for = |cell: &AtomicUsize, want: usize, stop: &AtomicBool| -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut spins = 0u32;
        while cell.load(Ordering::Acquire) != want {
            if stop.load(Ordering::Acquire) {
                return cell.load(Ordering::Acquire) == want;
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) {
                assert!(Instant::now() < deadline, "timed out waiting for peer");
                thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        true
    };

    let bed = accounting_bed(Some(200));
    let two = prompt(1_000, 2);
    let four_0 = hashed(&[tokens(1_000, 2), tokens(200_000, 2)].concat());
    let four_1 = hashed(&[tokens(1_000, 2), tokens(300_000, 2)].concat());
    let four_2 = hashed(&[tokens(1_000, 2), tokens(400_000, 2)].concat());
    let four_3 = hashed(&[tokens(1_000, 2), tokens(500_000, 2)].concat());
    bed.decide(&request(&four_0, 7, NOW), Some(0));
    bed.decide(&request(&four_2, 7, NOW), Some(2));
    bed.decide(&request(&four_3, 7, NOW), Some(3));
    for k in 0..45u32 {
        let filler = prompt(2_000_000 + k * 1_000, 4);
        bed.decide(&request(&filler, 7, NOW), Some(3));
    }
    let standing = bed.pool.table.load();
    let table = standing.as_deref().expect("the list table");
    let record = table.record.as_deref().expect("the prefix record");
    record.bound_to(192);
    assert!(!record.predictor.read().holds(bed.ids[1]));

    let turn = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let rounds = 64usize;
    thread::scope(|scope| {
        let flusher = scope.spawn(|| {
            let _stop = Stop(&stop);
            for round in 0..rounds {
                let want = round * 2 + 1;
                if !wait_for(&turn, want, &stop) {
                    return;
                }
                turn.store(want + 1, Ordering::Release);
                for _ in 0..(round * 25) {
                    std::hint::spin_loop();
                }
                bed.affinity.forget_prefixes(&[bed.ids[1]]);
                done.store(round + 1, Ordering::Release);
            }
        });
        let reader = scope.spawn(|| {
            let _stop = Stop(&stop);
            let mut keys = Vec::new();
            let mut deepest = Vec::new();
            for round in 0..rounds {
                with_buffers(|buffers| buffers.waiting.writes.clear());
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four_3, 7, NOW + 10 * MS), Some(3));
                    bed.decide(&request(&four_2, 7, NOW + 150 * MS), Some(2));
                    bed.decide(&request(&four_1, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&four_0, 7, NOW + 150 * MS), Some(0));
                });
                let facts = request(&two, 7, NOW + 250 * MS);
                let signal = round * 2 + 1;
                turn.store(signal, Ordering::Release);
                if !wait_for(&turn, signal + 1, &stop) {
                    return;
                }
                let (_, read) = with_buffers(|buffers| {
                    table.read_written(
                        record,
                        &facts,
                        table.reader,
                        (&mut keys, &mut deepest),
                        &buffers.waiting,
                    )
                });
                if !wait_for(&done, round + 1, &stop) {
                    return;
                }
                if read.blocks > 0 {
                    assert!(
                        deepest.contains(&bed.ids[1]),
                        "round {round}: flushed uncommitted worker skipped by standing() but replayed into sim: deepest={deepest:?}"
                    );
                }
            }
            with_buffers(|buffers| buffers.waiting.writes.clear());
        });
        reader.join().expect("reader");
        flusher.join().expect("flusher");
    });
}

#[test]
fn under_an_accounting_time_in_flight_flush_keeps_matching_epoch_queued_extension() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let one = prompt(1_000, 1);
                let two = prompt(1_000, 2);
                let other = prompt(9_000, 1);
                bed.decide(&request(&one, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW), Some(1));
                });
                bed.affinity.forget_prefixes(&[bed.ids[1]]);
                let epoch = bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW), Some(0));
                    let epoch = bed.affinity.flushes.advance(None, &[bed.ids[0]]);
                    assert_eq!(bed.holders(&two, NOW), [(0, 0, 2)]);
                    epoch
                });
                record.forget_many(&[bed.ids[0]], Some(epoch));
                assert!(bed.holders(&two, NOW).is_empty());
                with_buffers(|buffers| buffers.waiting.writes.clear());
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_extra_drops_evicted_queued_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p4 = prompt(1_000, 4);
                let c40 = prompt(9_000, 40);
                assert!(bed.holders(&p2, NOW).is_empty());
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                assert_eq!(record.predictor.read().len(), 0);
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p2, 7, NOW), Some(1));
                    bed.decide(&request(&c40, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&p4, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&p3, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3)]);
                    assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3)]);
                assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_replay_recomputes_room_and_keep_per_slice() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p16 = prompt(1_000, 16);
                let p17 = prompt(1_000, 17);
                let p23 = prompt(1_000, 23);
                let p24 = prompt(1_000, 24);
                let p40 = prompt(1_000, 40);
                bed.decide(&request(&p24, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(40);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p24, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p23, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p24, NOW + 350 * MS), [(0, 0, 24), (1, 0, 24)]);
                    assert!(bed.holders(&p24, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p23, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p24, NOW + 350 * MS), [(0, 0, 24)]);
                assert!(bed.holders(&p24, NOW + 351 * MS).is_empty());
                assert_eq!(bed.holders(&p16, NOW + 200 * MS), [(0, 0, 16), (1, 0, 16)]);
                assert_eq!(bed.holders(&p17, NOW + 200 * MS), [(0, 0, 17)]);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_evict_margin_tracks_parents_becoming_leaves() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let x = prompt(1_000, 1);
                let xy = prompt(1_000, 2);
                let a = prompt(2_000, 1);
                let ab = prompt(2_000, 2);
                let u40 = prompt(9_000, 40);
                bed.decide(&request(&xy, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(42);
                bed.decide(&request(&x, 7, NOW + MS), Some(0));
                bed.decide(&request(&ab, 7, NOW + 2 * MS), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&ab, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&a, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&ab, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&ab, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&a, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&ab, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&ab, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_replay_window_preserves_pending_sweep_work() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p258 = prompt(1_000, 258);
                let p256 = prompt(1_000, 256);
                let p1 = prompt(1_000, 1);
                let u1 = prompt(9_000, 1);
                let u2 = prompt(10_000, 1);
                bed.decide(&request(&p258, 7, NOW), Some(0));
                bed.decide(&request(&p1, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(259);
                bed.affinity.forget_prefixes(&[bed.ids[1]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u1, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&u2, 7, NOW + 20 * MS), Some(3));
                    bed.decide(&request(&p258, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p256, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p258, NOW + 350 * MS), [(0, 0, 258)]);
                    assert!(bed.holders(&p258, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p256, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p258, NOW + 350 * MS), [(0, 0, 258)]);
                assert!(bed.holders(&p258, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_fallback_bounds_ancestor_walks_per_read() {
    use crate::tracking::prefix_predictor::{
        tests::{reset_walk_steps, walk_steps},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let base_tokens = tokens(1_000, 1_999);
                let long = hashed(&[base_tokens.clone(), tokens(50_000, 1)].concat());
                let query = prompt(1_000, 1_998);
                for w in 0..4u32 {
                    bed.decide(&request(&long, 7, NOW), Some(w));
                }
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(10_000);
                bed.affinity.while_held(|| {
                    for step in 0..8u32 {
                        let pick = step % 4;
                        let ext = hashed(
                            &[base_tokens.clone(), tokens(200_000 + step * 100, 2)].concat(),
                        );
                        bed.decide(&request(&ext, 7, NOW + 150 * MS), Some(pick));
                    }
                    reset_walk_steps();
                    let _ = bed.holders(&query, NOW + 250 * MS);
                    let steps = walk_steps();
                    assert!(
                        steps <= PrefixPredictor::REPLAY_WINDOW_CAP,
                        "capped fallback walked {steps} ancestors, exceeding cap {}",
                        PrefixPredictor::REPLAY_WINDOW_CAP
                    );
                });
                with_buffers(|buffers| buffers.waiting.writes.clear());
                // Pure repeats of long committed paths skip ancestor walks altogether.
                bed.affinity.while_held(|| {
                    for w in 0..4u32 {
                        bed.decide(&request(&long, 7, NOW + 150 * MS), Some(w));
                    }
                    reset_walk_steps();
                    let _ = bed.holders(&query, NOW + 250 * MS);
                    assert_eq!(walk_steps(), 0);
                });
                with_buffers(|buffers| buffers.waiting.writes.clear());
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_multiple_eviction_steps_for_one_write_do_not_panic() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let a40 = prompt(1_000, 40);
                let a39 = prompt(1_000, 39);
                let b24 = prompt(2_000, 24);
                let c40 = prompt(2_000, 40);
                bed.decide(&request(&a40, 7, NOW), Some(0));
                bed.decide(&request(&b24, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(64);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&c40, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&a40, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&a39, NOW + 250 * MS), [(0, 0, 39)]);
                    assert_eq!(bed.holders(&a39, NOW + 350 * MS), [(0, 0, 39)]);
                    assert!(bed.holders(&a39, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&a39, NOW + 250 * MS), [(0, 0, 39)]);
                assert_eq!(bed.holders(&a39, NOW + 350 * MS), [(0, 0, 39)]);
                assert!(bed.holders(&a39, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_simple_fallback_preserves_achievable_depth_bound() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p257 = prompt(1_000, 257);
                let p258 = prompt(1_000, 258);
                let p259 = prompt(1_000, 259);
                bed.decide(&request(&p257, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(257);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p259, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&p258, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p257, NOW + 250 * MS), [(0, 0, 257)]);
                    assert_eq!(bed.holders(&p257, NOW + 350 * MS), [(0, 0, 257)]);
                    assert!(bed.holders(&p257, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p257, NOW + 250 * MS), [(0, 0, 257)]);
                assert_eq!(bed.holders(&p257, NOW + 350 * MS), [(0, 0, 257)]);
                assert!(bed.holders(&p257, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_eviction_evicts_leaves_not_shared_ancestors() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p4 = prompt(1_000, 4);
                let p40 = prompt(1_000, 40);
                let c2 = prompt(9_000, 2);
                assert!(bed.holders(&p2, NOW).is_empty());
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(44);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p4, 7, NOW), Some(0));
                    bed.decide(&request(&p40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&c2, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p3, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3), (1, 0, 3)]);
                    assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3), (1, 0, 3)]);
                assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_shorter_queued_repeat_does_not_retain_evicted_holdings() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p4 = prompt(1_000, 4);
                let b40 = prompt(9_000, 40);
                assert!(bed.holders(&p1, NOW).is_empty());
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p4, 7, NOW), Some(0));
                    bed.decide(&request(&p3, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&b40, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_sweep_excludes_already_evicted_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let d1 = prompt(8_000, 1);
                let a1 = prompt(1_000, 1);
                let a2 = prompt(1_000, 2);
                let u40 = prompt(9_000, 40);
                let u1 = prompt(10_000, 1);
                bed.decide(&request(&d1, 7, NOW), Some(3));
                bed.decide(&request(&a2, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(42);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&u1, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&a2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&a1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&a1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_sweep_prioritizes_waiting_parents() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let a1 = prompt(1_000, 1);
                let a2 = prompt(1_000, 2);
                let d33 = prompt(2_000, 33);
                let d1 = prompt(3_000, 1);
                let u40 = prompt(9_000, 40);
                let u34 = prompt(10_000, 34);
                bed.decide(&request(&a2, 7, NOW), Some(0));
                bed.decide(&request(&d33, 7, NOW), Some(3));
                bed.decide(&request(&d1, 7, NOW), Some(3));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(76);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&u34, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&a2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&a1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&a1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_eviction_history_past_sixteen_steps_retains_later_evictions() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p264 = prompt(1_000, 264);
                let q248 = prompt(2_000, 248);
                let d512 = prompt(9_000, 512);
                bed.decide(&request(&p2, 7, NOW), Some(0));
                bed.decide(&request(&q248, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(512);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p264, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&q248, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&d512, 7, NOW + 30 * MS), Some(3));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_joint_flush_uses_record_applied_snapshot_for_all_slots() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                let other = prompt(9_000, 1);
                bed.decide(&request(&other, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW), Some(0));
                });
                bed.affinity.forget_prefixes(&[bed.ids[2]]);
                let epoch = bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW), Some(1));
                    let epoch = bed
                        .affinity
                        .flushes
                        .advance(None, &[bed.ids[0], bed.ids[1]]);
                    assert_eq!(bed.holders(&two, NOW), [(0, 0, 2), (1, 0, 2)]);
                    epoch
                });
                record.forget_many(&[bed.ids[0], bed.ids[1]], Some(epoch));
                assert!(bed.holders(&two, NOW).is_empty());
                with_buffers(|buffers| buffers.waiting.writes.clear());
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_wide_group_pending_sweep_stays_within_walk_cap() {
    use crate::tracking::prefix_predictor::{
        tests::{reset_walk_steps, walk_steps},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (affinity, _, index) = hosted(true);
                let marker = prompt(900_000, 4);
                store(&index.expect("the index"), 0, &hashes_of(&marker));
                let bed = Bed::new(affinity, accounted(Some(200)), 302);
                let shared = prompt(1_000, 64);
                let query = prompt(1_000, 63);
                let gone = prompt(8_000, 1);
                let other = prompt(9_000, 64);
                for w in 0..300u32 {
                    bed.decide(&request(&shared, 7, NOW), Some(w));
                }
                bed.decide(&request(&gone, 7, NOW), Some(300));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(19_201);
                bed.affinity.forget_prefixes(&[bed.ids[300]]);
                let expected: Vec<_> = (0..300u32).map(|w| (w, 0, 63)).collect();
                bed.affinity.while_held(|| {
                    bed.decide(&request(&other, 7, NOW + 10 * MS), Some(301));
                    bed.decide(&request(&shared, 7, NOW + 150 * MS), Some(0));
                    reset_walk_steps();
                    let queued_250 = bed.holders(&query, NOW + 250 * MS);
                    assert!(
                        walk_steps() <= PrefixPredictor::REPLAY_WINDOW_CAP,
                        "wide group pending sweep walked {} steps, exceeding cap {}",
                        walk_steps(),
                        PrefixPredictor::REPLAY_WINDOW_CAP
                    );
                    assert_eq!(queued_250, expected);
                    assert_eq!(bed.holders(&query, NOW + 350 * MS), expected);
                    assert!(bed.holders(&query, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&query, NOW + 250 * MS), expected);
                assert_eq!(bed.holders(&query, NOW + 350 * MS), expected);
                assert!(bed.holders(&query, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_shorter_queued_repeat_preserves_trie_lru_stamp() {
    for third_worker in [0u32, 3u32] {
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    let bed = accounting_bed(Some(200));
                    let k2 = prompt(1_000, 2);
                    let k3 = prompt(1_000, 3);
                    let k4 = prompt(1_000, 4);
                    let k40 = prompt(1_000, 40);
                    let x40 = prompt(5_000, 40);
                    let u = prompt(9_000, if third_worker == 0 { 38 } else { 36 });
                    let expected_k3 = if third_worker == 0 {
                        vec![(0, 0, 3)]
                    } else {
                        vec![(0, 0, 3), (3, 0, 3)]
                    };
                    assert!(bed.holders(&k2, NOW).is_empty());
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("the model's record"))
                    };
                    record.bound_to(80);
                    bed.affinity.while_held(|| {
                        bed.decide(&request(&k40, 7, NOW), Some(0));
                        bed.decide(&request(&x40, 7, NOW + 10 * MS), Some(1));
                        bed.decide(&request(&k4, 7, NOW + 20 * MS), Some(third_worker));
                        bed.decide(&request(&u, 7, NOW + 30 * MS), Some(2));
                        bed.decide(&request(&k3, 7, NOW + 150 * MS), Some(0));
                        assert!(
                            bed.holders(&k2, NOW + 250 * MS).is_empty(),
                            "third_worker={third_worker}: k0..k3 survive eviction so k2 keeps its expired stamp"
                        );
                        assert_eq!(bed.holders(&k3, NOW + 350 * MS), expected_k3);
                        assert!(bed.holders(&k3, NOW + 351 * MS).is_empty());
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    assert!(
                        bed.holders(&k2, NOW + 250 * MS).is_empty(),
                        "third_worker={third_worker}: post-flush k2 must also be expired"
                    );
                    assert_eq!(bed.holders(&k3, NOW + 350 * MS), expected_k3);
                    assert!(bed.holders(&k3, NOW + 351 * MS).is_empty());
                    assert_eq!(bed.affinity.left_out(), 0);
                })
                .join()
                .expect("the writer");
        });
    }
}

#[test]
fn under_an_accounting_time_capped_eviction_does_not_double_credit_partially_swept_block() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let b1 = prompt(1_000, 1);
                let b2 = prompt(2_000, 1);
                let pad63 = prompt(3_000, 63);
                let pad64 = prompt(3_000, 64);
                let pad66 = prompt(3_000, 66);
                let a39 = prompt(4_000, 39);
                let a40 = prompt(4_000, 40);
                let a41 = prompt(4_000, 41);
                let u3 = prompt(9_000, 3);
                bed.decide(&request(&b1, 7, NOW), Some(1));
                bed.decide(&request(&b1, 7, NOW), Some(3));
                bed.decide(&request(&pad63, 7, NOW), Some(2));
                bed.decide(&request(&b2, 7, NOW), Some(3));
                bed.decide(&request(&pad64, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(108);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&a41, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&u3, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&pad66, 7, NOW + 30 * MS), Some(2));
                    bed.decide(&request(&a40, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&a39, NOW + 250 * MS), [(0, 0, 39)]);
                    assert_eq!(bed.holders(&a39, NOW + 350 * MS), [(0, 0, 39)]);
                    assert!(bed.holders(&a39, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&a39, NOW + 250 * MS), [(0, 0, 39)]);
                assert_eq!(bed.holders(&a39, NOW + 350 * MS), [(0, 0, 39)]);
                assert!(bed.holders(&a39, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_shared_slice_trie_insertion_stays_within_walk_cap() {
    use crate::tracking::prefix_predictor::{
        tests::{reset_walk_steps, walk_steps},
        PrefixPredictor,
    };

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p4096 = prompt(1_000, 4_096);
                assert!(bed.holders(&p1, NOW).is_empty());
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(8_191);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p4096, 7, NOW), Some(0));
                    bed.decide(&request(&p4096, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(2));
                    reset_walk_steps();
                    let holders = bed.holders(&p1, NOW + 250 * MS);
                    let steps = walk_steps();
                    assert!(
                        steps > 0 && steps <= PrefixPredictor::REPLAY_WINDOW_CAP,
                        "shared slice trie insertion walked {steps} steps (expected 1..={})",
                        PrefixPredictor::REPLAY_WINDOW_CAP
                    );
                    assert_eq!(holders, [(0, 0, 1), (1, 0, 1), (2, 0, 1)]);
                    with_buffers(|buffers| {
                        let pred = record.predictor.read();
                        let mask = buffers.waiting.standing_mask(&record, record.epochs().left);
                        let mut cur = CappedCursor::new(&pred, false);
                        assert!(cur.advance_one(0, mask, &buffers.waiting.writes, &pred));
                        assert!(cur.advance_one(1, mask, &buffers.waiting.writes, &pred));
                        assert!(
                            cur.budget < PrefixPredictor::REPLAY_WINDOW_CAP,
                            "trie traversal did not charge cursor budget (remained {})",
                            cur.budget
                        );
                        assert!(
                            cur.segs.len() <= 4,
                            "shared slices shattered trie into {} segments",
                            cur.segs.len()
                        );
                    });
                });
                with_buffers(|buffers| buffers.waiting.writes.clear());

                let p4096_more = prompt(2_000, 4_096);
                record.bound_to(12_287);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p4096_more, 7, NOW), Some(0));
                    bed.decide(&request(&p4096_more, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p4096_more, 7, NOW + 20 * MS), Some(2));
                    with_buffers(|buffers| {
                        let pred = record.predictor.read();
                        let mask = buffers.waiting.standing_mask(&record, record.epochs().left);
                        let mut cur = CappedCursor::new(&pred, false);
                        reset_walk_steps();
                        assert!(cur.advance_one(0, mask, &buffers.waiting.writes, &pred));
                        assert!(cur.advance_one(1, mask, &buffers.waiting.writes, &pred));
                        assert!(!cur.advance_one(2, mask, &buffers.waiting.writes, &pred));
                        assert_eq!(cur.budget, 0);
                        assert!(walk_steps() <= PrefixPredictor::REPLAY_WINDOW_CAP);
                    });
                });
                with_buffers(|buffers| buffers.waiting.writes.clear());
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_recreated_path_does_not_inherit_previous_eviction() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let u40 = prompt(9_000, 40);
                bed.decide(&request(&p2, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(40);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p3, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(2));
                    assert!(
                        bed.holders(&p1, NOW + 250 * MS).is_empty(),
                        "C holds p0..p2 from +20ms so +150ms p2 must not refresh p1"
                    );
                    assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2), (2, 0, 2)]);
                    assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(2, 0, 2)]);
                assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_mixed_committed_and_queued_holders_evict_together() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p2 = prompt(1_000, 2);
                let q38 = prompt(5_000, 38);
                let q39 = prompt(5_000, 39);
                let q40 = prompt(5_000, 40);
                let d4 = prompt(9_000, 4);
                bed.decide(&request(&p2, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(44);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p2, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&q40, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&d4, 7, NOW + 30 * MS), Some(3));
                    bed.decide(&request(&q39, 7, NOW + 150 * MS), Some(2));
                    assert!(
                        bed.holders(&q38, NOW + 250 * MS).is_empty(),
                        "evicting P frees all 4 placements of A and B so Q39..Q40 survive"
                    );
                    assert_eq!(bed.holders(&q39, NOW + 350 * MS), [(2, 0, 39)]);
                    assert!(bed.holders(&q39, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&q38, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&q39, NOW + 350 * MS), [(2, 0, 39)]);
                assert!(bed.holders(&q39, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_internal_queued_end_preserves_lru_position() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p4 = prompt(1_000, 4);
                let p40 = prompt(1_000, 40);
                let q4 = prompt(5_000, 4);
                let d40 = prompt(9_000, 40);
                assert!(bed.holders(&p2, NOW).is_empty());
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(48);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p40, 7, NOW), Some(0));
                    bed.decide(&request(&q4, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p4, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&d40, 7, NOW + 30 * MS), Some(3));
                    bed.decide(&request(&p3, 7, NOW + 150 * MS), Some(2));
                    assert!(
                        bed.holders(&p2, NOW + 250 * MS).is_empty(),
                        "P4 stays newer than Q4 so P1..P4 survive and P2 must not refresh"
                    );
                    assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3), (2, 0, 3)]);
                    assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3), (2, 0, 3)]);
                assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_sweep_counts_eviction_steps_not_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p34 = prompt(1_000, 34);
                let q96 = prompt(5_000, 96);
                bed.decide(&request(&p34, 7, NOW), Some(0));
                bed.decide(&request(&p34, 7, NOW), Some(1));
                bed.decide(&request(&q96, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(98);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&q96, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&p34, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1), (1, 0, 1)]);
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1), (1, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1), (1, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1), (1, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_sweep_keeps_repopulated_chain_live() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let a1 = prompt(1_000, 1);
                let a2 = prompt(1_000, 2);
                let d33 = prompt(2_000, 33);
                let d1 = prompt(3_000, 1);
                let u40 = prompt(2_000, 40);
                let u34 = prompt(10_000, 34);
                bed.decide(&request(&a2, 7, NOW), Some(0));
                bed.decide(&request(&d33, 7, NOW), Some(3));
                bed.decide(&request(&d1, 7, NOW), Some(3));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(76);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&u34, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&a2, 7, NOW + 150 * MS), Some(0));
                    assert!(
                        bed.holders(&a1, NOW + 250 * MS).is_empty(),
                        "u40 repopulates d33 so d1 sweeps and a2 survives without refreshing a1"
                    );
                    assert_eq!(bed.holders(&a2, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&a2, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&a1, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&a2, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&a2, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_sweep_subtracts_swept_holders_from_seg_protection() {
    for d1_first in [false, true] {
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    let bed = accounting_bed(Some(200));
                    let a1 = prompt(1_000, 1);
                    let a2 = prompt(1_000, 2);
                    let d33 = prompt(2_000, 33);
                    let d1 = prompt(3_000, 1);
                    let u40 = prompt(2_000, 40);
                    let u35 = prompt(10_000, 35);
                    if d1_first {
                        bed.decide(&request(&d1, 7, NOW), Some(3));
                    }
                    bed.decide(&request(&a2, 7, NOW), Some(0));
                    bed.decide(&request(&d33, 7, NOW), Some(3));
                    if !d1_first {
                        bed.decide(&request(&d1, 7, NOW), Some(3));
                    }
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("the model's record"))
                    };
                    record.bound_to(76);
                    bed.affinity.forget_prefixes(&[bed.ids[3]]);
                    bed.affinity.while_held(|| {
                        bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                        bed.decide(&request(&u35, 7, NOW + 20 * MS), Some(2));
                        bed.decide(&request(&a2, 7, NOW + 150 * MS), Some(0));
                        assert_eq!(
                            bed.holders(&a1, NOW + 250 * MS),
                            [(0, 0, 1)],
                            "sweeping d33 leaves only A committed so u35 evicts a2 and +150ms refreshes a1 (d1_first={d1_first})"
                        );
                        assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                        assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    assert_eq!(bed.holders(&a1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&a1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&a1, NOW + 351 * MS).is_empty());
                    assert_eq!(bed.affinity.left_out(), 0);
                })
                .join()
                .expect("the writer");
        });
    }
}

#[test]
fn under_an_accounting_time_fallback_preserves_evicted_queued_only_ranges() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let q256 = prompt(5_000, 256);
                let q258 = prompt(5_000, 258);
                bed.decide(&request(&q256, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(259);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p3, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&q258, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(
                        bed.holders(&p1, NOW + 250 * MS),
                        [(0, 0, 1)],
                        "fallback must remember Q258 evicted queued-only P3..P2 so +150ms P2 refreshes P1"
                    );
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_replay_computes_actual_placements_after_step_capped_eviction() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p52 = prompt(1_000, 52);
                let r1 = prompt(3_000, 1);
                let q40 = prompt(5_000, 40);
                bed.decide(&request(&p52, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(41);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&r1, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&q40, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(
                        bed.holders(&p1, NOW + 250 * MS),
                        [(0, 0, 1)],
                        "step-capped R1 leaves occupancy above bound so sweep drops P42, Q40 drops P2, and +150ms refreshes P1"
                    );
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_fallback_preserves_same_write_restored_slice_placements() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p16 = prompt(1_000, 16);
                let p17 = prompt(1_000, 17);
                let p256 = prompt(1_000, 256);
                let q256 = prompt(5_000, 256);
                bed.decide(&request(&p17, 7, NOW), Some(0));
                bed.decide(&request(&q256, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(273);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p256, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p17, 7, NOW + 150 * MS), Some(1));
                    assert!(
                        bed.holders(&p16, NOW + 250 * MS).is_empty(),
                        "B's second slice restores P17 after its first slice evicted it so +150ms B:P17 must not refresh P16"
                    );
                    assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(0, 0, 17), (1, 0, 17)]);
                    assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p16, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(1, 0, 17)]);
                assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_a_delayed_write_does_not_inherit_a_flushed_workers_stamp() {
    let bed = paired_accounting_bed(Some(200));
    let asked = prompt(1_000, 4);
    let early = request(&asked, 7, NOW);
    let (early_col, early_read) = bed.column(&early, Phase::Prefill);
    let early_read = early_read.expect("the record speaks for a prefill");
    let late = request(&asked, 7, NOW + 100 * MS);
    let (late_col, late_read) = bed.column(&late, Phase::Prefill);
    let late_read = late_read.expect("the record speaks for a prefill");
    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &late,
        late_read,
        &late_col,
        bed.ids[1],
    );
    bed.affinity.forget_prefixes(&[bed.ids[1]]);
    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &early,
        early_read,
        &early_col,
        bed.ids[0],
    );
    let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
    assert_eq!(side(NOW + 200 * MS), [(0, 4), (0, 0), (0, 0)]);
    assert_eq!(side(NOW + 201 * MS), [(0, 0); 3]);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn under_an_accounting_time_capped_replay_uses_common_lru_for_touched_committed_and_queued_leaves()
{
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let q40 = prompt(5_000, 40);
                let r2 = prompt(9_000, 2);
                bed.decide(&request(&p3, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(43);
                bed.affinity.sweep();
                bed.affinity.while_held(|| {
                    bed.decide(&request(&q40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p3, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&r2, 7, NOW + 30 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_protected_capacity_excludes_swept_holders() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p4 = prompt(1_000, 4);
                let p40 = prompt(1_000, 40);
                bed.decide(&request(&p2, 7, NOW), Some(0));
                bed.decide(&request(&p2, 7, NOW), Some(3));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p40, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&p4, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&p3, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3)]);
                    assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p2, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p3, NOW + 350 * MS), [(0, 0, 3)]);
                assert!(bed.holders(&p3, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_evict_margin_uses_sweep_adjusted_holder_counts() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let s1 = prompt(5_000, 1);
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let u40 = prompt(7_000, 40);
                let v3 = prompt(9_000, 3);
                bed.decide(&request(&s1, 7, NOW), Some(1));
                bed.decide(&request(&s1, 7, NOW), Some(3));
                bed.decide(&request(&p2, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(44);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(2));
                    bed.decide(&request(&v3, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(0, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(0, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_fallback_achievable_depth_accounts_for_shared_prefixes() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p257 = prompt(1_000, 257);
                let p258 = prompt(1_000, 258);
                let p259 = prompt(1_000, 259);
                bed.decide(&request(&p257, 7, NOW), Some(0));
                bed.decide(&request(&p1, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(258);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p259, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&p258, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&p257, NOW + 250 * MS), [(0, 0, 257)]);
                    assert_eq!(bed.holders(&p257, NOW + 350 * MS), [(0, 0, 257)]);
                    assert!(bed.holders(&p257, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p257, NOW + 250 * MS), [(0, 0, 257)]);
                assert_eq!(bed.holders(&p257, NOW + 350 * MS), [(0, 0, 257)]);
                assert!(bed.holders(&p257, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_capped_replay_shrinks_non_sweep_evicted_suffix_between_slices() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p17 = prompt(1_000, 17);
                let p18 = prompt(1_000, 18);
                let p40 = prompt(1_000, 40);
                let q2 = prompt(5_000, 2);
                bed.decide(&request(&p17, 7, NOW), Some(0));
                bed.decide(&request(&q2, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(34);
                bed.affinity.sweep();
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p18, 7, NOW + 150 * MS), Some(1));
                    assert!(bed.holders(&p17, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p18, NOW + 350 * MS), [(1, 0, 18)]);
                    assert!(bed.holders(&p18, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p17, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p18, NOW + 350 * MS), [(1, 0, 18)]);
                assert!(bed.holders(&p18, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_fallback_uses_confirmed_shortfalls_for_completed_writes() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let q257 = prompt(5_000, 257);
                let r160 = prompt(7_000, 160);
                let s160 = prompt(9_000, 160);
                bed.decide(&request(&q257, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(160);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p3, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&r160, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&s160, 7, NOW + 30 * MS), Some(3));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(1, 0, 1)]);
                    assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(1, 0, 1)]);
                    assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p1, NOW + 250 * MS), [(1, 0, 1)]);
                assert_eq!(bed.holders(&p1, NOW + 350 * MS), [(1, 0, 1)]);
                assert!(bed.holders(&p1, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_fallback_considers_interrupted_write_unprocessed_suffix() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p16 = prompt(1_000, 16);
                let p17 = prompt(1_000, 17);
                let p18 = prompt(1_000, 18);
                let q255 = prompt(5_000, 255);
                let q256 = prompt(5_000, 256);
                bed.decide(&request(&q255, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(273);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p17, 7, NOW + 10 * MS), Some(0));
                    bed.decide(&request(&q256, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p18, 7, NOW + 30 * MS), Some(1));
                    bed.decide(&request(&p17, 7, NOW + 150 * MS), Some(1));
                    assert!(bed.holders(&p16, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(0, 0, 17), (1, 0, 17)]);
                    assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p16, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(1, 0, 17)]);
                assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_fallback_merges_removal_stamps_with_max() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p17 = prompt(1_000, 17);
                let p18 = prompt(1_000, 18);
                let p41 = prompt(1_000, 41);
                let q48 = prompt(5_000, 48);
                let r32 = prompt(9_000, 32);
                bed.decide(&request(&p18, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(66);
                bed.decide(&request(&q48, 7, NOW), Some(2));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&p41, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p18, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&r32, 7, NOW + 30 * MS), Some(3));
                    bed.decide(&request(&p18, 7, NOW + 150 * MS), Some(1));
                    assert_eq!(bed.holders(&p17, NOW + 250 * MS), [(0, 0, 17), (1, 0, 17)]);
                    assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(0, 0, 17), (1, 0, 17)]);
                    assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert_eq!(bed.holders(&p17, NOW + 250 * MS), [(0, 0, 17), (1, 0, 17)]);
                assert_eq!(bed.holders(&p17, NOW + 350 * MS), [(0, 0, 17), (1, 0, 17)]);
                assert!(bed.holders(&p17, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });

    let pred = PrefixPredictor::new(8);
    let mut cur = CappedCursor::new(&pred, false);
    let first = replay_stamp(0, 1);
    let second = replay_stamp(2, 1);
    cur.known_evicted.insert(7, first);
    cur.sweep.record_drop(7, second);
    let fb = cur.take_fallback();
    assert_eq!(fb.dropped_at.get(&7), Some(&second));
}

#[test]
fn under_an_accounting_time_evict_margin_preserves_sweep_promoted_victim_order() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let x1 = prompt(3_000, 1);
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let q1 = prompt(5_000, 1);
                let q2 = prompt(5_000, 2);
                let u40 = prompt(7_000, 40);
                let v4 = prompt(9_000, 4);
                bed.decide(&request(&x1, 7, NOW), Some(3));
                bed.decide(&request(&p2, 7, NOW), Some(0));
                bed.decide(&request(&q1, 7, NOW), Some(1));
                bed.decide(&request(&q2, 7, NOW), Some(3));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(46);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&v4, 7, NOW + 20 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_evict_margin_checks_queued_holders_for_cleared_parents() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let p1 = prompt(1_000, 1);
                let p2 = prompt(1_000, 2);
                let p3 = prompt(1_000, 3);
                let p34 = prompt(1_000, 34);
                let q2 = prompt(5_000, 2);
                let u40 = prompt(7_000, 40);
                let v33 = prompt(9_000, 33);
                bed.decide(&request(&p34, 7, NOW), Some(3));
                bed.decide(&request(&q2, 7, NOW), Some(1));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(76);
                bed.affinity.forget_prefixes(&[bed.ids[3]]);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&u40, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&p3, 7, NOW + 20 * MS), Some(0));
                    bed.decide(&request(&v33, 7, NOW + 30 * MS), Some(2));
                    bed.decide(&request(&p2, 7, NOW + 150 * MS), Some(0));
                    assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                    assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                    assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                assert!(bed.holders(&p1, NOW + 250 * MS).is_empty());
                assert_eq!(bed.holders(&p2, NOW + 350 * MS), [(0, 0, 2)]);
                assert!(bed.holders(&p2, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_an_excluded_queued_writer_refreshes_eligible_holders() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let two = prompt(1_000, 2);
                bed.decide(&request(&two, 7, NOW), Some(0));

                let list = Asked {
                    affinity: &bed.affinity,
                    spec: &bed.spec,
                    workers: &bed.workers,
                    ids: &bed.ids,
                    model: MODEL,
                    phase: Phase::Single,
                    now: NOW,
                };
                let candidates = records(&bed.ids);
                let hard_b = HardExclusions {
                    places: &[1],
                    ..HardExclusions::default()
                };
                let filter = ColumnFilter {
                    eligible: Eligible::All,
                    excluded: Some((&hard_b, &candidates)),
                };
                let read_direct = |at: u64| {
                    let facts = request(&two, 7, at);
                    bed.pool.with_table(&list, |table| {
                        let mut col = Column::default();
                        with_buffers(|buffers| {
                            table.fill_direct(&facts, &filter, buffers, &mut col, bed.ids.len());
                        });
                        (col.deepest(), held(col.rows()))
                    })
                };

                let (queued_live, queued_expired) = bed.affinity.while_held(|| {
                    bed.decide(&request(&two, 7, NOW + 150 * MS), Some(1));
                    (read_direct(NOW + 250 * MS), read_direct(NOW + 351 * MS))
                });
                assert_eq!(queued_live.0, 2);
                assert_eq!(queued_live.1[0], (0, 2));
                assert_eq!(queued_live.1[1], (0, 0));
                assert_eq!(queued_expired.0, 0);
                assert_eq!(queued_expired.1[0], (0, 0));

                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                let flushed_live = read_direct(NOW + 250 * MS);
                let flushed_expired = read_direct(NOW + 351 * MS);
                assert_eq!(flushed_live, queued_live);
                assert_eq!(flushed_expired, queued_expired);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn under_an_accounting_time_filtered_direct_reads_match_flush_at_capacity() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let direct_with = |bed: &Bed, asked: &PromptHashes, excl: u32, at: u64| {
                    let list = Asked {
                        affinity: &bed.affinity,
                        spec: &bed.spec,
                        workers: &bed.workers,
                        ids: &bed.ids,
                        model: MODEL,
                        phase: Phase::Single,
                        now: NOW,
                    };
                    let candidates = records(&bed.ids);
                    let places = [excl];
                    let hard = HardExclusions {
                        places: &places,
                        ..HardExclusions::default()
                    };
                    let filter = ColumnFilter {
                        eligible: Eligible::All,
                        excluded: Some((&hard, &candidates)),
                    };
                    let facts = request(asked, 7, at);
                    bed.pool.with_table(&list, |table| {
                        let mut col = Column::default();
                        with_buffers(|buffers| {
                            table.fill_direct(&facts, &filter, buffers, &mut col, bed.ids.len());
                        });
                        (col.deepest(), held(col.rows()))
                    })
                };

                // Case 1: bound 2 prevents excluded B from evicting A's protected 2-block prefix.
                {
                    let bed = accounting_bed(Some(200));
                    let two = prompt(1_000, 2);
                    bed.decide(&request(&two, 7, NOW), Some(0));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(2);
                    let queued = bed.affinity.while_held(|| {
                        bed.decide(&request(&two, 7, NOW + 150 * MS), Some(1));
                        direct_with(&bed, &two, 1, NOW + 250 * MS)
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = direct_with(&bed, &two, 1, NOW + 250 * MS);
                    assert_eq!(queued.0, 0, "unplaceable excluded write must not refresh A");
                    assert_eq!(queued, flushed);
                }

                // Case 2: queue-order replay must not rewind after later evicting writes.
                {
                    let bed = accounting_bed(Some(200));
                    let hashed = |ids: &[u32]| {
                        PromptHashes::under_document(
                            &bed.spec,
                            Some(BLOCK),
                            Some(ids),
                            None,
                            HashSeeds::PLAIN,
                        )
                    };
                    let p_tok = tokens(1_000, 1);
                    let x_tok = tokens(2_000, 1);
                    let y_tok = tokens(3_000, 1);
                    let q_tok = tokens(4_000, 1);
                    let uv_tok = tokens(5_000, 2);
                    let p = hashed(&p_tok);
                    let px = hashed(&[&p_tok[..], &x_tok[..]].concat());
                    let py = hashed(&[&p_tok[..], &y_tok[..]].concat());
                    let q = hashed(&q_tok);
                    let pxuv = hashed(&[&p_tok[..], &x_tok[..], &uv_tok[..]].concat());
                    bed.decide(&request(&px, 7, NOW), Some(0));
                    bed.decide(&request(&py, 7, NOW), Some(1));
                    bed.decide(&request(&q, 7, NOW), Some(2));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(5);
                    let queued = bed.affinity.while_held(|| {
                        bed.decide(&request(&q, 7, NOW + 150 * MS), Some(2));
                        bed.decide(&request(&py, 7, NOW + 150 * MS), Some(1));
                        bed.decide(&request(&pxuv, 7, NOW + 150 * MS), Some(0));
                        bed.decide(&request(&px, 7, NOW + 150 * MS), Some(0));
                        direct_with(&bed, &p, 1, NOW + 250 * MS)
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = direct_with(&bed, &p, 1, NOW + 250 * MS);
                    assert_eq!(queued.0, 0, "expired p must not revive out of queue order");
                    assert_eq!(queued, flushed);
                }

                // Case 3: replay probe must track the eligible depth's next block (X, not Q).
                {
                    let bed = accounting_bed(Some(200));
                    let hashed = |ids: &[u32]| {
                        PromptHashes::under_document(
                            &bed.spec,
                            Some(BLOCK),
                            Some(ids),
                            None,
                            HashSeeds::PLAIN,
                        )
                    };
                    for i in 0..16u32 {
                        let u = prompt(20_000 + i * 100, 1);
                        bed.decide(&request(&u, 7, NOW), Some(2));
                    }
                    let p_tok = tokens(1_000, 1);
                    let x_tok = tokens(2_000, 1);
                    let q_tok = tokens(3_000, 1);
                    let p = hashed(&p_tok);
                    let px = hashed(&[&p_tok[..], &x_tok[..]].concat());
                    let pxq = hashed(&[&p_tok[..], &x_tok[..], &q_tok[..]].concat());
                    let extra = prompt(90_000, 1);
                    bed.decide(&request(&p, 7, NOW), Some(0));
                    bed.decide(&request(&pxq, 7, NOW), Some(1));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(20);
                    bed.affinity.sweep();
                    let queued = bed.affinity.while_held(|| {
                        bed.decide(&request(&extra, 7, NOW + 150 * MS), Some(2));
                        bed.decide(&request(&pxq, 7, NOW + 150 * MS), Some(1));
                        direct_with(&bed, &px, 1, NOW + 250 * MS)
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = direct_with(&bed, &px, 1, NOW + 250 * MS);
                    assert_eq!(
                        queued.0, 0,
                        "repeat B:PXQ must not revive A:P under PX read"
                    );
                    assert_eq!(queued, flushed);
                }

                // Case 4: capped replay for a 64-block extension at bound 2 still credits block 1.
                {
                    let bed = accounting_bed(Some(200));
                    let p = prompt(1_000, 1);
                    let ext64 = prompt(1_000, 64);
                    bed.decide(&request(&p, 7, NOW), Some(0));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(2);
                    bed.affinity.sweep();
                    let queued = bed.affinity.while_held(|| {
                        bed.decide(&request(&ext64, 7, NOW + 150 * MS), Some(1));
                        direct_with(&bed, &p, 1, NOW + 250 * MS)
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = direct_with(&bed, &p, 1, NOW + 250 * MS);
                    assert_eq!(
                        queued.0, 1,
                        "capped 64-block excluded write must refresh A:P"
                    );
                    assert_eq!(queued.1[0], (0, 1));
                    assert_eq!(queued, flushed);
                }

                // Case 5: full 96-placement record with 48 older leaves + 48-block excluded write.
                {
                    let bed = accounting_bed(Some(200));
                    for i in 0..48u32 {
                        let leaf = prompt(30_000 + i * 100, 1);
                        bed.decide(&request(&leaf, 7, NOW), Some(2));
                    }
                    let shared48 = prompt(1_000, 48);
                    bed.decide(&request(&shared48, 7, NOW), Some(0));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(96);
                    bed.affinity.sweep();
                    let queued = bed.affinity.while_held(|| {
                        bed.decide(&request(&shared48, 7, NOW + 150 * MS), Some(1));
                        direct_with(&bed, &shared48, 1, NOW + 250 * MS)
                    });
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = direct_with(&bed, &shared48, 1, NOW + 250 * MS);
                    assert_eq!(
                        queued.0, 48,
                        "capped 48-block excluded write must refresh A when older leaves evict"
                    );
                    assert_eq!(queued.1[0], (0, 48));
                    assert_eq!(queued, flushed);
                }

                // Case 6: 200 holders at capacity + two excluded writers share one replay window.
                {
                    use crate::tracking::prefix_predictor::{
                        tests::{replay_window_stats, reset_replay_window_stats},
                        PrefixPredictor,
                    };

                    let (affinity, _, index) = hosted(true);
                    store(&index.expect("index"), 0, &hashes_of(&prompt(900_000, 4)));
                    let bed = Bed::new(affinity, accounted(Some(200)), 202);
                    let p = prompt(1_000, 1);
                    for w in 0..200u32 {
                        bed.decide(&request(&p, 7, NOW), Some(w));
                    }
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("model record"))
                    };
                    record.bound_to(200);
                    bed.affinity.sweep();
                    let list = Asked {
                        affinity: &bed.affinity,
                        spec: &bed.spec,
                        workers: &bed.workers,
                        ids: &bed.ids,
                        model: MODEL,
                        phase: Phase::Single,
                        now: NOW,
                    };
                    let candidates = records(&bed.ids);
                    let hard_two = HardExclusions {
                        places: &[200, 201],
                        ..HardExclusions::default()
                    };
                    let filter = ColumnFilter {
                        eligible: Eligible::All,
                        excluded: Some((&hard_two, &candidates)),
                    };
                    let read_200 = |at: u64| {
                        let facts = request(&p, 7, at);
                        bed.pool.with_table(&list, |table| {
                            let mut col = Column::default();
                            with_buffers(|buffers| {
                                table.fill_direct(
                                    &facts,
                                    &filter,
                                    buffers,
                                    &mut col,
                                    bed.ids.len(),
                                );
                            });
                            col.deepest()
                        })
                    };
                    let (queued, stats) = bed.affinity.while_held(|| {
                        bed.decide(&request(&p, 7, NOW + 150 * MS), Some(200));
                        bed.decide(&request(&p, 7, NOW + 150 * MS), Some(201));
                        reset_replay_window_stats();
                        (read_200(NOW + 250 * MS), replay_window_stats())
                    });
                    let (calls, _, work) = stats;
                    assert!(
                        calls <= 1,
                        "excluded queued writers must share one replay window, got {calls}"
                    );
                    assert!(
                        work <= PrefixPredictor::REPLAY_WINDOW_CAP,
                        "replay work {work} exceeded cap {}",
                        PrefixPredictor::REPLAY_WINDOW_CAP
                    );
                    with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW + 160 * MS)));
                    let flushed = read_200(NOW + 250 * MS);
                    assert_eq!(queued, 0);
                    assert_eq!(queued, flushed);
                }
            })
            .join()
            .expect("the writer");
    });
}
