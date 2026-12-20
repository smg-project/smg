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

#[test]
fn older_timed_write_does_not_discard_newer_queued_stamp_across_unrelated_flush() {
    use crate::document::spec::ScoreSpec;

    let asked = prompt(1_000, 4);
    let nobody = [(0, 0); 3];
    let spec = paired_as(|mut document| {
        for profile in document.profiles.values_mut() {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    prefix.accounting_ttl_ms = Some(200);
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

    let first_facts = request(&asked, 7, NOW);
    let (first_filled, first_read) = bed.column(&first_facts, Phase::Prefill);
    let first_read = first_read.expect("the record speaks for a prefill");

    bed.affinity.forget_prefixes(&[bed.ids[2]]);

    let second_facts = request(&asked, 7, NOW + 100 * MS);
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    {
        let (second_filled, second_read) = bed.column(&second_facts, Phase::Prefill);
        let second_read = second_read.expect("the record speaks for a prefill");
        let _reader = record.predictor.read();
        record_by_column(
            &bed.pool,
            Phase::Prefill,
            &second_facts,
            second_read,
            &second_filled,
            bed.ids[1],
        );
    }
    assert!(record.predictor.read().is_empty(), "newer write waits");

    record_by_column(
        &bed.pool,
        Phase::Prefill,
        &first_facts,
        first_read,
        &first_filled,
        bed.ids[1],
    );

    let side = |now: u64| held(&bed.column(&request(&asked, 7, now), Phase::Prefill).0);
    let sent = [(0, 0), (0, 4), (0, 0)];
    assert_eq!(
        side(NOW + 201 * MS),
        sent,
        "newer queued stamp must survive past older write's 200 ms TTL"
    );
    assert_eq!(side(NOW + 300 * MS), sent);
    assert_eq!(side(NOW + 301 * MS), nobody);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn older_duplicate_timed_write_does_not_evict_queued_predictions() {
    use crate::document::spec::ScoreSpec;

    let spec = paired_as(|mut document| {
        for profile in document.profiles.values_mut() {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    prefix.accounting_ttl_ms = Some(200);
                }
            }
        }
        document
    });
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(900_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let bed = Bed::new(affinity, spec, 3);
    let prompts: Vec<PromptHashes> = (1..=8_u32).map(|n| prompt(n * 10_000, 4)).collect();

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let p8_old_facts = request(&prompts[7], 7, NOW);
                let (p8_old_filled, p8_old_read) = bed.column(&p8_old_facts, Phase::Prefill);
                let p8_old_read = p8_old_read.expect("the record speaks for a prefill");

                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                {
                    let _reader = record.predictor.read();
                    for asked in &prompts {
                        let facts = request(asked, 7, NOW + 100 * MS);
                        let (filled, read) = bed.column(&facts, Phase::Prefill);
                        let read = read.expect("the record speaks for a prefill");
                        record_by_column(
                            &bed.pool,
                            Phase::Prefill,
                            &facts,
                            read,
                            &filled,
                            bed.ids[1],
                        );
                    }
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &p8_old_facts,
                        p8_old_read,
                        &p8_old_filled,
                        bed.ids[1],
                    );
                }
                assert_eq!(
                    bed.affinity.left_out(),
                    0,
                    "older duplicate must not evict P1 from retry queue"
                );
                let trigger = prompt(800_000, 4);
                let trigger_facts = request(&trigger, 7, NOW + 150 * MS);
                let (filled, read) = bed.column(&trigger_facts, Phase::Prefill);
                record_by_column(
                    &bed.pool,
                    Phase::Prefill,
                    &trigger_facts,
                    read.expect("record speaks"),
                    &filled,
                    bed.ids[0],
                );
            })
            .join()
            .expect("worker thread");
    });

    let side = |asked: &PromptHashes, now: u64| {
        held(&bed.column(&request(asked, 7, now), Phase::Prefill).0)
    };
    let sent = [(0, 0), (0, 4), (0, 0)];
    assert_eq!(
        side(&prompts[0], NOW + 250 * MS),
        sent,
        "P1 must survive and commit after older P8 duplicate"
    );
    assert_eq!(side(&prompts[7], NOW + 250 * MS), sent);
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn older_longer_timed_write_preserves_committed_stamps_behind_newer_queued_prefix() {
    use crate::document::spec::ScoreSpec;

    let spec = paired_as(|mut document| {
        for profile in document.profiles.values_mut() {
            for stage in &mut profile.score {
                if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
                    prefix.accounting_ttl_ms = Some(200);
                }
            }
        }
        document
    });
    let (affinity, _, index) = hosted(true);
    let index = index.expect("the index");
    let other = hashes_of(&prompt(900_000, 1));
    store(&index, 0, &other);
    store(&index, 1, &other);
    let bed = Bed::new(affinity, spec, 3);

    let p16 = prompt(1_000, 16);
    let p17 = prompt(1_000, 17);
    let p18 = prompt(1_000, 18);
    let p19 = prompt(1_000, 19);

    thread::scope(|scope| {
        scope
            .spawn(|| {
                let f19 = request(&p19, 7, NOW);
                let (c19, r19) = bed.column(&f19, Phase::Prefill);
                let r19 = r19.expect("record speaks");

                let f17 = request(&p17, 7, NOW + 50 * MS);
                let (c17, r17) = bed.column(&f17, Phase::Prefill);
                record_by_column(
                    &bed.pool,
                    Phase::Prefill,
                    &f17,
                    r17.expect("record speaks"),
                    &c17,
                    bed.ids[1],
                );

                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                {
                    let f18 = request(&p18, 7, NOW + 100 * MS);
                    let (c18, r18) = bed.column(&f18, Phase::Prefill);
                    let _reader = record.predictor.read();
                    record_by_column(
                        &bed.pool,
                        Phase::Prefill,
                        &f18,
                        r18.expect("record speaks"),
                        &c18,
                        bed.ids[1],
                    );
                }

                record_by_column(&bed.pool, Phase::Prefill, &f19, r19, &c19, bed.ids[1]);
            })
            .join()
            .expect("worker thread");
    });

    let side = |asked: &PromptHashes, now: u64| {
        held(&bed.column(&request(asked, 7, now), Phase::Prefill).0)
    };
    let nobody = [(0, 0); 3];
    assert_eq!(
        side(&p16, NOW + 201 * MS),
        [(0, 0), (0, 16), (0, 0)],
        "committed 16-block prefix at 50 ms must not be backdated to 0 ms"
    );
    assert_eq!(side(&p16, NOW + 250 * MS), [(0, 0), (0, 16), (0, 0)]);
    assert_eq!(side(&p16, NOW + 251 * MS), nobody);
    assert_eq!(side(&p18, NOW + 300 * MS), [(0, 0), (0, 18), (0, 0)]);
    assert_eq!(side(&p18, NOW + 301 * MS), nobody);
    assert_eq!(bed.affinity.left_out(), 0);
}
