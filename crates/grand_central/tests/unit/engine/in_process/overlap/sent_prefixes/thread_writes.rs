use super::*;

#[test]
fn a_pick_that_meets_a_held_record_keeps_its_prefix_for_its_thread() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    assert!(bed.holders(&asked, NOW).is_empty());
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    let elsewhere = || {
        thread::scope(|scope| {
            let reader = scope.spawn(|| bed.holders(&asked, NOW));
            reader.join().expect("a reader")
        })
    };
    {
        let _reader = record.predictor.read();
        bed.decide(&request(&asked, 7, NOW), Some(2));
    }
    assert_eq!(bed.affinity.left_out(), 0);
    assert_eq!(bed.holders(&asked, NOW), [(2, 0, 4)]);
    assert!(elsewhere().is_empty());
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(elsewhere(), [(2, 0, 4)]);
    {
        let _reader = record.predictor.read();
        bed.decide(&request(&asked, 7, NOW + 2 * SECOND), Some(2));
    }
    assert_eq!(bed.affinity.left_out(), 0);
    let longer = prompt(1_000, 6);
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            {
                let _reader = record.predictor.read();
                bed.decide(&request(&longer, 7, NOW + 2 * SECOND), Some(2));
            }
            let kept = bed.holders(&longer, NOW + 2 * SECOND);
            bed.affinity.forget(bed.ids[2]);
            (kept, bed.holders(&longer, NOW + 2 * SECOND))
        });
        let (kept, left) = keeper.join().expect("a keeper");
        assert_eq!(kept, [(2, 0, 6)]);
        assert!(left.is_empty());
    });
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn a_thread_keeps_eight_writes_and_a_conversations_turns_are_one() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let first = prompt(1_000, 4);
    let second = prompt(1_000, 6);
    let other = prompt(2_000, 4);
    let ninth = prompt(9_000, 4);
    // Create the record before `while_held` takes its read lock.
    assert!(bed.holders(&first, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            let eight = bed.affinity.while_held(|| {
                bed.decide(&request(&first, 7, NOW), Some(2));
                bed.decide(&request(&other, 7, NOW), Some(2));
                bed.decide(&request(&second, 7, NOW), Some(2));
                for more in 3..9 {
                    let asked = prompt(1_000 * more, 4);
                    bed.decide(&request(&asked, 7, NOW), Some(2));
                }
                let eight = (
                    bed.affinity.left_out(),
                    bed.holders(&other, NOW),
                    bed.holders(&second, NOW),
                );
                bed.decide(&request(&ninth, 7, NOW), Some(2));
                eight
            });
            let nine = (
                bed.affinity.left_out(),
                bed.holders(&other, NOW),
                bed.holders(&second, NOW),
                bed.holders(&ninth, NOW),
            );
            (eight, nine)
        });
        let (eight, nine) = keeper.join().expect("a keeper");
        assert_eq!(eight, (0, vec![(2, 0, 4)], vec![(2, 0, 6)]));
        assert_eq!(nine, (1, vec![], vec![(2, 0, 6)], vec![(2, 0, 4)]));
    });
    assert_eq!(bed.affinity.left_out(), 9);
}

#[test]
fn a_stale_kept_write_leaves_for_the_write_that_continues_it() {
    let (affinity, _, _) = hosted(false);
    let (beside, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let other = Bed::new(beside, recorded("cache_aware"), 4);
    let (whole, leading) = (prompt(1_000, 4), prompt(1_000, 2));
    assert!(bed.holders(&whole, NOW).is_empty());
    assert!(other.holders(&whole, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            other.affinity.while_held(|| {
                bed.affinity.while_held(|| {
                    // Eight writes fill `Waiting::MOST`: a stale prefix kept in a slot of its own
                    // would push out `other`'s write.
                    other.decide(&request(&prompt(8_000, 4), 7, NOW), Some(2));
                    bed.decide(&request(&leading, 7, NOW), Some(1));
                    for more in 2..8 {
                        let asked = prompt(1_000 * more, 4);
                        bed.decide(&request(&asked, 7, NOW), Some(2));
                    }
                });
            });
            bed.affinity.forget(bed.ids[3]);
            other.affinity.while_held(|| {
                bed.affinity.while_held(|| {
                    let longer = request(&whole, 7, NOW);
                    bed.decide(&longer, Some(1));
                    let kept = held(&bed.column(&longer, Phase::Single).0);
                    (other.affinity.left_out(), bed.affinity.left_out(), kept)
                })
            })
        });
        let at_the_second = vec![(0, 0), (0, 4), (0, 0), (0, 0)];
        assert_eq!(keeper.join().expect("a keeper"), (0, 0, at_the_second));
    });
}

#[test]
fn a_stale_kept_write_met_held_leaves_and_the_write_behind_it_is_written() {
    for leading in [false, true] {
        let (affinity, _, _) = hosted(false);
        let (beside, _, _) = hosted(false);
        let bed = Bed::new(affinity, recorded("cache_aware"), 4);
        let other = Bed::new(beside, recorded("cache_aware"), 4);
        let (stale, behind) = (prompt(1_000, 4), prompt(8_000, 4));
        assert!(bed.holders(&stale, NOW).is_empty());
        assert!(other.holders(&behind, NOW).is_empty());
        let stood = if leading {
            bed.decide(&request(&prompt(1_000, 2), 7, NOW), Some(1));
            vec![(1, 0, 2)]
        } else {
            Vec::new()
        };
        thread::scope(|scope| {
            let keeper = scope.spawn(|| {
                let named = bed
                    .affinity
                    .while_held(|| bed.decide(&request(&stale, 7, NOW), Some(1)));
                // With a leading match, the retry starts after the two blocks already written.
                let named = named.expect("the record names its rows").holders;
                assert_eq!(named, stood, "leading: {leading}");
                bed.affinity.forget(bed.ids[3]);
                other
                    .affinity
                    .while_held(|| other.decide(&request(&behind, 7, NOW), Some(2)));
                bed.affinity
                    .while_held(|| other.decide(&request(&prompt(9_000, 4), 7, NOW), Some(3)));
                thread::scope(|scope| {
                    let reader =
                        scope.spawn(|| (other.holders(&behind, NOW), bed.holders(&stale, NOW)));
                    reader.join().expect("a reader")
                })
            });
            let (written, stopped) = keeper.join().expect("a keeper");
            assert_eq!(written, [(2, 0, 4)], "leading: {leading}");
            assert_eq!(stopped, stood, "leading: {leading}");
        });
        let left_out = (bed.affinity.left_out(), other.affinity.left_out());
        assert_eq!(left_out, (0, 0), "leading: {leading}");
    }
}

#[test]
fn a_named_decision_writes_no_kept_write_on() {
    let (affinity, _, _) = hosted(false);
    let (beside, _, _) = hosted(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let named = Bed::new(beside, preset("cache_aware"), 4);
    let (kept, next) = (prompt(1_000, 4), prompt(2_000, 4));
    assert!(bed.holding(&kept, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            bed.affinity
                .while_held(|| bed.handed(&request(&kept, 7, NOW), Some(1)));
            let elsewhere = || {
                thread::scope(|scope| {
                    let reader = scope.spawn(|| bed.holding(&kept, NOW));
                    reader.join().expect("a reader")
                })
            };
            let rows = named.decide(&request(&prompt(8_000, 4), 7, NOW), Some(2));
            assert!(rows.is_some(), "the request is named its rows");
            let waits = elsewhere();
            bed.handed(&request(&next, 7, NOW), Some(3));
            (waits, elsewhere())
        });
        let (waits, written) = keeper.join().expect("a keeper");
        assert!(waits.is_empty(), "the kept write waits: {waits:?}");
        assert_eq!(written, [(1, 0, 4)]);
    });
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn a_pick_of_a_holder_past_the_kept_rows_leaves_nothing_out() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, handed_whole(), 10);
    let asked = prompt(1_000, 4);
    for row in 0..10 {
        bed.decide(&request(&asked, 7, NOW), Some(row));
    }
    let (column, _) = bed.column(&request(&asked, 7, NOW), Phase::Single);
    assert_eq!(held(&column), [(0, 4); 10]);
    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(MODEL).expect("the model's record"))
    };
    for now in [NOW, NOW + 2 * SECOND] {
        let _reader = record.predictor.read();
        bed.decide(&request(&asked, 7, now), Some(9));
    }
    assert_eq!(bed.affinity.left_out(), 0);
}

#[test]
fn a_queued_shorter_write_replays_when_a_combined_longer_write_cannot_fit() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (affinity, _, _) = hosted(false);
                let bed = Bed::new(affinity, recorded("cache_aware"), 4);
                let four = prompt(1_000, 4);
                let two = prompt(1_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                assert_eq!(record.predictor.read().bound(), 4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW), Some(1));
                    bed.decide(&request(&two, 7, NOW), Some(1));
                });
                bed.decide(&request(&four, 7, NOW), Some(1));
                assert_eq!(bed.holders(&two, NOW), [(0, 0, 2), (1, 0, 2)]);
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
                let two = prompt(1_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                assert_eq!(record.predictor.read().bound(), 4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 50 * MS), Some(1));
                    bed.decide(&request(&two, 7, NOW + 100 * MS), Some(1));
                });
                bed.decide(&request(&four, 7, NOW + 50 * MS), Some(1));
                assert_eq!(bed.holders(&two, NOW + 300 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 301 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn a_shortfall_replay_folds_the_combined_writes_newer_stamp() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let four = prompt(1_000, 4);
                let two = prompt(1_000, 2);
                bed.decide(&request(&four, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&four, 7, NOW + 50 * MS), Some(1));
                    bed.decide(&request(&two, 7, NOW + 100 * MS), Some(1));
                });
                bed.decide(&request(&four, 7, NOW + 150 * MS), Some(1));
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(0, 0, 2), (1, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn a_covering_shortfall_replay_carries_unresolved_shorter_stamps() {
    for (depth3_ms, depth1_end_ms, depth2_end_ms) in [(50, 300, 250), (120, 320, 320)] {
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    let bed = accounting_bed(Some(200));
                    let fill = prompt(9_000, 28);
                    let one = prompt(1_000, 1);
                    let two = prompt(1_000, 2);
                    let three = prompt(1_000, 3);
                    bed.decide(&request(&fill, 7, NOW), Some(0));
                    let record = {
                        let records = bed.affinity.records.lock();
                        Arc::clone(records.get(MODEL).expect("the model's record"))
                    };
                    record.bound_to(4);
                    assert_eq!(record.predictor.read().len(), 28);
                    bed.affinity.while_held(|| {
                        bed.decide(&request(&two, 7, NOW), Some(1));
                        bed.decide(&request(&one, 7, NOW + 100 * MS), Some(1));
                        assert_eq!(
                            bed.holders(&one, NOW + 300 * MS),
                            [(1, 0, 1)],
                            "depth3_ms={depth3_ms}: queued depth 1"
                        );
                    });
                    bed.decide(&request(&three, 7, NOW + depth3_ms * MS), Some(1));
                    assert_eq!(
                        bed.holders(&one, NOW + depth1_end_ms * MS),
                        [(1, 0, 1)],
                        "depth3_ms={depth3_ms}: flushed depth 1"
                    );
                    assert!(bed.holders(&one, NOW + (depth1_end_ms + 1) * MS).is_empty());
                    assert_eq!(
                        bed.holders(&two, NOW + depth2_end_ms * MS),
                        [(1, 0, 2)],
                        "depth3_ms={depth3_ms}: flushed depth 2"
                    );
                    assert!(bed.holders(&two, NOW + (depth2_end_ms + 1) * MS).is_empty());
                    assert_eq!(bed.affinity.left_out(), 0);
                })
                .join()
                .expect("the writer");
        });
    }
}

#[test]
fn an_equal_depth_queued_holder_preserves_the_committed_repeat_fast_path() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (affinity, _, _) = hosted(false);
                let bed = Bed::new(affinity, recorded("cache_aware"), 4);
                let asked = prompt(1_000, 4);
                bed.decide(&request(&asked, 7, NOW), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&asked, 7, NOW), Some(1));
                    for more in 2..9 {
                        bed.decide(&request(&prompt(1_000 * more, 2), 7, NOW), Some(2));
                    }
                    assert_eq!(bed.affinity.left_out(), 0);
                    bed.decide(&request(&asked, 7, NOW), Some(0));
                    assert_eq!(bed.affinity.left_out(), 0);
                    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4), (1, 0, 4)]);
                    bed.decide(&request(&asked, 7, NOW), Some(1));
                    assert_eq!(bed.affinity.left_out(), 0);
                    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4), (1, 0, 4)]);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW)));
                assert_eq!(bed.affinity.left_out(), 0);
                let elsewhere = thread::scope(|inner| {
                    inner
                        .spawn(|| bed.holders(&asked, NOW))
                        .join()
                        .expect("a reader")
                });
                assert_eq!(elsewhere, [(0, 0, 4), (1, 0, 4)]);

                let fresh = prompt(20_000, 4);
                let fresh_longer = prompt(20_000, 6);
                bed.decide(&request(&fresh, 7, NOW), Some(0));
                bed.affinity.while_held(|| {
                    bed.decide(&request(&fresh, 7, NOW), Some(1));
                    bed.decide(&request(&fresh_longer, 7, NOW), Some(0));
                    let (b_done, a_done) = with_buffers(|buffers| {
                        let writes = &buffers.waiting.writes;
                        (writes[0].done, writes[1].done)
                    });
                    assert_eq!(b_done, 0);
                    assert_eq!(a_done, 4);
                });
                with_buffers(|buffers| buffers.waiting.write_on(tick_of(NOW)));
                assert_eq!(bed.holders(&fresh_longer, NOW), [(0, 0, 6)]);
                assert_eq!(bed.holders(&fresh, NOW), [(0, 0, 4), (1, 0, 4)]);
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn a_partial_slice_retains_unplaced_carried_stamps_for_later_slices() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let fill = prompt(9_000, 42);
                let sixteen = prompt(1_000, 16);
                let seventeen = prompt(1_000, 17);
                bed.decide(&request(&fill, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(17);
                assert_eq!(record.predictor.read().len(), 42);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&sixteen, 7, NOW + 150 * MS), Some(0));
                    assert_eq!(bed.holders(&sixteen, NOW + 350 * MS), [(0, 0, 16)]);
                });
                bed.decide(&request(&seventeen, 7, NOW + 100 * MS), Some(0));
                assert_eq!(bed.holders(&sixteen, NOW + 350 * MS), [(0, 0, 16)]);
                assert!(bed.holders(&sixteen, NOW + 351 * MS).is_empty());
                assert_eq!(bed.holders(&seventeen, NOW + 300 * MS), [(0, 0, 17)]);
                assert!(bed.holders(&seventeen, NOW + 301 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let fill = prompt(9_000, 40);
                let one = prompt(1_000, 1);
                let sixteen = prompt(1_000, 16);
                let seventeen = prompt(1_000, 17);
                bed.decide(&request(&fill, 7, NOW), Some(2));
                bed.decide(&request(&one, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(17);
                assert_eq!(record.predictor.read().len(), 41);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&one, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&sixteen, 7, NOW + 150 * MS), Some(0));
                });
                bed.decide(&request(&seventeen, 7, NOW + 100 * MS), Some(0));
                assert_eq!(bed.holders(&sixteen, NOW + 350 * MS), [(0, 0, 16)]);
                assert!(bed.holders(&sixteen, NOW + 351 * MS).is_empty());
                assert_eq!(bed.holders(&seventeen, NOW + 350 * MS), [(0, 0, 16)]);
                assert!(bed.holders(&seventeen, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let bed = accounting_bed(Some(200));
                let fill = prompt(9_000, 44);
                let one = prompt(1_000, 1);
                let seventeen = prompt(1_000, 17);
                let eighteen = prompt(1_000, 18);
                bed.decide(&request(&fill, 7, NOW), Some(2));
                bed.decide(&request(&one, 7, NOW), Some(0));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(19);
                assert_eq!(record.predictor.read().len(), 45);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&one, 7, NOW + 20 * MS), Some(1));
                    bed.decide(&request(&seventeen, 7, NOW + 150 * MS), Some(0));
                });
                bed.decide(&request(&eighteen, 7, NOW + 100 * MS), Some(0));
                assert_eq!(bed.holders(&seventeen, NOW + 350 * MS), [(0, 0, 17)]);
                assert!(bed.holders(&seventeen, NOW + 351 * MS).is_empty());
                assert_eq!(bed.holders(&eighteen, NOW + 300 * MS), [(0, 0, 18)]);
                assert!(bed.holders(&eighteen, NOW + 301 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}

#[test]
fn a_merged_retry_replays_unresolved_ends_after_the_final_sweep() {
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let (affinity, _, _) = hosted(false);
                let bed = Bed::new(affinity, recorded("cache_aware"), 4);
                let two = prompt(1_000, 2);
                let three = prompt(1_000, 3);
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&three, 7, NOW), Some(1));
                    bed.decide(&request(&two, 7, NOW), Some(1));
                });
                bed.affinity.forget_prefixes(&[bed.ids[0]]);
                bed.decide(&request(&three, 7, NOW), Some(1));
                assert_eq!(bed.holders(&two, NOW), [(1, 0, 2), (2, 0, 2)]);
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
                bed.decide(&request(&two, 7, NOW), Some(0));
                bed.decide(&request(&two, 7, NOW), Some(2));
                let record = {
                    let records = bed.affinity.records.lock();
                    Arc::clone(records.get(MODEL).expect("the model's record"))
                };
                record.bound_to(4);
                bed.affinity.while_held(|| {
                    bed.decide(&request(&three, 7, NOW + 10 * MS), Some(1));
                    bed.decide(&request(&two, 7, NOW + 100 * MS), Some(1));
                });
                bed.affinity.forget_prefixes(&[bed.ids[0]]);
                bed.decide(&request(&three, 7, NOW + 150 * MS), Some(1));
                assert_eq!(bed.holders(&two, NOW + 350 * MS), [(1, 0, 2), (2, 0, 2)]);
                assert!(bed.holders(&two, NOW + 351 * MS).is_empty());
                assert_eq!(bed.affinity.left_out(), 0);
            })
            .join()
            .expect("the writer");
    });
}
