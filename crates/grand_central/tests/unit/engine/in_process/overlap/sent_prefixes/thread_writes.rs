//! A pick never waits to write the record. Only its thread sees a pending write.
//! A worker leaving makes all pending writes for that record stale, even for other workers.
//! The thread keeps the newest eight writes across records. Eviction and thread exit count
//! unwritten entries as left out unless a leave stopped them.
//! The gateway's `select_worker_with_tokens` defers no tree writes. When it stores a prompt,
//! it does so during worker selection.

use super::*;

/// With a hash index, the thread can retry pending writes at its next record write or repeat.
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
    // After the last-use tick, even a full match can need a write to refresh it.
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

/// For the same record and worker, a pending extension replaces its prefix as the newest write.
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
    // One eviction plus eight writes still pending at thread exit.
    assert_eq!(bed.affinity.left_out(), 9);
}

/// A continuation for the same worker replaces a stale prefix whatever the leave count.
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
                    // An extra slot for the stale prefix would evict the other record's write.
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

/// Even with its record locked, a stale write must let the next free record's write through.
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

/// With no accounting time here, named rows bypass the record under the tree index.
/// A pair side or a single decision given the whole column can reach it and retry writes.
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

/// `PrefixRead::found` checks the pick's own column entry however many workers hold the prompt.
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
    // A same-tick repeat records nothing. Two seconds later a refresh adds no blocks.
    for now in [NOW, NOW + 2 * SECOND] {
        let _reader = record.predictor.read();
        bed.decide(&request(&asked, 7, now), Some(9));
    }
    assert_eq!(bed.affinity.left_out(), 0);
}
