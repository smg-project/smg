//! The writes a thread keeps for a record it met held: the newest eight,
//! with a conversation's turns as one, a kept write a leave made stale, a
//! named decision, which writes none on, and a pick of a holder past the
//! rows a read keeps.

use super::*;

/// A pick that meets a held record waits for nobody and leaves nothing out:
/// its thread keeps the write, reads it at its own namings and writes it on
/// behind its next pick. Until then another thread reads the record alone.
/// The picks here are named their rows under a hash index, where such a
/// decision can read and write the record.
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
    // What a thread that keeps no write reads.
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
    // The thread's next pick writes the kept prefix on.
    bed.decide(&request(&asked, 7, NOW), Some(2));
    assert_eq!(elsewhere(), [(2, 0, 4)]);
    // The whole prompt again, its last use a second old: the write that
    // would move it meets a held record and leaves nothing out.
    {
        let _reader = record.predictor.read();
        bed.decide(&request(&asked, 7, NOW + 2 * SECOND), Some(2));
    }
    assert_eq!(bed.affinity.left_out(), 0);
    // A leave stops a write a thread keeps: the thread names the worker no
    // more, and the write goes uncounted with the thread's buffers.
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

/// A thread keeps the newest eight writes. A longer prompt sent to the
/// worker a kept write of its leading part waits for takes that write's
/// place as the newest of them: the two turns are one write. A ninth write
/// pushes the oldest out, which is counted, and the thread names its worker
/// no more.
#[test]
fn a_thread_keeps_eight_writes_and_a_conversations_turns_are_one() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let first = prompt(1_000, 4);
    let second = prompt(1_000, 6);
    let other = prompt(2_000, 4);
    let ninth = prompt(9_000, 4);
    // The first read makes the model's record.
    assert!(bed.holders(&first, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            let eight = bed.affinity.while_held(|| {
                // Another prompt's write is kept between the two turns.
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
        // The oldest is the other prompt's: the second turn's is newer.
        assert_eq!(nine, (1, vec![], vec![(2, 0, 6)], vec![(2, 0, 4)]));
    });
    // The eight end unwritten with their thread's buffers, each counted.
    assert_eq!(bed.affinity.left_out(), 9);
}

/// A write takes out the kept write it continues where a leave made that
/// one stale, whatever its own count. Such a write can write nothing, and
/// at the bound of eight it would hold a place. The thread keeps a write of
/// another record, then seven of this one's, among them the leading part of
/// a longer request. A worker leaves, and the longer request's write for
/// the same worker meets the record held. It takes the leading part's place
/// among the eight: the other record's write stays, and nothing is left out.
/// The thread's next column reads the longer request at the worker.
#[test]
fn a_stale_kept_write_leaves_for_the_write_that_continues_it() {
    let (affinity, _, _) = hosted(false);
    let (beside, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let other = Bed::new(beside, recorded("cache_aware"), 4);
    let (whole, leading) = (prompt(1_000, 4), prompt(1_000, 2));
    // The first reads make the two records.
    assert!(bed.holders(&whole, NOW).is_empty());
    assert!(other.holders(&whole, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            other.affinity.while_held(|| {
                bed.affinity.while_held(|| {
                    // The oldest of the eight is the other record's.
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

/// A kept write that a leave made stale holds back no write behind it. The
/// thread keeps a write of one record, and a worker of that record's list
/// leaves: the kept write is stale. The thread then keeps a write of a
/// second record. Its next pick is of the second record, which is free,
/// while the first is held still. The stale write meets its record held
/// and leaves, and the write behind it is written on. So a reader on
/// another thread finds the second record's request at its worker and no
/// block of the stale write's, and nothing is left out. So for a kept write
/// that stands at no block, and for one whose request's leading part was
/// written for its worker before: that one is kept, and tried again at its
/// held record, behind two blocks that stand.
#[test]
fn a_stale_kept_write_met_held_leaves_and_the_write_behind_it_is_written() {
    for leading in [false, true] {
        let (affinity, _, _) = hosted(false);
        let (beside, _, _) = hosted(false);
        let bed = Bed::new(affinity, recorded("cache_aware"), 4);
        let other = Bed::new(beside, recorded("cache_aware"), 4);
        let (stale, behind) = (prompt(1_000, 4), prompt(8_000, 4));
        // The first reads make the two records.
        assert!(bed.holders(&stale, NOW).is_empty());
        assert!(other.holders(&behind, NOW).is_empty());
        // What the record holds of the stale write's request ahead of it.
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
                // The second shape's kept write begins behind the two blocks
                // the naming reads at the picked worker.
                let named = named.expect("the record names its rows").holders;
                assert_eq!(named, stood, "leading: {leading}");
                bed.affinity.forget(bed.ids[3]);
                other
                    .affinity
                    .while_held(|| other.decide(&request(&behind, 7, NOW), Some(2)));
                // The pick that writes the kept writes on.
                bed.affinity
                    .while_held(|| other.decide(&request(&prompt(9_000, 4), 7, NOW), Some(3)));
                // What a thread that keeps no write reads.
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

/// Under a tree index a named decision writes no kept write on. A write
/// that met its record held is written on only where its thread comes to
/// a record's write again. Under that kind a pair's side can come to one,
/// and a single decision that is handed its column whole. A decision that
/// is named its rows reads and writes no record under that kind, so it
/// comes to no record's write and writes none on. A thread keeps a column
/// decision's write and then decides a named request by a pick. The write
/// still waits: a thread that keeps none reads nothing of it. The
/// keeper's next column decision writes it on, and nothing is left out.
///
/// On its road of the token tree a gateway's own policy keeps no write for
/// later: where it stores a request in its tree, it does so inside the walk
/// that selects its worker (`select_worker_with_tokens` in
/// `model_gateway/src/policies/cache_aware.rs`).
#[test]
fn a_named_decision_writes_no_kept_write_on() {
    let (affinity, _, _) = hosted(false);
    let (beside, _, _) = hosted(false);
    let bed = Bed::new(affinity, handed_whole(), 4);
    let named = Bed::new(beside, preset("cache_aware"), 4);
    let (kept, next) = (prompt(1_000, 4), prompt(2_000, 4));
    // The first read makes the record.
    assert!(bed.holding(&kept, NOW).is_empty());
    thread::scope(|scope| {
        let keeper = scope.spawn(|| {
            bed.affinity
                .while_held(|| bed.handed(&request(&kept, 7, NOW), Some(1)));
            // What a thread that keeps no write reads of the kept one.
            let elsewhere = || {
                thread::scope(|scope| {
                    let reader = scope.spawn(|| bed.holding(&kept, NOW));
                    reader.join().expect("a reader")
                })
            };
            // A named decision's pick: it writes no record, and none on.
            let rows = named.decide(&request(&prompt(8_000, 4), 7, NOW), Some(2));
            assert!(rows.is_some(), "the request is named its rows");
            let waits = elsewhere();
            // The keeper's next column decision writes the kept write on.
            bed.handed(&request(&next, 7, NOW), Some(3));
            (waits, elsewhere())
        });
        let (waits, written) = keeper.join().expect("a keeper");
        assert!(waits.is_empty(), "the kept write waits: {waits:?}");
        assert_eq!(written, [(1, 0, 4)]);
    });
    assert_eq!(bed.affinity.left_out(), 0);
}

/// A pick of a worker the record holds the whole request for leaves nothing
/// out, however many workers hold it: a read keeps eight of them, and the
/// pick's own entry of the column says it of the others. At the tick of the
/// last use it writes nothing, and two seconds on its write adds no block.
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
