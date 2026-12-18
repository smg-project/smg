//! A worker that leaves: under a decision's first pick or behind an answer
//! made ahead of the leave it is given no place, a model's record leaves
//! behind its last worker, and a removal waits for no decider of another
//! model.

use super::*;

/// A worker that leaves behind a decision's read of the record and ahead
/// of its write is given no place: the record held none for it at the
/// leave, and the pick's write gives it none. So where the worker is told
/// gone, and where the standing workers are said whole without it. Under
/// a hash index: a decision that is named its rows can read and write the
/// record there.
#[test]
fn a_worker_that_leaves_under_its_first_pick_is_given_no_place() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let holders_behind = |leave: &dyn Fn()| {
        let decision = decide(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            None,
            |_| None,
            || None,
            |_| true,
            |_| {
                leave();
                picked(2, bed.ids[2])
            },
        );
        assert!(decision.pick().is_some());
        bed.holders(&asked, NOW)
    };
    assert!(holders_behind(&|| bed.affinity.forget(bed.ids[2])).is_empty());
    let standing = [bed.ids[0], bed.ids[1], bed.ids[3]];
    assert!(holders_behind(&|| bed.affinity.keep(&standing)).is_empty());
    // With no leave under the pick its write stands.
    assert_eq!(holders_behind(&|| ()), [(2, 0, 4)]);
}

/// A pin's answer made ahead of a leave and handed through the lookup
/// behind it gives its worker no place; with no leave between it writes.
#[test]
fn an_answer_made_ahead_of_a_leave_gives_its_worker_no_place() {
    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 4);
    let asked = prompt(1_000, 4);
    let holders_behind = |leave: &dyn Fn()| {
        let (leaves, made) = (bed.affinity.leaves(), picked(2, bed.ids[2]));
        leave();
        let decision = decide_behind(
            &bed.affinity,
            &bed.pool,
            &bed.spec,
            &bed.workers,
            &bed.ids,
            &mut request(&asked, 7, NOW),
            |_| None,
            || None,
            |_| true,
            || None,
            Instant::now,
            leaves,
            made,
        );
        assert!(decision.pick().is_some());
        bed.holders(&asked, NOW)
    };
    assert_eq!(holders_behind(&|| bed.affinity.forget(bed.ids[2])), []);
    let standing = [bed.ids[0], bed.ids[1], bed.ids[3]];
    assert_eq!(holders_behind(&|| bed.affinity.keep(&standing)), []);
    assert_eq!(holders_behind(&|| ()), [(2, 0, 4)]);
}

/// A model's record leaves the map at the timer's sweep once its worker
/// left and no list's table holds it, and what it left out stays counted.
/// Until then it stays: a worker that stands keeps its prefixes when its
/// list is published again, and a table that stands reads its record.
#[test]
fn a_record_leaves_behind_its_models_last_worker() {
    let (affinity, _, _) = hosted(false);
    let mut bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let asked = prompt(1_000, 4);
    bed.decide(&request(&asked, 7, NOW), Some(0));
    bed.affinity.records.lock()[MODEL]
        .left_out
        .store(1, Ordering::Relaxed);
    // The list is published again, with no table yet; its worker stands.
    bed.pool = PoolAffinity::default();
    bed.affinity.sweep();
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)]);
    bed.affinity.forget(bed.ids[0]);
    bed.affinity.sweep();
    assert_eq!(bed.affinity.records.lock().len(), 1, "a table reads it");
    // The list falls, and its table with it.
    bed.pool = PoolAffinity::default();
    bed.affinity.sweep();
    assert!(bed.affinity.records.lock().is_empty());
    assert_eq!(bed.affinity.left_out(), 1);
}

/// A removal takes a record's lock as a writer only where the record holds
/// the worker: it ends while a decision of another model holds that
/// model's record as a reader, and the worker's placement is gone.
#[test]
fn a_removal_waits_for_no_decider_of_another_model() {
    const READER_MODEL: &str = "model-b";

    let (affinity, _, _) = hosted(false);
    let bed = Bed::new(affinity, recorded("cache_aware"), 1);
    let asked = prompt(1_000, 4);
    let facts = request(&asked, 7, NOW);
    bed.decide(&facts, Some(0));
    assert_eq!(bed.holders(&asked, NOW), [(0, 0, 4)]);

    let reader_id = WorkerId(2);
    let reader_workers = [ready_worker(&address(1), READER_MODEL)];
    let reader_pool = PoolAffinity::default();
    decide(
        &bed.affinity,
        &reader_pool,
        &bed.spec,
        &reader_workers,
        &[reader_id],
        &mut RequestFacts {
            model: READER_MODEL,
            ..facts
        },
        None,
        |_| None,
        || None,
        |_| true,
        |_| picked(0, reader_id),
    );

    let record = {
        let records = bed.affinity.records.lock();
        Arc::clone(records.get(READER_MODEL).expect("the reader's record"))
    };
    let reading = record.predictor.read();
    assert!(!reading.holds(bed.ids[0]), "a worker of the other model");
    // The removal runs on a thread of its own: one that waited for the
    // reader is seen waiting, five seconds at most, and hangs no case.
    let (affinity, gone) = (&bed.affinity, bed.ids[0]);
    let ended = thread::scope(|scope| {
        let removal = scope.spawn(move || affinity.forget(gone));
        for _ in 0..5_000 {
            if removal.is_finished() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let ended = removal.is_finished();
        assert!(reading.holds(reader_id), "the reader holds its record");
        drop(reading);
        ended
    });
    assert!(ended, "the removal waited for a reader of another model");
    assert!(bed.holders(&asked, NOW).is_empty(), "the placement is gone");
}
