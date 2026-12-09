//! The cases of what the engine is given of a scheduler: the held range,
//! the hold's own size and wait, and which queue is an entry of the hold.

use serde_json::{json, Value};

use super::hold_of;
use crate::{
    document::spec::{AdmissionScheduler, QueueOrder},
    engine::framework::admission::{BandEntries, BandTerms, Hold},
};

/// The scheduler that `written` states.
fn scheduler(written: Value) -> AdmissionScheduler {
    serde_json::from_value(written).expect("a well-formed scheduler")
}

/// The entry of a queue of `bands` that states a size and a wait alone.
fn entry(bands: (i32, i32), queue_size: u16, queue_timeout_ms: u32) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms,
        starvation_threshold_ms: 0,
        queue_size,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

/// A hold under `enforce` at the whole share, with a retry range of one to
/// five seconds: its own wait and size, and its entries.
fn hold(queue_timeout_ms: u32, queue_size: u16, entries: BandEntries) -> Hold {
    Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms,
        queue_size,
        retry_after_s: (1, 5),
        entries,
    }
}

/// A scheduler of one queue that states its range, its size and its wait
/// alone is the hold that the old layout built of an admission with no
/// `bands`: the hold's own size and wait, and no entry. So a ticket of its
/// bands reads no entry, as before. A cap written at the queue's size says
/// the same.
#[test]
fn one_queue_of_its_required_words_alone_is_a_hold_with_no_entry() {
    let queue = json!({ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 });
    let retry = json!({ "min": 1, "max": 5 });
    let written = json!({ "mode": "enforce", "retry_after_s": retry, "queues": [queue] });
    let (bands, built) = hold_of(&scheduler(written.clone()), 1.0);
    assert_eq!(bands, (i32::MIN, -1));
    assert_eq!(built, hold(1000, 8, BandEntries::NONE));

    let mut capped = written;
    capped["size"] = json!(8);
    let (bands, built) = hold_of(&scheduler(capped), 1.0);
    assert_eq!(bands, (i32::MIN, -1));
    assert_eq!(built, hold(1000, 8, BandEntries::NONE));
}

/// A queue that says one word more than the hold's own two is an entry of
/// the hold, with its own words: a size under the cap, a threshold, an
/// order that is not `fifo`.
#[test]
fn a_queue_that_says_more_than_the_holds_own_words_is_an_entry() {
    let retry = json!({ "min": 1, "max": 5 });
    let of = |size: Value, queue: Value| {
        let written = json!({
            "mode": "enforce", "retry_after_s": retry, "size": size, "queues": [queue],
        });
        hold_of(&scheduler(written), 1.0).1
    };
    let every = (i32::MIN, i32::MAX);

    let under = of(json!(8), json!({ "size": 4, "timeout_ms": 500 }));
    assert_eq!(under, hold(500, 8, BandEntries::of([entry(every, 4, 500)])));

    let ages = json!({ "size": 8, "timeout_ms": 1000, "starvation_threshold_ms": 400 });
    let aged = BandTerms {
        starvation_threshold_ms: 400,
        ..entry(every, 8, 1000)
    };
    assert_eq!(of(json!(8), ages), hold(1000, 8, BandEntries::of([aged])));

    let fits = json!({
        "size": 8, "timeout_ms": 1000, "starvation_threshold_ms": 400, "order": "first-fit",
    });
    let first_fit = BandTerms {
        queue_order: QueueOrder::FirstFit,
        ..aged
    };
    assert_eq!(
        of(json!(8), fits),
        hold(1000, 8, BandEntries::of([first_fit]))
    );
}

/// A queue's own ceiling asks no entry: it is a word of the queue's bands,
/// and a band reads it by its level. So a queue that says the hold's own
/// two words and a ceiling under the whole is the hold itself, with one
/// level under the whole. A queue that is an entry for another word gives
/// its level beside a queue that is none. Written at the whole, the word
/// makes no level. A queue that states a ceiling with no entry still keeps
/// its bands apart for the list of the placed requests that may be put
/// out, as an entry does.
#[test]
fn a_queues_own_ceiling_is_a_level_and_asks_no_entry() {
    let retry = json!({ "min": 1, "max": 5 });
    let of = |queues: Value| {
        let written = json!({
            "mode": "enforce", "retry_after_s": retry, "size": 8, "queues": queues,
        });
        hold_of(&scheduler(written), 1.0).1
    };
    let every = (i32::MIN, i32::MAX);

    let lower = json!([{ "size": 8, "timeout_ms": 1000, "limit_percent": 80 }]);
    let built = of(lower);
    let levelled = BandEntries::NONE.lowering([(every, 80)]);
    assert_eq!(built, hold(1000, 8, levelled));
    assert!(built.entries.is_empty());
    assert_eq!(built.entries.level_of(0), 1);
    // Of a load limit of 10 its bands read four fifths: a part of 8 fits,
    // and one of 9 does not.
    let read = built.entries.ceiling_of(1, 10.0);
    assert!((8.0..9.0).contains(&read), "four fifths of 10");
    let (ranges, apart) = built.entries.ranges();
    assert_eq!((ranges[0], apart), (every, 1), "its bands, with no entry");

    // The higher queue is an entry for its threshold, and the lower one is
    // none: each states a ceiling.
    let two = json!([
        {
            "priority": { "min": 0 },
            "size": 8,
            "timeout_ms": 1000,
            "limit_percent": 80,
            "starvation_threshold_ms": 400,
        },
        { "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000, "limit_percent": 50 },
    ]);
    let aged = BandTerms {
        starvation_threshold_ms: 400,
        limit_percent: 80,
        ..entry((0, i32::MAX), 8, 1000)
    };
    let ceilings = [((0, i32::MAX), 80), ((i32::MIN, -1), 50)];
    let built = of(two);
    let levelled = BandEntries::of([aged]).lowering(ceilings);
    assert_eq!(built, hold(1000, 8, levelled));
    assert_eq!(built.entries.level_of(0), 1);
    assert_eq!(built.entries.level_of(-1), 2);
    let (ranges, apart) = built.entries.ranges();
    assert_eq!(apart, 2, "the entry, and the queue that is none");
    assert_eq!(ranges[..2], [(i32::MIN, -1), (0, i32::MAX)]);

    // Written at the whole, the word says no more than the hold's own two.
    let whole = json!([{ "size": 8, "timeout_ms": 1000, "limit_percent": 100 }]);
    let built = of(whole);
    assert_eq!(built, hold(1000, 8, BandEntries::NONE));
    assert_eq!(built.entries.ranges().1, 0, "no queue stands apart");
}

/// A spec of the old layout with one entry and a stretch that no entry
/// named keeps that one entry: the stretch's queue says the hold's own two
/// words, and the entry's queue its own. The held range runs from the
/// lowest queue's least band to the highest queue's last one.
#[test]
fn a_queue_beside_an_entry_reads_the_holds_own_words() {
    let written = json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 5 },
        "size": 256,
        "queues": [
            {
                "priority": { "min": -10, "max": -1 },
                "size": 192,
                "timeout_ms": 30_000,
                "starvation_threshold_ms": 20_000,
                "order": "first-fit",
            },
            { "priority": { "min": -100, "max": -11 }, "size": 256, "timeout_ms": 120_000 },
        ],
    });
    let (bands, built) = hold_of(&scheduler(written), 1.0);
    assert_eq!(bands, (-100, -1));
    let stated = BandTerms {
        bands: (-10, -1),
        queue_timeout_ms: 30_000,
        starvation_threshold_ms: 20_000,
        queue_size: 192,
        queue_order: QueueOrder::FirstFit,
        limit_percent: 100,
    };
    assert_eq!(built, hold(120_000, 256, BandEntries::of([stated])));
}

/// The hold keeps one wait of its own: the longest among the queues that
/// say the hold's own two words. Such a queue with a shorter wait is an
/// entry, and keeps its wait.
#[test]
fn the_holds_own_wait_is_the_longest_among_the_queues_that_say_no_more() {
    let written = json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 5 },
        "size": 8,
        "queues": [
            { "priority": { "min": 0 }, "size": 8, "timeout_ms": 500 },
            { "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 },
        ],
    });
    let (bands, built) = hold_of(&scheduler(written), 1.0);
    assert_eq!(bands, (i32::MIN, i32::MAX));
    let shorter = entry((0, i32::MAX), 8, 500);
    assert_eq!(built, hold(1000, 8, BandEntries::of([shorter])));
}

/// Where no cap is written, the cap is the sum of the queues' sizes. No
/// queue's size is the cap then, so each queue is an entry, and the hold's
/// own wait, which no band reads, is the longest of all.
#[test]
fn the_cap_is_the_sum_of_the_sizes_where_none_is_written() {
    let written = json!({
        "retry_after_s": { "min": 2, "max": 2 },
        "queues": [
            { "priority": { "min": 0 }, "size": 4, "timeout_ms": 500 },
            { "priority": { "max": -1 }, "size": 6, "timeout_ms": 1000 },
        ],
    });
    let (_, built) = hold_of(&scheduler(written), 0.5);
    let entries = BandEntries::of([entry((0, i32::MAX), 4, 500), entry((i32::MIN, -1), 6, 1000)]);
    let counted = Hold {
        enforce: false,
        share: 0.5,
        retry_after_s: (2, 2),
        ..hold(1000, 10, entries)
    };
    assert_eq!(built, counted);
}
