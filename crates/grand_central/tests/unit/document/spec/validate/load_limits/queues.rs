//! The cases of what the engine is given of a scheduler: the held range,
//! the hold's own size and wait, and which queue is an entry of the hold.

use serde_json::{json, Value};

use super::hold_of;
use crate::{
    document::spec::{AdmissionScheduler, QueueOrder},
    engine::framework::admission::{BandEntries, BandTerms, Hold, Reach},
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
        reserved_share: 0.0,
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
                "reserved_share": 0.2,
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
        reserved_share: 0.2,
    };
    assert_eq!(built, hold(120_000, 256, BandEntries::of([stated])));
}

/// A queue's `preemptible` is a leave and no act. Where no queue over it
/// states `can_preempt`, nothing reaches its requests: the queue is built
/// as one that writes no such word, and the word alone gives no entry.
/// Where a queue over it states the right under `enforce`, the queue is an
/// entry that keeps the word. Under `count-only` nobody is put out, so the
/// word keeps nothing there either.
#[test]
fn a_queues_word_of_its_own_requests_gives_an_entry_only_where_a_put_out_reaches_it() {
    let of = |mode: &str, can_preempt: bool| {
        let upper = json!({
            "priority": { "min": 0 }, "size": 8, "timeout_ms": 1000, "can_preempt": can_preempt,
        });
        let lower = json!({
            "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000,
            "preemptible": "before_first_byte",
        });
        let retry = json!({ "min": 1, "max": 5 });
        let written = json!({
            "mode": mode, "retry_after_s": retry, "size": 8, "queues": [upper, lower],
        });
        hold_of(&scheduler(written), 1.0).1
    };
    let upper = entry((0, i32::MAX), 8, 1000);
    let lower = entry((i32::MIN, -1), 8, 1000);

    // No queue over the lower one states the right: each queue says the
    // hold's own two words, and the hold keeps no entry.
    assert_eq!(of("enforce", false), hold(1000, 8, BandEntries::NONE));

    // The upper queue states the right: it is an entry, and so is the
    // lower one, which keeps its word.
    let reached = BandEntries::of([upper, lower]);
    let reached = reached.putting_out([(true, Reach::Never), (false, Reach::BeforeFirstByte)]);
    assert_eq!(of("enforce", true), hold(1000, 8, reached));

    // Under `count-only` the right does not act: the lower queue keeps
    // nothing of its word, and is no entry.
    let counted = BandEntries::of([upper]).putting_out([(false, Reach::Never)]);
    let counted = Hold {
        enforce: false,
        ..hold(1000, 8, counted)
    };
    assert_eq!(of("count-only", true), counted);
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
