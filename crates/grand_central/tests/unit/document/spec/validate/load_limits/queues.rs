//! The cases of what the engine is given of a scheduler: the held range,
//! each queue's priority, the hold's size and wait, and its entries.

use serde_json::{json, Value};

use super::hold_of;
use crate::{
    document::spec::{AdmissionScheduler, QueueOrder, QueuePreemptible},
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

/// A scheduler of one queue that states its priority, size and wait alone
/// is a hold with no entry. A cap written at the queue's size says the same.
#[test]
fn one_queue_of_its_required_words_alone_is_a_hold_with_no_entry() {
    let queue = json!({ "priority": -1, "size": 8, "timeout_ms": 1000 });
    let retry = json!({ "min": 1, "max": 5 });
    let written = json!({ "mode": "enforce", "retry_after_s": retry, "queues": [queue] });
    let (bands, built) = hold_of(&scheduler(written.clone()), 1.0);
    assert_eq!(bands, (i32::MIN, -1));
    assert!(built.entries.is_empty());
    assert_eq!(built, hold(1000, 8, BandEntries::NONE.over([-1])));

    let mut capped = written;
    capped["size"] = json!(8);
    let (bands, built) = hold_of(&scheduler(capped), 1.0);
    assert_eq!(bands, (i32::MIN, -1));
    assert_eq!(built, hold(1000, 8, BandEntries::NONE.over([-1])));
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
    let one = |entry: BandTerms| BandEntries::of([entry]).over([every.1]);

    let under = of(json!(8), json!({ "size": 4, "timeout_ms": 500 }));
    assert_eq!(under, hold(500, 8, one(entry(every, 4, 500))));

    let ages = json!({ "size": 8, "timeout_ms": 1000, "starvation_threshold_ms": 400 });
    let aged = BandTerms {
        starvation_threshold_ms: 400,
        ..entry(every, 8, 1000)
    };
    assert_eq!(of(json!(8), ages), hold(1000, 8, one(aged)));

    let fits = json!({
        "size": 8, "timeout_ms": 1000, "starvation_threshold_ms": 400, "order": "first-fit",
    });
    let first_fit = BandTerms {
        queue_order: QueueOrder::FirstFit,
        ..aged
    };
    assert_eq!(of(json!(8), fits), hold(1000, 8, one(first_fit)));
}

/// A queue that says the hold's own two words gives no entry beside one
/// that does, and the held range runs to the upper queue's priority.
#[test]
fn a_queue_beside_an_entry_reads_the_holds_own_words() {
    let written = json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 5 },
        "size": 256,
        "queues": [
            {
                "priority": -1,
                "size": 192,
                "timeout_ms": 30_000,
                "reserved_share": 0.2,
                "starvation_threshold_ms": 20_000,
                "order": "first-fit",
            },
            { "priority": -11, "size": 256, "timeout_ms": 120_000 },
        ],
    });
    let (bands, built) = hold_of(&scheduler(written), 1.0);
    assert_eq!(bands, (i32::MIN, -1));
    let stated = BandTerms {
        bands: (-10, -1),
        queue_timeout_ms: 30_000,
        starvation_threshold_ms: 20_000,
        queue_size: 192,
        queue_order: QueueOrder::FirstFit,
        reserved_share: 0.2,
    };
    let entries = BandEntries::of([stated]).over([-1, -11]);
    assert_eq!(built, hold(120_000, 256, entries));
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
        let upper = json!({ "size": 8, "timeout_ms": 1000, "can_preempt": can_preempt });
        let lower = json!({
            "priority": -1, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte",
        });
        let retry = json!({ "min": 1, "max": 5 });
        let written = json!({
            "mode": mode, "retry_after_s": retry, "size": 8, "queues": [upper, lower],
        });
        hold_of(&scheduler(written), 1.0).1
    };
    let tops = [i32::MAX, -1];
    let upper = entry((0, i32::MAX), 8, 1000);
    let lower = entry((i32::MIN, -1), 8, 1000);

    // No queue over the lower one states the right: each queue says the
    // hold's own two words, and the hold keeps no entry.
    assert_eq!(
        of("enforce", false),
        hold(1000, 8, BandEntries::NONE.over(tops))
    );

    // The upper queue states the right: it is an entry, and so is the
    // lower one, which keeps its word.
    let reached = BandEntries::of([upper, lower]).over(tops);
    let reached = reached.putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    assert_eq!(of("enforce", true), hold(1000, 8, reached));

    // Under `count-only` the right does not act: the lower queue keeps
    // nothing of its word, and is no entry.
    let counted = BandEntries::of([upper]).over(tops);
    let counted = counted.putting_out([(false, QueuePreemptible::Never)]);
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
            { "priority": 100, "size": 8, "timeout_ms": 500 },
            { "priority": -1, "size": 8, "timeout_ms": 1000 },
        ],
    });
    let (bands, built) = hold_of(&scheduler(written), 1.0);
    assert_eq!(bands, (i32::MIN, 100));
    let shorter = entry((0, 100), 8, 500);
    let entries = BandEntries::of([shorter]).over([100, -1]);
    assert_eq!(built, hold(1000, 8, entries));
}

/// Where no cap is written, the cap is the sum of the queues' sizes. No
/// queue's size is the cap then, so each queue is an entry, and the hold's
/// own wait, which no band reads, is the longest of all.
#[test]
fn the_cap_is_the_sum_of_the_sizes_where_none_is_written() {
    let written = json!({
        "retry_after_s": { "min": 2, "max": 2 },
        "queues": [
            { "priority": 100, "size": 4, "timeout_ms": 500 },
            { "priority": -1, "size": 6, "timeout_ms": 1000 },
        ],
    });
    let (_, built) = hold_of(&scheduler(written), 0.5);
    let entries = BandEntries::of([entry((0, 100), 4, 500), entry((i32::MIN, -1), 6, 1000)]);
    let counted = Hold {
        enforce: false,
        share: 0.5,
        retry_after_s: (2, 2),
        ..hold(1000, 10, entries.over([100, -1]))
    };
    assert_eq!(built, counted);
}

/// A table of no queues, as a room's default, reads each band as a queue of
/// its own; told of the whole list, it finds a number's queue among them.
#[test]
fn a_table_of_no_queues_keeps_each_band_as_a_queue_of_its_own() {
    let entries = BandEntries::of([entry((-10, -1), 4, 500)]);
    assert_eq!(entries.queue_of(-11), -11);
    assert_eq!(BandEntries::NONE.queue_of(7), 7);
    assert!(!entries.plain() && !BandEntries::NONE.plain(), "no queue");

    let told = entries.over([5, -1]);
    assert_eq!(told.queue_of(0), 5);
    assert_eq!(told.queue_of(-10), -1);
    assert_eq!(told.queue_of(-11), -1);
    assert!(!told.plain(), "two queues");
    assert!(
        BandEntries::NONE.over([5]).plain(),
        "one queue and no entry"
    );
}

/// A number's queue is the lowest whose priority is at or over it, in any
/// list order. A number over the highest queue is held by none.
#[test]
fn a_number_goes_to_the_lowest_queue_at_or_over_it() {
    let upper = json!({ "priority": 100, "size": 8, "timeout_ms": 1000 });
    let lower = json!({ "priority": 0, "size": 8, "timeout_ms": 1000 });
    for queues in [json!([upper.clone(), lower.clone()]), json!([lower, upper])] {
        let written = json!({
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 5 },
            "size": 8,
            "queues": queues,
        });
        let (bands, built) = hold_of(&scheduler(written), 1.0);
        assert_eq!(bands, (i32::MIN, 100), "200 is over the highest queue");
        assert!(built.entries.is_empty(), "both say the hold's own words");
        let queue_of = |band: i32| built.entries.queue_of(band);
        assert_eq!(queue_of(100), 100);
        assert_eq!(queue_of(50), 100);
        assert_eq!(queue_of(1), 100);
        assert_eq!(queue_of(0), 0);
        assert_eq!(queue_of(-100), 0);
        assert_eq!(queue_of(i32::MIN), 0);
    }
    let every = json!({
        "mode": "enforce",
        "retry_after_s": { "min": 1, "max": 5 },
        "queues": [{ "size": 8, "timeout_ms": 1000 }],
    });
    let (bands, built) = hold_of(&scheduler(every), 1.0);
    assert_eq!(bands, (i32::MIN, i32::MAX));
    assert_eq!(built.entries.queue_of(i32::MIN), i32::MAX);
    assert_eq!(built.entries.queue_of(i32::MAX), i32::MAX);
    let queues = json!([{ "size": 8, "timeout_ms": 1000 }, { "priority": 0, "size": 8, "timeout_ms": 1000 }]);
    let open = json!({ "retry_after_s": { "min": 1, "max": 5 }, "queues": queues });
    let (bands, built) = hold_of(&scheduler(open), 1.0);
    assert_eq!(bands, (i32::MIN, i32::MAX), "the open top holds 200");
    assert_eq!(built.entries.queue_of(200), i32::MAX);
    assert_eq!(built.entries.queue_of(0), 0);
}

/// A scheduler of eight queues is held whole.
#[test]
fn eight_queues_are_held_whole() {
    let tops = [70, 60, 50, 40, 30, 20, 10, 0];
    let queues: Vec<Value> = tops
        .iter()
        .map(|top| json!({ "priority": top, "size": 2, "timeout_ms": 1000 }))
        .collect();
    let written = json!({ "retry_after_s": { "min": 1, "max": 5 }, "queues": queues });
    let (bands, built) = hold_of(&scheduler(written), 1.0);
    assert_eq!(bands, (i32::MIN, 70));
    for top in tops {
        assert_eq!(built.entries.queue_of(top), top);
        assert_eq!(built.entries.queue_of(top - 9), top);
        let entry = built.entries.of_band(top).expect("each queue is an entry");
        assert_eq!(entry.bands.1, top);
    }
    assert_eq!(
        built.entries.of_band(-5).map(|entry| entry.bands),
        Some((i32::MIN, 0))
    );
}
