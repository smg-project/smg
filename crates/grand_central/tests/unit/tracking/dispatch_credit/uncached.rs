//! With `spill.uncached_credit` on `prefix-affinity`, a profile counts the remaining prefill
//! on sized sends, as in the classic policy. Subtract held prompt tokens, apply the profile's
//! `least-load` mean prefill floor (the default if omitted), then cap at the original size.
//! Both the profile and the `sent.uncached_tokens` limit count sends in full on decode
//! (no prefill) or when the decision states no holding.

use super::*;

fn credited(floor: Option<u32>) -> PolicySpec {
    let load = match floor {
        Some(floor) => json!({ "least-load": { "mean_prefill_tokens": floor } }),
        None => json!("least-load"),
    };
    let prefix = json!({ "prefix-affinity": { "spill": { "uncached_credit": true } } });
    serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": { "score": ["avoid-sent", prefix, load], "pick": "best" }
        }
    }))
    .expect("a document")
}

/// `held` is the number of prompt tokens the decision says this worker holds.
fn send_held(engine: &Engine, row: &Candidate, side: Side, tokens: u32, held: u32) {
    let lease = Lease {
        issued_micros: START,
        tokens,
        ..Lease::default()
    };
    engine.dispatched_held(&lease, &target(row), side, DELAY, || true, || held);
}

#[test]
fn under_the_uncached_credit_a_send_to_a_holder_counts_what_is_left_to_prefill() {
    let (engine, sent) = counting(credited(Some(100)));
    assert!(sent.credits_remainder());
    let facts = clock(START + 700);
    let sends = [
        (401, 1_000, 600, 400),
        (409, 1_000, 950, 100),
        (419, 1_000, 2_000, 100),
        (421, 60, 30, 60),
        (431, 1_000, 0, 1_000),
    ];
    for (id, tokens, held, counted) in sends {
        let worker = row(id, 3);
        send_held(&engine, &worker, Side::Single, tokens, held);
        assert_eq!(
            sent.read(&facts, &worker),
            one(counted),
            "{tokens} stated, {held} held"
        );
    }
}

/// The profile leaves unsized requests whole for each reader to price.
#[test]
fn under_the_uncached_credit_a_decodes_send_and_an_unsized_one_count_as_they_did() {
    let (engine, sent) = counting(credited(Some(100)));
    let facts = clock(START + 700);
    let (decode, plain) = (row(433, 3), row(439, 3));
    send_held(&engine, &decode, Side::Decode, 1_000, 600);
    assert_eq!(sent.read(&facts, &decode), one(1_000));
    send_held(&engine, &plain, Side::Single, 0, 600);
    assert_eq!(
        sent.read(&facts, &plain),
        CreditedDispatches {
            unsized_requests: 1,
            ..one(0)
        }
    );
}

#[test]
fn the_uncached_credits_floor_is_the_mean_prefill_of_the_profiles_least_load() {
    for (written, floor) in [(Some(100), 100), (None, DEFAULT_MEAN_PREFILL_TOKENS)] {
        let (engine, sent) = counting(credited(written));
        let worker = row(443, 3);
        send_held(&engine, &worker, Side::Single, 5_000, 4_999);
        assert_eq!(sent.read(&clock(START + 700), &worker), one(floor));
    }
}

/// When no count credits held tokens, the inline and two-count paths skip the holding read.
#[test]
fn a_profile_without_the_uncached_credit_counts_a_send_whole_and_asks_no_holding() {
    let lease = Lease {
        issued_micros: START,
        tokens: 1_000,
        ..Lease::default()
    };
    let facts = clock(START + 700);
    let worker = row(449, 3);
    let unasked = || -> u32 { panic!("no count credits a remainder") };

    let (engine, sent) = built(None);
    assert!(!sent.credits_remainder());
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        unasked,
    );
    assert_eq!(sent.read(&facts, &worker), one(1_000));

    let (engine, counts) = two_counts([Some(60_000), None]);
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        unasked,
    );
    for count in &counts {
        assert_eq!(count.read(&facts, &worker), one(1_000));
    }
}

/// Both counts receive each send. Only one uses the holding, which the engine reads once per send.
#[test]
fn two_profiles_that_differ_in_the_uncached_credit_read_two_counts() {
    let credited = credited(Some(100));
    let mut document = document(None);
    let work = credited.profiles.get(POOL).expect("the profile").clone();
    document.profiles.insert("credited".to_owned(), work);
    document.bindings = serde_json::from_value(json!([
        { "match": { "model": "m" }, "profile": "credited" },
        { "match": { "model": "*" }, "profile": POOL }
    ]))
    .expect("two bindings");
    let (catalog, readers) = catalog();
    let engine = document.validate_in(&catalog, &[]);
    let engine = engine.expect("the profiles validate");
    assert_eq!(engine.sent_credits.len(), 2);
    let readers = readers.lock();
    let count = |credits: bool| {
        let mut counts = readers.iter();
        let found = counts.find(|count| count.credits_remainder() == credits);
        Arc::clone(found.expect("a count of each kind"))
    };
    let worker = row(457, 3);
    let asked = std::cell::Cell::new(0);
    let lease = Lease {
        issued_micros: START,
        tokens: 1_000,
        ..Lease::default()
    };
    let holding = || {
        asked.set(asked.get() + 1);
        600
    };
    engine.dispatched_held(
        &lease,
        &target(&worker),
        Side::Single,
        DELAY,
        || true,
        holding,
    );
    let facts = clock(START + 700);
    assert_eq!(count(true).read(&facts, &worker), one(400));
    assert_eq!(count(false).read(&facts, &worker), one(1_000));
    assert_eq!(asked.get(), 1);
}

/// Both counts receive each send and share a floor. For text alone, only the limit applies
/// the same subtraction, floor and cap to the estimate of `bytes / 4` tokens.
#[cfg(feature = "in-process")]
fn credited_under_a_load_limit() -> PolicySpec {
    let mut document = credited(Some(100));
    let admission = json!({
        "load_limits": { "single": [{ "limit": 4000, "metrics": [{ "name": "sent.uncached_tokens" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(admission).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    let binding = json!({ "match": { "model": "*" }, "profile": POOL, "admission": "batch" });
    document.bindings = vec![serde_json::from_value(binding).expect("a binding")];
    document
}

#[cfg(feature = "in-process")]
#[test]
fn a_load_limits_own_count_takes_a_send_of_text_by_its_bytes_less_the_holding() {
    let (catalog, readers) = catalog();
    let engine = credited_under_a_load_limit().validate_in(&catalog, &[]);
    let engine = engine.expect("the document validates");
    assert_eq!(engine.sent_credits.len(), 2, "the profile's, and its own");
    let profiles = Arc::clone(&readers.lock()[0]);
    let mut counts = engine.sent_credits.iter();
    let own = counts.find(|count| !Arc::ptr_eq(count, &profiles));
    let own = Arc::clone(own.expect("the load limit's own count"));
    assert!(profiles.credits_remainder() && own.credits_remainder());
    let facts = clock(START + 700);
    let text = |tokens: u32| CreditedDispatches {
        unsized_requests: 1,
        estimated_tokens: u64::from(tokens),
        ..one(0)
    };
    let sends = [
        (463, Side::Single, 4_000, 600, 400),
        (467, Side::Single, 4_000, 950, 100),
        (479, Side::Single, 4_000, 2_000, 100),
        (487, Side::Single, 240, 30, 60),
        (491, Side::Single, 4_000, 0, 1_000),
        (499, Side::Decode, 4_000, 600, 1_000),
    ];
    for (id, side, bytes, held, counted) in sends {
        let worker = row(id, 3);
        let lease = Lease {
            issued_micros: START,
            bytes,
            ..Lease::default()
        };
        engine.dispatched_held(&lease, &target(&worker), side, DELAY, || true, || held);
        let said = format!("{bytes} bytes, {held} held");
        assert_eq!(own.read(&facts, &worker), text(counted), "{said}");
        assert_eq!(profiles.read(&facts, &worker), text(bytes / 4), "{said}");
    }
}

/// A host reporting a dispatch through `on_dispatched` supplies no holding.
#[test]
fn a_dispatch_a_host_tells_the_engine_itself_counts_whole_under_the_uncached_credit() {
    let (engine, sent) = counting(credited(Some(100)));
    let worker = row(461, 3);
    send(&engine, &worker, START, 1_000);
    assert_eq!(sent.read(&clock(START + 700), &worker), one(1_000));
}
