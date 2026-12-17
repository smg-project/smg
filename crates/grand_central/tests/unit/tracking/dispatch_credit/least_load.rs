//! Cases of the least-load scorer over the dispatch credit: the count it
//! reads and shares, a send it prices at its mean, its profile's limit
//! and report delay, a later document or profile name, and where
//! presence is asked.

use super::*;

/// A profile of `least-load` under `name`, with the registered reader
/// beside it where `reader` says so.
fn load_document(name: &str, limit: Option<u32>, reader: bool) -> PolicySpec {
    let score = if reader {
        json!(["least-load", "avoid-sent"])
    } else {
        json!(["least-load"])
    };
    serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": { (name): { "sent_ttl_ms": limit, "score": score, "pick": "best" } }
    }))
    .expect("a document")
}

fn load_engine(name: &str, limit: Option<u32>) -> Engine {
    load_document(name, limit, false)
        .validate()
        .expect("the profile validates")
}

/// The scores of `rows` in a decision at `now_micros`, in the rows' order.
fn scores(engine: &Engine, rows: &[Candidate; 2], now_micros: u64) -> [f32; 2] {
    let pool = PoolFacts {
        pool_size: 2,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &clock(now_micros),
        &pool,
        rows,
        &Constraints::default(),
        &mut scratch,
    );
    let pick = decision.pick().expect("the rows route");
    let top = &pick.trace.top[..usize::from(pick.trace.top_len)];
    rows.each_ref().map(|row| {
        let scored = top.iter().find(|(id, _)| *id == row.id);
        scored.expect("each row is scored").1
    })
}

#[test]
fn least_load_reads_its_profiles_count_and_keeps_none_of_its_own() {
    let engine = load_engine(POOL, None);
    assert_eq!(engine.sent_credits.len(), 1);
    let rows = reporting();
    let lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    // The counts alone hear this send: a stage with a tally of its own
    // would score the two rows alike.
    engine.dispatched_sent(&lease, &target(&rows[0]), Side::Single, DELAY, || true);
    let [sent_to, other] = scores(&engine, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn least_load_and_a_reader_share_one_count_and_a_send_is_counted_once() {
    let (catalog, readers) = catalog();
    let engine = load_document(POOL, None, true)
        .validate_in(&catalog, &[])
        .expect("the profile validates");
    assert_eq!(engine.sent_credits.len(), 1);
    assert!(Arc::ptr_eq(&engine.sent_credits[0], &readers.lock()[0]));
    let rows = reporting();
    send(&engine, &rows[0], START, TOKENS);
    assert_eq!(
        engine.sent_credits[0].read(&clock(0), &rows[0]),
        one(TOKENS)
    );
}

#[test]
fn least_load_prices_a_send_of_no_stated_size_at_its_mean() {
    let mut document = load_document(POOL, None, false);
    document.profiles.get_mut(POOL).expect("the profile").score =
        vec![
            serde_json::from_value(json!({ "least-load": { "mean_prefill_tokens": 701 } }))
                .expect("a stage"),
        ];
    let engine = document.validate().expect("the profile validates");
    let rows = reporting();
    send(&engine, &rows[0], START, 0);
    send(&engine, &rows[1], START, 701);
    let sent = &engine.sent_credits[0];
    assert_eq!(
        sent.read(&clock(0), &rows[0]),
        CreditedDispatches {
            unsized_requests: 1,
            ..one(0)
        }
    );
    let [unsized_send, stated] = scores(&engine, &rows, START + 200_000);
    assert_eq!(unsized_send, stated);
    send(&engine, &rows[1], START, 1);
    let [unsized_send, stated] = scores(&engine, &rows, START + 200_000);
    assert!(stated < unsized_send, "{stated} against {unsized_send}");
}

/// A send of text alone states no size to `least-load` either. The stage
/// prices it at its mean prefill and adds nothing for the text's bytes,
/// which the count keeps apart for the documents' terms.
#[test]
fn least_load_prices_a_send_of_text_alone_at_its_mean() {
    let mut document = load_document(POOL, None, false);
    document.profiles.get_mut(POOL).expect("the profile").score =
        vec![
            serde_json::from_value(json!({ "least-load": { "mean_prefill_tokens": 701 } }))
                .expect("a stage"),
        ];
    let engine = document.validate().expect("the profile validates");
    let rows = reporting();
    // 404 bytes of text: 101 by the bytes over four.
    let text = Lease {
        issued_micros: START,
        bytes: 404,
        ..Lease::default()
    };
    engine.on_dispatched(&text, &target(&rows[0]), Side::Single, DELAY);
    send(&engine, &rows[1], START, 701);
    assert_eq!(
        engine.sent_credits[0].read(&clock(0), &rows[0]),
        CreditedDispatches {
            unsized_requests: 1,
            estimated_tokens: 101,
            ..one(0)
        }
    );
    let [text_send, stated] = scores(&engine, &rows, START + 200_000);
    assert_eq!(text_send, stated);
}

#[test]
fn the_profiles_limit_ends_least_loads_credit() {
    let limited = load_engine(POOL, Some(17));
    let unlimited = load_engine(POOL, None);
    let rows = reporting();
    for engine in [&limited, &unlimited] {
        send(engine, &rows[0], START, TOKENS);
    }
    let ends = START + u64::from(DELAY) + 17_000;
    let [sent_to, other] = scores(&limited, &rows, ends - 1);
    assert!(sent_to < other, "{sent_to} against {other}");
    let [sent_to, other] = scores(&limited, &rows, ends);
    assert_eq!(sent_to, other);
    // With no limit the credit stands until a report reflects the send.
    let [sent_to, other] = scores(&unlimited, &rows, ends + 7_300_000);
    assert!(sent_to < other, "{sent_to} against {other}");
    let reflected = rows.map(|row| Candidate {
        load_sampled_at_micros: START + u64::from(DELAY),
        ..row
    });
    let [sent_to, other] = scores(&unlimited, &reflected, ends + 7_300_000);
    assert_eq!(sent_to, other);
}

/// [`load_engine`] under the report delay and the time limit `limit`.
fn delayed_load_engine(limit: Option<u32>) -> Engine {
    let mut document = load_document(POOL, limit, false);
    document
        .profiles
        .get_mut(POOL)
        .expect("the profile")
        .sent_report_delay_ms = Some(REPORT_DELAY_MS);
    document.validate().expect("the profile validates")
}

#[test]
fn the_profiles_report_delay_keeps_least_loads_credit_past_a_report_sampled_sooner() {
    let delayed = delayed_load_engine(None);
    let plain = load_engine(POOL, None);
    let rows = reporting();
    for engine in [&delayed, &plain] {
        send(engine, &rows[0], START, TOKENS);
    }
    let now = START + u64::from(DELAY) + 200_000;
    // A report three milliseconds behind the send reflects it where the
    // profile sets no delay, and leaves the credit under a delay of five.
    let [sent_to, other] = scores(&plain, &sampled(3_000), now);
    assert_eq!(sent_to, other);
    let [sent_to, other] = scores(&delayed, &sampled(3_000), now);
    assert!(sent_to < other, "{sent_to} against {other}");
    // A report five behind it ends the credit.
    let [sent_to, other] = scores(&delayed, &sampled(REPORT_DELAY), now);
    assert_eq!(sent_to, other);
}

#[test]
fn least_load_under_a_limit_and_a_delay_follows_both() {
    let engine = delayed_load_engine(Some(20));
    send(&engine, &reporting()[0], START, TOKENS);
    let sent_at = START + u64::from(DELAY);
    // A report three milliseconds behind the send: the delay keeps the
    // credit.
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 4_000);
    assert!(sent_to < other, "{sent_to} against {other}");
    // The limit ends it at twenty, under the same report.
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 19_999);
    assert!(sent_to < other, "{sent_to} against {other}");
    let [sent_to, other] = scores(&engine, &sampled(3_000), sent_at + 20_000);
    assert_eq!(sent_to, other);
}

#[test]
fn a_new_documents_least_load_keeps_the_sends_of_the_standing_one() {
    let standing = load_engine(POOL, None);
    let rows = reporting();
    send(&standing, &rows[0], START, TOKENS);
    let next = load_engine(POOL, None);
    next.succeed(&standing);
    let [sent_to, other] = scores(&next, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn least_load_under_a_new_profile_name_keeps_the_sends_under_its_settings() {
    let standing = load_engine(POOL, None);
    let rows = reporting();
    send(&standing, &rows[0], START, TOKENS);
    let next = load_engine("renamed", None);
    next.succeed(&standing);
    let [sent_to, other] = scores(&next, &rows, START + 700);
    assert!(sent_to < other, "{sent_to} against {other}");
}

#[test]
fn presence_is_asked_only_where_a_send_enters_a_rank() {
    let (engine, sent) = built(None);
    let a = row(197, 3);
    let lease = Lease {
        issued_micros: START,
        tokens: TOKENS,
        ..Lease::default()
    };
    // A rank the count does not know is asked for, and a row that left
    // enters none.
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || false);
    assert!(!sent.credits().tally.load().contains_key(&(a.id, a.dp_rank)));
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || true);
    // A rank it knows takes the send unasked.
    engine.dispatched_sent(&lease, &target(&a), Side::Single, DELAY, || {
        panic!("a known rank was asked for")
    });
    assert_eq!(sent.read(&clock(0), &a).requests, 2);
}

#[test]
fn a_limit_is_taken_where_least_load_reads_the_sends() {
    assert_eq!(load_engine(POOL, Some(71)).sent_credits.len(), 1);
}
