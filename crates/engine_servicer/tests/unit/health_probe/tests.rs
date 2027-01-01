use std::{
    collections::HashSet,
    future::{pending, ready},
    sync::{Arc, Barrier, Mutex},
    thread,
};

use super::*;

fn never() -> Option<Instant> {
    None
}

#[tokio::test(start_paused = true)]
async fn the_probes_output_passes_at_once() {
    let before = Instant::now();
    let verdict = run(DEFAULT_TIMEOUT, never, ready(Ok(()))).await;
    assert_eq!(verdict, Verdict::Passed);
    assert_eq!(before.elapsed(), Duration::ZERO, "no step waited");
}

#[tokio::test(start_paused = true)]
async fn a_failed_probe_with_no_push_fails_at_once() {
    let verdict = run(
        DEFAULT_TIMEOUT,
        never,
        ready(Err(Status::unavailable("refused"))),
    )
    .await;
    assert_eq!(verdict, Verdict::Failed);
}

#[tokio::test(start_paused = true)]
async fn a_push_since_the_start_beats_a_failed_probe() {
    let stamp = Arc::new(Mutex::new(None));
    let reader = Arc::clone(&stamp);
    let pushed = async move {
        *stamp.lock().expect("stamp") = Some(Instant::now() + Duration::from_millis(1));
        Err(Status::unavailable("refused"))
    };
    let verdict = run(
        DEFAULT_TIMEOUT,
        move || *reader.lock().expect("stamp"),
        pushed,
    )
    .await;
    assert_eq!(verdict, Verdict::Passed);
}

#[tokio::test(start_paused = true)]
async fn a_push_while_the_probe_waits_passes_on_the_next_step() {
    let before = Instant::now();
    let stale = Instant::now() - Duration::from_secs(1);
    let reads = Mutex::new(0_u32);
    let last_output_at = || {
        let mut reads = reads.lock().expect("reads");
        *reads += 1;
        Some(if *reads <= 3 {
            stale
        } else {
            Instant::now() + Duration::from_millis(1)
        })
    };
    let verdict = run(DEFAULT_TIMEOUT, last_output_at, pending()).await;
    assert_eq!(verdict, Verdict::Passed);
    assert_eq!(
        before.elapsed(),
        STEP * 4,
        "three stale reads, the fourth a push"
    );
}

/// The connector floors its stamps to the millisecond, so a stamp within the starting millisecond
/// counts as a push since the start.
#[tokio::test(start_paused = true)]
async fn a_stamp_rounded_down_into_the_starting_millisecond_counts() {
    let floored = Instant::now() - Duration::from_micros(500);
    assert_eq!(
        run(
            DEFAULT_TIMEOUT,
            || Some(floored),
            ready(Err(Status::unavailable("refused")))
        )
        .await,
        Verdict::Passed
    );
    let stale = Instant::now() - STAMP_RESOLUTION;
    assert_eq!(
        run(
            DEFAULT_TIMEOUT,
            || Some(stale),
            ready(Err(Status::unavailable("refused")))
        )
        .await,
        Verdict::Failed
    );
}

#[tokio::test(start_paused = true)]
async fn neither_within_the_bound_times_out() {
    let before = Instant::now();
    let verdict = run(Duration::from_secs(3), never, pending()).await;
    assert_eq!(verdict, Verdict::TimedOut);
    assert_eq!(before.elapsed(), Duration::from_secs(3));
}

#[test]
fn a_role_other_than_null_is_disaggregated() {
    for raw in [
        "",
        "null",
        "{invalid",
        "[]",
        r#""prefill""#,
        r#"{"disaggregation_mode":"prefill""#,
        r#"{"disaggregation_mode":"prefill"} trailing"#,
        r#"{"tp_size":2}"#,
        r#"{"disaggregation_mode":null}"#,
        r#"{"disaggregation_mode":123}"#,
        r#"{"disaggregation_mode":-1}"#,
        r#"{"disaggregation_mode":1.5}"#,
        r#"{"disaggregation_mode":true}"#,
        r#"{"disaggregation_mode":{"kind":"prefill"}}"#,
        r#"{"disaggregation_mode":["prefill"]}"#,
        r#"{"disaggregation_mode":""}"#,
        r#"{"disaggregation_mode":"   "}"#,
        r#"{"disaggregation_mode":"null"}"#,
        r#"{"disaggregation_mode":"NULL"}"#,
        r#"{"disaggregation_mode":" null "}"#,
        r#"{"disaggregation_mode":"nu\u006cl"}"#,
        r#"{"disaggregation_mode":"none"}"#,
        r#"{"disaggregation_mode":"None"}"#,
        r#"{"disaggregation_mode":"NONE"}"#,
        r#"{"disaggregation_mode":" none "}"#,
        r#"{"disaggregation_mode":"no\u006ee"}"#,
        r#"{"disaggregation_mode":"prefill","disaggregation_mode":"null"}"#,
        r#"{"disaggregation_mode":"prefill","disaggregation_mode":null}"#,
        r#"{"disaggregation_mode":"prefill","disaggregation_mode":123}"#,
    ] {
        assert!(!disaggregated_role(raw), "expected false for {raw}");
    }
    for role in ["prefill", "decode", "encode"] {
        assert!(disaggregated_role(&format!(
            r#"{{"tp_size":4,"nested":{{"a":[1,2]}},"disaggregation_mode":"{role}"}}"#
        )));
    }
    for raw in [
        r#"{"disaggregation_mode":" prefill "}"#,
        r#"{"disaggregation_mode":"\u0070refill"}"#,
        r#"{"disaggregation\u005fmode":"prefill"}"#,
        r#"{"disaggregation_mode":"null","disaggregation_mode":"prefill"}"#,
        r#"{"disaggregation_mode":123,"disaggregation_mode":"prefill"}"#,
        r#"{"disaggregation_mode":"prefill","disaggregation_mode":"prefill"}"#,
    ] {
        assert!(disaggregated_role(raw), "expected true for {raw}");
    }
    let err = serde_json::Deserializer::from_str("123")
        .deserialize_map(DisaggregatedRole)
        .expect_err("non-object JSON fails map visitor");
    assert!(err.to_string().contains("JSON object"));
}

#[test]
fn probe_request_id_is_unique_across_threads_and_carries_monotonic_seq() {
    let parse_id = |id: &str| -> (u128, u64) {
        let rest = id
            .strip_prefix("HEALTH_CHECK_")
            .expect("HEALTH_CHECK_ prefix");
        let (nanos, seq) = rest.split_once('_').expect("nanos_seq suffix");
        assert_eq!(seq.len(), 16, "fixed 16-hex-digit suffix: {id}");
        assert!(
            seq.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "lowercase hex suffix: {id}"
        );
        (
            nanos.parse::<u128>().expect("nanos u128"),
            u64::from_str_radix(seq, 16).expect("seq hex u64"),
        )
    };

    let sample: Vec<String> = (0..16).map(|_| probe_request_id()).collect();
    let parsed: Vec<(u128, u64)> = sample.iter().map(|id| parse_id(id)).collect();
    for pair in parsed.windows(2) {
        assert!(pair[0].0 > 0);
        assert!(pair[1].1 > pair[0].1, "seq must advance: {pair:?}");
    }
    for (i, a) in sample.iter().enumerate() {
        for b in &sample[i + 1..] {
            assert!(!a.starts_with(b.as_str()) && !b.starts_with(a.as_str()));
        }
    }

    const THREADS: usize = 8;
    const PER_THREAD: usize = 500;
    let barrier = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                (0..PER_THREAD)
                    .map(|_| probe_request_id())
                    .collect::<Vec<_>>()
            })
        })
        .collect();

    let mut seen = HashSet::with_capacity(THREADS * PER_THREAD);
    for handle in handles {
        for id in handle.join().expect("probe worker thread") {
            let _ = parse_id(&id);
            assert!(seen.insert(id), "duplicate probe request id");
        }
    }
    assert_eq!(seen.len(), THREADS * PER_THREAD);
}
