use std::time::{Duration, SystemTime};

use opentelemetry::Value;

use super::*;

fn test_trace() -> (OnceLock<Trace>, InMemorySpanExporter) {
    let slot = OnceLock::new();
    let exporter = Trace::capture(&slot);
    (slot, exporter)
}

fn f64_attr(span: &opentelemetry_sdk::trace::SpanData, key: &str) -> Option<f64> {
    span.attributes.iter().find_map(|kv| {
        (kv.key.as_str() == key)
            .then_some(&kv.value)
            .and_then(|v| match *v {
                Value::F64(n) => Some(n),
                _ => None,
            })
    })
}

#[test]
fn durations_omit_non_finite_negative_and_overflowing_intervals() {
    // Inverted timestamps (end < start) must be omitted rather than emitted as negative.
    let inverted = VllmEngineTiming {
        queued: Some(10.0),
        scheduled: Some(8.0),
        first_token: Some(6.0),
        last_token: Some(4.0),
    };
    assert_eq!(durations(&inverted), [None, None, None, None]);

    // NaN and +/-Inf inputs must be omitted rather than emitted as NaN/Inf.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_start = VllmEngineTiming {
            queued: Some(bad),
            scheduled: Some(1.0),
            first_token: Some(bad),
            last_token: Some(2.0),
        };
        assert_eq!(durations(&bad_start), [None, None, None, Some(1.0)]);

        let bad_end = VllmEngineTiming {
            queued: Some(1.0),
            scheduled: Some(bad),
            first_token: Some(2.0),
            last_token: Some(bad),
        };
        assert_eq!(durations(&bad_end), [None, None, None, None]);

        let both_bad = VllmEngineTiming {
            queued: Some(bad),
            scheduled: Some(bad),
            first_token: Some(bad),
            last_token: Some(bad),
        };
        assert_eq!(durations(&both_bad), [None, None, None, None]);
    }

    // Finite endpoints whose difference overflows to +Inf must also be omitted.
    let overflow = VllmEngineTiming {
        queued: Some(-f64::MAX),
        scheduled: Some(f64::MAX),
        first_token: Some(-f64::MAX),
        last_token: Some(f64::MAX),
    };
    assert_eq!(durations(&overflow), [None, None, None, Some(0.0)]);

    let inference_overflow = VllmEngineTiming {
        queued: None,
        scheduled: Some(-f64::MAX),
        first_token: Some(f64::MAX),
        last_token: Some(f64::MAX),
    };
    assert_eq!(
        durations(&inference_overflow),
        [None, None, Some(0.0), None]
    );

    // Partial corruption only omits affected intervals while keeping valid ones exact.
    let mixed = VllmEngineTiming {
        queued: Some(f64::NAN),
        scheduled: Some(2.0),
        first_token: Some(5.5),
        last_token: Some(4.0),
    };
    assert_eq!(durations(&mixed), [None, Some(3.5), None, Some(2.0)]);
}

#[tokio::test(start_paused = true)]
async fn finish_at_clamps_system_time_underflow_without_panicking() {
    let (slot, exporter) = test_trace();
    let trace = slot.get().expect("captured trace");

    let arrival = Instant::now();
    let req = trace.request(&Arc::from("req-underflow"), arrival, None);
    let elapsed = Duration::from_secs(5);
    tokio::time::advance(elapsed).await;

    // Choose a valid `SystemTime` close enough to the platform lower bound that
    // `checked_sub(5s)` underflows (`None`) on both Unix (i64::MIN) and non-negative-epoch OSes.
    let near_min = SystemTime::UNIX_EPOCH
        .checked_sub(Duration::from_secs(i64::MAX as u64))
        .unwrap_or(SystemTime::UNIX_EPOCH);
    assert!(
        near_min.checked_sub(elapsed).is_none(),
        "fixture must trigger SystemTime::checked_sub underflow"
    );

    req.finish_at(&VllmEngineTiming::default(), None, 8, 4, near_min);

    let normal_end = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    req.finish_at(&VllmEngineTiming::default(), None, 8, 4, normal_end);

    let spans = exporter.get_finished_spans().expect("finished spans");
    assert_eq!(spans.len(), 2);

    assert_eq!(spans[0].start_time, near_min);
    assert_eq!(spans[0].end_time, near_min);
    assert_eq!(f64_attr(&spans[0], "gen_ai.latency.e2e"), Some(5.0));

    assert_eq!(
        spans[1].start_time,
        SystemTime::UNIX_EPOCH + Duration::from_secs(95)
    );
    assert_eq!(spans[1].end_time, normal_end);
    assert_eq!(f64_attr(&spans[1], "gen_ai.latency.e2e"), Some(5.0));
}

#[tokio::test(start_paused = true)]
async fn finish_handles_out_of_order_first_output_and_omits_bad_engine_durations() {
    let (slot, exporter) = test_trace();
    let trace = slot.get().expect("captured trace");

    let earlier = Instant::now();
    tokio::time::advance(Duration::from_secs(3)).await;
    let arrival = Instant::now();
    let req = trace.request(&Arc::from("req-oop"), arrival, None);

    tokio::time::advance(Duration::from_secs(2)).await;
    let bad_timing = VllmEngineTiming {
        queued: Some(5.0),
        scheduled: Some(4.0),
        first_token: Some(f64::NAN),
        last_token: Some(f64::INFINITY),
    };
    req.finish(&bad_timing, Some(earlier), 12, 34);

    let spans = exporter.get_finished_spans().expect("finished spans");
    assert_eq!(spans.len(), 1);
    let span = &spans[0];
    assert_eq!(f64_attr(span, "gen_ai.latency.e2e"), Some(2.0));
    assert_eq!(
        f64_attr(span, "gen_ai.latency.time_to_first_token"),
        Some(0.0)
    );
    for key in [
        "gen_ai.latency.time_in_queue",
        "gen_ai.latency.time_in_model_prefill",
        "gen_ai.latency.time_in_model_decode",
        "gen_ai.latency.time_in_model_inference",
    ] {
        assert_eq!(f64_attr(span, key), None, "{key} must be omitted");
    }
}

#[tokio::test(start_paused = true)]
async fn finish_preserves_exact_normal_path_timestamps_and_latencies() {
    let (slot, exporter) = test_trace();
    let trace = slot.get().expect("captured trace");

    let arrival = Instant::now();
    let req = trace.request(&Arc::from("req-ok"), arrival, None);
    tokio::time::advance(Duration::from_millis(250)).await;
    let first_output = Instant::now();
    tokio::time::advance(Duration::from_millis(750)).await;

    let timing = VllmEngineTiming {
        queued: Some(10.0),
        scheduled: Some(10.5),
        first_token: Some(11.75),
        last_token: Some(13.0),
    };
    req.finish(&timing, Some(first_output), 100, 50);

    let spans = exporter.get_finished_spans().expect("finished spans");
    assert_eq!(spans.len(), 1);
    let span = &spans[0];
    assert_eq!(
        span.end_time.duration_since(span.start_time).unwrap(),
        Duration::from_secs(1)
    );
    assert_eq!(f64_attr(span, "gen_ai.latency.e2e"), Some(1.0));
    assert_eq!(
        f64_attr(span, "gen_ai.latency.time_to_first_token"),
        Some(0.25)
    );
    assert_eq!(f64_attr(span, "gen_ai.latency.time_in_queue"), Some(0.5));
    assert_eq!(
        f64_attr(span, "gen_ai.latency.time_in_model_prefill"),
        Some(1.25)
    );
    assert_eq!(
        f64_attr(span, "gen_ai.latency.time_in_model_decode"),
        Some(1.25)
    );
    assert_eq!(
        f64_attr(span, "gen_ai.latency.time_in_model_inference"),
        Some(2.5)
    );
    assert!(span
        .attributes
        .iter()
        .any(|kv| kv.key.as_str() == "gen_ai.request.id" && kv.value == Value::from("req-ok")));
    assert!(span
        .attributes
        .iter()
        .any(|kv| kv.key.as_str() == "gen_ai.usage.prompt_tokens" && kv.value == Value::I64(100)));
    assert!(span.attributes.iter().any(
        |kv| kv.key.as_str() == "gen_ai.usage.completion_tokens" && kv.value == Value::I64(50)
    ));
}
