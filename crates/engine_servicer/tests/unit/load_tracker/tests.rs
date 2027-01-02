use engine_zmq_client::LoadSignal;

use super::*;

#[path = "perf_tests.rs"]
mod perf_tests;

#[test]
fn prefill_capacity_unions_concurrency_preserves_idle_and_expires_per_rank() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    tracker.prefill_computed_at(0, 1_000, 10.0, 12.0, now);
    assert_eq!(tracker.estimate_at(0, 0, now).prefill_throughput, None);
    tracker.prefill_computed_at(0, 2_000, 11.0, 13.0, now);
    // 3000 computed tokens / 3 active seconds, not 4 summed request seconds.
    assert_eq!(
        tracker.estimate_at(0, 0, now).prefill_throughput,
        Some(1_000.0)
    );
    tracker.generated_at(0, 1, now);
    assert_eq!(tracker.estimate_at(0, 0, now).gen_throughput, 0.5);
    assert_eq!(
        tracker
            .estimate_at(0, 0, now + Duration::from_secs(30))
            .prefill_throughput,
        Some(1_000.0)
    );
    assert_eq!(tracker.estimate_at(1, 0, now).prefill_throughput, None);
    assert_eq!(
        tracker
            .estimate_at(0, 0, now + Duration::from_secs(61))
            .prefill_throughput,
        None
    );
}

#[test]
fn prefill_capacity_rejects_cache_hits_and_invalid_samples() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    for (tokens, start, end) in [
        (0, 1.0, 2.0),
        (100, 2.0, 1.0),
        (100, 1.0, 1.0),
        (100, f64::NAN, 2.0),
        (100, 1.0, f64::INFINITY),
    ] {
        tracker.prefill_computed_at(0, tokens, start, end, now);
    }
    assert_eq!(tracker.estimate_at(0, 0, now).prefill_throughput, None);
    tracker.prefill_computed_at(0, 1_000, 1.0, 2.0, now);
    tracker.prefill_computed_at(0, 1_000, 100.0, 101.0, now);
    // Idle engine time between requests is excluded.
    assert_eq!(
        tracker.estimate_at(0, 0, now).prefill_throughput,
        Some(1_000.0)
    );
}

#[test]
fn queued_token_work_is_the_youngest_waiting_prompts_discounted_by_the_hit_rate() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    assert_eq!(tracker.estimate_at(0, 5, now), LoadEstimate::default());

    tracker.submitted(0, &Arc::from("a"), 1_000);
    tracker.submitted(0, &Arc::from("b"), 300);
    tracker.submitted(0, &Arc::from("c"), 200);
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 500);
    assert_eq!(tracker.estimate_at(0, 0, now).queued_token_work, 0);
    assert_eq!(
        tracker.estimate_at(0, 10, now).queued_token_work,
        1_500,
        "never more than we hold"
    );

    tracker.first_output(0, "a", 1_000, 500);
    assert_eq!(tracker.pending(), 2);
    let estimate = tracker.estimate_at(0, 2, now);
    assert_eq!(estimate.cache_hit_rate, 0.5);
    assert_eq!(estimate.queued_token_work, 250);

    tracker.finished("b");
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 100);
    tracker.first_output(0, "c", 200, 200);
    assert_eq!(tracker.pending(), 0);
    assert_eq!(tracker.estimate_at(0, 3, now).queued_token_work, 0);
    assert!((tracker.estimate_at(0, 0, now).cache_hit_rate - 700.0 / 1_200.0).abs() < 1e-9);
}

#[test]
fn uncached_queued_tokens_are_exempt_from_cache_hit_discount() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    tracker.first_output(0, "prev", 600, 597);
    tracker.submitted_queued(0, &Arc::from("pd-tail"), QueuedTokens::Uncached(3));
    tracker.submitted_queued(0, &Arc::from("full-prompt"), QueuedTokens::Prompt(1_200));

    let youngest = tracker.estimate_at(0, 1, now);
    assert!((youngest.cache_hit_rate - 597.0 / 600.0).abs() < 1e-9);
    assert_eq!(youngest.queued_token_work, 6);
    assert_eq!(tracker.estimate_at(0, 2, now).queued_token_work, 9);

    tracker.finished("full-prompt");
    assert_eq!(tracker.estimate_at(0, 1, now).queued_token_work, 3);
}

#[test]
fn throughput_counts_tokens_inside_the_window_only() {
    let tracker = LoadTracker::default();
    let start = Instant::now();
    tracker.generated_at(0, 1_000, start);
    tracker.generated_at(0, 3_000, start + Duration::from_secs(1));
    let per_second = |estimate: LoadEstimate| estimate.gen_throughput;
    assert_eq!(
        per_second(tracker.estimate_at(0, 0, start + Duration::from_secs(1))),
        2_000.0
    );
    assert_eq!(
        per_second(tracker.estimate_at(0, 0, start + Duration::from_millis(2_500))),
        1_500.0
    );
    assert_eq!(
        per_second(tracker.estimate_at(0, 0, start + Duration::from_secs(4))),
        0.0
    );
    tracker.generated_at(0, 0, start + Duration::from_secs(4));
    assert_eq!(
        per_second(tracker.estimate_at(0, 0, start + Duration::from_secs(4))),
        0.0
    );
}

#[test]
fn the_hit_rate_averages_recent_first_outputs_and_ignores_empty_prompts() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    tracker.submitted(0, &Arc::from("x"), 0);
    tracker.first_output(0, "x", 0, 0);
    assert_eq!(tracker.estimate_at(0, 0, now).cache_hit_rate, 0.0);
    for index in 0..HIT_RATE_SAMPLES {
        tracker.first_output(0, &format!("old-{index}"), 100, 0);
    }
    assert_eq!(tracker.estimate_at(0, 0, now).cache_hit_rate, 0.0);
    for index in 0..HIT_RATE_SAMPLES {
        tracker.first_output(0, &format!("new-{index}"), 100, 100);
    }
    assert_eq!(
        tracker.estimate_at(0, 0, now).cache_hit_rate,
        1.0,
        "the old samples aged out"
    );
    tracker.first_output(0, "odd", 10, 50);
    assert!(tracker.estimate_at(0, 0, now).cache_hit_rate <= 1.0);
}

#[test]
fn servicer_clock_samples_read_the_same_capacity_as_engine_clock_ones() {
    let recorded = [
        (1_000_u32, 10.0_f64, 12.0_f64),
        (2_000, 11.0, 13.0),
        (600, 20.0, 20.5),
    ];
    let engine_timed = LoadTracker::default();
    let servicer_timed = LoadTracker::default();
    let now = Instant::now();
    let origin = servicer_timed.epoch;
    for (tokens, start, end) in recorded {
        engine_timed.prefill_computed_at(0, tokens, start, end, now);
        servicer_timed.prefill_observed(
            0,
            tokens,
            origin + Duration::from_secs_f64(start),
            origin + Duration::from_secs_f64(end),
        );
    }
    let expected = 3_600.0 / 3.5;
    assert_eq!(
        engine_timed.estimate_at(0, 0, now).prefill_throughput,
        Some(expected)
    );
    assert_eq!(
        servicer_timed
            .estimate_at(0, 0, origin + Duration::from_secs(21))
            .prefill_throughput,
        Some(expected)
    );
    assert_eq!(servicer_timed.prefill_samples(0), 3);
}

#[test]
fn a_probe_samples_the_computed_tokens_once_when_armed() {
    let tracker = LoadTracker::default();
    let start = tracker.epoch;
    let second = Duration::from_secs(1);
    let mut unarmed = PrefillProbe::default();
    unarmed.first_output(&tracker, 0, 1_000, 0, start + second);
    assert_eq!(tracker.prefill_samples(0), 0);
    let mut armed = PrefillProbe::armed(start);
    armed.first_output(&tracker, 0, 1_000, 400, start + second);
    armed.first_output(&tracker, 0, 1_000, 400, start + 2 * second);
    assert_eq!(tracker.prefill_samples(0), 1);
    let mut later = PrefillProbe::armed(start + 10 * second);
    later.first_output(&tracker, 0, 300, 0, start + 11 * second);
    assert_eq!(
        tracker
            .estimate_at(0, 0, start + 11 * second)
            .prefill_throughput,
        Some(450.0)
    );
    let mut hit = PrefillProbe::armed(start + 20 * second);
    hit.first_output(&tracker, 0, 500, 500, start + 21 * second);
    assert_eq!(tracker.prefill_samples(0), 2);
}

#[test]
fn overlapping_prefills_count_their_seconds_once() {
    let loads = LoadTracker::default();
    let now = loads.epoch;
    let second = Duration::from_secs(1);
    let submit = |request_id: &Arc<str>, at: Instant| {
        loads.submit(Submission {
            request_id,
            rank: 0,
            prompt_tokens: 1_000,
            at,
        })
    };
    let ids: Vec<Arc<str>> = (0..8).map(|index| Arc::from(format!("b{index}"))).collect();
    let mut batch: Vec<ChoiceLoad> = ids
        .iter()
        .map(|id| ChoiceLoad::new(0, 0, submit(id, now)))
        .collect();
    assert_eq!(loads.pending(), 8);
    for (id, choice) in ids.iter().zip(batch.iter_mut()) {
        choice.count_prompt(&loads, id, 1_000, 0, now + 2 * second);
    }
    assert_eq!((loads.pending(), loads.prefill_samples(0)), (0, 8));
    assert_eq!(
        loads.estimate_at(0, 0, now + 2 * second).prefill_throughput,
        Some(4_000.0)
    );
    let later = now + 10 * second;
    let mut ahead = ChoiceLoad::new(0, 0, submit(&Arc::from("ahead"), later));
    let mut behind = ChoiceLoad::new(0, 0, submit(&Arc::from("behind"), later));
    ahead.count_prompt(&loads, "ahead", 1_000, 0, later + second);
    behind.count_prompt(&loads, "behind", 1_000, 0, later + 2 * second);
    assert_eq!(loads.prefill_samples(0), 10);
    assert_eq!(
        loads
            .estimate_at(0, 0, later + 2 * second)
            .prefill_throughput,
        Some(2_500.0)
    );
}

#[test]
fn a_busy_period_is_one_entry_however_many_prefills_it_held() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    for _ in 0..256 {
        tracker.prefill_computed_at(0, 1_000, 10.0, 12.0, now);
    }
    assert_eq!(
        (tracker.prefill_entries(0), tracker.prefill_samples(0)),
        (1, 256)
    );
    assert_eq!(
        tracker.estimate_at(0, 0, now).prefill_throughput,
        Some(128_000.0)
    );
    tracker.prefill_computed_at(0, 1_000, 11.5, 13.0, now);
    tracker.prefill_computed_at(0, 500, 13.0, 13.5, now);
    tracker.prefill_computed_at(0, 500, 14.0, 15.0, now);
    assert_eq!(
        (tracker.prefill_entries(0), tracker.prefill_samples(0)),
        (2, 259)
    );
    assert_eq!(
        tracker.estimate_at(0, 0, now).prefill_throughput,
        Some(258_000.0 / 4.5)
    );

    let bursts = LoadTracker::default();
    for index in 0..(PREFILL_ENTRIES + 6) {
        let start = index as f64 * 10.0;
        bursts.prefill_computed_at(1, 100, start, start + 1.0, now);
    }
    assert_eq!(
        (bursts.prefill_entries(1), bursts.prefill_samples(1)),
        (PREFILL_ENTRIES, PREFILL_ENTRIES)
    );
    assert_eq!(
        bursts.estimate_at(1, 0, now).prefill_throughput,
        Some(100.0)
    );

    // Seconds leave with the tokens, never before them: a sample arriving after an entry's span
    // opens the next entry with its own interval; each entry is forgotten a window after its own
    // newest sample.
    let late = LoadTracker::default();
    let origin = late.epoch;
    let later = origin + Duration::from_secs(50);
    late.prefill_computed_at(0, 1_000, 0.0, 1.0, origin);
    late.prefill_computed_at(0, 1_000, 0.5, 1.5, later);
    late.prefill_computed_at(0, 1_000, 1.0, 1.5, later);
    assert_eq!(late.prefill_entries(0), 2);
    assert_eq!(
        late.estimate_at(0, 0, origin + Duration::from_secs(30))
            .prefill_throughput,
        Some(2_000.0)
    );
    assert_eq!(
        late.estimate_at(0, 0, origin + Duration::from_secs(100))
            .prefill_throughput,
        Some(2_000.0)
    );
    assert_eq!(
        late.estimate_at(0, 0, origin + Duration::from_secs(111))
            .prefill_throughput,
        None
    );
}

#[test]
fn a_rank_that_never_idles_reads_its_recent_rate() {
    let tracker = LoadTracker::default();
    let origin = tracker.epoch;
    let window = PREFILL_SAMPLE_TTL.as_secs_f64();
    let at = |seconds: f64| origin + Duration::from_secs_f64(seconds);
    let prefill = |index: u64| {
        let start = index as f64 * 0.5;
        let tokens = if start < 2.0 * window { 1_200 } else { 500 };
        tracker.prefill_computed_at(0, tokens, start, start + 0.5, at(start + 0.5));
    };
    let shift = 4 * PREFILL_SAMPLE_TTL.as_secs();
    (0..shift).for_each(&prefill);
    assert_eq!(
        tracker
            .estimate_at(0, 0, at(2.0 * window))
            .prefill_throughput,
        Some(2_400.0)
    );
    (shift..shift + 2 * PREFILL_SAMPLE_TTL.as_secs()).for_each(&prefill);
    let reading = tracker
        .estimate_at(0, 0, at(3.0 * window))
        .prefill_throughput
        .expect("a busy rank reads");
    assert!(
        (reading - 1_000.0).abs() < 30.0,
        "{reading} tokens per second a window after the shift"
    );
    assert_eq!(
        tracker
            .estimate_at(0, 0, at(3.0 * window + 0.5))
            .prefill_throughput,
        Some(1_000.0)
    );
    assert!(tracker.prefill_entries(0) <= PREFILL_ENTRIES);
}

#[test]
fn a_prefill_that_spanned_idle_seconds_keeps_them() {
    let tracker = LoadTracker::default();
    let origin = tracker.epoch;
    let at = |seconds: f64| origin + Duration::from_secs_f64(seconds);
    for index in 0..20 {
        let start = 0.1 + 0.25 * index as f64;
        tracker.prefill_computed_at(0, 100, start, start + 0.1, at(start + 0.1));
    }
    tracker.prefill_computed_at(0, 40_000, 0.0, 5.0, at(5.0));
    assert_eq!(
        tracker.estimate_at(0, 0, at(5.0)).prefill_throughput,
        Some(8_400.0)
    );
    let sealed = LoadTracker::default();
    let origin = sealed.epoch;
    let at = |seconds: f64| origin + Duration::from_secs_f64(seconds);
    for index in 0..4 {
        let start = 0.1 + 0.25 * index as f64;
        sealed.prefill_computed_at(0, 100, start, start + 0.1, at(start + 0.1));
    }
    sealed.prefill_computed_at(0, 20_000, 0.0, 2.5, at(2.5));
    assert_eq!(
        sealed.estimate_at(0, 0, at(2.5)).prefill_throughput,
        Some(8_160.0)
    );
    let late = LoadTracker::default();
    let origin = late.epoch;
    let at = |seconds: f64| origin + Duration::from_secs_f64(seconds);
    late.prefill_computed_at(0, 1_000, 2.0, 3.0, at(3.0));
    late.prefill_computed_at(0, 1_000, 0.0, 1.0, at(3.0));
    assert_eq!(
        late.estimate_at(0, 0, at(3.0)).prefill_throughput,
        Some(1_000.0)
    );
}

#[test]
fn choice_loads_credit_their_own_rank() {
    let loads = LoadTracker::default();
    let now = Instant::now();
    let probe = loads.submit(Submission {
        request_id: &Arc::from("r"),
        rank: 0,
        prompt_tokens: 100,
        at: now,
    });
    assert_eq!(loads.pending(), 1);
    let mut first = ChoiceLoad::new(0, 0, probe);
    let mut second = ChoiceLoad::new(1, 1, probe);
    assert_eq!((first.rank(), second.rank()), (0, 1));
    let later = now + Duration::from_millis(50);
    second.count_prompt(&loads, "r", 100, 0, later);
    assert_eq!((loads.pending(), loads.prefill_samples(1)), (1, 1));
    second.generated(&loads, 7, later);
    first.count_prompt(&loads, "r", 100, 40, later);
    first.count_prompt(&loads, "r", 100, 40, later);
    first.generated(&loads, 3, later);
    assert_eq!((loads.pending(), loads.prefill_samples(0)), (0, 1));
    let rank0 = loads.estimate_at(0, 0, later);
    let rank1 = loads.estimate_at(1, 0, later);
    assert_eq!((rank0.gen_throughput, rank1.gen_throughput), (1.5, 3.5));
    assert_eq!((rank0.cache_hit_rate, rank1.cache_hit_rate), (0.4, 0.0));
    let armed = loads.submit(Submission {
        request_id: &Arc::from("s"),
        rank: 1,
        prompt_tokens: 100,
        at: later,
    });
    let mut only = ChoiceLoad::new(1, 0, armed);
    only.count_prompt(&loads, "s", 100, 0, later + Duration::from_millis(10));
    assert_eq!((loads.pending(), loads.prefill_samples(1)), (0, 2));
}

#[test]
fn an_uncounted_choice_records_nothing() {
    let loads = LoadTracker::default();
    let now = Instant::now();
    let mut probe = ChoiceLoad::uncounted();
    probe.count_prompt(
        &loads,
        "HEALTH_CHECK_1",
        1,
        0,
        now + Duration::from_millis(10),
    );
    probe.generated(&loads, 1, now + Duration::from_millis(10));
    assert_eq!((loads.pending(), loads.prefill_samples(0)), (0, 0));
    let rank = loads.estimate_at(0, 0, now + Duration::from_millis(10));
    assert_eq!(
        (
            rank.cache_hit_rate,
            rank.gen_throughput,
            rank.prefill_throughput
        ),
        (0.0, 0.0, None)
    );
}

#[test]
fn each_rank_keeps_its_own_hit_rate_throughput_and_queue() {
    let tracker = LoadTracker::default();
    let now = Instant::now();
    tracker.submitted(0, &Arc::from("a"), 1_000);
    tracker.submitted(1, &Arc::from("b"), 400);
    tracker.submitted(1, &Arc::from("c"), 600);
    tracker.first_output(0, "a", 1_000, 0);
    tracker.first_output(1, "b", 400, 400);
    tracker.generated_at(0, 100, now);
    tracker.generated_at(1, 900, now);

    let rank0 = tracker.estimate_at(0, 1, now);
    let rank1 = tracker.estimate_at(1, 1, now);
    assert_eq!((rank0.cache_hit_rate, rank1.cache_hit_rate), (0.0, 1.0));
    assert_eq!((rank0.gen_throughput, rank1.gen_throughput), (50.0, 450.0));
    assert_eq!((rank0.queued_token_work, rank1.queued_token_work), (0, 0));
    tracker.first_output(1, "b", 400, 0);
    assert_eq!(tracker.estimate_at(1, 1, now).queued_token_work, 300);
    assert_eq!(tracker.estimate_at(2, 1, now), LoadEstimate::default());
}

#[test]
fn every_write_bumps_the_load_signal_and_a_read_does_not() {
    let signal = LoadSignal::default();
    let tracker = LoadTracker::new(signal.clone());
    let now = Instant::now();
    let request: Arc<str> = Arc::from("r");
    let mut seen = signal.version();
    let mut wrote = |what: &str| {
        let version = signal.version();
        assert_eq!(version, seen + 1, "{what} bumps once");
        seen = version;
    };
    tracker.submitted(0, &request, 100);
    wrote("a submit");
    tracker.first_output(0, "r", 100, 40);
    wrote("a first output");
    tracker.prefill_computed_at(0, 60, 1.0, 2.0, now);
    wrote("a prefill sample");
    tracker.generated_at(0, 3, now);
    wrote("streamed tokens");
    tracker.finished("r");
    wrote("a stream's end");
    tracker.estimate_at(0, 1, now);
    tracker.prefill_computed_at(0, 0, 1.0, 2.0, now);
    tracker.generated_at(0, 0, now);
    assert_eq!(
        signal.version(),
        seen,
        "a read, a cache hit and no tokens write nothing"
    );
}

#[tokio::test(start_paused = true)]
async fn paused_clock_expires_prefill_capacity_and_throughput() {
    let tracker = LoadTracker::default();
    tracker.prefill_computed(0, 1_000, 10.0, 12.0);
    tracker.prefill_computed(0, 2_000, 11.0, 13.0);
    assert_eq!(tracker.estimate(0, 0).prefill_throughput, Some(1_000.0));

    tokio::time::advance(PREFILL_SAMPLE_TTL).await;
    assert_eq!(tracker.estimate(0, 0).prefill_throughput, Some(1_000.0));

    tokio::time::advance(Duration::from_millis(1)).await;
    assert_eq!(tracker.estimate(0, 0).prefill_throughput, None);

    let probe = tracker.submit(Submission {
        request_id: &Arc::from("r1"),
        rank: 0,
        prompt_tokens: 1_000,
        at: Instant::now(),
    });
    let mut first = ChoiceLoad::new(0, 0, probe);
    tokio::time::advance(Duration::from_secs(1)).await;
    first.count_prompt(&tracker, "r1", 1_000, 0, Instant::now());
    first.generated(&tracker, 200, Instant::now());

    let probe = tracker.submit(Submission {
        request_id: &Arc::from("r2"),
        rank: 0,
        prompt_tokens: 1_000,
        at: Instant::now(),
    });
    let mut second = ChoiceLoad::new(0, 0, probe);
    tokio::time::advance(Duration::from_secs(1)).await;
    second.count_prompt(&tracker, "r2", 1_000, 0, Instant::now());

    let live = tracker.estimate(0, 0);
    let rate = live
        .prefill_throughput
        .expect("servicer-clock prefill rate");
    assert!((rate - 1_000.0).abs() < 1e-6, "{rate}");
    assert_eq!(live.gen_throughput, 100.0);

    tokio::time::advance(THROUGHPUT_WINDOW + Duration::from_millis(1)).await;
    assert_eq!(tracker.estimate(0, 0).gen_throughput, 0.0);

    tokio::time::advance(PREFILL_SAMPLE_TTL).await;
    assert_eq!(tracker.estimate(0, 0).prefill_throughput, None);
}

#[tokio::test(start_paused = true)]
async fn outside_tokio_runtime_falls_back_after_clock_pause() {
    std::thread::spawn(|| {
        let tracker = LoadTracker::new(LoadSignal::default());
        tracker.prefill_computed(0, 1_000, 10.0, 12.0);
        tracker.prefill_computed(0, 2_000, 11.0, 13.0);
        tracker.generated_at(0, 10, Instant::now());
        let estimate = tracker.estimate(0, 0);
        assert_eq!(estimate.prefill_throughput, Some(1_000.0));
        assert_eq!(estimate.gen_throughput, 5.0);
    })
    .join()
    .expect("sync thread does not panic");
}

#[test]
fn rejected_sub_millisecond_fallback_does_not_suppress_valid_engine_timing() {
    let loads = LoadTracker::default();
    let now = Instant::now();
    let mut choice = ChoiceLoad::new(0, 0, PrefillProbe::armed(now));
    choice.count_prompt(&loads, "r1", 200, 0, now + Duration::from_micros(200));
    assert_eq!(loads.prefill_samples(0), 0);
    choice.prefill_computed(&loads, PrefillSample::Anchored(200, 0.02, 0.0, now));
    assert_eq!(loads.prefill_samples(0), 1);
}

#[test]
fn anchored_engine_samples_unify_with_servicer_axis_and_expire_by_decode_tail() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    assert!(!loads.prefill_anchored_at(0, 200, 0.02, 90.0, at(100.0), at(100.0)));
    assert!(!loads.prefill_anchored_at(0, 200, 0.02, 30.0, at(60.0), at(100.0)));
    assert_eq!(loads.prefill_samples(0), 0);

    assert!(loads.prefill_anchored_at(0, 200, 0.02, 40.0, at(100.0), at(100.0)));
    assert!(loads.prefill_anchored_at(0, 200, 0.02, 40.0, at(100.05), at(100.05)));
    let rate = loads
        .estimate_at(0, 0, at(100.05))
        .prefill_throughput
        .expect("within 60s of kv_ready");
    assert!((rate - 10_000.0).abs() < 1e-6, "{rate}");
    assert_eq!(loads.estimate_at(0, 0, at(121.0)).prefill_throughput, None);

    let mixed = LoadTracker::default();
    let base = mixed.epoch + Duration::from_secs(10);
    assert!(mixed.prefill_observed(0, 200, base, base + Duration::from_millis(20)));
    assert!(mixed.prefill_anchored_at(
        0,
        200,
        0.02,
        0.0,
        base + Duration::from_millis(20),
        base + Duration::from_millis(20),
    ));
    assert_eq!(mixed.prefill_entries(0), 1);
    let combined = mixed
        .estimate_at(0, 0, base + Duration::from_millis(20))
        .prefill_throughput
        .expect("mixed rate");
    assert!((combined - 20_000.0).abs() < 1e-6, "{combined}");
}

#[test]
fn backdated_samples_evict_oldest_observed_never_fresher_samples() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    assert!(loads.prefill_anchored_at(0, 200, 0.02, 0.0, at(99.92), at(99.92)));
    assert!(loads.prefill_anchored_at(0, 200, 0.02, 0.0, at(99.97), at(99.97)));
    for idx in 0..PREFILL_ENTRIES {
        let tail = 59.1 + (idx as f64) * 0.01;
        assert_eq!(
            loads.prefill_anchored_at(0, 100, 0.002, tail, at(100.0), at(100.0)),
            idx < PREFILL_ENTRIES - 2,
            "first 62 backdated entries fill the ring; last 2 older entries are rejected"
        );
    }
    let rate = loads
        .estimate_at(0, 0, at(101.0))
        .prefill_throughput
        .expect("fresh samples must survive 64 backdated near-TTL completions");
    assert!((rate - 10_000.0).abs() < 1e-6, "{rate}");

    let descending = LoadTracker::default();
    let d_origin = descending.epoch;
    let d_at = |s: f64| d_origin + Duration::from_secs_f64(s);
    assert!(descending.prefill_anchored_at(0, 200, 0.02, 0.0, d_at(99.92), d_at(99.92)));
    assert!(descending.prefill_anchored_at(0, 200, 0.02, 0.0, d_at(99.97), d_at(99.97)));
    for idx in (0..PREFILL_ENTRIES).rev() {
        let tail = 59.1 + (idx as f64) * 0.01;
        assert!(
            descending.prefill_anchored_at(0, 100, 0.002, tail, d_at(100.0), d_at(100.0)),
            "ascending observations replace older entries once full"
        );
    }
    assert!(
        !descending.prefill_anchored_at(0, 100, 0.002, 59.95, d_at(100.0), d_at(100.0)),
        "incoming sample older than all 64 kept entries must be dropped"
    );
    let d_rate = descending
        .estimate_at(0, 0, d_at(101.0))
        .prefill_throughput
        .expect("fresh samples must survive descending backdated completions");
    assert!((d_rate - 10_000.0).abs() < 1e-6, "{d_rate}");

    let full = LoadTracker::default();
    let f_at = |s: f64| full.epoch + Duration::from_secs_f64(s);
    let add = |tokens, s: f64| full.prefill_anchored_at(0, tokens, 0.5, 0.0, f_at(s), f_at(s));
    assert!(add(50_000, 10.0));
    for i in 1..PREFILL_ENTRIES {
        assert!(add(100, 10.0 + 0.6 * i as f64));
    }
    assert!(add(100, 50.0), "a fresh sample at a full ring is kept");
    assert_eq!(full.prefill_entries(0), PREFILL_ENTRIES);
    let full_rate = full
        .estimate_at(0, 0, f_at(50.0))
        .prefill_throughput
        .expect("rate");
    assert!(
        (full_rate - 200.0).abs() < 1e-6,
        "the oldest entry must be the one evicted: {full_rate}"
    );
}

#[test]
fn interleaved_out_of_order_batch_finishes_merge_within_span() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    for _ in 0..PREFILL_ENTRIES {
        assert!(loads.prefill_anchored_at(0, 1_000, 0.1, 0.9, at(11.0), at(11.0)));
        assert!(loads.prefill_anchored_at(0, 1_000, 0.1, 0.4, at(11.0), at(11.0)));
    }
    assert_eq!(loads.prefill_entries(0), 2);
    assert_eq!(loads.prefill_samples(0), PREFILL_ENTRIES * 2);
    let rate = loads
        .estimate_at(0, 0, at(11.0))
        .prefill_throughput
        .expect("interleaved batches");
    assert!(
        (rate - 640_000.0).abs() < 1e-3,
        "expected 640000 tok/s, got {rate}"
    );
}

#[test]
fn anchored_one_millisecond_prefill_is_accepted_regardless_of_uptime() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    assert!(
        loads.prefill_anchored_at(0, 100, 0.001, 0.0, at(10.0), at(10.0)),
        "exact 1 ms prefill at end=10.0 must pass minimum-duration threshold"
    );
    assert!(loads.prefill_anchored_at(0, 100, 0.001, 0.0, at(100.0), at(100.0)));
    assert!(!loads.prefill_anchored_at(0, 100, 0.000_999, 0.0, at(10.0), at(10.0)));
    assert_eq!(loads.prefill_samples(0), 2);
}

#[test]
fn rejected_engine_timing_preserves_provisional_fallback_for_matched_stop() {
    let loads = LoadTracker::default();
    let now = Instant::now();
    let mut choice = ChoiceLoad::new(0, 0, PrefillProbe::armed(now).defer());
    choice.count_prompt(&loads, "r1", 200, 0, now + Duration::from_millis(20));
    assert_eq!(loads.prefill_samples(0), 0);
    choice.prefill_computed(
        &loads,
        PrefillSample::Anchored(200, 0.000_2, 0.0, now + Duration::from_millis(30)),
    );
    assert_eq!(loads.prefill_samples(0), 0);
    choice.commit_provisional(&loads);
    assert_eq!(
        loads.prefill_samples(0),
        1,
        "rejected 200 us engine sample must not erase provisional fallback"
    );
}

#[test]
fn rejected_engine_timing_disarms_immediate_fallback_on_prefill_role() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    let mut expired = ChoiceLoad::new(0, 0, PrefillProbe::armed(at(10.0)));
    expired.prefill_computed(&loads, PrefillSample::Anchored(200, 0.02, 90.0, at(10.02)));
    expired.count_prompt(&loads, "exp", 200, 0, at(10.02));
    assert_eq!(
        loads.prefill_samples(0),
        0,
        "expired engine timing must disarm immediate fallback on prefill role"
    );

    for i in 0..PREFILL_ENTRIES {
        let end = 50.0 + (i as f64) * 0.01;
        assert!(loads.prefill_anchored_at(1, 100, 0.002, 0.0, at(end), at(end)));
    }
    let baseline = loads
        .estimate_at(1, 0, at(55.0))
        .prefill_throughput
        .expect("full ring rate");
    let mut rejected = ChoiceLoad::new(1, 0, PrefillProbe::armed(at(55.0)));
    rejected.prefill_computed(
        &loads,
        PrefillSample::Anchored(50_000, 0.02, 20.0, at(55.02)),
    );
    rejected.count_prompt(&loads, "hist", 50_000, 0, at(55.02));
    let after = loads
        .estimate_at(1, 0, at(55.02))
        .prefill_throughput
        .expect("rate after history rejection");
    assert!(
        (after - baseline).abs() < 1e-6,
        "history-rejected engine timing must not fall back to a fresh 50k-token sample: before={baseline}, after={after}"
    );
}

#[test]
fn mixed_batch_receipt_anchored_and_fallback_samples_merge_at_exact_rate() {
    let loads = LoadTracker::default();
    let origin = loads.epoch;
    let at = |s: f64| origin + Duration::from_secs_f64(s);

    let receipt = at(10.0);
    let poll = at(10.045);
    assert!(loads.prefill_anchored_at(0, 200, 0.1, 0.0, receipt, poll));
    assert!(loads.prefill_observed(0, 200, at(9.98), receipt));
    assert!(loads.prefill_observed(0, 200, at(9.98), receipt));
    assert_eq!(loads.prefill_samples(0), 3);
    assert_eq!(loads.prefill_entries(0), 1);
    let rate = loads
        .estimate_at(0, 0, poll)
        .prefill_throughput
        .expect("merged mixed batch rate");
    assert!(
        (rate - 6_000.0).abs() < 1e-6,
        "expected exact 6000 tok/s with controlled timestamps, got {rate}"
    );
}
