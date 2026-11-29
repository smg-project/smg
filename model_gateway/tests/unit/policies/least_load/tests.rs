use std::collections::HashMap;

use openai_protocol::worker::SchedulerLoadSnapshot;
use smg_worker::{
    identity::basic::WorkerType,
    load::state::{one_rank_load, one_rank_load_reqs_only, TestFeed},
    test_support::no_health_check,
};

use super::*;
use crate::{
    policies::test_support::{fed_pair, make_worker},
    routers::{
        common::snapshot::test_support::worker_of, grpc::backend_client::BasicWorkerBuilder,
    },
};

/// The selection's debug line names the worker it selected masked.
#[test]
fn the_selection_line_names_the_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let workers = [
        make_worker("http://user:s3cret@a:8000/v1?token=s3cret"),
        make_worker("http://user:s3cret@b:8000/v1?token=s3cret"),
    ];
    let selected = LeastLoadPolicy::new()
        .select_worker(&workers, &SelectWorkerInfo::default())
        .expect("one of two healthy workers");
    let host = ["a", "b"][selected];
    assert!(logs.contain(&format!(
        "least_load selected http://***@{host}:8000/v1 (score"
    )));
    assert!(!logs.contain("s3cret"));
}

/// Invalid or incomplete rank capacity falls back to the fleet input rate.
#[test]
fn prefill_uses_only_valid_complete_input_capacity() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://prefill:1")
            .worker_type(WorkerType::Prefill)
            .build(),
    );
    let drain = |load: &WorkerLoadResponse| {
        LeastLoadPolicy::drain_rate(LeastLoadPolicy::live_drain_rate(&prefill, load), 9_000.0)
    };
    let mut load = one_rank_load(10_000, 0.0, 0.5);
    // Input capacity remains usable between batches, with no running requests.
    load.loads[0].num_running_reqs = 0;
    for rate in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::NAN),
        Some(f64::INFINITY),
    ] {
        load.loads[0].prefill_throughput = rate;
        assert_eq!(drain(&load), 9_000.0);
    }
    load.loads[0].prefill_throughput = Some(5_000.0);
    assert_eq!(drain(&load), 5_000.0);
    load.dp_rank_count = 2;
    assert_eq!(drain(&load), 9_000.0);
    let mut second = load.loads[0].clone();
    second.dp_rank = 1;
    second.prefill_throughput = Some(7_000.0);
    load.loads.push(second);
    assert_eq!(drain(&load), 12_000.0);
    load.loads[1].prefill_throughput = None;
    assert_eq!(drain(&load), 9_000.0);
    for rank in &mut load.loads {
        rank.prefill_throughput = Some(f64::MAX);
    }
    assert_eq!(drain(&load), 9_000.0);
    load.loads.clear();
    assert_eq!(drain(&load), 9_000.0);
}

/// Finite per-worker rates can overflow when summed; unmeasured peers must
/// still price their queued work at a finite, positive fallback rate.
#[test]
fn prefill_fleet_rate_overflow_uses_configured_capacity() {
    let policy = LeastLoadPolicy::with_params(0.15, 1024, 4_000.0);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = ["http://p1:1", "http://p2:2", "http://p3:3"]
        .into_iter()
        .map(|url| {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Prefill)
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    for (measured, expected) in [(5_000.0, 5_000.0), (f64::MAX, 4_000.0)] {
        let loads = workers
            .iter()
            .enumerate()
            .map(|(index, worker)| {
                let mut load = one_rank_load(1_000, 0.0, 0.0);
                load.loads[0].prefill_throughput = (index < 2).then_some(measured);
                (worker.url().to_string(), load)
            })
            .collect();
        feed.publish(&loads);
        let candidates = policy.resolve_for_test(&workers, &[0, 1, 2]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert_eq!(inputs.nominal_throughput, expected);
        assert_eq!(
            policy.score(&workers[2], &candidates[2], &inputs),
            2_024.0 / expected
        );
    }
}

/// A mixed prefill pool, each worker's load read through its own
/// engine's `GetLoads` conversion: a measured worker is priced on its
/// own rate whichever engine reported it, so the faster one wins with
/// four times the queued work; a worker whose conversion carries no
/// measurement is priced at the fleet's measured mean, not at the
/// configured default (which would hand the pick to its slower peer).
#[test]
fn a_mixed_fleet_prices_measured_workers_alike_and_unmeasured_ones_at_the_mean() {
    use smg_grpc_client::{sglang_proto, tokenspeed_proto};
    let report = |snapshot: SchedulerLoadSnapshot| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![snapshot],
        ..Default::default()
    };
    let measured_fast = report(SchedulerLoadSnapshot::from(sglang_proto::SchedulerLoad {
        num_running_reqs: 1,
        num_waiting_uncached_tokens: 8_000,
        prefill_throughput: Some(40_000.0),
        ..Default::default()
    }));
    let measured_slow = report(SchedulerLoadSnapshot::from(
        tokenspeed_proto::SchedulerLoad {
            num_running_reqs: 1,
            num_waiting_uncached_tokens: 2_000,
            prefill_throughput: Some(4_000.0),
            ..Default::default()
        },
    ));
    let unmeasured = report(SchedulerLoadSnapshot::from(
        tokenspeed_proto::SchedulerLoad {
            num_running_reqs: 1,
            num_waiting_uncached_tokens: 2_000,
            ..Default::default()
        },
    ));
    for (peer, peer_score, expected) in [
        (measured_slow, 3_024.0 / 4_000.0, 0),
        (unmeasured, 3_024.0 / 40_000.0, 1),
    ] {
        let policy = LeastLoadPolicy::with_params(0.15, 1024, 1_000.0);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = ["http://p1:1", "http://p2:2"]
            .into_iter()
            .map(|url| worker_of(url, WorkerType::Prefill))
            .collect();
        feed.publish(&HashMap::from([
            (workers[0].url().to_string(), measured_fast.clone()),
            (workers[1].url().to_string(), peer),
        ]));
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert_eq!(
            policy.score(&workers[0], &candidates[0], &inputs),
            9_024.0 / 40_000.0
        );
        assert_eq!(
            policy.score(&workers[1], &candidates[1], &inputs),
            peer_score
        );
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(expected)
        );
    }
}

/// Prefill scores and missing-peer estimates must not track output-token rates.
#[test]
fn prefill_ignores_generation_rate() {
    let policy = LeastLoadPolicy::with_params(0.15, 1024, 4_000.0);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = ["http://prefill:1", "http://missing:2"]
        .into_iter()
        .map(|url| worker_of(url, WorkerType::Prefill))
        .collect();
    workers[1].increment_load();
    for generated in [0.0, 0.5, 10_000.0] {
        feed.publish(&HashMap::from([(
            workers[0].url().to_string(),
            one_rank_load(10_000, 0.0, generated),
        )]));
        let candidates = policy.resolve_for_test(&workers, &[0, 1]);
        let inputs = policy.score_inputs(&workers, &candidates);
        assert_eq!(inputs.nominal_throughput, 4_000.0);
        // 10,000 queued plus the fixture's one running request at p̄.
        let prefill = (10_000.0 + 1024.0) / 4_000.0;
        assert_eq!(policy.score(&workers[0], &candidates[0], &inputs), prefill);
        assert_eq!(
            policy.score(&workers[1], &candidates[1], &inputs),
            prefill + 1024.0 / 4_000.0
        );
    }
}

/// Decode and regular workers retain live generation rates and zero-rate fallback.
#[test]
fn generation_rate_still_prices_decode_and_regular() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    for role in [WorkerType::Decode, WorkerType::Regular] {
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(
            BasicWorkerBuilder::new("http://worker:1")
                .worker_type(role)
                .build(),
        )];
        for generated in [0.0, 0.5, 10_000.0] {
            let mut load = one_rank_load(10_000, 0.0, generated);
            load.loads[0].prefill_throughput = Some(99_000.0);
            let expected = if generated > 0.0 {
                generated
            } else {
                DEFAULT_THROUGHPUT
            };
            assert_eq!(
                LeastLoadPolicy::drain_rate(
                    LeastLoadPolicy::live_drain_rate(&workers[0], &load),
                    DEFAULT_THROUGHPUT
                ),
                expected
            );
            feed.publish(&HashMap::from([(workers[0].url().to_string(), load)]));
            let candidates = policy.resolve_for_test(&workers, &[0]);
            let inputs = policy.score_inputs(&workers, &candidates);
            assert_eq!(inputs.nominal_throughput, expected);
            // 10,000 queued plus the fixture's one running request at p̄.
            assert_eq!(
                policy.score(&workers[0], &candidates[0], &inputs),
                (10_000.0 + 1024.0) / expected
            );
        }
    }
}

#[test]
fn running_work_survives_the_poll_credit_reset() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut busy = one_rank_load(0, 0.0, 0.0);
    busy.loads[0].num_running_reqs = 1;
    let mut idle = one_rank_load(0, 0.1, 0.0);
    idle.loads[0].num_running_reqs = 0;
    let loads = HashMap::from([
        (workers[0].url().to_string(), busy),
        (workers[1].url().to_string(), idle),
    ]);
    // Dispatch credit is gone once the scheduler reports the request.
    feed.publish(&loads);
    assert_eq!(policy.load_state_for_test(workers[0].url()), (true, 0, 0));
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn reclaimable_prefix_cache_does_not_make_an_idle_worker_busy() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut idle = one_rank_load(0, 1.0, 0.0);
    idle.loads[0].active_token_usage = Some(0.0);
    let mut busy = one_rank_load(0, 0.5, 0.0);
    busy.loads[0].active_token_usage = Some(0.5);
    busy.loads[0].num_running_reqs = 1;
    feed.publish(&HashMap::from([
        (workers[0].url().to_string(), idle),
        (workers[1].url().to_string(), busy),
    ]));
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(0)
    );
}

#[test]
fn a_cold_fleet_of_128_spreads_a_thousand_misses() {
    // No report anywhere: every worker scores its live in-flight count,
    // zero for all, so the whole fleet ties on every request.
    let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
    let workers: Vec<Arc<dyn Worker>> = (0..128)
        .map(|i| make_worker(&format!("http://w{i}:8000")))
        .collect();
    let info = SelectWorkerInfo::default();
    let mut hits = vec![0usize; workers.len()];
    for _ in 0..1000 {
        hits[policy.select_worker(&workers, &info).unwrap()] += 1;
    }
    let mean = 1000.0 / workers.len() as f64;
    assert!(
        hits.iter().all(|&h| h >= 1),
        "a worker never chosen: {hits:?}"
    );
    let max = *hits.iter().max().unwrap();
    assert!(
        max as f64 <= 3.0 * mean,
        "max {max} over a mean of {mean:.1}: {hits:?}"
    );
}

#[test]
fn a_strictly_cheaper_worker_wins_every_time() {
    let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
    let workers: Vec<Arc<dyn Worker>> = (0..128)
        .map(|i| make_worker(&format!("http://w{i}:8000")))
        .collect();
    for (i, worker) in workers.iter().enumerate() {
        if i != 77 {
            worker.increment_load();
        }
    }
    let info = SelectWorkerInfo::default();
    for _ in 0..1000 {
        assert_eq!(policy.select_worker(&workers, &info), Some(77));
    }
}

#[test]
fn scores_within_epsilon_of_the_minimum_tie() {
    // Four idle workers whose reports differ by a KV digit far below the
    // epsilon; an exact-equality tie handed everything to the first.
    let policy = LeastLoadPolicy::new().with_tie_break_seed(7);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = (0..4)
        .map(|i| make_worker(&format!("http://w{i}:8000")))
        .collect();
    let mut loads = HashMap::new();
    for (i, worker) in workers.iter().enumerate() {
        loads.insert(
            worker.url().to_string(),
            one_rank_load(0, i as f64 * 1e-9, 100.0),
        );
    }
    feed.publish(&loads);
    let info = SelectWorkerInfo::default();
    let mut hits = [0usize; 4];
    for _ in 0..400 {
        hits[policy.select_worker(&workers, &info).unwrap()] += 1;
        // Release the winner's credit so every pick sees the same four scores.
        feed.publish(&loads);
    }
    assert!(hits.iter().all(|&h| h >= 50), "{hits:?}");
}

#[test]
fn equal_score_ties_spread_across_workers() {
    // Three identically-loaded workers score exactly equal; the argmin
    // must sample ties uniformly rather than herd on the first index.
    // Fresh policy per draw: selection credits in-flight tokens to the
    // winner, which breaks the tie for subsequent draws on one instance.
    let urls = ["http://a:8000", "http://b:8000", "http://c:8000"];
    let mut seen = [false; 3];
    for _ in 0..150 {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|u| make_worker(u)).collect();
        let mut loads = HashMap::new();
        for url in urls {
            loads.insert(url.to_string(), one_rank_load(1000, 0.2, 100.0));
        }
        feed.publish(&loads);
        let idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        seen[idx] = true;
        if seen.iter().all(|&s| s) {
            break;
        }
    }
    assert!(
        seen.iter().all(|&s| s),
        "equal-score ties must spread across all workers, saw {seen:?}"
    );
}

#[test]
fn a_worker_without_a_report_is_scored_like_its_peers() {
    // Two workers report queues of different depth; the third never
    // answered the load poll. Unknown load must not read as idle, or the
    // whole fleet herds onto the one worker nobody has heard from; nor
    // may it read as the peers' average, which would let the deeper
    // queue beat it. It ties with the best-known peer: both the lightly
    // loaded peer and the unreported worker are picked, the heavily
    // loaded peer never.
    let urls = ["http://a:8000", "http://b:8000", "http://c:8000"];
    let mut seen = [0usize; 3];
    for _ in 0..150 {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|u| make_worker(u)).collect();
        let mut loads = HashMap::new();
        loads.insert(
            urls[0].to_string(),
            one_rank_load_reqs_only(1, 0.125, 100.0),
        );
        loads.insert(
            urls[1].to_string(),
            one_rank_load_reqs_only(3, 0.125, 100.0),
        );
        feed.publish(&loads);
        let idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        seen[idx] += 1;
    }
    assert_eq!(seen[1], 0, "the deeper queue must never win: {seen:?}");
    assert!(
        seen[0] > 0 && seen[2] > 0,
        "the unreported worker ties with the best-known peer: {seen:?}"
    );
    // Two-way tie sampled uniformly: Binomial(150, 1/2), mean 75.
    assert!(
        seen[2] < 120,
        "the unreported worker must share, not take, the traffic: {seen:?}"
    );
}

#[test]
fn cold_start_picks_lowest_in_flight() {
    // No load reports yet -> join-shortest-queue on live in-flight count.
    let policy = LeastLoadPolicy::new();
    let a = make_worker("http://a:8000");
    let b = make_worker("http://b:8000");
    for _ in 0..5 {
        a.increment_load();
    }
    let workers = vec![a, b];
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn unaccounted_requests_are_the_in_flight_beyond_the_report_and_the_credit() {
    let w = make_worker("http://a:8000");
    for _ in 0..12 {
        w.increment_load();
    }
    let mut load = one_rank_load(0, 0.0, 100.0);
    load.loads[0].num_running_reqs = 5;
    load.loads[0].num_waiting_reqs = 2;
    let reported = LeastLoadPolicy::new()
        .report_facts(&w, &load, true)
        .expect("a usage that is a number is a reading")
        .reported_requests;
    assert_eq!(reported, 7, "running plus waiting");
    assert_eq!(
        LeastLoadPolicy::unaccounted_requests(&w, reported, 3),
        2,
        "12 held, 7 reported, 3 credited since the sample"
    );
    assert_eq!(
        LeastLoadPolicy::unaccounted_requests(&w, reported, 10),
        0,
        "a report that covers the in-flight leaves nothing"
    );
}

#[test]
fn a_report_that_omits_the_requests_the_router_holds_is_floored_by_them() {
    // Both workers report an empty engine, sampled now; the router holds
    // 40 requests on `a` that the report does not show (dispatched, not
    // yet seen by the engine, their credit released by the fresh sample).
    // `a` must read as 40 requests of work, not as an idle peer of `b`:
    // every pick goes to `b` until its own credit has grown to the same.
    let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0).with_tie_break_seed(1);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let a = make_worker("http://a:8000");
    let b = make_worker("http://b:8000");
    for _ in 0..40 {
        a.increment_load();
    }
    let workers = vec![a, b];
    let mut idle = one_rank_load(0, 0.0, 2000.0);
    idle.loads[0].num_running_reqs = 0;
    idle.sampled_at = Some(Instant::now());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), idle.clone());
    loads.insert("http://b:8000".to_string(), idle);
    feed.publish(&loads);
    let info = SelectWorkerInfo::default();
    for pick in 0..40 {
        assert_eq!(
            policy.select_worker(&workers, &info),
            Some(1),
            "pick {pick} went to the worker whose report hides its load"
        );
    }
}

#[test]
fn a_report_that_accounts_for_the_routers_requests_adds_nothing() {
    // `a` holds 10 requests and reports them running; `b` holds 10 and
    // reports them waiting, at the mean prefill each. The floor adds
    // nothing to either, so the reports alone decide: `a`, whose work is
    // running rather than queued, ties with `b` on the estimate, and a
    // third worker that holds nothing wins outright.
    let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let a = make_worker("http://a:8000");
    let b = make_worker("http://b:8000");
    let c = make_worker("http://c:8000");
    for _ in 0..10 {
        a.increment_load();
        b.increment_load();
    }
    let workers = vec![a, b, c];
    let mut running = one_rank_load(0, 0.0, 2000.0);
    running.loads[0].num_running_reqs = 10;
    let mut waiting = one_rank_load_reqs_only(10, 0.0, 2000.0);
    waiting.loads[0].num_running_reqs = 0;
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), running);
    loads.insert("http://b:8000".to_string(), waiting);
    loads.insert("http://c:8000".to_string(), one_rank_load(0, 0.0, 2000.0));
    feed.publish(&loads);
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(2)
    );
    let inputs = ScoreInputs {
        nominal_throughput: 2000.0,
        fleet_has_loads: true,
        peer_baseline: 0.0,
    };
    let candidates = policy.resolve_for_test(&workers, &[0, 1]);
    let score_a = policy.score(&workers[0], &candidates[0], &inputs);
    let score_b = policy.score(&workers[1], &candidates[1], &inputs);
    assert!(
        (score_a - score_b).abs() < TIE_EPSILON_SECS,
        "{score_a} vs {score_b}"
    );
    assert!((score_a - 10.0 * 1024.0 / 2000.0).abs() < 1e-9, "{score_a}");
}

#[test]
fn the_floor_excludes_hidden_backlogs_without_tilting_the_healthy_fleet() {
    // Two of eight workers hold 16 requests each that their fresh reports
    // do not show (admission throttled: the requests wait in front of the
    // engine); the six healthy ones hold 2 each, reported as running.
    // Over 60 picks, each dispatched (the load counter moves as the
    // router's would) with no report in between, the two take nothing
    // and the six water-fill evenly: the floor steers off the hidden
    // backlogs, not onto a favourite.
    let policy = LeastLoadPolicy::with_params(0.0, 1024, 2000.0);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| make_worker(&format!("http://w{i}:8000")))
        .collect();
    let mut loads = HashMap::new();
    for (i, worker) in workers.iter().enumerate() {
        let hidden = i < 2;
        for _ in 0..if hidden { 16 } else { 2 } {
            worker.increment_load();
        }
        let mut load = one_rank_load(0, 0.0, 2000.0);
        load.loads[0].num_running_reqs = if hidden { 0 } else { 2 };
        loads.insert(worker.url().to_string(), load);
    }
    feed.publish(&loads);
    let mut picks = [0usize; 8];
    for _ in 0..60 {
        let idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        workers[idx].increment_load();
        picks[idx] += 1;
    }
    assert_eq!(&picks[..2], &[0, 0], "{picks:?}");
    let healthy = &picks[2..];
    let spread = healthy.iter().max().unwrap() - healthy.iter().min().unwrap();
    assert!(spread <= 1, "{picks:?}");
}

#[test]
fn a_report_releases_the_dispatches_made_up_to_its_sample_and_keeps_the_rest() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers = vec![make_worker("http://a:8000")];
    let info = SelectWorkerInfo::default();
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);

    // Two dispatches, then the engine is sampled, then one more.
    policy.select_min_expected_wait(&workers, &[0], &info, "test");
    policy.select_min_expected_wait(&workers, &[0], &info, "test");
    std::thread::sleep(std::time::Duration::from_millis(2));
    let sampled_at = Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(2));
    policy.select_min_expected_wait(&workers, &[0], &info, "test");
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 3072, 3));

    let mut sampled = one_rank_load(0, 0.1, 100.0);
    sampled.sampled_at = Some(sampled_at);
    loads.insert("http://a:8000".to_string(), sampled.clone());
    feed.publish(&loads);
    assert_eq!(
        policy.load_state_for_test("http://a:8000"),
        (true, 1024, 1),
        "the dispatch after the sample stays as credit"
    );

    // The same record republished (the monitor's shared snapshot on a
    // pushed record from another worker) releases nothing more.
    feed.publish(&loads);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));

    // A report without a sample instant is taken as sampled when it is
    // published: it releases everything dispatched before then.
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
}

#[test]
fn the_tally_keeps_a_bounded_history_for_a_worker_that_never_reports() {
    let mut dispatch = SincePollDispatch::default();
    let at = Instant::now();
    let later = at + std::time::Duration::from_millis(1);
    let kept = SINCE_POLL_DISPATCHES_KEPT as u64;
    for _ in 0..kept {
        dispatch.record(at, 7);
    }
    for _ in 0..100 {
        dispatch.record(later, 7);
    }
    // Past the bound the oldest entry is folded into the one behind it:
    // the tally counts every dispatch, and a report sampled at the first
    // instant releases the folded entry and leaves the 100 later ones.
    assert_eq!(dispatch.dispatches.len(), SINCE_POLL_DISPATCHES_KEPT);
    assert_eq!(
        (dispatch.tokens, dispatch.requests),
        (7 * (kept + 100), kept + 100)
    );
    assert_eq!(dispatch.credit_after(Some(at)), (7 * 100, 100, true));
    dispatch.release_through(at);
    assert_eq!((dispatch.tokens, dispatch.requests), (7 * 100, 100));

    // A worker that takes 10,000 dispatches a report, each report sampled
    // 9,000 dispatches back: the fold a sample does not reach is sealed
    // and the next report releases it. The tally settles at 18,190 where
    // 9,000 dispatches are unreported, and each read asks for the write
    // phase, the first one for the seal alone.
    let mut steady = SincePollDispatch::default();
    let (mut now, mut asked) = (later, Vec::new());
    for charged in [10_000, 18_191, 18_190, 18_190] {
        let mut sampled_at = now;
        for dispatched in 1..=10_000 {
            now += std::time::Duration::from_nanos(1);
            steady.record(now, 1);
            if dispatched == 1_000 {
                sampled_at = now;
            }
        }
        asked.push(steady.credit_after(Some(sampled_at)).2);
        // The read prices what the release leaves, and a report sampled
        // now leaves nothing: the folds of both entries count in it.
        assert_eq!(
            steady.credit_after(Some(sampled_at)),
            (charged, charged, true)
        );
        assert_eq!(steady.credit_after(Some(now)), (0, 0, true));
        steady.release_through(sampled_at);
        assert_eq!((steady.tokens, steady.requests), (charged, charged));
        // Sealed once: a further read of the same report asks for nothing.
        assert!(!steady.credit_after(Some(sampled_at)).2);
    }
    assert_eq!(asked, [true; 4]);
}

#[test]
fn waiting_queue_cap_zero_disables_veto() {
    // Cap 0 keeps the historical behavior: arbitrarily deep queues stay
    // routable.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(0.0, 1024, 100.0));
    let mut loads = HashMap::new();
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load_reqs_only(1000, 0.0, 100.0),
    );
    loads.insert(
        "http://b:8000".to_string(),
        one_rank_load_reqs_only(1000, 0.0, 100.0),
    );
    feed.publish(&loads);
    assert!(policy
        .select_worker(&workers, &SelectWorkerInfo::default())
        .is_some());
}

#[test]
fn nominal_throughput_is_scoped_to_the_candidates() {
    // Dark a (2 in-flight) vs reporting b, with an outsider c reporting an
    // extreme throughput. a's drain-time estimate must use the nominal
    // rate of the CANDIDATES (b's 100 tok/s -> 20.48s > b's 10.04s), not
    // a fleet-wide mean that c's 100k tok/s would dominate (0.04s < b).
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let a = make_worker("http://a:8000");
    for _ in 0..2 {
        a.increment_load();
    }
    let workers = vec![
        a,
        make_worker("http://b:8000"),
        make_worker("http://c:8000"),
    ];
    let mut loads = HashMap::new();
    loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
    loads.insert(
        "http://c:8000".to_string(),
        one_rank_load(0, 0.2, 100_000.0),
    );
    feed.publish(&loads);
    assert_eq!(
        policy.select_min_expected_wait(&workers, &[0, 1], &SelectWorkerInfo::default(), "test"),
        Some(1)
    );
}

#[test]
fn known_token_count_credits_exact_inflight_work() {
    // pick1 routes a 2100-token request to idle a, crediting exactly its
    // token count: a becomes 21.04s vs b's 20.52s, so pick2 goes to b.
    // The p̄ = 1024 fallback would leave a at 10.28s and herd onto a.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.2, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(2048, 0.2, 100.0));
    feed.publish(&loads);

    let tokens = vec![7u32; 2100];
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn routes_to_lower_queued_token_work() {
    // Equal KV/throughput; the worker with fewer queued tokens wins.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
    feed.publish(&loads);
    // a: 8000/100 = 80s ; b: 1000/100 = 10s -> pick b.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn queue_depth_without_token_count_still_ranks_workers() {
    // Both backends report a queue but no token count for it. Reading the
    // absent count as an empty queue scores them identically, so the pick
    // is a coin flip and a badly backlogged worker keeps drawing traffic.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new()); // p̄ = 1024
    let mut loads = HashMap::new();
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load_reqs_only(64, 0.2, 100.0),
    );
    loads.insert(
        "http://b:8000".to_string(),
        one_rank_load_reqs_only(6, 0.2, 100.0),
    );
    feed.publish(&loads);
    // a: 64*1024/100 ≈ 655s ; b: 6*1024/100 ≈ 61s -> b, on every draw
    // (20 is well short of the in-flight credit crossover).
    for _ in 0..20 {
        assert_eq!(
            policy.select_worker(&workers, &SelectWorkerInfo::default()),
            Some(1)
        );
    }
}

#[test]
fn reported_queue_tokens_win_over_the_estimate() {
    // A backend reporting both must be scored on the real token count:
    // 200 queued short requests are less work than one long one.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut a = one_rank_load(500, 0.2, 100.0);
    a.loads[0].num_waiting_reqs = 200;
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), a);
    loads.insert("http://b:8000".to_string(), one_rank_load(8000, 0.2, 100.0));
    feed.publish(&loads);
    // a: its reported 500/100 = 5s, not 200*1024 ; b: 8000/100 = 80s -> a.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(0)
    );
}

#[test]
fn empty_queue_is_not_penalized() {
    // Neither backend has a queue; the estimate must not manufacture one,
    // leaving the KV barrier to decide.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(
        2.0,
        DEFAULT_MEAN_PREFILL_TOKENS,
        DEFAULT_THROUGHPUT,
    ));
    let mut loads = HashMap::new();
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load_reqs_only(0, 0.9, 100.0),
    );
    loads.insert(
        "http://b:8000".to_string(),
        one_rank_load_reqs_only(0, 0.1, 100.0),
    );
    feed.publish(&loads);
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn throughput_normalization_prefers_faster_worker() {
    // Same queued tokens; the faster worker (higher throughput) drains sooner.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(5000, 0.2, 50.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(5000, 0.2, 500.0));
    feed.publish(&loads);
    // a: 5000/50 = 100s ; b: 5000/500 = 10s -> pick b.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn idle_rank_rate_is_not_a_live_throughput() {
    // Only a rank with requests running has a live rate; an idle rank's
    // gauge is whatever its last decode interval left behind.
    let mut load = one_rank_load(0, 0.1, 0.36);
    load.loads[0].num_running_reqs = 0;
    assert_eq!(live_throughput(&load), 0.0);

    load.loads.push(SchedulerLoadSnapshot {
        dp_rank: 1,
        num_running_reqs: 4,
        gen_throughput: 800.0,
        ..Default::default()
    });
    assert_eq!(live_throughput(&load), 800.0);
}

#[test]
fn stale_idle_rate_does_not_herd_a_burst() {
    // Two idle workers: a reports the ~0.36 tok/s residual of its last
    // one-token health generation, b reports nothing. Scored against the
    // residual, a's first dispatch would read as 1024 / 0.36 ≈ 2800 s and
    // the rest of the burst would follow b until the next poll. Neither
    // rate is live, so both score at the default throughput and the
    // burst water-fills.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut a = one_rank_load(0, 0.1, 0.36);
    a.loads[0].num_running_reqs = 0;
    let mut b = one_rank_load(0, 0.1, 0.0);
    b.loads[0].num_running_reqs = 0;
    feed.publish(&HashMap::from([
        ("http://a:8000".to_string(), a),
        ("http://b:8000".to_string(), b),
    ]));

    let mut picks = [0usize; 2];
    for _ in 0..8 {
        let idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        picks[idx] += 1;
    }
    assert_eq!(picks, [4, 4]);
}

#[test]
fn idle_worker_is_scored_at_its_busy_peers_rate() {
    // a is busy at 8000 tok/s; b is idle, its gauge a stale residual. At a
    // flat 2000 tok/s a dispatch to b would read as four times one to a
    // and a would take four of every five; at its peers' nominal rate the
    // two score alike (a's running request apart) and the burst
    // water-fills, the ties drawn at random.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut b = one_rank_load(0, 0.1, 0.36);
    b.loads[0].num_running_reqs = 0;
    feed.publish(&HashMap::from([
        ("http://a:8000".to_string(), one_rank_load(0, 0.1, 8000.0)),
        ("http://b:8000".to_string(), b),
    ]));

    let mut picks = [0usize; 2];
    for _ in 0..8 {
        let idx = policy
            .select_worker(&workers, &SelectWorkerInfo::default())
            .unwrap();
        picks[idx] += 1;
    }
    assert!(picks.iter().all(|&n| n >= 3), "{picks:?}");
}

#[test]
fn zero_throughput_falls_back_to_default() {
    // A backend that reports no gen_throughput (0); the score must still
    // discriminate via the configured default_throughput, not collapse.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new()); // default_throughput = 2000
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(10000, 0.2, 0.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(1000, 0.2, 0.0));
    feed.publish(&loads);
    // gen_throughput=0 -> default 2000: a 10000/2000=5s ; b 1000/2000=0.5s -> pick b.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

#[test]
fn missing_snapshot_estimated_in_time_units() {
    // Worker a reports ~40s of queued work; worker b has no snapshot but 5
    // live in-flight. Scoring b on raw count (5) would wrongly beat a's 40s;
    // scoring it as drain time (5 * p̄ / nominal ≈ 51s) keeps the lighter a.
    let policy = LeastLoadPolicy::new(); // p̄ = 1024
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let a = make_worker("http://a:8000");
    let b = make_worker("http://b:8000");
    for _ in 0..5 {
        b.increment_load();
    }
    let workers = vec![a, b];
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(4000, 0.0, 100.0));
    feed.publish(&loads);
    // a: 4000/100 = 40s ; b: 5 * 1024 / 100 ≈ 51.2s -> pick a.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(0)
    );
}

#[test]
fn kv_barrier_avoids_full_worker() {
    // No queued work; the convex KV barrier steers off the near-full worker.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::with_params(
        2.0,
        DEFAULT_MEAN_PREFILL_TOKENS,
        DEFAULT_THROUGHPUT,
    ));
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.98, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.0, 100.0));
    feed.publish(&loads);
    // a: 0 + 2*0.98/0.02 = 98 ; b: 0 -> pick b.
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(1)
    );
}

/// Twenty picks over the pair, the reports published again after each so
/// every pick reads the same two.
fn twenty_picks(
    policy: &LeastLoadPolicy,
    feed: &TestFeed,
    workers: &[Arc<dyn Worker>],
    loads: &HashMap<String, WorkerLoadResponse>,
) -> [usize; 2] {
    let mut picks = [0usize; 2];
    feed.publish(loads);
    for _ in 0..20 {
        picks[policy
            .select_worker(workers, &SelectWorkerInfo::default())
            .unwrap()] += 1;
        feed.publish(loads);
    }
    picks
}

/// A report whose KV usage is not a number has no reading. Scored, its
/// wait is not a number either and no comparison holds against it: the
/// first worker of the order kept every request, whatever its queue and
/// whatever its peer reported.
#[test]
fn a_usage_that_is_not_a_number_in_first_position_does_not_keep_every_request() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
    let mut loads = HashMap::new();
    // The first: eight requests waiting and a usage nobody can read.
    // The second: idle.
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load_reqs_only(8, f64::NAN, 100.0),
    );
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));

    let picks = twenty_picks(&policy, &feed, &workers, &loads);

    assert!(
        picks[1] > 0,
        "the idle worker is taken, not shut out by its peer's position: {picks:?}"
    );
}

/// The same report in a later position lost every comparison instead: a
/// worker with an empty queue was never taken.
#[test]
fn a_usage_that_is_not_a_number_in_a_later_position_is_not_shut_out() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
    let mut loads = HashMap::new();
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load_reqs_only(3, 0.1, 100.0),
    );
    loads.insert(
        "http://b:8000".to_string(),
        one_rank_load(0, f64::NAN, 100.0),
    );

    let picks = twenty_picks(&policy, &feed, &workers, &loads);

    assert!(
        picks[1] > 0,
        "scored as a worker without a report: it shares with its best-known peer: {picks:?}"
    );
}

/// The rule of the two cases above, at the report: under the expected
/// wait a pressure that is NaN is no reading, on the only rank as on one
/// rank of several. A rank's usage is its pressure where it states no
/// active usage; beside a stated one it is no input of the score, and the
/// report reads on. Nothing else is dropped: an infinite pressure is a
/// number, and the resident-work score keeps every report.
#[test]
fn a_report_whose_pressure_is_nan_has_no_reading_for_the_expected_wait() {
    let policy = LeastLoadPolicy::new();
    let worker = make_worker("http://a:8000");
    let facts = |load: &WorkerLoadResponse| policy.report_facts(&worker, load, true);
    // A rank that states no active usage: its usage is its pressure.
    let usage = one_rank_load(0, f64::NAN, 100.0);
    assert!(facts(&usage).is_none(), "the usage");
    // The active usage a rank states, beside a usage that is a number.
    let mut active = one_rank_load(0, 0.5, 100.0);
    active.loads[0].active_token_usage = Some(f64::NAN);
    assert!(facts(&active).is_none(), "the active usage");
    let mut two = one_rank_load(0, 0.5, 100.0);
    let mut second = two.loads[0].clone();
    second.dp_rank = 1;
    second.token_usage = f64::NAN;
    two.loads.push(second);
    two.dp_rank_count = 2;
    assert!(facts(&two).is_none(), "one rank of two");
    // A usage that is NaN beside a stated active usage that is a number:
    // the pressure is the stated one.
    let mut stated = one_rank_load(0, f64::NAN, 100.0);
    stated.loads[0].active_token_usage = Some(0.2);
    let read = facts(&stated).expect("the pressure is the stated active usage");
    assert_eq!(read.kv_pressure, 0.2, "the usage beside an active usage");

    // An infinite pressure is a number: the report reads on.
    for value in [f64::NEG_INFINITY, f64::INFINITY, 0.5] {
        let plain = one_rank_load(0, value, 100.0);
        let read = facts(&plain).expect("a pressure that is a number is a reading");
        assert_eq!(read.kv_pressure, value);
    }
    // The resident-work score does not read the pressure.
    assert!(
        policy.report_facts(&worker, &usage, false).is_some(),
        "a NaN pressure under the resident-work score keeps its report"
    );
}

/// Twenty picks for one cell of the table below. The first worker
/// reports `usage` as its KV usage and a tenth of its peer's resident
/// tokens; each worker holds the one request its report counts.
fn picks_of_cell(usage: f64, resident_work: bool) -> [usize; 2] {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
    let report = |usage: f64, resident: i64| {
        let mut load = one_rank_load(0, usage, 100.0);
        load.loads[0].num_resident_tokens = Some(resident);
        load
    };
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), report(usage, 100_000));
    loads.insert("http://b:8000".to_string(), report(0.1, 1_000_000));
    for worker in &workers {
        worker.increment_load();
    }
    let info = SelectWorkerInfo::default();
    let mut picks = [0usize; 2];
    feed.publish(&loads);
    for _ in 0..20 {
        let pick = if resident_work {
            policy.select_min_resident_work(&workers, &[0, 1], &info, "test", 0)
        } else {
            policy.select_worker(&workers, &info)
        };
        picks[pick.unwrap()] += 1;
        feed.publish(&loads);
    }
    picks
}

/// The fix changes the answer only where the answer was the defect: a
/// NaN pressure under the expected wait, where the first worker of the
/// order kept every request. Every other cell of objective by value
/// reads as it did: the wait clamps an infinite pressure into its range,
/// and the resident-work score never reads the pressure, so the worker
/// holding a tenth of its peer's tokens takes every request.
#[test]
fn only_a_nan_pressure_under_the_expected_wait_changes_its_answer() {
    let table = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .map(|usage| (picks_of_cell(usage, false), picks_of_cell(usage, true)));
    assert_eq!(
        table,
        [
            // No reading: the best-known peer's wait plus its own request.
            ([0, 20], [20, 0]),
            // A full cache.
            ([0, 20], [20, 0]),
            // An empty cache.
            ([20, 0], [20, 0]),
        ],
        "the expected wait, then the resident work; NaN, +inf, -inf"
    );
}

/// A generation rate that is infinite is no live rate. Read as one, it
/// priced its worker's whole queue at zero, and the worker with the
/// deepest queue took every request.
#[test]
fn an_infinite_generation_rate_does_not_empty_its_workers_queue() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
    let mut loads = HashMap::new();
    // The first: four thousand tokens waiting and a rate nobody can
    // use. The second: four hundred waiting at a hundred a second.
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load(4000, 0.1, f64::INFINITY),
    );
    loads.insert("http://b:8000".to_string(), one_rank_load(400, 0.1, 100.0));

    let picks = twenty_picks(&policy, &feed, &workers, &loads);

    assert_eq!(picks, [0, 20], "the shorter queue is taken");
}

/// A usage that is not a number beside an active usage its rank states
/// is no input of the score: the report reads on, its score is a number,
/// and the queue decides in either position.
#[test]
fn a_usage_that_is_not_a_number_beside_a_stated_active_usage_is_scored_by_its_queue() {
    for busy_first in [true, false] {
        let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new().with_tie_break_seed(7));
        // The busy worker: eight requests waiting, a usage nobody can
        // read, an active usage of one tenth. The other: idle.
        let mut busy = one_rank_load_reqs_only(8, f64::NAN, 100.0);
        busy.loads[0].active_token_usage = Some(0.1);
        let idle = one_rank_load(0, 0.1, 100.0);
        let (first, second) = if busy_first {
            (busy, idle)
        } else {
            (idle, busy)
        };
        let mut loads = HashMap::new();
        loads.insert("http://a:8000".to_string(), first);
        loads.insert("http://b:8000".to_string(), second);

        let picks = twenty_picks(&policy, &feed, &workers, &loads);

        // Scored as a worker without a report, the busy one would tie
        // with its idle peer and share the picks.
        let idle_at = usize::from(busy_first);
        assert_eq!(
            picks[idle_at], 20,
            "the busy worker's queue keeps it out, whichever comes first: {picks:?}"
        );
    }
}

/// A report without a reading gives its worker no facts and keeps its
/// sample instant: the dispatches made before it are the engine's by
/// then, and leave the credit as they do for any report.
#[test]
fn a_report_without_a_reading_gives_no_facts_and_keeps_its_sample_instant() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);
    let info = SelectWorkerInfo::default();
    for _ in 0..4 {
        policy.select_worker(&workers, &info);
    }
    let held = policy.resolve_for_test(&workers, &[0, 1]);
    assert!(
        held[0].since_poll_requests > 0,
        "the first worker holds dispatches made since its report"
    );

    // The first worker's next report has a usage nobody can read. Both
    // reports are sampled after the four dispatches.
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load(0, f64::NAN, 100.0),
    );
    feed.publish(&loads);
    let resolved = policy.resolve_for_test(&workers, &[0, 1]);

    assert!(resolved[0].report.is_none() && resolved[0].sampled_at.is_some());
    assert!(resolved[1].report.is_some() && resolved[1].sampled_at.is_some());
    assert_eq!(
        (
            resolved[0].since_poll_tokens,
            resolved[0].since_poll_requests
        ),
        (0, 0),
        "the dispatches made before the sample leave the credit"
    );
}

/// The decision record of a worker whose report has no reading says
/// both: the report is fresh, and the score did not read it. Its peer's
/// record reads fresh and read.
#[tokio::test]
async fn the_decision_record_names_a_fresh_report_without_a_reading() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert(
        "http://a:8000".to_string(),
        one_rank_load(0, f64::NAN, 100.0),
    );
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);

    let rows = cache_trace::scope(true, async {
        let picked = policy.select_worker(&workers, &SelectWorkerInfo::default());
        cache_trace::selection("least_load", "test", &workers, picked);
        cache_trace::captured_selections()
    })
    .await;

    let scores = rows[0]["scores"].as_array().expect("a score a candidate");
    let flags = |row: &serde_json::Value| (row["fresh_load"] == true, row["load_read"] == true);
    assert_eq!(flags(&scores[0]), (true, false), "{}", scores[0]);
    assert_eq!(flags(&scores[1]), (true, true), "{}", scores[1]);
}

#[test]
fn inflight_correction_spreads_within_poll_interval() {
    // Two identical workers, no fresh poll between dispatches: the in-flight
    // token credit must push the second request to the other worker rather
    // than herding both onto the first.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);

    let info = SelectWorkerInfo::default(); // tokens unknown -> mean prefill
    let first = policy.select_worker(&workers, &info).unwrap();
    let second = policy.select_worker(&workers, &info).unwrap();
    assert_ne!(first, second);
}

#[test]
fn a_new_report_releases_the_credit_the_next_decision_reads() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);

    let info = SelectWorkerInfo::default();
    for _ in 0..4 {
        policy.select_worker(&workers, &info);
    }
    let credited: u64 = workers
        .iter()
        .map(|worker| policy.load_state_for_test(worker.url()).1)
        .sum();
    assert_eq!(credited, 4 * 1024);

    // A fresh report, sampled after the dispatches, releases them all.
    feed.publish(&loads);
    for worker in &workers {
        assert_eq!(policy.load_state_for_test(worker.url()), (true, 0, 0));
    }
}

#[test]
fn a_credited_selection_books_the_work_the_caller_gives() {
    // a's report is the lighter: it wins both picks. Uncredited, the
    // 64-token prompt is booked whole; credited, the caller's count is.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert(
        "http://b:8000".to_string(),
        one_rank_load(10_000, 0.1, 100.0),
    );
    feed.publish(&loads);
    let tokens: Vec<u32> = (0..64).collect();
    let info = SelectWorkerInfo {
        tokens: Some(&tokens),
        ..Default::default()
    };

    let picked = policy.select_min_expected_wait(&workers, &[0, 1], &info, "test");
    assert_eq!(picked, Some(0));
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 64, 1));

    let credit = |idx: usize| if idx == 0 { 7 } else { 1_000 };
    let picked =
        policy.select_min_expected_wait_credited(&workers, &[0, 1], &info, "test", Some(&credit));
    assert_eq!(picked, Some(0));
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 71, 2));
    assert_eq!(policy.load_state_for_test("http://b:8000"), (true, 0, 0));
}

#[test]
fn reset_discards_the_in_flight_credit() {
    // pick1 -> a; its credit tips pick2 -> b; after reset the credit is
    // gone and pick3 returns to a. The reports are the feed's, not the
    // policy's to discard.
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(1000, 0.2, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(2000, 0.2, 100.0));
    feed.publish(&loads);

    let info = SelectWorkerInfo::default();
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
    assert_eq!(policy.select_worker(&workers, &info), Some(1));
    policy.reset();
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
    assert_eq!(policy.select_worker(&workers, &info), Some(0));
}

#[test]
fn single_worker_always_selected() {
    let policy = LeastLoadPolicy::new();
    let workers = vec![make_worker("http://a:8000")];
    assert_eq!(
        policy.select_worker(&workers, &SelectWorkerInfo::default()),
        Some(0)
    );
}

#[test]
fn remove_worker_prunes_its_tally() {
    let (policy, feed, workers) = fed_pair(LeastLoadPolicy::new());
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);
    let info = SelectWorkerInfo::default();
    let first = policy.select_worker(&workers, &info).unwrap();
    let second = policy.select_worker(&workers, &info).unwrap();
    assert_ne!(first, second);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));

    // Removing a worker drops only its tally (no unbounded growth on
    // churn); its report is the monitor's to evict.
    policy.remove_worker("http://a:8000");
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
    assert_eq!(policy.load_state_for_test("http://b:8000"), (true, 1024, 1));
}

/// SplitMix64: the replay's fleet state, the same run to run.
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Worker `worker`'s report for round `round` of the replay: queued
/// token-work, running and waiting requests, KV pressure, a live rate
/// that is sometimes missing, a second rank on every third worker, and
/// the instant it was sampled.
fn replay_report(round: u64, worker: u64, sampled_at: Instant) -> WorkerLoadResponse {
    let draw = |salt: u64| mix(round * 1_000 + worker * 10 + salt);
    let mut load = one_rank_load(
        (draw(1) % 8_192) as i32,
        (draw(2) % 95) as f64 / 100.0,
        if draw(3) % 4 == 0 {
            0.0
        } else {
            500.0 + (draw(3) % 3_500) as f64
        },
    );
    load.loads[0].num_running_reqs = (draw(4) % 12) as i32;
    load.loads[0].num_waiting_reqs = (draw(5) % 6) as i32;
    if worker.is_multiple_of(3) {
        let mut rank = load.loads[0].clone();
        rank.dp_rank = 1;
        rank.num_running_reqs = (draw(6) % 12) as i32;
        rank.num_waiting_uncached_tokens = (draw(7) % 8_192) as i32;
        rank.gen_throughput = (draw(8) % 3_000) as f64;
        load.loads.push(rank);
        load.dp_rank_count = 2;
    }
    load.sampled_at = Some(sampled_at);
    load
}

/// An instant every later dispatch is strictly after, so a report
/// sampled then releases exactly the dispatches made before it.
fn instant_before_the_next_dispatch() -> Instant {
    let at = Instant::now();
    while Instant::now() <= at {}
    at
}

/// The pick sequence over a replayed fleet: twelve workers, one of them
/// prefill and one that never reports; reports published with explicit
/// sample instants between rounds of picks; the router's in-flight
/// counts moving with the dispatches and with completions; token counts
/// known and unknown; every third pick over every other worker with a
/// holder's credit, as cache-aware picks; ties drawn from a seeded
/// generator. The sequence was recorded from the scorer that looked each
/// candidate up at every step of a decision; the scorer that resolves a
/// candidate once must pick the same.
#[test]
fn the_replayed_fleet_picks_the_recorded_sequence() {
    const WORKERS: usize = 12;
    const PREFILL: usize = 3;
    const DARK: usize = 11;
    const ROUNDS: u64 = 8;
    const PICKS_PER_ROUND: usize = 12;
    const RECORDED: [usize; 96] = [
        11, 10, 10, 9, 11, 10, 9, 9, 10, 9, 9, 10, 1, 1, 8, 1, 11, 0, 1, 4, 0, 11, 0, 8, 5, 5, 2,
        5, 2, 2, 5, 10, 2, 5, 2, 8, 0, 4, 8, 9, 7, 4, 5, 9, 2, 8, 5, 2, 4, 10, 4, 10, 4, 4, 10, 4,
        10, 2, 10, 4, 7, 1, 2, 7, 1, 2, 1, 5, 8, 7, 1, 2, 7, 7, 10, 7, 7, 4, 7, 3, 10, 3, 7, 4, 0,
        0, 0, 0, 8, 2, 6, 8, 2, 6, 0, 2,
    ];
    let policy = LeastLoadPolicy::with_params(0.15, 1024, 2_000.0).with_tie_break_seed(11);
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = (0..WORKERS)
        .map(|i| {
            let role = if i == PREFILL {
                WorkerType::Prefill
            } else {
                WorkerType::Regular
            };
            Arc::new(
                BasicWorkerBuilder::new(format!("http://w{i:02}:8000"))
                    .worker_type(role)
                    .health_config(no_health_check())
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let prompt: Vec<u32> = (0..4_096).collect();
    let every_other: Vec<usize> = (0..WORKERS).step_by(2).collect();
    let held = |idx: usize| 256 + (idx as u64 * 97) % 2_048;
    let mut picks = Vec::with_capacity(RECORDED.len());
    for round in 0..ROUNDS {
        let sampled_at = instant_before_the_next_dispatch();
        let reports = (0..WORKERS)
            .filter(|&i| i != DARK)
            .map(|i| {
                (
                    workers[i].url().to_string(),
                    replay_report(round, i as u64, sampled_at),
                )
            })
            .collect();
        feed.publish(&reports);
        for pick in 0..PICKS_PER_ROUND {
            let draw = mix(round * 100 + pick as u64);
            let tokens = (!draw.is_multiple_of(3)).then(|| &prompt[..64 + (draw % 4_000) as usize]);
            let info = SelectWorkerInfo {
                tokens,
                ..Default::default()
            };
            let chosen = if pick % 3 == 2 {
                policy.select_min_expected_wait_credited(
                    &workers,
                    &every_other,
                    &info,
                    "replay",
                    Some(&held),
                )
            } else {
                policy.select_worker(&workers, &info)
            }
            .expect("a healthy pool picks");
            workers[chosen].increment_load();
            picks.push(chosen);
            if pick % 4 == 3 {
                // A completion: the request dispatched three picks ago ends.
                workers[picks[picks.len() - 4]].decrement_load();
            }
        }
    }
    assert_eq!(
        picks, RECORDED,
        "the replay picked {picks:?}; the recorded sequence is the decision"
    );
}

/// A read under the read guard (a split decision's resolve, the test
/// view) subtracts the dispatches a report reflects without releasing
/// them; a decision under the held guard releases them as it resolves;
/// a split decision releases them for its candidates in its write
/// phase, once it holds the guard. Either decision credits its winner.
#[test]
fn a_decision_releases_what_its_reports_reflect_and_a_read_does_not() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers = vec![make_worker("http://a:8000"), make_worker("http://b:8000")];
    let info = SelectWorkerInfo::default();
    let mut loads = HashMap::new();
    loads.insert("http://a:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    loads.insert("http://b:8000".to_string(), one_rank_load(0, 0.1, 100.0));
    feed.publish(&loads);
    for _ in 0..3 {
        policy.select_min_expected_wait(&workers, &[0], &info, "test");
    }
    assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 3);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 3072, 3));

    // A report sampled after the three: the credit reads released, the
    // tally still holds them.
    feed.publish(&loads);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 0, 0));
    assert_eq!(
        policy.held_dispatches_for_test("http://a:8000"),
        3,
        "a read releases nothing"
    );
    // A decision whose candidates do not include a leaves its tally.
    assert_eq!(
        policy.select_min_expected_wait(&workers, &[1], &info, "test"),
        Some(1)
    );
    assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 3);
    assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
    // A decision over both releases a's three (a reads idle, b holds
    // its credit) and records the dispatch on a.
    assert_eq!(
        policy.select_min_expected_wait(&workers, &[0, 1], &info, "test"),
        Some(0)
    );
    assert_eq!(policy.held_dispatches_for_test("http://a:8000"), 1);
    assert_eq!(policy.held_dispatches_for_test("http://b:8000"), 1);
    assert_eq!(policy.load_state_for_test("http://a:8000"), (true, 1024, 1));
}

/// Decisions on several threads at once each land their credit: the
/// tally counts every dispatch, whichever worker each decision picked.
#[test]
fn decisions_on_several_threads_all_land_their_credit() {
    // Four workers hold one guard across the decision, sixteen split it.
    threads_land_their_credit(4);
    threads_land_their_credit(16);
}

fn threads_land_their_credit(fleet: usize) {
    let policy = Arc::new(LeastLoadPolicy::new());
    let feed = TestFeed::attached_to(|rx| policy.as_ref().set_load_receiver(rx));
    let workers: Arc<Vec<Arc<dyn Worker>>> = Arc::new(
        (0..fleet)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect(),
    );
    let mut loads = HashMap::new();
    for worker in workers.iter() {
        loads.insert(worker.url().to_string(), one_rank_load(0, 0.1, 100.0));
    }
    feed.publish(&loads);
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let (policy, workers) = (policy.clone(), workers.clone());
            std::thread::spawn(move || {
                let info = SelectWorkerInfo::default();
                for _ in 0..250 {
                    policy
                        .select_worker(&workers, &info)
                        .expect("a healthy pool picks");
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().expect("a decision thread panicked");
    }
    let requests: u64 = workers
        .iter()
        .map(|worker| policy.load_state_for_test(worker.url()).2)
        .sum();
    assert_eq!(requests, 8 * 250);
}

/// The two guard shapes meet at [`HELD_GUARD_CANDIDATES`]: seven
/// candidates hold one write guard, eight split the read, the scoring and
/// the write. On the same inputs both pick the same worker, twice, and
/// leave the same tally.
#[test]
fn seven_and_eight_candidates_take_the_two_guard_shapes_and_agree() {
    assert_eq!(HELD_GUARD_CANDIDATES, 7);
    let decide_twice = |candidates: usize| {
        let policy = LeastLoadPolicy::new();
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let workers: Vec<Arc<dyn Worker>> = (0..9)
            .map(|i| make_worker(&format!("http://w{i}:8000")))
            .collect();
        let mut loads = HashMap::new();
        for (i, worker) in workers.iter().enumerate() {
            // Worker 5 is idle, every other one queues work.
            let waiting = if i == 5 { 0 } else { 4096 };
            loads.insert(worker.url().to_string(), one_rank_load(waiting, 0.1, 100.0));
        }
        feed.publish(&loads);
        let info = SelectWorkerInfo::default();
        let indices: Vec<usize> = (0..candidates).collect();
        let first = policy.select_min_expected_wait(&workers, &indices, &info, "test");
        let second = policy.select_min_expected_wait(&workers, &indices, &info, "test");
        let tally: Vec<(u64, u64, usize)> = workers
            .iter()
            .map(|worker| {
                let (_, tokens, requests) = policy.load_state_for_test(worker.url());
                (
                    tokens,
                    requests,
                    policy.held_dispatches_for_test(worker.url()),
                )
            })
            .collect();
        (first, second, tally)
    };
    let seven = decide_twice(7);
    let eight = decide_twice(8);
    assert_eq!(seven.0, Some(5));
    assert_eq!(eight.0, Some(5));
    assert_eq!(
        seven.1, eight.1,
        "the second pick, after one credit, agrees"
    );
    assert_eq!(seven.2, eight.2, "the tallies agree");
}
