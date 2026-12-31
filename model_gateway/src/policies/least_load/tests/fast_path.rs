use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Barrier,
    },
    thread,
    time::Duration,
};

use super::*;

fn prefill_report(running: i32, estimate: Option<(f64, f64)>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: running,
            token_usage: 0.2,
            gen_throughput: 100.0,
            prefill_throughput: Some(8_000.0),
            estimated_running_prefill_tokens: estimate.map(|(w, _)| w),
            estimated_prefill_token_rate: estimate.map(|(_, r)| r),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn resident_report(running: i32, resident: Option<i64>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            num_running_reqs: running,
            token_usage: 0.2,
            gen_throughput: 100.0,
            num_resident_tokens: resident,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn uncached_expected_wait_pick(
    policy: &LeastLoadPolicy,
    workers: &[Arc<dyn Worker>],
    candidates: &[Candidate],
    seed: u64,
) -> (Option<usize>, Vec<f64>) {
    let inputs = policy.score_inputs(workers, candidates);
    let scores: Vec<f64> = candidates
        .iter()
        .map(|c| policy.score(&workers[c.idx], c, &inputs))
        .collect();
    let Some((&first_score, rest)) = scores.split_first() else {
        return (None, scores);
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let mut best_idx = candidates[0].idx;
    let mut best_score = first_score;
    let mut tied = 1u32;
    for (candidate, &s) in candidates[1..].iter().zip(rest) {
        if s < best_score - TIE_EPSILON_SECS {
            best_idx = candidate.idx;
            best_score = s;
            tied = 1;
        } else if (s - best_score).abs() <= TIE_EPSILON_SECS {
            tied += 1;
            best_score = best_score.min(s);
            if rng.random_range(0..tied) == 0 {
                best_idx = candidate.idx;
            }
        }
    }
    (Some(best_idx), scores)
}

#[test]
fn empty_candidates_returns_none_without_acquiring_tally_write_lock() {
    let policy = Arc::new(LeastLoadPolicy::new());
    let workers = vec![make_worker("http://a:8000"), make_worker("http://b:8000")];
    let held_read = policy.tally.read().expect("tally read guard");
    let (done_tx, done_rx) = mpsc::channel();
    let policy_bg = Arc::clone(&policy);
    let worker_thread = thread::spawn(move || {
        let info = SelectWorkerInfo::default();
        let outcome = policy_bg.select_min_expected_wait(&workers, &[], &info, "test");
        let _ = done_tx.send(outcome);
    });
    let received = done_rx.recv_timeout(Duration::from_secs(5));
    drop(held_read);
    if let Err(payload) = worker_thread.join() {
        std::panic::resume_unwind(payload);
    }
    match received {
        Ok(picked) => assert_eq!(picked, None),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("empty candidate list blocked on tally write guard");
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("selection thread exited without returning a result");
        }
    }
}

#[test]
fn newer_snapshot_tracks_unchanged_replaced_and_detached_feeds() {
    let policy = LeastLoadPolicy::new();
    assert!(policy.newer_snapshot(None).is_none());

    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let mut loads = HashMap::new();
    loads.insert(
        "http://snap-0:8000".to_string(),
        one_rank_load(0, 0.1, 100.0),
    );
    feed.publish(&loads);

    let first = policy.snapshot().expect("initial snapshot");
    assert!(policy.newer_snapshot(None).is_some());
    assert!(policy.newer_snapshot(Some(&first)).is_none());

    loads.insert(
        "http://snap-0:8000".to_string(),
        one_rank_load(4_096, 0.2, 100.0),
    );
    feed.publish(&loads);
    let second = policy
        .newer_snapshot(Some(&first))
        .expect("published snapshot must be detected")
        .expect("feed still attached");
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(policy.newer_snapshot(Some(&second)).is_none());

    policy.set_load_receiver(None);
    assert!(matches!(policy.newer_snapshot(Some(&second)), Some(None)));
    assert!(policy.newer_snapshot(None).is_none());
}

#[test]
fn snapshot_published_before_tally_lock_refreshes_reports_before_reading_credit() {
    for pool_size in [2usize, 8] {
        let policy = Arc::new(LeastLoadPolicy::new().with_tie_break_seed(17));
        let feed = Arc::new(TestFeed::attached_to(|rx| {
            policy.as_ref().set_load_receiver(rx);
        }));
        let workers: Arc<Vec<Arc<dyn Worker>>> = Arc::new(
            (0..pool_size)
                .map(|i| make_worker(&format!("http://reval-{pool_size}-{i}:8000")))
                .collect(),
        );
        let indices: Vec<usize> = (0..pool_size).collect();
        let info = SelectWorkerInfo::default();

        let make_loads = |w0_waiting: i32| -> HashMap<String, WorkerLoadResponse> {
            workers
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    let waiting = match i {
                        0 => w0_waiting,
                        1 => 2_000,
                        _ => 100_000,
                    };
                    (w.url().to_string(), one_rank_load(waiting, 0.1, 100.0))
                })
                .collect()
        };

        // Initial snapshot: w0 is idle (0 waiting), w1 has 2_000 waiting tokens.
        feed.publish(&make_loads(0));
        let large_credit = |_: usize| 20_000u64;
        assert_eq!(
            policy.select_min_expected_wait_credited(
                &workers,
                &indices,
                &info,
                "test",
                Some(&large_credit),
            ),
            Some(0)
        );
        assert_eq!(policy.load_state_for_test(workers[0].url()).1, 20_000);

        // Publish a newer snapshot carrying w0's 20_000 tokens and retire its tally credit on a
        // helper thread before tally acquisition; stale pre-lock resolution would wrongly pick w0.
        let hook_ran = Arc::new(AtomicBool::new(false));
        let (p_bg, f_bg, ws_bg, ran_bg) = (
            Arc::clone(&policy),
            Arc::clone(&feed),
            Arc::clone(&workers),
            Arc::clone(&hook_ran),
        );
        let newer_loads = make_loads(20_000);
        BEFORE_TALLY_LOCK_HOOK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let (tx, rx) = mpsc::channel();
                let helper = thread::spawn(move || {
                    f_bg.publish(&newer_loads);
                    let helper_pick = p_bg.select_min_expected_wait(
                        &ws_bg,
                        &[0, 1],
                        &SelectWorkerInfo::default(),
                        "test",
                    );
                    ran_bg.store(true, Ordering::Release);
                    let _ = tx.send(helper_pick);
                });
                let helper_res = rx.recv_timeout(Duration::from_secs(5));
                if let Err(payload) = helper.join() {
                    std::panic::resume_unwind(payload);
                }
                assert_eq!(
                    helper_res.expect("helper decision must complete within timeout"),
                    Some(1)
                );
            }));
        });

        let picked = policy.select_min_expected_wait(&workers, &indices, &info, "test");
        assert!(
            hook_ran.load(Ordering::Acquire),
            "interleaving hook must have executed before tally acquisition"
        );
        assert_eq!(
            picked,
            Some(1),
            "pool_size={pool_size}: stale pre-lock report must refresh instead of dropping w0's 20_000-token work"
        );
    }
}

#[test]
fn small_and_large_pools_keep_guard_boundary_and_release_stale_dispatches() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|i| make_worker(&format!("http://guard-{i}:8000")))
        .collect();
    let mut loads = HashMap::new();
    for (i, w) in workers.iter().enumerate() {
        let waiting = if i == 0 { 0 } else { 4_096 };
        loads.insert(w.url().to_string(), one_rank_load(waiting, 0.1, 100.0));
    }
    feed.publish(&loads);
    let info = SelectWorkerInfo::default();

    let seven: Vec<usize> = (0..HELD_GUARD_CANDIDATES).collect();
    let write_held_at_seven = Cell::new(false);
    let check_seven = |_: usize| {
        write_held_at_seven.set(policy.tally.try_read().is_err());
        1_024
    };
    assert_eq!(
        policy.select_min_expected_wait_credited(
            &workers,
            &seven,
            &info,
            "test",
            Some(&check_seven)
        ),
        Some(0)
    );
    assert!(
        write_held_at_seven.get(),
        "<= HELD_GUARD_CANDIDATES must keep the tally write guard across selection"
    );

    for _ in 0..2 {
        assert_eq!(
            policy.select_min_expected_wait(&workers, &[0], &info, "test"),
            Some(0)
        );
    }
    assert_eq!(policy.held_dispatches_for_test("http://guard-0:8000"), 3);

    feed.publish(&loads);
    let eight: Vec<usize> = (0..=HELD_GUARD_CANDIDATES).collect();
    let unlocked_at_eight = Cell::new(false);
    let check_eight = |_: usize| {
        unlocked_at_eight.set(policy.tally.try_write().is_ok());
        1_024
    };
    assert_eq!(
        policy.select_min_expected_wait_credited(
            &workers,
            &eight,
            &info,
            "test",
            Some(&check_eight)
        ),
        Some(0)
    );
    assert!(
        unlocked_at_eight.get(),
        "> HELD_GUARD_CANDIDATES must release the tally read guard before scoring"
    );
    assert_eq!(
        policy.held_dispatches_for_test("http://guard-0:8000"),
        1,
        "split path must release stale dispatches during its write phase"
    );
}

#[test]
fn hoisted_clock_ages_prefill_candidates_with_one_instant_and_skips_when_unused() {
    let policy = LeastLoadPolicy::new();
    let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
    let prefill_plain: Vec<_> = (0..4)
        .map(|i| worker_of(&format!("http://pf-plain-{i}:8000"), WorkerType::Prefill))
        .collect();
    let regular: Vec<_> = (0..4)
        .map(|i| worker_of(&format!("http://reg-{i}:8000"), WorkerType::Regular))
        .collect();
    let prefill_est: Vec<_> = (0..4)
        .map(|i| worker_of(&format!("http://pf-est-{i}:8000"), WorkerType::Prefill))
        .collect();

    let mut loads = HashMap::new();
    for w in &prefill_plain {
        loads.insert(w.url().to_string(), prefill_report(2, None));
    }
    for w in &regular {
        loads.insert(
            w.url().to_string(),
            prefill_report(2, Some((10_000.0, 4_000.0))),
        );
    }
    for w in &prefill_est {
        loads.insert(
            w.url().to_string(),
            prefill_report(2, Some((10_000.0, 4_000.0))),
        );
    }
    feed.publish(&loads);

    let snapshot = policy.snapshot();
    let snapshot = snapshot.as_deref();

    let mut unused_now = None;
    for (idx, w) in prefill_plain.iter().enumerate() {
        let c = policy.resolve_report(idx, w, snapshot, true, &mut unused_now);
        assert!(c.report.is_some());
    }
    for (idx, w) in regular.iter().enumerate() {
        let c = policy.resolve_report(idx, w, snapshot, true, &mut unused_now);
        assert!(c.report.is_some());
    }
    assert!(
        unused_now.is_none(),
        "non-estimate and non-prefill candidates must not read the clock"
    );

    let mut shared_now = None;
    let mut first_now = None;
    let mut estimates = Vec::new();
    for (idx, w) in prefill_est.iter().enumerate() {
        let c = policy.resolve_report(idx, w, snapshot, true, &mut shared_now);
        let captured = shared_now.expect("first estimate populates hoisted Instant");
        if let Some(prev) = first_now {
            assert_eq!(
                captured, prev,
                "all candidates must reuse the hoisted Instant"
            );
        } else {
            first_now = Some(captured);
        }
        estimates.push(c.report.expect("prefill facts").running_estimated_tokens);
    }
    assert!(estimates
        .windows(2)
        .all(|w| w[0].to_bits() == w[1].to_bits()));
}

#[test]
fn expected_wait_caches_reporting_scores_only_on_mixed_pools_with_exact_parity() {
    for pool_size in [4usize, 7, 8, 12] {
        let workers: Vec<Arc<dyn Worker>> = (0..pool_size)
            .map(|i| make_worker(&format!("http://ew-{pool_size}-{i}:8000")))
            .collect();
        let indices: Vec<usize> = (0..pool_size).collect();
        let info = SelectWorkerInfo::default();

        // All-reporting pool: score_inputs_caching skips baseline loop and leaves scores empty.
        let all_policy = LeastLoadPolicy::new();
        let all_feed = TestFeed::attached_to(|rx| all_policy.set_load_receiver(rx));
        let all_loads: HashMap<String, WorkerLoadResponse> = workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                (
                    w.url().to_string(),
                    one_rank_load((i as i32 + 1) * 512, 0.2, 100.0),
                )
            })
            .collect();
        all_feed.publish(&all_loads);
        let all_resolved = all_policy.resolve_for_test(&workers, &indices);
        let mut all_scores = Vec::new();
        let all_inputs = all_policy.score_inputs_caching(&workers, &all_resolved, &mut all_scores);
        assert_eq!(all_inputs.peer_baseline, 0.0);
        assert!(all_scores.is_empty());

        // Mixed pool (reporting + non-reporting + ties): cached scores match uncached scores exactly.
        let seed = 42 + pool_size as u64;
        let policy = LeastLoadPolicy::new().with_tie_break_seed(seed);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let mut mixed_loads = HashMap::new();
        for (i, w) in workers.iter().enumerate() {
            if i % 3 == 0 {
                // Leave every third worker unreported, giving distinct in-flight loads.
                for _ in 0..(i % 2) {
                    w.increment_load();
                }
            } else {
                let waiting = if i <= 2 { 1_024 } else { (i as i32) * 1_024 };
                mixed_loads.insert(w.url().to_string(), one_rank_load(waiting, 0.15, 100.0));
            }
        }
        feed.publish(&mixed_loads);

        let resolved = policy.resolve_for_test(&workers, &indices);
        let (expected_pick, expected_scores) =
            uncached_expected_wait_pick(&policy, &workers, &resolved, seed);
        let mut scores = Vec::new();
        let inputs = policy.score_inputs_caching(&workers, &resolved, &mut scores);
        assert_eq!(scores.len(), resolved.len());
        let mut min_reporting = f64::INFINITY;
        for ((candidate, &cached), &expected) in resolved.iter().zip(&scores).zip(&expected_scores)
        {
            if candidate.report.is_some() {
                assert_eq!(cached, expected);
                min_reporting = min_reporting.min(expected);
            } else {
                assert!(cached.is_nan());
            }
        }
        assert_eq!(inputs.peer_baseline, min_reporting);

        let actual_pick = policy.select_min_expected_wait(&workers, &indices, &info, "test");
        assert_eq!(actual_pick, expected_pick);

        // An unreported worker with 0 in-flight ties peer_baseline and must be selectable.
        let mut unreported_won = false;
        for tie_seed in 0..16u64 {
            let tie_policy = LeastLoadPolicy::new().with_tie_break_seed(tie_seed);
            let tie_feed = TestFeed::attached_to(|rx| tie_policy.set_load_receiver(rx));
            let pair = vec![
                make_worker("http://rep:8000"),
                make_worker("http://unrep:8000"),
            ];
            let mut one = HashMap::new();
            one.insert(
                "http://rep:8000".to_string(),
                one_rank_load(1_024, 0.2, 100.0),
            );
            tie_feed.publish(&one);
            if tie_policy.select_min_expected_wait(&pair, &[0, 1], &info, "test") == Some(1) {
                unreported_won = true;
                break;
            }
        }
        assert!(
            unreported_won,
            "unreported worker tying peer_baseline must win some ties"
        );

        // Dark fleet (no reports): peer_baseline stays 0.0, scores stay empty, picks min load.
        let dark_policy = LeastLoadPolicy::new().with_tie_break_seed(7);
        let dark_resolved = dark_policy.resolve_for_test(&workers, &indices);
        let mut dark_scores = Vec::new();
        let dark_inputs =
            dark_policy.score_inputs_caching(&workers, &dark_resolved, &mut dark_scores);
        assert!(!dark_inputs.fleet_has_loads);
        assert_eq!(dark_inputs.peer_baseline, 0.0);
        assert!(dark_scores.is_empty());
    }
}

#[test]
fn resident_work_caches_reporting_scores_and_matches_uncached_parity() {
    for pool_size in [4usize, 10] {
        let workers: Vec<Arc<dyn Worker>> = (0..pool_size)
            .map(|i| make_worker(&format!("http://res-{pool_size}-{i}:8000")))
            .collect();
        let indices: Vec<usize> = (0..pool_size).collect();
        let info = SelectWorkerInfo::default();

        // Mixed resident-reporting and missing-resident pool.
        let policy = LeastLoadPolicy::new().with_tie_break_seed(99 + pool_size as u64);
        let feed = TestFeed::attached_to(|rx| policy.set_load_receiver(rx));
        let mut loads = HashMap::new();
        for (i, w) in workers.iter().enumerate() {
            if i == 0 {
                // Missing report entirely; higher in-flight load so peer_baseline + load loses.
                w.increment_load();
                w.increment_load();
            } else if i == 1 {
                // Report without resident_tokens; 0 in-flight so ties peer_baseline.
                loads.insert(w.url().to_string(), resident_report(1, None));
            } else {
                let res = ((i as i64) + 1) * 2_000;
                loads.insert(w.url().to_string(), resident_report(2, Some(res)));
            }
        }
        feed.publish(&loads);

        let resolved = policy.resolve_for_test(&workers, &indices);
        let mut scores = Vec::new();
        let inputs = policy.resident_inputs(&workers, &resolved, 512, &mut scores);
        assert!(inputs.fleet_has_resident);
        assert_eq!(scores.len(), resolved.len());
        let mut min_reported = f64::INFINITY;
        for (candidate, &cached) in resolved.iter().zip(&scores) {
            let expected = policy.resident_score(&workers[candidate.idx], candidate, &inputs);
            let has_resident = candidate
                .report
                .is_some_and(|report| report.resident_tokens.is_some());
            if has_resident {
                assert_eq!(cached, expected);
                min_reported = min_reported.min(expected);
            } else {
                assert!(cached.is_nan());
            }
        }
        assert_eq!(inputs.peer_baseline, min_reported);

        // Worker 1 (unreported resident, 0 in-flight) ties worker 2 (min reported resident = 6000 + 1024).
        let picked = policy
            .select_min_resident_work(&workers, &indices, &info, "test", 512)
            .expect("resident pick");
        assert!(picked == 1 || picked == 2, "unexpected pick {picked}");

        // Dark resident fleet (no worker reports resident_tokens): fleet_has_resident is false.
        let dark = LeastLoadPolicy::new();
        let dark_resolved = dark.resolve_for_test(&workers, &indices);
        let mut dark_scores = Vec::new();
        let dark_inputs = dark.resident_inputs(&workers, &dark_resolved, 512, &mut dark_scores);
        assert!(!dark_inputs.fleet_has_resident);
        assert_eq!(dark_inputs.peer_baseline, 0.0);
        assert!(dark_scores.iter().all(|s| s.is_nan()));
    }
}

#[test]
fn concurrent_burst_select_worker_spreads_credit_across_small_and_large_pools() {
    for pool_size in [4usize, 16] {
        let policy = Arc::new(LeastLoadPolicy::new());
        let feed = TestFeed::attached_to(|rx| policy.as_ref().set_load_receiver(rx));
        let workers: Arc<Vec<Arc<dyn Worker>>> = Arc::new(
            (0..pool_size)
                .map(|i| {
                    worker_of(
                        &format!("http://burst-{pool_size}-{i}:8000"),
                        WorkerType::Prefill,
                    )
                })
                .collect(),
        );
        let mut loads = HashMap::new();
        for (i, w) in workers.iter().enumerate() {
            if i % 4 != 0 {
                loads.insert(
                    w.url().to_string(),
                    prefill_report(2, Some((4_000.0, 2_000.0))),
                );
            }
        }
        feed.publish(&loads);

        let threads = 8usize;
        let per_thread = 250usize;
        let barrier = Arc::new(Barrier::new(threads));
        let (tx, rx) = mpsc::channel();
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (p, ws, b, tx) = (
                    Arc::clone(&policy),
                    Arc::clone(&workers),
                    Arc::clone(&barrier),
                    tx.clone(),
                );
                thread::spawn(move || {
                    b.wait();
                    let info = SelectWorkerInfo::default();
                    let mut local_picks = vec![0u64; ws.len()];
                    for _ in 0..per_thread {
                        let pick = p.select_worker(&ws, &info).expect("healthy pool picks");
                        assert!(pick < ws.len());
                        local_picks[pick] += 1;
                    }
                    let _ = tx.send(local_picks);
                })
            })
            .collect();
        drop(tx);

        let mut expected_picks = vec![0u64; pool_size];
        for _ in 0..threads {
            match rx.recv_timeout(Duration::from_secs(5)) {
                Ok(local_picks) => {
                    for (total, count) in expected_picks.iter_mut().zip(local_picks) {
                        *total += count;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    panic!("concurrent least-load decisions timed out for pool_size={pool_size}");
                }
            }
        }
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }

        let total_expected: u64 = expected_picks.iter().sum();
        assert_eq!(total_expected, (threads * per_thread) as u64);
        for (i, w) in workers.iter().enumerate() {
            assert_eq!(
                policy.load_state_for_test(w.url()).2,
                expected_picks[i],
                "pool_size={pool_size} worker={i} tally count must match its exact picks"
            );
        }
    }
}
