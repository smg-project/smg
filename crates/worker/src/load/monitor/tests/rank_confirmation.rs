use super::*;

/// Cold-boot `dp_rank_count = Some(0)` placeholders and partial DP=2 pushes
/// stay unverified until every rank attests the same non-zero width.
#[tokio::test]
async fn pushed_rank_width_verifies_fail_closed_across_cold_boot_and_dp2() {
    let (monitor, worker) = rank_monitor("grpc://dp2-push:9000");
    let t0 = Instant::now();

    // Cold-boot placeholder (`0`) stays unverified.
    monitor.apply_pushed_load(&worker, 0, &pushed(0).dp_rank_count(0), t0);
    monitor.flush_pushed();
    let r = published_report(&monitor, worker.url());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // First rank of DP=2 arrives: width is 2, still incomplete and unverified.
    let t1 = t0 + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &pushed(1).dp_rank_count(2), t1);
    monitor.flush_pushed();
    let r = published_report(&monitor, worker.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(!r.lists_every_rank());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Second rank arrives with matching width 2 -> verified.
    monitor.apply_pushed_load(&worker, 1, &pushed(2).dp_rank_count(2), t1);
    monitor.flush_pushed();
    let r = published_report(&monitor, worker.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(!r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), Some(2));

    // A later cold-boot placeholder on rank 0 flips back to unverified.
    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &pushed(0).dp_rank_count(0), t2);
    monitor.flush_pushed();
    let r = published_report(&monitor, worker.url());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);
}

/// A zero-capacity 1/1 poll must not shrink a profiled 1/2 width or stamp
/// `pushed_sample_at` onto poll-laid rows so they could supersede a poll anchor.
#[tokio::test]
async fn zero_capacity_poll_cannot_shrink_established_width_or_supersede_polled_anchor() {
    let (monitor, worker) = rank_monitor("grpc://dp2-zero-cap:9000");
    let t0 = Instant::now();

    // Pre-push: profiled partial 1/2 poll establishes width 2.
    polled_at(&monitor, &worker, t0, poll_response(&[(0, 1000)], 2, false));
    // Zero-capacity 1/1 poll cannot shrink width 2 and must be marked unverified.
    let t1 = t0 + Duration::from_secs(1);
    polled_at(&monitor, &worker, t1, poll_response(&[(0, 0)], 1, false));
    let r = published_report(&monitor, worker.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Post-push: establish verified DP=2, then deliver a zero-capacity 1/1 poll
    // whose poll-laid row replaces rank 0 while rank 1 is omitted (not leaving).
    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(
        &worker,
        0,
        &pushed(1).total_tokens(1000).dp_rank_count(2),
        t2,
    );
    monitor.apply_pushed_load(
        &worker,
        1,
        &pushed(1).total_tokens(1000).dp_rank_count(2),
        t2,
    );
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, worker.url()).verified_dp_rank_count(),
        Some(2)
    );

    let t3 = t2 + Duration::from_secs(1);
    polled_at(&monitor, &worker, t3, poll_response(&[(0, 0)], 1, false));
    let r = published_report(&monitor, worker.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);
    let file = monitor.pushed_reports.lock();
    let pushed_file = file.get(worker.url()).expect("pushed file");
    assert_eq!(
        pushed_file.samples[0].pushed_sample_at, None,
        "poll-laid row must not carry pushed_sample_at"
    );
    assert!(pushed_file.report.dp_rank_count_unverified);
}

/// Membership contradictions (`retained + extra > attested`) and pre-push
/// zero-rank retractions enforce a monotonic invalidation barrier.
#[tokio::test]
async fn attested_poll_membership_contradiction_and_pre_push_retraction_enforce_barrier() {
    let (registry, monitor) = build_monitor();
    let w1 = grpc_worker("grpc://dp2-contradict:9000", None);
    registry.register(Arc::clone(&w1)).unwrap();
    let t0 = Instant::now();

    monitor.apply_pushed_load(&w1, 0, &pushed(1).dp_rank_count(2), t0);
    monitor.apply_pushed_load(&w1, 1, &pushed(1).dp_rank_count(2), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w1.url()).verified_dp_rank_count(),
        Some(2)
    );

    // Zero-capacity attested width-2 poll naming rank 2 contradicts retained [0, 1].
    let t1 = t0 + Duration::from_secs(1);
    polled_at(&monitor, &w1, t1, poll_response(&[(2, 0)], 2, false));
    let r = published_report(&monitor, w1.url());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Only refreshing rank 0 after the barrier leaves rank 1 invalidated.
    let t2 = t1 + Duration::from_secs(1);
    monitor.apply_pushed_load(&w1, 0, &pushed(2).dp_rank_count(2), t2);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w1.url()).verified_dp_rank_count(),
        None
    );

    // Once rank 1 also refreshes past the barrier, width 2 verifies again.
    monitor.apply_pushed_load(&w1, 1, &pushed(2).dp_rank_count(2), t2);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w1.url()).verified_dp_rank_count(),
        Some(2)
    );

    // Pre-push zero-rank retraction sets a barrier that rejects older stale pushes
    // (preserving any stated positive width floor so `lists_every_rank` stays false)
    // and also rejects late pre-retraction polls.
    let w2 = grpc_worker("grpc://retract-pre-push:9000", None);
    registry.register(Arc::clone(&w2)).unwrap();
    let t_retract = Instant::now();
    polled_at(&monitor, &w2, t_retract, poll_response(&[], 0, false));

    // Late pre-retraction poll cannot certify stale width after the barrier.
    polled_between(
        &monitor,
        &w2,
        (
            t_retract - Duration::from_secs(1),
            t_retract + Duration::from_secs(1),
        ),
        poll_response(&[(0, 1000)], 1, false),
    );
    let r = published_report(&monitor, w2.url());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Delayed push whose sampled_at predates the retraction cannot verify, and
    // keeps its stated positive width floor (`2`) so `lists_every_rank()` is false.
    let stale = PushedRecord {
        age: Duration::from_secs(5),
        dp_rank_count: Some(2),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w2, 0, &stale, t_retract + Duration::from_millis(10));
    monitor.flush_pushed();
    let r = published_report(&monitor, w2.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(!r.lists_every_rank());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Fresh post-retraction push verifies cleanly (scale-down to 1 not poisoned).
    monitor.apply_pushed_load(
        &w2,
        0,
        &pushed(1).dp_rank_count(1),
        t_retract + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w2.url()).verified_dp_rank_count(),
        Some(1)
    );
}

/// Pinned workers normalize multi-rank pushes to width 1, fresh post-poll
/// pushes supersede obsolete poll widths past the margin, and legacy `None`
/// pushes verify only when corroborated by a poll or static `dp_size`.
#[tokio::test]
async fn pinned_worker_normalizes_width_and_fresh_pushes_supersede_obsolete_poll() {
    let (registry, monitor) = build_monitor();

    // Pinned virtual worker normalizes multi-rank push (`Some(2)`) to width 1.
    let pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://pinned:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .models(vec![ModelCard::new("llama-3")])
            .dp_config(0, 2)
            .health_config(crate::test_support::no_health_check())
            .build(),
    );
    pinned.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&pinned)).unwrap();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&pinned, 0, &pushed(1).dp_rank_count(2), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, pinned.url()).verified_dp_rank_count(),
        Some(1)
    );
    polled_at(
        &monitor,
        &pinned,
        t0 + Duration::from_secs(1),
        poll_response(&[(0, 1000)], 1, false),
    );
    assert_eq!(
        published_report(&monitor, pinned.url()).verified_dp_rank_count(),
        Some(1)
    );

    // Fresh post-poll pushes from every rank past `PUSHED_ONE_WAY_MARGIN`
    // cleanly supersede an obsolete verified poll width (scale-up 2 -> 3).
    let scaler = grpc_worker("grpc://scaler:9000", None);
    registry.register(Arc::clone(&scaler)).unwrap();
    let t_poll = Instant::now();
    polled_at(
        &monitor,
        &scaler,
        t_poll,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    // Pushes sampled within margin of the poll cannot supersede yet.
    for rank in 0..3 {
        monitor.apply_pushed_load(&scaler, rank, &pushed(1).dp_rank_count(3), t_poll);
    }
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, scaler.url()).verified_dp_rank_count(),
        None
    );
    // Pushes sampled strictly past `received + PUSHED_ONE_WAY_MARGIN` supersede.
    let t_fresh = Instant::now() + PUSHED_ONE_WAY_MARGIN * 3;
    for rank in 0..3 {
        monitor.apply_pushed_load(&scaler, rank, &pushed(2).dp_rank_count(3), t_fresh);
    }
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, scaler.url()).verified_dp_rank_count(),
        Some(3)
    );

    // Legacy `dp_rank_count = None` on undeclared worker stays unverified until
    // corroborated by a verified poll; declared `dp_size = 2` verifies directly.
    let legacy = grpc_worker("grpc://legacy-undeclared:9000", None);
    registry.register(Arc::clone(&legacy)).unwrap();
    monitor.apply_pushed_load(&legacy, 0, &pushed(1), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, legacy.url()).verified_dp_rank_count(),
        None
    );
    polled_at(
        &monitor,
        &legacy,
        t0 + Duration::from_secs(1),
        poll_response(&[(0, 1000)], 1, false),
    );
    assert_eq!(
        published_report(&monitor, legacy.url()).verified_dp_rank_count(),
        Some(1)
    );

    let declared = grpc_worker("grpc://legacy-declared:9000", Some(2));
    registry.register(Arc::clone(&declared)).unwrap();
    monitor.apply_pushed_load(&declared, 0, &pushed(1), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, declared.url()).verified_dp_rank_count(),
        None
    );
    monitor.apply_pushed_load(&declared, 1, &pushed(1), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, declared.url()).verified_dp_rank_count(),
        Some(2)
    );
}

/// Both an attested contradiction and an untrusted fallback can imply two ranks.
#[tokio::test]
async fn rank_width_fresh_pushes_retire_a_union_floor() {
    for (unverified, push_first) in [(true, true), (false, true), (true, false)] {
        let (monitor, w) = rank_monitor("grpc://union-floor:9000");
        let t = Instant::now();
        let record = if unverified {
            pushed(0).dp_rank_count(0)
        } else {
            pushed(1)
        };
        if push_first {
            monitor.apply_pushed_load(&w, 1, &record, t);
            monitor.flush_pushed();
        }
        let asked = t + Duration::from_secs(1);
        monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0)], 1, unverified), asked);
        for (delay, expected) in [(1, None), (3, Some(1))] {
            monitor.apply_pushed_load(
                &w,
                1,
                &pushed(1).dp_rank_count(1),
                asked + PUSHED_ONE_WAY_MARGIN * delay,
            );
            monitor.flush_pushed();
            assert_eq!(
                published_report(&monitor, w.url()).verified_dp_rank_count(),
                expected,
                "unverified={unverified}, delay={delay}"
            );
        }
    }
}

/// A legacy row cannot borrow another rank's poll, even at the same width.
#[tokio::test]
async fn rank_width_matches_the_polled_members_before_legacy_verification() {
    let (monitor, w) = rank_monitor("grpc://legacy-members:9000");
    let t = Instant::now();
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 1000)], 1, false), t);
    for (delay, record, expected) in [
        (1, pushed(1), None),
        (2, pushed(1).dp_rank_count(1), None),
        (3, pushed(1).dp_rank_count(1), Some(1)),
    ] {
        monitor.apply_pushed_load(&w, 1, &record, t + PUSHED_ONE_WAY_MARGIN * delay);
        monitor.flush_pushed();
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            expected,
            "delay={delay}"
        );
    }
}

/// The first and last polls name the same rank, but the middle poll widened the set.
#[tokio::test]
async fn rank_width_unverified_shrink_retires_the_old_anchor() {
    let (monitor, w) = rank_monitor("grpc://legacy-anchor:9000");
    let t = Instant::now();
    let at = |i| t + Duration::from_secs(i);
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 1000)], 1, false), t);
    monitor.apply_polled_load(w.url(), &poll_response(&[(1, 0)], 2, false), at(1));
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 1000)], 1, true), at(2));
    for (delay, record, expected) in [
        (0, pushed(1).dp_rank_count(1), None),
        (1, pushed(1), None),
        (2, pushed(1).dp_rank_count(1), Some(1)),
    ] {
        monitor.apply_pushed_load(&w, 0, &record, at(2 + delay));
        monitor.flush_pushed();
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            expected
        );
    }
}

/// Even an empty attestation can contradict a retained set.
#[tokio::test]
async fn rank_width_fresh_pushes_retire_an_empty_poll_contradiction() {
    let (monitor, w) = rank_monitor("grpc://empty-contradiction:9000");
    let t = Instant::now();
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1).dp_rank_count(4), t);
    }
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    monitor.apply_polled_load(w.url(), &poll_response(&[], 1, false), asked);
    for (delay, count) in [(1, 4), (3, 2)] {
        for rank in [0, 1] {
            monitor.apply_pushed_load(
                &w,
                rank,
                &pushed(1).dp_rank_count(2),
                asked + PUSHED_ONE_WAY_MARGIN * delay,
            );
        }
        monitor.flush_pushed();
        let report = published_report(&monitor, w.url());
        assert_eq!(report.dp_rank_count, count);
        assert_eq!(report.verified_dp_rank_count(), (count == 2).then_some(2));
    }
}

/// Reconfirming membership after a contradiction must fence delayed pushes.
#[tokio::test]
async fn rank_width_reconfirmed_membership_dates_the_new_set() {
    let (monitor, w) = rank_monitor("grpc://reconfirmed-set:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let record = pushed(1).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 0, &record, t);
    monitor.flush_pushed();
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0), (1, 0)], 2, false), at(1));
    monitor.apply_polled_load(w.url(), &poll_response(&[(1, 0)], 1, false), at(2));
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0), (2, 0)], 2, false), at(4));
    for (age, expected) in [(2, None), (0, Some(2))] {
        let delayed = PushedRecord {
            age: Duration::from_secs(age),
            ..pushed(1).dp_rank_count(2)
        };
        monitor.apply_pushed_load(&w, 2, &delayed, at(5));
        monitor.flush_pushed();
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            expected
        );
    }
}

/// A numeric bound inherited from a poll is not a pushed advertisement.
#[tokio::test(start_paused = true)]
async fn rank_width_verified_legacy_rows_do_not_force_fallback() {
    let (monitor, w) = rank_monitor("grpc://legacy-fallback:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    monitor.apply_pushed_load(&w, 0, &pushed(1), t);
    monitor.flush_pushed();
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0)], 1, false), at(1));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(3));
    monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0), (1, 0)], 2, false), at(2));
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(4));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
    assert_eq!(
        monitor.poll_mode_for(&w, at(5), Duration::from_secs(10)),
        PollMode::Suppressed
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_legacy_growth_requests_a_confirming_poll() {
    let (monitor, w) = rank_monitor("grpc://legacy-growth:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll);
    let mut record = pushed(1);
    record.snapshot.max_running_requests = 4;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, at(1));
    }
    monitor.flush_pushed();
    let mode = |s| monitor.poll_mode_for(&w, at(s), Duration::from_secs(10));
    assert_eq!(w.max_running_requests(), Some(16));
    assert_eq!(mode(2), PollMode::Fallback);
    let poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, at(3), poll);
    assert_eq!(w.max_running_requests(), Some(8));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, at(4));
    }
    monitor.flush_pushed();
    assert_eq!(mode(5), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_fallback_accounts_for_poll_only_ranks() {
    for shrink in [false, true] {
        let (monitor, w) = rank_monitor("grpc://poll-only-conflict:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let mut poll = poll_with_slots(&[(0, 1000)], 1, 16);
        polled_at(&monitor, &w, t, poll.clone());
        for width in [1, 2] {
            let asked = at(width);
            let mut update = pushed(1).dp_rank_count(width as u32);
            update.snapshot.max_running_requests = 4;
            monitor.apply_pushed_load(&w, 1, &update, asked + PUSHED_ONE_WAY_MARGIN * 3);
            poll.dp_rank_count = width as i32;
            poll.loads[0].max_running_requests = 4;
            polled_between(
                &monitor,
                &w,
                (asked, asked + PUSHED_ONE_WAY_MARGIN * 4),
                poll.clone(),
            );
        }
        assert_eq!(w.max_running_requests(), Some(16));
        assert_eq!(
            monitor.poll_mode_for(&w, at(3), Duration::from_secs(10)),
            PollMode::Fallback
        );
        if shrink {
            let record = rank_push(1, 4);
            let mut fallback = true;
            for i in 3..=5 {
                if fallback {
                    polled_at(&monitor, &w, at(i), poll_response(&[(1, 0)], 1, false));
                }
                monitor.apply_pushed_load(&w, 1, &record, at(i) + PUSHED_ONE_WAY_MARGIN * 3 / 2);
                monitor.flush_pushed();
                fallback = monitor.poll_mode_for(&w, at(i + 1), Duration::from_secs(10))
                    == PollMode::Fallback;
            }
            assert_eq!(w.max_running_requests(), Some(4));
            assert_eq!(
                published_report(&monitor, w.url()).verified_dp_rank_count(),
                Some(1)
            );
        } else {
            let confirmed = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
            polled_at(&monitor, &w, at(3), confirmed);
            assert_eq!(w.max_running_requests(), Some(8));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_unanimous_growth_can_clear_the_poll_margin() {
    for delay in [PUSHED_ONE_WAY_MARGIN / 2, PUSHED_ONE_WAY_MARGIN * 3 / 2] {
        let (monitor, w) = rank_monitor("grpc://growth-margin:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        polled_at(
            &monitor,
            &w,
            t,
            poll_response(&[(0, 1000), (1, 1000)], 2, false),
        );
        polled_at(&monitor, &w, at(1), poll_response(&[(2, 0)], 2, false));
        let record = rank_push(3, 4);
        let mut recovered = false;
        for i in 1..=3 {
            let received = at(i) + delay;
            for rank in [0, 1, 2] {
                monitor.apply_pushed_load(&w, rank, &record, received);
            }
            monitor.flush_pushed();
            if published_report(&monitor, w.url()).verified_dp_rank_count() == Some(3) {
                recovered = true;
                break;
            }
            assert!(!published_report(&monitor, w.url()).lists_every_rank());
            if monitor.poll_mode_for(&w, at(i + 1), Duration::from_secs(10)) == PollMode::Fallback {
                polled_at(&monitor, &w, at(i + 1), poll_response(&[(2, 0)], 3, false));
            }
        }
        assert!(
            recovered,
            "did not clear freshness margin with delay {delay:?}"
        );
        assert_eq!(w.max_running_requests(), Some(12));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_repeated_sample_cannot_defer_fallback_forever() {
    for stalled in [true, false] {
        let (monitor, w) = rank_monitor("grpc://stuck-sample:9000");
        let t = Instant::now();
        let poll = poll_with_slots(&[(0, 1000)], 1, 16);
        polled_at(&monitor, &w, t, poll);
        let mut record = rank_push(2, 4);
        for i in 0..=1 {
            let received = t + Duration::from_secs(i) + PUSHED_ONE_WAY_MARGIN * 3 / 2;
            record.age = if stalled {
                Duration::from_secs(i)
            } else {
                Duration::from_millis(1000 + 999 * i)
            };
            monitor.apply_pushed_load(&w, 0, &record, received);
            record.age = Duration::ZERO;
            monitor.apply_pushed_load(&w, 1, &record, received);
            monitor.flush_pushed();
            let mode =
                monitor.poll_mode_for(&w, t + Duration::from_secs(i + 1), Duration::from_secs(10));
            assert_eq!(
                mode,
                if i == 0 {
                    PollMode::Suppressed
                } else {
                    PollMode::Fallback
                }
            );
        }
        let confirmed = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
        polled_at(&monitor, &w, t + Duration::from_secs(2), confirmed);
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_superseded_batch_requests_confirmation() {
    let (monitor, w) = rank_monitor("grpc://coalesced-old:9000");
    let t = Instant::now();
    let mut poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll.clone());
    let mut record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_millis(30));
    record.age = Duration::from_millis(10);
    monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_millis(35));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, t + Duration::from_secs(1), Duration::from_secs(10)),
        PollMode::Fallback
    );
    poll.loads[0].max_running_requests = 4;
    polled_at(&monitor, &w, t + Duration::from_secs(1), poll);
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test(start_paused = true)]
async fn rank_width_pending_confirmation_outlives_a_changed_advertisement() {
    let (monitor, w) = rank_monitor("grpc://changed-width:9000");
    let t = Instant::now();
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    polled_at(&monitor, &w, t, poll.clone());
    for i in [1, 2] {
        let mut record = pushed(1).dp_rank_count(i);
        record.snapshot.max_running_requests = 4;
        let now = t + Duration::from_secs(u64::from(i));
        monitor.apply_pushed_load(&w, 0, &record, now - Duration::from_millis(970));
        monitor.flush_pushed();
        assert_eq!(
            monitor.poll_mode_for(&w, now, Duration::from_secs(10)),
            if i == 1 {
                PollMode::Suppressed
            } else {
                PollMode::Fallback
            }
        );
    }
    for row in &mut poll.loads {
        row.max_running_requests = 4;
    }
    polled_at(&monitor, &w, t + Duration::from_secs(3), poll);
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        monitor.poll_mode_for(&w, t + Duration::from_secs(4), Duration::from_secs(10)),
        PollMode::Suppressed
    );
}

/// A different rank can be the oldest each tick even when both fall behind.
#[tokio::test(start_paused = true)]
async fn rank_width_alternating_lagging_ranks_cannot_extend_the_wait() {
    let (monitor, w) = rank_monitor("grpc://alternating-lag:9000");
    let t = Instant::now();
    polled_at(&monitor, &w, t, poll_response(&[(0, 1000)], 1, false));
    let mut record = pushed(1).dp_rank_count(2);
    for i in 0..=1 {
        let tick = t + Duration::from_secs(i);
        for rank in [0, 1] {
            let skew = u64::from(rank == i as i32);
            record.age = Duration::from_millis(1000 + 998 * i + skew);
            monitor.apply_pushed_load(&w, rank, &record, tick + Duration::from_millis(30));
        }
        monitor.flush_pushed();
        let interval = Duration::from_secs(1);
        assert_eq!(
            monitor.poll_mode_for(&w, tick + interval, interval),
            if i == 0 {
                PollMode::Suppressed
            } else {
                PollMode::Fallback
            }
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_advancing_samples_share_the_wait_across_groups() {
    for (lag, jitter, vary_age) in [
        (0, false, false),
        (1, false, false),
        (1, true, false),
        (1, true, true),
    ] {
        let (monitor, w) = rank_monitor("grpc://slow-growth:9000");
        let t = Instant::now();
        let poll = poll_with_slots(&[(0, 1000)], 1, 16);
        polled_at(&monitor, &w, t, poll);
        let mut record = rank_push(2, 4);
        record.age = Duration::from_secs(lag);
        for i in 0..=lag + 1 {
            let at = t + Duration::from_secs(i);
            // A change in receipt spacing is not an increase in engine lag.
            for rank in [0, 1] {
                record.age = Duration::from_secs(lag);
                let delay = if vary_age && rank == 1 {
                    record.age += Duration::from_millis(40 * (i % 2));
                    100
                } else if (jitter && rank == 1 && i > 0) || (!jitter && i == 0 && lag == 1) {
                    60
                } else {
                    30
                };
                monitor.apply_pushed_load(&w, rank, &record, at + Duration::from_millis(delay));
            }
            monitor.flush_pushed();
            if i <= lag {
                let now = at + Duration::from_secs(1);
                assert_eq!(
                    monitor.poll_mode_for(&w, now, Duration::from_secs(1)),
                    PollMode::Suppressed
                );
                // Both groups still have fresh receipts (less than one
                // second old), even when separated by more than the margin.
                for offset in [1, 25] {
                    assert_eq!(
                        monitor.poll_mode_for(
                            &w,
                            now + Duration::from_millis(offset),
                            Duration::from_secs(1)
                        ),
                        PollMode::Suppressed
                    );
                }
            }
        }
        assert_eq!(w.max_running_requests(), Some(8));
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            Some(2)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_confirmation_placeholder_cannot_revive_a_retired_rank() {
    let (monitor, w) = rank_monitor("grpc://confirmation-placeholder:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, t, full.clone());
    let mut narrow = poll_with_slots(&[(0, 1000)], 1, 4);
    polled_at(&monitor, &w, at(1000), narrow.clone());
    narrow.dp_rank_count = 2;
    let mut record = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(2030));
    polled_between(&monitor, &w, (at(2000), at(2040)), narrow);
    assert_eq!(
        monitor.poll_mode_for(&w, at(3000), Duration::from_secs(1)),
        PollMode::Fallback
    );
    record.snapshot.max_running_requests = 16;
    record.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 1, &record, at(3030));
    let mut cold = full.clone();
    cold.loads[1].is_placeholder = true;
    polled_between(&monitor, &w, (at(3000), at(3040)), cold);
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    polled_at(&monitor, &w, at(4000), full);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_rejected_merge_remembers_a_stalled_sample() {
    let (monitor, w) = rank_monitor("grpc://stalled-merge:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    polled_at(&monitor, &w, t, full.clone());
    let mut record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(30));
    monitor.flush_pushed();
    let interval = Duration::from_secs(1);
    assert_eq!(
        monitor.poll_mode_for(&w, at(1000), interval),
        PollMode::Suppressed
    );
    assert_eq!(
        monitor.poll_mode_for(&w, at(2000), interval),
        PollMode::Fallback
    );
    record.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 0, &record, at(2030));
    for row in &mut full.loads {
        row.max_running_requests = 4;
    }
    polled_between(&monitor, &w, (at(2000), at(2040)), full.clone());
    assert_eq!(w.max_running_requests(), Some(16));
    assert_eq!(
        monitor.poll_mode_for(&w, at(3000), interval),
        PollMode::Fallback
    );
    polled_at(&monitor, &w, at(3000), full);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_replacing_a_retired_push_still_confirms_partial_polls() {
    let (monitor, w) = rank_monitor("grpc://discarded-race:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    polled_at(
        &monitor,
        &w,
        at(1000),
        poll_response(&[(0, 1000)], 1, false),
    );
    let mut record = pushed(1).dp_rank_count(2);
    record.age = Duration::from_millis(1500);
    monitor.apply_pushed_load(&w, 0, &record, at(2030));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2040)),
        poll_response(&[(0, 1000)], 2, false),
    );
    record.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 0, &record, at(2500));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(3000), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_omitted_rejected_receipt_requires_a_complete_poll() {
    let (monitor, w) = rank_monitor("grpc://omitted-replay:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_response(&[], 0, false));
    let mut record = rank_push(1, 16);
    monitor.apply_pushed_load(&w, 0, &record, at(100));
    monitor.flush_pushed();
    record.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 0, &record, at(2010));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2040)),
        poll_response(&[(1, 1000)], 2, false),
    );
    record.age = Duration::ZERO;
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &record.dp_rank_count(2), at(2500));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(3000), Duration::from_secs(1)),
        PollMode::Fallback
    );
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, at(3000), full);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_after_a_stall_advancing_samples_can_wait_again() {
    let (monitor, w) = rank_monitor("grpc://resume-after-stall:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    polled_at(&monitor, &w, t, full.clone());
    let mut record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(30));
    monitor.flush_pushed();
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    assert_eq!(mode(1000), PollMode::Suppressed);
    assert_eq!(mode(2000), PollMode::Fallback);
    record.age = Duration::from_secs(2);
    for row in &mut full.loads {
        row.max_running_requests = 4;
    }
    for ms in [2000, 3000, 4000, 5000, 6000, 7000, 8000] {
        let fallback = mode(ms) == PollMode::Fallback;
        monitor.apply_pushed_load(&w, 0, &record, at(ms + 30));
        if fallback {
            polled_between(&monitor, &w, (at(ms), at(ms + 40)), full.clone());
        } else {
            monitor.flush_pushed();
        }
    }
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test(start_paused = true)]
async fn rank_width_rejected_mixed_listing_requires_confirmation() {
    let (monitor, w) = rank_monitor("grpc://mixed-rejected:9000");
    let t = Instant::now();
    let poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll);
    let asked = t + Duration::from_secs(1);
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    let record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, asked + Duration::from_millis(5));
    polled_between(
        &monitor,
        &w,
        (asked, asked + Duration::from_millis(10)),
        full.clone(),
    );
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    monitor.apply_pushed_load(
        &w,
        0,
        &record.dp_rank_count(2),
        asked + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(16));
    let now = asked + Duration::from_secs(2);
    assert_eq!(
        monitor.poll_mode_for(&w, now, Duration::from_secs(10)),
        PollMode::Fallback
    );
    polled_at(&monitor, &w, now, full);
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        monitor.poll_mode_for(&w, now, Duration::from_secs(10)),
        PollMode::Suppressed
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_steady_lag_can_change_which_rank_limits_confirmation() {
    let (monitor, w) = rank_monitor("grpc://alternating-oldest:9000");
    let t = Instant::now();
    let poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll);
    let mut record = rank_push(2, 4);
    for i in 0..=2 {
        let tick = t + Duration::from_secs(i);
        for rank in [0, 1] {
            record.age = Duration::from_millis(if rank == (i % 2) as i32 { 1000 } else { 960 });
            monitor.apply_pushed_load(&w, rank, &record, tick + Duration::from_millis(30));
        }
        monitor.flush_pushed();
        let interval = Duration::from_secs(1);
        assert_eq!(
            monitor.poll_mode_for(&w, tick + interval, interval),
            PollMode::Suppressed
        );
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_partial_poll_preserves_pending_lag_history() {
    let (monitor, w) = rank_monitor("grpc://pending-lag:9000");
    let t = Instant::now();
    let mut poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll.clone());
    poll.loads[0].max_running_requests = 4;
    let mut record = rank_push(2, 4);
    for i in 0..=2 {
        let tick = t + Duration::from_secs(i);
        let at = |ms| tick + Duration::from_millis(ms);
        record.age = Duration::ZERO;
        monitor.apply_pushed_load(&w, 1, &record, at(if i == 2 { 5 } else { 30 }));
        if i == 2 {
            polled_between(&monitor, &w, (tick, at(10)), poll.clone());
            assert!(!published_report(&monitor, w.url()).lists_every_rank());
        }
        record.age = Duration::from_millis(1000 + 999 * i);
        monitor.apply_pushed_load(&w, 0, &record, at(30));
        monitor.flush_pushed();
        assert_eq!(
            monitor.poll_mode_for(&w, at(1000), Duration::from_secs(10)),
            if i == 0 {
                PollMode::Suppressed
            } else {
                PollMode::Fallback
            }
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_staggered_receipts_can_switch_the_slowest_rank() {
    let (monitor, w) = rank_monitor("grpc://staggered-ranks:9000");
    let t = Instant::now();
    let poll = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, poll);
    let mut record = rank_push(2, 4);
    for i in 0..=2 {
        let tick = t + Duration::from_secs(i);
        let stagger = (i % 2) * 10;
        for (rank, delay, age) in [(0, 30 + stagger, 1000), (1, 80 - stagger, 1040)] {
            record.age = Duration::from_millis(age);
            monitor.apply_pushed_load(&w, rank, &record, tick + Duration::from_millis(delay));
        }
        monitor.flush_pushed();
        let interval = Duration::from_secs(1);
        assert_eq!(
            monitor.poll_mode_for(&w, tick + interval, interval),
            PollMode::Suppressed
        );
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_unprofiled_conflict_keeps_the_confirming_push() {
    let (monitor, w) = rank_monitor("grpc://unprofiled-conflict:9000");
    let t = Instant::now();
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    polled_at(&monitor, &w, t, full);
    let mut record = rank_push(1, 4);
    record.age = Duration::from_secs(1);
    let interval = Duration::from_secs(1);
    for i in 0..=4 {
        let tick = t + Duration::from_secs(i);
        let fallback = i == 0 || monitor.poll_mode_for(&w, tick, interval) == PollMode::Fallback;
        monitor.apply_pushed_load(&w, 0, &record, tick + Duration::from_millis(30));
        if fallback {
            polled_between(
                &monitor,
                &w,
                (tick, tick + Duration::from_millis(40)),
                poll_response(&[(0, 0)], 1, false),
            );
        } else {
            monitor.flush_pushed();
        }
    }
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test(start_paused = true)]
async fn rank_width_arrival_jitter_cannot_keep_resetting_the_cutoff() {
    let full = poll_response(&[(0, 0), (1, 0)], 2, true);
    for (fallback, ages) in [
        (poll_response(&[(0, 0)], 2, false), None),
        (full.clone(), None),
        (full, Some([600, 1400, 2200])),
    ] {
        let (monitor, w) = rank_monitor("grpc://jittered-stream:9000");
        let t = Instant::now();
        let poll = poll_with_slots(&[(0, 1000)], 1, 16);
        polled_at(&monitor, &w, t, poll);
        let mut record = rank_push(2, 4);
        record.age = Duration::from_secs(2);
        let interval = Duration::from_secs(1);
        for i in 0..=6 {
            let tick = t + Duration::from_secs(i);
            let delay = if let Some(ages) = ages {
                record.age = Duration::from_millis(ages[(i % 3) as usize]);
                Duration::from_millis(100)
            } else {
                Duration::from_millis(if i % 2 == 0 { 700 } else { 30 })
            };
            for rank in [0, 1] {
                monitor.apply_pushed_load(&w, rank, &record, tick + delay);
            }
            monitor.flush_pushed();
            let mode = monitor.poll_mode_for(&w, tick + interval, interval);
            if i == 1 {
                // The second batch advances only 330 or 200 ms. Confirm that this
                // short step triggers fallback before testing recovery.
                assert_eq!(mode, PollMode::Fallback);
                assert_eq!(w.max_running_requests(), Some(16));
            }
            if mode == PollMode::Fallback {
                polled_at(&monitor, &w, tick + interval, fallback.clone());
            }
        }
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test]
async fn rank_width_checks_the_original_attestation_before_splicing() {
    let (registry, monitor) = build_monitor();
    // Racing rank-0 push must not mask an attested [2]/2 membership
    // contradiction against retained [0, 1]; refreshing rank 0 alone cannot
    // re-certify stale rank 1.
    let w_race = grpc_worker("grpc://race-contradiction:9000", None);
    registry.register(Arc::clone(&w_race)).unwrap();
    let t_r0 = Instant::now();
    monitor.apply_pushed_load(&w_race, 0, &pushed(1).dp_rank_count(2), t_r0);
    monitor.apply_pushed_load(&w_race, 1, &pushed(1).dp_rank_count(2), t_r0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_race.url()).verified_dp_rank_count(),
        Some(2)
    );
    let t_poll = t_r0 + Duration::from_secs(1);
    monitor.apply_pushed_load(
        &w_race,
        0,
        &pushed(2).dp_rank_count(2),
        t_poll + Duration::from_millis(50),
    );
    polled_at(
        &monitor,
        &w_race,
        t_poll,
        poll_response(&[(2, 1000)], 2, false),
    );
    monitor.apply_pushed_load(
        &w_race,
        0,
        &pushed(3).dp_rank_count(2),
        t_poll + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_race.url()).verified_dp_rank_count(),
        None,
        "stale rank 1 must stay unverified after racing [2]/2 contradiction"
    );
}

#[tokio::test]
async fn rank_width_checks_the_original_retraction_before_splicing() {
    let (registry, monitor) = build_monitor();
    // Racing push sampled before an empty 0/0 poll must not hide the
    // retraction barrier.
    let w_retract = grpc_worker("grpc://race-retract:9000", None);
    registry.register(Arc::clone(&w_retract)).unwrap();
    let t_ret0 = Instant::now();
    monitor.apply_pushed_load(&w_retract, 0, &pushed(1).dp_rank_count(1), t_ret0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_retract.url()).verified_dp_rank_count(),
        Some(1)
    );
    let t_ret_poll = t_ret0 + Duration::from_secs(1);
    let pre_retract_push = PushedRecord {
        age: Duration::from_secs(1),
        dp_rank_count: Some(1),
        ..pushed(2)
    };
    monitor.apply_pushed_load(
        &w_retract,
        0,
        &pre_retract_push,
        t_ret_poll + Duration::from_millis(10),
    );
    polled_at(
        &monitor,
        &w_retract,
        t_ret_poll,
        poll_response(&[], 0, false),
    );
    monitor.flush_pushed();
    // Confirm the rank separately, so the width assertion also exercises
    // invalidation independently of the numeric completeness guard.
    monitor.apply_polled_load(
        w_retract.url(),
        &poll_response(&[(0, 1000)], 1, false),
        t_ret_poll + Duration::from_millis(15),
    );
    // Follow the empty 0/0 retraction with another width-1 push sampled AFTER
    // the racing sample (`t_ret0`) but BEFORE `t_ret_poll`: this assertion
    // directly exercises the retraction barrier (fails without it).
    let pre_retract_followup = PushedRecord {
        age: Duration::from_millis(500),
        dp_rank_count: Some(1),
        ..pushed(3)
    };
    monitor.apply_pushed_load(
        &w_retract,
        0,
        &pre_retract_followup,
        t_ret_poll + Duration::from_millis(20),
    );
    monitor.flush_pushed();
    assert!(matches!(
        monitor.pushed_reports.lock()[w_retract.url()].samples[0].width,
        RowWidth::Unverified(_)
    ));
    assert_eq!(
        published_report(&monitor, w_retract.url()).verified_dp_rank_count(),
        None,
        "pre-retraction push after empty 0/0 poll must be rejected by the retraction barrier"
    );
    monitor.apply_pushed_load(
        &w_retract,
        0,
        &pushed(4).dp_rank_count(1),
        t_ret_poll + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_retract.url()).verified_dp_rank_count(),
        Some(1),
        "fresh post-retraction push recovers verification"
    );
}

#[tokio::test]
async fn rank_width_dates_the_latest_partial_poll() {
    let (registry, monitor) = build_monitor();
    // Verified 2/2 poll at t1 followed by partial attested 1/4 poll at t2:
    // a width-1 push sampled between t1 + margin and t2 must not discard floor 4.
    let w_partial = grpc_worker("grpc://partial-floor-ts:9000", None);
    registry.register(Arc::clone(&w_partial)).unwrap();
    let t1 = Instant::now();
    monitor.apply_polled_load(
        w_partial.url(),
        &poll_response(&[(0, 1000), (1, 1000)], 2, false),
        t1,
    );
    let t2 = t1 + PUSHED_ONE_WAY_MARGIN * 6;
    monitor.apply_polled_load(w_partial.url(), &poll_response(&[(0, 1000)], 4, false), t2);
    // Sampled past t1 + margin, but before t2.
    let mid_push = PushedRecord {
        age: PUSHED_ONE_WAY_MARGIN * 2,
        dp_rank_count: Some(1),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w_partial, 0, &mid_push, t2);
    monitor.flush_pushed();
    let r = published_report(&monitor, w_partial.url());
    assert_eq!(r.dp_rank_count, 4);
    assert_eq!(r.verified_dp_rank_count(), None);

    // A genuinely post-t2 push past margin does supersede cleanly.
    let post_t2 = t2 + PUSHED_ONE_WAY_MARGIN * 4;
    monitor.apply_pushed_load(&w_partial, 0, &pushed(2).dp_rank_count(1), post_t2);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_partial.url()).verified_dp_rank_count(),
        Some(1)
    );
}

#[tokio::test]
async fn rank_width_requires_trusted_rows_despite_declared_width() {
    let (registry, monitor) = build_monitor();
    // Explicitly untrusted full poll on declared DP=2 maps rows to Unverified
    // so a legacy rank-0 push alone cannot certify an untrusted rank-1 row.
    let w_untrusted = grpc_worker("grpc://untrusted-poll-dp2:9000", Some(2));
    registry.register(Arc::clone(&w_untrusted)).unwrap();
    let t_u0 = Instant::now();
    monitor.apply_pushed_load(&w_untrusted, 0, &pushed(1), t_u0);
    monitor.apply_pushed_load(&w_untrusted, 1, &pushed(1), t_u0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_untrusted.url()).verified_dp_rank_count(),
        Some(2)
    );
    polled_at(
        &monitor,
        &w_untrusted,
        t_u0 + Duration::from_secs(1),
        poll_response(&[(0, 1000), (1, 0)], 2, true),
    );
    monitor.apply_pushed_load(&w_untrusted, 0, &pushed(2), t_u0 + Duration::from_secs(2));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_untrusted.url()).verified_dp_rank_count(),
        None,
        "legacy rank-0 push must not certify an untrusted poll row on rank 1"
    );
    monitor.apply_pushed_load(&w_untrusted, 1, &pushed(2), t_u0 + Duration::from_secs(2));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_untrusted.url()).verified_dp_rank_count(),
        Some(2),
        "refreshing both ranks with trustworthy legacy pushes re-certifies DP=2"
    );
}

#[tokio::test]
async fn rank_width_rejects_malformed_dp_metadata() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    // Malformed DP metadata (`dp_size=2, attn_dp_size=abc`) must not certify
    // legacy pushes via the declared fallback.
    let mut bad_labels = HashMap::new();
    bad_labels.insert("dp_size".to_string(), "2".to_string());
    bad_labels.insert("attn_dp_size".to_string(), "abc".to_string());
    let w_bad: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://malformed-dp-labels:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .models(vec![ModelCard::new("llama-3")])
            .discovered_labels(bad_labels)
            .health_config(crate::test_support::no_health_check())
            .build(),
    );
    w_bad.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w_bad)).unwrap();
    monitor.apply_pushed_load(&w_bad, 0, &pushed(1), t0);
    monitor.apply_pushed_load(&w_bad, 1, &pushed(1), t0);
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_bad.url()).verified_dp_rank_count(),
        None,
        "malformed attn_dp_size must disable declared-width certification"
    );
}

#[tokio::test]
async fn rank_width_corroborates_a_legacy_push_during_a_shrink() {
    let (registry, monitor) = build_monitor();
    // Legacy push racing a profiled 1/1 shrink after verified 2/2 must
    // retire its pre-poll inherited floor so scale-down verifies cleanly.
    let w_shrink = grpc_worker("grpc://legacy-racing-shrink:9000", None);
    registry.register(Arc::clone(&w_shrink)).unwrap();
    let tsh0 = Instant::now();
    monitor.apply_pushed_load(&w_shrink, 0, &pushed(1), tsh0);
    monitor.flush_pushed();
    monitor.apply_polled_load(
        w_shrink.url(),
        &poll_response(&[(0, 1000), (1, 1000)], 2, false),
        tsh0 + Duration::from_secs(1),
    );
    // Legacy rank-0 push races the profiled 1/1 poll.
    let t_shrink_poll = tsh0 + Duration::from_secs(2);
    monitor.apply_pushed_load(
        &w_shrink,
        0,
        &pushed(2),
        t_shrink_poll + Duration::from_millis(10),
    );
    polled_at(
        &monitor,
        &w_shrink,
        t_shrink_poll,
        poll_response(&[(0, 1000)], 1, false),
    );
    assert_eq!(
        published_report(&monitor, w_shrink.url()).verified_dp_rank_count(),
        Some(1),
        "profiled 1/1 poll must retire pre-poll inherited floor on racing legacy push"
    );
    // Subsequent legacy pushes stay verified 1/1.
    monitor.apply_pushed_load(
        &w_shrink,
        0,
        &pushed(3),
        t_shrink_poll + Duration::from_secs(1),
    );
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w_shrink.url()).verified_dp_rank_count(),
        Some(1),
        "subsequent legacy pushes must remain verified 1/1 after authoritative shrink"
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_omitted_push_prevents_a_premature_remap() {
    let (monitor, w) = rank_monitor("grpc://omission-keeps-push:9000");
    let t = Instant::now();
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let mut swap = poll_with_slots(&[(1, 1000)], 1, 16);
    swap.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t + Duration::from_secs(1), swap);
    let interval = Duration::from_secs(1);
    for i in 2..=6 {
        let tick = t + Duration::from_secs(i);
        let fallback = i == 2 || monitor.poll_mode_for(&w, tick, interval) == PollMode::Fallback;
        for rank in [0, 1] {
            let mut record = rank_push(2, 4);
            if rank == 0 {
                record.age = interval;
            }
            monitor.apply_pushed_load(&w, rank, &record, tick + Duration::from_millis(30));
        }
        if fallback {
            polled_between(
                &monitor,
                &w,
                (tick, tick + Duration::from_millis(40)),
                poll_with_slots(&[(0, 1000)], 1, 16),
            );
        } else {
            monitor.flush_pushed();
        }
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_complete_legacy_listing_ends_required_fallback() {
    let (monitor, w) = rank_monitor("grpc://legacy-recovery:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    let push_both = |ms| {
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &pushed(1), at(ms));
        }
        monitor.flush_pushed();
    };
    let legacy = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    push_both(0);
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1030));
    let late = PushedRecord {
        age: Duration::from_millis(10),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w, 0, &late, at(1035));
    polled_between(&monitor, &w, (at(1000), at(1040)), legacy.clone());
    assert!(!published_report(&monitor, w.url()).lists_every_rank());

    push_both(2000);
    assert_eq!(mode(2100), PollMode::Fallback);
    // A racing push can fill in the missing rank, but the legacy
    // reply itself is still short and needs another follow-up.
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(2150));
    polled_between(
        &monitor,
        &w,
        (at(2100), at(2160)),
        poll_response(&[(0, 1000)], 2, true),
    );
    assert!(published_report(&monitor, w.url()).lists_every_rank());
    push_both(2200);
    assert_eq!(mode(2300), PollMode::Fallback);
    let mut cold = legacy.clone();
    cold.loads[1].is_placeholder = true;
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(2330));
    polled_between(&monitor, &w, (at(2300), at(2340)), cold);
    push_both(2400);
    assert_eq!(mode(2410), PollMode::Fallback);
    polled_at(&monitor, &w, at(2450), legacy);
    let report = published_report(&monitor, w.url());
    assert!(report.lists_every_rank());
    assert_eq!(report.verified_dp_rank_count(), None);

    push_both(2500);
    assert_eq!(mode(3000), PollMode::Suppressed);
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        None
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_unverified_follow_up_allows_staggered_windows_to_accumulate() {
    let (monitor, w) = rank_monitor("grpc://staggered-windows:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    let push = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &push, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(0, 0)], 2, false),
    );
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    for i in 0..6 {
        let ms = 2000 + 500 * i;
        let mode = monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
        if i == 0 {
            assert_eq!(mode, PollMode::Fallback);
        }
        if mode == PollMode::Fallback {
            polled_at(
                &monitor,
                &w,
                at(ms),
                poll_response(&[(0, 0), (1, 0)], 2, true),
            );
        }
        monitor.apply_pushed_load(&w, (i % 2) as i32, &push, at(ms + 100));
        monitor.flush_pushed();
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_mixed_rows_keep_independent_poll_corroboration() {
    let (monitor, w) = rank_monitor("grpc://mixed-legacy:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 1, &pushed(1), t);
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1050));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1060)),
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(2000));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
    monitor.apply_pushed_load(&w, 1, &rank_push(3, 4), at(3000));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        None
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_delayed_group_cannot_rewind_the_progress_clock() {
    let (monitor, w) = rank_monitor("grpc://group-clock:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let mut slow = rank_push(2, 4);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    for (receipt, age) in [(1100, 2000), (1550, 2449)] {
        slow.age = Duration::from_millis(age);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &slow, at(receipt));
        }
        monitor.flush_pushed();
        if receipt == 1100 {
            assert_eq!(mode(1500), PollMode::Suppressed);
        }
    }
    assert_eq!(mode(1400), PollMode::Fallback);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_replayed_sample_cannot_defer_after_a_poll() {
    let (monitor, w) = rank_monitor("grpc://polled-replay:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, t, full.clone());
    let mut record = rank_push(2, 4);
    for (rank, ms) in [(0, 30), (1, 30), (0, 1030)] {
        monitor.apply_pushed_load(&w, rank, &record, at(ms));
    }
    monitor.flush_pushed();
    assert_eq!(mode(2000), PollMode::Fallback);
    polled_at(&monitor, &w, at(2000), full);
    // Only rank 1 made progress since its last accepted sample.
    monitor.apply_pushed_load(&w, 1, &record, at(2030));
    record.age = Duration::from_secs(1);
    monitor.apply_pushed_load(&w, 0, &record, at(2030));
    monitor.flush_pushed();
    assert_eq!(mode(3000), PollMode::Fallback);
}

#[tokio::test(start_paused = true)]
async fn rank_width_partial_replacements_allow_delayed_pushes_to_catch_up() {
    let (monitor, w) = rank_monitor("grpc://partial-progress:9000");
    let t = Instant::now();
    let interval = Duration::from_secs(1);
    let mut record = rank_push(2, 4);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, t);
    }
    let start = t + Duration::from_secs(3);
    polled_at(
        &monitor,
        &w,
        start,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    record.age = Duration::from_millis(2500);
    for i in 1..=8 {
        let tick = start + interval * i;
        let poll = monitor.poll_mode_for(&w, tick, interval) != PollMode::Suppressed;
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &record, tick + Duration::from_millis(30));
        }
        if poll {
            let rank = (i % 2) as i32;
            polled_between(
                &monitor,
                &w,
                (tick, tick + Duration::from_millis(40)),
                poll_with_slots(&[(rank, 1000)], 2, 8),
            );
        } else {
            monitor.flush_pushed();
        }
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_spliced_follow_up_cannot_end_required_fallback() {
    let (monitor, w) = rank_monitor("grpc://spliced-follow-up:9000");
    let t = Instant::now();
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let record = rank_push(2, 4);
    for rank in [0, 1] {
        let tick = t + Duration::from_secs(1 + rank as u64);
        monitor.apply_pushed_load(&w, 0, &record, tick + Duration::from_millis(30));
        polled_between(
            &monitor,
            &w,
            (tick, tick + Duration::from_millis(40)),
            poll_with_slots(
                &[(rank, if rank == 0 { 1000 } else { 0 })],
                2,
                if rank == 0 { 4 } else { 0 },
            ),
        );
    }
    let tick = t + Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 0, &record, tick);
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, tick, Duration::from_secs(1)),
        PollMode::Fallback
    );
    assert_eq!(w.max_running_requests(), Some(16));
    polled_at(
        &monitor,
        &w,
        tick + Duration::from_millis(20),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_spliced_first_poll_still_needs_confirmation() {
    let (monitor, w) = rank_monitor("grpc://first-partial:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(30));
    polled_between(
        &monitor,
        &w,
        (t, at(40)),
        poll_response(&[(0, 1000)], 2, false),
    );
    let merged = published_report(&monitor, w.url());
    assert!(merged.lists_every_rank());
    assert_eq!(merged.verified_dp_rank_count(), None);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(100));
    }
    monitor.flush_pushed();
    assert_eq!(mode(200), PollMode::Fallback);
    polled_at(
        &monitor,
        &w,
        at(200),
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    assert_eq!(mode(300), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_mixed_rows_on_file_cannot_complete_a_partial_reply() {
    let (monitor, w) = rank_monitor("grpc://mixed-follow-up:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let push = |ms| {
        monitor.apply_pushed_load(&w, 0, &rank_push(0, 0), at(ms));
        monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(ms));
    };
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    push(1030);
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(1, 1000)], 2, false),
    );
    polled_at(
        &monitor,
        &w,
        at(2000),
        poll_response(&[(0, 1000)], 2, false),
    );
    push(2100);
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(2200), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_complete_reply_ends_fallback_after_lag_stalls() {
    let (monitor, w) = rank_monitor("grpc://staggered-after-lag:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    let live = rank_push(2, 4);
    let mut late = live.clone();
    late.age = Duration::from_millis(2500);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, t);
    }
    polled_at(
        &monitor,
        &w,
        at(3000),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &late, at(4030));
    }
    polled_between(
        &monitor,
        &w,
        (at(4000), at(4040)),
        poll_with_slots(&[(1, 1000)], 2, 8),
    );
    assert_eq!(mode(4500), PollMode::Suppressed);
    for i in 0..8 {
        let tick = 4500 + i * 500;
        monitor.apply_pushed_load(&w, 1 - (i % 2) as i32, &live, at(tick + 100));
        monitor.flush_pushed();
        if mode(tick + 500) == PollMode::Fallback {
            polled_at(
                &monitor,
                &w,
                at(tick + 500),
                poll_response(&[(0, 0), (1, 0)], 2, true),
            );
        }
    }
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_partial_poll_preserves_a_complete_queued_window() {
    let (mut monitor, w) = rank_monitor("grpc://queued-window:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    full.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t, full);
    let partial = poll_response(&[(0, 0)], 2, true);
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &live, at(1030));
    polled_between(&monitor, &w, (at(1000), at(1040)), partial.clone());
    monitor.apply_pushed_load(&w, 0, &live, at(1995));
    let mut lagging = live.clone();
    lagging.age = Duration::from_millis(980);
    monitor.apply_pushed_load(&w, 1, &lagging, at(1995));
    assert_eq!(
        monitor.poll_mode_for(&w, at(2000), Duration::from_secs(1)),
        PollMode::Fallback
    );
    polled_between(&monitor, &w, (at(2000), at(2005)), partial);
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        None
    );
    assert_eq!(
        monitor.poll_mode_for(&w, at(2100), Duration::from_secs(1)),
        PollMode::Fallback
    );
    // An explicit, newer limit wins over the queued batch.
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(2995));
    }
    let mut reply = poll_with_slots(&[(0, 1000)], 2, 16);
    reply.dp_rank_count_unverified = true;
    polled_between(&monitor, &w, (at(3000), at(3005)), reply);
    assert_eq!(
        published_report(&monitor, w.url()).loads[0].max_running_requests,
        16
    );
    assert_eq!(w.max_running_requests(), Some(20));
    // An unprofiled reply can understate the width and omit a live peer.
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(3995));
    }
    polled_between(
        &monitor,
        &w,
        (at(4000), at(4005)),
        poll_response(&[(0, 0)], 1, true),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_fallback_spends_accumulated_progress_credit() {
    for disagree in [false, true] {
        let (monitor, w) = rank_monitor("grpc://silent-receipts:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
        polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
        let mut slow = rank_push(2, 4);
        for (ms, age) in [(100, 3080), (1100, 1080), (3100, 3079)] {
            slow.age = Duration::from_millis(age);
            for rank in [0, 1] {
                monitor.apply_pushed_load(&w, rank, &slow, at(ms));
            }
            monitor.flush_pushed();
            if ms == 3100 {
                assert_eq!(mode(ms + 10), PollMode::Fallback);
            } else {
                assert_eq!(mode(ms + 10), PollMode::Suppressed);
            }
            if ms == 1100 {
                if disagree {
                    for rank in [0, 1] {
                        let mut row = rank_push(2 + rank as u32, 4);
                        row.age = Duration::from_millis(2080);
                        monitor.apply_pushed_load(&w, rank, &row, at(2100));
                    }
                    monitor.flush_pushed();
                }
                assert_eq!(mode(2110), PollMode::Fallback);
                monitor.reconcile_poll(&mut [(Arc::clone(&w), None)], at(2110), None);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_dropping_one_floor_keeps_other_ranks_progress() {
    // Both a known member and the joining rank can lag behind the poll.
    for lagging in [1, 2] {
        let (monitor, w) = rank_monitor("grpc://independent-progress:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let ranks = &[(0, 1000), (1, 1000)];
        polled_at(&monitor, &w, t, poll_with_slots(ranks, 2, 8));
        for i in 1..=8 {
            let tick = i * 1000;
            for rank in 0..if i == 1 { 1 } else { 3 } {
                let mut row = rank_push(3, 4);
                if rank == lagging {
                    row.age = Duration::from_secs(1);
                    if i == 2 {
                        row.snapshot.max_running_requests = 64;
                        row.snapshot.num_waiting_reqs = 8;
                    }
                }
                monitor.apply_pushed_load(&w, rank, &row, at(tick - 100));
            }
            monitor.flush_pushed();
            if i == 2 {
                // The old measurement cannot contribute capacity or a veto.
                assert_eq!(w.max_running_requests(), Some(16));
                let reports = monitor.pushed_reports.lock();
                let file = &reports[w.url()];
                assert_eq!(file.for_verdict(&file.report, None).total_waiting_reqs(), 2);
            }
            if i == 1
                || monitor.poll_mode_for(&w, at(tick), Duration::from_secs(1))
                    != PollMode::Suppressed
            {
                polled_at(&monitor, &w, at(tick), poll_with_slots(ranks, 2, 0));
            }
        }
        assert_eq!(w.max_running_requests(), Some(12));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_advancing_samples_catch_up_after_a_missed_beat() {
    for repeat in [false, true] {
        let (monitor, w) = rank_monitor("grpc://missed-beat:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
        for i in 0..11 {
            let ms = i * 1000 + 100;
            if repeat || i % 3 != 2 {
                let mut row = rank_push(2, 4);
                row.age = Duration::from_millis([2280, 1080, 2081][(i % 3) as usize]);
                for rank in [0, 1] {
                    monitor.apply_pushed_load(&w, rank, &row, at(ms));
                }
                monitor.flush_pushed();
            }
            if monitor.poll_mode_for(&w, at(ms + 10), Duration::from_secs(1)) == PollMode::Fallback
            {
                polled_at(&monitor, &w, at(ms + 10), poll_response(&[(0, 0)], 2, true));
            }
        }
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_out_of_order_batch_cannot_turn_a_replay_into_progress() {
    let (monitor, w) = rank_monitor("grpc://repeated-batch:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(100));
    }
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(3000), poll_with_slots(&[(0, 1000)], 1, 4));
    let push = |received, sampled| {
        let mut row = rank_push(1, 4);
        row.age = Duration::from_millis(received - sampled - 20);
        monitor.apply_pushed_load(&w, 0, &row, at(received));
        monitor.flush_pushed();
    };
    push(3100, 2000);
    push(3200, 1000);
    // Even a replay older than the accepted row cannot erase the
    // newer delayed observation.
    push(3300, 0);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    assert_eq!(mode(4000), PollMode::Suppressed);
    push(4100, 2000);
    assert_eq!(mode(5000), PollMode::Fallback);
    polled_at(&monitor, &w, at(5200), poll_with_slots(&[(0, 1000)], 1, 4));
    push(5300, 2000);
    assert_eq!(mode(6000), PollMode::Fallback);
    push(6100, 2900);
    assert_eq!(mode(6200), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_legacy_pushes_cannot_confirm_an_older_anchor() {
    let (monitor, w) = rank_monitor("grpc://legacy-followup:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(0, 1000)], 2, false),
    );
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1100));
    }
    monitor.flush_pushed();
    assert_eq!(mode(1200), PollMode::Fallback);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(1300));
    }
    monitor.flush_pushed();
    assert_eq!(mode(1400), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_group_cannot_defer_after_its_receipts_expire() {
    let (monitor, w) = rank_monitor("grpc://expired-group:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(40));
    }
    monitor.flush_pushed();
    let mode = || monitor.poll_mode_for(&w, at(1039), Duration::from_secs(1));
    assert_eq!(mode(), PollMode::Suppressed);
    tokio::time::advance(Duration::from_millis(1041)).await;
    assert_eq!(mode(), PollMode::Fallback);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_flushed_peer_can_complete_a_pending_window() {
    for width in [2, 1] {
        let (monitor, w) = rank_monitor("grpc://early-flush:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
        let partial = poll_response(&[(0, 0)], 2, true);
        let mut initial = pushed(1);
        initial.snapshot.max_running_requests = 0;
        monitor.apply_pushed_load(&w, 0, &initial, at(1030));
        polled_between(&monitor, &w, (at(1000), at(1040)), partial.clone());
        let mut live = pushed(1);
        live.snapshot.max_running_requests = 4;
        monitor.apply_pushed_load(&w, 1, &live, at(1900));
        monitor.flush_pushed();
        monitor.apply_pushed_load(&w, 0, &live, at(1995));
        assert_eq!(
            monitor.poll_mode_for(&w, at(2000), Duration::from_secs(1)),
            PollMode::Fallback
        );
        polled_between(
            &monitor,
            &w,
            (at(2000), at(2005)),
            poll_response(&[(0, 0)], width, true),
        );
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_rejected_batch_cannot_shorten_the_next_progress_check() {
    let (monitor, w) = rank_monitor("grpc://staggered-reject:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    polled_at(
        &monitor,
        &w,
        at(3000),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    let push = |received, sampled| {
        let mut row = rank_push(1, 4);
        row.age = Duration::from_millis(received - sampled - 20);
        monitor.apply_pushed_load(&w, 0, &row, at(received));
        monitor.flush_pushed();
    };
    push(3100, 2000);
    assert_eq!(mode(3200), PollMode::Suppressed);
    push(3900, 1999);
    assert_eq!(mode(4000), PollMode::Fallback);
    push(4030, 2150);
    polled_between(
        &monitor,
        &w,
        (at(4000), at(4040)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(mode(4200), PollMode::Fallback);
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_expired_peer_cannot_supply_a_queued_limit() {
    let (monitor, w) = rank_monitor("grpc://group-interval:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 1, &live, at(1900));
    monitor.flush_pushed();
    let before = w.max_running_requests();
    monitor.apply_pushed_load(&w, 0, &live, at(3995));
    let run = monitor.polls.lock().run;
    let engine = vec![(Arc::clone(&w), Some(poll_response(&[(0, 0)], 2, true)))];
    let answer = PollAnswer {
        received: at(4005),
        ..PollAnswer::new(at(4000), Duration::from_secs(1), None, engine)
    };
    assert!(monitor.publish_polled(run, w.model_id(), std::slice::from_ref(&w), vec![answer]));
    assert_eq!(w.max_running_requests(), before);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_narrower_advertisement_cannot_lend_extra_slots() {
    let (monitor, w) = rank_monitor("grpc://extra-slots:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let live = rank_push(2, 4);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(100));
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 1, &live, at(1900));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 16), at(1995));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2005)),
        poll_response(&[(0, 0)], 2, true),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_returning_rank_cannot_rewind_its_timing_floor() {
    let (monitor, w) = rank_monitor("grpc://returning-timing:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(100));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(3000), poll_with_slots(&[(0, 1000)], 1, 4));
    let mut late = rank_push(2, 4);
    late.age = Duration::from_millis(1080);
    monitor.apply_pushed_load(&w, 0, &late, at(3100));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(4000), poll_response(&[(1, 1000)], 1, true));
    let mut older = rank_push(1, 4);
    older.age = Duration::from_millis(3080);
    monitor.apply_pushed_load(&w, 0, &older, at(4100));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(5000), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_empty_partial_listing_still_needs_confirmation() {
    let (monitor, w) = rank_monitor("grpc://empty-partial:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(100));
    monitor.flush_pushed();
    let mut replay = pushed(1);
    replay.age = Duration::from_millis(1000);
    monitor.apply_pushed_load(&w, 0, &replay, at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_response(&[], 2, true),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1100));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(1200), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test]
async fn rank_width_widthless_pushes_alone_cannot_expand_a_fallback() {
    let (monitor, w) = rank_monitor("grpc://unconfirmed-peer:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, at(1000), poll_with_slots(&[(0, 1000)], 1, 4));
    let mut row = pushed(1);
    row.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &row, at(1995));
    row.snapshot.max_running_requests = 16;
    row.age = Duration::from_millis(1100);
    monitor.apply_pushed_load(&w, 1, &row, at(1995));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2010)),
        poll_response(&[(0, 0)], 1, true),
    );
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test]
async fn rank_width_a_placeholder_poll_preserves_a_complete_queued_window() {
    let (monitor, w) = rank_monitor("grpc://queued-placeholder:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    full.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t, full);
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &live, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(0, 0)], 2, true),
    );
    for (ms, peer) in [(2000, 1995), (3000, 3005)] {
        let mut live = live.clone();
        live.snapshot.max_running_requests = if ms == 2000 { 4 } else { 6 };
        monitor.apply_pushed_load(&w, 0, &live, at(ms - 5));
        monitor.apply_pushed_load(&w, 1, &live, at(peer));
        let mut reply = poll_response(&[(0, 0), (1, 0)], 2, true);
        reply.loads[1].is_placeholder = true;
        polled_between(&monitor, &w, (at(ms), at(ms + 10)), reply);
        assert_eq!(
            w.max_running_requests(),
            Some(if ms == 2000 { 8 } else { 12 })
        );
        if peer < ms {
            let report = published_report(&monitor, w.url());
            assert!(report.loads[1].is_placeholder);
            assert!(!report.lists_every_rank());
            assert_eq!(report.verified_dp_rank_count(), None);
        }
    }
}

#[tokio::test]
async fn rank_width_an_explicit_batch_outweighs_a_short_legacy_reply() {
    let (monitor, w) = rank_monitor("grpc://legacy-omission:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 8), t);
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(16));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(3010));
    }
    polled_between(
        &monitor,
        &w,
        (at(3000), at(3020)),
        poll_response(&[(0, 0)], 1, true),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        None
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_replay_cannot_latch_confirmation_on_a_legacy_stream() {
    let (registry, monitor) = build_monitor();
    let w = grpc_worker("grpc://legacy-replay:9000", Some(2));
    registry.register(Arc::clone(&w)).unwrap();
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(100));
    }
    monitor.flush_pushed();
    let mut replay = pushed(1);
    replay.age = Duration::from_millis(500);
    monitor.apply_pushed_load(&w, 0, &replay, at(500));
    monitor.flush_pushed();
    assert_eq!(mode(1000), PollMode::Fallback);
    // The fetch fails, then both ranks push fresh readings.
    monitor.reconcile_poll(&mut [(Arc::clone(&w), None)], at(1000), None);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1100));
    }
    monitor.flush_pushed();
    assert_eq!(mode(1200), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_empty_follow_up_cannot_reuse_the_same_batch() {
    let (monitor, w) = rank_monitor("grpc://empty-follow-up:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(995));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1020)),
        poll_response(&[(0, 0)], 2, true),
    );
    assert_eq!(mode(1050), PollMode::Fallback);
    let mut replay = rank_push(2, 4);
    replay.age = Duration::from_millis(50);
    monitor.apply_pushed_load(&w, 0, &replay, at(1060));
    assert_eq!(mode(1070), PollMode::Fallback);
    polled_between(
        &monitor,
        &w,
        (at(1100), at(1120)),
        poll_response(&[], 2, true),
    );
    assert_eq!(mode(1150), PollMode::Fallback);
    polled_between(
        &monitor,
        &w,
        (at(1200), at(1220)),
        poll_response(&[(0, 0), (1, 0)], 2, false),
    );
    assert_eq!(mode(1250), PollMode::Suppressed);
}

#[tokio::test]
async fn rank_width_a_departure_beside_a_placeholder_records_the_surviving_batch() {
    let (monitor, w) = rank_monitor("grpc://placeholder-departure:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 8);
    full.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t, full);
    assert_eq!(w.max_running_requests(), Some(24));
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    for rank in [0, 1, 2] {
        monitor.apply_pushed_load(&w, rank, &live, at(995));
    }
    let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    reply.loads[1].is_placeholder = true;
    polled_between(&monitor, &w, (at(1000), at(1010)), reply);
    let report = published_report(&monitor, w.url());
    assert!(!report.loads.iter().any(|r| r.dp_rank == 2));
    assert!(!report.lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_placeholder_cannot_authorize_a_pre_join_limit() {
    for legacy in [false, true] {
        let (monitor, w) = rank_monitor("grpc://pre-join-placeholder:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut prior = poll_with_slots(&[(0, 1000)], 1, 4);
        prior.dp_rank_count_unverified = legacy;
        polled_at(&monitor, &w, at(1000), prior);
        let mut live = pushed(1);
        live.snapshot.max_running_requests = 4;
        monitor.apply_pushed_load(&w, 0, &live, at(1995));
        live.age = Duration::from_millis(1100);
        live.snapshot.max_running_requests = 16;
        monitor.apply_pushed_load(&w, 1, &live, at(1995));
        let mut reply = poll_response(&[(0, 0), (1, 0)], 2, true);
        reply.loads[1].is_placeholder = true;
        polled_between(&monitor, &w, (at(2000), at(2010)), reply);
        assert_eq!(w.max_running_requests(), Some(4));
    }
}

#[tokio::test]
async fn rank_width_a_flushed_peer_can_expire_during_the_poll() {
    let (mut monitor, w) = rank_monitor("grpc://expired-during-poll:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 0), t);
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 16), at(500));
    monitor.flush_pushed();
    let before = w.max_running_requests();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(2495));
    polled_between(
        &monitor,
        &w,
        (at(1100), at(2505)),
        poll_response(&[(0, 0)], 1, true),
    );
    assert_eq!(w.max_running_requests(), before);
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_unprofiled_omission_preserves_delayed_progress() {
    for count in [2, 1] {
        let (monitor, w) = rank_monitor("grpc://delayed-omission:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        for rank in [0, 1, 2] {
            monitor.apply_pushed_load(&w, rank, &rank_push(3, 4), t);
        }
        monitor.flush_pushed();
        polled_at(
            &monitor,
            &w,
            at(1000),
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
        );
        let mut late = rank_push(2, 4);
        late.age = Duration::from_millis(1110);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &late, at(2030));
        }
        polled_between(
            &monitor,
            &w,
            (at(2000), at(2040)),
            poll_response(&[(0, 0)], count, true),
        );
        assert_eq!(
            monitor.poll_mode_for(&w, at(2100), Duration::from_secs(1)),
            PollMode::Suppressed,
            "count={count}"
        );
        assert_eq!(w.max_running_requests(), Some(16));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_uncovered_replay_floor_needs_a_follow_up() {
    let (registry, monitor) = build_monitor();
    let w = grpc_worker("grpc://wider-replay:9000", Some(2));
    registry.register(Arc::clone(&w)).unwrap();
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 32;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(100));
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(64));
    let mut replay = rank_push(4, 4);
    replay.age = Duration::from_millis(500);
    monitor.apply_pushed_load(&w, 0, &replay, at(500));
    monitor.flush_pushed();
    assert_eq!(mode(1000), PollMode::Fallback);
    monitor.reconcile_poll(&mut [(Arc::clone(&w), None)], at(1000), None);
    live.snapshot.max_running_requests = 4;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(1100));
    }
    monitor.flush_pushed();
    assert_eq!(mode(1200), PollMode::Fallback);
    polled_at(
        &monitor,
        &w,
        at(1200),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(mode(1300), PollMode::Suppressed);
}

#[tokio::test]
async fn rank_width_an_expired_departure_does_not_block_a_queued_window() {
    for (replay, explicit) in [(false, false), (true, false), (true, true)] {
        let (mut monitor, w) = rank_monitor("grpc://expired-departure:9000");
        Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut full = poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 8);
        full.dp_rank_count_unverified = true;
        polled_at(&monitor, &w, t, full);
        let mut live = if explicit { rank_push(3, 4) } else { pushed(1) };
        live.snapshot.max_running_requests = 4;
        for (rank, ms) in [(1, 100), (2, 1025)] {
            monitor.apply_pushed_load(&w, rank, &live, at(ms));
            monitor.flush_pushed();
        }
        assert_eq!(w.max_running_requests(), Some(24));
        if replay {
            let mut old = pushed(1);
            old.age = Duration::from_millis(900);
            monitor.apply_pushed_load(&w, 2, &old, at(1900));
        }
        if explicit {
            live = rank_push(2, 4);
        }
        monitor.apply_pushed_load(&w, 0, &live, at(1995));
        monitor.apply_pushed_load(&w, 1, &live, at(2005));
        let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, true);
        reply.loads[1].is_placeholder = true;
        polled_between(&monitor, &w, (at(2000), at(2010)), reply);
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test]
async fn rank_width_a_cold_listing_cannot_erase_a_previous_exclusion() {
    for flush in [true, false] {
        let (monitor, w) = rank_monitor("grpc://cold-exclusion:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, at(1000), poll_with_slots(&[(0, 1000)], 1, 4));
        let mut live = pushed(1);
        live.snapshot.max_running_requests = 4;
        monitor.apply_pushed_load(&w, 0, &live, at(1505));
        let mut cold = poll_response(&[(0, 1000), (1, 1000), (2, 1000)], 3, true);
        cold.loads[1].is_placeholder = true;
        polled_between(&monitor, &w, (at(1500), at(1510)), cold);
        assert_eq!(w.max_running_requests(), Some(4));
        for rank in [0, 2] {
            monitor.apply_pushed_load(&w, rank, &live, at(1995));
        }
        live.age = Duration::from_millis(1100);
        live.snapshot.max_running_requests = 16;
        monitor.apply_pushed_load(&w, 1, &live, at(1995));
        let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, true);
        reply.loads[1].is_placeholder = true;
        if flush {
            monitor.flush_pushed();
        } else {
            polled_between(&monitor, &w, (at(2000), at(2010)), reply);
        }
        assert_eq!(w.max_running_requests(), Some(4));
    }
}

/// A contradictory poll can cap admission even after both ranks push again.
#[tokio::test]
async fn rank_width_conflicting_membership_blocks_a_queued_window() {
    let (monitor, w) = rank_monitor("grpc://conflicting-members:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(100));
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    polled_at(&monitor, &w, at(1000), poll_response(&[(1, 0)], 1, false));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 16), at(1030));
    }
    let mut response = poll_response(&[(0, 0), (1, 0)], 2, true);
    response.loads[1].is_placeholder = true;
    polled_between(&monitor, &w, (at(1050), at(1060)), response);
    assert_eq!(w.max_running_requests(), Some(8));
}

/// Direct admission updates require a live owner and the full rank set.
#[tokio::test]
async fn rank_width_only_an_owned_complete_batch_can_supply_placeholder_limits() {
    let (monitor, w) = rank_monitor("grpc://queued-owner:9000");
    let candidate = |worker: &Arc<dyn Worker>, width| {
        let mut load = poll_with_slots(&[(0, 0), (1, 0)], width, 4);
        load.loads[1].is_placeholder = true;
        monitor.floor_rank_count(worker, None, &mut load, 2, true);
        assert!(!load.lists_every_rank());
    };
    let other = grpc_worker(w.url(), None);
    let previous = other.max_running_requests();
    candidate(&other, 2);
    assert_eq!(other.max_running_requests(), previous);
    let before = w.max_running_requests();
    candidate(&w, 1);
    assert_eq!(w.max_running_requests(), before);
    candidate(&w, 2);
    assert_eq!(w.max_running_requests(), Some(8));
    polled_at(
        &monitor,
        &w,
        Instant::now(),
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 8),
    );
    candidate(&w, 2);
    assert_eq!(w.max_running_requests(), Some(24));
}

#[tokio::test(start_paused = true)]
async fn rank_width_only_a_new_sample_refreshes_the_confirmation_clock() {
    for (sample, expected) in [(2000, PollMode::Fallback), (2100, PollMode::Suppressed)] {
        let (monitor, w) = rank_monitor("grpc://confirmation-expiry:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(100));
        }
        monitor.flush_pushed();
        polled_at(&monitor, &w, at(3000), poll_with_slots(&[(0, 1000)], 1, 4));
        for (receipt, observed) in [(3100, 2000), (4100, sample)] {
            let mut push = rank_push(1, 4);
            push.age = Duration::from_millis(receipt - observed - 20);
            monitor.apply_pushed_load(&w, 0, &push, at(receipt));
            monitor.flush_pushed();
        }
        assert_eq!(
            monitor.poll_mode_for(&w, at(4150), Duration::from_secs(1)),
            expected
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_pushed_listing_dates_a_subsequent_join() {
    let (mut monitor, w) = rank_monitor("grpc://push-excludes:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 2] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(500));
    }
    monitor.flush_pushed();
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 2, &live, at(990));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    monitor.apply_pushed_load(&w, 0, &live, at(1995));
    live.age = Duration::from_millis(1600);
    live.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 1, &live, at(1995));
    let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    reply.loads[1].is_placeholder = true;
    polled_between(&monitor, &w, (at(2000), at(2010)), reply);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_filling_a_declared_group_clears_only_the_replay_floor() {
    let (registry, monitor) = build_monitor();
    let w = grpc_worker("grpc://filled-replay:9000", Some(2));
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 0), at(100));
    let mut old = pushed(1);
    old.age = Duration::from_millis(500);
    monitor.apply_pushed_load(&w, 0, &old, at(500));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(1000), Duration::from_secs(1)),
        PollMode::Fallback
    );
    monitor.reconcile_poll(&mut [(Arc::clone(&w), None)], at(1000), None);
    // A peer cannot make a replay advance the rejected rank's clock.
    let mut replay = rank_push(2, 0);
    replay.age = Duration::from_millis(1000);
    monitor.apply_pushed_load(&w, 0, &replay, at(1100));
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(1100));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(1110), Duration::from_secs(1)),
        PollMode::Fallback
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1150));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(1200), Duration::from_secs(1)),
        PollMode::Suppressed
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_sparse_poll_needs_confirmation_even_without_a_racing_push() {
    let (monitor, w) = rank_monitor("grpc://sparse-poll:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(1), t);
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(1100), poll_response(&[(0, 0)], 2, true));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1200));
    assert_eq!(
        monitor.poll_mode_for(&w, at(1210), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_contradiction_still_dates_an_omitted_rank() {
    let (mut monitor, w) = rank_monitor("grpc://contradictory-omission:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 2, &pushed(1), at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(0, 1000)], 1, false),
    );
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &live, at(1995));
    live.age = Duration::from_millis(1100);
    live.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 1, &live, at(1995));
    let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    reply.loads[1].is_placeholder = true;
    polled_between(&monitor, &w, (at(2000), at(2010)), reply);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_sparse_first_poll_keeps_the_missing_rank_pending() {
    for width in [2, 3] {
        let (monitor, w) = rank_monitor("grpc://sparse-first:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        if width == 3 {
            polled_at(&monitor, &w, t, poll_with_slots(&[(0, 0), (1, 0)], 2, 8));
        }
        polled_at(&monitor, &w, at(40), poll_response(&[(0, 0)], width, true));
        monitor.apply_pushed_load(&w, 0, &rank_push(width as u32, 4), at(100));
        assert_eq!(
            monitor.poll_mode_for(&w, at(120), Duration::from_secs(1)),
            PollMode::Fallback
        );
        polled_at(
            &monitor,
            &w,
            at(150),
            poll_with_slots(
                &[(0, 1000), (1, 1000), (2, 1000)][..width as usize],
                width,
                4,
            ),
        );
        assert_eq!(w.max_running_requests(), Some(width as u16 * 4));
        assert_eq!(
            monitor.poll_mode_for(&w, at(170), Duration::from_secs(1)),
            PollMode::Suppressed
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_tied_rejected_sample_cannot_displace_a_complete_poll() {
    let (monitor, w) = rank_monitor("grpc://tie-during-poll:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let rows = &[(0, 1000), (1, 1000)];
    polled_at(&monitor, &w, t, poll_with_slots(rows, 2, 8));
    for (receipt, age) in [(100, 0), (500, 450), (1030, 930)] {
        let mut push = rank_push(2, 0);
        push.age = Duration::from_millis(age);
        monitor.apply_pushed_load(&w, 0, &push, at(receipt));
    }
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_with_slots(rows, 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_sparse_polls_keep_only_fresh_staggered_limits() {
    // A separately attested narrower membership still conflicts with the batch.
    for (width, unverified, gap, expected) in [
        (2, true, 500, 8),
        (2, true, 1500, 16),
        (1, true, 500, 8),
        (1, true, 1500, 16),
        (1, false, 500, 16),
    ] {
        let (mut monitor, w) = rank_monitor("grpc://staggered-limits:9000");
        Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
        );
        let push = rank_push(2, 4);
        monitor.apply_pushed_load(&w, 0, &push, at(100));
        monitor.flush_pushed();
        if width == 1 {
            monitor.apply_pushed_load(&w, 1, &rank_push(2, 0), at(110));
            monitor.flush_pushed();
        }
        for ms in [2000, 2500] {
            polled_at(
                &monitor,
                &w,
                at(ms),
                poll_response(&[(0, 0)], width, unverified),
            );
            if width == 2 {
                assert!(!published_report(&monitor, w.url()).lists_every_rank());
            }
            if ms == 2000 {
                monitor.apply_pushed_load(&w, 0, &push, at(2100));
                monitor.flush_pushed();
            }
        }
        monitor.apply_pushed_load(&w, 1, &push, at(2100 + gap));
        monitor.flush_pushed();
        assert_eq!(
            w.max_running_requests(),
            Some(expected),
            "width={width} gap={gap}"
        );
        if expected == 8 {
            let mut late = rank_push(2, 4).used_tokens(900);
            late.age = Duration::from_millis(150);
            monitor.apply_pushed_load(&w, 1, &late, at(2700));
            monitor.flush_pushed();
            let after = published_report(&monitor, w.url());
            assert_eq!(after.loads[1].num_used_tokens, 900);
            assert_eq!(after.loads[0].max_running_requests, 4);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_placeholder_before_the_first_push_cannot_end_confirmation() {
    let (monitor, w) = rank_monitor("grpc://placeholder-before-push:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_response(&[(0, 0)], 2, true));
    let mut reply = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    reply.loads[1].is_placeholder = true;
    polled_at(&monitor, &w, at(40), reply);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(100));
    assert_eq!(
        monitor.poll_mode_for(&w, at(120), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_rejected_tie_cannot_authorize_a_zero_capacity_shrink() {
    let (monitor, w) = rank_monitor("grpc://replay-shrink:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    for (receipt, age, width) in [(100, 0, 2), (500, 450, 2), (1030, 930, 1)] {
        let mut row = rank_push(width, 4);
        row.age = Duration::from_millis(age);
        monitor.apply_pushed_load(&w, 0, &row, at(receipt));
    }
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_response(&[(0, 0)], 1, false),
    );
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    assert_eq!(
        monitor.poll_mode_for(&w, at(1050), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_shorter_interval_expires_a_saved_limit() {
    let (mut monitor, w) = rank_monitor("grpc://short-interval:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(5);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(2100));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(2500), poll_response(&[(0, 0)], 2, true));
    let run = monitor.polls.lock().run;
    let engine = vec![(Arc::clone(&w), Some(poll_response(&[(0, 0)], 2, true)))];
    let answer = PollAnswer {
        received: at(3300),
        ..PollAnswer::new(at(3300), Duration::from_secs(1), None, engine)
    };
    assert!(monitor.publish_polled(run, w.model_id(), std::slice::from_ref(&w), vec![answer]));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(3600));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(16));
}

#[tokio::test(start_paused = true)]
async fn rank_width_restored_limits_require_a_fresh_flushed_peer() {
    let (mut monitor, w) = rank_monitor("grpc://expired-peer:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(3, 4), at(2100));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(2500), poll_response(&[(0, 0)], 3, true));
    let mut late = rank_push(3, 16);
    late.age = Duration::from_millis(800);
    monitor.apply_pushed_load(&w, 1, &late, at(2600));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 2, &rank_push(3, 4), at(2900));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(12));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_veto_exclusion_keeps_a_fresh_admission_limit() {
    for polled_peer in [false, true] {
        let (mut monitor, w) = rank_monitor("grpc://excluded-limit:9000");
        Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 8),
        );
        let partial = poll_response(&[(0, 0)], 3, true);
        polled_at(&monitor, &w, at(1000), partial.clone());
        for (rank, ms) in [(0, 1600), (1, 1800)] {
            monitor.apply_pushed_load(&w, rank, &rank_push(3, 4), at(ms));
            monitor.flush_pushed();
        }
        let mut reply = partial;
        if polled_peer {
            reply = poll_response(&[(0, 0), (1, 0)], 3, true);
            reply.loads[1].max_running_requests = 4;
        }
        polled_at(&monitor, &w, at(2000), reply);
        monitor.apply_pushed_load(&w, 2, &rank_push(3, 4), at(2100));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(12));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_sparse_poll_can_consume_the_completing_push() {
    for (legacy, queued) in [(true, false), (false, true), (true, true), (false, false)] {
        let (mut monitor, w) = rank_monitor("grpc://alternating-limits:9000");
        Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
        );
        polled_at(&monitor, &w, at(1000), poll_response(&[(0, 0)], 2, true));
        let mut row = if legacy { pushed(1) } else { rank_push(2, 4) };
        row.snapshot.max_running_requests = 4;
        for (rank, ms) in [(0, 1100), (1, 1600), (0, 2100), (1, 2600)] {
            monitor.apply_pushed_load(&w, rank, &row, at(ms));
            if !queued {
                monitor.flush_pushed();
            }
            polled_at(
                &monitor,
                &w,
                at(ms + 5),
                poll_response(&[(rank, 0)], 2, true),
            );
            if ms >= 1600 {
                assert_eq!(
                    w.max_running_requests(),
                    Some(8),
                    "legacy={legacy}, queued={queued}, ms={ms}"
                );
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_new_limit_supersedes_a_saved_push() {
    for by_poll in [true, false] {
        let (monitor, w) = rank_monitor("grpc://replaced-limit:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
        );
        monitor.apply_pushed_load(&w, 0, &rank_push(2, 16), at(100));
        monitor.flush_pushed();
        let mut reply = poll_response(&[(0, 0)], 2, true);
        if by_poll {
            reply.loads[0].max_running_requests = 4;
        }
        polled_at(&monitor, &w, at(500), reply);
        if !by_poll {
            monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(600));
            monitor.flush_pushed();
        }
        monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(700));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_full_legacy_poll_can_end_confirmation_before_the_first_push() {
    let (monitor, w) = rank_monitor("grpc://early-legacy:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_response(&[(0, 0)], 2, true));
    polled_at(
        &monitor,
        &w,
        at(40),
        poll_response(&[(0, 0), (1, 0)], 2, true),
    );
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(100));
    }
    monitor.flush_pushed();
    assert!(published_report(&monitor, w.url())
        .verified_dp_rank_count()
        .is_none());
    assert_eq!(
        monitor.poll_mode_for(&w, at(120), Duration::from_secs(1)),
        PollMode::Suppressed
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_placeholder_starts_confirmation_on_either_side_of_a_push() {
    for early in [false, true] {
        let (monitor, w) = rank_monitor("grpc://missing-snapshot:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        if early {
            monitor.apply_pushed_load(&w, 0, &pushed(1), t);
            monitor.flush_pushed();
        }
        let mut partial = poll_response(&[(0, 1000), (1, 1000)], 2, false);
        partial.loads[1].is_placeholder = true;
        polled_at(&monitor, &w, at(40), partial);
        monitor.apply_pushed_load(&w, 0, &pushed(1), at(100));
        assert_eq!(
            monitor.poll_mode_for(&w, at(120), Duration::from_secs(1)),
            PollMode::Fallback
        );
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_flushed_peer_can_expire_while_the_group_waits() {
    let (mut monitor, w) = rank_monitor("grpc://group-delay:9000");
    Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(520));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1495));
    tokio::time::advance(Duration::from_millis(1510)).await;
    polled_between(
        &monitor,
        &w,
        (at(1490), at(1499)),
        poll_response(&[(0, 0)], 2, true),
    );
    assert_eq!(w.max_running_requests(), Some(16));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_sparse_limit_cannot_cross_a_remap_or_a_rejected_tie() {
    for remap in [true, false] {
        let (mut monitor, w) = rank_monitor("grpc://invalidated-limit:9000");
        Arc::get_mut(&mut monitor).unwrap().default_interval = Duration::from_secs(1);
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
        );
        if remap {
            monitor.apply_pushed_load(&w, 0, &rank_push(2, 16), at(100));
            monitor.flush_pushed();
            polled_at(&monitor, &w, at(300), poll_response(&[(0, 0)], 2, true));
            let mut reply = poll_response(&[(0, 1000), (2, 1000)], 2, false);
            reply.loads[1].is_placeholder = true;
            polled_at(&monitor, &w, at(600), reply);
        } else {
            for (receipt, age, slots) in [(100, 0, 4), (500, 450, 4), (1030, 930, 16)] {
                let mut row = rank_push(2, slots);
                row.age = Duration::from_millis(age);
                monitor.apply_pushed_load(&w, 0, &row, at(receipt));
            }
            monitor.flush_pushed();
            polled_at(&monitor, &w, at(1040), poll_response(&[(0, 0)], 2, true));
        }
        monitor.apply_pushed_load(&w, if remap { 2 } else { 1 }, &rank_push(2, 4), at(1050));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_correction_during_fallback_keeps_confirmation_pending() {
    let (monitor, w) = rank_monitor("grpc://count-follow-up:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(100));
    monitor.flush_pushed();
    let mut late = rank_push(2, 4).used_tokens(900);
    late.age = Duration::from_millis(1180);
    monitor.apply_pushed_load(&w, 0, &late, at(1230));
    polled_between(
        &monitor,
        &w,
        (at(1200), at(1250)),
        poll_response(&[(0, 0)], 1, false),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1300));
    assert_eq!(
        monitor.poll_mode_for(&w, at(1400), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_saved_slot_does_not_revive_an_omitted_queue() {
    let (monitor, w) = rank_monitor("grpc://omitted-queue:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    let idle = rank_push(2, 4).with_requests(0, 0);
    monitor.apply_pushed_load(&w, 0, &idle, at(1100));
    let mut busy = poll_response(&[(0, 0)], 2, true);
    busy.loads[0].num_waiting_reqs = 8;
    polled_at(&monitor, &w, at(1105), busy);
    let peer = poll_response(&[(1, 0)], 2, true);
    polled_at(&monitor, &w, at(1300), peer.clone());
    monitor.apply_pushed_load(&w, 1, &idle, at(1600));
    polled_at(&monitor, &w, at(1605), peer);
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(w.runtime_state().unwrap().swap_waiting_reqs(0), 0);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_conflict_blocks_restoration_when_the_last_push_is_queued() {
    let (monitor, w) = rank_monitor("grpc://queued-conflict:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 0), at(110));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 16), at(2100));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(2500), poll_response(&[(0, 0)], 1, false));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(2600));
    polled_at(&monitor, &w, at(2605), poll_response(&[(1, 0)], 2, true));
    let report = published_report(&monitor, w.url());
    assert!(!report.loads.iter().any(|r| r.max_running_requests == 16));
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_correction_cannot_complete_a_padded_window() {
    for queued in [false, true] {
        let (monitor, w) = rank_monitor("grpc://partial-correction:9000");
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        for (rank, slots) in [(0, 16), (1, 4)] {
            monitor.apply_pushed_load(&w, rank, &rank_push(3, slots), at(100));
        }
        monitor.flush_pushed();
        polled_at(
            &monitor,
            &w,
            at(200),
            poll_response(&[(0, 0), (1, 0)], 3, true),
        );
        monitor.apply_pushed_load(&w, 2, &rank_push(3, 4), at(350));
        polled_between(
            &monitor,
            &w,
            (at(300), at(360)),
            poll_response(&[(2, 1000)], 2, true),
        );
        let before = published_report(&monitor, w.url());
        assert!(!before.lists_every_rank());
        let mut late = rank_push(3, 4).used_tokens(900);
        late.age = Duration::from_millis(90);
        monitor.apply_pushed_load(&w, 2, &late, at(400));
        if queued {
            polled_at(&monitor, &w, at(420), poll_response(&[(2, 0)], 3, true));
        } else {
            monitor.flush_pushed();
        }
        assert_ne!(w.max_running_requests(), Some(24));
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_legacy_tie_cannot_replace_a_busy_shrink() {
    let (monitor, w) = rank_monitor("grpc://legacy-replay:9000");
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), t);
    for (receipt, age) in [(1010, 100), (1015, 120), (1020, 110)] {
        let mut idle = pushed(0).with_requests(0, 0);
        idle.age = Duration::from_millis(age);
        monitor.apply_pushed_load(&w, 0, &idle, at(receipt));
    }
    let mut busy = poll_response(&[(0, 1000)], 1, false);
    busy.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1040)), busy);
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
}
