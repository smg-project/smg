use super::*;

/// Out-of-order pushes on a rank, delayed older polls, and polls spliced with
/// contradicting newer pushes all fail closed.
#[tokio::test]
async fn out_of_order_push_and_older_or_contradicting_poll_fail_closed() {
    let (registry, monitor) = build_monitor();
    let w1 = grpc_worker("grpc://ooo-push:9000", None);
    registry.register(Arc::clone(&w1)).unwrap();
    let t0 = Instant::now();

    // Newer push establishes rank 0 with width 2; delayed older push claiming
    // width 1 must not narrow or verify the report.
    monitor.apply_pushed_load(
        &w1,
        0,
        &pushed(2).dp_rank_count(2),
        t0 + Duration::from_secs(2),
    );
    let delayed = PushedRecord {
        age: Duration::from_secs(5),
        dp_rank_count: Some(1),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w1, 0, &delayed, t0 + Duration::from_secs(2));
    monitor.flush_pushed();
    let r = published_report(&monitor, w1.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Delayed older poll arriving after a newer verified width-2 poll must be
    // marked unverified and leave width 2 intact.
    let w2 = grpc_worker("grpc://older-poll:9000", None);
    registry.register(Arc::clone(&w2)).unwrap();
    let t_new = Instant::now();
    let t_old = t_new - Duration::from_secs(2);
    monitor.apply_pushed_load(&w2, 0, &pushed(1).dp_rank_count(2), t_old);
    monitor.apply_pushed_load(&w2, 1, &pushed(1).dp_rank_count(2), t_old);
    polled_at(
        &monitor,
        &w2,
        t_new,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    assert_eq!(
        published_report(&monitor, w2.url()).verified_dp_rank_count(),
        Some(2)
    );
    polled_between(
        &monitor,
        &w2,
        (t_old, t_new + Duration::from_secs(1)),
        poll_response(&[(0, 1000)], 1, false),
    );
    let r = published_report(&monitor, w2.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Poll claiming width 1 spliced with a newer pushed row attesting width 2
    // must mark the merged poll report unverified.
    let w3 = grpc_worker("grpc://splice-mismatch:9000", None);
    registry.register(Arc::clone(&w3)).unwrap();
    let t_poll = Instant::now();
    let t_push = t_poll + Duration::from_secs(1);
    monitor.apply_pushed_load(&w3, 0, &pushed(3).dp_rank_count(2), t_push);
    polled_at(&monitor, &w3, t_poll, poll_response(&[(0, 1000)], 1, false));
    let r = published_report(&monitor, w3.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Partial poll naming [rank 2] spliced with an omitted pushed row [rank 0]
    // of the same attested width 2 must still mark the merged poll unverified.
    let w4 = grpc_worker("grpc://splice-omitted:9000", None);
    registry.register(Arc::clone(&w4)).unwrap();
    let t_p4 = Instant::now();
    monitor.apply_pushed_load(
        &w4,
        0,
        &pushed(1).dp_rank_count(2),
        t_p4 + Duration::from_secs(1),
    );
    polled_at(&monitor, &w4, t_p4, poll_response(&[(2, 1000)], 2, false));
    let r = published_report(&monitor, w4.url());
    assert_eq!(r.loads.len(), 2);
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Same-width rank replacement ([0] -> [1]) departs rank 0 and bumps barrier
    // so a delayed pre-poll push from retired rank 0 cannot certify as Some(1).
    let w5 = grpc_worker("grpc://rank-replace:9000", None);
    registry.register(Arc::clone(&w5)).unwrap();
    let t_start = Instant::now();
    monitor.apply_pushed_load(&w5, 0, &pushed(1).dp_rank_count(1), t_start);
    let t_replace = t_start + Duration::from_secs(1);
    polled_at(
        &monitor,
        &w5,
        t_replace,
        poll_response(&[(1, 1000)], 1, false),
    );
    let delayed_retired = PushedRecord {
        age: Duration::from_secs(2),
        dp_rank_count: Some(1),
        ..pushed(1)
    };
    monitor.apply_pushed_load(
        &w5,
        0,
        &delayed_retired,
        t_replace + Duration::from_millis(10),
    );
    monitor.flush_pushed();
    let r = published_report(&monitor, w5.url());
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);
}

/// A legacy push inherits a positive width even if that width arrived out of order.
#[tokio::test]
async fn rank_width_keeps_explicit_evidence_after_poll_start() {
    for (prior, width) in [
        (None, 2),
        (Some(0), 2),
        (Some(2), 2),
        (Some(2), 1),
        (Some(4), 2),
    ] {
        let (monitor, w) = rank_monitor("grpc://racing-width:9000");
        let asked = Instant::now();
        let at = |ms| asked + Duration::from_millis(ms) + PUSHED_ONE_WAY_MARGIN;
        if let Some(prev) = prior {
            if prev > 0 {
                monitor.apply_pushed_load(
                    &w,
                    0,
                    &pushed(1).dp_rank_count(prev),
                    asked - Duration::from_secs(1),
                );
            }
            monitor.apply_pushed_load(&w, 0, &pushed(0).dp_rank_count(0), at(40));
        }
        let explicit = PushedRecord {
            age: Duration::from_millis(20),
            ..pushed(1).dp_rank_count(width)
        };
        monitor.apply_pushed_load(&w, 0, &explicit, at(50));
        monitor.apply_pushed_load(&w, 0, &pushed(1), at(60));
        polled_at(&monitor, &w, asked, poll_response(&[(0, 1000)], 1, false));
        for step in 0..=1 {
            if step == 1 {
                monitor.apply_pushed_load(&w, 0, &pushed(1), at(100));
                monitor.flush_pushed();
            }
            let report = published_report(&monitor, w.url());
            assert_eq!(report.dp_rank_count, width as i32, "prior={prior:?}");
            assert_eq!(report.lists_every_rank(), width == 1);
        }
    }
}

/// An idle poll-only rank stays partial until the servicer clears its marker.
#[tokio::test]
async fn rank_width_repeated_fallback_waits_for_poll_only_snapshot() {
    let (monitor, w) = rank_monitor("grpc://poll-only-placeholder:9000");
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 0, &pushed(0).dp_rank_count(0), t);
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    poll.loads[0].num_running_reqs = 1;
    for i in 1..=3 {
        poll.loads[1].is_placeholder = i != 3;
        polled_at(&monitor, &w, t + Duration::from_secs(i), poll.clone());
        assert_eq!(
            published_report(&monitor, w.url()).lists_every_rank(),
            i == 3,
            "poll {i}"
        );
    }
}

/// Legacy servicers can shrink a profiled set without certifying its width.
#[tokio::test]
async fn rank_width_profiled_legacy_polls_shrink_before_and_after_pushes() {
    for pushing in [false, true] {
        let (monitor, w) = rank_monitor("grpc://legacy-scale-down:9000");
        let t = Instant::now();
        if pushing {
            for rank in 0..4 {
                monitor.apply_pushed_load(&w, rank, &pushed(1), t);
            }
            monitor.flush_pushed();
        }
        let rows = [(0, 1000), (1, 1000), (2, 1000), (3, 1000)];
        for (i, width) in [(1, 4), (2, 2)] {
            let mut poll = poll_response(&rows[..width], width as i32, true);
            for row in &mut poll.loads {
                row.num_running_reqs = 1;
            }
            polled_at(&monitor, &w, t + Duration::from_secs(i), poll);
            let report = published_report(&monitor, w.url());
            assert_eq!(report.dp_rank_count, width as i32, "pushing={pushing}");
            assert!(report.lists_every_rank());
            assert_eq!(report.verified_dp_rank_count(), None);
        }
    }
}

/// Stale polls must still count ranks outside the returned set.
#[tokio::test]
async fn rank_width_stale_generation_floors_the_outgoing_union() {
    let (monitor, w) = rank_monitor("grpc://stale-union:9000");
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 2, &pushed(0).dp_rank_count(0), t);
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    monitor.apply_pushed_load(&w, 0, &pushed(1), asked + PUSHED_ONE_WAY_MARGIN);
    let mut reports = monitor.pushed_reports.lock();
    let file = reports.get_mut(w.url()).unwrap();
    file.samples[0].version = Some((2, 1));
    let mut poll = poll_response(&[(0, 0), (1, 0)], 2, true);
    poll.loads[1].num_running_reqs = 1;
    monitor.lay_polled(
        file,
        &mut poll,
        None,
        (asked, asked + Duration::from_secs(1)),
        Some((1, 1)),
    );
    monitor.floor_rank_count(&w, Some(file), &mut poll, 2);
    assert_eq!(poll.dp_rank_count, 3);
    assert!(!poll.lists_every_rank());
}

/// An undersized unprofiled poll cannot retire the omitted rank's identity.
#[tokio::test]
async fn rank_width_narrow_poll_keeps_omitted_ids_for_fallback() {
    let (monitor, w) = rank_monitor("grpc://narrow-verified:9000");
    let t = Instant::now();
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1).dp_rank_count(2), t);
    }
    monitor.flush_pushed();
    polled_at(
        &monitor,
        &w,
        t + Duration::from_secs(1),
        poll_response(&[(1, 0)], 1, false),
    );
    let partial = published_report(&monitor, w.url());
    assert_eq!(partial.dp_rank_count, 2);
    assert_eq!(partial.verified_dp_rank_count(), None);
    polled_at(
        &monitor,
        &w,
        t + Duration::from_secs(2),
        poll_response(&[(1, 0), (2, 0)], 2, true),
    );
    let fallback = published_report(&monitor, w.url());
    assert_eq!(fallback.dp_rank_count, 3);
    assert!(!fallback.lists_every_rank());
    polled_at(
        &monitor,
        &w,
        t + Duration::from_secs(3),
        poll_response(&[(1, 0), (2, 0)], 2, false),
    );
    let confirmed = published_report(&monitor, w.url());
    assert_eq!(confirmed.verified_dp_rank_count(), Some(2));
}

/// A retraction removes old ranks, but cannot forget pushes racing the poll.
#[tokio::test]
async fn rank_width_retraction_preserves_concurrent_rank_ids() {
    let (monitor, w) = rank_monitor("grpc://retract-retained:9000");
    let t = Instant::now();
    let record = pushed(1).dp_rank_count(2);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, t + PUSHED_ONE_WAY_MARGIN * 3);
    }
    polled_at(&monitor, &w, t, poll_response(&[], 0, false));
    {
        let reports = monitor.pushed_reports.lock();
        let file = &reports[w.url()];
        assert_eq!(file.width.coverage.observed, rank_mask(&file.report));
    }
    polled_at(
        &monitor,
        &w,
        t + Duration::from_secs(1),
        poll_response(&[(2, 0)], 2, false),
    );
    monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_secs(2));
    monitor.flush_pushed();
    let partial = published_report(&monitor, w.url());
    assert_eq!(partial.verified_dp_rank_count(), None);
    assert_eq!(partial.dp_rank_count, 3);
    monitor.apply_pushed_load(&w, 1, &record, t + Duration::from_secs(3));
    monitor.flush_pushed();
    assert_eq!(published_report(&monitor, w.url()).dp_rank_count, 2);
}

/// A pushed floor stays replaceable even after an inconsistent poll.
#[tokio::test]
async fn rank_width_contradiction_does_not_promote_an_old_push_to_a_poll() {
    let (monitor, w) = rank_monitor("grpc://stale-push-remap:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1).dp_rank_count(2), at(2));
    }
    monitor.flush_pushed();
    let delayed = PushedRecord {
        age: Duration::from_secs(2),
        ..pushed(1).dp_rank_count(4)
    };
    monitor.apply_pushed_load(&w, 0, &delayed, at(3));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(4), poll_response(&[(1, 0)], 1, false));
    assert_eq!(published_report(&monitor, w.url()).dp_rank_count, 4);
    monitor.apply_pushed_load(&w, 0, &pushed(1).dp_rank_count(2), at(5));
    monitor.flush_pushed();
    polled_at(
        &monitor,
        &w,
        at(6),
        poll_response(&[(0, 0), (2, 0)], 2, false),
    );
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
    assert!(!monitor.has_receipt(w.url(), 1));
}

/// A fallback replaces the reading while the push still corroborates membership.
#[tokio::test]
async fn rank_width_fallback_preserves_an_advertised_remap() {
    for delayed in [false, true] {
        let (monitor, w) = rank_monitor("grpc://fallback-remap:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let record = pushed(1).dp_rank_count(2);
        for rank in [2, 3, 0] {
            let initial = if delayed && rank == 0 {
                pushed(0).dp_rank_count(0)
            } else {
                record.clone()
            };
            monitor.apply_pushed_load(&w, rank, &initial, t);
        }
        monitor.flush_pushed();
        let mut fallback = poll_response(&[(0, 0), (1, 0)], 2, true);
        fallback.loads[1].is_placeholder = true;
        polled_at(&monitor, &w, at(1), fallback.clone());
        if delayed {
            let mut late = record.clone();
            late.age = Duration::from_millis(180);
            monitor.apply_pushed_load(&w, 0, &late, t + Duration::from_millis(1100));
            polled_at(&monitor, &w, at(2), fallback);
            let mut older = rank_push(1, 4);
            older.age = Duration::from_millis(1580);
            monitor.apply_pushed_load(&w, 0, &older, t + Duration::from_millis(2100));
        }
        monitor.apply_pushed_load(&w, 1, &record, at(2));
        monitor.flush_pushed();
        polled_at(
            &monitor,
            &w,
            at(3),
            poll_response(&[(0, 0), (1, 0)], 2, false),
        );
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            Some(2)
        );
        for rank in [2, 3] {
            assert!(!monitor.has_receipt(w.url(), rank));
        }
    }
}

#[tokio::test]
async fn rank_width_legacy_scale_down_retires_only_polled_bounds() {
    for explicit in [false, true] {
        let (monitor, w) = rank_monitor("grpc://legacy-window:9000");
        let t = Instant::now();
        let record = if explicit {
            pushed(1).dp_rank_count(2)
        } else {
            pushed(1)
        };
        monitor.apply_pushed_load(&w, 0, &record, t);
        monitor.flush_pushed();
        let ranks = [(0, 1000), (1, 1000)];
        for (i, n) in [(1, 2), (2, 1), (3, 1)] {
            // A verified profiled poll supersedes push evidence. An
            // unprofiled one cannot retire an independent push bound.
            let mut poll = poll_response(&ranks[..n], n as i32, n == 1);
            for row in &mut poll.loads {
                row.max_running_requests = 4;
                if explicit && n == 2 {
                    row.max_total_num_tokens = 0;
                }
            }
            polled_at(&monitor, &w, t + Duration::from_secs(i), poll);
            let expected = if explicit || n == 2 { 8 } else { 4 };
            assert_eq!(
                w.max_running_requests(),
                Some(expected),
                "poll {i}, explicit={explicit}"
            );
        }
    }
}

#[tokio::test]
async fn rank_width_legacy_shrink_rejects_a_delayed_departure() {
    let (monitor, w) = rank_monitor("grpc://legacy-retired:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let mut record = pushed(1);
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &record, t);
    monitor.flush_pushed();
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4);
    polled_at(&monitor, &w, at(1), poll.clone());
    assert_eq!(w.max_running_requests(), Some(12));
    poll.loads.truncate(1);
    poll.dp_rank_count = 1;
    poll.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2), poll.clone());
    assert_eq!(w.max_running_requests(), Some(4));
    record.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 1, &record, at(3));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    polled_at(&monitor, &w, at(4), poll);
    assert!(published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_stale_lower_bound_cannot_override_declared_membership() {
    let (registry, monitor) = build_monitor();
    let w = grpc_worker("grpc://declared-legacy:9000", Some(2));
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    for i in 0..2 {
        if i == 1 {
            let stale = PushedRecord {
                age: Duration::from_secs(2),
                ..pushed(1).dp_rank_count(1)
            };
            monitor.apply_pushed_load(&w, 0, &stale, t + Duration::from_secs(1));
        }
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &pushed(1), t + Duration::from_secs(i * 2));
        }
        monitor.flush_pushed();
        assert_eq!(published_report(&monitor, w.url()).dp_rank_count, 2);
    }
}

#[tokio::test]
async fn rank_width_retraction_keeps_pre_poll_survivors_partial() {
    let (monitor, w) = rank_monitor("grpc://legacy-retraction:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let mut record = pushed(1);
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &record, t);
    monitor.flush_pushed();
    let poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, at(1), poll);
    assert_eq!(w.max_running_requests(), Some(8));
    monitor.apply_pushed_load(&w, 0, &record, at(2) + PUSHED_ONE_WAY_MARGIN / 2);
    polled_at(&monitor, &w, at(2), poll_response(&[], 0, false));
    assert_eq!(w.max_running_requests(), Some(8));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    monitor.apply_pushed_load(&w, 0, &record, at(3));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
}

/// Neither a newer receipt nor a cold row dates a delayed measurement.
#[tokio::test]
async fn rank_width_retraction_checks_the_current_reading() {
    for placeholder in [true, false] {
        let (monitor, w) = rank_monitor("grpc://retracted-reading:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        polled_at(&monitor, &w, t, poll_response(&[], 0, false));
        let mut live = pushed(1);
        live.snapshot.max_running_requests = 4;
        if placeholder {
            let mut poll = poll_response(&[(0, 0), (1, 1000)], 2, true);
            poll.loads[0].is_placeholder = true;
            poll.loads[1].max_running_requests = 4;
            polled_at(&monitor, &w, at(1), poll);
        } else {
            monitor.apply_pushed_load(&w, 0, &live, at(1));
        }
        monitor.apply_pushed_load(&w, 1, &live, at(2));
        monitor.flush_pushed();
        let before = w.max_running_requests();
        let mut stale = pushed(1).dp_rank_count(1);
        stale.age = Duration::from_secs(5);
        stale.snapshot.max_running_requests = 16;
        monitor.apply_pushed_load(&w, 0, &stale, at(3));
        monitor.flush_pushed();
        assert_eq!(
            w.max_running_requests(),
            before,
            "placeholder={placeholder}"
        );
        assert!(!published_report(&monitor, w.url()).lists_every_rank());
        monitor.apply_pushed_load(&w, 0, &live, at(4));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test]
async fn rank_width_contradiction_keeps_the_announced_membership_bound() {
    for legacy in [false, true] {
        let (monitor, w) = rank_monitor("grpc://contradictory-window:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let mut record = rank_push(2, 4);
        let mut first = pushed(1);
        first.snapshot.max_running_requests = 4;
        if !legacy {
            first = first.dp_rank_count(2);
        }
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &first, t);
        }
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
        polled_at(&monitor, &w, at(1), poll_response(&[(2, 1000)], 2, false));
        if legacy {
            // Only the second contradiction has a positive push bound.
            monitor.apply_pushed_load(&w, 0, &record, at(2));
            monitor.flush_pushed();
            polled_at(&monitor, &w, at(3), poll_response(&[(2, 1000)], 2, false));
        }
        record.age = Duration::from_secs(5);
        monitor.apply_pushed_load(&w, 2, &record, at(4));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
        assert!(!published_report(&monitor, w.url()).lists_every_rank());
        polled_at(
            &monitor,
            &w,
            at(5),
            poll_response(&[(0, 1000), (1, 1000)], 2, false),
        );
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            Some(2)
        );
    }
}

#[tokio::test]
async fn rank_width_delayed_reading_preserves_a_newer_remap_advertisement() {
    let (monitor, w) = rank_monitor("grpc://remap-order:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let mut record = pushed(1).dp_rank_count(1);
    monitor.apply_pushed_load(&w, 1, &record, t);
    monitor.flush_pushed();
    let asked = at(1);
    monitor.apply_pushed_load(&w, 0, &record, asked + PUSHED_ONE_WAY_MARGIN * 2);
    record.age = PUSHED_ONE_WAY_MARGIN * 3;
    monitor.apply_pushed_load(&w, 0, &record, asked + PUSHED_ONE_WAY_MARGIN * 3);
    polled_at(&monitor, &w, asked, poll_response(&[(1, 0)], 1, false));
    polled_at(&monitor, &w, at(2), poll_response(&[(0, 0)], 1, false));
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(1)
    );
    assert!(!monitor.has_receipt(w.url(), 1));
}

#[tokio::test]
async fn rank_width_superseded_reading_cannot_borrow_the_remap_advertisement() {
    let (monitor, w) = rank_monitor("grpc://superseded-window:9000");
    let t = Instant::now();
    let asked = t + Duration::from_secs(1);
    let record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 1, &record, t);
    monitor.flush_pushed();
    let newer = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &newer, asked + PUSHED_ONE_WAY_MARGIN * 2);
    let mut old = pushed(1).dp_rank_count(1);
    old.age = PUSHED_ONE_WAY_MARGIN * 3;
    old.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &old, asked + PUSHED_ONE_WAY_MARGIN * 3);
    let poll = poll_with_slots(&[(1, 1000)], 1, 4);
    polled_between(
        &monitor,
        &w,
        (asked, asked + PUSHED_ONE_WAY_MARGIN * 4),
        poll,
    );
    monitor.apply_pushed_load(&w, 1, &newer, asked + Duration::from_secs(1));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    // A racing shrink constrains admission even before it can attest a remap.
    let fallback = asked + Duration::from_secs(2);
    polled_at(&monitor, &w, fallback, poll_response(&[(0, 0)], 1, false));
    old.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 0, &old, fallback + PUSHED_ONE_WAY_MARGIN * 3 / 2);
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_narrow_fallback_excludes_a_pre_poll_push() {
    let (monitor, w) = rank_monitor("grpc://narrow-fallback:9000");
    let t = Instant::now();
    let poll = poll_with_slots(&[(0, 1000)], 1, 4);
    polled_at(&monitor, &w, t, poll.clone());
    let mut record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_millis(30));
    record.age = Duration::from_millis(10);
    monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_millis(35));
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    let mut late = rank_push(2, 4);
    late.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 1, &late, asked + Duration::from_millis(5));
    polled_between(
        &monitor,
        &w,
        (asked, asked + Duration::from_millis(10)),
        poll,
    );
    monitor.apply_pushed_load(&w, 1, &late, asked + Duration::from_millis(15));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_unprofiled_attestation_limits_a_conflicting_union() {
    let (monitor, w) = rank_monitor("grpc://unprofiled-remap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_response(&[(1, 1000)], 1, false));
    let mut record = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(1000));
    monitor.flush_pushed();
    let mut legacy = pushed(1);
    legacy.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &legacy, at(1100));
    record.age = Duration::from_millis(680);
    monitor.apply_pushed_load(&w, 1, &record, at(1200));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    let poll = poll_with_slots(&[(0, 0)], 1, 4);
    polled_at(&monitor, &w, at(2000), poll);
    monitor.apply_pushed_load(&w, 1, &record.dp_rank_count(2), at(2200));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_preserves_a_pushed_floor_until_a_verified_shrink() {
    let (registry, monitor) = build_monitor();
    // Zero-capacity 1/1 poll and missing/placeholder pushes preserve an
    // undeclared worker's positive pushed floor until an authoritative shrink.
    let w_zcap = grpc_worker("grpc://zcap-floor:9000", None);
    registry.register(Arc::clone(&w_zcap)).unwrap();
    let t0 = Instant::now();
    monitor.apply_pushed_load(&w_zcap, 0, &pushed(1).dp_rank_count(2), t0);
    monitor.flush_pushed();
    polled_at(
        &monitor,
        &w_zcap,
        t0 + Duration::from_secs(1),
        poll_response(&[(0, 0)], 1, false),
    );
    let r = published_report(&monitor, w_zcap.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // Missing (`None`) and placeholder (`Some(0)`) pushes also preserve floor 2.
    monitor.apply_pushed_load(&w_zcap, 0, &pushed(1), t0 + Duration::from_secs(2));
    monitor.flush_pushed();
    let r = published_report(&monitor, w_zcap.url());
    assert_eq!(r.dp_rank_count, 2);
    assert_eq!(r.verified_dp_rank_count(), None);

    monitor.apply_pushed_load(
        &w_zcap,
        0,
        &pushed(1).dp_rank_count(0),
        t0 + Duration::from_secs(3),
    );
    monitor.flush_pushed();
    let r = published_report(&monitor, w_zcap.url());
    assert_eq!(r.dp_rank_count, 2);
    assert_eq!(r.verified_dp_rank_count(), None);

    // An explicitly unverified 1/1 poll with absolute token capacity must also
    // preserve the pushed floor of 2 (never clearing floor on untrusted/truncated polls).
    polled_at(
        &monitor,
        &w_zcap,
        t0 + Duration::from_secs(4),
        poll_response(&[(0, 1000)], 1, true),
    );
    let r = published_report(&monitor, w_zcap.url());
    assert_eq!(r.dp_rank_count, 2);
    assert!(r.dp_rank_count_unverified);
    assert_eq!(r.verified_dp_rank_count(), None);

    // A verified complete profiled 1/1 poll authoritatively shrinks and verifies as Some(1).
    polled_at(
        &monitor,
        &w_zcap,
        t0 + Duration::from_secs(5),
        poll_response(&[(0, 1000)], 1, false),
    );
    assert_eq!(
        published_report(&monitor, w_zcap.url()).verified_dp_rank_count(),
        Some(1)
    );
}

#[tokio::test]
async fn rank_width_retains_the_replaced_rows_floor_across_versions() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    // A stale-version complete 1/1 poll must preserve a replaced row's
    // floor and mark the poll response unverified.
    let w_stale = grpc_worker("grpc://stale-version-floor:9000", None);
    registry.register(Arc::clone(&w_stale)).unwrap();
    monitor.apply_pushed_load(&w_stale, 0, &pushed(1).dp_rank_count(2), t0);
    monitor.apply_pushed_load(&w_stale, 1, &pushed(1).dp_rank_count(4), t0);
    {
        let mut reports = monitor.pushed_reports.lock();
        let file = reports.get_mut(w_stale.url()).unwrap();
        file.samples[0].version = Some((2, 1));
        file.samples[1].version = Some((1, 1));
        let mut stale_poll = poll_response(&[(1, 1000)], 1, false);
        let t_stale = t0 + Duration::from_secs(1);
        let _ = monitor.lay_polled(
            file,
            &mut stale_poll,
            None,
            (t_stale, t_stale),
            Some((1, 2)),
        );
        assert!(
            stale_poll.dp_rank_count_unverified,
            "stale-version poll must be marked unverified"
        );
        assert!(
            matches!(file.samples[1].width, RowWidth::Unverified(4)),
            "stale-version complete 1/1 poll must preserve replaced rank 1's floor of 4"
        );
        assert_eq!(
            file.report.dp_rank_count, 4,
            "file dp_rank_count must keep rank 1's preserved floor of 4 independently of rank 0"
        );
        assert_eq!(file.report.verified_dp_rank_count(), None);
    }
}

#[tokio::test]
async fn rank_width_preserves_push_order_through_poll_rows() {
    let (registry, monitor) = build_monitor();
    // Poll-laid rows preserve per-rank `last_pushed_at` so a delayed older
    // push after a floor-keeping zero-capacity 1/1 poll cannot drop floor 2.
    let w_ooo = grpc_worker("grpc://poll-keeps-last-pushed:9000", None);
    registry.register(Arc::clone(&w_ooo)).unwrap();
    let t_ooo = Instant::now();
    monitor.apply_pushed_load(&w_ooo, 0, &pushed(1).dp_rank_count(2), t_ooo);
    monitor.flush_pushed();
    monitor.apply_polled_load(
        w_ooo.url(),
        &poll_response(&[(0, 0)], 1, false),
        t_ooo + Duration::from_secs(1),
    );
    let delayed_narrow = PushedRecord {
        age: Duration::from_secs(2),
        dp_rank_count: Some(1),
        ..pushed(2)
    };
    monitor.apply_pushed_load(&w_ooo, 0, &delayed_narrow, t_ooo + Duration::from_secs(1));
    monitor.flush_pushed();
    let ooo_rep = published_report(&monitor, w_ooo.url());
    assert_eq!(ooo_rep.dp_rank_count, 2);
    assert_eq!(
        ooo_rep.verified_dp_rank_count(),
        None,
        "delayed older push after floor-keeping poll must not certify narrower width"
    );
}

#[tokio::test]
async fn rank_width_dates_a_narrower_partial_poll() {
    let (registry, monitor) = build_monitor();
    // Newer partial attestation `[0]/2` after `[0]/4` advances `floor_at`
    // so a width-1 push sampled between them cannot supersede `[0]/2`.
    let w_p2 = grpc_worker("grpc://partial-4-then-2:9000", None);
    registry.register(Arc::clone(&w_p2)).unwrap();
    let tp1 = Instant::now();
    monitor.apply_polled_load(w_p2.url(), &poll_response(&[(0, 1000)], 4, false), tp1);
    let tp2 = tp1 + PUSHED_ONE_WAY_MARGIN * 6;
    monitor.apply_polled_load(w_p2.url(), &poll_response(&[(0, 1000)], 2, false), tp2);
    let mid_p2 = PushedRecord {
        age: PUSHED_ONE_WAY_MARGIN * 2,
        dp_rank_count: Some(1),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w_p2, 0, &mid_p2, tp2);
    monitor.flush_pushed();
    let p2_rep = published_report(&monitor, w_p2.url());
    assert_eq!(p2_rep.dp_rank_count, 4);
    assert_eq!(
        p2_rep.verified_dp_rank_count(),
        None,
        "delayed push between [0]/4 and [0]/2 must not supersede newer [0]/2 attestation"
    );
}

#[tokio::test]
async fn rank_width_keeps_the_floor_on_self_contradictory_polls() {
    let (registry, monitor) = build_monitor();
    // Contradictory profiled `[0, 1]/1` poll after verified 4/4 must keep
    // width floor 4 so a subsequent zero-capacity 2/2 poll stays unverified.
    for rank in [0, 2] {
        let w_contra = grpc_worker(&format!("grpc://contradiction-{rank}:9000"), None);
        registry.register(Arc::clone(&w_contra)).unwrap();
        let tc0 = Instant::now();
        monitor.apply_pushed_load(&w_contra, rank, &pushed(1).dp_rank_count(4), tc0);
        monitor.flush_pushed();
        monitor.apply_polled_load(
            w_contra.url(),
            &poll_response(&[(0, 1000), (1, 1000), (2, 1000), (3, 1000)], 4, false),
            tc0 + Duration::from_secs(1),
        );
        monitor.apply_polled_load(
            w_contra.url(),
            &poll_response(&[(0, 1000), (1, 1000)], 1, false),
            tc0 + Duration::from_secs(2),
        );
        polled_at(
            &monitor,
            &w_contra,
            tc0 + Duration::from_secs(3),
            poll_response(&[(0, 0), (1, 0)], 2, false),
        );
        let contra_rep = published_report(&monitor, w_contra.url());
        assert_eq!(contra_rep.dp_rank_count, 4);
        assert_eq!(
            contra_rep.verified_dp_rank_count(),
            None,
            "contradictory [0, 1]/1 poll must not erase verified width-4 floor"
        );
    }
}

#[tokio::test]
async fn rank_width_keeps_a_stale_placeholder_partial() {
    let (registry, monitor) = build_monitor();
    // Stale `Some(0)` placeholder within 20 ms after a 0/0 retraction
    // remains a placeholder (`1/2`, `!lists_every_rank()`).
    let w_stale_ph = grpc_worker("grpc://stale-placeholder-retract:9000", None);
    registry.register(Arc::clone(&w_stale_ph)).unwrap();
    let ts0 = Instant::now();
    monitor.apply_pushed_load(&w_stale_ph, 0, &pushed(1).dp_rank_count(1), ts0);
    monitor.flush_pushed();
    let ts_ret = ts0 + Duration::from_secs(1);
    monitor.apply_polled_load(w_stale_ph.url(), &poll_response(&[], 0, false), ts_ret);
    // Received 10 ms after retraction -> sampled 10 ms before `ts_ret` (stale).
    monitor.apply_pushed_load(
        &w_stale_ph,
        0,
        &pushed(2).dp_rank_count(0),
        ts_ret + Duration::from_millis(10),
    );
    monitor.flush_pushed();
    let stale_ph_rep = published_report(&monitor, w_stale_ph.url());
    assert_eq!(stale_ph_rep.loads.len(), 1);
    assert_eq!(stale_ph_rep.dp_rank_count, 2);
    assert!(
        !stale_ph_rep.lists_every_rank(),
        "stale Some(0) placeholder must stay partial (1/2) rather than 1/1"
    );
    assert_eq!(stale_ph_rep.verified_dp_rank_count(), None);
}

#[tokio::test]
async fn rank_width_legacy_poll_cannot_count_a_pre_swap_push() {
    let (monitor, w) = rank_monitor("grpc://legacy-stale-fallback:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    for (i, rank, slots) in [(0, 2, 16), (1, 0, 4)] {
        let mut poll = poll_with_slots(&[(rank, 1000)], 1, slots);
        poll.dp_rank_count_unverified = true;
        polled_at(&monitor, &w, at(i), poll);
    }
    assert_eq!(w.max_running_requests(), Some(4));
    let mut late = pushed(1);
    late.snapshot.max_running_requests = 16;
    late.age = Duration::from_secs(2);
    let received = at(2) + Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 2, &late, received);
    let mut poll = poll_with_slots(&[(0, 1000)], 2, 4);
    poll.dp_rank_count_unverified = true;
    polled_between(&monitor, &w, (at(2), received), poll);
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads.len(), 2);
    assert!(!report.lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(4));

    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &live, at(3));
    monitor.flush_pushed();
    // An unprofiled fallback cannot reconcile the old receipt.
    polled_at(&monitor, &w, at(4), poll_with_slots(&[(0, 0)], 1, 4));
    monitor.apply_pushed_load(&w, 0, &live, at(5));
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test]
async fn rank_width_a_legacy_listing_must_reconcile_unlisted_pushes() {
    let (monitor, w) = rank_monitor("grpc://unlisted-legacy:9000");
    let t = Instant::now();
    let at = |seconds| t + Duration::from_secs(seconds);
    let mut small = poll_with_slots(&[(0, 1000)], 1, 4);
    small.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t, small);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1));
    }
    monitor.flush_pushed();
    let mode = |s| monitor.poll_mode_for(&w, at(s), Duration::from_secs(10));
    assert_eq!(w.max_running_requests(), Some(4));
    assert_eq!(mode(2), PollMode::Fallback);
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    full.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(3), full);
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(mode(4), PollMode::Suppressed);
}

#[tokio::test]
async fn rank_width_partial_attestation_preserves_matching_advertisements() {
    for partial in [true, false] {
        let (monitor, w) = rank_monitor("grpc://partial-advertisement:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let record = rank_push(2, 4);
        for rank in [2, 3, 0] {
            monitor.apply_pushed_load(&w, rank, &record, t);
        }
        monitor.flush_pushed();
        if partial {
            polled_at(&monitor, &w, at(1), poll_response(&[(0, 0)], 2, false));
            assert!(!published_report(&monitor, w.url()).lists_every_rank());
        }
        monitor.apply_pushed_load(&w, 1, &record, at(2));
        monitor.flush_pushed();
        for i in [3, 4] {
            polled_at(
                &monitor,
                &w,
                at(i),
                poll_with_slots(&[(0, 0), (1, 0)], 2, 4),
            );
            let report = published_report(&monitor, w.url());
            assert_eq!(report.dp_rank_count, 2);
            assert!(report.lists_every_rank());
        }
        // The fallback retired 2 and 3. A delayed sample from the same
        // generation cannot contribute capacity even on a surviving ID.
        assert_eq!(w.max_running_requests(), Some(8));
        let mut late = rank_push(2, 16);
        late.age = Duration::from_millis(4500);
        monitor.apply_pushed_load(&w, 0, &late, at(5));
        monitor.flush_pushed();
        assert!(!published_report(&monitor, w.url()).lists_every_rank());
        assert_eq!(w.max_running_requests(), Some(8));
        monitor.apply_pushed_load(&w, 0, &record, at(6));
        monitor.flush_pushed();
        assert!(published_report(&monitor, w.url()).lists_every_rank());
    }
}

#[tokio::test]
async fn rank_width_an_extra_push_cannot_complete_the_original_poll_mask() {
    let (monitor, w) = rank_monitor("grpc://partial-mask:9000");
    let t = Instant::now();
    let push = rank_push(2, 4);
    let received = t + Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 1, &push, received);
    polled_between(
        &monitor,
        &w,
        (t, received),
        poll_response(&[(0, 1000)], 2, false),
    );
    let report = published_report(&monitor, w.url());
    assert_eq!(report.verified_dp_rank_count(), None);
    monitor.apply_pushed_load(&w, 0, &push, received);
    monitor.flush_pushed();
    assert!(published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_a_pre_shrink_legacy_reading_cannot_raise_capacity() {
    for (listed, fallback) in [(false, false), (true, false), (true, true)] {
        let (monitor, w) = rank_monitor("grpc://pre-shrink:9000");
        let t = Instant::now();
        let record = rank_push(2, 2);
        if listed {
            polled_at(
                &monitor,
                &w,
                t,
                poll_with_slots(&[(0, 1000), (1, 1000)], 2, 2),
            );
        } else {
            monitor.apply_pushed_load(&w, 1, &record, t);
        }
        monitor.apply_pushed_load(&w, 0, &record, t + Duration::from_millis(100));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(4));
        if fallback {
            polled_at(
                &monitor,
                &w,
                t + Duration::from_millis(500),
                poll_response(&[(0, 0)], 1, false),
            );
        }
        let asked = t + Duration::from_secs(1);
        let received = asked + Duration::from_millis(10);
        let mut late = pushed(1);
        late.age = Duration::from_millis(100);
        late.snapshot.max_running_requests = 16;
        monitor.apply_pushed_load(&w, 0, &late, received);
        polled_between(
            &monitor,
            &w,
            (asked, received),
            poll_with_slots(&[(0, 1000)], 1, 4),
        );
        assert_eq!(w.max_running_requests(), Some(4));
        let report = published_report(&monitor, w.url());
        assert!(!report.lists_every_rank() || report.loads[0].max_running_requests == 4);
        late.age = Duration::ZERO;
        late.snapshot.max_running_requests = 4;
        monitor.apply_pushed_load(&w, 0, &late, t + Duration::from_secs(2));
        monitor.flush_pushed();
        assert!(published_report(&monitor, w.url()).lists_every_rank());
    }
}

#[tokio::test]
async fn rank_width_a_rejoining_legacy_rank_needs_a_new_reading() {
    for (legacy, expanded) in [(true, false), (false, false), (false, true)] {
        let (monitor, w) = rank_monitor("grpc://rejoining-legacy:9000");
        let t = Instant::now();
        let at = |s| t + Duration::from_secs(s);
        let mut narrow = poll_with_slots(&[(0, 1000)], 1, 4);
        narrow.dp_rank_count_unverified = legacy;
        if expanded {
            let mut listing = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
            listing.dp_rank_count_unverified = true;
            polled_at(&monitor, &w, t, listing);
        } else {
            polled_at(&monitor, &w, t, narrow.clone());
        }
        narrow.dp_rank_count_unverified = false;
        let mut live = pushed(1);
        live.snapshot.max_running_requests = 4;
        let mut old = pushed(1);
        old.age = if expanded {
            Duration::from_millis(500)
        } else {
            Duration::from_secs(3)
        };
        old.snapshot.max_running_requests = 16;
        let received = at(1) + Duration::from_millis(50);
        monitor.apply_pushed_load(&w, 0, &live, received);
        monitor.apply_pushed_load(&w, 1, &old, received);
        polled_between(&monitor, &w, (at(1), received), narrow);
        let mode = monitor.poll_mode_for(&w, at(2), Duration::from_secs(10));
        if expanded {
            // The previous listing lets the merge retire the pre-shrink
            // reading immediately, without a second poll.
            let report = published_report(&monitor, w.url());
            assert!(report.lists_every_rank());
            assert_eq!(report.loads.len(), 1);
            assert_eq!(report.loads[0].dp_rank, 0);
            assert_eq!(w.max_running_requests(), Some(4));
            assert_eq!(mode, PollMode::Suppressed);
        } else {
            assert_eq!(mode, PollMode::Fallback);
        }
        polled_at(
            &monitor,
            &w,
            at(2),
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
        );
        assert_eq!(w.max_running_requests(), Some(8));
        old.age = if expanded {
            Duration::from_millis(2200)
        } else {
            Duration::from_secs(4)
        };
        monitor.apply_pushed_load(&w, 1, &old, at(3));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
        assert!(!published_report(&monitor, w.url()).lists_every_rank());
        monitor.apply_pushed_load(&w, 1, &live, at(4));
        monitor.flush_pushed();
        assert!(published_report(&monitor, w.url()).lists_every_rank());
    }
}

#[tokio::test]
async fn rank_width_fallback_must_reconcile_a_conflict_inside_the_listing() {
    let (monitor, w) = rank_monitor("grpc://legacy-in-mask:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 2),
    );
    polled_at(&monitor, &w, at(1), poll_with_slots(&[(0, 1000)], 1, 4));
    let mut expanded = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    expanded.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2), expanded);
    polled_at(&monitor, &w, at(3), poll_response(&[(0, 0)], 1, false));
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &live, at(4));
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(16));
    let mode = |s| monitor.poll_mode_for(&w, at(s), Duration::from_secs(10));
    assert_eq!(mode(5), PollMode::Fallback);
    polled_at(
        &monitor,
        &w,
        at(5),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(mode(6), PollMode::Suppressed);
}

#[tokio::test]
async fn rank_width_a_conflicting_old_listing_cannot_validate_a_splice() {
    let (monitor, w) = rank_monitor("grpc://legacy-splice:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let mut listing = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    listing.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, t, listing);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1));
    }
    monitor.flush_pushed();
    let narrow = poll_response(&[(0, 0)], 1, false);
    polled_at(&monitor, &w, at(2), narrow.clone());
    let received = at(3) + Duration::from_millis(50);
    monitor.apply_pushed_load(&w, 1, &pushed(1), received);
    polled_between(&monitor, &w, (at(3), received), narrow);
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads.len(), 2);
    assert_eq!(report.dp_rank_count, 3);
}

#[tokio::test]
async fn rank_width_a_verified_shrink_dates_the_last_unverified_expansion() {
    let (monitor, w) = rank_monitor("grpc://temporary-expansion:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let narrow = poll_with_slots(&[(0, 1000)], 1, 4);
    polled_at(&monitor, &w, t, narrow.clone());
    let mut record = pushed(1);
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &record, at(1));
    let mut expanded = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
    expanded.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2), expanded);
    assert_eq!(w.max_running_requests(), Some(16));
    polled_at(&monitor, &w, at(4), narrow);
    record.age = Duration::from_secs(2);
    record.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &record, at(5));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_a_legacy_omission_dates_a_confirmed_members_return() {
    let (monitor, w) = rank_monitor("grpc://confirmed-rejoin:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let ranks = &[(0, 1000), (1, 1000)];
    polled_at(&monitor, &w, t, poll_with_slots(ranks, 2, 16));
    let mut narrow = poll_with_slots(&[(0, 1000)], 1, 4);
    narrow.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2), narrow);
    polled_at(&monitor, &w, at(4), poll_with_slots(ranks, 2, 4));
    let mut row = pushed(1);
    row.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &row, at(5));
    row.snapshot.max_running_requests = 16;
    row.age = Duration::from_secs(4);
    monitor.apply_pushed_load(&w, 1, &row, at(5));
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_an_expanding_poll_keeps_the_new_members_own_reading() {
    let (monitor, w) = rank_monitor("grpc://racing-join:9000");
    let t = Instant::now();
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let asked = t + Duration::from_secs(1);
    let received = asked + Duration::from_millis(10);
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 1, &live, received);
    polled_between(
        &monitor,
        &w,
        (asked, received),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 1, &live, received + Duration::from_secs(1));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_mixed_poll_preserves_a_newer_engine_stall() {
    let (monitor, w) = rank_monitor("grpc://mixed-veto:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(1));
    assert_eq!(
        monitor.poll_mode_for(&w, at(2), Duration::from_secs(10)),
        PollMode::Fallback
    );
    let mut stalled = pushed(1);
    stalled.engine_silence = Some(Duration::from_secs(5));
    stalled.reports_every_step = true;
    monitor.apply_pushed_load(&w, 0, &stalled, at(3));
    assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_between(&monitor, &w, (at(2), at(4)), full.clone());
    assert_eq!(w.stall_reason(), Some(StallReason::Wedged));
    polled_at(&monitor, &w, at(5), full);
    assert_eq!(w.stall_reason(), None);
}

#[tokio::test]
async fn rank_width_an_expansion_then_shrink_uses_the_survivors_polled_capacity() {
    for (legacy, on_file) in [(true, false), (false, false), (false, true)] {
        let (monitor, w) = rank_monitor("grpc://shrink-recovery:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
        polled_at(&monitor, &w, t, full.clone());
        let mut expanded = poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4);
        expanded.dp_rank_count_unverified = legacy;
        polled_at(&monitor, &w, at(1000), expanded);
        assert_eq!(w.max_running_requests(), Some(12));
        let mut row = pushed(1);
        row.snapshot.max_running_requests = 4;
        if on_file {
            monitor.apply_pushed_load(&w, 2, &row, at(1200));
            monitor.flush_pushed();
        }
        monitor.apply_pushed_load(&w, 0, &row, at(2010));
        polled_between(&monitor, &w, (at(2000), at(2030)), full);
        monitor.apply_pushed_load(&w, 0, &row, at(3000));
        monitor.flush_pushed();
        assert_eq!(
            w.max_running_requests(),
            Some(8),
            "legacy={legacy} on_file={on_file}"
        );
    }
}

#[tokio::test]
async fn rank_width_a_join_keeps_pressure_newer_than_the_poll_reply() {
    for (waiting, usage, reply) in [(8, 0.2, 1005), (0, 0.95, 1005), (8, 0.2, 1030)] {
        let (registry, monitor) = build_monitor();
        let w = overload_worker("http://join-pressure:8000");
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
        let mut row = pushed(1).with_requests(1, waiting).token_usage(usage);
        row.snapshot.max_running_requests = 16;
        row.snapshot.num_resident_tokens = if waiting == 0 { None } else { Some(4000) };
        row.snapshot.estimated_running_prefill_tokens = (waiting > 0).then_some(32_000.);
        row.snapshot.estimated_prefill_token_rate = (waiting > 0).then_some(8_000.);
        monitor.apply_pushed_load(&w, 1, &row, at(1010));
        assert!(w.is_overloaded());
        let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
        full.loads[0].token_usage = 0.75;
        full.loads[1].num_waiting_reqs = 1;
        full.loads[1].num_resident_tokens = Some(1000);
        full.loads[1].estimated_running_prefill_tokens = Some(0.);
        full.loads[1].estimated_prefill_token_rate = Some(100.);
        polled_between(&monitor, &w, (at(1000), at(reply)), full.clone());
        assert!(w.is_overloaded());
        let report = published_report(&monitor, w.url());
        assert_eq!(report.loads[1].num_running_reqs, 1);
        assert_eq!(report.loads[1].num_total_reqs, 1 + waiting);
        assert_eq!(report.loads[1].num_waiting_reqs, waiting);
        assert_eq!(
            report.loads[1].num_resident_tokens,
            row.snapshot.num_resident_tokens
        );
        assert_eq!(
            report.loads[1].estimated_running_prefill_tokens,
            row.snapshot.estimated_running_prefill_tokens
        );
        assert_eq!(
            report.loads[1].estimated_prefill_token_rate,
            row.snapshot.estimated_prefill_token_rate
        );
        let sampled = at(1010) - PUSHED_ONE_WAY_MARGIN;
        assert_eq!(report.loads[1].sampled_at, Some(sampled));
        assert_eq!(report.sampled_at, Some(sampled));
        assert_eq!(w.max_running_requests(), Some(8));
        polled_at(&monitor, &w, at(2000), full);
        assert!(!w.is_overloaded());
    }
}

#[tokio::test]
async fn rank_width_a_matching_join_advertisement_survives_a_delayed_push() {
    let (monitor, w) = rank_monitor("grpc://join-advertisement:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let live = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 1, &live, at(1040));
    let mut delayed = live.clone();
    delayed.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 1, &delayed, at(1060));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1070)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    for rank in [2, 0] {
        monitor.apply_pushed_load(&w, rank, &live, at(1100));
    }
    monitor.flush_pushed();
    polled_at(
        &monitor,
        &w,
        at(2000),
        poll_response(&[(0, 0), (1, 0)], 2, false),
    );
    assert!(!monitor.has_receipt(w.url(), 2));
}

#[tokio::test]
async fn rank_width_a_mixed_poll_reports_waiting_on_a_poll_only_rank() {
    let (monitor, w) = rank_monitor("grpc://poll-queue:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 0), at(30));
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    full.loads[1].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (t, at(40)), full);
    // This is the queue sample used by the liveness wedge check.
    assert_eq!(w.runtime_state().unwrap().swap_waiting_reqs(0), 8);
}

#[tokio::test]
async fn rank_width_an_unconfirmed_swap_preserves_a_matching_advertisement() {
    let (monitor, w) = rank_monitor("grpc://unconfirmed-swap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let single = poll_with_slots(&[(1, 1000)], 1, 4);
    polled_at(&monitor, &w, t, single);
    for (rank, ms) in [(1, 1005), (0, 1010)] {
        monitor.apply_pushed_load(&w, rank, &rank_push(1, 4), at(ms));
    }
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_with_slots(&[(0, 1000)], 1, 4),
    );
    polled_at(&monitor, &w, at(2000), poll_response(&[(0, 0)], 1, false));
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(1)
    );
}

#[tokio::test]
async fn rank_width_a_matching_survivor_advertisement_keeps_its_numeric_floor() {
    let (monitor, w) = rank_monitor("grpc://matching-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4),
    );
    let mut row = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &row, at(1040));
    row.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 0, &row, at(1060));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1070)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    let mut legacy = poll_with_slots(&[(0, 1000)], 1, 16);
    legacy.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2000), legacy);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_conflict_can_retire_an_unlisted_departure() {
    let (monitor, w) = rank_monitor("grpc://unlisted-departure:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut row = pushed(1);
    row.snapshot.max_running_requests = 16;
    for rank in [1, 2] {
        monitor.apply_pushed_load(&w, rank, &row, t);
    }
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(500), poll_response(&[(0, 0)], 2, false));
    row.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 1, &row, at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_an_unresolved_conflict_keeps_the_survivors_floor() {
    let (monitor, w) = rank_monitor("grpc://surviving-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, t, full.clone());
    for ms in [1000, 2000] {
        monitor.apply_pushed_load(&w, 2, &pushed(1), at(ms + 5));
        if ms == 2000 {
            monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(ms + 10));
        }
        polled_between(&monitor, &w, (at(ms), at(ms + 40)), full.clone());
    }
    let mut narrow = poll_with_slots(&[(0, 1000)], 1, 16);
    narrow.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(3000), narrow);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_superseded_clear_cannot_replace_busy_pressure() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://superseded-clear:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 8), at(1040));
    let mut idle = pushed(1).with_requests(1, 0);
    idle.age = Duration::from_millis(50);
    monitor.apply_pushed_load(&w, 0, &idle, at(1060));
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    full.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1070)), full);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_late_push_does_not_reverse_the_winning_pressure() {
    for (omitted, busy) in [(true, true), (false, true), (false, false)] {
        let (registry, monitor) = build_monitor();
        let w = overload_worker("http://pressure-order:8000");
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
        );
        let mut poll = poll_with_slots(&[(0, 1000)], 1, 4);
        let idle = pushed(0).with_requests(0, 0).token_usage(0.0);
        let received = if omitted {
            poll.loads[0].num_waiting_reqs = 8;
            monitor.apply_pushed_load(&w, 1, &idle, at(1005));
            let mut late = idle;
            late.age = Duration::from_millis(100);
            monitor.apply_pushed_load(&w, 0, &late, at(1010));
            at(1030)
        } else if busy {
            let mut push = pushed(1).with_requests(1, 8);
            monitor.apply_pushed_load(&w, 0, &push, at(1010));
            push.age = Duration::from_millis(10);
            monitor.apply_pushed_load(&w, 0, &push, at(1015));
            at(1003)
        } else {
            monitor.apply_pushed_load(&w, 1, &idle, at(100));
            monitor.apply_pushed_load(&w, 0, &idle, at(1080));
            let mut late = pushed(0).token_usage(0.9);
            late.age = Duration::from_millis(60);
            monitor.apply_pushed_load(&w, 0, &late, at(1100));
            at(1110)
        };
        polled_between(&monitor, &w, (at(1000), received), poll);
        assert_eq!(w.is_overloaded(), busy, "omitted={omitted}, busy={busy}");
    }
}

#[tokio::test]
async fn rank_width_copied_counts_do_not_backdate_polled_peers() {
    let (monitor, w) = rank_monitor("grpc://pressure-date:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 1, &pushed(0), at(1010));
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[0].num_running_reqs = 1;
    polled_between(&monitor, &w, (at(1000), at(1030)), poll);
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads[0].sampled_at, Some(at(1030)));
    assert_eq!(
        report.loads[1].sampled_at,
        Some(at(1010) - PUSHED_ONE_WAY_MARGIN)
    );
}

#[tokio::test]
async fn rank_width_an_unresolved_shrink_does_not_retire_an_unrelated_rank() {
    let (monitor, w) = rank_monitor("grpc://unresolved-shrink:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let ranks = [(0, 1000), (1, 1000), (2, 1000), (3, 1000)];
    polled_at(&monitor, &w, t, poll_with_slots(&ranks, 4, 8));
    monitor.apply_pushed_load(&w, 0, &rank_push(4, 8), at(100));
    let mut row = pushed(1);
    row.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &row, at(1010));
    monitor.apply_pushed_load(&w, 3, &row, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_with_slots(&ranks[..3], 3, 4),
    );
    row.age = Duration::from_millis(1000);
    row.snapshot.max_running_requests = 8;
    monitor.apply_pushed_load(&w, 1, &row, at(2010));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2030)),
        poll_with_slots(&ranks, 4, 4),
    );
    assert_eq!(w.max_running_requests(), Some(20));
}

#[tokio::test]
async fn rank_width_late_token_counts_have_independent_clocks() {
    let (monitor, w) = rank_monitor("grpc://late-counts:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms) + PUSHED_ONE_WAY_MARGIN;
    monitor.apply_pushed_load(&w, 0, &pushed(1).used_tokens(100).total_tokens(1000), at(0));
    monitor.apply_pushed_load(&w, 0, &pushed(2).total_tokens(2000), at(100));
    let mut late = pushed(7).used_tokens(900).total_tokens(1500);
    late.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 0, &late, at(120));
    monitor.flush_pushed();
    let check = |age| {
        let report = published_report(&monitor, w.url());
        let row = &report.loads[0];
        assert_eq!(row.num_running_reqs, 2);
        assert_eq!((row.num_used_tokens, row.max_total_num_tokens), (900, 2000));
        assert_eq!(row.kept_used_tokens_age_ms, Some(age));
    };
    check(40);
    assert!(published_report(&monitor, w.url()).lists_every_rank());
    let mut cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(4000);
    cold.age = Duration::from_millis(50);
    monitor.apply_pushed_load(&w, 0, &cold, at(130));
    monitor.flush_pushed();
    check(40);
    monitor.apply_pushed_load(&w, 0, &pushed(2), at(150));
    monitor.flush_pushed();
    check(90);
    let mut total = pushed(7).total_tokens(3000);
    total.age = Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 0, &total, at(160));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.max_total_num_tokens, 3000);
    assert_eq!(row.kept_total_tokens_age_ms, Some(20));
    assert_eq!(row.kept_used_tokens_age_ms, Some(90));
}

#[tokio::test]
async fn rank_width_expansion_keeps_the_current_measurement_after_a_late_repeat() {
    let (monitor, w) = rank_monitor("grpc://late-expansion:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    let mut row = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 1, &row, at(1080));
    row.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 1, &row, at(1100));
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[1].max_running_requests = 16;
    polled_between(&monitor, &w, (at(1000), at(1050)), poll);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_first_complete_departure_dates_the_survivor() {
    let (monitor, w) = rank_monitor("grpc://first-departure:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 2, 4));
    let mut row = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 1, &row, at(900));
    monitor.flush_pushed();
    row.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 1, &row, at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_with_slots(&[(0, 1000)], 1, 4),
    );
    let mut late = pushed(1);
    late.age = Duration::from_millis(100);
    late.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &late, at(1040));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test]
async fn rank_width_first_complete_remap_dates_survivors_even_at_the_same_width() {
    let (monitor, w) = rank_monitor("grpc://partial-remap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let row = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 1, &row, at(100));
    polled_at(&monitor, &w, at(500), poll_with_slots(&[(1, 1000)], 2, 4));
    let mut older = row;
    older.age = Duration::from_millis(1000);
    monitor.apply_pushed_load(&w, 1, &older, at(1010));
    let mut legacy = pushed(1);
    legacy.age = Duration::from_millis(100);
    legacy.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &legacy, at(1020));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_removed_ranks_older_push_cannot_vote() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://retired-pressure:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(500));
    polled_at(&monitor, &w, at(700), poll_with_slots(&[(1, 1000)], 2, 4));
    let mut older = rank_push(2, 4);
    older.age = Duration::from_millis(700);
    monitor.apply_pushed_load(&w, 1, &older, at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1030)),
        poll_with_slots(&[(0, 1000)], 1, 4),
    );
    assert!(!monitor.has_receipt(w.url(), 1));
    older.age = Duration::from_millis(800);
    monitor.apply_pushed_load(&w, 1, &older.with_requests(1, 8), at(1040));
    assert!(!w.is_overloaded());
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4).with_requests(1, 0), at(1100));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_rejected_push_cannot_backdate_a_polled_report() {
    let (monitor, w) = rank_monitor("grpc://late-idle:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut idle = rank_push(1, 4).with_requests(0, 0);
    monitor.apply_pushed_load(&w, 0, &idle, at(120));
    let mut poll = poll_with_slots(&[(0, 1000)], 1, 4);
    poll.loads[0].num_running_reqs = 1;
    polled_at(&monitor, &w, at(1200), poll);
    idle.age = Duration::from_millis(1200);
    monitor.apply_pushed_load(&w, 0, &idle, at(1300));
    monitor.flush_pushed();
    let published = published_report(&monitor, w.url());
    assert_eq!(published.loads[0].num_running_reqs, 1);
    assert_eq!(published.sampled_at, Some(at(1200)));
    polled_at(&monitor, &w, at(2200), poll_response(&[], 1, false));
    idle.age = Duration::from_millis(2200);
    monitor.apply_pushed_load(&w, 0, &idle, at(2300));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).sampled_at,
        Some(at(1200))
    );
}

#[tokio::test]
async fn rank_width_corroboration_uses_the_current_limits_and_counts() {
    for slots in [0, 4] {
        let (monitor, w) = rank_monitor("grpc://joining-counts:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
        monitor.apply_pushed_load(&w, 1, &rank_push(2, slots), at(1080));
        let mut late = rank_push(2, slots).used_tokens(900).total_tokens(2000);
        late.age = Duration::from_millis(180);
        monitor.apply_pushed_load(&w, 1, &late, at(1100));
        let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
        poll.loads[1].num_used_tokens = 100;
        polled_between(&monitor, &w, (at(1000), at(1110)), poll);
        assert_eq!(w.max_running_requests(), Some(8));
        let report = published_report(&monitor, w.url());
        assert_eq!(report.loads[1].num_used_tokens, 100);
        assert_eq!(report.loads[1].max_total_num_tokens, 1000);
        monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1300));
        monitor.flush_pushed();
        let report = published_report(&monitor, w.url());
        // Keep the first published date, even when the poll that supplied
        // these counts finished after the retained pressure was sampled.
        assert_eq!(report.loads[0].kept_used_tokens_age_ms, Some(220));
        assert_eq!(report.loads[0].kept_total_tokens_age_ms, Some(220));
    }
}

#[tokio::test]
async fn rank_width_the_first_shrink_keeps_a_busy_survivor() {
    let (monitor, w) = rank_monitor("grpc://first-shrink:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 2, 4));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(900));
    let mut late = pushed(1).with_requests(1, 0);
    late.age = Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 0, &late, at(1012));
    let mut full = poll_with_slots(&[(0, 1000)], 1, 4);
    full.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1030)), full);
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
}

#[tokio::test]
async fn rank_width_a_partial_listing_can_supply_the_only_departure_evidence() {
    let (monitor, w) = rank_monitor("grpc://poll-only-member:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 8));
    polled_at(&monitor, &w, at(500), poll_with_slots(&[(1, 1000)], 2, 4));
    let mut late = pushed(1);
    late.snapshot.max_running_requests = 16;
    late.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 0, &late, at(1010));
    monitor.apply_pushed_load(&w, 2, &rank_push(2, 0), at(1040));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1060)),
        poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_retired_repeat_cannot_date_members_twice() {
    let (monitor, w) = rank_monitor("grpc://repeat-retirement:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let ranks = [(0, 1000), (1, 1000), (2, 1000)];
    polled_at(&monitor, &w, t, poll_with_slots(&ranks, 3, 8));
    polled_at(&monitor, &w, at(500), poll_with_slots(&ranks[..2], 2, 8));
    let mut late = rank_push(3, 4);
    late.age = Duration::from_millis(400);
    monitor.apply_pushed_load(&w, 2, &late, at(700));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1010));
    let mut poll = poll_with_slots(&ranks[..2], 2, 4);
    poll.loads[0].max_running_requests = 0;
    polled_between(&monitor, &w, (at(1000), at(1030)), poll);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_busy_push_just_after_a_join_still_votes() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://fresh-after-join:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1005)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 1, &pushed(1).with_requests(1, 8), at(1010));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_retired_push_cannot_hide_a_busy_survivor() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://busy-survivor:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(3, 4), at(100));
    let mut busy = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    busy.loads[0].num_waiting_reqs = 8;
    polled_at(&monitor, &w, at(1200), busy.clone());
    let mut late = rank_push(2, 4).with_requests(1, 8);
    late.age = Duration::from_millis(1500);
    monitor.apply_pushed_load(&w, 0, &late, at(2020));
    polled_between(&monitor, &w, (at(2000), at(2030)), busy);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_an_unprofiled_listing_dates_a_survivor_before_splicing() {
    let (monitor, w) = rank_monitor("grpc://unprofiled-remap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    polled_at(&monitor, &w, at(500), poll_with_slots(&[(1, 1000)], 2, 4));
    monitor.apply_pushed_load(&w, 2, &rank_push(3, 4), at(900));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1060)),
        poll_with_slots(&[(0, 0), (2, 0)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 2, &rank_push(2, 4), at(1200));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_delayed_count_must_postdate_the_poll_that_measured_it() {
    let (monitor, w) = rank_monitor("grpc://token-order:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 8));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1080));
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[1].num_used_tokens = 100;
    polled_between(&monitor, &w, (at(1000), at(1300)), poll);
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1350));
    let mut late = rank_push(2, 4).used_tokens(900);
    late.age = Duration::from_millis(280);
    monitor.apply_pushed_load(&w, 1, &late, at(1400));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads[0].num_used_tokens, 100);
    assert_eq!(report.loads[0].kept_used_tokens_age_ms, Some(270));
}

#[tokio::test]
async fn rank_width_a_retired_id_cannot_suppress_remap_recovery() {
    let (monitor, w) = rank_monitor("grpc://retired-recovery:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 8));
    monitor.apply_pushed_load(&w, 1, &rank_push(1, 4), at(1100));
    let mut old = rank_push(1, 4);
    old.age = Duration::from_millis(500);
    monitor.apply_pushed_load(&w, 0, &old, at(1200));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(1300), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test]
async fn rank_width_a_retired_first_receipt_cannot_replace_a_busy_poll() {
    for age in [4, 500] {
        let (registry, monitor) = build_monitor();
        let w = overload_worker("http://first-retired:9000");
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 3, 4),
        );
        let mut one = poll_with_slots(&[(0, 1000)], 1, 4);
        polled_between(&monitor, &w, (at(1000), at(1012)), one.clone());
        // Even a sample just inside the next RPC's transport margin
        // predates the join reply and cannot supply the poll's pressure.
        let mut old = rank_push(1, 4).with_requests(1, 0);
        old.age = Duration::from_millis(age);
        monitor.apply_pushed_load(&w, 0, &old, at(1013));
        one.loads[0].num_waiting_reqs = 8;
        polled_between(&monitor, &w, (at(1001), at(1060)), one);
        assert!(w.is_overloaded());
    }
}

#[tokio::test]
async fn rank_width_copied_pressure_dates_counts_at_first_publication() {
    let (monitor, w) = rank_monitor("grpc://dated-pressure:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 3, 4),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1010));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1300)),
        poll_with_slots(&[(0, 1000)], 1, 4),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1420));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).loads[0].kept_used_tokens_age_ms,
        Some(410)
    );
}

#[tokio::test]
async fn rank_width_a_replay_keeps_the_partial_poll_timestamp() {
    for first_full in [false, true] {
        let (monitor, w) = rank_monitor("grpc://partial-replay:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(100));
        }
        monitor.flush_pushed();
        if first_full {
            polled_at(
                &monitor,
                &w,
                at(1200),
                poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
            );
        }
        let mut partial = poll_with_slots(&[(0, 1000)], 2, 4);
        partial.loads[0].num_running_reqs = 1;
        polled_at(&monitor, &w, at(2200), partial);
        let mut old = rank_push(2, 4);
        old.age = Duration::from_millis(2200);
        monitor.apply_pushed_load(&w, 0, &old, at(2300));
        monitor.flush_pushed();
        assert_eq!(
            published_report(&monitor, w.url()).sampled_at,
            Some(at(2200))
        );
    }
}

#[tokio::test]
async fn rank_width_rejected_pressure_preserves_polled_slots() {
    let (monitor, w) = rank_monitor("grpc://polled-slots:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 8), at(100));
    }
    monitor.flush_pushed();
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[1].max_running_requests = 0;
    polled_at(&monitor, &w, at(1200), poll);
    let mut late = rank_push(2, 4);
    late.age = Duration::from_millis(780);
    monitor.apply_pushed_load(&w, 0, &late, at(1300));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1400));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_conflicting_shrink_does_not_retire_the_survivor() {
    for (slots, limit, offset, duration, age) in
        [(4, 0, 10, 5, 100), (4, 0, 10, 5, 0), (0, 4, 40, 50, 0)]
    {
        let (monitor, w) = rank_monitor("grpc://provisional-shrink:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
        full.dp_rank_count_unverified = true;
        polled_at(&monitor, &w, t, full);
        let mut row = pushed(1);
        row.snapshot.max_running_requests = slots;
        row.age = Duration::from_millis(age);
        monitor.apply_pushed_load(&w, 0, &row, at(1000 + offset));
        let mut reply = poll_with_slots(&[(0, 0)], 1, limit);
        reply.loads[0].num_waiting_reqs = 8;
        polled_between(&monitor, &w, (at(1000), at(1000 + duration)), reply);
        if age > 0 {
            assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
            continue;
        }
        row.snapshot.max_running_requests = 4;
        monitor.apply_pushed_load(&w, 1, &row, at(1100));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test]
async fn rank_width_a_polled_placeholder_supplies_only_handshake_capacity() {
    let (monitor, w) = rank_monitor("grpc://polled-handshake:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), t);
    let mut poll = poll_with_slots(&[(0, 1000)], 1, 4);
    poll.loads[0].is_placeholder = true;
    polled_between(&monitor, &w, (at(500), at(800)), poll);
    let mut early = rank_push(1, 4);
    early.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 0, &early, at(820));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(850));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.kept_used_tokens_age_ms, None);
    assert_eq!(row.kept_total_tokens_age_ms, Some(230));
}

#[tokio::test]
async fn rank_width_a_late_matching_advertisement_still_sets_a_floor() {
    let (monitor, w) = rank_monitor("grpc://late-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(0).dp_rank_count(0), t);
    polled_at(
        &monitor,
        &w,
        at(1000),
        poll_with_slots(&[(0, 0), (1, 0)], 2, 4),
    );
    let mut late = rank_push(2, 4);
    late.age = Duration::from_millis(180);
    monitor.apply_pushed_load(&w, 0, &late, at(1100));
    let mut one = poll_with_slots(&[(0, 1000)], 1, 16);
    one.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(2000), one);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_rejected_receipt_keeps_poll_only_queues() {
    let (monitor, w) = rank_monitor("grpc://poll-only-queue:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(3, 4).with_requests(0, 0), at(100));
    }
    monitor.flush_pushed();
    let mut poll = poll_with_slots(&[(0, 1000), (2, 1000)], 3, 4);
    poll.loads[1].num_waiting_reqs = 1;
    poll.loads[1].num_waiting_uncached_tokens = 10000;
    polled_at(&monitor, &w, at(1200), poll);
    let mut replay = rank_push(3, 4);
    replay.age = Duration::from_millis(1200);
    monitor.apply_pushed_load(&w, 0, &replay, at(1300));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads[1].dp_rank, 2);
    assert_eq!(report.loads[1].num_waiting_uncached_tokens, 10000);
}

fn observed(sampled_at: Instant) -> LoadObservation {
    LoadObservation {
        sampled_at,
        revision: 0,
    }
}

fn direct_monitor() -> (Arc<WorkerMonitor>, Arc<dyn Worker>) {
    let (registry, monitor) = build_monitor();
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31002")
            .connection_mode(ConnectionMode::Zmq)
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: Some(0.8),
            })
            .runtime_type(RuntimeType::TokenSpeed)
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).unwrap();
    (monitor, w)
}

#[tokio::test]
async fn rank_width_zmq_orders_observations_across_a_cache_read() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |us| t + Duration::from_micros(us);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), t);
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 0)], 1, false);
    poll.loads[0].sampled_at = Some(at(60000));
    poll.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(55000), at(61000)), poll);
    for (us, waiting, expected) in [(59000, 0, 8), (60400, 9, 9)] {
        let row = common::EngineLoad {
            waiting_requests: waiting,
            dp_rank_count: Some(1),
            age_ms: 2,
            ..Default::default()
        };
        crate::kv_events::PushedLoadSink::push_observation(
            Arc::clone(&monitor),
            &w,
            0,
            &row,
            at(61500),
            observed(at(us)),
        );
        monitor.flush_pushed();
        let report = published_report(&monitor, w.url());
        assert_eq!(report.loads[0].num_waiting_reqs, expected);
        assert_eq!(report.loads[0].sampled_at, Some(at(us.max(60000))));
    }
}

#[tokio::test]
async fn rank_width_zmq_replay_cannot_redate_a_mixed_report() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
    }
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 0), (1, 0)], 2, false);
    poll.sampled_at = Some(at(50));
    poll.loads[0].sampled_at = Some(at(60));
    poll.loads[1].sampled_at = Some(at(50));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(90));
    polled_between(&monitor, &w, (at(80), at(95)), poll);
    assert_eq!(published_report(&monitor, w.url()).sampled_at, Some(at(50)));
    let mut replay = rank_push(2, 4);
    replay.age = Duration::from_millis(51);
    monitor.apply_pushed_load(&w, 1, &replay, at(100));
    monitor.flush_pushed();
    assert_eq!(published_report(&monitor, w.url()).sampled_at, Some(at(50)));
}

#[tokio::test]
async fn rank_width_zmq_cache_does_not_need_token_capacity_to_name_ranks() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
    }
    monitor.flush_pushed();
    polled_at(
        &monitor,
        &w,
        t + Duration::from_secs(1),
        poll_response(&[(0, 0), (1, 0)], 2, false),
    );
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
}

#[tokio::test]
async fn rank_width_a_complete_zmq_cache_can_replace_a_wider_connection() {
    for pushed_before in [false, true] {
        let (monitor, w) = direct_monitor();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        if pushed_before {
            for rank in [0, 1] {
                monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
            }
            monitor.flush_pushed();
        }
        polled_at(&monitor, &w, at(1000), poll_response(&[(0, 0)], 2, true));
        polled_at(&monitor, &w, at(2000), poll_response(&[(0, 0)], 1, true));
        let incomplete = published_report(&monitor, w.url());
        assert_eq!(incomplete.dp_rank_count, 2);
        assert_eq!(incomplete.verified_dp_rank_count(), None);
        polled_at(&monitor, &w, at(3000), poll_response(&[(0, 0)], 1, false));
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            Some(1)
        );
        monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(3100));
        monitor.flush_pushed();
        assert_eq!(published_report(&monitor, w.url()).loads.len(), 1);
    }
}

#[tokio::test]
async fn rank_width_the_native_stream_cannot_vote_twice_on_a_cached_reading() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let idle = rank_push(2, 4).with_requests(0, 0);
    monitor.apply_pushed_load(&w, 0, &idle, t);
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 0), (1, 0)], 2, false);
    poll.sampled_at = Some(at(190));
    poll.loads[0].sampled_at = Some(at(190));
    poll.loads[1].sampled_at = Some(at(195));
    poll.loads[1].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(200), at(210)), poll);
    assert!(w.is_overloaded());
    let before = monitor.load_snapshot();
    monitor.apply_load_observation(&w, 0, &idle, at(220), Some(observed(at(190))));
    monitor.flush_pushed();
    assert!(w.is_overloaded());
    assert!(Arc::ptr_eq(&before, &monitor.load_snapshot()));
    let busy = rank_push(2, 4).with_requests(0, 8);
    monitor.apply_load_observation(&w, 1, &busy, at(230), Some(observed(at(195))));
    assert!(w.is_overloaded());
    monitor.apply_load_observation(&w, 0, &idle, at(240), Some(observed(at(235))));
    monitor.flush_pushed();
    assert!(w.is_overloaded());
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
}

#[tokio::test]
async fn rank_width_zmq_cache_cancellation_survives_queued_push() {
    for seeded in [false, true] {
        for (delivery, measured) in [
            (155, 99),
            (155, 100),
            (155, 101),
            (170, 99),
            (170, 100),
            (170, 101),
        ] {
            let (monitor, w) = direct_monitor();
            let t = Instant::now();
            let at = |ms| t + Duration::from_millis(ms);
            let busy = rank_push(1, 4).with_requests(0, 8);
            if seeded {
                monitor.apply_pushed_load(&w, 0, &busy, t);
                monitor.flush_pushed();
            }
            let mut poll = poll_response(&[(0, 0)], 1, false);
            poll.loads[0].sampled_at = Some(at(100));
            poll.sampled_at = Some(at(100));
            let deliver = || {
                monitor.apply_load_observation(
                    &w,
                    0,
                    &busy,
                    at(delivery),
                    Some(observed(at(measured))),
                );
            };
            if delivery < 160 {
                deliver();
            }
            polled_between(&monitor, &w, (at(150), at(160)), poll);
            if delivery > 160 {
                deliver();
            }
            monitor.flush_pushed();
            let newer = measured > 100;
            assert_eq!(
                w.is_overloaded(),
                newer,
                "seeded={seeded} delivery={delivery} sample={measured}"
            );
            assert_eq!(
                published_report(&monitor, w.url()).total_waiting_reqs(),
                if newer { 8 } else { 0 }
            );
        }
    }
}

#[tokio::test]
async fn rank_width_zmq_dates_only_surviving_cache_rows() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
    }
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 0), (1, 0)], 2, false);
    poll.sampled_at = Some(at(50));
    poll.loads[0].sampled_at = Some(at(50));
    poll.loads[1].sampled_at = Some(at(92));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(90));
    polled_between(&monitor, &w, (at(80), at(95)), poll);
    assert_eq!(published_report(&monitor, w.url()).sampled_at, Some(at(90)));
    let mut replay = rank_push(2, 4);
    replay.age = Duration::from_millis(51);
    monitor.apply_pushed_load(&w, 1, &replay, at(100));
    monitor.flush_pushed();
    assert_eq!(published_report(&monitor, w.url()).sampled_at, Some(at(90)));
}

#[tokio::test]
async fn rank_width_a_replayed_receipt_cannot_outlive_a_cache_refresh() {
    for listed in [true, false] {
        let (monitor, w) = direct_monitor();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let busy = rank_push(1, 4).with_requests(0, 8);
        let observe =
            |ms| monitor.apply_load_observation(&w, 0, &busy, at(ms), Some(observed(at(100))));
        observe(110);
        let mut first = poll_response(&[(0, 0)], 1, false);
        first.loads[0].sampled_at = Some(at(100));
        first.loads[0].num_waiting_reqs = 8;
        polled_between(&monitor, &w, (at(150), at(160)), first);
        assert!(w.is_overloaded());
        observe(170);
        // The receipt is recent, but only the older cache row was accepted.
        // Either an idle refresh or a new connection can retire it.
        let mut idle = poll_response(&[(i32::from(!listed), 0)], 1, false);
        idle.loads[0].sampled_at = Some(at(166));
        polled_between(&monitor, &w, (at(165), at(175)), idle);
        assert!(!w.is_overloaded());
        assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 0);
    }
}

#[tokio::test]
async fn rank_width_a_native_clear_wins_a_tie_in_both_orders() {
    for delivered in [155, 170] {
        let (monitor, w) = direct_monitor();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut poll = poll_response(&[(0, 0)], 1, false);
        poll.loads[0].sampled_at = Some(at(100));
        poll.loads[0].num_waiting_reqs = 8;
        let idle = rank_push(1, 4).with_requests(0, 0);
        let clear =
            || monitor.apply_load_observation(&w, 0, &idle, at(delivered), Some(observed(at(100))));
        if delivered < 160 {
            clear();
        }
        polled_between(&monitor, &w, (at(150), at(160)), poll);
        if delivered > 160 {
            assert!(w.is_overloaded());
            clear();
        }
        monitor.flush_pushed();
        assert!(!w.is_overloaded());
        assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 0);
    }
}

#[tokio::test]
async fn rank_width_a_surviving_native_rank_can_advance_before_the_shrink_poll() {
    for delivered in [115, 105] {
        let (monitor, w) = direct_monitor();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
        }
        monitor.flush_pushed();
        let mut poll = poll_response(&[(0, 0)], 1, false);
        poll.loads[0].sampled_at = Some(at(90));
        poll.sampled_at = Some(at(90));
        let busy = rank_push(1, 4).with_requests(0, 8);
        let deliver =
            || monitor.apply_load_observation(&w, 0, &busy, at(delivered), Some(observed(at(99))));
        if delivered < 110 {
            deliver();
        }
        polled_between(&monitor, &w, (at(100), at(110)), poll);
        if delivered > 110 {
            deliver();
        }
        monitor.flush_pushed();
        assert!(w.is_overloaded(), "delivery at {delivered}");
        let report = published_report(&monitor, w.url());
        assert_eq!(report.total_waiting_reqs(), 8);
        assert_eq!(report.sampled_at, Some(at(99)), "delivery at {delivered}");
        assert_eq!(
            report.verified_dp_rank_count(),
            Some(1),
            "delivery at {delivered}"
        );
    }
}

#[tokio::test]
async fn rank_width_a_replacement_can_report_the_same_native_sample() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let busy = rank_push(1, 4).with_requests(0, 8);
    monitor.apply_load_observation(&w, 0, &busy, t, Some(observed(t)));
    monitor.flush_pushed();
    let registry = &monitor.worker_registry;
    let id = registry.get_id_by_url(w.url()).unwrap();
    let next: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(w.url())
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::TokenSpeed)
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: None,
            })
            .build(),
    );
    next.set_status(WorkerStatus::Ready);
    assert!(registry.replace(&id, Arc::clone(&next)));
    monitor.apply_load_observation(
        &next,
        0,
        &busy,
        t + Duration::from_millis(10),
        Some(observed(t)),
    );
    monitor.flush_pushed();
    assert!(next.is_overloaded());
    assert!(monitor.load_snapshot().report_for_worker(&next).is_some());
}

/// A queued clear reaches the wedge detector before the next flush.
#[tokio::test]
async fn rank_width_a_peer_replay_uses_the_unpublished_queue_for_liveness() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let busy = rank_push(2, 4).with_requests(0, 8);
    let idle = rank_push(2, 4).with_requests(0, 0);
    monitor.apply_load_observation(&w, 0, &busy, at(10), Some(observed(t)));
    monitor.apply_load_observation(&w, 1, &idle, at(20), Some(observed(t)));
    monitor.flush_pushed();
    monitor.apply_load_observation(&w, 0, &idle, at(30), Some(observed(at(25))));
    monitor.apply_load_observation(&w, 1, &idle, at(40), Some(observed(t)));
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
    assert_eq!(w.runtime_state().unwrap().swap_waiting_reqs(0), 0);
}

#[tokio::test]
async fn rank_width_a_native_clear_keeps_the_peer_dispatch_cutoff() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut poll = poll_response(&[(0, 0), (1, 0)], 2, false);
    poll.loads[0].sampled_at = Some(at(50));
    poll.loads[1].sampled_at = Some(at(100));
    poll.loads[1].num_waiting_reqs = 8;
    poll.sampled_at = Some(at(50));
    polled_at(&monitor, &w, at(150), poll);
    let idle = rank_push(2, 4).with_requests(0, 0);
    monitor.apply_load_observation(&w, 1, &idle, at(160), Some(observed(at(100))));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    assert_eq!(report.total_waiting_reqs(), 0);
    assert_eq!(report.sampled_at, Some(at(50)));
}

#[tokio::test]
async fn rank_width_native_liveness_ignores_omitted_waiters() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let busy = rank_push(2, 4).with_requests(0, 8);
    monitor.apply_load_observation(&w, 1, &busy, at(10), Some(observed(t)));
    monitor.flush_pushed();
    let mut reply = poll_response(&[(0, 0)], 2, true);
    reply.loads[0].sampled_at = Some(at(100));
    polled_at(&monitor, &w, at(150), reply);
    let idle = rank_push(2, 4).with_requests(0, 0);
    for (received, sampled) in [(160, 100), (210, 200)] {
        monitor.apply_load_observation(&w, 0, &idle, at(received), Some(observed(at(sampled))));
        assert_eq!(
            w.runtime_state().unwrap().swap_waiting_reqs(0),
            0,
            "sample at {sampled}"
        );
    }
}

#[tokio::test]
async fn rank_width_a_pinned_reconnect_restores_the_native_cache_row() {
    let (registry, monitor) = build_monitor();
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31005")
            .connection_mode(ConnectionMode::Zmq)
            .dp_config(1, 2)
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: Some(0.8),
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let busy = rank_push(2, 4).with_requests(0, 8);
    monitor.apply_load_observation(&w, 1, &busy, at(10), Some(observed(t)));
    monitor.flush_pushed();
    polled_at(&monitor, &w, at(50), WorkerLoadResponse::default());
    let mut poll = poll_response(&[(1, 0)], 1, false);
    poll.loads[0].sampled_at = Some(at(100));
    polled_at(&monitor, &w, at(150), poll);
    monitor.apply_load_observation(&w, 1, &busy, at(160), Some(observed(at(100))));
    monitor.flush_pushed();
    assert!(!w.is_overloaded());
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 0);

    // A replacement cache may have been sampled just before the empty poll.
    for (empty, early, busy_kv) in [(200, false, false), (400, true, false), (600, true, true)] {
        polled_at(&monitor, &w, at(empty), WorkerLoadResponse::default());
        let mut poll = poll_response(&[(1, 0)], 1, false);
        poll.loads[0].num_waiting_reqs = 8;
        poll.loads[0].sampled_at = Some(at(empty - 1));
        let clear = || {
            monitor.apply_load_observation(
                &w,
                1,
                &rank_push(2, 4)
                    .with_requests(0, 0)
                    .token_usage(if busy_kv { 0.9 } else { 0.2 }),
                at(empty + if early { 40 } else { 60 }),
                Some(LoadObservation {
                    sampled_at: at(empty - 1),
                    revision: 1,
                }),
            );
        };
        if early {
            clear();
            monitor.flush_pushed();
            assert!(monitor.load_state.snapshot().get(w.url()).is_none());
        }
        polled_at(&monitor, &w, at(empty + 50), poll);
        if !early {
            assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
            clear();
        }
        monitor.flush_pushed();
        assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 0);
        assert_eq!(w.is_overloaded(), busy_kv);
    }
}

#[tokio::test]
async fn rank_width_a_native_admission_can_revoke_idle_kv_without_a_new_sample() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut poll = poll_response(&[(0, 0)], 1, false);
    poll.loads[0].sampled_at = Some(at(100));
    poll.loads[0].token_usage = 0.9;
    poll.loads[0].active_token_usage = Some(0.);
    let live = rank_push(1, 4).with_requests(0, 0).token_usage(0.9);
    monitor.apply_load_observation(
        &w,
        0,
        &live,
        at(155),
        Some(LoadObservation {
            sampled_at: at(100),
            revision: 1,
        }),
    );
    assert!(w.is_overloaded());
    polled_between(&monitor, &w, (at(150), at(160)), poll);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_second_cache_read_cannot_reverse_a_survivors_clear() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
    }
    monitor.flush_pushed();
    let mut poll = poll_response(&[(0, 0)], 1, false);
    poll.loads[0].num_waiting_reqs = 8;
    poll.loads[0].sampled_at = Some(at(90));
    poll.sampled_at = Some(at(90));
    polled_at(&monitor, &w, at(100), poll.clone());
    assert!(w.is_overloaded());
    let idle = rank_push(1, 4).with_requests(0, 0);
    monitor.apply_load_observation(
        &w,
        0,
        &idle,
        at(130),
        Some(LoadObservation {
            sampled_at: at(90),
            revision: 1,
        }),
    );
    assert!(!w.is_overloaded());
    polled_between(&monitor, &w, (at(120), at(140)), poll);
    assert!(!w.is_overloaded());
    let report = published_report(&monitor, w.url());
    assert_eq!(report.total_waiting_reqs(), 0);
    assert_eq!(report.verified_dp_rank_count(), Some(1));
}

#[tokio::test]
async fn rank_width_excluded_native_peers_do_not_verify_a_reconnected_rank() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let idle = rank_push(2, 4).with_requests(0, 0);
    for rank in [0, 1] {
        monitor.apply_load_observation(&w, rank, &idle, t, Some(observed(t)));
    }
    monitor.flush_pushed();
    let mut full = poll_response(&[(0, 0), (1, 0)], 2, false);
    for row in &mut full.loads {
        row.sampled_at = Some(at(50));
    }
    full.loads[1].num_waiting_reqs = 8;
    polled_at(&monitor, &w, at(60), full);
    let mut partial = poll_response(&[(0, 0)], 2, true);
    partial.loads[0].sampled_at = Some(at(100));
    polled_at(&monitor, &w, at(110), partial);
    monitor.apply_load_observation(&w, 0, &idle, at(160), Some(observed(at(150))));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    assert_eq!(report.total_waiting_reqs(), 0);
    assert_eq!(report.sampled_at, Some(at(150)));
    assert_eq!(report.loads.len(), 1);
    assert_eq!(report.dp_rank_count, 2);
    assert_eq!(report.verified_dp_rank_count(), None);
}

#[tokio::test]
async fn rank_width_local_corrections_do_not_renew_the_load_stream() {
    let (monitor, w) = direct_monitor();
    let t = Instant::now();
    let busy = rank_push(1, 4).with_requests(0, 8);
    monitor.apply_load_observation(&w, 0, &busy, t, Some(observed(t)));
    assert!(w.is_overloaded());
    let correction = LoadObservation {
        sampled_at: t,
        revision: 1,
    };
    for delay in [100, 200] {
        monitor.apply_load_observation(
            &w,
            0,
            &rank_push(1, 4).with_requests(0, 0),
            t + Duration::from_millis(delay),
            Some(correction),
        );
        assert!(!w.is_overloaded());
        assert_eq!(
            monitor.pushed_reports.lock()[w.url()].last_push_receipt,
            Some(t)
        );
        let interval = Duration::from_millis(200);
        assert_eq!(
            monitor
                .classic
                .as_ref()
                .unwrap()
                .poll_mode_of(w.url(), t + interval, interval),
            PollMode::Fallback,
        );
    }
}

#[tokio::test]
async fn rank_width_first_poll_dates_a_push_only_departure() {
    let (monitor, w) = rank_monitor("grpc://first-departure:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), t);
    monitor.flush_pushed();
    let mut old = pushed(1);
    old.snapshot.max_running_requests = 16;
    old.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 0, &old, at(1030));
    monitor.apply_pushed_load(&w, 2, &rank_push(2, 0), at(1060));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1080)),
        poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_discarded_grpc_push_cannot_date_a_mixed_poll() {
    let (monitor, w) = rank_monitor("grpc://surviving-time:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_response(&[(0, 1000)], 1, false));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1060));
    let mut old = pushed(1);
    old.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 1, &old, at(1070));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1080)),
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    let report = published_report(&monitor, w.url());
    assert_eq!(report.sampled_at, Some(at(1040)));
}

#[tokio::test]
async fn rank_width_a_token_correction_keeps_the_polled_peer() {
    let (monitor, w) = rank_monitor("grpc://correct-peer:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(1).used_tokens(100), at(100));
    monitor.apply_pushed_load(&w, 0, &pushed(2), at(1060));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1080)),
        poll_response(&[(0, 0), (1, 0)], 2, false),
    );
    let before = published_report(&monitor, w.url());
    let mut late = pushed(7).used_tokens(900);
    late.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 0, &late, at(1100));
    monitor.flush_pushed();
    let after = published_report(&monitor, w.url());
    assert_eq!(after.loads[0].num_used_tokens, 900);
    assert_eq!(after.loads[0].num_running_reqs, 2);
    assert_eq!(after.loads.len(), 2);
    assert_eq!(after.sampled_at, before.sampled_at);
    late.age = Duration::from_millis(90);
    monitor.apply_pushed_load(&w, 0, &late.dp_rank_count(3).used_tokens(950), at(1110));
    monitor.flush_pushed();
    let wider = published_report(&monitor, w.url());
    assert_eq!(wider.loads[0].num_used_tokens, 950);
    assert_eq!(wider.loads.len(), 2);
    assert_eq!(wider.sampled_at, before.sampled_at);
    assert_eq!(wider.dp_rank_count, 3);
}

#[tokio::test]
async fn rank_width_a_late_count_during_a_poll_cannot_refresh_pressure_or_membership() {
    for (rank, polled) in [(0, true), (1, true), (1, false)] {
        let (monitor, w) = rank_monitor("grpc://correction-during-poll:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let ranks = [(0, 1000), (1, 1000)];
        if polled {
            polled_at(
                &monitor,
                &w,
                t,
                poll_response(&ranks[..rank as usize + 1], rank + 1, false),
            );
        }
        monitor.apply_pushed_load(&w, rank, &pushed(2).with_requests(2, 9), at(1000));
        monitor.flush_pushed();
        let mut late = pushed(7).used_tokens(900);
        late.age = Duration::from_millis(320);
        monitor.apply_pushed_load(&w, rank, &late, at(1230));
        let mut reply = poll_response(&ranks[..1], 1, false);
        reply.loads[0].num_running_reqs = 5;
        polled_between(&monitor, &w, (at(1220), at(1250)), reply);
        let report = published_report(&monitor, w.url());
        assert_eq!(report.loads.len(), 1);
        assert_eq!(report.loads[0].num_running_reqs, 5);
        assert_eq!(report.verified_dp_rank_count(), Some(1));
        assert!(!monitor.has_receipt(w.url(), 1));
    }
}

#[tokio::test]
async fn rank_width_a_late_count_can_establish_a_floor_for_legacy_rows() {
    let (monitor, w) = rank_monitor("grpc://late-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut core = pushed(1);
    core.snapshot.max_running_requests = 4;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &core, at(100));
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    let mut late = rank_push(2, 4).used_tokens(900);
    late.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 0, &late, at(120));
    monitor.flush_pushed();
    let mut reply = poll_with_slots(&[(0, 1000)], 1, 16);
    reply.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(200), reply);
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_push_only_departure_retires_delayed_joiners() {
    let (monitor, w) = rank_monitor("grpc://first-swap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 1, &rank_push(3, 4), t);
    monitor.flush_pushed();
    let mut old = pushed(1);
    old.snapshot.max_running_requests = 16;
    old.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 0, &old, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1080)),
        poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    monitor.apply_pushed_load(&w, 2, &old, at(1100));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_poll_replaying_only_grpc_pushes_preserves_the_dispatch_cutoff() {
    let (monitor, w) = rank_monitor("grpc://push-cutoff:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let response = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    polled_at(&monitor, &w, t, response.clone());
    monitor.apply_pushed_load(&w, 0, &pushed(0), at(1030));
    monitor.apply_pushed_load(&w, 1, &pushed(1), at(1060));
    monitor.flush_pushed();
    let before = published_report(&monitor, w.url());
    assert_eq!(before.sampled_at, Some(at(1040)));
    polled_between(&monitor, &w, (at(1000), at(1080)), response);
    assert_eq!(
        published_report(&monitor, w.url()).sampled_at,
        before.sampled_at
    );
}

#[tokio::test]
async fn rank_width_a_newer_advertisement_survives_an_older_token_correction() {
    for initial_rows in 1..=3 {
        let (monitor, w) = rank_monitor("grpc://shrink-older-count:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let ranks = [(0, 1000), (1, 1000), (2, 1000)];
        if initial_rows == 2 {
            polled_at(&monitor, &w, t, poll_with_slots(&ranks[..2], 2, 4));
            polled_at(&monitor, &w, at(500), poll_response(&[(0, 0)], 3, true));
        } else {
            polled_at(
                &monitor,
                &w,
                t,
                poll_with_slots(&ranks[..initial_rows], 3, 4),
            );
        }
        monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1040));
        let mut late = rank_push(3, 4).used_tokens(900);
        late.age = Duration::from_millis(60);
        monitor.apply_pushed_load(&w, 0, &late, at(1060));
        polled_between(
            &monitor,
            &w,
            (at(1000), at(1080)),
            poll_with_slots(&ranks[..2], 2, 4),
        );
        assert_eq!(w.max_running_requests(), Some(8));
        let mut old = pushed(1);
        old.snapshot.max_running_requests = 16;
        old.age = Duration::from_millis(200);
        monitor.apply_pushed_load(&w, 1, &old, at(1100));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
    }
}

#[tokio::test]
async fn rank_width_a_departing_correction_dates_the_next_member() {
    let (monitor, w) = rank_monitor("grpc://departing-correction:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(100));
    }
    monitor.flush_pushed();
    let mut late = rank_push(2, 4).used_tokens(900);
    late.age = Duration::from_millis(150);
    monitor.apply_pushed_load(&w, 1, &late, at(210));
    polled_between(
        &monitor,
        &w,
        (at(200), at(230)),
        poll_with_slots(&[(2, 1000)], 1, 4),
    );
    let mut delayed = pushed(1);
    delayed.snapshot.max_running_requests = 16;
    delayed.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 2, &delayed, at(250));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test]
async fn rank_width_an_unresolved_departure_preserves_the_next_busy_reading() {
    let (registry, monitor) = build_monitor();
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://busy-after-partial:9000")
            .connection_mode(ConnectionMode::Grpc)
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: None,
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(w.clone()).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let idle = rank_push(3, 4).with_requests(0, 0);
    for rank in [0, 1, 2] {
        monitor.apply_pushed_load(&w, rank, &idle, t);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 2, &idle, at(1001));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1005)),
        poll_response(&[(0, 1000)], 1, false),
    );
    let mut retired = pushed(0).with_requests(0, 8);
    retired.age = Duration::from_millis(1100);
    monitor.apply_pushed_load(&w, 1, &retired, at(1009));
    assert!(!w.is_overloaded());
    monitor.apply_pushed_load(&w, 0, &pushed(0).with_requests(0, 8), at(1010));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_copied_push_keeps_the_same_dispatch_cutoff_on_shrink() {
    for (published, receipt, cutoff) in [(false, 1060, 990), (true, 1060, 1040), (true, 1015, 995)]
    {
        let (monitor, w) = rank_monitor("grpc://shrink-cutoff:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let ranks = [(0, 1000), (1, 1000), (2, 1000)];
        polled_at(&monitor, &w, t, poll_with_slots(&ranks, 3, 4));
        monitor.apply_pushed_load(&w, 0, &pushed(0), at(1010));
        monitor.flush_pushed();
        monitor.apply_pushed_load(&w, 1, &pushed(1), at(receipt));
        if published {
            monitor.flush_pushed();
        }
        polled_between(
            &monitor,
            &w,
            (at(1000), at(1080)),
            poll_with_slots(&ranks[..2], 2, 4),
        );
        let after = published_report(&monitor, w.url());
        assert_eq!(after.loads[0].sampled_at, Some(at(990)));
        assert_eq!(after.sampled_at, Some(at(cutoff)));
        if published {
            let mut late = pushed(7).used_tokens(900);
            late.age = Duration::from_millis(200);
            monitor.apply_pushed_load(&w, 0, &late, at(1100));
            monitor.flush_pushed();
            assert_eq!(
                published_report(&monitor, w.url()).sampled_at,
                after.sampled_at
            );
        }
    }
}

#[tokio::test]
async fn rank_width_an_older_floor_cannot_replace_a_matching_survivor() {
    let (monitor, w) = rank_monitor("grpc://older-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut core = pushed(1);
    core.snapshot.max_running_requests = 4;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &core, at(100));
    }
    monitor.flush_pushed();
    let mut late = rank_push(2, 4).used_tokens(900);
    late.age = Duration::from_millis(980);
    monitor.apply_pushed_load(&w, 1, &late, at(1010));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1040));
    let mut repeat = rank_push(3, 4);
    repeat.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 0, &repeat, at(1060));
    let mut reply = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4);
    reply.loads[0].max_running_requests = 16;
    polled_between(&monitor, &w, (at(1000), at(1080)), reply);
    assert_eq!(w.max_running_requests(), Some(8));
}
