use std::sync::atomic::AtomicUsize;

use super::*;

fn versioned_monitor() -> (Arc<WorkerMonitor>, Arc<dyn Worker>) {
    counting_monitor(Arc::default(), Arc::new(AtomicUsize::new(1)))
}

fn counting_monitor(
    clears: Arc<AtomicUsize>,
    generation: Arc<AtomicUsize>,
) -> (Arc<WorkerMonitor>, Arc<dyn Worker>) {
    counting_monitor_for(clears, generation, ConnectionMode::Grpc)
}

fn counting_monitor_for(
    clears: Arc<AtomicUsize>,
    generation: Arc<AtomicUsize>,
    mode: ConnectionMode,
) -> (Arc<WorkerMonitor>, Arc<dyn Worker>) {
    struct Writer(Arc<WorkerRegistry>, Arc<AtomicUsize>, Arc<AtomicUsize>);
    impl OverloadWriter for Writer {
        fn version(&self) -> Option<(u64, u64)> {
            Some((1, self.2.load(Ordering::Relaxed) as u64))
        }
        fn write(&self, w: &Arc<dyn Worker>, veto: bool, version: (u64, u64)) -> bool {
            if self.version() != Some(version) {
                return false;
            }
            if !veto {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
            self.0.set_worker_overloaded(w, veto)
        }
    }
    impl LoadConsumer for Writer {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(Writer(Arc::clone(&registry), clears, generation)),
        1,
        false,
        false,
    ));
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://versioned-remap:9000")
            .connection_mode(mode)
            .model(ModelCard::new("m"))
            .health_config(crate::test_support::no_health_check())
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: Some(0.5),
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).unwrap();
    (monitor, w)
}

/// An omitted legacy row sampled before a membership change needs a new reading.
#[tokio::test]
async fn rank_width_rejects_omitted_legacy_rows_across_a_swap() {
    let (monitor, w) = rank_monitor("grpc://legacy-swap:9000");
    let t = Instant::now();
    monitor.apply_polled_load(
        w.url(),
        &poll_response(&[(0, 1000), (1, 1000)], 2, false),
        t,
    );
    let asked = t + Duration::from_secs(1);
    monitor.apply_pushed_load(&w, 1, &pushed(1), asked + PUSHED_ONE_WAY_MARGIN / 2);
    polled_at(&monitor, &w, asked, poll_response(&[(0, 1000)], 1, true));
    monitor.apply_pushed_load(&w, 0, &pushed(1), asked + Duration::from_secs(1));
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_remap_uses_the_poll_for_an_old_reading_of_a_surviving_rank() {
    for (delay, window) in [
        (PUSHED_ONE_WAY_MARGIN / 2, 8),
        (PUSHED_ONE_WAY_MARGIN * 2, 20),
    ] {
        let (monitor, w) = rank_monitor("grpc://surviving-rank:9000");
        let t = Instant::now();
        let asked = t + Duration::from_secs(1);
        polled_at(
            &monitor,
            &w,
            t,
            poll_response(&[(0, 1000), (1, 1000)], 2, false),
        );
        let push = rank_push(2, 16);
        monitor.apply_pushed_load(&w, 0, &push, asked + delay);
        let poll = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4);
        polled_between(
            &monitor,
            &w,
            (asked, asked + PUSHED_ONE_WAY_MARGIN * 3),
            poll,
        );
        assert_eq!(w.max_running_requests(), Some(window), "delay={delay:?}");
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            Some(2)
        );
    }
}

#[tokio::test]
async fn rank_width_retired_reading_keeps_its_receipt_without_an_overload_veto() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://retired-overload:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(1, 1000), (2, 1000)], 2, false),
    );
    let idle = pushed(0).with_requests(0, 0).dp_rank_count(1);
    monitor.apply_pushed_load(&w, 0, &idle, at(1));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(1)
    );
    let mut busy = pushed(1).with_requests(1, 8).dp_rank_count(2);
    busy.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 1, &busy, at(2));
    assert!(monitor.has_receipt(w.url(), 1));
    assert!(!w.is_overloaded());
    monitor.apply_pushed_load(&w, 0, &idle, at(3));
    assert!(!w.is_overloaded());
    busy.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 1, &busy, at(4));
    assert!(w.is_overloaded());
}

/// A push that can predate a swap cannot supply admission capacity.
/// Its request counts survive only when newer than the poll reply.
#[tokio::test]
async fn rank_width_mixed_poll_respects_membership_barrier() {
    let margin = PUSHED_ONE_WAY_MARGIN;
    for (delay, reply, running, slots) in [
        (margin / 2, margin, 0, 0),
        (margin / 2, Duration::ZERO, 1, 0),
        (margin * 2, Duration::ZERO, 1, 4),
    ] {
        let (monitor, w) = rank_monitor("grpc://mixed-swap:9000");
        let t = Instant::now();
        monitor.apply_polled_load(w.url(), &poll_response(&[(0, 0), (1, 0)], 2, false), t);
        let asked = t + Duration::from_secs(1);
        monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), asked + delay);
        polled_between(
            &monitor,
            &w,
            (asked, asked + reply),
            poll_response(&[(0, 0), (2, 0)], 2, false),
        );
        let report = published_report(&monitor, w.url());
        assert_eq!(report.loads[0].num_running_reqs, running, "delay={delay:?}");
        assert_eq!(report.loads[0].max_running_requests, slots);
        assert_eq!(report.verified_dp_rank_count(), Some(2));
    }
}

#[tokio::test]
async fn rank_width_push_remap_rejects_pre_remap_readings_after_a_legacy_update() {
    let (monitor, w) = rank_monitor("grpc://push-remap-window:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(1, 1000), (2, 1000)], 2, false),
    );
    let current = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &current, at(1));
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(1)
    );
    assert_eq!(w.max_running_requests(), Some(4));

    let mut delayed = rank_push(2, 16);
    delayed.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 1, &delayed, at(2));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));

    // Rank 0 no longer advertises its width. That does not revive rank 1.
    let mut legacy = pushed(1);
    legacy.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &legacy, at(3));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());

    // A sample taken between the old poll and the new set is also obsolete.
    delayed.age = Duration::from_millis(2500);
    monitor.apply_pushed_load(&w, 1, &delayed, at(3) + Duration::from_millis(10));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(4));

    let joined = current.dp_rank_count(2);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &joined, at(4));
    }
    monitor.flush_pushed();
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_delayed_retired_rank_cannot_grow_the_window() {
    let (monitor, w) = rank_monitor("grpc://retired-rank:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(2, 1000), (3, 1000)], 2, false),
    );
    let mut record = rank_push(2, 4);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, at(1));
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    record.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 2, &record, at(2));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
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

    // A confirming poll can discard the retired row even if the
    // delayed receipt arrives while that poll is in flight.
    record.age = Duration::from_secs(6);
    monitor.apply_pushed_load(&w, 2, &record, at(5));
    let poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, at(4), poll.clone());
    let confirmed = published_report(&monitor, w.url());
    assert_eq!(confirmed.loads.len(), 2);
    assert_eq!(confirmed.verified_dp_rank_count(), Some(2));
    assert_eq!(w.max_running_requests(), Some(8));
    polled_at(&monitor, &w, at(6), poll);
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(2)
    );

    // A stale advertisement matching the union is no evidence of growth.
    record.age = Duration::from_secs(8);
    monitor.apply_pushed_load(&w, 2, &record.dp_rank_count(3), at(7));
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_partial_fallback_cannot_count_a_retired_row() {
    let (monitor, w) = rank_monitor("grpc://retired-fallback:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    for (i, rank, slots) in [(0, 2, 16), (1, 0, 4)] {
        let mut poll = poll_response(&[(rank, 1000)], 1, false);
        poll.loads[0].max_running_requests = slots;
        polled_at(&monitor, &w, at(i), poll);
    }
    let mut record = pushed(1);
    record.snapshot.max_running_requests = 16;
    record.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 2, &record, at(2));
    let fallback = poll_with_slots(&[(0, 1000)], 2, 4);
    polled_at(&monitor, &w, at(3), fallback);
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads.len(), 2);
    assert!(!report.lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(4));
}

#[tokio::test]
async fn rank_width_expansion_keeps_capacity_and_a_busy_survivor() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://expansion:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let first = poll_with_slots(&[(0, 1000)], 1, 16);
    polled_at(&monitor, &w, t, first);
    let asked = t + Duration::from_secs(1);
    let mut record = pushed(1).with_requests(1, 8).dp_rank_count(2);
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &record, asked + Duration::from_millis(5));
    let mut poll = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    poll.loads[0].num_waiting_reqs = 8;
    for row in &mut poll.loads {
        row.max_running_requests = 4;
    }
    polled_between(
        &monitor,
        &w,
        (asked, asked + Duration::from_millis(10)),
        poll,
    );
    assert!(w.is_overloaded());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_retired_push_cannot_clear_or_replace_a_live_verdict() {
    for polled in [false, true] {
        let (registry, monitor) = build_monitor();
        let w = overload_worker("http://retired-vote:9000");
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut hot = pushed(1).with_requests(1, 8);
        if polled {
            polled_at(
                &monitor,
                &w,
                t,
                poll_response(&[(0, 1000), (1, 1000)], 2, false),
            );
            let mut poll = poll_response(&[(0, 1000), (2, 1000)], 2, false);
            poll.loads[0].num_waiting_reqs = 8;
            polled_at(&monitor, &w, at(1000), poll);
        } else {
            polled_at(&monitor, &w, at(1000), poll_response(&[], 0, false));
            monitor.apply_pushed_load(&w, 0, &hot, at(1100));
        }
        assert!(w.is_overloaded());
        let rank = i32::from(polled);
        hot.age = Duration::from_millis(100);
        monitor.apply_pushed_load(&w, rank, &hot, at(1110));
        assert!(monitor.has_receipt(w.url(), rank));
        assert!(w.is_overloaded(), "polled={polled}");
        let idle = pushed(0).with_requests(0, 0);
        if !polled {
            monitor.apply_pushed_load(&w, 1, &idle, at(1200));
            assert!(w.is_overloaded());
        }
        monitor.apply_pushed_load(&w, 0, &idle, at(1300));
        assert!(!w.is_overloaded());
    }
}

#[tokio::test]
async fn rank_width_remap_from_pushed_membership_uses_the_current_poll() {
    let (monitor, w) = rank_monitor("grpc://pushed-membership:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut record = rank_push(2, 16);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &record, t);
    }
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(32));
    record.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 2, &record, at(500));
    record.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &record, at(1010));
    let poll = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4);
    polled_between(&monitor, &w, (at(1000), at(1012)), poll);
    assert_eq!(w.max_running_requests(), Some(8));
    monitor.apply_pushed_load(&w, 0, &record, at(1015));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_shrink_preserves_a_newer_advertisement_behind_a_delayed_row() {
    let (monitor, w) = rank_monitor("grpc://shrink-order:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    let mut record = pushed(1).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 0, &record, at(1050));
    record.age = Duration::from_millis(60);
    monitor.apply_pushed_load(&w, 0, &record, at(1060));
    let poll = poll_response(&[(0, 1000)], 1, false);
    polled_between(&monitor, &w, (at(1000), at(1070)), poll.clone());
    let mixed = published_report(&monitor, w.url());
    assert!(!mixed.lists_every_rank());
    assert_eq!(mixed.verified_dp_rank_count(), None);
    polled_at(&monitor, &w, at(2000), poll);
    assert_eq!(
        published_report(&monitor, w.url()).verified_dp_rank_count(),
        Some(1)
    );
}

#[tokio::test]
async fn rank_width_versioned_remap_replaces_the_vote_from_retired_pushes() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now() - Duration::from_secs(3);
    let at = |ms| t + Duration::from_millis(ms);
    let poll = |asked, ranks, waiting| {
        let mut answer = poll_response(&[(0, 0), (ranks, 0)], 2, false);
        answer.loads[0].num_waiting_reqs = waiting;
        let mut engine = [(Arc::clone(&w), Some(answer))];
        monitor.merge_poll(
            monitor.interval(),
            &mut monitor.pushed_reports.lock(),
            &mut engine,
            (asked, asked + Duration::from_millis(30)),
            Some((1, 1)),
            &FxHashMap::default(),
        );
    };
    let hot = pushed(1).with_requests(1, 8).dp_rank_count(2);
    let idle = pushed(0).with_requests(0, 0).dp_rank_count(2);
    // Keep both original ranks on file until the poll retires rank 1.
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &idle, t - Duration::from_millis(100));
    }
    poll(t, 1, 0);
    monitor.apply_pushed_load(&w, 0, &hot, at(1010));
    monitor.apply_pushed_load(&w, 2, &idle, at(1010));
    assert!(w.is_overloaded());
    poll(at(1000), 2, 0);
    assert!(!w.is_overloaded());

    // A later poll removes the only hot voter. Both surviving pushes
    // were sampled after the poll began and must stay eligible.
    monitor.apply_pushed_load(&w, 2, &hot, at(1500));
    monitor.flush_pushed();
    assert!(w.is_overloaded());
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &idle, at(2050));
    }
    assert!(w.is_overloaded());
    poll(at(2000), 1, 0);
    assert!(!w.is_overloaded());

    // The old pushes cannot hide the poll's own eight waiting requests.
    monitor.apply_pushed_load(&w, 0, &hot, at(3010));
    monitor.apply_pushed_load(&w, 2, &idle, at(3010));
    assert!(w.is_overloaded());
    poll(at(3000), 2, 8);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_confirming_poll_skips_only_retired_omissions() {
    for retired in [true, false] {
        let (monitor, w) = rank_monitor("grpc://retired-omission:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_response(&[(0, 1000), (1, 1000)], 2, false),
        );
        let mut current = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 8);
        polled_at(&monitor, &w, at(1000), current.clone());
        assert_eq!(w.max_running_requests(), Some(16));
        let mut extra = pushed(1).dp_rank_count(3);
        if retired {
            extra.age = Duration::from_secs(2);
        }
        monitor.apply_pushed_load(&w, 1, &extra, at(2050));
        for row in &mut current.loads {
            row.max_running_requests = 4;
        }
        polled_between(&monitor, &w, (at(2000), at(2060)), current);
        let report = published_report(&monitor, w.url());
        if retired {
            assert_eq!(w.max_running_requests(), Some(8));
            assert_eq!(report.verified_dp_rank_count(), Some(2));
        } else {
            assert_eq!(report.loads.len(), 3);
            assert!(!report.lists_every_rank());
            assert_eq!(w.max_running_requests(), Some(16));
        }
    }
}

#[tokio::test]
async fn rank_width_unverified_poll_cannot_hide_an_expansion() {
    for racing in [false, true] {
        let (monitor, w) = rank_monitor("grpc://confirmation-after-expansion:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(&monitor, &w, t, poll_response(&[(0, 1000)], 1, false));
        let mut full = poll_response(&[(0, 1000), (1, 1000)], 2, true);
        for row in &mut full.loads {
            row.max_running_requests = 4;
        }
        polled_at(&monitor, &w, at(1000), full.clone());
        full.dp_rank_count_unverified = false;
        let mut stale = pushed(1).dp_rank_count(2);
        stale.age = Duration::from_secs(4);
        stale.snapshot.max_running_requests = 16;
        if racing {
            monitor.apply_pushed_load(&w, 1, &stale, at(2010));
        }
        polled_between(&monitor, &w, (at(2000), at(2050)), full);
        assert_eq!(w.max_running_requests(), Some(8));
        let current = rank_push(2, 4);
        monitor.apply_pushed_load(&w, 0, &current, at(2100));
        monitor.apply_pushed_load(&w, 1, &stale, at(2200));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(8));
        assert!(!published_report(&monitor, w.url()).lists_every_rank());
        stale.age = Duration::ZERO;
        monitor.apply_pushed_load(&w, 1, &stale, at(2300));
        monitor.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(20));
    }
}

#[tokio::test]
async fn rank_width_omission_on_the_remapping_poll_respects_sample_time() {
    for late in [true, false] {
        let (monitor, w) = rank_monitor("grpc://racing-departure:9000");
        let t = Instant::now();
        let initial = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8);
        polled_at(&monitor, &w, t, initial);
        let asked = t + Duration::from_secs(1);
        let mut push = pushed(1).dp_rank_count(2);
        if late {
            push.age = Duration::from_millis(100);
        }
        monitor.apply_pushed_load(&w, 1, &push, asked + Duration::from_millis(50));
        let poll = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4);
        polled_between(
            &monitor,
            &w,
            (asked, asked + Duration::from_millis(60)),
            poll,
        );
        let report = published_report(&monitor, w.url());
        assert_eq!(report.lists_every_rank(), late);
        assert_eq!(monitor.has_receipt(w.url(), 1), !late);
        assert_eq!(w.max_running_requests(), Some(if late { 8 } else { 16 }));
    }
}

#[tokio::test]
async fn rank_width_expansion_rejects_old_readings_only_for_new_members() {
    let (monitor, w) = rank_monitor("grpc://expansion-age:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    polled_at(&monitor, &w, t, poll_response(&[(0, 1000)], 1, false));
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, at(1), full);
    let mut record = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(2));
    record.age = Duration::from_secs(4);
    record.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 1, &record, at(3));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(8));
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    record.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 1, &record, at(4));
    monitor.flush_pushed();
    assert_eq!(w.max_running_requests(), Some(20));
}

#[tokio::test]
async fn rank_width_expansion_keeps_the_poll_reading_for_a_racing_newcomer() {
    for (capacity, width) in [(1000, 2), (0, 3)] {
        let (monitor, w) = versioned_monitor();
        let t = Instant::now();
        versioned_poll(&monitor, &w, t, poll_response(&[(0, 1000)], 1, false));
        let asked = t + Duration::from_secs(1);
        let mut record = pushed(1).with_requests(1, 8).dp_rank_count(width);
        record.snapshot.max_running_requests = 16;
        monitor.apply_pushed_load(&w, 1, &record, asked + Duration::from_millis(10));
        assert!(w.is_overloaded());
        let mut full = poll_response(&[(0, capacity), (1, capacity)], 2, false);
        full.loads[1].num_waiting_reqs = 8;
        for row in &mut full.loads {
            row.max_running_requests = 4;
        }
        let merged = versioned_poll(&monitor, &w, asked, full);
        assert!(w.is_overloaded());
        assert_eq!(merged.loads[1].max_running_requests, 4);
        assert_eq!(merged.dp_rank_count, width as i32);
        assert_eq!(merged.verified_dp_rank_count(), (width == 2).then_some(2));
    }
}

#[tokio::test]
async fn rank_width_a_racing_placeholder_cannot_hide_a_busy_poll_row() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 1, &pushed(1).with_requests(1, 8).dp_rank_count(2), t);
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    monitor.apply_pushed_load(
        &w,
        0,
        &PushedRecord::default().dp_rank_count(0),
        asked + Duration::from_millis(50),
    );
    assert!(w.is_overloaded());
    let mut poll = poll_response(&[(0, 1000)], 1, false);
    poll.loads[0].num_waiting_reqs = 8;
    let merged = versioned_poll(&monitor, &w, asked, poll);
    assert!(w.is_overloaded());
    assert_eq!(merged.total_waiting_reqs(), 8);
}

#[tokio::test]
async fn rank_width_idle_schedulers_can_lift_a_pre_restart_veto() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let hot = pushed(1).with_requests(1, 8).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 0, &hot, t);
    assert!(w.is_overloaded());
    let mut cold = PushedRecord::default().dp_rank_count(0);
    cold.snapshot.num_waiting_uncached_tokens = 10;
    monitor.apply_pushed_load(&w, 0, &cold, t + Duration::from_secs(1));
    assert!(w.is_overloaded());
    cold.snapshot.num_waiting_uncached_tokens = 0;
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &cold, t + Duration::from_secs(2));
    }
    monitor.flush_pushed();
    assert!(!w.is_overloaded());
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_idle_schedulers_share_kv_pressure() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://cold-dp:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let cold = PushedRecord::default().dp_rank_count(0);
    monitor.apply_pushed_load(&w, 1, &cold, t);
    monitor.apply_pushed_load(&w, 0, &pushed(1).token_usage(0.85).dp_rank_count(2), t);
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_an_unverified_departure_still_dates_a_rejoin() {
    let (monitor, w) = rank_monitor("grpc://rejoin:9000");
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, t, full.clone());
    polled_at(&monitor, &w, at(1), poll_response(&[(0, 1000)], 1, true));
    polled_at(&monitor, &w, at(2), full);
    let mut record = rank_push(2, 4);
    monitor.apply_pushed_load(&w, 0, &record, at(3));
    record.snapshot.max_running_requests = 16;
    record.age = Duration::from_secs(3);
    monitor.apply_pushed_load(&w, 1, &record, at(3));
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_cold_member_keeps_the_right_vote_across_departure() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let idle = PushedRecord::default().dp_rank_count(3);
    for rank in [1, 2] {
        monitor.apply_pushed_load(&w, rank, &idle, t);
    }
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    let at = asked + Duration::from_millis(50);
    let hot = pushed(1).token_usage(1.0).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 0, &hot, at);
    monitor.apply_pushed_load(&w, 1, &PushedRecord::default().dp_rank_count(0), at);
    assert!(!w.is_overloaded());
    let mut poll = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    poll.loads[0].token_usage = 1.0;
    poll.loads[1].is_placeholder = true;
    versioned_poll(&monitor, &w, asked, poll);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_polled_idle_placeholder_replaces_a_busy_voter() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 8).dp_rank_count(2), t);
    monitor.flush_pushed();
    let asked = t + Duration::from_secs(1);
    monitor.apply_pushed_load(
        &w,
        1,
        &PushedRecord::default().dp_rank_count(2),
        asked + Duration::from_millis(50),
    );
    assert!(w.is_overloaded());
    let mut poll = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    poll.loads[0].is_placeholder = true;
    versioned_poll(&monitor, &w, asked, poll);
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_unverified_swap_does_not_retire_a_busy_member() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://unconfirmed-swap:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    polled_at(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    let asked = t + Duration::from_secs(1);
    let hot = pushed(1).with_requests(1, 8).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 1, &hot, asked + Duration::from_millis(10));
    assert!(w.is_overloaded());
    let next = |unverified| poll_response(&[(0, 1000), (2, 1000)], 2, unverified);
    polled_between(
        &monitor,
        &w,
        (asked, asked + Duration::from_millis(30)),
        next(true),
    );
    assert!(w.is_overloaded());
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    polled_at(&monitor, &w, asked + Duration::from_secs(1), next(false));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_keeps_a_barrier_before_the_first_push() {
    let (registry, monitor) = build_monitor();
    // Same-width pre-push membership swap ([0]/1 -> [1]/1) sets a barrier
    // before any PushedFile exists so a delayed rank-0 push stays unverified.
    let w_pre = grpc_worker("grpc://prepush-swap:9000", None);
    registry.register(Arc::clone(&w_pre)).unwrap();
    let t_p1 = Instant::now();
    let t_p2 = t_p1 + Duration::from_secs(1);
    polled_at(
        &monitor,
        &w_pre,
        t_p1,
        poll_response(&[(0, 1000)], 1, false),
    );
    polled_at(
        &monitor,
        &w_pre,
        t_p2,
        poll_response(&[(1, 1000)], 1, false),
    );
    let delayed_r0 = PushedRecord {
        age: Duration::from_secs(2),
        dp_rank_count: Some(1),
        ..pushed(1)
    };
    monitor.apply_pushed_load(&w_pre, 0, &delayed_r0, t_p2 + Duration::from_millis(10));
    monitor.flush_pushed();
    assert!(
        !published_report(&monitor, w_pre.url()).lists_every_rank(),
        "pre-push [0]->[1] membership swap must reject delayed rank-0 push"
    );
}

#[tokio::test]
async fn rank_width_a_surviving_omission_blocks_the_remap_cutoff() {
    for delay in [10, 50] {
        let (registry, monitor) = build_monitor();
        let w = overload_worker("http://unconfirmed-remap:9000");
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        polled_at(
            &monitor,
            &w,
            t,
            poll_response(&[(0, 1000), (1, 1000)], 2, false),
        );
        let asked = t + Duration::from_secs(1);
        let hot = pushed(1).with_requests(1, 8).dp_rank_count(2);
        monitor.apply_pushed_load(&w, 0, &hot, asked + Duration::from_millis(10));
        let idle = PushedRecord::default().dp_rank_count(2);
        monitor.apply_pushed_load(&w, 1, &idle, asked + Duration::from_millis(delay));
        assert!(w.is_overloaded());
        polled_between(
            &monitor,
            &w,
            (asked, asked + Duration::from_millis(60)),
            poll_response(&[(0, 1000), (2, 1000)], 2, false),
        );
        assert_eq!(w.is_overloaded(), delay == 50);
        assert_eq!(
            published_report(&monitor, w.url()).lists_every_rank(),
            delay == 10
        );
    }
}

#[tokio::test]
async fn rank_width_removing_a_queued_placeholder_allows_a_clear() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 8).dp_rank_count(1), t);
    monitor.flush_pushed();
    let mut cold = poll_response(&[(0, 1000)], 1, false);
    cold.loads[0].is_placeholder = true;
    cold.loads[0].num_waiting_uncached_tokens = 12;
    versioned_poll(&monitor, &w, t + Duration::from_secs(1), cold);
    let asked = t + Duration::from_secs(2);
    let idle = PushedRecord::default().dp_rank_count(1);
    monitor.apply_pushed_load(&w, 1, &idle, asked + Duration::from_millis(50));
    assert!(w.is_overloaded());
    versioned_poll(&monitor, &w, asked, poll_response(&[(1, 1000)], 1, false));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_superseded_placeholder_cannot_clear_a_live_veto() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let busy = pushed(1).with_requests(1, 8).dp_rank_count(1);
    monitor.apply_pushed_load(&w, 0, &busy, t);
    let mut cold = PushedRecord::default().dp_rank_count(0);
    for offset in [10, 20] {
        cold.age = Duration::from_millis(90 + offset);
        monitor.apply_pushed_load(&w, 0, &cold, t + Duration::from_millis(offset));
        assert!(w.is_overloaded());
    }
    monitor.flush_pushed();
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
    cold.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 0, &cold, t + Duration::from_secs(1));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_placeholder_sampled_after_the_reply_supersedes_a_busy_poll() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    // The group publishes this reply after a cold push sampled past t + 60 ms.
    monitor.apply_pushed_load(
        &w,
        0,
        &PushedRecord::default().dp_rank_count(0),
        t + Duration::from_millis(80),
    );
    let mut poll = poll_response(&[(0, 1000)], 1, false);
    poll.loads[0].num_waiting_reqs = 8;
    let merged = versioned_poll(&monitor, &w, t, poll);
    assert!(merged.loads[0].is_placeholder);
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_delayed_idle_pushes_cannot_clear_a_live_veto() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let busy = pushed(1).with_requests(1, 8).dp_rank_count(1);
    monitor.apply_pushed_load(&w, 0, &busy, t);
    let mut idle = pushed(0).with_requests(0, 0).dp_rank_count(1);
    idle.age = Duration::from_millis(100);
    for ms in [10, 20] {
        monitor.apply_pushed_load(&w, 0, &idle, t + Duration::from_millis(ms));
    }
    monitor.flush_pushed();
    assert!(w.is_overloaded());
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 8);
}

#[tokio::test]
async fn rank_width_unanimous_pushes_retire_an_unverified_swap() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    versioned_poll(
        &monitor,
        &w,
        at(1),
        poll_response(&[(0, 1000), (2, 1000)], 2, true),
    );
    for rank in [0, 2] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(2));
    }
    monitor.flush_pushed();
    versioned_poll(
        &monitor,
        &w,
        at(3),
        poll_response(&[(0, 1000), (2, 1000)], 2, false),
    );
    let mut late = pushed(1).with_requests(1, 8).dp_rank_count(2);
    late.age = Duration::from_secs(4);
    monitor.apply_pushed_load(&w, 1, &late, at(4));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_retired_push_cannot_remove_idle_rank_from_kv_mean() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |s| t + Duration::from_secs(s);
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (2, 1000)], 2, false),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), t + Duration::from_millis(100));
    versioned_poll(
        &monitor,
        &w,
        at(1),
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    let mut cold = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    cold.loads[0].is_placeholder = true;
    versioned_poll(&monitor, &w, at(2), cold);
    let loaded = pushed(1).token_usage(0.9).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 1, &loaded, at(3));
    assert!(!w.is_overloaded());
    // Sampled after rank 0's last push, but before the remap.
    let mut retired = rank_push(2, 8);
    retired.age = Duration::from_millis(3480);
    monitor.apply_pushed_load(&w, 0, &retired, at(4));
    monitor.apply_pushed_load(&w, 1, &loaded, at(5));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_rejected_receipt_does_not_keep_a_busy_omission() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), t);
    let mut hot = poll_response(&[(0, 1000), (1, 1000)], 2, false);
    hot.loads[0].num_waiting_reqs = 8;
    versioned_poll(&monitor, &w, t + Duration::from_secs(1), hot);
    assert!(w.is_overloaded());
    let asked = t + Duration::from_secs(2);
    let mut cold = PushedRecord::default().dp_rank_count(0);
    cold.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 0, &cold, asked + Duration::from_millis(30));
    monitor.apply_pushed_load(&w, 1, &rank_push(1, 4), asked + Duration::from_millis(50));
    assert!(w.is_overloaded());
    versioned_poll(&monitor, &w, asked, poll_response(&[(1, 1000)], 1, false));
    assert!(!w.is_overloaded());
    assert!(!monitor.has_receipt(w.url(), 0));
}

#[tokio::test]
async fn rank_width_retracting_a_queued_rank_cannot_replay_a_clear() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) = counting_monitor(Arc::clone(&clears), Arc::new(AtomicUsize::new(1)));
    let t = Instant::now();
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), t + Duration::from_millis(30));
    let mut queued = PushedRecord::default().dp_rank_count(0);
    queued.snapshot.num_waiting_uncached_tokens = 1;
    queued.age = Duration::from_millis(50);
    monitor.apply_pushed_load(&w, 1, &queued, t + Duration::from_millis(40));
    assert_eq!(clears.load(Ordering::Relaxed), 1);
    versioned_poll(&monitor, &w, t, WorkerLoadResponse::default());
    assert_eq!(clears.load(Ordering::Relaxed), 1);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), t + Duration::from_secs(1));
    assert_eq!(clears.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn rank_width_ordering_restarts_with_the_policy_generation() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), Arc::clone(&generation));
    let t = Instant::now();
    let mut idle = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &idle, t);
    generation.store(2, Ordering::Relaxed);
    idle.age = Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 0, &idle, t + Duration::from_millis(10));
    let mut busy = pushed(1).with_requests(1, 8).dp_rank_count(1);
    busy.age = Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 0, &busy, t + Duration::from_millis(20));
    assert!(w.is_overloaded());
    monitor.flush_pushed();
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
}

#[tokio::test]
async fn rank_width_idle_restart_can_clear_a_departing_voter() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let busy = pushed(1).with_requests(1, 8).dp_rank_count(2);
    monitor.apply_pushed_load(&w, 1, &busy, t);
    let asked = t + Duration::from_secs(1);
    let idle = PushedRecord::default().dp_rank_count(0);
    monitor.apply_pushed_load(&w, 0, &idle, asked + Duration::from_millis(90));
    assert!(w.is_overloaded());
    let report = versioned_poll(&monitor, &w, asked, poll_response(&[(0, 1000)], 1, false));
    assert!(report.loads[0].is_placeholder);
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_new_veto_resets_the_clear_counter() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_response(&[(0, 1000), (1, 1000)], 2, false),
    );
    let asked = t + Duration::from_secs(1);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), asked + Duration::from_millis(30));
    let mut busy = pushed(1).with_requests(1, 8).dp_rank_count(2);
    busy.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 1, &busy, asked + Duration::from_millis(40));
    assert!(w.is_overloaded());
    versioned_poll(&monitor, &w, asked, poll_response(&[(0, 1000)], 1, false));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_an_old_idle_measurement_cannot_replace_a_busy_poll() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let mut idle = rank_push(1, 4);
    monitor.apply_pushed_load(&w, 0, &idle, t);
    let mut poll = poll_response(&[(0, 1000)], 1, false);
    poll.loads[0].num_waiting_reqs = 8;
    versioned_poll(&monitor, &w, t + Duration::from_secs(1), poll);
    assert!(w.is_overloaded());
    idle.age = Duration::from_millis(1480);
    monitor.apply_pushed_load(&w, 0, &idle, t + Duration::from_secs(2));
    assert!(w.is_overloaded());
    idle.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 0, &idle, t + Duration::from_secs(3));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_retirement_keeps_a_busy_poll_instead_of_a_backdated_push() {
    #[derive(Debug, Clone, Copy)]
    enum Source {
        Push,
        Conflict,
        Legacy,
        TemporaryExpansion,
        RacingOmission,
    }
    for source in [
        Source::Push,
        Source::Conflict,
        Source::Legacy,
        Source::TemporaryExpansion,
        Source::RacingOmission,
    ] {
        let (registry, monitor) = build_monitor();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://busy-swap:9000")
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(crate::test_support::no_health_check())
                .overload_defaults(OverloadThresholds {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).unwrap();
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        match source {
            Source::Legacy | Source::TemporaryExpansion => {
                if matches!(source, Source::TemporaryExpansion) {
                    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
                }
                let mut listing = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
                listing.dp_rank_count_unverified = true;
                polled_at(&monitor, &w, at(500), listing);
            }
            Source::Conflict => {
                monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), t);
                monitor.flush_pushed();
                polled_at(&monitor, &w, at(1000), poll_response(&[(0, 0)], 1, false));
            }
            Source::Push | Source::RacingOmission => {
                monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), t);
                if matches!(source, Source::RacingOmission) {
                    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), t);
                }
                monitor.flush_pushed();
            }
        }
        let busy = pushed(1).with_requests(1, 8);
        monitor.apply_pushed_load(&w, 0, &busy, at(2010));
        assert!(w.is_overloaded());
        if matches!(source, Source::RacingOmission) {
            // Even when rank 1 blocks membership confirmation, retiring
            // the old rank 0 reading must keep the poll's busy row.
            monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(2020));
        }
        let mut full = poll_with_slots(&[(0, 1000)], 1, 4);
        full.loads[0].num_waiting_reqs = 8;
        polled_between(&monitor, &w, (at(2000), at(2060)), full);
        assert!(w.is_overloaded(), "{source:?}");
        assert_eq!(
            published_report(&monitor, w.url()).loads[0].max_running_requests,
            4,
            "{source:?}"
        );
    }
}

#[tokio::test]
async fn rank_width_retired_receipt_cannot_move_verdict_time_backward() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, at(100), WorkerLoadResponse::default());
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(320));
    monitor.flush_pushed();
    versioned_poll(&monitor, &w, at(400), poll_response(&[(1, 0)], 2, false));
    let mut retired = rank_push(2, 4);
    retired.age = Duration::from_millis(430);
    monitor.apply_pushed_load(&w, 0, &retired, at(500));
    let mut busy = pushed(1).with_requests(1, 8).dp_rank_count(2);
    busy.age = Duration::from_millis(380);
    monitor.apply_pushed_load(&w, 0, &busy, at(600));
    assert!(!w.is_overloaded());
    busy.age = Duration::ZERO;
    monitor.apply_pushed_load(&w, 0, &busy, at(700));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_an_omission_cannot_restore_a_retired_push_floor() {
    let (monitor, w) = rank_monitor("grpc://omitted-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(3, 4), t);
    let mut old = pushed(1);
    old.snapshot.max_running_requests = 16;
    old.age = Duration::from_millis(500);
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 0, &old, at(1030));
    monitor.apply_pushed_load(&w, 1, &live, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_with_slots(&[(0, 1000)], 1, 4),
    );
    assert!(!published_report(&monitor, w.url()).lists_every_rank());
    // 990 ms is after the verdict floor (980 ms) but before the
    // shrink (1000 ms). Only the membership cutoff rejects it.
    old.age = Duration::from_millis(1020);
    monitor.apply_pushed_load(&w, 0, &old, at(2030));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2040)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(w.max_running_requests(), Some(8));
    assert_eq!(
        published_report(&monitor, w.url()).loads[0].max_running_requests,
        4
    );
}

#[tokio::test]
async fn rank_width_a_racing_omission_retires_only_the_rank_losing_its_floor() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://scoped-floor:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    polled_at(&monitor, &w, t, full.clone());
    monitor.apply_pushed_load(&w, 0, &rank_push(3, 4), at(100));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1005));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4).with_requests(1, 8), at(1010));
    monitor.apply_pushed_load(&w, 2, &pushed(1), at(1030));
    assert!(w.is_overloaded());
    polled_between(&monitor, &w, (at(1000), at(1040)), full);
    assert!(w.is_overloaded());
    assert_eq!(
        published_report(&monitor, w.url()).loads[1].num_waiting_reqs,
        8
    );
}

#[tokio::test]
async fn rank_width_a_rejected_push_cannot_hide_a_polled_queue() {
    let (monitor, w) = rank_monitor("grpc://rejected-queue:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 0), t);
    let mut stale = pushed(1).with_requests(1, 8);
    stale.age = Duration::from_secs(2);
    monitor.apply_pushed_load(&w, 0, &stale, at(1030));
    let mut full = poll_with_slots(&[(0, 1000)], 1, 4);
    full.loads[0].num_waiting_reqs = 1;
    polled_between(&monitor, &w, (at(1000), at(1040)), full);
    assert_eq!(w.runtime_state().unwrap().swap_waiting_reqs(0), 1);
}

#[tokio::test]
async fn rank_width_a_rejected_repeat_keeps_the_joining_ranks_pressure() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://repeat-join:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    let mut busy = pushed(1).with_requests(1, 8);
    monitor.apply_pushed_load(&w, 1, &busy, at(1010));
    busy.age = Duration::from_millis(4);
    monitor.apply_pushed_load(&w, 1, &busy, at(1012));
    assert!(w.is_overloaded());
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1005)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert!(w.is_overloaded());
    assert_eq!(w.max_running_requests(), Some(8));
}

#[tokio::test]
async fn rank_width_a_polled_window_cannot_replay_a_pressure_clear() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) = counting_monitor(Arc::clone(&clears), Arc::new(AtomicUsize::new(1)));
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4).with_requests(1, 8), t);
    assert!(w.is_overloaded());
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 0), at(1010));
    assert_eq!(clears.load(Ordering::Relaxed), 1);
    let mut full = poll_with_slots(&[(0, 1000)], 1, 4);
    full.loads[0].num_waiting_reqs = 8;
    let mut engine = [(Arc::clone(&w), Some(full))];
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut engine,
        (at(1000), at(1005)),
        Some((1, 1)),
        &FxHashMap::default(),
    );
    assert!(!w.is_overloaded());
    assert_eq!(clears.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn rank_width_a_poll_replacing_a_quiet_row_also_retires_its_old_floor() {
    let (monitor, w) = rank_monitor("grpc://quiet-floor:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(4, 4), t);
    }
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 4;
    monitor.apply_pushed_load(&w, 1, &live, at(900));
    monitor.apply_pushed_load(&w, 0, &live, at(1005));
    monitor.apply_pushed_load(&w, 2, &live, at(1030));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1040)),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    live.age = Duration::from_millis(1020);
    live.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 1, &live, at(2030));
    polled_between(
        &monitor,
        &w,
        (at(2000), at(2040)),
        poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4),
    );
    assert_eq!(w.max_running_requests(), Some(12));
}

#[tokio::test]
async fn rank_width_a_swap_hidden_by_a_temporary_listing_uses_reply_time() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://temporary-swap:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let listing = |a, b| poll_with_slots(&[(0, 1000), (a, 1000), (b, 1000)], 3, 4);
    polled_at(&monitor, &w, t, listing(1, 2));
    let mut legacy = listing(1, 3);
    legacy.dp_rank_count_unverified = true;
    polled_at(&monitor, &w, at(500), legacy);
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 0), at(1010));
    let mut busy = listing(2, 3);
    busy.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1030)), busy);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_departing_veto_allows_the_first_copied_clear() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) = counting_monitor(Arc::clone(&clears), Arc::new(AtomicUsize::new(1)));
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4).with_requests(1, 8), at(100));
    monitor.apply_pushed_load(&w, 0, &pushed(1).with_requests(1, 0), at(1010));
    assert!(w.is_overloaded());
    let before = clears.load(Ordering::Relaxed);
    let mut engine = [(Arc::clone(&w), Some(poll_with_slots(&[(0, 1000)], 1, 4)))];
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut engine,
        (at(1000), at(1005)),
        Some((1, 1)),
        &FxHashMap::default(),
    );
    assert_eq!(clears.load(Ordering::Relaxed), before + 1);
    assert!(!w.is_overloaded());
    let mut queued = PushedRecord::default().dp_rank_count(0);
    queued.snapshot.num_waiting_uncached_tokens = 1;
    monitor.apply_pushed_load(&w, 1, &queued, at(1025));
    versioned_poll(&monitor, &w, at(1008), WorkerLoadResponse::default());
    assert_eq!(clears.load(Ordering::Relaxed), before + 1);
}

#[tokio::test]
async fn rank_width_copied_pressure_cannot_backdate_the_placeholder_cutoff() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 1, &pushed(1).with_requests(1, 8), at(1010));
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[1].num_waiting_reqs = 8;
    versioned_poll(&monitor, &w, at(1000), poll);
    let mut cold = PushedRecord::default().dp_rank_count(0);
    cold.age = Duration::from_millis(45);
    monitor.apply_pushed_load(&w, 1, &cold, at(1070));
    assert!(w.is_overloaded());
    monitor.apply_pushed_load(&w, 1, &cold, at(1130));
    assert!(!w.is_overloaded());
}

#[tokio::test(start_paused = true)]
async fn rank_width_confirmation_needs_agreement_in_the_current_generation() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(995));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1010));
    versioned_poll(&monitor, &w, at(1000), poll_response(&[(0, 0)], 2, true));
    assert_eq!(mode(1060), PollMode::Fallback);
    // Advance the policy after receipt captures generation 1.
    let mut racing = rank_push(2, 4);
    racing.before_lock = Some(Arc::new(move || generation.store(2, Ordering::Relaxed)));
    monitor.apply_pushed_load(&w, 0, &racing, at(1070));
    assert_eq!(mode(1075), PollMode::Fallback);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1080));
    assert_eq!(mode(1090), PollMode::Fallback);
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1100));
    assert_eq!(mode(1110), PollMode::Suppressed);
}

#[tokio::test(start_paused = true)]
async fn rank_width_an_old_generation_cannot_end_a_pending_confirmation() {
    for pending in [false, true] {
        let (monitor, w) = versioned_monitor();
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
        if pending {
            monitor.apply_pushed_load(&w, 0, &pushed(1), at(1030));
            versioned_poll(&monitor, &w, at(1000), poll_response(&[(0, 0)], 2, true));
        } else {
            versioned_poll(
                &monitor,
                &w,
                t,
                poll_response(&[(0, 1000), (1, 1000)], 2, true),
            );
        }
        let expected = if pending {
            PollMode::Fallback
        } else {
            PollMode::Suppressed
        };
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &pushed(1), at(1200));
        }
        assert_eq!(mode(1210), expected);
        let full = poll_response(&[(0, 1000), (1, 1000)], 2, false);
        let mut engine = [(Arc::clone(&w), Some(full.clone()))];
        if !pending {
            engine[0].1.as_mut().unwrap().loads[1].is_placeholder = true;
        }
        monitor.merge_poll(
            monitor.interval(),
            &mut monitor.pushed_reports.lock(),
            &mut engine,
            (at(1100), at(1230)),
            Some((1, 0)),
            &FxHashMap::default(),
        );
        assert_eq!(mode(1240), expected);
        versioned_poll(&monitor, &w, at(1300), full);
        assert_eq!(mode(1400), PollMode::Suppressed);
    }
}

#[tokio::test]
async fn rank_width_a_repeat_during_a_swap_cannot_clear_the_poll() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://repeated-swap:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    let mut idle = rank_push(2, 4).with_requests(1, 0);
    monitor.apply_pushed_load(&w, 0, &idle, at(1030));
    idle.age = Duration::from_millis(10);
    monitor.apply_pushed_load(&w, 0, &idle, at(1035));
    let mut poll = poll_with_slots(&[(0, 1000), (2, 1000)], 2, 4);
    poll.loads[0].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1060)), poll);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_retained_push_keeps_the_replys_placeholder_cutoff() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://retained-clock:9000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    let mut busy = rank_push(2, 4).with_requests(1, 8);
    monitor.apply_pushed_load(&w, 1, &busy, at(1030));
    busy.age = Duration::from_millis(10);
    monitor.apply_pushed_load(&w, 1, &busy, at(1035));
    let mut poll = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    poll.loads[1].num_waiting_reqs = 8;
    polled_between(&monitor, &w, (at(1000), at(1060)), poll);
    let mut cold = PushedRecord::default().dp_rank_count(0);
    cold.age = Duration::from_millis(20);
    monitor.apply_pushed_load(&w, 1, &cold, at(1070));
    assert!(w.is_overloaded());
    monitor.apply_pushed_load(&w, 1, &cold, at(1110));
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_swap_keeps_post_reply_counts_with_pressure() {
    let (monitor, w) = rank_monitor("grpc://post-swap-heartbeat:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    let mut busy = rank_push(2, 4).used_tokens(900).total_tokens(1000);
    busy.snapshot.estimated_running_prefill_tokens = Some(32_000.);
    busy.snapshot.estimated_prefill_token_rate = Some(8_000.);
    monitor.apply_pushed_load(&w, 0, &busy, at(1065));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1060)),
        poll_response(&[(0, 0), (2, 0)], 2, false),
    );
    let counts = |age| {
        let report = published_report(&monitor, w.url());
        let row = &report.loads[0];
        assert_eq!((row.num_used_tokens, row.max_total_num_tokens), (900, 1000));
        assert_eq!(row.kept_used_tokens_age_ms, age);
        assert_eq!(row.kept_total_tokens_age_ms, age);
    };
    counts(None);
    let report = published_report(&monitor, w.url());
    assert_eq!(
        report.loads[0].estimated_running_prefill_tokens,
        Some(32_000.)
    );
    assert_eq!(report.loads[0].estimated_prefill_token_rate, Some(8_000.));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1165));
    monitor.flush_pushed();
    counts(Some(100));
}

#[tokio::test]
async fn rank_width_pruning_an_old_omission_preserves_fresh_pressure() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://old-omission:8000");
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    let one = poll_with_slots(&[(0, 1000)], 1, 4);
    polled_at(&monitor, &w, at(500), one.clone());
    let mut old = rank_push(2, 4);
    old.age = Duration::from_millis(583);
    monitor.apply_pushed_load(&w, 1, &old, at(1003));
    polled_between(&monitor, &w, (at(1000), at(1005)), one);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4).with_requests(1, 8), at(1010));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_an_empty_poll_cannot_retire_a_new_members_live_vote() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut [(
            Arc::clone(&w),
            Some(poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4)),
        )],
        (at(1000), at(1005)),
        Some((1, 1)),
        &FxHashMap::default(),
    );
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4).with_requests(1, 8), at(1010));
    monitor.flush_pushed();
    assert!(w.is_overloaded());
    versioned_poll(&monitor, &w, at(1100), poll_response(&[], 2, true));
    for ms in [1200, 1300] {
        monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(ms));
    }
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_poll_count_has_no_push_transport_margin() {
    let (monitor, w) = rank_monitor("grpc://poll-token-clock:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(500));
    let mut early = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    early.loads[0].num_used_tokens = 100;
    polled_at(&monitor, &w, at(985), early);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(1010));
    let mut shrink = poll_with_slots(&[(0, 1000)], 1, 4);
    shrink.loads[0].num_used_tokens = 900;
    polled_between(&monitor, &w, (at(1000), at(1060)), shrink);
    assert_eq!(
        published_report(&monitor, w.url()).loads[0].num_used_tokens,
        900
    );
}

#[tokio::test]
async fn rank_width_a_cold_joiner_cannot_supply_token_usage() {
    let (monitor, w) = rank_monitor("grpc://cold-token-clock:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 1, &pushed(0).dp_rank_count(0).used_tokens(0), at(1005));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1010));
    let mut full = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    full.loads[1].num_used_tokens = 900;
    polled_between(&monitor, &w, (at(1000), at(1060)), full);
    assert_eq!(
        published_report(&monitor, w.url()).loads[1].num_used_tokens,
        900
    );
}

#[tokio::test]
async fn rank_width_a_swap_keeps_missing_and_corrected_usage_distinct() {
    for (measured, replay) in [(true, true), (false, true), (true, false)] {
        let (monitor, w) = rank_monitor("grpc://swap-correction:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        polled_at(
            &monitor,
            &w,
            t,
            poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
        );
        let mut first = rank_push(2, 4).total_tokens(1000);
        if measured {
            first = first.used_tokens(100);
        }
        monitor.apply_pushed_load(&w, 0, &first, at(1062));
        monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1068));
        polled_between(
            &monitor,
            &w,
            (at(1000), at(1060)),
            poll_response(&[(0, 0), (2, 0)], 2, false),
        );
        let report = published_report(&monitor, w.url());
        let row = &report.loads[0];
        assert!(row.kept.contains(LoadTelemetry::USED_TOKENS));
        assert_eq!(row.kept_used_tokens_age_ms, measured.then_some(6));
        let mut late = rank_push(2, 16).used_tokens(900);
        if replay {
            // This sample predates the swap reply even with the transport margin.
            late.age = Duration::from_millis(34);
            monitor.apply_pushed_load(&w, 0, &late, at(1074));
            monitor.flush_pushed();
            let report = published_report(&monitor, w.url());
            assert_eq!(
                report.loads[0].kept_used_tokens_age_ms,
                measured.then_some(6)
            );
        }
        late.age = Duration::from_millis(9);
        monitor.apply_pushed_load(&w, 0, &late, at(1075));
        monitor.flush_pushed();
        let report = published_report(&monitor, w.url());
        let row = &report.loads[0];
        assert_eq!(report.loads[1].dp_rank, 2);
        assert_eq!(row.num_used_tokens, 900);
        assert_eq!(row.kept_used_tokens_age_ms, Some(2));
        assert_eq!(row.sampled_at, Some(at(1048)));
        assert_ne!(row.max_running_requests, 16);
        let mut reply = poll_response(&[(0, 0), (2, 0)], 2, false);
        reply.loads[0].num_waiting_reqs = 8;
        polled_between(&monitor, &w, (at(1070), at(1100)), reply);
        assert_eq!(
            published_report(&monitor, w.url()).loads[0].num_waiting_reqs,
            8
        );
    }
}

#[tokio::test]
async fn rank_width_two_join_readings_inside_the_margin_still_have_an_order() {
    let (registry, monitor) = build_monitor();
    let w = overload_worker("http://join-order:8000");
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
    monitor.apply_pushed_load(&w, 1, &pushed(1).with_requests(1, 8), at(1012));
    assert!(w.is_overloaded());
    let mut old = pushed(0).with_requests(0, 0);
    old.age = Duration::from_millis(2);
    monitor.apply_pushed_load(&w, 1, &old, at(1013));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_late_poll_cannot_redate_counts_to_newer_pressure() {
    let (monitor, w) = rank_monitor("grpc://late-swap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1520));
    let mut old = pushed(0);
    old.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 0, &old, at(1530));
    polled_between(
        &monitor,
        &w,
        (at(1000), at(1060)),
        poll_with_slots(&[(0, 2000), (2, 2000)], 2, 4),
    );
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.sampled_at, Some(at(1500)));
    assert_eq!(row.kept_total_tokens_age_ms, Some(440));
    assert_eq!(row.kept_used_tokens_age_ms, Some(440));
}

#[tokio::test]
async fn rank_width_a_retraction_retires_live_pressure_even_after_capacity_expired() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut [(
            Arc::clone(&w),
            Some(poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4)),
        )],
        (at(1000), at(1005)),
        Some((1, 1)),
        &FxHashMap::default(),
    );
    let mut idle = rank_push(2, 4).token_usage(0.0);
    idle.age = Duration::from_secs(1);
    monitor.apply_pushed_load(&w, 1, &idle, at(2010));
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4).token_usage(0.9), at(2040));
    assert!(!w.is_overloaded());
    versioned_poll(&monitor, &w, at(2000), WorkerLoadResponse::default());
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_cold_handshake_dates_capacity_but_invalidates_usage() {
    let (monitor, w) = rank_monitor("grpc://cold-capacity:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(1000);
    monitor.apply_pushed_load(&w, 0, &cold, at(100));
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(150));
    let mut old = pushed(1).used_tokens(900).total_tokens(4000);
    old.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 0, &old, at(180));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.max_total_num_tokens, 1000);
    assert_eq!(row.kept_total_tokens_age_ms, Some(50));
    assert!(row.kept.contains(LoadTelemetry::USED_TOKENS));
    assert_eq!(row.kept_used_tokens_age_ms, None);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_legacy_reply_must_match_the_live_generation() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1030));
    versioned_poll(&monitor, &w, at(1000), poll_response(&[(0, 0)], 2, true));
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1200));
    }
    assert_eq!(mode(1210), PollMode::Fallback);
    // The old RPC finishes before the first push under the new policy.
    generation.store(2, Ordering::Relaxed);
    let full = poll_response(&[(0, 1000), (1, 1000)], 2, true);
    versioned_poll(&monitor, &w, at(1300), full);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &pushed(1), at(1400));
    }
    assert_eq!(mode(1410), PollMode::Fallback);
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_stale_listing_can_add_a_rank_to_confirm() {
    let (monitor, w) = versioned_monitor();
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1030));
    let mut engine = [(
        Arc::clone(&w),
        Some(poll_response(&[(0, 0), (1, 0)], 2, false)),
    )];
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut engine,
        (at(1000), at(1040)),
        Some((1, 0)),
        &FxHashMap::default(),
    );
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1900));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(2000), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_new_policy_cannot_reuse_delayed_progress() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(100));
    }
    monitor.flush_pushed();
    versioned_poll(&monitor, &w, at(3000), poll_with_slots(&[(0, 1000)], 1, 4));
    for (received, sampled) in [(3100, 2000), (3200, 1000), (4100, 2000)] {
        let mut row = rank_push(1, 4);
        row.age = Duration::from_millis(received - sampled - 20);
        monitor.apply_pushed_load(&w, 0, &row, at(received));
        monitor.flush_pushed();
        if received == 3100 {
            generation.store(2, Ordering::Relaxed);
            assert_eq!(
                monitor.poll_mode_for(&w, at(3150), Duration::from_secs(1)),
                PollMode::Fallback
            );
        } else if received == 3200 {
            monitor.poll_mode_for(&w, at(4000), Duration::from_secs(1));
        }
    }
    assert_eq!(
        monitor.poll_mode_for(&w, at(5000), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_a_stale_shrink_leaves_a_rank_to_confirm() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 8), at(100));
    }
    monitor.flush_pushed();
    generation.store(2, Ordering::Relaxed);
    versioned_poll(&monitor, &w, at(2000), poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(2100));
    monitor.flush_pushed();
    assert_eq!(
        monitor.poll_mode_for(&w, at(2200), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test(start_paused = true)]
async fn rank_width_progress_credit_expires_with_the_policy() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 16));
    for (ms, age) in [(100, 3080), (1100, 1080), (2100, 2079)] {
        let mut slow = rank_push(2, 4);
        slow.age = Duration::from_millis(age);
        for rank in [0, 1] {
            monitor.apply_pushed_load(&w, rank, &slow, at(ms));
        }
        monitor.flush_pushed();
        let mode = monitor.poll_mode_for(&w, at(ms + 10), Duration::from_secs(1));
        assert_eq!(
            mode,
            if ms == 2100 {
                PollMode::Fallback
            } else {
                PollMode::Suppressed
            }
        );
        if ms == 1100 {
            generation.store(2, Ordering::Relaxed);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_changing_generation_keeps_the_confirmation_request() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = tokio::time::Instant::now().into_std();
    let at = |ms| t + Duration::from_millis(ms);
    let mode = |ms| monitor.poll_mode_for(&w, at(ms), Duration::from_secs(1));
    versioned_poll(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 8),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(30));
    monitor.flush_pushed();
    generation.store(2, Ordering::Relaxed);
    assert_eq!(mode(1000), PollMode::Fallback);
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut [(Arc::clone(&w), Some(poll_response(&[(0, 0)], 2, true)))],
        (at(1000), at(1060)),
        Some((1, 2)),
        &FxHashMap::default(),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(2, 4), at(1900));
    monitor.flush_pushed();
    assert_eq!(mode(2000), PollMode::Fallback);
}

#[tokio::test]
async fn rank_width_retraction_retires_pressure_copied_at_expansion() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    monitor.apply_pushed_load(&w, 1, &rank_push(3, 4).token_usage(0.9), at(1010));
    monitor.merge_poll(
        monitor.interval(),
        &mut monitor.pushed_reports.lock(),
        &mut [(
            Arc::clone(&w),
            Some(poll_with_slots(&[(0, 1000), (1, 1000), (2, 1000)], 3, 4)),
        )],
        (at(1000), at(1005)),
        Some((1, 1)),
        &FxHashMap::default(),
    );
    monitor.apply_pushed_load(&w, 2, &rank_push(3, 4).token_usage(0.0), at(1011));
    monitor.apply_pushed_load(&w, 0, &rank_push(3, 4).token_usage(0.2), at(1040));
    assert!(!w.is_overloaded());
    versioned_poll(&monitor, &w, at(1008), WorkerLoadResponse::default());
    assert!(!w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_delayed_advertisement_cannot_reverse_a_conflict() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), t);
    }
    monitor.flush_pushed();
    versioned_poll(&monitor, &w, at(1000), poll_response(&[(0, 0)], 1, false));
    let mut old = rank_push(2, 4);
    old.age = Duration::from_millis(180);
    monitor.apply_pushed_load(&w, 0, &old, at(1100));
    monitor.apply_pushed_load(&w, 2, &rank_push(2, 4), at(1500));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4).with_requests(1, 8), at(2010));
    versioned_poll(
        &monitor,
        &w,
        at(2000),
        poll_response(&[(0, 0), (2, 0)], 2, false),
    );
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_restart_rejects_counts_from_an_old_poll() {
    let (monitor, w) = rank_monitor("grpc://cold-swap:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(
        &monitor,
        &w,
        t,
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    let cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(1000);
    monitor.apply_pushed_load(&w, 0, &cold, at(1510));
    monitor.apply_pushed_load(&w, 0, &pushed(1), at(1520));
    let mut old = pushed(0);
    old.age = Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 0, &old, at(1530));
    let mut reply = poll_with_slots(&[(0, 2000), (2, 2000)], 2, 4);
    reply.loads[0].num_used_tokens = 1800;
    polled_between(&monitor, &w, (at(1000), at(1060)), reply);
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.max_total_num_tokens, 1000);
    assert_eq!(row.num_used_tokens, 0);
    assert_eq!(row.kept_used_tokens_age_ms, None);
    assert!(row.kept.contains(LoadTelemetry::USED_TOKENS));
}

#[tokio::test]
async fn rank_width_a_polled_restart_rejects_pre_restart_usage() {
    let (monitor, w) = rank_monitor("grpc://cold-poll:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), t);
    let mut poll = poll_with_slots(&[(0, 1000)], 1, 4);
    poll.loads[0].is_placeholder = true;
    polled_at(&monitor, &w, at(500), poll);
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(620));
    let mut old = pushed(1).used_tokens(3000).total_tokens(4000);
    old.age = Duration::from_millis(230);
    monitor.apply_pushed_load(&w, 0, &old, at(650));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    let row = &report.loads[0];
    assert_eq!(row.max_total_num_tokens, 1000);
    assert_eq!(row.kept_used_tokens_age_ms, None);
    assert!(row.kept.contains(LoadTelemetry::USED_TOKENS));
}

#[tokio::test]
async fn rank_width_a_cold_record_publishes_no_measured_usage() {
    for states_counts in [true, false] {
        let (monitor, w) = rank_monitor("grpc://cold-publication:9000");
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let warm = rank_push(1, 4).used_tokens(900).total_tokens(4000);
        monitor.apply_pushed_load(&w, 0, &warm, at(30));
        let mut cold = pushed(0).dp_rank_count(0);
        if states_counts {
            cold = cold.used_tokens(0).total_tokens(1000);
        }
        monitor.apply_pushed_load(&w, 0, &cold, at(120));
        monitor.flush_pushed();
        let report = published_report(&monitor, w.url());
        let row = &report.loads[0];
        // Neither the cold zero nor a pre-restart count reads as measured.
        assert!(
            row.kept.contains(LoadTelemetry::USED_TOKENS),
            "{states_counts}"
        );
        assert_eq!(row.kept_used_tokens_age_ms, None, "{states_counts}");
        // Only a capacity the cold record states itself stays current.
        assert_eq!(row.kept_total_tokens_age_ms, None, "{states_counts}");
        assert_eq!(
            row.kept.contains(LoadTelemetry::TOTAL_TOKENS),
            !states_counts,
            "{states_counts}"
        );
    }
}

#[tokio::test]
async fn rank_width_an_unprofiled_poll_keeps_the_restart_floor() {
    let (monitor, w) = rank_monitor("grpc://cold-unprofiled:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let warm = rank_push(1, 4).used_tokens(900).total_tokens(4000);
    monitor.apply_pushed_load(&w, 0, &warm, at(30));
    let cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(1000);
    monitor.apply_pushed_load(&w, 0, &cold, at(120));
    // An unprofiled poll replaces the cold row without measuring counts.
    polled_between(
        &monitor,
        &w,
        (at(200), at(210)),
        poll_with_slots(&[(0, 0)], 1, 4),
    );
    monitor.apply_pushed_load(&w, 0, &rank_push(1, 4), at(250));
    // A pre-restart heartbeat sampled at 60 ms arrives late.
    let mut old = rank_push(1, 4).used_tokens(900).total_tokens(4000);
    old.age = Duration::from_millis(200);
    monitor.apply_pushed_load(&w, 0, &old, at(280));
    monitor.flush_pushed();
    assert_ne!(
        published_report(&monitor, w.url()).loads[0].num_used_tokens,
        900
    );
}

#[tokio::test]
async fn rank_width_a_missing_zmq_sample_is_not_a_pinned_retraction() {
    let (registry, monitor) = build_monitor();
    let members: Vec<Arc<dyn Worker>> = (0..2)
        .map(|rank| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("tcp://localhost:31004")
                    .connection_mode(ConnectionMode::Zmq)
                    .dp_config(rank, 2)
                    .engine_connection(ScriptedAnswers::answering_loads(poll_response(
                        &[],
                        2,
                        true,
                    )))
                    .overload_defaults(OverloadThresholds {
                        waiting_requests: Some(8),
                        token_usage: None,
                    })
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w)).unwrap();
            w
        })
        .collect();
    let t = Instant::now();
    let answers = WorkerMonitor::fetch_engine_loads(
        members,
        ConnectionMode::Zmq,
        &DashMap::new(),
        &PollCounts::default(),
    )
    .await;
    for (w, poll) in answers {
        let poll = poll.unwrap();
        assert!(poll.loads.is_empty());
        assert_eq!(poll.dp_rank_count, 1);
        assert!(poll.dp_rank_count_unverified);
        let mut busy = rank_push(2, 4).with_requests(1, 8);
        busy.age = Duration::from_millis(1);
        monitor.apply_pushed_load(
            &w,
            w.dp_rank().unwrap() as i32,
            &busy,
            t + Duration::from_micros(300),
        );
        assert!(w.is_overloaded());
        polled_between(&monitor, &w, (t, t + Duration::from_millis(2)), poll);
        assert!(w.is_overloaded());
    }
}

#[test]
fn rank_width_a_zmq_rank_outside_the_reconnected_group_is_retracted() {
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31007")
            .connection_mode(ConnectionMode::Zmq)
            .dp_config(2, 3)
            .build(),
    );
    // This connection now names only ranks zero and one.
    let mut reports = Vec::new();
    WorkerMonitor::scope_to_members(&mut reports, &[w], poll_response(&[(0, 0)], 2, true));
    let report = reports.pop().flatten().unwrap();
    assert!(report.loads.is_empty());
    assert_eq!(report.dp_rank_count, 0);
}

#[tokio::test]
async fn rank_width_a_cached_row_read_after_a_restart_keeps_its_usage() {
    let (registry, monitor) = build_monitor();
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31002")
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .health_config(crate::test_support::no_health_check())
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(50));
    }
    // Rank 0 restarts cold at 100 ms. Direct ZMQ adds no transport margin.
    let cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(1000);
    monitor.apply_pushed_load(&w, 0, &cold, at(100));
    // A cached reply: rank 0 was read after the restart, rank 1 before it.
    let mut cached = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    cached.loads[0].num_used_tokens = 600;
    cached.loads[0].sampled_at = Some(at(150));
    cached.loads[1].sampled_at = Some(at(60));
    cached.sampled_at = Some(at(60));
    polled_between(&monitor, &w, (at(200), at(210)), cached);
    let report = published_report(&monitor, w.url());
    assert_eq!(report.loads[0].num_used_tokens, 600);
    assert_eq!(report.loads[0].max_total_num_tokens, 1000);
}

#[tokio::test]
async fn rank_width_a_restart_after_the_reply_rejects_its_usage_on_a_kept_push() {
    let (monitor, w) = rank_monitor("grpc://late-restart:9000");
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    polled_at(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    // Rank 1 restarts after the reply below was produced (sampled at 1060 ms).
    let cold = pushed(0).dp_rank_count(0).used_tokens(0).total_tokens(1000);
    monitor.apply_pushed_load(&w, 1, &cold, at(1080));
    monitor.apply_pushed_load(&w, 1, &rank_push(2, 4), at(1090));
    let mut full = poll_with_slots(&[(0, 2000), (1, 2000)], 2, 4);
    full.loads[1].num_used_tokens = 1800;
    polled_between(&monitor, &w, (at(1000), at(1060)), full);
    let report = published_report(&monitor, w.url());
    let row = &report.loads[1];
    assert_eq!(row.max_total_num_tokens, 1000);
    assert_eq!(row.kept_used_tokens_age_ms, None);
    assert_eq!(row.num_used_tokens, 0);
}

#[tokio::test]
async fn rank_width_a_cached_row_orders_a_placeholder_after_a_kept_push() {
    let (registry, monitor) = build_monitor();
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31003")
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new("m"))
            .health_config(crate::test_support::no_health_check())
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: None,
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).unwrap();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 1] {
        monitor.apply_pushed_load(&w, rank, &rank_push(2, 4), at(50));
    }
    // Rank 0 is busy. Its push is received during the poll below.
    let mut busy = rank_push(2, 4).with_requests(1, 8);
    busy.age = Duration::from_millis(30);
    monitor.apply_pushed_load(&w, 0, &busy, at(220));
    assert!(w.is_overloaded());
    // The cached reply read rank 0 live at 195 ms and rank 1 at 100 ms.
    let mut cached = poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4);
    cached.loads[0].num_waiting_reqs = 8;
    cached.loads[0].sampled_at = Some(at(195));
    cached.loads[1].sampled_at = Some(at(100));
    cached.sampled_at = Some(at(100));
    polled_between(&monitor, &w, (at(200), at(210)), cached);
    assert!(w.is_overloaded());
    // A cold record sampled at 192 ms predates the live 195 ms read.
    let mut cold = PushedRecord::default().dp_rank_count(0);
    cold.age = Duration::from_millis(38);
    monitor.apply_pushed_load(&w, 0, &cold, at(230));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_the_first_poll_must_match_the_live_generation() {
    for live in [1, 2] {
        let (monitor, w) = counting_monitor(Arc::default(), Arc::new(AtomicUsize::new(live)));
        let t = Instant::now();
        let report = versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
        let expected = (live == 1).then_some(1);
        assert_eq!(report.verified_dp_rank_count(), expected);
        monitor.apply_pushed_load(&w, 0, &pushed(1), t + Duration::from_secs(1));
        monitor.flush_pushed();
        assert_eq!(
            published_report(&monitor, w.url()).verified_dp_rank_count(),
            expected
        );
    }
}

#[tokio::test]
async fn rank_width_an_old_generation_can_raise_a_pre_push_floor_without_verifying_it() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    versioned_poll(&monitor, &w, t, poll_with_slots(&[(0, 1000)], 1, 4));
    generation.store(2, Ordering::Relaxed);
    let report = versioned_poll(
        &monitor,
        &w,
        at(100),
        poll_with_slots(&[(0, 1000), (1, 1000)], 2, 4),
    );
    assert_eq!(report.verified_dp_rank_count(), None);
    let mut live = pushed(1);
    live.snapshot.max_running_requests = 16;
    monitor.apply_pushed_load(&w, 0, &live, at(200));
    monitor.flush_pushed();
    let report = published_report(&monitor, w.url());
    assert_eq!(report.dp_rank_count, 2);
    assert_eq!(report.verified_dp_rank_count(), None);
    assert_eq!(
        monitor.poll_mode_for(&w, at(300), Duration::from_secs(1)),
        PollMode::Fallback
    );
}

#[tokio::test]
async fn rank_width_a_versioned_poll_counts_a_native_clear_once() {
    for delivered in [55, 65] {
        let clears = Arc::new(AtomicUsize::new(0));
        let (monitor, w) = counting_monitor_for(
            clears.clone(),
            Arc::new(AtomicUsize::new(1)),
            ConnectionMode::Zmq,
        );
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let idle = rank_push(1, 0).with_requests(0, 0);
        monitor.apply_load_observation(
            &w,
            0,
            &idle,
            at(delivered),
            Some(LoadObservation {
                sampled_at: at(50),
                revision: 0,
            }),
        );
        assert_eq!(clears.load(Ordering::Relaxed), 1);
        for (asked, measured, expected) in [(60, 50, 1), (140, 50, 1), (220, 210, 2)] {
            let mut poll = poll_response(&[(0, 0)], 1, false);
            poll.loads[0].sampled_at = Some(at(measured));
            versioned_poll(&monitor, &w, at(asked), poll);
            assert_eq!(clears.load(Ordering::Relaxed), expected);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rank_width_pre_push_confirmation_tracks_width_independently_of_known_ids() {
    for (complete, ids) in [(true, 0), (true, 3), (false, 2)] {
        let generation = Arc::new(AtomicUsize::new(1));
        let (monitor, w) = counting_monitor(Arc::default(), generation.clone());
        let t = tokio::time::Instant::now().into_std();
        let at = |ms| t + Duration::from_millis(ms);
        // Speculative IDs need not match the first verified listing.
        for rank in 0..ids {
            versioned_poll(
                &monitor,
                &w,
                at(50 * rank as u64),
                poll_response(&[(rank, 0)], 1, true),
            );
        }
        generation.store(2, Ordering::Relaxed);
        versioned_poll(
            &monitor,
            &w,
            at(200),
            poll_response(&[(0, 0), (1, 0)], 2, false),
        );
        let mut reply = poll_response(&[(0, 0)], 1, false);
        if complete {
            reply = poll_response(&[(0, 0), (1, 0)], 2, false);
        }
        monitor.merge_poll(
            monitor.interval(),
            &mut monitor.pushed_reports.lock(),
            &mut [(w.clone(), Some(reply))],
            (at(300), at(320)),
            Some((1, 2)),
            &FxHashMap::default(),
        );
        monitor.apply_pushed_load(&w, 0, &pushed(1), at(400));
        if complete {
            monitor.apply_pushed_load(&w, 1, &pushed(1), at(410));
        }
        assert_eq!(
            monitor.poll_mode_for(&w, at(450), Duration::from_secs(1)),
            if complete {
                PollMode::Suppressed
            } else {
                PollMode::Fallback
            },
            "complete={complete}"
        );
    }
}

#[tokio::test]
async fn rank_width_a_repeated_native_clear_counts_after_a_veto_leaves() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) = counting_monitor_for(
        clears.clone(),
        Arc::new(AtomicUsize::new(1)),
        ConnectionMode::Zmq,
    );
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for (rank, waiting, ms) in [(0, 0, 50), (1, 8, 51)] {
        monitor.apply_load_observation(
            &w,
            rank,
            &rank_push(2, 4).with_requests(0, waiting),
            at(ms + 2),
            Some(LoadObservation {
                sampled_at: at(ms),
                revision: 0,
            }),
        );
    }
    assert!(w.is_overloaded());
    assert_eq!(clears.load(Ordering::Relaxed), 1);

    // Rank 1 vetoed the first clear. With that rank gone, the same cached
    // sample can clear once more, even though it predates the shrink.
    for asked in [60, 140] {
        let mut poll = poll_response(&[(0, 0)], 1, false);
        poll.loads[0].sampled_at = Some(at(50));
        versioned_poll(&monitor, &w, at(asked), poll);
        assert_eq!(clears.load(Ordering::Relaxed), 2);
        assert!(!w.is_overloaded());
    }
}

#[tokio::test]
async fn rank_width_a_native_replay_must_vote_in_a_new_generation() {
    let generation = Arc::new(AtomicUsize::new(1));
    let (monitor, w) =
        counting_monitor_for(Arc::default(), generation.clone(), ConnectionMode::Zmq);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut busy = poll_response(&[(0, 0)], 1, false);
    busy.loads[0].num_waiting_reqs = 8;
    busy.loads[0].sampled_at = Some(t);
    generation.store(2, Ordering::Relaxed);
    let publish = |ms, version| publish_native(&monitor, &w, at(ms), version, Some(busy.clone()));
    publish(10, 1);
    assert!(!w.is_overloaded());
    monitor.apply_load_observation(
        &w,
        0,
        &rank_push(1, 4).with_requests(0, 8),
        at(30),
        Some(LoadObservation {
            sampled_at: t,
            revision: 0,
        }),
    );
    publish(40, 2);
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_polled_native_clear_counts_after_a_veto_leaves() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) = counting_monitor_for(
        clears.clone(),
        Arc::new(AtomicUsize::new(1)),
        ConnectionMode::Zmq,
    );
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    monitor.apply_load_observation(
        &w,
        1,
        &rank_push(2, 4).with_requests(0, 8),
        at(65),
        Some(LoadObservation {
            sampled_at: at(65),
            revision: 0,
        }),
    );
    let mut poll = poll_response(&[(0, 0)], 1, false);
    poll.loads[0].sampled_at = Some(at(50));
    versioned_poll(&monitor, &w, at(60), poll.clone());
    assert!(w.is_overloaded());
    assert_eq!(clears.load(Ordering::Relaxed), 0);
    for asked in [140, 220] {
        versioned_poll(&monitor, &w, at(asked), poll.clone());
        assert_eq!(clears.load(Ordering::Relaxed), 1);
        assert!(!w.is_overloaded());
    }
}

#[tokio::test]
async fn rank_width_only_a_stream_copy_suppresses_a_repeated_native_poll() {
    for streaming in [false, true] {
        let clears = Arc::new(AtomicUsize::new(0));
        let (monitor, w) = counting_monitor_for(
            clears.clone(),
            Arc::new(AtomicUsize::new(1)),
            ConnectionMode::Zmq,
        );
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut both = poll_response(&[(0, 0), (1, 0)], 2, false);
        both.loads[0].sampled_at = Some(at(50));
        both.loads[1].sampled_at = Some(at(51));
        if streaming {
            monitor.apply_pushed_load(&w, 0, &rank_push(2, 4).with_requests(0, 8), t);
        }
        // A poll-only writer can require consecutive idle readings to lift a veto.
        let count = if streaming { 1 } else { 2 };
        for (asked, expected) in [(60, 1), (140, count)] {
            publish_native(&monitor, &w, at(asked), 1, Some(both.clone()));
            assert_eq!(
                monitor.pushed_reports.lock().contains_key(w.url()),
                streaming
            );
            assert_eq!(clears.load(Ordering::Relaxed), expected);
        }

        // The stream's placeholder abstains. Its departure cannot make the
        // surviving rank's already counted reading vote a second time.
        let mut queued = PushedRecord::default().dp_rank_count(0);
        queued.snapshot.num_waiting_uncached_tokens = 1;
        monitor.apply_load_observation(
            &w,
            1,
            &queued,
            at(212),
            Some(LoadObservation {
                sampled_at: at(210),
                revision: 0,
            }),
        );
        assert_eq!(clears.load(Ordering::Relaxed), count);
        both.loads.pop();
        both.dp_rank_count = 1;
        versioned_poll(&monitor, &w, at(220), both);
        assert_eq!(clears.load(Ordering::Relaxed), count);
    }
}

fn publish_native(
    monitor: &WorkerMonitor,
    w: &Arc<dyn Worker>,
    at: Instant,
    generation: u64,
    reply: Option<WorkerLoadResponse>,
) {
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(w),
        vec![PollAnswer {
            received: at + Duration::from_millis(10),
            ..PollAnswer::new(
                at,
                monitor.interval(),
                Some((1, generation)),
                vec![(w.clone(), reply)]
            )
        }]
    ));
}

#[tokio::test]
async fn rank_width_a_policy_change_cannot_reverse_a_native_correction() {
    let generation = Arc::new(AtomicUsize::new(1));
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, w) =
        counting_monitor_for(clears.clone(), generation.clone(), ConnectionMode::Zmq);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut idle = poll_response(&[(0, 0)], 1, false);
    idle.sampled_at = Some(t);
    idle.loads[0].sampled_at = Some(t);
    idle.loads[0].native_revision = 1;
    publish_native(&monitor, &w, at(10), 1, Some(idle));
    generation.store(2, Ordering::Relaxed);
    for (revision, waiting, expected) in [(0, 8, 1), (1, 0, 2), (1, 0, 2)] {
        monitor.apply_load_observation(
            &w,
            0,
            &rank_push(1, 4).with_requests(0, waiting),
            at(40),
            Some(LoadObservation {
                sampled_at: t,
                revision,
            }),
        );
        assert!(!w.is_overloaded());
        assert_eq!(clears.load(Ordering::Relaxed), expected);
    }
    let mut stale = pushed(1).with_requests(1, 8);
    stale.age = Duration::from_millis(70);
    monitor.apply_pushed_load(&w, 0, &stale, at(60));
    monitor.flush_pushed();
    assert_eq!(published_report(&monitor, w.url()).sampled_at, Some(t));
}

#[tokio::test]
async fn rank_width_a_failed_initial_poll_cannot_supply_an_idle_peer() {
    let (monitor, w) = counting_monitor_for(
        Arc::default(),
        Arc::new(AtomicUsize::new(1)),
        ConnectionMode::Zmq,
    );
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut both = poll_response(&[(0, 0), (1, 0)], 2, false);
    for row in &mut both.loads {
        row.sampled_at = Some(t);
    }
    publish_native(&monitor, &w, at(10), 1, Some(both));
    publish_native(&monitor, &w, at(30), 1, None);
    let hot = rank_push(2, 4).with_requests(0, 0).token_usage(0.9);
    monitor.apply_load_observation(
        &w,
        0,
        &hot,
        at(60),
        Some(LoadObservation {
            sampled_at: at(50),
            revision: 0,
        }),
    );
    assert!(w.is_overloaded());
}

fn pinned_member(monitor: &WorkerMonitor) -> Arc<dyn Worker> {
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("tcp://localhost:31006")
            .connection_mode(ConnectionMode::Zmq)
            .dp_config(1, 2)
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: Some(0.8),
            })
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    monitor.worker_registry.register(w.clone()).unwrap();
    w
}

#[tokio::test]
async fn rank_width_an_unverified_pinned_poll_and_its_stream_copy_vote_once() {
    let clears = Arc::new(AtomicUsize::new(0));
    let (monitor, _) = counting_monitor_for(
        clears.clone(),
        Arc::new(AtomicUsize::new(1)),
        ConnectionMode::Zmq,
    );
    let w = pinned_member(&monitor);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let mut poll = poll_response(&[(1, 0)], 1, true);
    poll.loads[0].sampled_at = Some(t);
    publish_native(&monitor, &w, at(10), 1, Some(poll));
    assert_eq!(clears.load(Ordering::Relaxed), 1);
    monitor.apply_load_observation(
        &w,
        1,
        &rank_push(2, 4).with_requests(0, 0),
        at(40),
        Some(LoadObservation {
            sampled_at: t,
            revision: 0,
        }),
    );
    assert_eq!(clears.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn rank_width_a_partial_departure_cannot_retire_an_unlisted_busy_rank() {
    let (monitor, w) = versioned_monitor();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    for rank in [0, 2] {
        monitor.apply_pushed_load(&w, rank, &rank_push(3, 4).with_requests(0, 0), t);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w, 1, &pushed(0).with_requests(0, 8), at(1010));
    assert!(w.is_overloaded());
    let report = versioned_poll(
        &monitor,
        &w,
        at(1000),
        poll_response(&[(0, 1000)], 1, false),
    );
    assert!(report.verified_dp_rank_count().is_none());
    assert!(!monitor.has_receipt(w.url(), 2));
    assert!(w.is_overloaded());
}

#[tokio::test]
async fn rank_width_a_versioned_reconnect_rechecks_the_restored_kv_veto() {
    let (monitor, _) = counting_monitor_for(
        Arc::default(),
        Arc::new(AtomicUsize::new(1)),
        ConnectionMode::Zmq,
    );
    let w = pinned_member(&monitor);
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let idle = rank_push(2, 4).with_requests(0, 0);
    monitor.apply_load_observation(
        &w,
        1,
        &idle,
        at(10),
        Some(LoadObservation {
            sampled_at: t,
            revision: 0,
        }),
    );
    monitor.flush_pushed();
    publish_native(
        &monitor,
        &w,
        at(400),
        1,
        Some(WorkerLoadResponse::default()),
    );
    monitor.apply_load_observation(
        &w,
        1,
        &idle.token_usage(0.9),
        at(440),
        Some(LoadObservation {
            sampled_at: at(399),
            revision: 1,
        }),
    );
    assert!(!w.is_overloaded());
    let mut reply = poll_response(&[(1, 0)], 1, false);
    reply.loads[0].num_waiting_reqs = 8;
    reply.loads[0].sampled_at = Some(at(399));
    publish_native(&monitor, &w, at(450), 1, Some(reply));
    assert_eq!(published_report(&monitor, w.url()).total_waiting_reqs(), 0);
    assert!(w.is_overloaded());
}
