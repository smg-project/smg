use super::*;

#[tokio::test]
async fn placeholder_push_does_not_overwrite_reported_rank_sampled_at() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://mixed-cutoff.invalid:50051", "llama-3");
    registry.register(Arc::clone(&worker)).expect("register");

    let t0 = Instant::now() + Duration::from_secs(10);
    let reported = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let t_rep = t0 + Duration::from_secs(2);
    let expected_rep = t_rep - PUSHED_ONE_WAY_MARGIN;
    monitor.apply_pushed_load(&worker, 0, &reported, t_rep);
    monitor.flush_pushed();

    let aged_placeholder = common::EngineLoad {
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(0),
        age_ms: 2_000,
        ..Default::default()
    };
    let t_aged_recv = t_rep + Duration::from_millis(10);
    monitor.apply_pushed_load(&worker, 1, &aged_placeholder, t_aged_recv);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at) = snap.report(worker.url()).expect("mixed report published");
    assert_eq!(
        report.sampled_at,
        Some(expected_rep),
        "aged placeholder must not pin report.sampled_at"
    );
    assert_eq!(at, expected_rep);
    assert_eq!(report.loads.len(), 2);
    assert!(report.loads[1].is_placeholder);
    assert_eq!(report.loads[1].num_waiting_uncached_tokens, 1_000);
    assert_eq!(
        report.loads[1].sampled_at,
        Some(t_aged_recv - Duration::from_millis(2_000) - PUSHED_ONE_WAY_MARGIN)
    );

    let fresh_placeholder = common::EngineLoad {
        waiting_uncached_tokens: Some(2_500),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let t_fresh_recv = t_rep + Duration::from_millis(500);
    monitor.apply_pushed_load(&worker, 1, &fresh_placeholder, t_fresh_recv);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at) = snap.report(worker.url()).expect("refreshed mixed report");
    assert_eq!(
        report.sampled_at,
        Some(expected_rep),
        "fresh placeholder must not advance report.sampled_at past reported rank"
    );
    assert_eq!(at, expected_rep);
    assert_eq!(report.loads[1].num_waiting_uncached_tokens, 2_500);
}

#[tokio::test]
async fn load_snapshot_tracks_has_placeholder_waiting_across_lifecycle() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://ph-flag.invalid:50051", "llama-3");
    registry.register(Arc::clone(&worker)).expect("register");
    let now = Instant::now() + Duration::from_secs(5);

    assert!(!monitor.load_snapshot().has_placeholder_waiting());

    let zero_placeholder = common::EngineLoad {
        waiting_uncached_tokens: Some(0),
        dp_rank_count: Some(0),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &zero_placeholder, now);
    monitor.flush_pushed();
    assert!(!monitor.load_snapshot().has_placeholder_waiting());

    let busy_placeholder = common::EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        ..Default::default()
    };
    monitor.apply_pushed_load(
        &worker,
        0,
        &busy_placeholder,
        now + Duration::from_millis(10),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_placeholder_waiting());

    let reported = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &reported, now + Duration::from_millis(20));
    monitor.flush_pushed();
    assert!(!monitor.load_snapshot().has_placeholder_waiting());

    // Re-enter placeholder state, then evict the worker to confirm counter decrements back to 0.
    monitor.apply_pushed_load(
        &worker,
        0,
        &busy_placeholder,
        now + Duration::from_millis(30),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_placeholder_waiting());
    worker.set_status(WorkerStatus::NotReady);
    monitor.load_state.enqueue_eviction(Arc::clone(&worker));
    monitor.load_state.apply_pending_evictions();
    assert!(!monitor.load_snapshot().has_placeholder_waiting());

    // Ready worker stopped and restarted must not leave stale placeholder_waiting count.
    worker.set_status(WorkerStatus::Ready);
    monitor.apply_pushed_load(
        &worker,
        0,
        &busy_placeholder,
        now + Duration::from_millis(40),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_placeholder_waiting());
    monitor.stop().await;
    assert!(
        !monitor.load_snapshot().has_placeholder_waiting(),
        "stop must clear placeholder_waiting on Ready workers"
    );
    monitor.apply_pushed_load(&worker, 0, &reported, now + Duration::from_millis(50));
    monitor.flush_pushed();
    assert!(!monitor.load_snapshot().has_placeholder_waiting());
}

#[tokio::test]
async fn placeholder_push_derives_sampled_at_from_remaining_reported_ranks() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://superseded-ts.invalid:50051", "llama-3");
    registry.register(Arc::clone(&worker)).expect("register");

    let t_fresh = Instant::now();
    let expected_fresh = t_fresh - PUSHED_ONE_WAY_MARGIN;
    let busy_rank0 = common::EngineLoad {
        waiting_requests: 2,
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &busy_rank0, t_fresh);

    let aged_rank1 = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(2),
        age_ms: 31_000,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 1, &aged_rank1, t_fresh + Duration::from_millis(1));

    let placeholder_rank1 = common::EngineLoad {
        waiting_uncached_tokens: Some(500),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(
        &worker,
        1,
        &placeholder_rank1,
        t_fresh + Duration::from_millis(2),
    );
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at) = snap.report(worker.url()).expect("mixed report published");
    assert_eq!(
        report.sampled_at,
        Some(expected_fresh),
        "placeholder push must not preserve superseded rank's 31s-old timestamp"
    );
    assert_eq!(at, expected_fresh);

    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    assert!(
        monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .is_some(),
        "fresh busy rank 0 must remain scored after a failed poll"
    );
}
