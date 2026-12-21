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
}

#[test]
fn effective_sampled_at_prefers_oldest_reported_rank_then_oldest_placeholder() {
    let now = Instant::now() + Duration::from_secs(10);
    let ago = |ms| now - Duration::from_millis(ms);

    let empty = WorkerLoadResponse::default();
    assert_eq!(empty.effective_sampled_at(ago(50)), ago(50));

    let mixed_aged = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(ago(100)),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                sampled_at: Some(ago(2_000)),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert_eq!(mixed_aged.effective_sampled_at(now), ago(100));

    let mut mixed_fresh = mixed_aged.clone();
    mixed_fresh.loads[1].sampled_at = Some(now);
    assert_eq!(mixed_fresh.effective_sampled_at(now), ago(100));

    let mut excluded_reported = mixed_aged;
    excluded_reported.loads[0].verdict_excluded = true;
    assert_eq!(excluded_reported.effective_sampled_at(now), ago(2_000));
}
