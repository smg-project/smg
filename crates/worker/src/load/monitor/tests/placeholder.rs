use super::*;
use crate::{load::state::LoadUpdate, test_support::no_health_check};

fn worker_with_mode(url: &str, model: &str, mode: ConnectionMode) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(mode)
        .model(ModelCard::new(model))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn publish_poll_at(
    monitor: &WorkerMonitor,
    worker: &Arc<dyn Worker>,
    asked: Instant,
    answer: WorkerLoadResponse,
) {
    let run = monitor.polls.lock().run;
    let engine = vec![(Arc::clone(worker), Some(answer))];
    let members = std::slice::from_ref(worker);
    assert!(monitor.publish_polled(
        run,
        worker.model_id(),
        members,
        vec![PollAnswer::new(asked, 0, None, engine)],
    ));
}

#[tokio::test]
async fn placeholder_push_does_not_overwrite_reported_rank_sampled_at() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://mixed-cutoff.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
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
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(worker.as_ref())
        .expect("overlap ranks for mixed report");
    assert_eq!(ranks.len(), 2);
    assert_eq!(ranks[0].dp_rank, 0);
    assert!(!ranks[0].is_placeholder);
    assert_eq!(ranks[0].sampled_at, expected_rep);
    assert_eq!(ranks[0].observe_at, expected_rep);
    assert_eq!(ranks[0].waiting_tokens, 4_000);
    assert_eq!(ranks[0].waiting_reqs, 1);
    assert_eq!(ranks[1].dp_rank, 1);
    assert!(ranks[1].is_placeholder);
    assert_eq!(
        ranks[1].sampled_at,
        t_aged_recv - Duration::from_millis(2_000) - PUSHED_ONE_WAY_MARGIN
    );
    assert_eq!(
        ranks[1].observe_at,
        t_aged_recv - Duration::from_millis(2_000)
    );
    assert_eq!(ranks[1].waiting_tokens, 1_000);
    assert_eq!(ranks[1].waiting_reqs, 0);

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
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(worker.as_ref())
        .expect("overlap ranks for refreshed mixed report");
    assert_eq!(ranks[0].dp_rank, 0);
    assert_eq!(ranks[0].observe_at, expected_rep);
    assert_eq!(ranks[1].dp_rank, 1);
    assert_eq!(ranks[1].sampled_at, t_fresh_recv - PUSHED_ONE_WAY_MARGIN);
    assert_eq!(ranks[1].observe_at, t_fresh_recv);
    assert_eq!(ranks[1].waiting_tokens, 2_500);

    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Empty)]);
    let withdrawn = monitor.load_snapshot();
    assert!(
        matches!(
            withdrawn.update_for(&worker),
            Some(LoadUpdate::Withdrawn(_))
        ),
        "Empty outcome must withdraw the live mixed sample"
    );
    assert!(
        !withdrawn.has_placeholder_waiting(),
        "withdrawing a live mixed sample must clear placeholder_waiting"
    );
    assert!(withdrawn.overlap_ranks_for(worker.as_ref()).is_none());
}

#[tokio::test]
async fn placeholder_push_derives_sampled_at_from_remaining_reported_ranks() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://superseded-ts.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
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
    let t_ph_recv = t_fresh + Duration::from_millis(2);
    monitor.apply_pushed_load(&worker, 1, &placeholder_rank1, t_ph_recv);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at) = snap.report(worker.url()).expect("mixed report published");
    assert_eq!(
        report.sampled_at,
        Some(expected_fresh),
        "placeholder push must not preserve superseded rank's 31s-old timestamp"
    );
    assert_eq!(at, expected_fresh);
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(worker.as_ref())
        .expect("overlap ranks for mixed report");
    assert_eq!(ranks[0].observe_at, ranks[0].sampled_at);
    assert_eq!(ranks[0].sampled_at, expected_fresh);
    assert_eq!(ranks[1].sampled_at, t_ph_recv - PUSHED_ONE_WAY_MARGIN);
    assert_eq!(ranks[1].observe_at, t_ph_recv);

    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    let kept = monitor.load_snapshot();
    assert!(
        kept.scored_for(worker.as_ref()).is_some(),
        "fresh busy rank 0 must remain scored after a failed poll"
    );
    assert!(
        kept.has_placeholder_waiting(),
        "placeholder_waiting must survive retention in KeptForScoring"
    );
    assert!(kept.overlap_ranks_for(worker.as_ref()).is_some());

    monitor.load_state.recover(vec![]);
    let demoted = monitor.load_snapshot();
    assert!(
        !demoted.has_placeholder_waiting(),
        "demotion to AdmissionOnly must clear placeholder_waiting"
    );
    assert!(demoted.overlap_ranks_for(worker.as_ref()).is_none());
    assert!(
        demoted
            .sample_for(&worker)
            .and_then(|s| s.overlap)
            .is_some(),
        "AdmissionOnly sample keeps overlap slice while scored gate returns None"
    );
}

#[tokio::test]
async fn mixed_poll_preserves_retained_push_sampled_at_cutoff() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://mixed-poll-cutoff.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");

    let t0 = Instant::now();
    let t_push0 = t0 + Duration::from_millis(100);
    let expected_push0 = t_push0 - PUSHED_ONE_WAY_MARGIN;
    let rep = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &rep, t_push0);
    monitor.apply_pushed_load(&worker, 1, &rep, t0);
    monitor.flush_pushed();

    let poll_late = t0 + Duration::from_millis(500);
    let answer = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_late),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 0,
                sampled_at: Some(poll_late),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_waiting_reqs: 2,
                sampled_at: Some(poll_late),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &worker, t0 + Duration::from_millis(50), answer);

    let snap = monitor.load_snapshot();
    let (report, at) = snap.report(worker.url()).expect("mixed poll published");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(expected_push0),
        "fallback poll must not advance report.sampled_at past retained push"
    );
    assert_eq!(at, expected_push0);

    let worker2 = worker_with_mode(
        "grpc://mixed-poll-early.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker2)).expect("register");
    let t_push_late = t0 + Duration::from_millis(300);
    monitor.apply_pushed_load(&worker2, 0, &rep, t_push_late);
    monitor.apply_pushed_load(&worker2, 1, &rep, t0);
    monitor.flush_pushed();

    let poll_early = t0 + Duration::from_millis(200);
    let early_answer = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_early),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(poll_early),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                sampled_at: Some(poll_early),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker2,
        t0 + Duration::from_millis(50),
        early_answer,
    );

    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(worker2.url())
        .expect("early mixed poll published");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(poll_early),
        "mixed poll must preserve min(retained_push_cutoff, poll_received)"
    );
    assert_eq!(at, poll_early);

    let worker3 = worker_with_mode(
        "grpc://mixed-poll-multi-retain.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker3)).expect("register");
    let rep4 = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(4),
        ..Default::default()
    };
    let stale_rep4 = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(4),
        age_ms: 31_000,
        ..Default::default()
    };
    for rank in 0..4 {
        monitor.apply_pushed_load(&worker3, rank, &rep4, t0);
    }
    monitor.flush_pushed();

    let t_multi_fresh = t0 + Duration::from_millis(100);
    let expected_multi_fresh = t_multi_fresh - PUSHED_ONE_WAY_MARGIN;
    monitor.apply_pushed_load(&worker3, 0, &rep4, t_multi_fresh);
    monitor.apply_pushed_load(
        &worker3,
        1,
        &stale_rep4,
        t_multi_fresh + Duration::from_millis(1),
    );
    let multi_answer = WorkerLoadResponse {
        dp_rank_count: 4,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_late),
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                num_waiting_reqs: 1,
                sampled_at: Some(poll_late),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker3,
        t0 + Duration::from_millis(50),
        multi_answer,
    );

    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(worker3.url())
        .expect("multi-retained mixed poll published");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(expected_multi_fresh),
        "mixed poll with multiple retained pushes must use newest retained reported rank like sync_sampled_at"
    );
    assert_eq!(at, expected_multi_fresh);
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker3), LoadOutcome::Failed)]);
    assert!(
        monitor
            .load_snapshot()
            .scored_for(worker3.as_ref())
            .is_some(),
        "mixed poll with a fresh retained push must stay KeptForScoring on failure, matching flush"
    );

    let worker4 = worker_with_mode(
        "grpc://mixed-poll-multi-early.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker4)).expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&worker4, rank, &rep4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&worker4, 0, &rep4, t_push_late);
    monitor.apply_pushed_load(
        &worker4,
        1,
        &stale_rep4,
        t_push_late + Duration::from_millis(1),
    );
    let multi_early = WorkerLoadResponse {
        dp_rank_count: 4,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_early),
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                sampled_at: Some(poll_early),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker4,
        t0 + Duration::from_millis(50),
        multi_early,
    );
    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(worker4.url())
        .expect("multi-retained early mixed poll published");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(poll_early),
        "mixed poll with multiple retained pushes must still cap at poll_received"
    );
    assert_eq!(at, poll_early);
}

#[tokio::test]
async fn mixed_push_poll_and_zmq_preserve_per_rank_observe_at() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();

    let grpc_poll_mix = worker_with_mode(
        "grpc://mixed-poll-ph.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&grpc_poll_mix))
        .expect("register");
    let rep = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(2_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let ph = common::EngineLoad {
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(0),
        age_ms: 50,
        ..Default::default()
    };
    let t_ph = t0 + Duration::from_millis(100);
    monitor.apply_pushed_load(&grpc_poll_mix, 0, &rep, t0);
    monitor.apply_pushed_load(&grpc_poll_mix, 1, &ph, t_ph);
    monitor.flush_pushed();

    let poll_at = t0 + Duration::from_millis(500);
    let poll_answer = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_at),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 2_000,
                sampled_at: Some(poll_at),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                sampled_at: Some(poll_at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &grpc_poll_mix,
        t0 + Duration::from_millis(50),
        poll_answer,
    );

    let snap = monitor.load_snapshot();
    let (report, _) = snap
        .report(grpc_poll_mix.url())
        .expect("mixed poll with retained placeholder");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(grpc_poll_mix.as_ref())
        .expect("overlap ranks in mixed Poll publication");
    assert_eq!(ranks.len(), 2);
    assert!(!ranks[0].is_placeholder);
    assert_eq!(ranks[0].sampled_at, poll_at);
    assert_eq!(ranks[0].observe_at, poll_at);
    assert!(ranks[1].is_placeholder);
    assert_eq!(
        ranks[1].sampled_at,
        t_ph - Duration::from_millis(50) - PUSHED_ONE_WAY_MARGIN
    );
    assert_eq!(
        ranks[1].observe_at,
        t_ph - Duration::from_millis(50),
        "retained pushed gRPC placeholder must keep un-margined observe_at inside a Poll report"
    );

    let grpc_events_mix = worker_with_mode(
        "grpc://polled-ph-events.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&grpc_events_mix))
        .expect("register");
    monitor.apply_pushed_load(&grpc_events_mix, 0, &rep, t0);
    monitor.apply_pushed_load(&grpc_events_mix, 1, &rep, t0);
    monitor.flush_pushed();

    let poll_ph_at = t0 + Duration::from_millis(200);
    let polled_ph = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_ph_at),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 3_000,
                sampled_at: Some(poll_ph_at),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_uncached_tokens: 1_500,
                sampled_at: Some(poll_ph_at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &grpc_events_mix,
        t0 + Duration::from_millis(50),
        polled_ph,
    );

    let t_next = t0 + Duration::from_millis(300);
    monitor.apply_pushed_load(&grpc_events_mix, 0, &rep, t_next);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, _) = snap
        .report(grpc_events_mix.url())
        .expect("events publication with polled placeholder");
    assert_eq!(report.source, LoadReportSource::Events);
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(grpc_events_mix.as_ref())
        .expect("overlap ranks in mixed Events publication");
    assert_eq!(ranks.len(), 2);
    assert_eq!(ranks[0].sampled_at, t_next - PUSHED_ONE_WAY_MARGIN);
    assert_eq!(ranks[0].observe_at, t_next - PUSHED_ONE_WAY_MARGIN);
    assert!(ranks[1].is_placeholder);
    assert_eq!(ranks[1].sampled_at, poll_ph_at);
    assert_eq!(
        ranks[1].observe_at, poll_ph_at,
        "polled placeholder must not gain a spurious +20ms margin inside an Events report"
    );

    let zmq = worker_with_mode("tcp://zmq-ph.invalid:31000", "llama-3", ConnectionMode::Zmq);
    registry.register(Arc::clone(&zmq)).expect("register");
    let t_zmq = t0 + Duration::from_millis(20);
    let zmq_ph = common::EngineLoad {
        waiting_uncached_tokens: Some(800),
        dp_rank_count: Some(0),
        age_ms: 5,
        ..Default::default()
    };
    monitor.apply_pushed_load(&zmq, 0, &rep, t0);
    monitor.apply_pushed_load(&zmq, 1, &zmq_ph, t_zmq);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, _) = snap.report(zmq.url()).expect("zmq events publication");
    assert_eq!(report.source, LoadReportSource::Events);
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(zmq.as_ref())
        .expect("overlap ranks for ZMQ worker");
    assert_eq!(ranks.len(), 2);
    assert_eq!(ranks[0].sampled_at, t0);
    assert_eq!(ranks[0].observe_at, t0);
    assert!(ranks[1].is_placeholder);
    assert_eq!(ranks[1].sampled_at, t_zmq - Duration::from_millis(5));
    assert_eq!(
        ranks[1].observe_at,
        t_zmq - Duration::from_millis(5),
        "ZMQ pushed placeholder must not gain a spurious +20ms margin"
    );
}

#[tokio::test]
async fn overlap_ranks_exclude_verdict_excluded_busy_rank() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://excluded-busy.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");

    let t0 = Instant::now();
    let busy_rank0 = common::EngineLoad {
        waiting_requests: 3,
        waiting_uncached_tokens: Some(6_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let ph_rank1 = common::EngineLoad {
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &busy_rank0, t0);
    monitor.apply_pushed_load(&worker, 1, &ph_rank1, t0 + Duration::from_millis(10));
    monitor.flush_pushed();

    let updated_busy = common::EngineLoad {
        waiting_requests: 4,
        waiting_uncached_tokens: Some(7_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &updated_busy, t0 + Duration::from_millis(20));

    let poll_at = t0 + Duration::from_millis(60);
    let partial_poll = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            is_placeholder: true,
            num_waiting_uncached_tokens: 1_000,
            sampled_at: Some(poll_at),
            ..Default::default()
        }],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(50),
        partial_poll,
    );

    let snap = monitor.load_snapshot();
    let (report, _) = snap
        .report(worker.url())
        .expect("partial poll with excluded busy rank");
    assert_eq!(report.loads.len(), 2);
    assert!(report.loads[0].verdict_excluded);
    assert!(!report.loads[1].verdict_excluded);
    assert!(snap.has_placeholder_waiting());
    let ranks = snap
        .overlap_ranks_for(worker.as_ref())
        .expect("overlap ranks for current waiting placeholder");
    assert_eq!(
        ranks.len(),
        1,
        "verdict_excluded busy rank must not appear in overlap_ranks_for"
    );
    assert_eq!(ranks[0].dp_rank, 1);
    assert!(ranks[0].is_placeholder);
    assert_eq!(ranks[0].waiting_tokens, 1_000);
    assert_eq!(ranks[0].waiting_reqs, 0);
    assert_eq!(ranks[0].observe_at, poll_at);

    let t_next = t0 + Duration::from_millis(100);
    let next_ph = common::EngineLoad {
        waiting_uncached_tokens: Some(1_500),
        dp_rank_count: Some(0),
        age_ms: 10,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 1, &next_ph, t_next);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, _) = snap
        .report(worker.url())
        .expect("pushed events with excluded busy rank");
    assert_eq!(report.loads.len(), 2);
    assert!(report.loads[0].verdict_excluded);
    let ranks = snap
        .overlap_ranks_for(worker.as_ref())
        .expect("overlap ranks after follow-up placeholder push");
    assert_eq!(
        ranks.len(),
        1,
        "verdict_excluded busy rank must remain excluded after Events republish"
    );
    assert!(ranks[0].is_placeholder);
    assert_eq!(ranks[0].waiting_tokens, 1_500);
    assert_eq!(ranks[0].observe_at, t_next - Duration::from_millis(10));
}

#[tokio::test]
async fn stale_busy_push_with_fresh_idle_push_demotes_to_admission_only_on_failure() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let t_fresh = t0 + Duration::from_millis(100);
    let expected_fresh = t_fresh - PUSHED_ONE_WAY_MARGIN;
    let t_stale_recv = t_fresh + Duration::from_millis(1);
    let expected_stale = t_stale_recv - Duration::from_millis(31_000) - PUSHED_ONE_WAY_MARGIN;
    let poll_asked = t0 + Duration::from_millis(50);
    let poll_late = t0 + Duration::from_millis(500);

    let idle4 = common::EngineLoad {
        dp_rank_count: Some(4),
        ..Default::default()
    };
    let fresh_busy4 = common::EngineLoad {
        running_requests: 1,
        dp_rank_count: Some(4),
        ..Default::default()
    };
    let stale_busy4 = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(4),
        age_ms: 31_000,
        ..Default::default()
    };
    let idle_poll = || WorkerLoadResponse {
        dp_rank_count: 4,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_late),
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                sampled_at: Some(poll_late),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let mixed_stale = worker_with_mode(
        "grpc://mixed-stale-busy.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_stale))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_stale, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&mixed_stale, 0, &idle4, t_fresh);
    monitor.apply_pushed_load(&mixed_stale, 1, &stale_busy4, t_stale_recv);
    publish_poll_at(&monitor, &mixed_stale, poll_asked, idle_poll());

    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(mixed_stale.url())
        .expect("mixed poll with fresh idle + stale busy push published");
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(expected_fresh),
        "mixed poll must preserve fresh retained push report timestamp"
    );
    assert_eq!(at, expected_fresh);
    assert_eq!(report.loads[1].sampled_at, Some(expected_stale));
    assert!(snap.scored_for(mixed_stale.as_ref()).is_some());

    monitor
        .load_state
        .publish(vec![(Arc::clone(&mixed_stale), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(after.report(mixed_stale.url()).is_none());
    assert!(
        after.scored_for(mixed_stale.as_ref()).is_none(),
        "stale busy push must demote to AdmissionOnly on failure despite fresh idle push"
    );
    assert!(after.report_or_kept(mixed_stale.url()).is_none());
    assert_eq!(
        after.report_for(&mixed_stale).map(|(_, ts)| ts),
        Some(expected_fresh),
        "AdmissionOnly sample must remain available with preserved report timestamp"
    );

    let mixed_polled_busy = worker_with_mode(
        "grpc://mixed-polled-fresh-busy.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_polled_busy))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_polled_busy, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&mixed_polled_busy, 0, &idle4, t_fresh);
    monitor.apply_pushed_load(&mixed_polled_busy, 1, &stale_busy4, t_stale_recv);
    let mut polled_busy = idle_poll();
    polled_busy.loads[2].num_running_reqs = 1;
    publish_poll_at(&monitor, &mixed_polled_busy, poll_asked, polled_busy);
    assert_eq!(
        monitor
            .load_snapshot()
            .report(mixed_polled_busy.url())
            .map(|(_, ts)| ts),
        Some(expected_fresh)
    );
    monitor
        .load_state
        .publish(vec![(Arc::clone(&mixed_polled_busy), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(after.report(mixed_polled_busy.url()).is_none());
    assert!(
        after.scored_for(mixed_polled_busy.as_ref()).is_some(),
        "fresh polled busy rank must keep KeptForScoring on failure"
    );

    let mixed_polled_stale_report = worker_with_mode(
        "grpc://mixed-polled-stale-report.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_polled_stale_report))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_polled_stale_report, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&mixed_polled_stale_report, 1, &stale_busy4, t_stale_recv);
    let mut polled_busy = idle_poll();
    polled_busy.loads[2].num_running_reqs = 1;
    publish_poll_at(
        &monitor,
        &mixed_polled_stale_report,
        poll_asked,
        polled_busy,
    );
    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(mixed_polled_stale_report.url())
        .expect("mixed poll with stale push + fresh polled busy rank published");
    assert_eq!(at, expected_stale);
    assert_eq!(report.sampled_at, Some(expected_stale));
    assert_eq!(report.loads[2].sampled_at, Some(poll_late));
    assert!(snap
        .scored_for(mixed_polled_stale_report.as_ref())
        .is_some());
    monitor.load_state.publish(vec![(
        Arc::clone(&mixed_polled_stale_report),
        LoadOutcome::Failed,
    )]);
    let after = monitor.load_snapshot();
    assert!(after.report(mixed_polled_stale_report.url()).is_none());
    assert!(
        after
            .scored_for(mixed_polled_stale_report.as_ref())
            .is_none(),
        "stale report timestamp must demote to AdmissionOnly despite fresh polled busy rank"
    );
    assert!(after
        .report_or_kept(mixed_polled_stale_report.url())
        .is_none());
    assert_eq!(
        after
            .report_for(&mixed_polled_stale_report)
            .map(|(_, ts)| ts),
        Some(expected_stale),
        "AdmissionOnly sample must remain available at expected_stale"
    );

    let placeholder = common::EngineLoad {
        dp_rank_count: Some(0),
        ..Default::default()
    };
    let mixed_buffered_placeholder = worker_with_mode(
        "grpc://mixed-polled-stale-buffered-placeholder.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_buffered_placeholder))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_buffered_placeholder, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&mixed_buffered_placeholder, 1, &stale_busy4, t_stale_recv);
    monitor.apply_pushed_load_sent_by(&mixed_buffered_placeholder, 3, &placeholder, t_fresh, t0);
    let mut polled_busy = idle_poll();
    polled_busy.loads[2].num_running_reqs = 1;
    publish_poll_at(
        &monitor,
        &mixed_buffered_placeholder,
        poll_asked,
        polled_busy,
    );
    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(mixed_buffered_placeholder.url())
        .expect("mixed poll with stale real push + buffered placeholder published");
    assert_eq!(at, expected_stale);
    assert_eq!(report.sampled_at, Some(expected_stale));
    assert!(report.loads[3].is_placeholder);
    assert_eq!(report.loads[2].sampled_at, Some(poll_late));
    monitor.load_state.publish(vec![(
        Arc::clone(&mixed_buffered_placeholder),
        LoadOutcome::Failed,
    )]);
    let after = monitor.load_snapshot();
    assert!(after.report(mixed_buffered_placeholder.url()).is_none());
    assert!(
        after
            .scored_for(mixed_buffered_placeholder.as_ref())
            .is_none(),
        "buffered placeholder must not keep stale mixed report KeptForScoring on failure"
    );
    assert!(after
        .report_or_kept(mixed_buffered_placeholder.url())
        .is_none());
    assert_eq!(
        after
            .report_for(&mixed_buffered_placeholder)
            .map(|(_, ts)| ts),
        Some(expected_stale),
        "AdmissionOnly sample must remain available at expected_stale"
    );

    let mixed_stale_poll_cutoff = worker_with_mode(
        "grpc://mixed-stale-poll-cutoff-buffered.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_stale_poll_cutoff))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_stale_poll_cutoff, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load_sent_by(
        &mixed_stale_poll_cutoff,
        1,
        &fresh_busy4,
        t_fresh,
        expected_stale,
    );
    let mut stale_poll = WorkerLoadResponse {
        dp_rank_count: 4,
        source: LoadReportSource::Poll,
        sampled_at: Some(expected_stale),
        loads: (0..4)
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                sampled_at: Some(expected_stale),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    stale_poll.loads[2].num_running_reqs = 1;
    publish_poll_at(&monitor, &mixed_stale_poll_cutoff, poll_asked, stale_poll);
    let snap = monitor.load_snapshot();
    let (report, _, _, fresh) = snap
        .report_fresh_for_worker(&mixed_stale_poll_cutoff)
        .expect("mixed stale poll with buffered busy push published");
    assert_eq!(report.loads[1].num_running_reqs, 1);
    assert_eq!(
        fresh,
        Some([None, Some(expected_fresh), None, None].as_slice())
    );
    monitor.load_state.publish(vec![(
        Arc::clone(&mixed_stale_poll_cutoff),
        LoadOutcome::Failed,
    )]);
    let after = monitor.load_snapshot();
    assert!(
        after.scored_for(mixed_stale_poll_cutoff.as_ref()).is_none(),
        "buffered push must not lift report freshness past stale poll receipt cutoff"
    );

    let mixed_placeholder_only = worker_with_mode(
        "grpc://mixed-polled-fresh-buffered-placeholder.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_placeholder_only))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_placeholder_only, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load_sent_by(
        &mixed_placeholder_only,
        3,
        &placeholder,
        t_fresh,
        expected_stale,
    );
    let mut polled_busy = idle_poll();
    polled_busy.loads[2].num_running_reqs = 1;
    publish_poll_at(&monitor, &mixed_placeholder_only, poll_asked, polled_busy);
    let snap = monitor.load_snapshot();
    let (report, _, _, fresh) = snap
        .report_fresh_for_worker(&mixed_placeholder_only)
        .expect("mixed fresh poll with buffered placeholder published");
    assert!(report.loads[3].is_placeholder);
    assert_eq!(
        fresh,
        Some([None, None, None, Some(expected_fresh)].as_slice())
    );
    monitor.load_state.publish(vec![(
        Arc::clone(&mixed_placeholder_only),
        LoadOutcome::Failed,
    )]);
    let after = monitor.load_snapshot();
    assert!(
        after.scored_for(mixed_placeholder_only.as_ref()).is_some(),
        "fresh buffered placeholder without stale reported push must stay KeptForScoring on failure"
    );

    let flush_stale = worker_with_mode(
        "grpc://flush-stale-busy.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&flush_stale))
        .expect("register");
    monitor.apply_pushed_load(&flush_stale, 0, &idle4, t_fresh);
    monitor.apply_pushed_load(&flush_stale, 1, &stale_busy4, t_stale_recv);
    monitor.flush_pushed();
    assert_eq!(
        monitor
            .load_snapshot()
            .report(flush_stale.url())
            .map(|(_, ts)| ts),
        Some(expected_fresh)
    );
    monitor
        .load_state
        .publish(vec![(Arc::clone(&flush_stale), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(
        after.scored_for(flush_stale.as_ref()).is_none(),
        "flushed fresh idle + stale busy push must also demote to AdmissionOnly on failure"
    );
    assert_eq!(
        after.report_for(&flush_stale).map(|(_, ts)| ts),
        Some(expected_fresh)
    );

    let mixed_pushed_busy = worker_with_mode(
        "grpc://mixed-pushed-fresh-busy.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&mixed_pushed_busy))
        .expect("register");
    for rank in 0..4 {
        monitor.apply_pushed_load(&mixed_pushed_busy, rank, &idle4, t0);
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&mixed_pushed_busy, 0, &fresh_busy4, t_fresh);
    monitor.apply_pushed_load(&mixed_pushed_busy, 1, &stale_busy4, t_stale_recv);
    publish_poll_at(&monitor, &mixed_pushed_busy, poll_asked, idle_poll());
    monitor
        .load_state
        .publish(vec![(Arc::clone(&mixed_pushed_busy), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(after.report(mixed_pushed_busy.url()).is_none());
    assert!(
        after.scored_for(mixed_pushed_busy.as_ref()).is_some(),
        "fresh pushed busy rank must keep KeptForScoring on failure"
    );
}

type PushedRow = (i32, i32, Option<u32>);

fn pushed_figures(
    monitor: &WorkerMonitor,
    worker: &Arc<dyn Worker>,
) -> Option<(LoadReportSource, i32, Vec<PushedRow>)> {
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(worker.as_ref())?;
    let rows: Vec<_> = sample
        .load
        .loads
        .iter()
        .map(|r| {
            (
                r.dp_rank,
                r.num_waiting_uncached_tokens,
                r.prefill_pending_tokens,
            )
        })
        .collect();
    if sample
        .load
        .current_ranks()
        .any(|r| r.prefill_pending_tokens.is_some())
    {
        assert!(
            snap.has_prefill_pending(),
            "has_prefill_pending must be true whenever a scored current rank carries prefill_pending_tokens"
        );
    }
    Some((sample.load.source, sample.load.dp_rank_count, rows))
}

fn push_with_both(
    tokens: Option<u32>,
    waiting: Option<u32>,
    placeholder: bool,
) -> common::EngineLoad {
    common::EngineLoad {
        dp_rank_count: Some(u32::from(!placeholder)),
        dp_rank_mask: Some(0b1),
        waiting_uncached_tokens: waiting,
        prefill_pending_tokens: tokens,
        ..Default::default()
    }
}

#[tokio::test]
async fn prefill_pending_rides_with_waiting_tokens_through_full_u32_and_replay_dedup() {
    let t0 = Instant::now() + Duration::from_secs(1);
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode("grpc://pp-full.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&worker)).expect("register");

    monitor.publish_ready([Arc::clone(&worker)], false);
    assert_eq!(pushed_figures(&monitor, &worker), None);
    assert!(!monitor.load_snapshot().has_prefill_pending());

    for (step, tokens) in [(0u64, 9_000_u32), (1, 20_000_000), (2, u32::MAX)] {
        let wait = tokens.min(i32::MAX as u32);
        monitor.apply_pushed_load(
            &worker,
            0,
            &push_with_both(Some(tokens), Some(wait), false),
            t0 + Duration::from_millis(step),
        );
        monitor.flush_pushed();
        assert_eq!(
            pushed_figures(&monitor, &worker),
            Some((
                LoadReportSource::Events,
                1,
                vec![(0, wait as i32, Some(tokens))]
            ))
        );
    }

    // Exact replay with unchanged prefill_pending_tokens is skipped and keeps publication.
    let before = monitor.load_snapshot();
    let before_pub = before
        .scored_for(worker.as_ref())
        .expect("scored")
        .0
        .publication;
    let existing = Arc::new(before.get(worker.url()).expect("live report").clone());
    let skipped = monitor.load_state.publish(vec![(
        Arc::clone(&worker),
        LoadOutcome::report(Arc::clone(&existing)).replayed(),
    )]);
    assert_eq!(skipped, 1, "identical replay must be skipped");
    assert_eq!(
        monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .expect("scored")
            .0
            .publication,
        before_pub
    );

    // Replay changing only prefill_pending_tokens is NOT skipped and advances publication.
    let mut changed = (*existing).clone();
    changed.loads[0].prefill_pending_tokens = Some(12_345);
    let skipped = monitor.load_state.publish(vec![(
        Arc::clone(&worker),
        LoadOutcome::report(Arc::new(changed)).replayed(),
    )]);
    assert_eq!(
        skipped, 0,
        "replay with changed prefill_pending_tokens must publish"
    );
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((
            LoadReportSource::Events,
            1,
            vec![(0, i32::MAX, Some(12_345))]
        ))
    );
    assert_ne!(
        monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .expect("scored")
            .0
            .publication,
        before_pub
    );

    // Omitting prefill_pending_tokens clears the field and presence counter.
    monitor.apply_pushed_load(
        &worker,
        0,
        &push_with_both(None, Some(0), false),
        t0 + Duration::from_millis(3),
    );
    monitor.flush_pushed();
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((LoadReportSource::Events, 1, vec![(0, 0, None)]))
    );
    assert!(!monitor.load_snapshot().has_prefill_pending());
}

#[tokio::test]
async fn prefill_pending_matches_waiting_across_polls_placeholders_foreign_ranks_and_empty_width() {
    let t0 = Instant::now() + Duration::from_secs(1);
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode("grpc://pp-poll.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&worker)).expect("register");

    // 1. Buffered older two-rank placeholder poll behind newer mask-1 push preserves both figures.
    let ph_push = push_with_both(Some(6_000), Some(6_000), true);
    monitor.apply_pushed_load(&worker, 0, &ph_push, t0);
    monitor.flush_pushed();
    let two_rank_ph = || WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    for (offset, flush_first) in [(0u64, false), (10, true)] {
        let base = t0 + Duration::from_millis(offset);
        monitor.apply_pushed_load(&worker, 0, &ph_push, base + Duration::from_millis(18));
        if flush_first {
            monitor.flush_pushed();
        }
        publish_poll_at(
            &monitor,
            &worker,
            base + Duration::from_millis(15),
            two_rank_ph(),
        );
        assert_eq!(
            pushed_figures(&monitor, &worker),
            Some((
                LoadReportSource::Events,
                2,
                vec![(0, 6_000, Some(6_000))]
            )),
            "buffered older poll keeps newer push for both waiting and prefill (flushed={flush_first})"
        );
    }

    // 2. Newer rank-0 placeholder poll replaces both waiting and prefill with the polled row.
    let one_rank_ph = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(40),
        one_rank_ph,
    );
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((LoadReportSource::Poll, 2, vec![(0, 0, None)]))
    );
    assert!(!monitor.load_snapshot().has_prefill_pending());

    // 3. Zero-capacity foreign-rank [1] poll in both flush orders matches waiting's fate.
    let foreign_rank1 = || WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            max_running_requests: 64,
            ..Default::default()
        }],
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &ph_push, t0 + Duration::from_millis(50));
    monitor.flush_pushed();
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(52),
        foreign_rank1(),
    );
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((LoadReportSource::Poll, 2, vec![(1, 0, None)]))
    );
    assert!(
        !monitor.load_snapshot().has_prefill_pending(),
        "flushed foreign-rank poll must leave has_prefill_pending false"
    );

    monitor.apply_pushed_load(&worker, 0, &ph_push, t0 + Duration::from_millis(60));
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(62),
        foreign_rank1(),
    );
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((
            LoadReportSource::Poll,
            3,
            vec![(0, 6_000, Some(6_000)), (1, 0, None)]
        ))
    );
    assert!(
        !monitor.load_snapshot().has_prefill_pending(),
        "excluded rank-0 row must not keep has_prefill_pending true"
    );

    // 4. OverloadWriter width-only empty poll dp_poll(2, &[], 0) after push (both flush orders).
    let publish_versioned = |asked: Instant, answer: WorkerLoadResponse| {
        let run = monitor.polls.lock().run;
        let engine = vec![(Arc::clone(&worker), Some(answer))];
        let members = std::slice::from_ref(&worker);
        assert!(monitor.publish_polled(
            run,
            worker.model_id(),
            members,
            vec![PollAnswer::new(asked, 0, Some((1, 1)), engine)],
        ));
    };
    let empty_width2 = || WorkerLoadResponse {
        dp_rank_count: 2,
        loads: Vec::new(),
        ..Default::default()
    };
    let mask1 = push_with_both(Some(6_000), Some(6_000), false);
    monitor.apply_pushed_load(&worker, 0, &mask1, t0 + Duration::from_millis(70));
    monitor.flush_pushed();
    publish_versioned(t0 + Duration::from_millis(72), empty_width2());
    assert_eq!(pushed_figures(&monitor, &worker), None);

    monitor.apply_pushed_load(&worker, 0, &mask1, t0 + Duration::from_millis(80));
    publish_versioned(t0 + Duration::from_millis(82), empty_width2());
    assert_eq!(
        pushed_figures(&monitor, &worker),
        Some((LoadReportSource::Events, 2, vec![(0, 6_000, Some(6_000))])),
        "unflushed empty width-2 poll carries dp_rank_count=2 identically for waiting and prefill"
    );
}

#[tokio::test]
async fn prefill_pending_follows_incarnation_isolation_and_snapshot_lifecycle() {
    let t0 = Instant::now() + Duration::from_secs(1);
    let (registry, monitor) = build_monitor();
    let push_12k = push_with_both(Some(12_000), Some(12_000), false);

    // 1. Regular -> Prefill replacement immediately isolates successor before push or eviction.
    let reg = worker_with_mode("grpc://pp-role.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&reg)).expect("register");
    monitor.apply_pushed_load(&reg, 0, &push_12k, t0);
    monitor.flush_pushed();
    assert_eq!(
        pushed_figures(&monitor, &reg),
        Some((LoadReportSource::Events, 1, vec![(0, 12_000, Some(12_000))]))
    );

    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://pp-role.invalid:50051")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    prefill.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::clone(&prefill));
    assert_eq!(pushed_figures(&monitor, &prefill), None);

    // 2. Same-engine successor before eviction sees None, and its [0, 1] poll yields None.
    let old = worker_with_mode("grpc://pp-succ.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&old)).expect("register");
    monitor.apply_pushed_load(&old, 0, &push_12k, t0);
    monitor.flush_pushed();
    let next = worker_with_mode("grpc://pp-succ.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register_or_replace(Arc::clone(&next));
    assert_eq!(pushed_figures(&monitor, &next), None);
    let multi_poll = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &next, t0 + Duration::from_millis(5), multi_poll);
    assert_eq!(
        pushed_figures(&monitor, &next),
        Some((LoadReportSource::Poll, 2, vec![(0, 0, None), (1, 0, None)]))
    );

    // 3. Different-engine SGLang -> MLX late push from old does not appear on new.
    let sgl: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://pp-eng.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    sgl.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&sgl)).expect("register");
    monitor.apply_pushed_load(&sgl, 0, &push_12k, t0);
    monitor.flush_pushed();
    let mlx: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://pp-eng.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Mlx)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    mlx.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::clone(&mlx));
    monitor.apply_pushed_load(&sgl, 0, &push_12k, t0 + Duration::from_millis(1));
    monitor.flush_pushed();
    assert_eq!(pushed_figures(&monitor, &mlx), None);

    // Clear replaced predecessors (non-owner Failed clears `reg`, eviction clears `sgl`) so the
    // peer retirement check below observes `worker_b` alone.
    monitor
        .load_state
        .publish(vec![(Arc::clone(&prefill), LoadOutcome::Failed)]);
    monitor.evict_worker_loads(&sgl);
    monitor.flush_pending_evictions();
    assert!(
        !monitor.load_snapshot().has_prefill_pending(),
        "non-owner Failed and predecessor eviction must bring prefill_pending back to 0"
    );

    // 4. Failed poll demotion, NotReady eviction, retirement, recover, stop, and atomic presence.
    let worker_a = worker_with_mode("grpc://pp-a.invalid:50051", "m", ConnectionMode::Grpc);
    let worker_b = worker_with_mode("grpc://pp-b.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&worker_a)).expect("reg a");
    registry.register(Arc::clone(&worker_b)).expect("reg b");
    let mut busy = push_with_both(Some(5_000), Some(5_000), false);
    busy.running_requests = 1;
    monitor.apply_pushed_load(&worker_a, 0, &busy, t0);
    monitor.flush_pushed();
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker_a), LoadOutcome::Failed)]);
    assert_eq!(
        pushed_figures(&monitor, &worker_a),
        Some((LoadReportSource::Events, 1, vec![(0, 5_000, Some(5_000))]))
    );
    monitor
        .load_state
        .backdate_sample_for_test(worker_a.url(), KEPT_REPORT_LIFE + Duration::from_secs(1));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker_a), LoadOutcome::Failed)]);
    assert_eq!(pushed_figures(&monitor, &worker_a), None);

    monitor.apply_pushed_load(&worker_a, 0, &busy, t0 + Duration::from_millis(5));
    monitor.flush_pushed();
    worker_a.set_status(WorkerStatus::NotReady);
    monitor.evict_worker_loads(&worker_a);
    monitor.flush_pending_evictions();
    assert_eq!(pushed_figures(&monitor, &worker_a), None);

    worker_a.set_status(WorkerStatus::Ready);
    monitor.apply_pushed_load(&worker_a, 0, &busy, t0 + Duration::from_millis(10));
    monitor.apply_pushed_load(
        &worker_b,
        0,
        &push_with_both(Some(8_000), Some(8_000), false),
        t0 + Duration::from_millis(10),
    );
    monitor.flush_pushed();
    monitor.retire_pushed_loads(&worker_a);
    assert_eq!(pushed_figures(&monitor, &worker_a), None);
    assert_eq!(
        pushed_figures(&monitor, &worker_b),
        Some((LoadReportSource::Events, 1, vec![(0, 8_000, Some(8_000))]))
    );
    assert!(monitor.load_snapshot().has_prefill_pending());

    monitor.load_state.recover(vec![]);
    assert_eq!(pushed_figures(&monitor, &worker_b), None);
    assert!(!monitor.load_snapshot().has_prefill_pending());

    monitor.apply_pushed_load(
        &worker_b,
        0,
        &push_with_both(Some(8_000), Some(8_000), false),
        t0 + Duration::from_millis(15),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_prefill_pending());
    monitor.stop().await;
    assert_eq!(pushed_figures(&monitor, &worker_b), None);
    assert!(!monitor.load_snapshot().has_prefill_pending());
}

#[tokio::test]
async fn pinned_rank_of_multi_rank_sender_does_not_inherit_servicer_wide_prefill_pending() {
    let t0 = Instant::now() + Duration::from_secs(1);
    let (registry, monitor) = build_monitor();
    let pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://pp-pinned.invalid:50051@1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build(),
    );
    pinned.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&pinned)).expect("register");
    let two_rank_push = common::EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b0011),
        waiting_uncached_tokens: Some(0),
        prefill_pending_tokens: Some(6_000),
        ..Default::default()
    };
    assert_eq!(two_rank_push.prefill_pending(), Some(6_000));
    monitor.apply_pushed_load(&pinned, 1, &two_rank_push, t0);
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    let report = snap.get(pinned.url()).expect("published");
    assert_eq!(report.verified_dp_rank_count(), Some(1));
    assert_eq!(
        pushed_figures(&monitor, &pinned),
        Some((LoadReportSource::Events, 1, vec![(1, 0, None)]))
    );
    assert!(!snap.has_prefill_pending());

    let mismatched_mask = common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(0b01),
        waiting_uncached_tokens: Some(0),
        prefill_pending_tokens: Some(6_000),
        ..Default::default()
    };
    assert_eq!(mismatched_mask.prefill_pending(), Some(6_000));
    monitor.apply_pushed_load(&pinned, 1, &mismatched_mask, t0 + Duration::from_millis(1));
    monitor.flush_pushed();
    assert_eq!(
        pushed_figures(&monitor, &pinned),
        Some((LoadReportSource::Events, 1, vec![(1, 0, None)])),
        "rank 1 with a one-bit mask naming rank 0 must not carry prefill_pending_tokens"
    );
    assert!(!monitor.load_snapshot().has_prefill_pending());

    for (step, count, mask) in [
        (2u64, None, None),
        (3, Some(2), Some(0b10)),
        (4, None, Some(0b10)),
        (5, Some(1), Some(0)),
    ] {
        let non_alone = common::EngineLoad {
            dp_rank_count: count,
            dp_rank_mask: mask,
            waiting_uncached_tokens: Some(0),
            prefill_pending_tokens: Some(6_000),
            ..Default::default()
        };
        monitor.apply_pushed_load(&pinned, 1, &non_alone, t0 + Duration::from_millis(step));
        monitor.flush_pushed();
        assert_eq!(
            pushed_figures(&monitor, &pinned),
            Some((LoadReportSource::Events, 1, vec![(1, 0, None)])),
            "count={count:?} mask={mask:?}"
        );
        assert!(!monitor.load_snapshot().has_prefill_pending());
    }

    let unpinned = worker_with_mode("grpc://pp-2rank.invalid:50051", "m", ConnectionMode::Grpc);
    registry.register(Arc::clone(&unpinned)).expect("register");
    monitor.apply_pushed_load(&unpinned, 0, &two_rank_push, t0);
    monitor.apply_pushed_load(&unpinned, 1, &two_rank_push, t0);
    monitor.flush_pushed();
    assert_eq!(
        pushed_figures(&monitor, &unpinned),
        Some((
            LoadReportSource::Events,
            2,
            vec![(0, 0, None), (1, 0, None)]
        ))
    );
    assert!(!monitor.load_snapshot().has_prefill_pending());
}

#[tokio::test]
async fn remap_poll_merge_recomputes_sampled_at_after_final_exclusions() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let poll_asked = t0 + Duration::from_millis(50);
    let t_old = t0 + Duration::from_millis(100);
    let expected_old = t_old - PUSHED_ONE_WAY_MARGIN;
    let t_ph = t0 + Duration::from_secs(1);
    let expected_ph = t_ph - PUSHED_ONE_WAY_MARGIN;
    let poll_early = t0 + Duration::from_millis(500);
    let poll_late = t0 + Duration::from_secs(2);

    let old_rep = common::EngineLoad {
        running_requests: 40,
        max_running_requests: 64,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let ph = common::EngineLoad {
        dp_rank_count: Some(0),
        ..Default::default()
    };
    let poll_with = |ranks: &[i32], at: Instant, max_running: i32| WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                max_running_requests: max_running,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    for (url, poll_ranks, poll_at, expected_source, expected_at) in [
        (
            "grpc://remap-poll-mixed-late.invalid:50051",
            &[1][..],
            poll_late,
            LoadReportSource::Poll,
            expected_ph,
        ),
        (
            "grpc://remap-poll-mixed-early.invalid:50051",
            &[1][..],
            poll_early,
            LoadReportSource::Poll,
            expected_ph,
        ),
        (
            "grpc://remap-poll-pure-pushed.invalid:50051",
            &[2, 3][..],
            poll_early,
            LoadReportSource::Events,
            expected_ph,
        ),
    ] {
        let w = worker_with_mode(url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("register");
        for rank in [2, 3] {
            monitor.apply_pushed_load(&w, rank, &old_rep, t_old);
        }
        monitor.apply_pushed_load(&w, 0, &ph, t_ph);
        publish_poll_at(&monitor, &w, poll_asked, poll_with(poll_ranks, poll_at, 0));

        let snap = monitor.load_snapshot();
        let (report, at) = snap.report(w.url()).expect("remap poll published");
        let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
        assert_eq!(current, [0], "{url}");
        assert_eq!(report.source, expected_source, "{url}");
        assert_eq!(report.sampled_at, Some(expected_at), "{url}");
        assert_eq!(at, expected_at, "{url}");
    }

    let lower = worker_with_mode(
        "grpc://remap-poll-mixed-lower.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&lower)).expect("register");
    let t_old_late = t0 + Duration::from_millis(200);
    let aged_rep = common::EngineLoad {
        running_requests: 40,
        max_running_requests: 64,
        dp_rank_count: Some(2),
        age_ms: 150,
        ..Default::default()
    };
    let expected_aged = t_old_late - Duration::from_millis(150) - PUSHED_ONE_WAY_MARGIN;
    monitor.apply_pushed_load(&lower, 2, &old_rep, t_old);
    monitor.apply_pushed_load(&lower, 3, &aged_rep, t_old_late);
    monitor.apply_pushed_load(&lower, 0, &ph, t_ph);
    publish_poll_at(&monitor, &lower, poll_asked, poll_with(&[1], poll_late, 0));
    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(lower.url())
        .expect("late-poll lowering remap published");
    let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
    assert_eq!(current, [0, 3]);
    assert_eq!(report.source, LoadReportSource::Poll);
    assert_eq!(
        report.sampled_at,
        Some(expected_aged),
        "recomputation must lower cutoff below excluded rank 2's timestamp"
    );
    assert_eq!(at, expected_aged);

    let poll_cap = t0 + Duration::from_millis(60);
    for (url, poll_at, expected_at, reason) in [
        (
            "grpc://remap-poll-known-window.invalid:50051",
            poll_early,
            expected_old,
            "known-window mixed remap poll must not advance cutoff past retained pushes",
        ),
        (
            "grpc://remap-poll-known-window-capped.invalid:50051",
            poll_cap,
            poll_cap,
            "known-window mixed remap poll must cap cutoff at surviving polled rank's timestamp",
        ),
    ] {
        let known = worker_with_mode(url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&known)).expect("register");
        for rank in [1, 2] {
            monitor.apply_pushed_load(&known, rank, &old_rep, t_old);
        }
        publish_poll_at(&monitor, &known, poll_asked, poll_with(&[0], poll_at, 64));
        let snap = monitor.load_snapshot();
        let (report, at) = snap
            .report(known.url())
            .expect("known-window mixed remap poll published");
        let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
        assert_eq!(current, [0, 1, 2], "{url}");
        assert_eq!(report.source, LoadReportSource::Poll, "{url}");
        assert_eq!(report.sampled_at, Some(expected_at), "{reason}");
        assert_eq!(at, expected_at, "{url}");
    }
}

#[tokio::test]
async fn flushed_busy_push_with_old_sent_by_stays_kept_for_scoring_on_failure() {
    let (registry, monitor) = build_monitor();
    let now = Instant::now();
    let sent_by = now
        .checked_sub(Duration::from_secs(35))
        .expect("monotonic clock past 35s");
    let expected_sampled = sent_by - PUSHED_ONE_WAY_MARGIN;
    let expected_fresh = now - PUSHED_ONE_WAY_MARGIN;
    let worker = worker_with_mode(
        "grpc://flushed-busy-sent-by.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");

    let busy = common::EngineLoad {
        running_requests: 2,
        max_running_requests: 64,
        dp_rank_count: Some(1),
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &busy, now, sent_by);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at, _, fresh) = snap
        .report_fresh_for_worker(&worker)
        .expect("flushed busy push published");
    assert_eq!(at, expected_sampled);
    assert_eq!(report.sampled_at, Some(expected_sampled));
    assert_eq!(report.loads[0].num_running_reqs, 2);
    assert_eq!(fresh, Some([Some(expected_fresh)].as_slice()));

    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(
        after.report(worker.url()).is_none(),
        "failed poll must end live state"
    );
    assert!(
        after.scored_for(worker.as_ref()).is_some(),
        "flushed zero-age busy push with 35s-old sent_by must stay KeptForScoring"
    );
    assert!(after.report_or_kept(worker.url()).is_some());
}

#[tokio::test]
async fn flushed_busy_placeholder_does_not_inherit_excluded_rank_freshness_on_failure() {
    let (registry, monitor) = build_monitor();
    let now = Instant::now();
    let stale = now
        .checked_sub(Duration::from_secs(35))
        .expect("monotonic clock past 35s");
    let recent = now
        .checked_sub(Duration::from_secs(5))
        .expect("monotonic clock past 5s");
    let expected_recent = recent - PUSHED_ONE_WAY_MARGIN;
    let worker = worker_with_mode(
        "grpc://excluded-rank-report-fresh.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");

    let reported = common::EngineLoad {
        max_running_requests: 64,
        dp_rank_count: Some(3),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &reported, recent);
    monitor.apply_pushed_load(&worker, 1, &reported, recent);
    monitor.flush_pushed();

    let partial_poll = WorkerLoadResponse {
        dp_rank_count: 3,
        source: LoadReportSource::Poll,
        sampled_at: Some(stale),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            max_running_requests: 64,
            sampled_at: Some(stale),
            ..Default::default()
        }],
        ..Default::default()
    };
    publish_poll_at(&monitor, &worker, now, partial_poll);

    let t_placeholder = now + Duration::from_millis(1);
    let expected_fresh = t_placeholder - PUSHED_ONE_WAY_MARGIN;
    let busy_placeholder = common::EngineLoad {
        waiting_requests: 1,
        dp_rank_count: Some(0),
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 2, &busy_placeholder, t_placeholder, stale);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (report, at, _, fresh) = snap
        .report_fresh_for_worker(&worker)
        .expect("flushed busy placeholder beside excluded rank published");
    assert_eq!(at, stale);
    assert_eq!(report.loads.len(), 3);
    assert!(report.loads[0].verdict_excluded);
    assert_eq!(report.loads[0].sampled_at, Some(expected_recent));
    assert!(!report.loads[1].verdict_excluded);
    assert_eq!(report.loads[1].sampled_at, Some(stale));
    assert!(!report.loads[2].verdict_excluded);
    assert!(report.loads[2].is_placeholder);
    assert_eq!(report.loads[2].num_waiting_reqs, 1);
    assert_eq!(fresh, Some([None, None, Some(expected_fresh)].as_slice()));

    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    let after = monitor.load_snapshot();
    assert!(after.report(worker.url()).is_none());
    assert!(
        after.scored_for(worker.as_ref()).is_none(),
        "excluded rank freshness must not keep stale report KeptForScoring on failure"
    );
    assert!(after.report_or_kept(worker.url()).is_none());
    assert_eq!(after.report_for(&worker).map(|(_, ts)| ts), Some(stale));
}

#[tokio::test]
async fn overlap_table_bounds_observe_at_by_sent_by_and_replaces_on_newer_report() {
    use crate::load::state::LoadKey;

    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://ov-table.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    let plain = worker_with_mode(
        "grpc://ov-plain.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");
    registry.register(Arc::clone(&plain)).expect("register");

    let vacant_key = LoadKey::for_url("grpc://ov-vacant.invalid:50051");
    let vacant = vacant_key.slot().expect("vacant slot");
    assert!(monitor
        .load_snapshot()
        .overlap_table()
        .get(vacant)
        .is_none());

    let t_wake = Instant::now();
    let t_read = t_wake + Duration::from_millis(300);
    let age = Duration::from_millis(100);
    let ph_4k = common::EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 100,
        ..Default::default()
    };
    let reported = common::EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&worker, 0, &ph_4k, t_read, t_wake);
    monitor.apply_pushed_load(&plain, 0, &reported, t_read);
    monitor.flush_pushed();

    let snap1 = monitor.load_snapshot();
    assert!(snap1.has_placeholder_waiting());
    let (row1, slot1) = snap1
        .scored_row_with_slot_for(worker.as_ref())
        .expect("scored row and slot");
    let (plain_row, plain_slot) = snap1
        .scored_row_with_slot_for(plain.as_ref())
        .expect("plain worker scored slot");
    assert_eq!(row1.summary.waiting_uncached_tokens, 4_000);
    assert_eq!(plain_row.summary.waiting_uncached_tokens, 1_000);
    assert_ne!(slot1, plain_slot);
    let table1 = snap1.overlap_table();
    assert!(table1.get(plain_slot).is_none());
    assert!(table1.get(vacant).is_none());

    let replacement = worker_with_mode(
        "grpc://ov-table.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    assert!(snap1
        .scored_row_with_slot_for(replacement.as_ref())
        .is_none());
    assert!(snap1
        .scored_rows()
        .get(
            replacement.runtime_state().expect("runtime").load_key(),
            replacement.as_ref()
        )
        .is_none());
    assert!(snap1.overlap_ranks_for(replacement.as_ref()).is_none());
    let table_ranks1 = table1.get(slot1).expect("overlap table entry");
    let sample_ranks1 = snap1
        .overlap_ranks_for(worker.as_ref())
        .expect("sample overlap");
    assert!(std::ptr::eq(table_ranks1, sample_ranks1));
    assert_eq!(table_ranks1.len(), 1);
    assert_eq!(table_ranks1[0].observe_at, t_wake - age);
    assert_eq!(
        table_ranks1[0].sampled_at,
        t_wake - age - PUSHED_ONE_WAY_MARGIN
    );
    assert_eq!(table_ranks1[0].waiting_tokens, 4_000);

    let ph_2500 = common::EngineLoad {
        waiting_uncached_tokens: Some(2_500),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &ph_2500, t_read + Duration::from_millis(50));
    monitor.flush_pushed();
    let snap2 = monitor.load_snapshot();
    assert_eq!(
        snap2
            .overlap_table()
            .get(slot1)
            .map(|r| r[0].waiting_tokens),
        Some(2_500)
    );
    assert_eq!(
        snap1
            .overlap_table()
            .get(slot1)
            .map(|r| r[0].waiting_tokens),
        Some(4_000)
    );

    monitor.apply_pushed_load(&worker, 0, &reported, t_read + Duration::from_millis(100));
    monitor.flush_pushed();
    let snap3 = monitor.load_snapshot();
    assert!(snap3.overlap_table().get(slot1).is_none());
    assert_eq!(
        snap2
            .overlap_table()
            .get(slot1)
            .map(|r| r[0].waiting_tokens),
        Some(2_500)
    );
}

#[tokio::test]
async fn overlap_table_clears_on_demotion_withdrawal_and_clear() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://ov-lifecycle.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");

    let busy_rank0 = common::EngineLoad {
        running_requests: 1,
        dp_rank_count: Some(2),
        age_ms: 0,
        ..Default::default()
    };
    let ph_4k = common::EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &busy_rank0, t0);
    monitor.apply_pushed_load(&worker, 1, &ph_4k, t0);
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    let (_, slot) = snap
        .scored_row_with_slot_for(worker.as_ref())
        .expect("scored slot");
    assert!(snap.overlap_table().get(slot).is_some());

    // Failed poll retains KeptForScoring; recover demotes to AdmissionOnly and clears the table.
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    assert!(monitor.load_snapshot().overlap_table().get(slot).is_some());
    monitor.load_state.recover(vec![]);
    let demoted_recover = monitor.load_snapshot();
    assert!(demoted_recover
        .scored_row_with_slot_for(worker.as_ref())
        .is_none());
    assert!(demoted_recover.overlap_table().get(slot).is_none());
    assert!(demoted_recover
        .sample_for(&worker)
        .and_then(|s| s.overlap)
        .is_some());

    // Failed poll past KEPT_REPORT_LIFE demotes directly in apply and clears the table.
    monitor.apply_pushed_load(&worker, 0, &busy_rank0, t0 + Duration::from_millis(50));
    monitor.apply_pushed_load(&worker, 1, &ph_4k, t0 + Duration::from_millis(50));
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().overlap_table().get(slot).is_some());
    monitor
        .load_state
        .backdate_sample_for_test(worker.url(), KEPT_REPORT_LIFE + Duration::from_secs(1));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Failed)]);
    let demoted_failed = monitor.load_snapshot();
    assert!(!demoted_failed.has_placeholder_waiting());
    assert!(demoted_failed.overlap_table().get(slot).is_none());

    monitor.apply_pushed_load(&worker, 0, &ph_4k, t0 + Duration::from_millis(100));
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().overlap_table().get(slot).is_some());
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), LoadOutcome::Empty)]);
    let withdrawn = monitor.load_snapshot();
    assert!(!withdrawn.has_placeholder_waiting());
    assert!(withdrawn.overlap_table().get(slot).is_none());

    monitor.apply_pushed_load(&worker, 0, &ph_4k, t0 + Duration::from_millis(150));
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().overlap_table().get(slot).is_some());
    monitor.load_state.clear();
    assert!(monitor.load_snapshot().overlap_table().get(slot).is_none());
}

#[tokio::test]
async fn only_an_estimate_of_a_rank_stated_alone_says_when_it_was_observed() {
    let (registry, monitor) = build_monitor();
    let estimate = |ranks| common::EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        dp_rank_mask: ranks,
        ..Default::default()
    };
    let reported = common::EngineLoad {
        dp_rank_count: Some(1),
        ..estimate(Some(0b1))
    };
    let counted = common::EngineLoad {
        waiting_requests: 1,
        ..estimate(Some(0b1))
    };
    let (one, two) = (Some(0b1), Some(0b11));
    let grpc = ConnectionMode::Grpc;
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    // Mode, pinned rank and size, pushed ranks, and the lead that the row states.
    type Case = (
        ConnectionMode,
        Option<(usize, usize)>,
        Vec<(i32, common::EngineLoad)>,
        u8,
    );
    let cases: [Case; 12] = [
        (grpc, None, vec![(0, estimate(one))], margin),
        (grpc, None, vec![(3, estimate(Some(0b1000)))], margin),
        (grpc, None, vec![(0, estimate(two))], 0),
        (grpc, None, vec![(0, estimate(None))], 0),
        (grpc, None, vec![(1, estimate(one))], 0),
        (grpc, None, vec![(0, reported)], 0),
        (grpc, None, vec![(0, counted)], 0),
        (
            grpc,
            None,
            vec![(0, estimate(None)), (1, estimate(Some(0b10)))],
            margin,
        ),
        (grpc, None, vec![(0, estimate(one)), (0, estimate(two))], 0),
        (grpc, Some((0, 1)), vec![(0, estimate(one))], margin),
        (grpc, Some((1, 2)), vec![(1, estimate(two))], 0),
        (ConnectionMode::Zmq, None, vec![(0, estimate(one))], 0),
    ];
    let t0 = Instant::now();
    for (i, (mode, pinned, pushes, lead)) in cases.into_iter().enumerate() {
        let url = format!("grpc://lone-{i}.invalid:50051");
        let mut builder = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .health_config(no_health_check());
        if let Some((rank, size)) = pinned {
            builder = builder.dp_config(rank, size);
        }
        let worker: Arc<dyn Worker> = Arc::new(builder.build());
        registry.register(Arc::clone(&worker)).expect("register");
        for (at, (rank, record)) in (0..).zip(&pushes) {
            let received = t0 + Duration::from_millis(at);
            monitor.apply_pushed_load(&worker, *rank, record, received);
        }
        monitor.flush_pushed();
        let stated = || {
            let snap = monitor.load_snapshot();
            let row = snap.scored_row_for(worker.as_ref()).copied();
            let summary = row.expect("a scored row").summary;
            (
                summary.waiting_uncached_tokens,
                summary.lone_estimate_lead_ms,
            )
        };
        assert_eq!(stated(), (4_000, lead), "case {i}: {pushes:?}");

        // A push behind a poll's ask, which the poll's answer publishes.
        if pushes.len() == 1 && mode == ConnectionMode::Grpc {
            let (dp_rank, record) = &pushes[0];
            let next = common::EngineLoad {
                waiting_uncached_tokens: Some(5_000),
                ..record.clone()
            };
            let asked = t0 + Duration::from_millis(5);
            monitor.apply_pushed_load(&worker, *dp_rank, &next, asked + Duration::from_millis(5));
            let answer = WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: *dp_rank,
                    ..Default::default()
                }],
                ..Default::default()
            };
            publish_poll_at(&monitor, &worker, asked, answer);
            assert_eq!(stated(), (5_000, lead), "case {i}, by a poll");
        }
    }
}

#[tokio::test]
async fn an_estimate_of_no_waiting_tokens_does_not_say_when_it_was_observed() {
    let (registry, monitor) = build_monitor();
    let worker = worker_with_mode(
        "grpc://lone-empty.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("register");
    let t0 = Instant::now();
    let leads = [Some(1), Some(0), Some(1), None].map(|waiting_uncached_tokens| {
        let record = common::EngineLoad {
            waiting_uncached_tokens,
            dp_rank_count: Some(0),
            dp_rank_mask: Some(0b1),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &record, t0);
        monitor.flush_pushed();
        let snap = monitor.load_snapshot();
        let row = snap.scored_row_for(worker.as_ref()).expect("a scored row");
        row.summary.lone_estimate_lead_ms
    });
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    assert_eq!(leads, [margin, 0, margin, 0]);
}

#[tokio::test]
async fn unread_table_reads_by_slot_without_url_lookups_and_isolates_models() {
    use std::cell::Cell;

    use crate::load::state::URL_LOOKUPS;

    let (registry, monitor) = build_monitor();
    let g1 = worker_with_mode(
        "grpc://unread-g1.invalid:50051",
        "m-grpc",
        ConnectionMode::Grpc,
    );
    let g2 = worker_with_mode(
        "grpc://unread-g2.invalid:50051",
        "m-grpc",
        ConnectionMode::Grpc,
    );
    let zmq = worker_with_mode("tcp://unread-z.invalid:5555", "m-zmq", ConnectionMode::Zmq);
    let http = worker_with_mode(
        "http://unread-h.invalid:8000",
        "m-http",
        ConnectionMode::Http,
    );
    let decode: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://unread-dec.invalid:50051")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-decode"))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    for w in [&g1, &g2, &zmq, &http, &decode] {
        registry.register(Arc::clone(w)).expect("register");
    }

    let before = monitor.load_snapshot();
    assert!(!before.has_unread());
    assert!(!before.has_unread_for_model("m-grpc"));
    assert!(!before.has_unread_for_model("m-http"));
    assert!(!before.has_unread_for_model(crate::UNKNOWN_MODEL_ID));
    assert!(!before.has_unread_for_model(""));

    let t0 = Instant::now();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    monitor.apply_pushed_load(&g1, 0, &push_with_both(Some(0), Some(0), false), t0);
    monitor.apply_pushed_load(
        &g2,
        0,
        &push_with_both(Some(u32::MAX), Some(100), false),
        t0,
    );
    monitor.apply_pushed_load(&zmq, 0, &push_with_both(Some(12_345), Some(10), false), t0);
    monitor.apply_pushed_load(
        &decode,
        0,
        &push_with_both(Some(9_999), Some(10), false),
        t0,
    );
    monitor.flush_pushed();
    publish_poll_at(
        &monitor,
        &http,
        t0,
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                prefill_pending_tokens: Some(777),
                ..Default::default()
            }],
            ..Default::default()
        },
    );

    let snap = monitor.load_snapshot();
    let table = snap.unread_table();
    let keys = [&g1, &g2, &zmq, &http, &decode]
        .map(|w| w.runtime_state().expect("runtime").load_key().clone());
    let lookups_before = URL_LOOKUPS.with(Cell::get);
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("m-grpc"));
    assert!(snap.has_unread_for_model("m-zmq"));
    assert!(snap.has_unread_for_model(crate::UNKNOWN_MODEL_ID));
    assert!(snap.has_unread_for_model(""));
    assert!(!snap.has_unread_for_model("m-http"));
    assert!(!snap.has_unread_for_model("m-decode"));
    assert_eq!(table.get(&keys[0], g1.as_ref()), Some((0, margin)));
    assert_eq!(table.get(&keys[1], g2.as_ref()), Some((u32::MAX, margin)));
    assert_eq!(table.get(&keys[2], zmq.as_ref()), Some((12_345, 0)));
    assert_eq!(table.get(&keys[3], http.as_ref()), None);
    assert_eq!(table.get(&keys[4], decode.as_ref()), None);
    assert_eq!(
        URL_LOOKUPS.with(Cell::get) - lookups_before,
        0,
        "slot unread lookups and model checks must not touch the URL map"
    );
    assert_eq!(snap.unread_for(g1.as_ref()), Some((0, margin)));
    assert_eq!(snap.unread_for(g2.as_ref()), Some((u32::MAX, margin)));
    assert_eq!(snap.unread_for(zmq.as_ref()), Some((12_345, 0)));
    assert_eq!(snap.unread_for(http.as_ref()), None);
    assert_eq!(snap.unread_for(decode.as_ref()), None);

    monitor.apply_pushed_load(
        &g1,
        0,
        &push_with_both(None, Some(0), false),
        t0 + Duration::from_millis(1),
    );
    monitor.flush_pushed();
    let after_one = monitor.load_snapshot();
    assert!(after_one.has_unread_for_model("m-grpc"));
    assert_eq!(after_one.unread_table().get(&keys[0], g1.as_ref()), None);
    assert_eq!(
        after_one.unread_table().get(&keys[1], g2.as_ref()),
        Some((u32::MAX, margin))
    );

    monitor.apply_pushed_load(
        &g2,
        0,
        &push_with_both(None, Some(0), false),
        t0 + Duration::from_millis(2),
    );
    monitor.flush_pushed();
    let after_both = monitor.load_snapshot();
    assert!(!after_both.has_unread_for_model("m-grpc"));
    assert!(after_both.has_unread_for_model("m-zmq"));
}

#[tokio::test]
async fn unread_column_tracks_replacement_demotion_eviction_recovery_and_clear() {
    use std::collections::HashMap;

    use crate::load::state::{LoadSnapshot, TestFeed};

    let (registry, monitor) = build_monitor();
    let url = "grpc://unread-life.invalid:50051";
    let w1 = worker_with_mode(url, "m1", ConnectionMode::Grpc);
    registry.register(Arc::clone(&w1)).expect("register w1");
    let t0 = Instant::now();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    monitor.apply_pushed_load(&w1, 0, &push_with_both(Some(9_000), Some(0), false), t0);
    monitor.flush_pushed();
    let key1 = w1.runtime_state().expect("runtime").load_key().clone();
    assert_eq!(
        monitor
            .load_snapshot()
            .unread_table()
            .get(&key1, w1.as_ref()),
        Some((9_000, margin))
    );

    let w2 = worker_with_mode(url, "m2", ConnectionMode::Grpc);
    registry.register_or_replace(Arc::clone(&w2));
    let snap = monitor.load_snapshot();
    assert_eq!(snap.unread_table().get(&key1, w2.as_ref()), None);
    assert_eq!(snap.unread_for(w2.as_ref()), None);

    monitor
        .load_state
        .publish(vec![(Arc::clone(&w2), LoadOutcome::Failed)]);
    let snap = monitor.load_snapshot();
    assert!(!snap.has_unread());
    assert!(!snap.has_unread_for_model("m1"));

    let mut busy = push_with_both(Some(4_000), Some(0), false);
    busy.running_requests = 1;
    monitor.apply_pushed_load(&w2, 0, &busy, t0 + Duration::from_millis(1));
    monitor.flush_pushed();
    let key2 = w2.runtime_state().expect("runtime").load_key().clone();
    assert!(monitor.load_snapshot().has_unread_for_model("m2"));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&w2), LoadOutcome::Failed)]);
    assert_eq!(
        monitor
            .load_snapshot()
            .unread_table()
            .get(&key2, w2.as_ref()),
        Some((4_000, margin))
    );
    monitor
        .load_state
        .backdate_sample_for_test(url, KEPT_REPORT_LIFE + Duration::from_secs(1));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&w2), LoadOutcome::Failed)]);
    let demoted = monitor.load_snapshot();
    assert!(!demoted.has_unread());
    assert!(!demoted.has_unread_for_model("m2"));
    assert_eq!(demoted.unread_table().get(&key2, w2.as_ref()), None);

    monitor.apply_pushed_load(
        &w2,
        0,
        &push_with_both(Some(7_000), Some(0), false),
        t0 + Duration::from_millis(2),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_unread_for_model("m2"));
    w2.set_status(WorkerStatus::NotReady);
    monitor.load_state.enqueue_eviction(Arc::clone(&w2));
    monitor.load_state.apply_pending_evictions();
    let evicted = monitor.load_snapshot();
    assert!(!evicted.has_unread());
    assert!(!evicted.has_unread_for_model("m2"));

    let w3 = worker_with_mode(
        "grpc://unread-rec.invalid:50051",
        "m3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&w3)).expect("register w3");
    monitor.apply_pushed_load(
        &w3,
        0,
        &push_with_both(Some(3_000), Some(0), false),
        t0 + Duration::from_millis(3),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_unread_for_model("m3"));
    registry.remove_by_url(w3.url());
    monitor.load_state.recover(Vec::new());
    assert!(!monitor.load_snapshot().has_unread());
    assert!(!monitor.load_snapshot().has_unread_for_model("m3"));

    let w4 = worker_with_mode(
        "grpc://unread-clr.invalid:50051",
        "m4",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&w4)).expect("register w4");
    monitor.apply_pushed_load(
        &w4,
        0,
        &push_with_both(Some(2_000), Some(0), false),
        t0 + Duration::from_millis(4),
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().has_unread_for_model("m4"));
    monitor.load_state.clear();
    assert!(!monitor.load_snapshot().has_unread());
    assert!(!monitor.load_snapshot().has_unread_for_model("m4"));

    let pushed = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            prefill_pending_tokens: Some(5_555),
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut loads = HashMap::new();
    loads.insert(w4.url().to_string(), pushed.clone());
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(w4.url().to_string(), pushed.clone())],
        |u| (u == w4.url()).then(|| Arc::clone(&w4)),
    );
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("m4"));
    assert!(!snap.has_unread_for_model("other"));
    assert_eq!(snap.unread_for(w4.as_ref()), Some((5_555, margin)));

    let mut feed_rx = None;
    let feed = TestFeed::attached_to(|rx| feed_rx = rx);
    feed.publish_with_workers(&[Arc::clone(&w4)], &loads);
    let snap = feed_rx.as_ref().expect("rx").borrow().clone();
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("m4"));
    assert!(!snap.has_unread_for_model("other"));
    assert_eq!(snap.unread_for(w4.as_ref()), Some((5_555, margin)));
    feed.publish(&loads);
    let snap = feed_rx.as_ref().expect("rx").borrow().clone();
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("any-model"));
}

#[tokio::test]
async fn unread_index_tracks_multi_card_workers_reconciles_refresh_and_wildcard_models() {
    use std::collections::HashMap;

    use crate::load::state::{LoadSnapshot, TestFeed};

    let (registry, monitor) = build_monitor();
    let multi: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://unread-multi.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .models(vec![ModelCard::new("m-a"), ModelCard::new("m-b")])
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry
        .register(Arc::clone(&multi))
        .expect("register multi");
    let t0 = Instant::now();
    monitor.apply_pushed_load(&multi, 0, &push_with_both(Some(9_000), Some(0), false), t0);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("m-a"));
    assert!(snap.has_unread_for_model("m-b"));
    assert!(!snap.has_unread_for_model("m-c"));
    assert!(snap.has_unread_for_model(crate::UNKNOWN_MODEL_ID));
    assert!(snap.has_unread_for_model(""));

    assert!(registry.refresh_models(&multi, vec![ModelCard::new("m-a"), ModelCard::new("m-c")]));
    let existing = Arc::new(snap.get(multi.url()).expect("report").clone());
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&multi),
            LoadOutcome::report(Arc::clone(&existing)).replayed(),
        )]),
        1
    );
    let after_refresh = monitor.load_snapshot();
    assert!(after_refresh.has_unread_for_model("m-b"));
    assert!(!after_refresh.has_unread_for_model("m-c"));

    registry.register_or_replace(Arc::clone(&multi));
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&multi),
            LoadOutcome::report(existing).replayed(),
        )]),
        1
    );
    let refreshed = monitor.load_snapshot();
    assert!(refreshed.has_unread_for_model("m-a"));
    assert!(!refreshed.has_unread_for_model("m-b"));
    assert!(refreshed.has_unread_for_model("m-c"));

    multi.set_models(vec![ModelCard::new("m-c")]);
    registry.register_or_replace(Arc::clone(&multi));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&multi), LoadOutcome::Start)]);
    assert!(!monitor.load_snapshot().has_unread_for_model("m-a"));
    assert!(monitor.load_snapshot().has_unread_for_model("m-c"));

    multi.set_models(vec![ModelCard::new("m-a"), ModelCard::new("m-c")]);
    registry.register_or_replace(Arc::clone(&multi));
    monitor.load_state.enqueue_eviction(Arc::clone(&multi));
    monitor.load_state.apply_pending_evictions();
    assert!(monitor.load_snapshot().has_unread_for_model("m-a"));
    assert!(monitor.load_snapshot().has_unread_for_model("m-c"));

    let pushed = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            prefill_pending_tokens: Some(4_200),
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut loads = HashMap::new();
    loads.insert(multi.url().to_string(), pushed.clone());
    let from_sources = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(multi.url().to_string(), pushed)],
        |u| (u == multi.url()).then(|| Arc::clone(&multi)),
    );
    assert!(from_sources.has_unread_for_model("m-a"));
    assert!(from_sources.has_unread_for_model("m-c"));
    assert!(!from_sources.has_unread_for_model("m-b"));

    let mut feed_rx = None;
    let feed = TestFeed::attached_to(|rx| feed_rx = rx);
    feed.publish_with_workers(&[Arc::clone(&multi)], &loads);
    let from_feed = feed_rx.as_ref().expect("rx").borrow().clone();
    assert!(from_feed.has_unread_for_model("m-a"));
    assert!(from_feed.has_unread_for_model("m-c"));
    assert!(!from_feed.has_unread_for_model("m-b"));

    let wild: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://unread-wild.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry.register(Arc::clone(&wild)).expect("register wild");
    monitor.apply_pushed_load(&wild, 0, &push_with_both(Some(1_000), Some(0), false), t0);
    monitor.flush_pushed();
    assert!(monitor
        .load_snapshot()
        .has_unread_for_model("unregistered-model"));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&wild), LoadOutcome::Empty)]);
    assert!(!monitor
        .load_snapshot()
        .has_unread_for_model("unregistered-model"));
}

#[tokio::test]
async fn prefill_unread_column_indexes_estimated_running_and_pending_while_excluding_decode() {
    use crate::common_proto::EngineLoad;

    let (registry, monitor) = build_monitor();
    let unread_slot = |snap: &LoadSnapshot, w: &Arc<dyn Worker>| {
        let slot = w.runtime_state().unwrap().load_key().slot().unwrap();
        snap.unread_table().get_slot(slot)
    };
    let make = |url: &str, wt: WorkerType, model: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(wt)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let p_ts = make(
        "grpc://pd-prefill-ts.invalid:50051",
        WorkerType::Prefill,
        "m-pd-ts",
    );
    let p_sg = make(
        "grpc://pd-prefill-sg.invalid:50051",
        WorkerType::Prefill,
        "m-pd-sg",
    );
    let d_ts = make(
        "grpc://pd-decode-ts.invalid:50051",
        WorkerType::Decode,
        "m-pd-dec",
    );
    for w in [&p_ts, &p_sg, &d_ts] {
        registry.register(Arc::clone(w)).expect("register");
    }

    let t0 = Instant::now();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    let ts_push = EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        running_requests: 1,
        estimated_running_prefill_tokens: Some(32_000.0),
        estimated_prefill_token_rate: Some(8_000.0),
        ..Default::default()
    };
    let sg_push = EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        running_requests: 1,
        prefill_pending_tokens: Some(24_000),
        ..Default::default()
    };
    let dec_push = EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        running_requests: 1,
        estimated_running_prefill_tokens: Some(32_000.0),
        estimated_prefill_token_rate: Some(8_000.0),
        prefill_pending_tokens: Some(32_000),
        ..Default::default()
    };
    monitor.apply_pushed_load(&p_ts, 0, &ts_push, t0);
    monitor.apply_pushed_load(&p_sg, 0, &sg_push, t0);
    monitor.apply_pushed_load(&d_ts, 0, &dec_push, t0);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let margin_us = u32::from(margin) * 1_000;
    assert_eq!(snap.unread_for(p_ts.as_ref()), Some((32_000, margin)));
    assert_eq!(unread_slot(&snap, &p_ts), Some((32_000, margin_us)));
    assert_eq!(snap.unread_for(p_sg.as_ref()), Some((24_000, margin)));
    assert!(snap.has_unread_for_model("m-pd-ts"));
    assert!(snap.has_unread_for_model("m-pd-sg"));
    assert!(!snap.all_unread_covered()); // d_ts (Decode) is scored without unread
    assert_eq!(snap.unread_for(d_ts.as_ref()), None);
    assert!(!snap.has_unread_for_model("m-pd-dec"));

    // Replayed push changing only estimated_running_prefill_tokens must publish (not deduplicate).
    let existing = Arc::new(snap.get(p_ts.url()).expect("live").clone());
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&p_ts),
            LoadOutcome::report(Arc::clone(&existing)).replayed(),
        )]),
        1
    );
    let mut est_only = (*existing).clone();
    est_only.loads[0].estimated_running_prefill_tokens = Some(16_000.0);
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&p_ts),
            LoadOutcome::report(Arc::new(est_only)).replayed(),
        )]),
        0
    );
    assert_eq!(
        monitor.load_snapshot().unread_for(p_ts.as_ref()),
        Some((16_000, margin))
    );
    // Older snapshot keeps its own 32k unread slot while newer snapshot reads 16k.
    let snap_after = monitor.load_snapshot();
    assert_eq!(unread_slot(&snap, &p_ts), Some((32_000, margin_us)));
    assert_eq!(unread_slot(&snap_after, &p_ts), Some((16_000, margin_us)));

    // Adding waiting_uncached_tokens sums with estimated_running_prefill_tokens.
    let updated_push = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(10_000),
        estimated_running_prefill_tokens: Some(16_000.0),
        ..ts_push
    };
    monitor.apply_pushed_load(&p_ts, 0, &updated_push, t0);
    monitor.flush_pushed();
    assert_eq!(
        monitor.load_snapshot().unread_for(p_ts.as_ref()),
        Some((26_000, margin))
    );

    // Negative estimated_running_prefill_tokens falls back cleanly to prefill_pending_tokens.
    let fallback_push = EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(1),
        running_requests: 1,
        estimated_running_prefill_tokens: Some(-50.0),
        prefill_pending_tokens: Some(12_000),
        ..Default::default()
    };
    monitor.apply_pushed_load(&p_ts, 0, &fallback_push, t0 + Duration::from_millis(1));
    monitor.flush_pushed();
    assert_eq!(
        monitor.load_snapshot().unread_for(p_ts.as_ref()),
        Some((12_000, margin))
    );

    // Multi-rank DP TokenSpeed Prefill rebases older rank samples and tracks rate-only replays.
    let p_dp = make(
        "grpc://pd-prefill-dp.invalid:50051",
        WorkerType::Prefill,
        "m-pd-dp",
    );
    registry.register(Arc::clone(&p_dp)).expect("register dp");
    let t1 = t0 + Duration::from_secs(1);
    let dp_r0 = EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        running_requests: 1,
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_000),
        estimated_running_prefill_tokens: Some(20_000.0),
        estimated_prefill_token_rate: Some(8_000.0),
        ..Default::default()
    };
    let dp_r1 = EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        running_requests: 1,
        waiting_requests: 1,
        waiting_uncached_tokens: Some(1_000),
        estimated_running_prefill_tokens: Some(12_000.0),
        estimated_prefill_token_rate: Some(4_000.0),
        ..Default::default()
    };
    monitor.apply_pushed_load(&p_dp, 0, &dp_r0, t0);
    monitor.apply_pushed_load(&p_dp, 1, &dp_r1, t1);
    monitor.flush_pushed();
    let dp_snap = monitor.load_snapshot();
    assert_eq!(
        unread_slot(&dp_snap, &p_dp),
        Some((29_000, 1_000_000 + margin_us))
    );
    assert_eq!(dp_snap.unread_for(p_dp.as_ref()), Some((29_000, u8::MAX)));
    assert!(dp_snap.has_unread_for_model("m-pd-dp"));

    // Replayed multi-rank push changing only estimated_prefill_token_rate must publish.
    let existing_dp = Arc::new(dp_snap.get(p_dp.url()).expect("live dp").clone());
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&p_dp),
            LoadOutcome::report(Arc::clone(&existing_dp)).replayed(),
        )]),
        2
    );
    let mut rate_only = (*existing_dp).clone();
    let r0 = rate_only
        .loads
        .iter_mut()
        .find(|r| r.dp_rank == 0)
        .expect("rank 0");
    r0.estimated_prefill_token_rate = Some(2_000.0);
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&p_dp),
            LoadOutcome::report(Arc::new(rate_only)).replayed(),
        )]),
        0
    );
    assert_eq!(
        unread_slot(&monitor.load_snapshot(), &p_dp),
        Some((35_000, 1_000_000 + margin_us))
    );
}

#[tokio::test]
async fn idle_zero_running_estimate_falls_back_to_prefill_pending_while_running_zero_stays_zero() {
    use crate::common_proto::EngineLoad;

    let (registry, monitor) = build_monitor();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    let t0 = Instant::now();
    for (url, wt, model) in [
        (
            "grpc://idle-reg.invalid:50051",
            WorkerType::Regular,
            "m-reg",
        ),
        (
            "grpc://idle-pre.invalid:50051",
            WorkerType::Prefill,
            "m-pre",
        ),
    ] {
        let w: Arc<dyn Worker> = {
            let b = BasicWorkerBuilder::new(url)
                .worker_type(wt)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build();
            b.set_status(WorkerStatus::Ready);
            Arc::new(b)
        };
        registry.register(Arc::clone(&w)).expect("register");

        // Idle step with 0.0 running estimate must not mask newly arrived prefill_pending_tokens.
        let idle_pending = EngineLoad {
            dp_rank_count: Some(1),
            dp_rank_mask: Some(1),
            running_requests: 0,
            waiting_requests: 0,
            estimated_running_prefill_tokens: Some(0.0),
            estimated_prefill_token_rate: Some(8_000.0),
            prefill_pending_tokens: Some(32_000),
            ..Default::default()
        };
        monitor.apply_pushed_load(&w, 0, &idle_pending, t0);
        monitor.flush_pushed();
        assert_eq!(
            monitor.load_snapshot().unread_for(w.as_ref()),
            Some((32_000, margin)),
            "{wt:?}: idle 0.0 estimate must fall back to prefill_pending_tokens"
        );

        // Cache-hit running request with 0.0 running estimate keeps 0 instead of whole pending count.
        let running_zero = EngineLoad {
            running_requests: 1,
            ..idle_pending.clone()
        };
        monitor.apply_pushed_load(&w, 0, &running_zero, t0 + Duration::from_millis(1));
        monitor.flush_pushed();
        assert_eq!(
            monitor.load_snapshot().unread_for(w.as_ref()),
            Some((0, margin)),
            "{wt:?}: running 0.0 estimate must stay 0 for cache-hit prompts"
        );

        // Truly idle worker with 0 pending keeps 0.
        let truly_idle = EngineLoad {
            prefill_pending_tokens: Some(0),
            ..idle_pending
        };
        monitor.apply_pushed_load(&w, 0, &truly_idle, t0 + Duration::from_millis(2));
        monitor.flush_pushed();
        assert_eq!(
            monitor.load_snapshot().unread_for(w.as_ref()),
            Some((0, margin)),
            "{wt:?}: truly idle worker reports 0"
        );
    }
}

#[tokio::test]
async fn mixed_poll_and_push_events_observation_cutoff_only_margins_pushed_ranks() {
    use crate::common_proto::EngineLoad;

    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let w: Arc<dyn Worker> = {
        let b = BasicWorkerBuilder::new("grpc://mixed-poll-push-cutoff.invalid:50051")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-mixed-cutoff"))
            .health_config(no_health_check())
            .build();
        b.set_status(WorkerStatus::Ready);
        Arc::new(b)
    };
    registry.register(Arc::clone(&w)).expect("register");

    let seed = EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        running_requests: 1,
        estimated_running_prefill_tokens: Some(2_000.0),
        estimated_prefill_token_rate: Some(0.0),
        ..Default::default()
    };
    monitor.apply_pushed_load(&w, 0, &seed, t0);
    monitor.apply_pushed_load(&w, 1, &seed, t0);
    monitor.flush_pushed();

    // Poll at T updates both ranks with sampled_at = T (no +20ms margin).
    let poll_at = t0 + Duration::from_millis(200);
    let polled = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_at),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &w, t0 + Duration::from_millis(50), polled);

    // Rank 1 pushes at T + 5ms (sampled_at = T - 15ms, observe_at = T + 5ms) while rank 0 stays polled at T.
    let slot = w.runtime_state().unwrap().load_key().slot().unwrap();
    monitor.apply_pushed_load(&w, 1, &seed, poll_at + Duration::from_millis(5));
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    assert_eq!(
        snap.unread_table().get_slot(slot),
        Some((4_000, 20_000)),
        "cutoff must be max(T, T+5ms) = T+5ms (lead 20ms from oldest T-15ms), not T+20ms (lead 35ms)"
    );

    // Rank 0 polled later at T + 30ms beside rank 1 pushed at T + 15ms: cutoff is T + 30ms (lead 35ms, not 55ms).
    let poll_at2 = poll_at + Duration::from_millis(30);
    let polled2 = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_at2),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at2),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at2),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &w, poll_at + Duration::from_millis(10), polled2);
    monitor.apply_pushed_load(&w, 1, &seed, poll_at + Duration::from_millis(15));
    monitor.flush_pushed();
    let snap2 = monitor.load_snapshot();
    assert_eq!(
        snap2.unread_table().get_slot(slot),
        Some((4_000, 35_000)),
        "polled rank at T+30ms beside pushed rank at T+15ms (sampled T-5ms) has cutoff T+30ms (lead 35ms, not 55ms)"
    );

    // Mixed Poll publication retaining a newer pushed gRPC rank (rank 1 pushed at poll_at3 + 5ms, rank 0 polled at poll_at3):
    // Poll source must still carry the pushed rank's un-margined observe_at (T+5ms, lead 20ms from T-15ms).
    let poll_at3 = poll_at2 + Duration::from_millis(100);
    monitor.apply_pushed_load(&w, 1, &seed, poll_at3 + Duration::from_millis(5));
    monitor.flush_pushed();
    let polled3 = WorkerLoadResponse {
        dp_rank_count: 2,
        source: LoadReportSource::Poll,
        sampled_at: Some(poll_at3),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at3),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 1,
                estimated_running_prefill_tokens: Some(2_000.0),
                estimated_prefill_token_rate: Some(0.0),
                sampled_at: Some(poll_at3),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &w, poll_at3 - Duration::from_millis(10), polled3);
    let snap3 = monitor.load_snapshot();
    assert_eq!(
        snap3.report(w.url()).expect("mixed poll").0.source,
        LoadReportSource::Poll
    );
    assert_eq!(
        snap3.unread_table().get_slot(slot),
        Some((4_000, 20_000)),
        "mixed Poll retaining pushed rank at T+5ms must keep cutoff T+5ms (lead 20ms from oldest T-15ms)"
    );
}

#[tokio::test]
async fn unread_index_scopes_shadow_workers_label_only_workers_and_duplicate_test_urls() {
    use std::collections::HashMap;

    use crate::{
        labels::SHADOW_LABEL,
        load::state::{LoadSnapshot, TestFeed},
    };

    let (registry, monitor) = build_monitor();
    let shadow: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://unread-shadow.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-shadow"))
            .label(SHADOW_LABEL, "s1")
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry
        .register(Arc::clone(&shadow))
        .expect("register shadow");
    let t0 = Instant::now();
    monitor.apply_pushed_load(&shadow, 0, &push_with_both(Some(8_000), Some(0), false), t0);
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    assert!(snap.has_unread());
    assert!(snap.has_unread_for_model("m-shadow"));
    assert!(!snap.has_unread_for_model("m-other"));

    assert!(registry.refresh_models(&shadow, vec![ModelCard::new("m-shadow-next")]));
    let existing = Arc::new(snap.get(shadow.url()).expect("shadow report").clone());
    assert_eq!(
        monitor.load_state.publish(vec![(
            Arc::clone(&shadow),
            LoadOutcome::report(existing).replayed(),
        )]),
        1
    );
    let reconciled = monitor.load_snapshot();
    assert!(!reconciled.has_unread_for_model("m-shadow"));
    assert!(reconciled.has_unread_for_model("m-shadow-next"));
    assert!(!reconciled.has_unread_for_model("m-other"));

    let mut busy_shadow = push_with_both(Some(8_500), Some(0), false);
    busy_shadow.running_requests = 1;
    monitor.apply_pushed_load(&shadow, 0, &busy_shadow, t0 + Duration::from_millis(1));
    monitor.flush_pushed();
    assert!(registry.refresh_models(&shadow, vec![ModelCard::new("m-shadow-fail-b")]));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&shadow), LoadOutcome::Failed)]);
    let retained_fail1 = monitor.load_snapshot();
    assert!(retained_fail1.unread_for(shadow.as_ref()).is_some());
    assert!(!retained_fail1.has_unread_for_model("m-shadow-next"));
    assert!(retained_fail1.has_unread_for_model("m-shadow-fail-b"));

    assert!(registry.refresh_models(&shadow, vec![ModelCard::new("m-shadow-fail-c")]));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&shadow), LoadOutcome::Failed)]);
    let retained_fail2 = monitor.load_snapshot();
    assert!(retained_fail2.unread_for(shadow.as_ref()).is_some());
    assert!(!retained_fail2.has_unread_for_model("m-shadow-fail-b"));
    assert!(retained_fail2.has_unread_for_model("m-shadow-fail-c"));

    let labeled: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://unread-label.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .label("model_id", "m-label")
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let eligible = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            prefill_pending_tokens: Some(3_333),
            ..Default::default()
        }],
        ..Default::default()
    };
    let silent = WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Events,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            prefill_pending_tokens: None,
            ..Default::default()
        }],
        ..Default::default()
    };
    let from_sources = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(labeled.url().to_string(), eligible.clone())],
        |u| (u == labeled.url()).then(|| Arc::clone(&labeled)),
    );
    assert!(from_sources.has_unread_for_model("m-label"));
    assert!(!from_sources.has_unread_for_model("other"));

    let mut loads = HashMap::new();
    loads.insert(labeled.url().to_string(), eligible.clone());
    let mut feed_rx = None;
    let feed = TestFeed::attached_to(|rx| feed_rx = rx);
    feed.publish_with_workers(&[Arc::clone(&labeled)], &loads);
    let from_feed = feed_rx.as_ref().expect("rx").borrow().clone();
    assert!(from_feed.has_unread_for_model("m-label"));
    assert!(!from_feed.has_unread_for_model("other"));

    let deduped = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (labeled.url().to_string(), eligible),
            (labeled.url().to_string(), silent),
        ],
        |u| (u == labeled.url()).then(|| Arc::clone(&labeled)),
    );
    assert!(!deduped.has_unread());
    assert!(!deduped.has_unread_for_model("m-label"));
}

#[tokio::test]
async fn placeholder_only_poll_preserves_pushed_rank_telemetry_until_real_poll_or_withdrawal() {
    let (registry, monitor) = build_monitor();
    let worker: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://ph-preserve.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry.register(Arc::clone(&worker)).expect("register");

    let t0 = Instant::now();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    let push_record = |running, waiting, waiting_tokens, prefill| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: Some(0b1),
        running_requests: running,
        waiting_requests: waiting,
        waiting_uncached_tokens: Some(waiting_tokens),
        prefill_pending_tokens: Some(prefill),
        num_used_tokens: Some(4_096),
        max_total_num_tokens: Some(16_384),
        token_usage: 0.25,
        active_token_usage: Some(0.25),
        max_running_requests: 64,
        ..Default::default()
    };
    let placeholder_poll = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            max_total_num_tokens: 16_384,
            max_running_requests: 64,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };

    let rec1 = push_record(3, 2, 4_000, 6_000);
    monitor.apply_pushed_load(&worker, 0, &rec1, t0);
    monitor.flush_pushed();

    let snap = monitor.load_snapshot();
    let (sample1, _) = snap.scored_for(worker.as_ref()).expect("flushed push");
    let pub1 = sample1.publication;
    let expected_at1 = t0 - PUSHED_ONE_WAY_MARGIN;
    assert_eq!(sample1.load.source, LoadReportSource::Events);
    assert_eq!(sample1.load.verified_dp_rank_count(), Some(1));
    assert_eq!(sample1.load.sampled_at, Some(expected_at1));
    assert_eq!(snap.unread_for(worker.as_ref()), Some((6_000, margin)));
    assert!(snap.has_prefill_pending());
    assert!(worker.is_overloaded());

    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(100),
        placeholder_poll(t0 + Duration::from_millis(120)),
    );
    let snap = monitor.load_snapshot();
    let (after_ph, _) = snap.scored_for(worker.as_ref()).expect("preserved push");
    let row = &after_ph.load.loads[0];
    assert!(!row.is_placeholder);
    assert_eq!(row.num_running_reqs, 3);
    assert_eq!(row.num_waiting_reqs, 2);
    assert_eq!(row.num_waiting_uncached_tokens, 4_000);
    assert_eq!(row.prefill_pending_tokens, Some(6_000));
    assert_eq!(row.num_used_tokens, 4_096);
    assert_eq!(row.max_total_num_tokens, 16_384);
    assert_eq!(after_ph.load.source, LoadReportSource::Events);
    assert_eq!(after_ph.load.verified_dp_rank_count(), Some(1));
    assert_eq!(after_ph.load.sampled_at, Some(expected_at1));
    assert_eq!(after_ph.publication, pub1);
    assert_eq!(snap.unread_for(worker.as_ref()), Some((6_000, margin)));
    assert!(snap.has_prefill_pending());
    assert!(worker.is_overloaded());

    let rec2 = push_record(4, 3, 5_000, 7_000);
    let t_unflushed = t0 + Duration::from_millis(150);
    monitor.apply_pushed_load(&worker, 0, &rec2, t_unflushed);
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(200),
        placeholder_poll(t0 + Duration::from_millis(220)),
    );
    let snap = monitor.load_snapshot();
    let (after_unflushed, _) = snap.scored_for(worker.as_ref()).expect("unflushed push");
    let pub2 = after_unflushed.publication;
    assert!(pub2 > pub1);
    assert_eq!(after_unflushed.load.source, LoadReportSource::Events);
    assert_eq!(after_unflushed.load.verified_dp_rank_count(), Some(1));
    assert_eq!(after_unflushed.load.loads[0].num_running_reqs, 4);
    assert_eq!(after_unflushed.load.loads[0].num_waiting_reqs, 3);
    assert_eq!(
        after_unflushed.load.loads[0].num_waiting_uncached_tokens,
        5_000
    );
    assert_eq!(
        after_unflushed.load.loads[0].prefill_pending_tokens,
        Some(7_000)
    );
    assert_eq!(snap.unread_for(worker.as_ref()), Some((7_000, margin)));
    assert!(worker.is_overloaded());

    let real_at = t0 + Duration::from_millis(320);
    let real_poll = WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        source: LoadReportSource::Poll,
        sampled_at: Some(real_at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: false,
            num_running_reqs: 7,
            num_waiting_reqs: 0,
            num_waiting_uncached_tokens: 2_500,
            num_used_tokens: 8_192,
            max_total_num_tokens: 16_384,
            token_usage: 0.5,
            active_token_usage: Some(0.5),
            max_running_requests: 64,
            sampled_at: Some(real_at),
            ..Default::default()
        }],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(300),
        real_poll,
    );
    let snap = monitor.load_snapshot();
    let (after_real, _) = snap.scored_for(worker.as_ref()).expect("real poll");
    assert!(after_real.publication > pub2);
    assert_eq!(after_real.load.source, LoadReportSource::Poll);
    assert_eq!(after_real.load.verified_dp_rank_count(), Some(1));
    assert!(!after_real.load.loads[0].is_placeholder);
    assert_eq!(after_real.load.loads[0].num_running_reqs, 7);
    assert_eq!(after_real.load.loads[0].num_waiting_reqs, 0);
    assert_eq!(after_real.load.loads[0].num_waiting_uncached_tokens, 2_500);
    assert_eq!(after_real.load.loads[0].prefill_pending_tokens, None);
    assert_eq!(after_real.load.loads[0].num_used_tokens, 8_192);
    assert_eq!(snap.unread_for(worker.as_ref()), None);
    assert!(!snap.has_prefill_pending());
    assert!(!worker.is_overloaded());

    // A previously polled row is not a push and still updates to a newer placeholder poll.
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(350),
        placeholder_poll(t0 + Duration::from_millis(370)),
    );
    let snap = monitor.load_snapshot();
    let (after_polled_ph, _) = snap.scored_for(worker.as_ref()).expect("polled ph");
    assert_eq!(after_polled_ph.load.source, LoadReportSource::Poll);
    assert!(after_polled_ph.load.loads[0].is_placeholder);
    assert_eq!(after_polled_ph.load.loads[0].num_running_reqs, 0);

    monitor.apply_pushed_load(&worker, 0, &rec1, t0 + Duration::from_millis(400));
    monitor.flush_pushed();
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(450),
        placeholder_poll(t0 + Duration::from_millis(470)),
    );
    assert_eq!(
        monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .expect("preserved before empty poll")
            .0
            .load
            .loads[0]
            .num_running_reqs,
        3
    );
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(500),
        WorkerLoadResponse {
            dp_rank_count: 0,
            source: LoadReportSource::Poll,
            loads: Vec::new(),
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    assert!(matches!(
        snap.update_for(&worker),
        Some(LoadUpdate::Withdrawn(_))
    ));
    assert!(snap.scored_for(worker.as_ref()).is_none());
    assert_eq!(snap.unread_for(worker.as_ref()), None);
    assert!(!snap.has_prefill_pending());
    assert!(!worker.is_overloaded());

    monitor.apply_pushed_load(&worker, 0, &rec1, t0 + Duration::from_millis(600));
    monitor.flush_pushed();
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(650),
        placeholder_poll(t0 + Duration::from_millis(670)),
    );
    assert_eq!(
        monitor.load_snapshot().unread_for(worker.as_ref()),
        Some((6_000, margin))
    );
    monitor.retire_pushed_loads(&worker);
    let snap = monitor.load_snapshot();
    assert!(matches!(
        snap.update_for(&worker),
        Some(LoadUpdate::Withdrawn(_))
    ));
    assert!(snap.scored_for(worker.as_ref()).is_none());
    assert_eq!(snap.unread_for(worker.as_ref()), None);
    assert!(!snap.has_prefill_pending());
    assert!(!worker.is_overloaded());
}

#[tokio::test]
async fn placeholder_only_poll_handles_multi_rank_pinned_partial_capacity_and_demoted_states() {
    let (registry, monitor) = build_monitor();
    let now = Instant::now();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;

    let multi = worker_with_mode(
        "grpc://ph-multi.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&multi)).expect("reg multi");
    let multi_push = |running, waiting, tokens| common::EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: Some(0b11),
        running_requests: running,
        waiting_requests: waiting,
        waiting_uncached_tokens: Some(tokens),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    monitor.apply_pushed_load(&multi, 0, &multi_push(3, 1, 3_000), now);
    monitor.apply_pushed_load(&multi, 1, &multi_push(5, 2, 5_000), now);
    monitor.flush_pushed();
    let multi_pub = monitor
        .load_snapshot()
        .scored_for(multi.as_ref())
        .expect("multi pushed")
        .0
        .publication;

    let ph_two = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(now + Duration::from_millis(20)),
        loads: [0, 1]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                max_total_num_tokens: 16_384,
                sampled_at: Some(now + Duration::from_millis(20)),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    publish_poll_at(&monitor, &multi, now + Duration::from_millis(10), ph_two);
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(multi.as_ref()).expect("multi preserved");
    assert_eq!(
        (
            sample.load.loads[0].num_running_reqs,
            sample.load.loads[1].num_running_reqs
        ),
        (3, 5)
    );
    assert_eq!(sample.load.source, LoadReportSource::Events);
    assert_eq!(sample.load.verified_dp_rank_count(), Some(2));
    assert_eq!(sample.publication, multi_pub);

    // Capacity-carrying 1-rank placeholder poll preserves rank 0 without retracting rank 1.
    let ph_one_cap = WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(now + Duration::from_millis(40)),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            max_total_num_tokens: 16_384,
            sampled_at: Some(now + Duration::from_millis(40)),
            ..Default::default()
        }],
        ..Default::default()
    };
    publish_poll_at(
        &monitor,
        &multi,
        now + Duration::from_millis(30),
        ph_one_cap,
    );
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(multi.as_ref()).expect("partial ph poll");
    assert_eq!(sample.load.dp_rank_count, 2);
    assert!(sample.load.dp_rank_count_unverified);
    assert_eq!(sample.load.loads.len(), 1);
    assert_eq!(sample.load.loads[0].dp_rank, 0);
    assert_eq!(sample.load.loads[0].num_running_reqs, 3);
    monitor.apply_pushed_load(
        &multi,
        0,
        &multi_push(4, 1, 3_500),
        now + Duration::from_millis(50),
    );
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    let (repub, _) = snap.scored_for(multi.as_ref()).expect("republished");
    assert_eq!(repub.load.loads.len(), 2);
    assert!(!repub.load.loads[0].verdict_excluded);
    assert!(repub.load.loads[1].verdict_excluded);

    // Mixed poll (one real rank + one placeholder) still replaces both rows.
    monitor.apply_pushed_load(
        &multi,
        1,
        &multi_push(5, 2, 5_000),
        now + Duration::from_millis(60),
    );
    monitor.flush_pushed();
    let mixed = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(now + Duration::from_millis(80)),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: false,
                num_running_reqs: 1,
                max_total_num_tokens: 16_384,
                sampled_at: Some(now + Duration::from_millis(80)),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_uncached_tokens: 1_500,
                max_total_num_tokens: 16_384,
                sampled_at: Some(now + Duration::from_millis(80)),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    publish_poll_at(&monitor, &multi, now + Duration::from_millis(70), mixed);
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(multi.as_ref()).expect("mixed poll");
    assert_eq!(sample.load.source, LoadReportSource::Poll);
    assert_eq!(sample.load.loads[0].num_running_reqs, 1);
    assert!(sample.load.loads[1].is_placeholder);
    assert_eq!(sample.load.loads[1].num_waiting_uncached_tokens, 1_500);

    let pinned: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new("grpc://ph-pinned.invalid:50051@1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .model(ModelCard::new("llama-3"))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry.register(Arc::clone(&pinned)).expect("reg pinned");
    monitor.apply_pushed_load(&pinned, 1, &multi_push(6, 2, 4_500), now);
    monitor.flush_pushed();
    publish_poll_at(
        &monitor,
        &pinned,
        now + Duration::from_millis(10),
        WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(pinned.as_ref()).expect("pinned preserved");
    assert_eq!(sample.load.source, LoadReportSource::Events);
    assert_eq!(sample.load.verified_dp_rank_count(), Some(1));
    assert_eq!(sample.load.loads[0].num_running_reqs, 6);
    assert_eq!(sample.load.loads[0].num_waiting_uncached_tokens, 4_500);
    publish_poll_at(
        &monitor,
        &pinned,
        now + Duration::from_millis(20),
        WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 2,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    assert_eq!(
        monitor
            .load_snapshot()
            .scored_for(pinned.as_ref())
            .expect("pinned real poll")
            .0
            .load
            .loads[0]
            .num_running_reqs,
        2
    );
    publish_poll_at(
        &monitor,
        &pinned,
        now + Duration::from_millis(30),
        WorkerLoadResponse {
            dp_rank_count: 0,
            source: LoadReportSource::Poll,
            loads: Vec::new(),
            ..Default::default()
        },
    );
    assert!(matches!(
        monitor.load_snapshot().update_for(&pinned),
        Some(LoadUpdate::Withdrawn(_))
    ));

    let widen = worker_with_mode(
        "grpc://ph-widen.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&widen)).expect("reg widen");
    let mut single_busy = push_with_both(Some(6_000), Some(3_000), false);
    single_busy.running_requests = 2;
    single_busy.waiting_requests = 1;
    monitor.apply_pushed_load(&widen, 0, &single_busy, now);
    monitor.flush_pushed();
    assert_eq!(
        monitor.load_snapshot().unread_for(widen.as_ref()),
        Some((6_000, margin))
    );
    publish_poll_at(
        &monitor,
        &widen,
        now + Duration::from_millis(10),
        WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    let (sample, _) = snap.scored_for(widen.as_ref()).expect("widened");
    assert_eq!(sample.load.dp_rank_count, 2);
    assert!(sample.load.dp_rank_count_unverified);
    assert_eq!(sample.load.loads[0].num_running_reqs, 2);
    assert_eq!(sample.load.loads[0].num_waiting_uncached_tokens, 3_000);
    assert_eq!(snap.unread_for(widen.as_ref()), None);

    let kept = worker_with_mode(
        "grpc://ph-kept.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&kept)).expect("reg kept");
    monitor.apply_pushed_load(&kept, 0, &single_busy, now);
    monitor.flush_pushed();
    monitor
        .load_state
        .publish(vec![(Arc::clone(&kept), LoadOutcome::Failed)]);
    let kept_pub = monitor
        .load_snapshot()
        .scored_for(kept.as_ref())
        .expect("KeptForScoring")
        .0
        .publication;
    assert!(monitor.load_snapshot().report(kept.url()).is_none());
    publish_poll_at(
        &monitor,
        &kept,
        now + Duration::from_millis(10),
        WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    assert!(snap.report(kept.url()).is_none());
    let (still_kept, _) = snap
        .scored_for(kept.as_ref())
        .expect("still KeptForScoring");
    assert_eq!(still_kept.publication, kept_pub);
    assert_eq!(still_kept.load.loads[0].num_running_reqs, 2);
    assert_eq!(snap.unread_for(kept.as_ref()), Some((6_000, margin)));
    publish_poll_at(
        &monitor,
        &kept,
        now + Duration::from_millis(20),
        WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    assert!(snap.report(kept.url()).is_some());
    assert_eq!(
        snap.scored_for(kept.as_ref())
            .expect("restored Live")
            .0
            .load
            .loads[0]
            .num_running_reqs,
        1
    );

    let stale = worker_with_mode(
        "grpc://ph-stale.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&stale)).expect("reg stale");
    let t_stale = now
        .checked_sub(KEPT_REPORT_LIFE + Duration::from_secs(5))
        .expect("monotonic clock past KEPT_REPORT_LIFE");
    monitor.apply_pushed_load(&stale, 0, &single_busy, t_stale);
    monitor.flush_pushed();
    monitor
        .load_state
        .publish(vec![(Arc::clone(&stale), LoadOutcome::Failed)]);
    let snap = monitor.load_snapshot();
    assert!(snap.report(stale.url()).is_none());
    assert!(snap.scored_for(stale.as_ref()).is_none());
    let adm_pub = snap.sample_for(&stale).expect("AdmissionOnly").publication;
    publish_poll_at(
        &monitor,
        &stale,
        now,
        WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    assert!(snap.report(stale.url()).is_none());
    assert!(snap.scored_for(stale.as_ref()).is_none());
    assert_eq!(snap.unread_for(stale.as_ref()), None);
    assert_eq!(
        snap.sample_for(&stale)
            .expect("still AdmissionOnly")
            .publication,
        adm_pub
    );
    publish_poll_at(
        &monitor,
        &stale,
        now + Duration::from_millis(10),
        WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let snap = monitor.load_snapshot();
    assert!(snap.report(stale.url()).is_some());
    assert_eq!(
        snap.scored_for(stale.as_ref())
            .expect("stale restored by real poll")
            .0
            .load
            .loads[0]
            .num_running_reqs,
        1
    );
}

#[tokio::test(start_paused = true)]
async fn placeholder_only_poll_never_revives_demoted_entries_across_retire_order_or_expiry() {
    let (registry, monitor) = build_monitor();
    let t0 = tokio::time::Instant::now().into_std();
    let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
    let mut single_busy = push_with_both(Some(6_000), Some(3_000), false);
    single_busy.running_requests = 2;
    single_busy.waiting_requests = 1;
    let one_rank_ph = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };

    // 1. Retired placeholder-only poll (later failure delivered first) after recover() stays AdmissionOnly.
    let retired_w = worker_with_mode(
        "grpc://ph-retired-adm.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&retired_w))
        .expect("reg retired_w");
    monitor.apply_pushed_load(&retired_w, 0, &single_busy, t0);
    monitor.flush_pushed();
    monitor.load_state.recover(Vec::new());
    assert!(monitor
        .load_snapshot()
        .scored_for(retired_w.as_ref())
        .is_none());
    assert!(monitor.load_snapshot().sample_for(&retired_w).is_some());

    let run = monitor.polls.lock().run;
    let members = std::slice::from_ref(&retired_w);
    let poll_ph = PollAnswer::new(
        t0 + Duration::from_millis(10),
        0,
        None,
        vec![(
            Arc::clone(&retired_w),
            Some(one_rank_ph(t0 + Duration::from_millis(12))),
        )],
    );
    let poll_fail = PollAnswer::new(
        t0 + Duration::from_millis(15),
        0,
        None,
        vec![(Arc::clone(&retired_w), None)],
    );
    assert!(monitor.publish_polled(run, retired_w.model_id(), members, vec![poll_fail]));
    assert!(monitor.publish_polled(run, retired_w.model_id(), members, vec![poll_ph]));
    let snap = monitor.load_snapshot();
    assert!(snap.report(retired_w.url()).is_none());
    assert!(
        snap.scored_for(retired_w.as_ref()).is_none(),
        "retired placeholder-only poll must not revive AdmissionOnly into KeptForScoring"
    );
    assert_eq!(snap.unread_for(retired_w.as_ref()), None);
    assert!(snap.sample_for(&retired_w).is_some());

    // 2a. Equal/older (asked <= received) placeholder-only polls keep AdmissionOnly and KeptForScoring demoted.
    let older_adm = worker_with_mode(
        "grpc://ph-older-adm.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&older_adm))
        .expect("reg older_adm");
    monitor.apply_pushed_load(&older_adm, 0, &single_busy, t0);
    monitor.flush_pushed();
    monitor.load_state.recover(Vec::new());
    let older_adm_pub = monitor
        .load_snapshot()
        .sample_for(&older_adm)
        .expect("AdmissionOnly")
        .publication;
    for asked in [t0, t0 - Duration::from_millis(5)] {
        publish_poll_at(&monitor, &older_adm, asked, one_rank_ph(t0));
        let snap = monitor.load_snapshot();
        assert!(snap.report(older_adm.url()).is_none());
        assert!(
            snap.scored_for(older_adm.as_ref()).is_none(),
            "equal/older placeholder-only poll must not revive AdmissionOnly"
        );
        assert_eq!(snap.unread_for(older_adm.as_ref()), None);
        assert_eq!(
            snap.sample_for(&older_adm)
                .expect("still AdmissionOnly")
                .publication,
            older_adm_pub
        );
    }

    let older_kept = worker_with_mode(
        "grpc://ph-older-kept.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&older_kept))
        .expect("reg older_kept");
    monitor.apply_pushed_load(&older_kept, 0, &single_busy, t0);
    monitor.flush_pushed();
    monitor
        .load_state
        .publish(vec![(Arc::clone(&older_kept), LoadOutcome::Failed)]);
    let older_kept_pub = monitor
        .load_snapshot()
        .scored_for(older_kept.as_ref())
        .expect("KeptForScoring")
        .0
        .publication;
    publish_poll_at(
        &monitor,
        &older_kept,
        t0 - Duration::from_millis(5),
        one_rank_ph(t0),
    );
    let snap = monitor.load_snapshot();
    assert!(
        snap.report(older_kept.url()).is_none(),
        "older placeholder-only poll must not promote KeptForScoring to Live"
    );
    let (still_kept, _) = snap
        .scored_for(older_kept.as_ref())
        .expect("still KeptForScoring");
    assert_eq!(still_kept.publication, older_kept_pub);
    assert_eq!(snap.unread_for(older_kept.as_ref()), Some((6_000, margin)));

    // 2b. Stale policy-version placeholder-only poll keeps AdmissionOnly demoted.
    struct FixedVersionWriter;
    impl OverloadWriter for FixedVersionWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((2, 1))
        }
        fn write(&self, _: &Arc<dyn Worker>, _: bool, _: (u64, u64)) -> bool {
            false
        }
    }
    impl LoadConsumer for FixedVersionWriter {
        fn needs_loads(&self) -> bool {
            false
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }
    let v_reg = Arc::new(WorkerRegistry::new());
    let v_mon = Arc::new(WorkerMonitor::new(
        Arc::clone(&v_reg),
        Arc::new(FixedVersionWriter),
        5,
        false,
        false,
    ));
    let stale_ver = worker_with_mode(
        "grpc://ph-stale-ver.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    v_reg
        .register(Arc::clone(&stale_ver))
        .expect("reg stale_ver");
    let mut unmasked_busy = push_with_both(Some(6_000), Some(3_000), false);
    unmasked_busy.dp_rank_mask = None;
    unmasked_busy.running_requests = 2;
    unmasked_busy.waiting_requests = 1;
    v_mon.apply_pushed_load(&stale_ver, 0, &unmasked_busy, t0);
    assert!(
        v_mon
            .pushed_reports
            .lock()
            .get(stale_ver.url())
            .expect("stale_ver file")
            .set
            .is_none(),
        "unmasked push establishes no rank set, so stale-version poll reaches lay_polled"
    );
    v_mon.flush_pushed();
    v_mon.load_state.recover(Vec::new());
    let stale_ver_pub = v_mon
        .load_snapshot()
        .sample_for(&stale_ver)
        .expect("AdmissionOnly")
        .publication;
    let v_run = v_mon.polls.lock().run;
    assert!(v_mon.publish_polled(
        v_run,
        stale_ver.model_id(),
        std::slice::from_ref(&stale_ver),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(10),
            0,
            Some((1, 1)),
            vec![(
                Arc::clone(&stale_ver),
                Some(one_rank_ph(t0 + Duration::from_millis(12)))
            )],
        )],
    ));
    let v_snap = v_mon.load_snapshot();
    assert!(v_snap.report(stale_ver.url()).is_none());
    assert!(
        v_snap.scored_for(stale_ver.as_ref()).is_none(),
        "stale-version placeholder-only poll must not revive AdmissionOnly"
    );
    assert_eq!(
        v_snap
            .sample_for(&stale_ver)
            .expect("still AdmissionOnly")
            .publication,
        stale_ver_pub
    );

    // 3. KeptForScoring past KEPT_REPORT_LIFE demotes to AdmissionOnly on a placeholder-only poll.
    let expiring = worker_with_mode(
        "grpc://ph-expiring-kept.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&expiring))
        .expect("reg expiring");
    monitor.apply_pushed_load(&expiring, 0, &single_busy, t0);
    monitor.flush_pushed();
    monitor
        .load_state
        .publish(vec![(Arc::clone(&expiring), LoadOutcome::Failed)]);
    let expiring_kept_pub = monitor
        .load_snapshot()
        .scored_for(expiring.as_ref())
        .expect("KeptForScoring before expiry")
        .0
        .publication;
    assert_eq!(
        monitor.load_snapshot().unread_for(expiring.as_ref()),
        Some((6_000, margin))
    );
    tokio::time::advance(KEPT_REPORT_LIFE + Duration::from_secs(1)).await;
    let t_expired = tokio::time::Instant::now().into_std();
    publish_poll_at(&monitor, &expiring, t_expired, one_rank_ph(t_expired));
    let snap = monitor.load_snapshot();
    assert!(snap.report(expiring.url()).is_none());
    assert!(
        snap.scored_for(expiring.as_ref()).is_none(),
        "expired KeptForScoring must demote to AdmissionOnly on placeholder-only poll"
    );
    assert_eq!(snap.unread_for(expiring.as_ref()), None);
    let demoted = snap.sample_for(&expiring).expect("demoted AdmissionOnly");
    assert!(demoted.publication > expiring_kept_pub);
}

#[tokio::test]
async fn placeholder_only_poll_excluded_unflushed_sibling_keeps_demoted_rank_demoted() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let rank_push = |width, running, waiting| common::EngineLoad {
        dp_rank_count: Some(width),
        running_requests: running,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let ph_poll = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let worker = worker_with_mode(
        "grpc://ph-excl-sib.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("reg worker");
    monitor.apply_pushed_load(&worker, 0, &rank_push(2, 3, 2), t0);
    monitor.flush_pushed();
    monitor.load_state.recover(Vec::new());
    assert!(monitor
        .load_snapshot()
        .scored_for(worker.as_ref())
        .is_none());

    monitor.apply_pushed_load(
        &worker,
        1,
        &rank_push(2, 1, 0),
        t0 + Duration::from_millis(5),
    );
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(10),
        ph_poll(&[0], t0 + Duration::from_millis(12)),
    );
    let snap = monitor.load_snapshot();
    assert!(
        snap.report(worker.url()).is_none(),
        "excluded unflushed sibling must not promote AdmissionOnly rank 0 to Live"
    );
    assert!(
        snap.scored_for(worker.as_ref()).is_none(),
        "excluded unflushed sibling must not restore scoring for stale rank 0"
    );
    let sample = snap.sample_for(&worker).expect("stays AdmissionOnly");
    let r0 = sample
        .load
        .loads
        .iter()
        .find(|r| r.dp_rank == 0)
        .expect("rank 0");
    let r1 = sample
        .load
        .loads
        .iter()
        .find(|r| r.dp_rank == 1)
        .expect("rank 1");
    assert!(!r0.verdict_excluded && !r0.is_placeholder && r0.num_running_reqs == 3);
    assert!(r1.verdict_excluded);

    let current_sib = worker_with_mode(
        "grpc://ph-curr-sib.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&current_sib))
        .expect("reg current_sib");
    monitor.apply_pushed_load(&current_sib, 0, &rank_push(2, 3, 2), t0);
    monitor.flush_pushed();
    monitor.load_state.recover(Vec::new());
    monitor.apply_pushed_load(
        &current_sib,
        1,
        &rank_push(2, 4, 1),
        t0 + Duration::from_millis(5),
    );
    publish_poll_at(
        &monitor,
        &current_sib,
        t0 + Duration::from_millis(10),
        ph_poll(&[0, 1], t0 + Duration::from_millis(12)),
    );
    let snap = monitor.load_snapshot();
    assert!(
        snap.report(current_sib.url()).is_some(),
        "unflushed sibling remaining current after poll publishes Live"
    );

    let remap_w = worker_with_mode(
        "grpc://ph-remap-sib.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry
        .register(Arc::clone(&remap_w))
        .expect("reg remap_w");
    let mut remap_push0 = rank_push(1, 3, 2);
    remap_push0.max_running_requests = 0;
    let mut remap_push1 = rank_push(1, 1, 0);
    remap_push1.max_running_requests = 0;
    monitor.apply_pushed_load(&remap_w, 0, &remap_push0, t0 + Duration::from_millis(5));
    monitor.flush_pushed();
    monitor.load_state.recover(Vec::new());
    monitor.apply_pushed_load(&remap_w, 1, &remap_push1, t0);
    publish_poll_at(
        &monitor,
        &remap_w,
        t0 + Duration::from_millis(10),
        ph_poll(&[0, 1], t0 + Duration::from_millis(12)),
    );
    let snap = monitor.load_snapshot();
    assert!(
        snap.report(remap_w.url()).is_none(),
        "remap-excluded unflushed sibling must not promote AdmissionOnly rank 0 to Live"
    );
    assert!(snap.scored_for(remap_w.as_ref()).is_none());
    let remap_sample = snap.sample_for(&remap_w).expect("stays AdmissionOnly");
    assert!(
        remap_sample
            .load
            .loads
            .iter()
            .find(|r| r.dp_rank == 1)
            .expect("rank 1")
            .verdict_excluded
    );
}

#[tokio::test]
async fn placeholder_only_poll_does_not_reinstate_cleared_overload_veto_without_fresh_telemetry() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank_push = |width, running, waiting| common::EngineLoad {
        dp_rank_count: Some(width),
        running_requests: running,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let ph_poll = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let fail_poll = |w: &Arc<dyn Worker>, asked: Instant| {
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(w),
            vec![PollAnswer::new(asked, 0, None, vec![(Arc::clone(w), None)])],
        ));
    };

    let w1 = mk_worker("grpc://ph-veto-rejudge.invalid:50051");
    monitor.apply_pushed_load(&w1, 0, &rank_push(2, 2, 5), t0);
    monitor.apply_pushed_load(&w1, 1, &rank_push(2, 0, 0), t0);
    monitor.flush_pushed();
    assert!(w1.is_overloaded());

    fail_poll(&w1, t0 + Duration::from_millis(10));
    assert!(!w1.is_overloaded(), "failed fetch clears default veto");
    assert!(monitor.load_snapshot().report(w1.url()).is_none());

    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(20),
        ph_poll(&[0], t0 + Duration::from_millis(22)),
    );
    assert!(
        !w1.is_overloaded(),
        "placeholder-only poll excluding sibling must not reinstate cleared overload veto"
    );
    assert!(monitor.load_snapshot().report(w1.url()).is_none());

    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(30),
        WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(32)),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                num_waiting_reqs: 5,
                max_total_num_tokens: 16_384,
                sampled_at: Some(t0 + Duration::from_millis(32)),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    assert!(
        w1.is_overloaded(),
        "real poll with fresh hot telemetry restores veto"
    );
    assert!(monitor.load_snapshot().report(w1.url()).is_some());

    let w2 = mk_worker("grpc://ph-veto-widen.invalid:50051");
    monitor.apply_pushed_load(&w2, 0, &rank_push(1, 2, 5), t0);
    monitor.flush_pushed();
    assert!(w2.is_overloaded());
    fail_poll(&w2, t0 + Duration::from_millis(10));
    assert!(!w2.is_overloaded());
    publish_poll_at(
        &monitor,
        &w2,
        t0 + Duration::from_millis(20),
        ph_poll(&[0, 1], t0 + Duration::from_millis(22)),
    );
    assert!(
        !w2.is_overloaded(),
        "widening placeholder-only poll must not reinstate cleared overload veto"
    );
    assert!(monitor.load_snapshot().report(w2.url()).is_none());

    let w3 = mk_worker("grpc://ph-veto-clear.invalid:50051");
    monitor.apply_pushed_load(&w3, 0, &rank_push(2, 0, 0), t0);
    monitor.apply_pushed_load(&w3, 1, &rank_push(2, 2, 5), t0);
    monitor.flush_pushed();
    assert!(w3.is_overloaded());
    publish_poll_at(
        &monitor,
        &w3,
        t0 + Duration::from_millis(20),
        ph_poll(&[0], t0 + Duration::from_millis(22)),
    );
    assert!(
        !w3.is_overloaded(),
        "excluding the hot rank still clears the overload veto"
    );
}

#[tokio::test]
async fn placeholder_only_poll_does_not_revive_withdrawn_report_on_overload_writer_host() {
    struct VersionedWriter(Arc<WorkerRegistry>);
    impl OverloadWriter for VersionedWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((2, 1))
        }
        fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
            self.0.set_worker_overloaded(w, ov)
        }
    }
    impl LoadConsumer for VersionedWriter {
        fn needs_loads(&self) -> bool {
            false
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(VersionedWriter(Arc::clone(&registry))),
        5,
        false,
        false,
    ));
    let t0 = Instant::now();
    let worker = worker_with_mode(
        "grpc://ph-withdrawn-ow.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&worker)).expect("reg worker");
    let busy_push = common::EngineLoad {
        dp_rank_count: Some(1),
        running_requests: 3,
        waiting_requests: 2,
        num_used_tokens: Some(4_096),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let empty_pos = || WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Poll,
        loads: Vec::new(),
        ..Default::default()
    };
    let ph_cap = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            max_total_num_tokens: 16_384,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };
    let publish_v = |w: &Arc<dyn Worker>, asked: Instant, load: WorkerLoadResponse| {
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(w),
            vec![PollAnswer::new(
                asked,
                0,
                Some((2, 1)),
                vec![(Arc::clone(w), Some(load))],
            )],
        ));
    };

    monitor.apply_pushed_load(&worker, 0, &busy_push, t0);
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().report(worker.url()).is_some());

    publish_v(&worker, t0 + Duration::from_millis(10), empty_pos());
    let snap = monitor.load_snapshot();
    let withdrawn_pub = match snap.update_for(&worker) {
        Some(LoadUpdate::Withdrawn(p)) => p,
        other => panic!("expected Withdrawn, got {other:?}"),
    };
    assert!(snap.report(worker.url()).is_none());
    assert!(snap.sample_for(&worker).is_none());

    publish_v(
        &worker,
        t0 + Duration::from_millis(20),
        ph_cap(t0 + Duration::from_millis(22)),
    );
    let snap = monitor.load_snapshot();
    assert!(
        matches!(snap.update_for(&worker), Some(LoadUpdate::Withdrawn(p)) if p == withdrawn_pub),
        "placeholder-only poll must not revive a withdrawn report as Live"
    );
    assert!(snap.report(worker.url()).is_none());
    assert!(snap.scored_for(worker.as_ref()).is_none());
    assert!(snap.sample_for(&worker).is_none());
    assert!(
        !monitor
            .worker_load_manager
            .dp_cached_loads
            .read()
            .contains_key(worker.url()),
        "skipped withdrawn replay must not repopulate DP rank cache"
    );

    publish_v(
        &worker,
        t0 + Duration::from_millis(30),
        WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(32)),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                max_total_num_tokens: 16_384,
                sampled_at: Some(t0 + Duration::from_millis(32)),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let live = monitor
        .load_snapshot()
        .report(worker.url())
        .expect("real poll restores Live")
        .0
        .loads[0]
        .num_running_reqs;
    assert_eq!(live, 1);

    let batch_w = worker_with_mode(
        "grpc://ph-withdrawn-batch.invalid:50051",
        "llama-3",
        ConnectionMode::Grpc,
    );
    registry.register(Arc::clone(&batch_w)).expect("reg batch");
    monitor.apply_pushed_load(&batch_w, 0, &busy_push, t0);
    monitor.flush_pushed();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        batch_w.model_id(),
        std::slice::from_ref(&batch_w),
        vec![
            PollAnswer::new(
                t0 + Duration::from_millis(10),
                0,
                Some((2, 1)),
                vec![(Arc::clone(&batch_w), Some(empty_pos()))],
            ),
            PollAnswer::new(
                t0 + Duration::from_millis(20),
                0,
                Some((2, 1)),
                vec![(
                    Arc::clone(&batch_w),
                    Some(ph_cap(t0 + Duration::from_millis(22)))
                )],
            ),
        ],
    ));
    let snap = monitor.load_snapshot();
    assert!(
        matches!(snap.update_for(&batch_w), Some(LoadUpdate::Withdrawn(_))),
        "same-batch empty poll followed by placeholder-only poll must stay Withdrawn"
    );
    assert!(snap.report(batch_w.url()).is_none());
}

#[tokio::test]
async fn placeholder_only_poll_live_overload_verdict_independent_of_flush_order() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.8),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let kv_push = |usage: f64| common::EngineLoad {
        dp_rank_count: Some(2),
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let rank1_ph = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            is_placeholder: true,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };

    for (url, flush_before_poll) in [
        ("grpc://ph-live-flushed.invalid:50051", true),
        ("grpc://ph-live-unflushed.invalid:50051", false),
    ] {
        let worker = mk_worker(url);
        monitor.apply_pushed_load(&worker, 0, &kv_push(0.0), t0);
        monitor.flush_pushed();
        assert!(!worker.is_overloaded());

        let poll_asked = t0 + Duration::from_millis(10);
        monitor.apply_pushed_load(&worker, 1, &kv_push(1.0), t0 + Duration::from_millis(20));
        if flush_before_poll {
            monitor.flush_pushed();
        }
        assert!(
            !worker.is_overloaded(),
            "mean 0.5 across [0, 1] is below 0.8 threshold"
        );

        publish_poll_at(
            &monitor,
            &worker,
            poll_asked,
            rank1_ph(t0 + Duration::from_millis(25)),
        );
        assert!(
            worker.is_overloaded(),
            "live worker must set overload veto when rank 0 is excluded regardless of flush order (flush_before_poll={flush_before_poll})"
        );
        assert!(monitor.load_snapshot().report(worker.url()).is_some());
    }
}

#[tokio::test]
async fn placeholder_only_poll_withdrawn_replay_skips_all_overload_writer_verdicts() {
    struct RecordingWriter {
        registry: Arc<WorkerRegistry>,
        calls: Mutex<Vec<(String, bool)>>,
    }
    impl OverloadWriter for RecordingWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((2, 1))
        }
        fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
            self.calls.lock().push((w.url().to_string(), ov));
            self.registry.set_worker_overloaded(w, ov)
        }
    }
    impl LoadConsumer for RecordingWriter {
        fn needs_loads(&self) -> bool {
            false
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(RecordingWriter {
        registry: Arc::clone(&registry),
        calls: Mutex::new(Vec::new()),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.5),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let hot_unmasked = common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: 1.0,
        active_token_usage: Some(1.0),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let empty_pos = || WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Poll,
        loads: Vec::new(),
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let publish_v = |w: &Arc<dyn Worker>, asked: Instant, load: Option<WorkerLoadResponse>| {
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(w),
            vec![PollAnswer::new(
                asked,
                0,
                Some((2, 1)),
                vec![(Arc::clone(w), load)],
            )],
        ));
    };

    let w1 = mk_worker("grpc://ph-ow-withdrawn-sep.invalid:50051");
    monitor.apply_pushed_load(&w1, 0, &hot_unmasked, t0);
    monitor.flush_pushed();
    assert!(w1.is_overloaded());
    writer.calls.lock().clear();

    publish_v(&w1, t0 + Duration::from_millis(10), Some(empty_pos()));
    let withdrawn_pub = match monitor.load_snapshot().update_for(&w1) {
        Some(LoadUpdate::Withdrawn(p)) => p,
        other => panic!("expected Withdrawn, got {other:?}"),
    };
    for (step, ranks) in [
        (20u64, &[0, 1, 2][..]),
        (30, &[0, 1][..]),
        (40, &[0, 1, 2][..]),
    ] {
        publish_v(
            &w1,
            t0 + Duration::from_millis(step),
            Some(ph_list(ranks, t0 + Duration::from_millis(step + 2))),
        );
    }
    assert!(
        writer.calls.lock().is_empty(),
        "discarded withdrawn replays must write no positive or negative overload verdicts, got {:?}",
        *writer.calls.lock()
    );
    assert!(w1.is_overloaded());
    assert!(matches!(
        monitor.load_snapshot().update_for(&w1),
        Some(LoadUpdate::Withdrawn(p)) if p == withdrawn_pub
    ));

    publish_v(
        &w1,
        t0 + Duration::from_millis(50),
        Some(WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(52)),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                token_usage: 0.0,
                active_token_usage: Some(0.0),
                max_total_num_tokens: 16_384,
                sampled_at: Some(t0 + Duration::from_millis(52)),
                ..Default::default()
            }],
            ..Default::default()
        }),
    );
    assert_eq!(*writer.calls.lock(), vec![(w1.url().to_string(), false)]);
    assert!(!w1.is_overloaded());
    assert!(monitor.load_snapshot().report(w1.url()).is_some());

    let w2 = mk_worker("grpc://ph-ow-withdrawn-batch.invalid:50051");
    monitor.apply_pushed_load(&w2, 0, &hot_unmasked, t0);
    monitor.flush_pushed();
    assert!(w2.is_overloaded());
    writer.calls.lock().clear();

    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w2.model_id(),
        std::slice::from_ref(&w2),
        vec![
            PollAnswer::new(
                t0 + Duration::from_millis(10),
                0,
                Some((2, 1)),
                vec![(Arc::clone(&w2), Some(empty_pos()))],
            ),
            PollAnswer::new(
                t0 + Duration::from_millis(20),
                0,
                Some((2, 1)),
                vec![(
                    Arc::clone(&w2),
                    Some(ph_list(&[0, 1, 2], t0 + Duration::from_millis(22)))
                )],
            ),
            PollAnswer::new(
                t0 + Duration::from_millis(30),
                0,
                Some((2, 1)),
                vec![(
                    Arc::clone(&w2),
                    Some(ph_list(&[0, 1], t0 + Duration::from_millis(32)))
                )],
            ),
            PollAnswer::new(
                t0 + Duration::from_millis(40),
                0,
                Some((2, 1)),
                vec![(
                    Arc::clone(&w2),
                    Some(ph_list(&[0, 1, 2], t0 + Duration::from_millis(42)))
                )],
            ),
        ],
    ));
    assert!(
        writer.calls.lock().is_empty(),
        "same-batch withdrawal followed by placeholder-only replays must write no verdicts, got {:?}",
        *writer.calls.lock()
    );
    assert!(w2.is_overloaded());
    assert!(matches!(
        monitor.load_snapshot().update_for(&w2),
        Some(LoadUpdate::Withdrawn(_))
    ));

    let w3 = mk_worker("grpc://ph-ow-demoted.invalid:50051");
    monitor.apply_pushed_load(&w3, 0, &hot_unmasked, t0);
    monitor.flush_pushed();
    assert!(w3.is_overloaded());
    writer.calls.lock().clear();

    publish_v(&w3, t0 + Duration::from_millis(10), None);
    for (step, ranks) in [
        (20u64, &[0, 1, 2][..]),
        (30, &[0, 1][..]),
        (40, &[0, 1, 2][..]),
    ] {
        publish_v(
            &w3,
            t0 + Duration::from_millis(step),
            Some(ph_list(ranks, t0 + Duration::from_millis(step + 2))),
        );
    }
    assert!(
        writer.calls.lock().is_empty(),
        "demoted placeholder-only replays must write no overload verdicts, got {:?}",
        *writer.calls.lock()
    );
    assert!(w3.is_overloaded());
    assert!(monitor.load_snapshot().report(w3.url()).is_none());
}

#[tokio::test]
async fn placeholder_only_poll_clears_latched_default_veto_when_excluding_unflushed_hot_rank() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank_push = |waiting| common::EngineLoad {
        dp_rank_count: Some(2),
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };
    let rank0_ph = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };

    for (url, flush_rank1) in [
        ("grpc://ph-latch-unflushed.invalid:50051", false),
        ("grpc://ph-latch-flushed.invalid:50051", true),
    ] {
        let worker = mk_worker(url);
        monitor.apply_pushed_load(&worker, 0, &rank_push(0), t0);
        monitor.flush_pushed();
        assert!(!worker.is_overloaded());

        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            worker.model_id(),
            std::slice::from_ref(&worker),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(10),
                0,
                None,
                vec![(Arc::clone(&worker), None)],
            )],
        ));
        assert!(monitor.load_snapshot().report(worker.url()).is_none());

        monitor.apply_pushed_load(&worker, 1, &rank_push(5), t0 + Duration::from_millis(20));
        if flush_rank1 {
            monitor.flush_pushed();
        }
        assert!(worker.is_overloaded(), "hot rank 1 push sets default veto");

        publish_poll_at(
            &monitor,
            &worker,
            t0 + Duration::from_millis(30),
            rank0_ph(t0 + Duration::from_millis(32)),
        );
        assert!(
            !worker.is_overloaded(),
            "excluding hot rank 1 must clear default veto (flush_rank1={flush_rank1})"
        );
        if !flush_rank1 {
            assert!(
                monitor.load_snapshot().report(worker.url()).is_none(),
                "unflushed excluded sibling keeps idle rank 0 demoted"
            );
        }
    }
}

#[tokio::test]
async fn placeholder_only_poll_for_verdict_honors_remap_excluded_rows() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str, threshold: f64| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(threshold),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let remap_push = |usage: f64| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let filtered = mk_worker("grpc://ph-remap-filtered.invalid:50051", 0.5);
    monitor.apply_pushed_load(&filtered, 0, &remap_push(1.0), t0);
    monitor.apply_pushed_load(
        &filtered,
        1,
        &remap_push(0.0),
        t0 + Duration::from_millis(1),
    );
    monitor.apply_pushed_load(
        &filtered,
        2,
        &remap_push(0.0),
        t0 + Duration::from_millis(2),
    );
    monitor.flush_pushed();
    assert!(!filtered.is_overloaded(), "mean 1/3 is below 0.5");

    publish_poll_at(
        &monitor,
        &filtered,
        t0 + Duration::from_millis(10),
        ph_list(&[0, 1], t0 + Duration::from_millis(12)),
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(filtered.url()).expect("still Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
    assert!(
        !filtered.is_overloaded(),
        "remap-excluded rank 0 must not contribute to overload rejudgment"
    );

    let fast_path = mk_worker("grpc://ph-remap-fast.invalid:50051", 0.3);
    let mut fast_push0 = remap_push(1.0);
    fast_push0.max_running_requests = 8;
    let mut fast_push1 = remap_push(0.0);
    fast_push1.max_running_requests = 8;
    monitor.apply_pushed_load(&fast_path, 0, &fast_push0, t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&fast_path, 1, &fast_push1, t0 + Duration::from_millis(22));
    monitor.flush_pushed();
    assert!(fast_path.is_overloaded(), "mean 0.5 is above 0.3");

    publish_poll_at(
        &monitor,
        &fast_path,
        t0 + Duration::from_millis(10),
        ph_list(&[2], t0 + Duration::from_millis(10)),
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(fast_path.url()).expect("still Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
    assert!(
        !fast_path.is_overloaded(),
        "for_verdict fast path must also honor report verdict_excluded flags"
    );
}

#[tokio::test]
async fn remap_excluded_polled_rank_does_not_double_count_idle_push_on_overload_writer() {
    struct TwoClearWriter {
        registry: Arc<WorkerRegistry>,
        calls: Mutex<Vec<(String, bool)>>,
        first_clear: Mutex<FxHashMap<String, bool>>,
    }
    impl OverloadWriter for TwoClearWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
            self.calls.lock().push((w.url().to_string(), ov));
            let mut cleared = self.first_clear.lock();
            if ov == w.is_overloaded() {
                cleared.insert(w.url().to_string(), false);
                return false;
            }
            if !ov && !cleared.get(w.url()).copied().unwrap_or(false) {
                cleared.insert(w.url().to_string(), true);
                return false;
            }
            cleared.insert(w.url().to_string(), false);
            self.registry.set_worker_overloaded(w, ov)
        }
    }
    impl LoadConsumer for TwoClearWriter {
        fn needs_loads(&self) -> bool {
            false
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(TwoClearWriter {
        registry: Arc::clone(&registry),
        calls: Mutex::new(Vec::new()),
        first_clear: Mutex::new(FxHashMap::default()),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank_push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let rank0_poll = |waiting: i32, at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_waiting_reqs: waiting,
            max_total_num_tokens: 16_384,
            max_running_requests: 0,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };
    let publish_v = |w: &Arc<dyn Worker>, asked: Instant, load: WorkerLoadResponse| {
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(w),
            vec![PollAnswer::new(
                asked,
                0,
                Some((1, 1)),
                vec![(Arc::clone(w), Some(load))],
            )],
        ));
    };

    let w1 = mk_worker("grpc://ph-remap-double-clear.invalid:50051");
    monitor.apply_pushed_load(&w1, 1, &rank_push(5), t0 + Duration::from_millis(10));
    assert!(w1.is_overloaded(), "hot rank 1 push sets overload veto");
    monitor.apply_pushed_load(&w1, 1, &rank_push(0), t0 + Duration::from_millis(20));
    assert!(
        w1.is_overloaded(),
        "first idle push is absorbed by two-clear hysteresis"
    );
    assert_eq!(writer.calls.lock().len(), 2);

    publish_v(&w1, t0, rank0_poll(5, t0 + Duration::from_millis(2)));
    let snap = monitor.load_snapshot();
    let report = snap.report(w1.url()).expect("published Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("polled rank 0")
            .verdict_excluded,
        "polled rank 0 must be remap-excluded"
    );
    assert_eq!(
        writer.calls.lock().len(),
        2,
        "poll whose only polled rank is filtered out must not write a duplicate clear"
    );
    assert!(
        w1.is_overloaded(),
        "single idle push must not be counted twice to lift overload veto"
    );

    publish_v(
        &w1,
        t0 + Duration::from_millis(30),
        rank0_poll(0, t0 + Duration::from_millis(32)),
    );
    assert!(
        !w1.is_overloaded(),
        "a newer idle poll whose polled rank survives filtering lifts the veto"
    );

    let w2 = mk_worker("grpc://ph-remap-stale-push.invalid:50051");
    writer.calls.lock().clear();
    monitor.apply_pushed_load(&w2, 1, &rank_push(5), t0 + Duration::from_millis(50));
    monitor.apply_pushed_load(&w2, 1, &rank_push(0), t0 + Duration::from_millis(60));
    assert!(w2.is_overloaded());
    monitor.apply_pushed_load(&w2, 0, &rank_push(5), t0 + Duration::from_millis(55));
    assert_eq!(
        writer.calls.lock().len(),
        2,
        "out-of-order push excluded by remap must not re-vote with surviving rank 1"
    );
    assert!(w2.is_overloaded());
}

#[tokio::test]
async fn placeholder_only_poll_restores_default_overload_veto_when_hot_rank_becomes_current_again()
{
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let worker = {
        let w = BasicWorkerBuilder::new("grpc://ph-remap-restore-veto.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank_push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 8,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    monitor.apply_pushed_load(&worker, 0, &rank_push(5), t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&worker, 1, &rank_push(0), t0 + Duration::from_millis(22));
    monitor.flush_pushed();
    assert!(worker.is_overloaded(), "hot rank 0 sets default veto");

    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(10),
        ph_list(&[2], t0 + Duration::from_millis(12)),
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(worker.url()).expect("still Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
    assert!(
        !worker.is_overloaded(),
        "placeholder poll [2] remap-excludes hot rank 0 and clears default veto"
    );

    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(30),
        ph_list(&[0, 1], t0 + Duration::from_millis(32)),
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(worker.url()).expect("still Live").0;
    assert!(
        report.loads.iter().all(|r| !r.verdict_excluded),
        "placeholder poll [0, 1] restores rank 0 as current"
    );
    assert!(
        worker.is_overloaded(),
        "restoring hot rank 0 to the live report must restore the default overload veto"
    );

    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        worker.model_id(),
        std::slice::from_ref(&worker),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(40),
            0,
            None,
            vec![(Arc::clone(&worker), None)],
        )],
    ));
    assert!(!worker.is_overloaded(), "failed poll clears default veto");
    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(50),
        ph_list(&[0, 1], t0 + Duration::from_millis(52)),
    );
    assert!(
        !worker.is_overloaded(),
        "demoted placeholder replay must still not reinstate a cleared veto"
    );
}

#[tokio::test]
async fn pushed_overload_verdict_honors_remap_superseded_ranks_without_poll_oscillation() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.3),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let remap_push = |usage: f64, max_running_requests: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests,
        ..Default::default()
    };
    let ph_rank2 = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 2,
            is_placeholder: true,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    };

    let worker = mk_worker("grpc://ph-remap-push-poll.invalid:50051");
    monitor.apply_pushed_load(
        &worker,
        0,
        &remap_push(1.0, 0),
        t0 + Duration::from_millis(20),
    );
    assert!(worker.is_overloaded(), "hot rank 0 sets default veto");
    monitor.apply_pushed_load(
        &worker,
        1,
        &remap_push(0.0, 0),
        t0 + Duration::from_millis(21),
    );
    monitor.flush_pushed();
    let after_push1 = worker.is_overloaded();

    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(10),
        ph_rank2(t0 + Duration::from_millis(12)),
    );
    let after_poll = worker.is_overloaded();

    monitor.apply_pushed_load(
        &worker,
        1,
        &remap_push(0.0, 0),
        t0 + Duration::from_millis(22),
    );
    let after_push2 = worker.is_overloaded();

    assert_eq!(
        (after_push1, after_poll, after_push2),
        (false, false, false),
        "push and poll verdicts must both exclude remap-superseded rank 0 without oscillating"
    );

    let known = mk_worker("grpc://ph-remap-push-known-window.invalid:50051");
    monitor.apply_pushed_load(
        &known,
        0,
        &remap_push(1.0, 8),
        t0 + Duration::from_millis(30),
    );
    monitor.apply_pushed_load(
        &known,
        1,
        &remap_push(0.0, 8),
        t0 + Duration::from_millis(31),
    );
    assert!(
        known.is_overloaded(),
        "known running window disables remap exclusion on push verdicts too"
    );
}

#[tokio::test]
async fn older_policy_generation_does_not_affect_current_generation_remap_verdict() {
    struct GenWriter {
        registry: Arc<WorkerRegistry>,
        version: Mutex<(u64, u64)>,
        calls: Mutex<Vec<(bool, u64)>>,
    }
    impl OverloadWriter for GenWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some(*self.version.lock())
        }
        fn write(&self, w: &Arc<dyn Worker>, ov: bool, ver: (u64, u64)) -> bool {
            self.calls.lock().push((ov, ver.1));
            self.registry.set_worker_overloaded(w, ov)
        }
    }
    impl LoadConsumer for GenWriter {
        fn needs_loads(&self) -> bool {
            false
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(GenWriter {
        registry: Arc::clone(&registry),
        version: Mutex::new((1, 1)),
        calls: Mutex::new(Vec::new()),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |width: Option<u32>, window: u32, waiting: u32| common::EngineLoad {
        dp_rank_count: width,
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: window,
        ..Default::default()
    };

    let w1 = mk_worker("grpc://ph-gen-mixed-window.invalid:50051");
    monitor.apply_pushed_load(&w1, 2, &push(Some(1), 0, 0), t0);
    monitor.flush_pushed();
    *writer.version.lock() = (1, 2);
    monitor.apply_pushed_load(&w1, 0, &push(Some(1), 8, 1), t0 + Duration::from_millis(10));
    monitor.apply_pushed_load(&w1, 1, &push(Some(1), 8, 1), t0 + Duration::from_millis(11));
    assert!(
        w1.is_overloaded(),
        "older gen-1 zero-window rank must not cause remap exclusion of gen-2 waiting ranks"
    );

    let w2 = mk_worker("grpc://ph-gen-wide-older.invalid:50051");
    *writer.version.lock() = (1, 1);
    monitor.apply_pushed_load(&w2, 2, &push(Some(4), 0, 0), t0);
    monitor.flush_pushed();
    *writer.version.lock() = (1, 2);
    monitor.apply_pushed_load(&w2, 0, &push(Some(1), 0, 5), t0 + Duration::from_millis(10));
    assert!(w2.is_overloaded());
    monitor.apply_pushed_load(&w2, 1, &push(Some(1), 0, 0), t0 + Duration::from_millis(11));
    assert!(
        !w2.is_overloaded(),
        "older gen-1 width must not prevent gen-2 remap exclusion of superseded rank 0"
    );

    let w3 = mk_worker("grpc://ph-gen-poll-width.invalid:50051");
    *writer.version.lock() = (1, 1);
    monitor.apply_pushed_load(&w3, 2, &push(Some(1), 0, 0), t0);
    monitor.flush_pushed();
    *writer.version.lock() = (1, 2);
    monitor.apply_pushed_load(&w3, 0, &push(None, 0, 5), t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    assert!(w3.is_overloaded());
    let ph_poll = WorkerLoadResponse {
        dp_rank_count: 3,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(t0 + Duration::from_millis(22)),
        loads: [0, 1, 2]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(t0 + Duration::from_millis(22)),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    writer.calls.lock().clear();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w3.model_id(),
        std::slice::from_ref(&w3),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(20),
            0,
            Some((1, 2)),
            vec![(Arc::clone(&w3), Some(ph_poll))],
        )],
    ));
    assert!(
        w3.is_overloaded(),
        "older gen-1 advertised width must not suppress gen-2 poll verdict"
    );
    assert_eq!(
        *writer.calls.lock(),
        [(true, 2)],
        "gen-2 poll verdict must write exactly one overloaded=true call"
    );
}

#[tokio::test]
async fn filtered_out_push_keeps_receipt_without_reinstating_cleared_default_veto() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.8),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |usage: f64, window: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests: window,
        ..Default::default()
    };

    let w1 = mk_worker("grpc://ph-filtered-push-demoted.invalid:50051");
    monitor.apply_pushed_load(&w1, 0, &push(1.0, 0), t0 + Duration::from_millis(20));
    monitor.flush_pushed();
    assert!(w1.is_overloaded(), "hot rank 0 sets default veto");

    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w1.model_id(),
        std::slice::from_ref(&w1),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(30),
            0,
            None,
            vec![(Arc::clone(&w1), None)],
        )],
    ));
    assert!(!w1.is_overloaded(), "failed poll clears default veto");
    assert!(monitor.load_snapshot().report(w1.url()).is_none());

    monitor.apply_pushed_load(&w1, 1, &push(0.0, 0), t0 + Duration::from_millis(10));
    assert!(
        monitor.classic.as_ref().unwrap().has_receipt(w1.url(), 1),
        "filtered-out push must still record its stream receipt"
    );
    assert!(
        !w1.is_overloaded(),
        "filtered-out older push must not reinstate cleared default veto using demoted rank 0"
    );

    monitor.flush_pushed();
    assert!(
        monitor.load_snapshot().report(w1.url()).is_none(),
        "flushing only a remap-excluded push must not revive demoted survivor to Live"
    );
    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(40),
        WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(42)),
            loads: [0, 1]
                .into_iter()
                .map(|dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    is_placeholder: true,
                    sampled_at: Some(t0 + Duration::from_millis(42)),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        },
    );
    assert!(!w1.is_overloaded());
    assert!(monitor.load_snapshot().report(w1.url()).is_none());

    monitor.apply_pushed_load(&w1, 1, &push(1.0, 0), t0 + Duration::from_millis(50));
    assert!(
        w1.is_overloaded(),
        "fresh surviving hot push restores default overload veto"
    );

    let w2 = mk_worker("grpc://ph-filtered-push-live-clear.invalid:50051");
    monitor.apply_pushed_load(&w2, 0, &push(1.0, 8), t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&w2, 1, &push(0.6, 8), t0 + Duration::from_millis(21));
    assert!(w2.is_overloaded(), "mean 0.8 across known window sets veto");
    monitor.apply_pushed_load(&w2, 2, &push(0.0, 0), t0 + Duration::from_millis(10));
    assert!(monitor.classic.as_ref().unwrap().has_receipt(w2.url(), 2));
    assert!(
        !w2.is_overloaded(),
        "filtered-out push that lowers surviving live reading below threshold still clears veto"
    );
}

#[tokio::test]
async fn mixed_placeholder_only_replay_applies_same_remap_selection_as_pushes() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let worker = {
        let w = BasicWorkerBuilder::new("grpc://ph-mixed-remap-osc.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank0_hot = common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: 5,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let rank1_placeholder = common::EngineLoad {
        dp_rank_count: Some(0),
        dp_rank_mask: None,
        waiting_requests: 0,
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_poll = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: [0, 1]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    monitor.apply_pushed_load(&worker, 0, &rank0_hot, t0);
    assert!(worker.is_overloaded(), "hot rank 0 sets default veto");
    monitor.apply_pushed_load(
        &worker,
        1,
        &rank1_placeholder,
        t0 + Duration::from_millis(10),
    );
    monitor.flush_pushed();
    let after_push1 = worker.is_overloaded();

    publish_poll_at(
        &monitor,
        &worker,
        t0 + Duration::from_millis(20),
        ph_poll(t0 + Duration::from_millis(22)),
    );
    let after_poll = worker.is_overloaded();
    let snap = monitor.load_snapshot();
    let report = snap.report(worker.url()).expect("still Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded,
        "mixed placeholder-only replay must remap-exclude superseded rank 0"
    );

    monitor.apply_pushed_load(
        &worker,
        1,
        &rank1_placeholder,
        t0 + Duration::from_millis(30),
    );
    let after_push2 = worker.is_overloaded();

    assert_eq!(
        (after_push1, after_poll, after_push2),
        (false, false, false),
        "mixed placeholder-only replay and repeated placeholder push must not oscillate default veto"
    );

    let reverse = {
        let w = BasicWorkerBuilder::new("grpc://ph-mixed-remap-reverse.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg reverse");
        w
    };
    monitor.apply_pushed_load(&reverse, 1, &rank1_placeholder, t0);
    monitor.apply_pushed_load(&reverse, 0, &rank0_hot, t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    assert!(reverse.is_overloaded());
    publish_poll_at(
        &monitor,
        &reverse,
        t0 + Duration::from_millis(20),
        ph_poll(t0 + Duration::from_millis(22)),
    );
    assert!(
        reverse.is_overloaded(),
        "placeholder-only poll must not let older placeholder rank supersede newer real rank 0"
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(reverse.url()).expect("reverse Live").0;
    assert!(
        !report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 1)
            .expect("rank 1")
            .verdict_excluded
    );
    publish_poll_at(
        &monitor,
        &reverse,
        t0 + Duration::from_millis(30),
        ph_poll(t0 + Duration::from_millis(32)),
    );
    assert!(reverse.is_overloaded());
    monitor.apply_pushed_load(&reverse, 0, &rank0_hot, t0 + Duration::from_millis(40));
    publish_poll_at(
        &monitor,
        &reverse,
        t0 + Duration::from_millis(50),
        ph_poll(t0 + Duration::from_millis(52)),
    );
    assert!(reverse.is_overloaded());

    let lone = {
        let w = BasicWorkerBuilder::new("grpc://ph-mixed-remap-lone.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg lone");
        w
    };
    monitor.apply_pushed_load(&lone, 0, &rank0_hot, t0);
    monitor.flush_pushed();
    assert!(lone.is_overloaded());
    publish_poll_at(
        &monitor,
        &lone,
        t0 + Duration::from_millis(20),
        ph_poll(t0 + Duration::from_millis(22)),
    );
    assert!(
        lone.is_overloaded(),
        "poll-only placeholder rank 1 must not supersede lone pushed rank 0"
    );
    let snap = monitor.load_snapshot();
    let report = snap.report(lone.url()).expect("lone Live").0;
    assert!(
        !report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
}

#[tokio::test]
async fn poll_verdict_canonicalizes_rank_order_for_kv_pressure_sum() {
    let raw_avg = |vals: [f64; 3]| {
        WorkerLoadResponse {
            loads: vals
                .into_iter()
                .map(|usage| SchedulerLoadSnapshot {
                    token_usage: usage,
                    active_token_usage: Some(usage),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
        .effective_kv_pressure()
    };
    assert!(raw_avg([0.9, 0.8, 0.7]) >= 0.8);
    assert!(raw_avg([0.7, 0.8, 0.9]) < 0.8);

    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.8),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |usage: f64| common::EngineLoad {
        dp_rank_count: Some(3),
        dp_rank_mask: Some(0b111),
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 64,
        ..Default::default()
    };

    let w1 = mk_worker("grpc://ph-rank-order-replay.invalid:50051");
    for (rank, usage) in [(0, 0.9), (1, 0.8), (2, 0.7)] {
        monitor.apply_pushed_load(&w1, rank, &push(usage), t0);
    }
    monitor.flush_pushed();
    assert!(w1.is_overloaded(), "ascending [0.9, 0.8, 0.7] sets veto");

    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(10),
        WorkerLoadResponse {
            dp_rank_count: 3,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(12)),
            loads: [2, 1, 0]
                .into_iter()
                .map(|dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    is_placeholder: true,
                    sampled_at: Some(t0 + Duration::from_millis(12)),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        },
    );
    assert!(
        w1.is_overloaded(),
        "placeholder replay in reversed rank order [2, 1, 0] must not flip default veto"
    );

    let w2 = mk_worker("grpc://ph-rank-order-plain.invalid:50051");
    publish_poll_at(
        &monitor,
        &w2,
        t0 + Duration::from_millis(20),
        WorkerLoadResponse {
            dp_rank_count: 3,
            source: LoadReportSource::Poll,
            sampled_at: Some(t0 + Duration::from_millis(22)),
            loads: [(2, 0.7), (1, 0.8), (0, 0.9)]
                .into_iter()
                .map(|(dp_rank, usage)| SchedulerLoadSnapshot {
                    dp_rank,
                    token_usage: usage,
                    active_token_usage: Some(usage),
                    max_total_num_tokens: 16_384,
                    max_running_requests: 64,
                    sampled_at: Some(t0 + Duration::from_millis(22)),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        },
    );
    assert!(
        w2.is_overloaded(),
        "plain poll in reversed rank order [2, 1, 0] must compute same verdict as [0, 1, 2]"
    );
}

#[tokio::test]
async fn filtered_out_push_sets_default_veto_on_live_worker_and_fresh_survivors() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.8),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |usage: f64, window: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: usage,
        active_token_usage: Some(usage),
        max_total_num_tokens: Some(16_384),
        max_running_requests: window,
        ..Default::default()
    };

    let w1 = mk_worker("grpc://ph-filtered-live-codex.invalid:50051");
    monitor.apply_pushed_load(&w1, 0, &push(0.0, 8), t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&w1, 1, &push(1.0, 8), t0 + Duration::from_millis(21));
    monitor.flush_pushed();
    assert!(!w1.is_overloaded());
    monitor.apply_pushed_load(&w1, 2, &push(0.0, 0), t0 + Duration::from_millis(10));
    assert!(monitor.classic.as_ref().unwrap().has_receipt(w1.url(), 2));
    assert!(
        w1.is_overloaded(),
        "filtered-out push on live worker must set default veto matching surviving hot rank 1"
    );
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    let report = snap.report(w1.url()).expect("stays Live").0;
    let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
    assert_eq!(current, [1]);

    let w2 = mk_worker("grpc://ph-filtered-live-claude.invalid:50051");
    monitor.apply_pushed_load(&w2, 1, &push(0.5, 8), t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&w2, 0, &push(1.0, 8), t0 + Duration::from_millis(21));
    monitor.flush_pushed();
    assert!(!w2.is_overloaded());
    monitor.apply_pushed_load(&w2, 2, &push(0.0, 0), t0 + Duration::from_millis(10));
    assert!(
        w2.is_overloaded(),
        "filtered-out push on live worker must set default veto matching surviving hot rank 0"
    );

    let w3 = mk_worker("grpc://ph-filtered-fresh-after-fail.invalid:50051");
    monitor.apply_pushed_load(&w3, 0, &push(0.0, 8), t0);
    monitor.flush_pushed();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w3.model_id(),
        std::slice::from_ref(&w3),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(5),
            0,
            None,
            vec![(Arc::clone(&w3), None)],
        )],
    ));
    assert!(monitor.load_snapshot().report(w3.url()).is_none());
    monitor.apply_pushed_load(&w3, 1, &push(0.5, 8), t0 + Duration::from_millis(20));
    monitor.apply_pushed_load(&w3, 0, &push(1.0, 8), t0 + Duration::from_millis(21));
    assert!(!w3.is_overloaded());
    monitor.apply_pushed_load(&w3, 2, &push(0.0, 0), t0 + Duration::from_millis(10));
    assert!(
        w3.is_overloaded(),
        "filtered-out push with fresh unpublished surviving rank 0 must set default veto"
    );
    monitor.flush_pushed();
    assert!(monitor.load_snapshot().report(w3.url()).is_some());
}

#[tokio::test]
async fn remap_excluded_push_keeps_first_effective_update_across_flush_and_polls() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    for (flush_first, poll_both_first) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let url = format!("grpc://ph-excl-unpub-{flush_first}-{poll_both_first}.invalid:50051");
        let w = mk_worker(&url);
        monitor.apply_pushed_load(&w, 0, &push(0), t0 + Duration::from_millis(20));
        monitor.flush_pushed();
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(30),
                0,
                None,
                vec![(Arc::clone(&w), None)],
            )],
        ));
        assert!(monitor.load_snapshot().report(w.url()).is_none());
        monitor.apply_pushed_load(&w, 1, &push(5), t0 + Duration::from_millis(10));
        assert!(!w.is_overloaded());
        if flush_first {
            monitor.flush_pushed();
            assert!(monitor.load_snapshot().report(w.url()).is_none());
            assert!(!w.is_overloaded());
        }
        if poll_both_first {
            publish_poll_at(
                &monitor,
                &w,
                t0 + Duration::from_millis(35),
                ph_list(&[0, 1], t0 + Duration::from_millis(36)),
            );
            assert!(monitor.load_snapshot().report(w.url()).is_none());
            assert!(!w.is_overloaded());
        }
        publish_poll_at(
            &monitor,
            &w,
            t0 + Duration::from_millis(40),
            ph_list(&[1], t0 + Duration::from_millis(42)),
        );
        assert!(
            monitor.load_snapshot().report(w.url()).is_some(),
            "remap-excluded post-failure push must promote on first effective update (flush={flush_first}, both={poll_both_first})"
        );
        assert!(
            w.is_overloaded(),
            "remap-excluded post-failure hot push must set veto on first effective update (flush={flush_first}, both={poll_both_first})"
        );
    }

    let pre_fail = mk_worker("grpc://ph-excl-pre-fail.invalid:50051");
    monitor.apply_pushed_load(&pre_fail, 0, &push(0), t0 + Duration::from_millis(20));
    monitor.flush_pushed();
    monitor.apply_pushed_load(&pre_fail, 1, &push(5), t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        pre_fail.model_id(),
        std::slice::from_ref(&pre_fail),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(30),
            0,
            None,
            vec![(Arc::clone(&pre_fail), None)],
        )],
    ));
    publish_poll_at(
        &monitor,
        &pre_fail,
        t0 + Duration::from_millis(40),
        ph_list(&[1], t0 + Duration::from_millis(42)),
    );
    assert!(
        monitor.load_snapshot().report(pre_fail.url()).is_none(),
        "pre-failure remap-excluded push must not revive demoted worker after failed poll"
    );
    assert!(!pre_fail.is_overloaded());
}

#[tokio::test]
async fn poll_only_placeholder_does_not_oscillate_default_veto_across_poll_and_push() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let w = {
        let w = BasicWorkerBuilder::new("grpc://ph-poll-only-osc.invalid:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let rank0 = common::EngineLoad {
        dp_rank_count: Some(2),
        dp_rank_mask: None,
        waiting_requests: 5,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let rank1_ph = common::EngineLoad {
        dp_rank_count: Some(0),
        dp_rank_mask: None,
        waiting_requests: 0,
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_012 = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 3,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: [0, 1, 2]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    monitor.apply_pushed_load(&w, 0, &rank0, t0);
    monitor.apply_pushed_load(&w, 1, &rank1_ph, t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    let after_push1 = w.is_overloaded();

    publish_poll_at(
        &monitor,
        &w,
        t0 + Duration::from_millis(20),
        ph_012(t0 + Duration::from_millis(22)),
    );
    let after_poll1 = w.is_overloaded();
    let snap = monitor.load_snapshot();
    let report = snap.report(w.url()).expect("Live").0;
    assert!(
        !report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 2)
            .expect("rank 2")
            .verdict_excluded
    );

    monitor.apply_pushed_load(&w, 1, &rank1_ph, t0 + Duration::from_millis(30));
    let after_push2 = w.is_overloaded();

    publish_poll_at(
        &monitor,
        &w,
        t0 + Duration::from_millis(40),
        ph_012(t0 + Duration::from_millis(42)),
    );
    let after_poll2 = w.is_overloaded();

    assert_eq!(
        (after_push1, after_poll1, after_push2, after_poll2),
        (true, true, true, true),
        "poll-only placeholder rank 2 must not oscillate default veto against repeated rank 1 pushes"
    );
}

#[tokio::test]
async fn tied_newest_remap_candidates_still_exclude_strictly_older_rank() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let hot_width1 = common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: 5,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let w1 = mk_worker("grpc://ph-tie-placeholder.invalid:50051");
    monitor.apply_pushed_load(&w1, 0, &hot_width1, t0);
    monitor.flush_pushed();
    assert!(w1.is_overloaded());
    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(20),
        ph_list(&[0, 1], t0 + Duration::from_millis(22)),
    );
    let after_01 = w1.is_overloaded();
    publish_poll_at(
        &monitor,
        &w1,
        t0 + Duration::from_millis(30),
        ph_list(&[0, 1, 2], t0 + Duration::from_millis(32)),
    );
    let after_012 = w1.is_overloaded();
    assert_eq!(
        (after_01, after_012),
        (true, true),
        "placeholder polls [0, 1] and [0, 1, 2] must stay consistent with flushed rank 0"
    );

    let w2 = mk_worker("grpc://ph-tie-real-polls.invalid:50051");
    let idle_no_width = common::EngineLoad {
        dp_rank_count: None,
        dp_rank_mask: None,
        waiting_requests: 0,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&w2, 1, &idle_no_width, t0);
    monitor.apply_pushed_load(&w2, 2, &idle_no_width, t0);
    monitor.flush_pushed();
    let real_12 = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(t0 + Duration::from_millis(22)),
        loads: [1, 2]
            .into_iter()
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: false,
                num_waiting_reqs: 0,
                max_total_num_tokens: 16_384,
                max_running_requests: 0,
                sampled_at: Some(t0 + Duration::from_millis(22)),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    publish_poll_at(&monitor, &w2, t0 + Duration::from_millis(20), real_12);
    assert!(!w2.is_overloaded());
    monitor.apply_pushed_load(&w2, 0, &hot_width1, t0 + Duration::from_millis(10));
    assert!(
        !w2.is_overloaded(),
        "strictly older rank 0 must be remap-excluded even when tied newest polled ranks 1 and 2 share (asked, 0)"
    );
    monitor.flush_pushed();
    let snap = monitor.load_snapshot();
    let report = snap.report(w2.url()).expect("Live").0;
    assert!(
        report
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0")
            .verdict_excluded
    );
}

#[tokio::test]
async fn older_policy_generation_does_not_suppress_versioned_writer_second_clear() {
    struct TwoClearGenWriter {
        registry: Arc<WorkerRegistry>,
        version: Mutex<(u64, u64)>,
        first_clear: Mutex<bool>,
        calls: Mutex<Vec<(bool, u64)>>,
    }
    impl OverloadWriter for TwoClearGenWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some(*self.version.lock())
        }
        fn write(&self, w: &Arc<dyn Worker>, overloaded: bool, version: (u64, u64)) -> bool {
            self.calls.lock().push((overloaded, version.1));
            if overloaded {
                *self.first_clear.lock() = false;
                return self.registry.set_worker_overloaded(w, true);
            }
            let mut seen = self.first_clear.lock();
            if !*seen {
                *seen = true;
                return false;
            }
            *seen = false;
            self.registry.set_worker_overloaded(w, false)
        }
    }
    impl LoadConsumer for TwoClearGenWriter {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let t0 = Instant::now();
    let push = |width: Option<u32>, waiting: u32| common::EngineLoad {
        dp_rank_count: width,
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    for flush_first in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(TwoClearGenWriter {
            registry: Arc::clone(&registry),
            version: Mutex::new((1, 1)),
            first_clear: Mutex::new(false),
            calls: Mutex::new(Vec::new()),
        });
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::clone(&writer),
            5,
            false,
            false,
        ));
        let w = BasicWorkerBuilder::new(format!(
            "grpc://ph-gen-second-clear-{flush_first}.invalid:50051"
        ))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("llama-3"))
        .overload_defaults(OverloadThresholds {
            waiting_requests: Some(2),
            token_usage: None,
        })
        .health_config(no_health_check())
        .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");

        monitor.apply_pushed_load(&w, 2, &push(Some(1), 0), t0);
        monitor.flush_pushed();
        *writer.version.lock() = (1, 2);
        monitor.apply_pushed_load(&w, 0, &push(None, 5), t0 + Duration::from_millis(10));
        monitor.flush_pushed();
        assert!(w.is_overloaded());

        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(15),
                0,
                Some((1, 2)),
                vec![(Arc::clone(&w), None)],
            )],
        ));
        assert!(monitor.load_snapshot().report(w.url()).is_none());

        monitor.apply_pushed_load(&w, 0, &push(None, 0), t0 + Duration::from_millis(18));
        assert!(w.is_overloaded(), "first clear leaves hysteresis armed");
        if flush_first {
            monitor.flush_pushed();
        }
        writer.calls.lock().clear();
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(20),
                0,
                Some((1, 2)),
                vec![(
                    Arc::clone(&w),
                    Some(ph_list(&[0, 1, 2], t0 + Duration::from_millis(22)))
                )],
            )],
        ));
        assert_eq!(
            *writer.calls.lock(),
            [(false, 2)],
            "older gen-1 width must not suppress gen-2 writer second clear (flush={flush_first})"
        );
        assert!(!w.is_overloaded());
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(TwoClearGenWriter {
        registry: Arc::clone(&registry),
        version: Mutex::new((1, 1)),
        first_clear: Mutex::new(false),
        calls: Mutex::new(Vec::new()),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let w = BasicWorkerBuilder::new("grpc://ph-gen-second-clear-older-unpub.invalid:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("llama-3"))
        .overload_defaults(OverloadThresholds {
            waiting_requests: Some(2),
            token_usage: None,
        })
        .health_config(no_health_check())
        .build();
    w.set_status(WorkerStatus::Ready);
    let w: Arc<dyn Worker> = Arc::new(w);
    registry.register(Arc::clone(&w)).expect("reg worker");

    monitor.apply_pushed_load(&w, 2, &push(Some(1), 0), t0);
    monitor.flush_pushed();
    *writer.version.lock() = (1, 2);
    monitor.apply_pushed_load(&w, 0, &push(None, 5), t0 + Duration::from_millis(10));
    monitor.apply_pushed_load(&w, 1, &push(None, 0), t0 + Duration::from_millis(15));
    monitor.flush_pushed();
    assert!(w.is_overloaded());

    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(16),
            0,
            Some((1, 2)),
            vec![(Arc::clone(&w), None)],
        )],
    ));
    monitor.apply_pushed_load(&w, 0, &push(None, 0), t0 + Duration::from_millis(12));
    assert!(w.is_overloaded());
    writer.calls.lock().clear();
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(20),
            0,
            Some((1, 2)),
            vec![(
                Arc::clone(&w),
                Some(ph_list(&[0, 1, 2, 3], t0 + Duration::from_millis(22)))
            )],
        )],
    ));
    assert_eq!(
        *writer.calls.lock(),
        [(false, 2)],
        "version-eligible survivor rank 0 must supply gen-2 writer second clear even when unversioned remap excludes it"
    );
    assert!(!w.is_overloaded());

    writer.calls.lock().clear();
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(25),
            0,
            Some((1, 2)),
            vec![(
                Arc::clone(&w),
                Some(ph_list(&[0, 1, 2, 3], t0 + Duration::from_millis(27)))
            )],
        )],
    ));
    assert!(
        writer.calls.lock().is_empty(),
        "repeated demoted placeholder poll after consuming unpublished clear must not write again"
    );
    let before_snap = monitor.load_snapshot();
    let demoted_sample = before_snap
        .sample_for(&w)
        .expect("demoted sample must remain retained");
    assert!(
        !demoted_sample.starting,
        "retained sample must not be a starting placeholder"
    );
    assert!(
        demoted_sample
            .load
            .loads
            .iter()
            .find(|r| r.dp_rank == 0)
            .expect("rank 0 retained")
            .verdict_excluded,
        "rank 0 must still be excluded before its first effective snapshot poll"
    );
    assert!(
        before_snap.scored_for(w.as_ref()).is_none(),
        "excluded rank 0 must remain AdmissionOnly before its first effective snapshot poll"
    );

    writer.calls.lock().clear();
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(30),
            0,
            Some((1, 2)),
            vec![(
                Arc::clone(&w),
                Some(ph_list(&[0], t0 + Duration::from_millis(32)))
            )],
        )],
    ));
    assert!(
        monitor.load_snapshot().report(w.url()).is_some(),
        "versioned writer consumption must not consume rank 0's first effective routing snapshot publication"
    );
    assert!(writer.calls.lock().is_empty());
}

#[tokio::test]
async fn flushed_remap_excluded_rank_does_not_revive_on_empty_versioned_poll() {
    struct VersionedWriter {
        registry: Arc<WorkerRegistry>,
        calls: Mutex<Vec<bool>>,
    }
    impl OverloadWriter for VersionedWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn write(&self, w: &Arc<dyn Worker>, overloaded: bool, _: (u64, u64)) -> bool {
            self.calls.lock().push(overloaded);
            self.registry.set_worker_overloaded(w, overloaded)
        }
    }
    impl LoadConsumer for VersionedWriter {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(VersionedWriter {
        registry: Arc::clone(&registry),
        calls: Mutex::new(Vec::new()),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let empty_reply = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: Vec::new(),
        ..Default::default()
    };
    let t0 = Instant::now();

    let w = mk_worker("grpc://ph-empty-versioned-flushed.invalid:50051");
    monitor.apply_pushed_load(&w, 0, &push(5), t0);
    monitor.apply_pushed_load(&w, 1, &push(0), t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    assert!(!w.is_overloaded());

    writer.calls.lock().clear();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(20),
            0,
            Some((1, 1)),
            vec![(
                Arc::clone(&w),
                Some(empty_reply(t0 + Duration::from_millis(22)))
            )],
        )],
    ));
    let snap = monitor.load_snapshot();
    assert!(
        matches!(snap.update_for(&w), Some(LoadUpdate::Withdrawn(_))),
        "flushed remap-excluded rank 0 must not revive on empty versioned poll"
    );
    assert!(snap.report(w.url()).is_none());
    assert!(!w.is_overloaded());

    // A later placeholder poll over the withdrawn entry must not revive rank 0.
    let ph0 = WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(t0 + Duration::from_millis(32)),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            sampled_at: Some(t0 + Duration::from_millis(32)),
            ..Default::default()
        }],
        ..Default::default()
    };
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(30),
            0,
            Some((1, 1)),
            vec![(Arc::clone(&w), Some(ph0))],
        )],
    ));
    assert!(matches!(
        monitor.load_snapshot().update_for(&w),
        Some(LoadUpdate::Withdrawn(_))
    ));
    assert!(writer.calls.lock().is_empty());

    // Control: genuinely queued (unflushed) pushes are still preserved on an empty versioned poll.
    let queued = mk_worker("grpc://ph-empty-versioned-queued.invalid:50051");
    monitor.apply_pushed_load(&queued, 0, &push(5), t0);
    monitor.apply_pushed_load(&queued, 1, &push(0), t0 + Duration::from_millis(10));
    assert!(monitor.publish_polled(
        run,
        queued.model_id(),
        std::slice::from_ref(&queued),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(20),
            0,
            Some((1, 1)),
            vec![(
                Arc::clone(&queued),
                Some(empty_reply(t0 + Duration::from_millis(22)))
            )],
        )],
    ));
    assert!(
        monitor.load_snapshot().report(queued.url()).is_some(),
        "genuinely queued pushes must still publish on an empty versioned poll"
    );
}

#[tokio::test]
async fn exact_placeholder_replays_of_remap_excluded_flush_deduplicate() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let w = mk_worker("grpc://ph-replay-dedup-remap.invalid:50051");
    monitor.apply_pushed_load(&w, 0, &push(5), t0);
    monitor.apply_pushed_load(&w, 1, &push(0), t0 + Duration::from_millis(10));
    monitor.flush_pushed();

    let snap0 = monitor.load_snapshot();
    let pub0 = snap0.sample_for(&w).expect("flushed sample").publication;
    let cursor0 = snap0.cursor();
    let rows0 = monitor.poll_counts.totals().rows;

    for step in 1..=3 {
        let ask = t0 + Duration::from_millis(10 + step * 10);
        publish_poll_at(
            &monitor,
            &w,
            ask,
            ph_list(&[0, 1], ask + Duration::from_millis(2)),
        );
        let snap = monitor.load_snapshot();
        assert_eq!(
            snap.sample_for(&w).expect("sample").publication,
            pub0,
            "exact [0, 1] placeholder replay #{step} must not advance publication"
        );
        assert_eq!(
            snap.cursor(),
            cursor0,
            "exact [0, 1] placeholder replay #{step} must not advance snapshot cursor"
        );
        assert_eq!(
            monitor.poll_counts.totals().rows,
            rows0,
            "exact [0, 1] placeholder replay #{step} must not increment published rows"
        );
    }

    // Demoted remap-excluded flush also deduplicates repeated [0, 1] polls while [1] still promotes.
    let dem = mk_worker("grpc://ph-replay-dedup-demoted.invalid:50051");
    monitor.apply_pushed_load(&dem, 0, &push(0), t0 + Duration::from_millis(20));
    monitor.flush_pushed();
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(
        run,
        dem.model_id(),
        std::slice::from_ref(&dem),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(30),
            0,
            None,
            vec![(Arc::clone(&dem), None)],
        )],
    ));
    monitor.apply_pushed_load(&dem, 1, &push(5), t0 + Duration::from_millis(10));
    monitor.flush_pushed();
    let dem_snap0 = monitor.load_snapshot();
    assert!(dem_snap0.report(dem.url()).is_none());
    let dem_pub0 = dem_snap0.sample_for(&dem).expect("demoted").publication;
    let dem_cursor0 = dem_snap0.cursor();
    let dem_rows0 = monitor.poll_counts.totals().rows;

    for step in 1..=2 {
        let ask = t0 + Duration::from_millis(35 + step * 10);
        publish_poll_at(
            &monitor,
            &dem,
            ask,
            ph_list(&[0, 1], ask + Duration::from_millis(2)),
        );
        let snap = monitor.load_snapshot();
        assert_eq!(
            snap.sample_for(&dem).expect("demoted").publication,
            dem_pub0
        );
        assert_eq!(snap.cursor(), dem_cursor0);
        assert_eq!(monitor.poll_counts.totals().rows, dem_rows0);
    }
    publish_poll_at(
        &monitor,
        &dem,
        t0 + Duration::from_millis(70),
        ph_list(&[1], t0 + Duration::from_millis(72)),
    );
    assert!(monitor.load_snapshot().report(dem.url()).is_some());
    assert!(dem.is_overloaded());
}

#[tokio::test]
async fn registry_rebuild_invalidates_pre_rebuild_deferred_remap_markers() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let mk_worker = |url: &str| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(2),
                token_usage: None,
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };
    let push = |waiting: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    // 1. Flushed pre-rebuild deferred rank 0 must not revive Live scoring or default veto.
    let w = mk_worker("grpc://ph-rebuild-deferred.invalid:50051");
    monitor.apply_pushed_load(&w, 0, &push(5), t0);
    monitor.apply_pushed_load(&w, 1, &push(0), t0 + Duration::from_millis(10));

    // 2. Genuinely queued surviving update must publish Live across rebuild.
    let queued_live = mk_worker("grpc://ph-rebuild-queued-live.invalid:50051");
    monitor.apply_pushed_load(&queued_live, 0, &push(5), t0);
    monitor.apply_pushed_load(&queued_live, 1, &push(0), t0 + Duration::from_millis(10));

    // 3. Genuinely queued remap-excluded push keeps deferred first use while pre-rebuild rank 0 clears.
    let queued_excl = mk_worker("grpc://ph-rebuild-queued-excl.invalid:50051");
    monitor.apply_pushed_load(&queued_excl, 0, &push(5), t0);
    monitor.apply_pushed_load(&queued_excl, 1, &push(0), t0 + Duration::from_millis(10));
    let queued_excl_pre = mk_worker("grpc://ph-rebuild-queued-excl-pre.invalid:50051");
    monitor.apply_pushed_load(&queued_excl_pre, 0, &push(5), t0);
    monitor.apply_pushed_load(
        &queued_excl_pre,
        1,
        &push(0),
        t0 + Duration::from_millis(10),
    );

    monitor.flush_pushed();
    assert!(monitor.load_snapshot().report(w.url()).is_some());
    assert!(!w.is_overloaded());

    monitor.apply_pushed_load(&queued_live, 2, &push(5), t0 + Duration::from_millis(15));
    monitor.apply_pushed_load(&queued_excl, 2, &push(5), t0 + Duration::from_millis(5));
    monitor.apply_pushed_load(&queued_excl_pre, 2, &push(5), t0 + Duration::from_millis(5));

    monitor.reconcile_from_registry();

    assert!(monitor.load_snapshot().report(w.url()).is_none());
    assert!(!w.is_overloaded());
    assert!(
        monitor.load_snapshot().report(queued_live.url()).is_some(),
        "genuinely queued surviving push must stay Live across reconcile_from_registry"
    );
    assert!(monitor.load_snapshot().report(queued_excl.url()).is_none());
    assert!(!queued_excl.is_overloaded());
    assert!(monitor
        .load_snapshot()
        .report(queued_excl_pre.url())
        .is_none());
    assert!(!queued_excl_pre.is_overloaded());

    publish_poll_at(
        &monitor,
        &w,
        t0 + Duration::from_millis(20),
        ph_list(&[0], t0 + Duration::from_millis(22)),
    );
    assert!(
        monitor.load_snapshot().report(w.url()).is_none(),
        "placeholder [0] after reconcile_from_registry must not revive pre-rebuild deferred rank 0"
    );
    assert!(
        !w.is_overloaded(),
        "placeholder [0] after reconcile_from_registry must not reinstate default veto from rank 0"
    );

    publish_poll_at(
        &monitor,
        &queued_excl_pre,
        t0 + Duration::from_millis(20),
        ph_list(&[0], t0 + Duration::from_millis(22)),
    );
    assert!(
        monitor
            .load_snapshot()
            .report(queued_excl_pre.url())
            .is_none(),
        "pre-rebuild rank 0 on worker with queued sibling must not revive"
    );
    assert!(!queued_excl_pre.is_overloaded());

    publish_poll_at(
        &monitor,
        &queued_excl,
        t0 + Duration::from_millis(20),
        ph_list(&[0, 1, 2], t0 + Duration::from_millis(22)),
    );
    assert!(monitor.load_snapshot().report(queued_excl.url()).is_none());
    assert!(!queued_excl.is_overloaded());

    publish_poll_at(
        &monitor,
        &queued_excl,
        t0 + Duration::from_millis(30),
        ph_list(&[2], t0 + Duration::from_millis(32)),
    );
    assert!(
        monitor.load_snapshot().report(queued_excl.url()).is_some(),
        "genuinely queued rank 2 must keep its first effective update after rebuild"
    );
    assert!(queued_excl.is_overloaded());
}

#[tokio::test]
async fn wider_older_generation_does_not_make_writer_second_clear_depend_on_flush_order() {
    struct TwoClearGenWriter {
        registry: Arc<WorkerRegistry>,
        version: Mutex<(u64, u64)>,
        first_clear: Mutex<bool>,
        calls: Mutex<Vec<(bool, u64)>>,
    }
    impl OverloadWriter for TwoClearGenWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some(*self.version.lock())
        }
        fn write(&self, w: &Arc<dyn Worker>, overloaded: bool, version: (u64, u64)) -> bool {
            self.calls.lock().push((overloaded, version.1));
            if overloaded {
                *self.first_clear.lock() = false;
                return self.registry.set_worker_overloaded(w, true);
            }
            let mut seen = self.first_clear.lock();
            if !*seen {
                *seen = true;
                return false;
            }
            *seen = false;
            self.registry.set_worker_overloaded(w, false)
        }
    }
    impl LoadConsumer for TwoClearGenWriter {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let t0 = Instant::now();
    let push = |width: Option<u32>, waiting: u32| common::EngineLoad {
        dp_rank_count: width,
        dp_rank_mask: None,
        waiting_requests: waiting,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let ph_list = |ranks: &[i32], at: Instant| WorkerLoadResponse {
        dp_rank_count: ranks.len() as i32,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: ranks
            .iter()
            .map(|&dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                is_placeholder: true,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    for flush_first in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(TwoClearGenWriter {
            registry: Arc::clone(&registry),
            version: Mutex::new((1, 1)),
            first_clear: Mutex::new(false),
            calls: Mutex::new(Vec::new()),
        });
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::clone(&writer),
            5,
            false,
            false,
        ));
        let w = BasicWorkerBuilder::new(format!(
            "grpc://ph-wider-old-gen-{flush_first}.invalid:50051"
        ))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("llama-3"))
        .overload_defaults(OverloadThresholds {
            waiting_requests: Some(2),
            token_usage: None,
        })
        .health_config(no_health_check())
        .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");

        monitor.apply_pushed_load(&w, 2, &push(Some(3), 0), t0);
        monitor.flush_pushed();
        *writer.version.lock() = (1, 2);

        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(5),
                0,
                Some((1, 2)),
                vec![(Arc::clone(&w), None)],
            )],
        ));
        assert!(monitor.load_snapshot().report(w.url()).is_none());

        monitor.apply_pushed_load(&w, 0, &push(Some(1), 5), t0 + Duration::from_millis(10));
        assert!(w.is_overloaded());
        monitor.apply_pushed_load(&w, 1, &push(Some(0), 0), t0 + Duration::from_millis(15));
        assert!(w.is_overloaded(), "first clear leaves hysteresis armed");
        if flush_first {
            monitor.flush_pushed();
        }

        writer.calls.lock().clear();
        assert!(monitor.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t0 + Duration::from_millis(20),
                0,
                Some((1, 2)),
                vec![(
                    Arc::clone(&w),
                    Some(ph_list(&[0, 1, 2], t0 + Duration::from_millis(22)))
                )],
            )],
        ));
        assert!(
            monitor.load_snapshot().report(w.url()).is_some(),
            "poll [0, 1, 2] must promote snapshot to Live (flush={flush_first})"
        );
        assert_eq!(
            *writer.calls.lock(),
            [(false, 2)],
            "wider gen-1 rank must not suppress gen-2 writer second clear (flush={flush_first})"
        );
        assert!(!w.is_overloaded());
    }
}

#[tokio::test]
async fn mixed_partial_poll_remap_eligibility_ignores_excluded_sibling_flush_order() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let push = |kv: f64| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        token_usage: kv,
        active_token_usage: Some(kv),
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        ..Default::default()
    };
    let mixed_poll = |at: Instant| WorkerLoadResponse {
        dp_rank_count: 3,
        dp_rank_count_unverified: true,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: false,
                token_usage: 0.0,
                max_running_requests: 0,
                sampled_at: Some(at),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 2,
                is_placeholder: true,
                token_usage: 0.0,
                max_running_requests: 0,
                sampled_at: Some(at),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let mk_worker = |url: &str| {
        let w = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .overload_defaults(OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.8),
            })
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        let w: Arc<dyn Worker> = Arc::new(w);
        registry.register(Arc::clone(&w)).expect("reg worker");
        w
    };

    for flush_first in [false, true] {
        let w = mk_worker(&format!(
            "grpc://ph-mixed-partial-excl-{flush_first}.invalid:50051"
        ));
        monitor.apply_pushed_load(&w, 0, &push(0.0), t0);
        monitor.apply_pushed_load(&w, 1, &push(1.0), t0 + Duration::from_millis(20));
        assert!(w.is_overloaded(), "hot rank 1 push sets 0.8 KV veto");
        if flush_first {
            monitor.flush_pushed();
        }
        publish_poll_at(
            &monitor,
            &w,
            t0 + Duration::from_millis(10),
            mixed_poll(t0 + Duration::from_millis(25)),
        );
        let snap = monitor.load_snapshot();
        let report = snap.report(w.url()).expect("mixed poll published").0;
        let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
        assert_eq!(
            current,
            [1, 2],
            "excluded sibling rank 0 must not trigger remapping (flush={flush_first})"
        );
        assert!(
            !w.is_overloaded(),
            "mixed partial poll verdict must not depend on flush timing (flush={flush_first})"
        );
    }

    for flush_first in [false, true] {
        let w = mk_worker(&format!(
            "grpc://ph-mixed-partial-live-add-{flush_first}.invalid:50051"
        ));
        monitor.apply_pushed_load(&w, 0, &push(0.0), t0 + Duration::from_millis(20));
        monitor.apply_pushed_load(&w, 1, &push(1.0), t0 + Duration::from_millis(30));
        assert!(w.is_overloaded());
        if flush_first {
            monitor.flush_pushed();
        }
        publish_poll_at(
            &monitor,
            &w,
            t0 + Duration::from_millis(10),
            mixed_poll(t0 + Duration::from_millis(35)),
        );
        let snap = monitor.load_snapshot();
        let report = snap.report(w.url()).expect("remap poll published").0;
        let current: Vec<i32> = report.current_ranks().map(|r| r.dp_rank).collect();
        assert_eq!(
            current,
            [1],
            "current appended sibling rank 0 still triggers remapping (flush={flush_first})"
        );
        assert!(
            w.is_overloaded(),
            "remapped poll keeps hot rank 1 veto (flush={flush_first})"
        );
    }
}

#[tokio::test]
async fn empty_versioned_poll_recomputes_all_pushed_sampled_at_from_current_ranks() {
    struct VersionedWriter {
        registry: Arc<WorkerRegistry>,
    }
    impl OverloadWriter for VersionedWriter {
        fn version(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn write(&self, w: &Arc<dyn Worker>, overloaded: bool, _: (u64, u64)) -> bool {
            self.registry.set_worker_overloaded(w, overloaded)
        }
    }
    impl LoadConsumer for VersionedWriter {
        fn needs_loads(&self) -> bool {
            true
        }
        fn reconcile_in_flight(&self, _: &dyn Worker) {}
        fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
            Some(self)
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let writer = Arc::new(VersionedWriter {
        registry: Arc::clone(&registry),
    });
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&writer),
        5,
        false,
        false,
    ));
    let w = BasicWorkerBuilder::new("grpc://ph-empty-versioned-stamp.invalid:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("llama-3"))
        .health_config(no_health_check())
        .build();
    w.set_status(WorkerStatus::Ready);
    let w: Arc<dyn Worker> = Arc::new(w);
    registry.register(Arc::clone(&w)).expect("reg worker");

    let t0 = Instant::now();
    let push = |age_ms: u32| common::EngineLoad {
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        max_total_num_tokens: Some(16_384),
        max_running_requests: 0,
        age_ms,
        ..Default::default()
    };
    let t_push0 = t0 + Duration::from_millis(500);
    let expected_r0 = t_push0 - PUSHED_ONE_WAY_MARGIN;
    monitor.apply_pushed_load(&w, 0, &push(0), t_push0);
    monitor.apply_pushed_load(&w, 1, &push(0), t0 + Duration::from_millis(600));

    let run = monitor.polls.lock().run;
    let ph_at = t0 + Duration::from_millis(702);
    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(700),
            0,
            Some((1, 1)),
            vec![(
                Arc::clone(&w),
                Some(WorkerLoadResponse {
                    dp_rank_count: 2,
                    dp_rank_count_unverified: true,
                    source: LoadReportSource::Poll,
                    sampled_at: Some(ph_at),
                    loads: [0, 1]
                        .into_iter()
                        .map(|dp_rank| SchedulerLoadSnapshot {
                            dp_rank,
                            is_placeholder: true,
                            sampled_at: Some(ph_at),
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                }),
            )],
        )],
    ));

    let t_refresh1 = t0 + Duration::from_millis(1_050);
    let expected_r1 = t_refresh1 - Duration::from_millis(900) - PUSHED_ONE_WAY_MARGIN;
    assert!(
        expected_r1 < expected_r0,
        "refreshed rank 1 sample must predate omitted rank 0"
    );
    monitor.apply_pushed_load(&w, 1, &push(900), t_refresh1);

    assert!(monitor.publish_polled(
        run,
        w.model_id(),
        std::slice::from_ref(&w),
        vec![PollAnswer::new(
            t0 + Duration::from_millis(800),
            0,
            Some((1, 1)),
            vec![(
                Arc::clone(&w),
                Some(WorkerLoadResponse {
                    dp_rank_count: 1,
                    dp_rank_count_unverified: true,
                    source: LoadReportSource::Poll,
                    sampled_at: Some(t0 + Duration::from_millis(1_060)),
                    loads: Vec::new(),
                    ..Default::default()
                }),
            )],
        )],
    ));

    let snap = monitor.load_snapshot();
    let (report, at) = snap
        .report(w.url())
        .expect("empty versioned poll published");
    let ranks: Vec<(i32, bool)> = report
        .loads
        .iter()
        .map(|r| (r.dp_rank, r.verdict_excluded))
        .collect();
    assert_eq!(
        ranks,
        [(1, false)],
        "empty versioned poll must omit deferred rank 0 rather than remap-excluding it"
    );
    assert_eq!(
        report.sampled_at,
        Some(expected_r1),
        "all-pushed report must not copy omitted rank 0's newer timestamp"
    );
    assert_eq!(at, expected_r1);
    let scored = snap
        .scored_with_baseline_for(w.as_ref())
        .expect("idle report scored");
    let baseline = scored
        .baseline_slot
        .and_then(|slot| snap.local_baseline(slot))
        .expect("idle-load baseline recorded");
    assert_eq!(
        baseline.sampled_at, expected_r1,
        "idle-load baseline must be taken at surviving rank 1's timestamp, not omitted rank 0's"
    );
}

#[tokio::test]
async fn excluded_append_keeps_transient_admission_window_across_flush_orders() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let push = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        ..Default::default()
    };
    let poll_answer =
        |count: i32, ranks: &[i32], window: i32, cap: i32, at: Instant| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: ranks
                .iter()
                .map(|&dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests: window,
                    max_total_num_tokens: cap,
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    for flush_step in [0_u8, 1, 2] {
        let url = format!("grpc://ph-excl-transient-window-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        publish_poll_at(&monitor, &w, t0, poll_answer(2, &[0, 1], 64, 1_000, t0));
        assert_eq!(
            monitor
                .load_snapshot()
                .sample_for(&w)
                .expect("initial complete poll published")
                .running_window,
            Some(128)
        );

        monitor.apply_pushed_load(&w, 0, &push, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        monitor.apply_pushed_load(&w, 1, &push, t0 + Duration::from_millis(30));
        if flush_step == 2 {
            monitor.flush_pushed();
        }

        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(&monitor, &w, asked, poll_answer(2, &[1, 2], 8, 0, asked));

        let snap = monitor.load_snapshot();
        let sample = snap.sample_for(&w).expect("remapped poll published");
        let raw: Vec<(i32, bool)> = sample
            .load
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.verdict_excluded))
            .collect();
        if flush_step == 0 {
            assert_eq!(raw, [(0, true), (1, false), (2, false)]);
        } else {
            assert_eq!(raw, [(1, false), (2, false)]);
        }
        assert_eq!(
            sample.running_window,
            Some(16),
            "excluded rank 0 append must not disable transient admission window (flush_step={flush_step})"
        );
    }
}

#[tokio::test]
async fn excluded_append_keeps_retained_window_on_partial_poll_across_flush_orders() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let push_width = |width: u32| common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(width),
        dp_rank_mask: None,
        ..Default::default()
    };
    let poll_answer =
        |count: i32, ranks: &[i32], window: i32, cap: i32, at: Instant| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: ranks
                .iter()
                .map(|&dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests: window,
                    max_total_num_tokens: cap,
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    struct Case<'a> {
        name: &'a str,
        init_count: i32,
        init_ranks: &'a [i32],
        pushed_width: u32,
        reply_count: i32,
        unverified: bool,
        placeholder_rank2: bool,
        init_window: u32,
        want: u32,
    }
    let cases = [
        Case {
            name: "two-of-three",
            init_count: 2,
            init_ranks: &[0, 1],
            pushed_width: 1,
            reply_count: 3,
            unverified: false,
            placeholder_rank2: false,
            init_window: 128,
            want: 128,
        },
        Case {
            name: "prior-floor-3",
            init_count: 3,
            init_ranks: &[0, 1, 2],
            pushed_width: 1,
            reply_count: 2,
            unverified: false,
            placeholder_rank2: false,
            init_window: 192,
            want: 192,
        },
        Case {
            name: "unverified-2",
            init_count: 2,
            init_ranks: &[0, 1],
            pushed_width: 1,
            reply_count: 2,
            unverified: true,
            placeholder_rank2: false,
            init_window: 128,
            want: 128,
        },
        Case {
            name: "placeholder-2",
            init_count: 2,
            init_ranks: &[0, 1],
            pushed_width: 1,
            reply_count: 2,
            unverified: false,
            placeholder_rank2: true,
            init_window: 128,
            want: 128,
        },
        Case {
            name: "complete-w2",
            init_count: 2,
            init_ranks: &[0, 1],
            pushed_width: 2,
            reply_count: 2,
            unverified: false,
            placeholder_rank2: false,
            init_window: 128,
            want: 16,
        },
    ];

    for case in &cases {
        let name = case.name;
        for flush_step in [0_u8, 1, 2] {
            let url = format!("grpc://ph-excl-partial-{name}-{flush_step}.invalid:50051");
            let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
            registry.register(Arc::clone(&w)).expect("reg worker");

            publish_poll_at(
                &monitor,
                &w,
                t0,
                poll_answer(case.init_count, case.init_ranks, 64, 1_000, t0),
            );
            assert_eq!(
                monitor
                    .load_snapshot()
                    .sample_for(&w)
                    .expect("initial complete poll published")
                    .running_window,
                Some(case.init_window),
                "{name} initial window (flush_step={flush_step})"
            );

            let push = push_width(case.pushed_width);
            monitor.apply_pushed_load(&w, 0, &push, t0 + Duration::from_millis(10));
            if flush_step == 1 {
                monitor.flush_pushed();
            }
            monitor.apply_pushed_load(&w, 1, &push, t0 + Duration::from_millis(30));
            if flush_step == 2 {
                monitor.flush_pushed();
            }

            let asked = t0 + Duration::from_millis(20);
            let mut reply = poll_answer(case.reply_count, &[1, 2], 8, 0, asked);
            reply.dp_rank_count_unverified = case.unverified;
            if case.placeholder_rank2 {
                reply.loads[1].is_placeholder = true;
            }
            publish_poll_at(&monitor, &w, asked, reply);

            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("poll published");
            let raw: Vec<(i32, bool)> = sample
                .load
                .loads
                .iter()
                .map(|r| (r.dp_rank, r.verdict_excluded))
                .collect();
            if flush_step == 0 {
                assert_eq!(raw, [(0, true), (1, false), (2, false)], "{name}");
            } else {
                assert_eq!(raw, [(1, false), (2, false)], "{name}");
            }
            assert_eq!(
                sample.running_window,
                Some(case.want),
                "{name}: admission window must match across flush orders (flush_step={flush_step})"
            );
        }
    }
}

#[tokio::test]
async fn partial_poll_preserves_complete_queued_admission_window_across_flush_orders() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let push_load = |width: u32, window: u32| common::EngineLoad {
        running_requests: 8,
        max_running_requests: window,
        dp_rank_count: Some(width),
        dp_rank_mask: None,
        ..Default::default()
    };
    let poll_answer =
        |count: i32, ranks: &[i32], window: i32, cap: i32, at: Instant| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: ranks
                .iter()
                .map(|&dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests: window,
                    max_total_num_tokens: cap,
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    for flush_step in [0_u8, 1, 2] {
        let url = format!("grpc://ph-queued-win-first-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        let push = push_load(2, 16);
        monitor.apply_pushed_load(&w, 1, &push, t0);
        monitor.flush_pushed();
        assert_eq!(
            monitor
                .load_snapshot()
                .sample_for(&w)
                .expect("initial partial push published")
                .running_window,
            None
        );
        assert_eq!(w.max_running_requests(), None);

        monitor.apply_pushed_load(&w, 0, &push, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        let asked = t0 + Duration::from_millis(20);
        monitor.apply_pushed_load(&w, 1, &push, t0 + Duration::from_millis(30));
        if flush_step == 2 {
            monitor.flush_pushed();
        }

        publish_poll_at(&monitor, &w, asked, poll_answer(4, &[1, 2, 3], 8, 0, asked));

        let snap = monitor.load_snapshot();
        let sample = snap.sample_for(&w).expect("partial poll published");
        let raw: Vec<(i32, bool)> = sample
            .load
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.verdict_excluded))
            .collect();
        if flush_step == 0 {
            assert_eq!(raw, [(0, true), (1, false), (2, false), (3, false)]);
        } else {
            assert_eq!(raw, [(1, false), (2, false), (3, false)]);
        }
        assert_eq!(
            sample.running_window,
            Some(32),
            "partial poll must retain complete queued window across flush orders (flush_step={flush_step})"
        );
        assert_eq!(
            w.max_running_requests(),
            Some(32),
            "worker reported window must record complete queued window (flush_step={flush_step})"
        );

        let next = t0 + Duration::from_millis(40);
        publish_poll_at(&monitor, &w, next, poll_answer(4, &[1, 2, 3], 8, 0, next));
        assert_eq!(
            monitor
                .load_snapshot()
                .sample_for(&w)
                .expect("follow-up partial poll published")
                .running_window,
            Some(32),
            "follow-up partial poll must keep retained queued window (flush_step={flush_step})"
        );
    }

    struct Control<'a> {
        name: &'a str,
        width: u32,
        window: u32,
        want_sample: Option<u32>,
        want_worker: Option<u16>,
    }
    let controls = [
        Control {
            name: "replace-prior",
            width: 2,
            window: 16,
            want_sample: Some(32),
            want_worker: Some(32),
        },
        Control {
            name: "clear-zero",
            width: 2,
            window: 0,
            want_sample: None,
            want_worker: Some(128),
        },
        Control {
            name: "skip-transient",
            width: 1,
            window: 16,
            want_sample: Some(128),
            want_worker: Some(128),
        },
    ];
    for ctrl in &controls {
        let name = ctrl.name;
        for flush_step in [0_u8, 1, 2] {
            let url = format!("grpc://ph-queued-win-{name}-{flush_step}.invalid:50051");
            let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
            registry.register(Arc::clone(&w)).expect("reg worker");

            publish_poll_at(&monitor, &w, t0, poll_answer(2, &[0, 1], 64, 1_000, t0));
            assert_eq!(w.max_running_requests(), Some(128), "{name}");

            let push = push_load(ctrl.width, ctrl.window);
            monitor.apply_pushed_load(&w, 0, &push, t0 + Duration::from_millis(10));
            if flush_step == 1 {
                monitor.flush_pushed();
            }
            let asked = t0 + Duration::from_millis(20);
            monitor.apply_pushed_load(&w, 1, &push, t0 + Duration::from_millis(30));
            if flush_step == 2 {
                monitor.flush_pushed();
            }

            publish_poll_at(&monitor, &w, asked, poll_answer(4, &[1, 2, 3], 8, 0, asked));
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("partial poll published");
            assert_eq!(
                sample.running_window, ctrl.want_sample,
                "{name}: sample window must match across flush orders (flush_step={flush_step})"
            );
            assert_eq!(
                w.max_running_requests(),
                ctrl.want_worker,
                "{name}: worker window must match across flush orders (flush_step={flush_step})"
            );
        }
    }
}

#[tokio::test]
async fn excluded_append_placeholder_overlay_leaves_excluded_complete_false() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let real_push = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        ..Default::default()
    };
    let placeholder_push = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(0),
        dp_rank_mask: None,
        ..Default::default()
    };
    let poll_answer =
        |count: i32, ranks: &[i32], window: i32, cap: i32, at: Instant| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: ranks
                .iter()
                .map(|&dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests: window,
                    max_total_num_tokens: cap,
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    let url = "grpc://ph-excl-overlay-direct.invalid:50051";
    let w = worker_with_mode(url, "llama-3", ConnectionMode::Grpc);
    registry.register(Arc::clone(&w)).expect("reg worker");
    publish_poll_at(&monitor, &w, t0, poll_answer(2, &[0, 1], 64, 1_000, t0));
    monitor.apply_pushed_load(&w, 0, &real_push, t0 + Duration::from_millis(10));
    monitor.apply_pushed_load(&w, 1, &placeholder_push, t0 + Duration::from_millis(30));

    let asked = t0 + Duration::from_millis(20);
    let mut reply = poll_answer(2, &[1, 2], 8, 0, asked);
    assert_eq!(reply.verified_dp_rank_count(), Some(2));
    {
        let mut reports = monitor.pushed_reports.lock();
        let file = reports.get_mut(url).expect("pushed file exists");
        let merged = monitor.lay_polled(file, &mut reply, None, (asked, asked), None);
        assert!(
            !merged.excluded_complete,
            "verified real [1, 2] reply overlaid by newer rank 1 placeholder push must leave excluded_complete false"
        );
    }
    let rows: Vec<(i32, bool, bool)> = reply
        .loads
        .iter()
        .map(|r| (r.dp_rank, r.verdict_excluded, r.is_placeholder))
        .collect();
    assert_eq!(
        rows,
        [(0, true, false), (1, false, true), (2, false, false)]
    );

    for flush_step in [0_u8, 1, 2] {
        let url = format!("grpc://ph-excl-overlay-e2e-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");
        publish_poll_at(&monitor, &w, t0, poll_answer(2, &[0, 1], 64, 1_000, t0));
        monitor.apply_pushed_load(&w, 0, &real_push, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        monitor.apply_pushed_load(&w, 1, &placeholder_push, t0 + Duration::from_millis(30));
        if flush_step == 2 {
            monitor.flush_pushed();
        }
        let reply = poll_answer(2, &[1, 2], 8, 0, asked);
        assert_eq!(reply.verified_dp_rank_count(), Some(2));
        publish_poll_at(&monitor, &w, asked, reply);
        assert_eq!(
            monitor
                .load_snapshot()
                .sample_for(&w)
                .expect("poll published")
                .running_window,
            Some(128),
            "placeholder-overlaid reply must keep retained 128 window (flush_step={flush_step})"
        );
    }
}

#[tokio::test]
async fn queued_window_does_not_overwrite_newer_verified_poll_capacity() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let push_load = |window: u32| common::EngineLoad {
        running_requests: 8,
        max_running_requests: window,
        dp_rank_count: Some(2),
        dp_rank_mask: None,
        ..Default::default()
    };
    let poll_rows = |count: i32, rows: &[(i32, i32)], at: Instant| WorkerLoadResponse {
        dp_rank_count: count,
        source: LoadReportSource::Poll,
        sampled_at: Some(at),
        loads: rows
            .iter()
            .map(|&(dp_rank, max_running_requests)| SchedulerLoadSnapshot {
                dp_rank,
                num_running_reqs: 8,
                max_running_requests,
                sampled_at: Some(at),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    for flush_step in [0_u8, 1] {
        let url = format!("grpc://ph-excl-complete-persist-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        let init = push_load(8);
        monitor.apply_pushed_load(&w, 0, &init, t0);
        monitor.apply_pushed_load(&w, 1, &init, t0);
        monitor.flush_pushed();
        assert_eq!(
            monitor
                .load_snapshot()
                .sample_for(&w)
                .expect("initial flush published")
                .running_window,
            Some(16)
        );
        assert_eq!(w.max_running_requests(), Some(16));

        let refresh = push_load(64);
        monitor.apply_pushed_load(&w, 0, &refresh, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
            assert_eq!(w.max_running_requests(), Some(72));
        }

        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(&monitor, &w, asked, poll_rows(2, &[(1, 8), (2, 8)], asked));

        let snap = monitor.load_snapshot();
        let sample = snap.sample_for(&w).expect("verified poll published");
        let verified_pub = sample.publication;
        let raw: Vec<(i32, bool)> = sample
            .load
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.verdict_excluded))
            .collect();
        if flush_step == 0 {
            assert_eq!(raw, [(0, true), (1, false), (2, false)]);
        } else {
            assert_eq!(raw, [(1, false), (2, false)]);
        }
        assert_eq!(
            sample.running_window,
            Some(16),
            "verified poll must expose 16-slot window (flush_step={flush_step})"
        );
        assert_eq!(
            w.max_running_requests(),
            Some(16),
            "queued 72-slot push must not overwrite newer verified poll worker window (flush_step={flush_step})"
        );

        let next = t0 + Duration::from_millis(30);
        publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next));
        let next_snap = monitor.load_snapshot();
        let next_sample = next_snap
            .sample_for(&w)
            .expect("follow-up partial poll published");
        assert!(
            next_sample.publication > verified_pub,
            "follow-up partial poll must advance publication (flush_step={flush_step})"
        );
        let next_ranks: Vec<i32> = next_sample
            .load
            .current_ranks()
            .map(|r| r.dp_rank)
            .collect();
        assert_eq!(
            next_ranks,
            [1],
            "follow-up partial poll must publish current ranks [1] (flush_step={flush_step})"
        );
        assert_eq!(
            next_sample.running_window,
            Some(16),
            "subsequent partial poll must retain verified poll's 16-slot window (flush_step={flush_step})"
        );
        assert_eq!(w.max_running_requests(), Some(16));
    }

    for (name, reply_rows, want_sample, want_worker, want_partial) in [
        ("zero-window", [(1, 0), (2, 0)], None, Some(72), None),
        (
            "mixed-window",
            [(1, 8), (2, 0)],
            Some(72),
            Some(72),
            Some(72),
        ),
    ] {
        for flush_step in [0_u8, 1] {
            let url = format!("grpc://ph-excl-complete-{name}-{flush_step}.invalid:50051");
            let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
            registry.register(Arc::clone(&w)).expect("reg worker");

            let init = push_load(8);
            monitor.apply_pushed_load(&w, 0, &init, t0);
            monitor.apply_pushed_load(&w, 1, &init, t0);
            monitor.flush_pushed();

            let refresh = push_load(64);
            monitor.apply_pushed_load(&w, 0, &refresh, t0 + Duration::from_millis(10));
            if flush_step == 1 {
                monitor.flush_pushed();
            }

            let asked = t0 + Duration::from_millis(20);
            publish_poll_at(&monitor, &w, asked, poll_rows(2, &reply_rows, asked));
            let poll_pub = {
                let snap = monitor.load_snapshot();
                let sample = snap.sample_for(&w).expect("poll published");
                assert_eq!(
                    sample.running_window, want_sample,
                    "{name}: sample window must match across flush orders (flush_step={flush_step})"
                );
                sample.publication
            };
            assert_eq!(
                w.max_running_requests(),
                want_worker,
                "{name}: worker window must match across flush orders (flush_step={flush_step})"
            );

            let next = t0 + Duration::from_millis(30);
            publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next));
            let next_snap = monitor.load_snapshot();
            let next_sample = next_snap.sample_for(&w).expect("partial poll published");
            assert!(
                next_sample.publication > poll_pub,
                "{name}: follow-up partial poll must advance publication (flush_step={flush_step})"
            );
            let next_ranks: Vec<i32> = next_sample
                .load
                .current_ranks()
                .map(|r| r.dp_rank)
                .collect();
            assert_eq!(
                next_ranks,
                [1],
                "{name}: follow-up partial poll must publish current ranks [1] (flush_step={flush_step})"
            );
            assert_eq!(
                next_sample.running_window, want_partial,
                "{name}: follow-up partial poll must match across flush orders (flush_step={flush_step})"
            );
        }
    }

    for flush_step in [0_u8, 1] {
        let url = format!("grpc://ph-remap-union-transient-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        let init = push_load(8);
        monitor.apply_pushed_load(&w, 0, &init, t0);
        monitor.apply_pushed_load(&w, 1, &init, t0);
        monitor.flush_pushed();

        let asked = t0 + Duration::from_millis(20);
        let refresh = push_load(64);
        monitor.apply_pushed_load(&w, 0, &refresh, t0 + Duration::from_millis(30));
        if flush_step == 1 {
            monitor.flush_pushed();
        }

        publish_poll_at(&monitor, &w, asked, poll_rows(2, &[(1, 8), (2, 8)], asked));
        let snap = monitor.load_snapshot();
        let sample = snap.sample_for(&w).expect("remap union published");
        let union_pub = sample.publication;
        let raw: Vec<(i32, bool)> = sample
            .load
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.verdict_excluded))
            .collect();
        assert_eq!(raw, [(0, false), (1, false), (2, false)]);
        assert_eq!(
            sample.running_window,
            Some(80),
            "conflicting remap union keeps transient 80-slot window (flush_step={flush_step})"
        );
        assert_eq!(
            w.max_running_requests(),
            Some(72),
            "conflicting remap union must not overwrite worker window with 80 (flush_step={flush_step})"
        );

        let next = t0 + Duration::from_millis(40);
        publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next));
        let next_snap = monitor.load_snapshot();
        let next_sample = next_snap
            .sample_for(&w)
            .expect("follow-up partial poll published");
        assert!(
            next_sample.publication > union_pub,
            "remap union follow-up partial poll must advance publication (flush_step={flush_step})"
        );
        let next_ranks: Vec<i32> = next_sample
            .load
            .current_ranks()
            .map(|r| r.dp_rank)
            .collect();
        assert_eq!(
            next_ranks,
            [1],
            "remap union follow-up partial poll must publish current ranks [1] (flush_step={flush_step})"
        );
        assert_eq!(
            next_sample.running_window,
            Some(72),
            "conflicting remap union must retain queued 72-slot window (flush_step={flush_step})"
        );
    }

    let push_w1 = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        ..Default::default()
    };
    for flush_step in [0_u8, 1] {
        let url = format!("grpc://ph-excl-complete-no-queued-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        let mut init_poll = poll_rows(2, &[(0, 64), (1, 64)], t0);
        for r in &mut init_poll.loads {
            r.max_total_num_tokens = 1_000;
        }
        publish_poll_at(&monitor, &w, t0, init_poll);
        assert_eq!(w.max_running_requests(), Some(128));

        monitor.apply_pushed_load(&w, 0, &push_w1, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(&monitor, &w, asked, poll_rows(2, &[(1, 8), (2, 8)], asked));
        let verified_pub = {
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("verified poll published");
            assert_eq!(
                sample.running_window,
                Some(16),
                "verified poll without queued window must expose 16 slots (flush_step={flush_step})"
            );
            sample.publication
        };
        assert_eq!(
            w.max_running_requests(),
            Some(16),
            "verified poll without queued window must record 16 slots (flush_step={flush_step})"
        );

        let next = t0 + Duration::from_millis(30);
        publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next));
        let next_snap = monitor.load_snapshot();
        let next_sample = next_snap
            .sample_for(&w)
            .expect("follow-up partial poll published");
        assert!(
            next_sample.publication > verified_pub,
            "no-queued follow-up partial poll must advance publication (flush_step={flush_step})"
        );
        let next_ranks: Vec<i32> = next_sample
            .load
            .current_ranks()
            .map(|r| r.dp_rank)
            .collect();
        assert_eq!(
            next_ranks,
            [1],
            "no-queued follow-up partial poll must publish current ranks [1] (flush_step={flush_step})"
        );
        assert_eq!(
            next_sample.running_window,
            Some(16),
            "subsequent partial poll must retain 16 slots without queued window (flush_step={flush_step})"
        );
    }
}

#[tokio::test]
async fn excluded_complete_poll_retained_window_provenance_tracks_contributing_pushed_ranks() {
    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();
    let poll_rows =
        |count: i32, rows: &[(i32, i32)], at: Instant, with_tokens: bool| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: rows
                .iter()
                .map(|&(dp_rank, max_running_requests)| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests,
                    max_total_num_tokens: if with_tokens { 1_000 } else { 0 },
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    let push_w1 = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        ..Default::default()
    };
    for flush_step in [0_u8, 1] {
        let url = format!("grpc://ph-excl-prov-polled-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");
        assert!(monitor.loads_wanted(std::slice::from_ref(&w)));

        publish_poll_at(
            &monitor,
            &w,
            t0,
            poll_rows(2, &[(0, 64), (1, 64)], t0, true),
        );
        assert_eq!(w.max_running_requests(), Some(128));

        monitor.apply_pushed_load(&w, 0, &push_w1, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(
            &monitor,
            &w,
            asked,
            poll_rows(2, &[(1, 8), (2, 8)], asked, false),
        );
        let verified_pub = {
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("verified poll published");
            let raw: Vec<(i32, bool)> = sample
                .load
                .loads
                .iter()
                .map(|r| (r.dp_rank, r.verdict_excluded))
                .collect();
            if flush_step == 0 {
                assert_eq!(raw, [(0, true), (1, false), (2, false)]);
            } else {
                assert_eq!(raw, [(1, false), (2, false)]);
            }
            assert_eq!(sample.running_window, Some(16));
            sample.publication
        };
        assert_eq!(w.max_running_requests(), Some(16));

        w.set_status(WorkerStatus::NotReady);
        monitor.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        monitor.flush_pending_evictions();
        assert!(!monitor.pushed_reports.lock().contains_key(w.url()));

        let next = t0 + Duration::from_millis(30);
        publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next, false));
        let partial_pub = {
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("partial poll published");
            assert!(sample.publication > verified_pub);
            let ranks: Vec<i32> = sample.load.current_ranks().map(|r| r.dp_rank).collect();
            assert_eq!(ranks, [1]);
            assert_eq!(sample.running_window, Some(16));
            sample.publication
        };

        monitor.retire_pushed_loads(&w);
        let snap = monitor.load_snapshot();
        let kept = snap.sample_for(&w).unwrap_or_else(|| {
            panic!(
                "retiring stream must not withdraw purely polled window after excluded push (flush_step={flush_step})"
            )
        });
        assert_eq!(kept.publication, partial_pub);
        assert_eq!(kept.running_window, Some(16));
        let kept_ranks: Vec<i32> = kept.load.current_ranks().map(|r| r.dp_rank).collect();
        assert_eq!(kept_ranks, [1]);
    }

    let push_w2 = |window: u32| common::EngineLoad {
        running_requests: 8,
        max_running_requests: window,
        dp_rank_count: Some(2),
        dp_rank_mask: None,
        ..Default::default()
    };
    for flush_step in [0_u8, 1] {
        let url = format!("grpc://ph-excl-prov-pushed-{flush_step}.invalid:50051");
        let w = worker_with_mode(&url, "llama-3", ConnectionMode::Grpc);
        registry.register(Arc::clone(&w)).expect("reg worker");

        publish_poll_at(
            &monitor,
            &w,
            t0,
            poll_rows(2, &[(0, 64), (1, 64)], t0, true),
        );
        monitor.apply_pushed_load(&w, 0, &push_w2(64), t0 + Duration::from_millis(10));
        monitor.apply_pushed_load(&w, 1, &push_w2(32), t0 + Duration::from_millis(25));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(
            &monitor,
            &w,
            asked,
            poll_rows(2, &[(1, 8), (2, 8)], asked, false),
        );
        let verified_pub = {
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("mixed verified poll published");
            let raw: Vec<(i32, bool)> = sample
                .load
                .loads
                .iter()
                .map(|r| (r.dp_rank, r.verdict_excluded))
                .collect();
            if flush_step == 0 {
                assert_eq!(raw, [(0, true), (1, false), (2, false)]);
            } else {
                assert_eq!(raw, [(1, false), (2, false)]);
            }
            assert_eq!(sample.running_window, Some(40));
            sample.publication
        };
        assert_eq!(w.max_running_requests(), Some(40));

        w.set_status(WorkerStatus::NotReady);
        monitor.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        monitor.flush_pending_evictions();
        assert!(!monitor.pushed_reports.lock().contains_key(w.url()));

        let next = t0 + Duration::from_millis(30);
        publish_poll_at(&monitor, &w, next, poll_rows(2, &[(1, 8)], next, false));
        {
            let snap = monitor.load_snapshot();
            let sample = snap.sample_for(&w).expect("partial poll published");
            assert!(sample.publication > verified_pub);
            let ranks: Vec<i32> = sample.load.current_ranks().map(|r| r.dp_rank).collect();
            assert_eq!(ranks, [1]);
            assert_eq!(sample.running_window, Some(40));
        }

        monitor.retire_pushed_loads(&w);
        assert!(
            monitor.load_snapshot().sample_for(&w).is_none(),
            "retiring stream must withdraw partial poll inheriting pushed rank 1's window (flush_step={flush_step})"
        );
    }
}

#[tokio::test]
async fn record_running_window_override_without_reported_window_updates_capacity() {
    use std::any::Any;

    use tokio::sync::watch;

    use crate::{
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, WorkerMetadata},
            error::WorkerResult,
        },
    };

    #[derive(Debug)]
    struct RecordHookOnlyWorker {
        inner: BasicWorker,
        calls: Arc<AtomicUsize>,
        last_shape: Arc<Mutex<(i32, usize)>>,
    }

    #[async_trait::async_trait]
    impl Worker for RecordHookOnlyWorker {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, key: &str) -> usize {
            self.inner.routing_key_inflight(key)
        }
        fn increment_routing_key_load(&self, key: &str) {
            self.inner.increment_routing_key_load(key);
        }
        fn decrement_routing_key_load(&self, key: &str) {
            self.inner.decrement_routing_key_load(key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn max_running_requests(&self) -> Option<u16> {
            self.inner.max_running_requests()
        }
        fn record_running_window(&self, load: &WorkerLoadResponse) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            *self.last_shape.lock() = (load.dp_rank_count, load.loads.len());
            self.inner.record_running_window(load);
        }
        fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
            self.inner.running_window_moves()
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let make_worker = |url: &str| {
        let inner = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("llama-3"))
            .health_config(no_health_check())
            .build();
        inner.set_status(WorkerStatus::Ready);
        let calls = Arc::new(AtomicUsize::new(0));
        let last_shape = Arc::new(Mutex::new((0, 0)));
        let worker: Arc<dyn Worker> = Arc::new(RecordHookOnlyWorker {
            inner,
            calls: Arc::clone(&calls),
            last_shape: Arc::clone(&last_shape),
        });
        assert!(worker.reported_window().is_none());
        (worker, calls, last_shape)
    };
    let poll_rows =
        |count: i32, rows: &[(i32, i32)], at: Instant, with_tokens: bool| WorkerLoadResponse {
            dp_rank_count: count,
            source: LoadReportSource::Poll,
            sampled_at: Some(at),
            loads: rows
                .iter()
                .map(|&(dp_rank, max_running_requests)| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 8,
                    max_running_requests,
                    max_total_num_tokens: if with_tokens { 1_000 } else { 0 },
                    sampled_at: Some(at),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };

    let (registry, monitor) = build_monitor();
    let t0 = Instant::now();

    let (w_full, full_calls, full_shape) = make_worker("grpc://hook-only-full-poll.invalid:50051");
    registry.register(Arc::clone(&w_full)).expect("reg full");
    publish_poll_at(
        &monitor,
        &w_full,
        t0,
        poll_rows(2, &[(0, 32), (1, 32)], t0, true),
    );
    assert_eq!(
        w_full.max_running_requests(),
        Some(64),
        "ordinary complete poll must update capacity via record_running_window hook"
    );
    assert_eq!(full_calls.load(Ordering::Relaxed), 1);
    assert_eq!(*full_shape.lock(), (2, 2));

    let push_w1 = common::EngineLoad {
        running_requests: 8,
        max_running_requests: 8,
        dp_rank_count: Some(1),
        dp_rank_mask: None,
        ..Default::default()
    };
    for flush_step in [0_u8, 1] {
        let url = format!("grpc://hook-only-excl-complete-{flush_step}.invalid:50051");
        let (w, _, _) = make_worker(&url);
        registry.register(Arc::clone(&w)).expect("reg excl");
        publish_poll_at(
            &monitor,
            &w,
            t0,
            poll_rows(2, &[(0, 64), (1, 64)], t0, true),
        );
        assert_eq!(w.max_running_requests(), Some(128));
        monitor.apply_pushed_load(&w, 0, &push_w1, t0 + Duration::from_millis(10));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        let asked = t0 + Duration::from_millis(20);
        publish_poll_at(
            &monitor,
            &w,
            asked,
            poll_rows(2, &[(1, 8), (2, 8)], asked, false),
        );
        assert_eq!(
            w.max_running_requests(),
            Some(16),
            "excluded-complete poll must update hook-only worker capacity (flush_step={flush_step})"
        );
    }

    let push_w2 = |window: u32| common::EngineLoad {
        running_requests: 8,
        max_running_requests: window,
        dp_rank_count: Some(2),
        dp_rank_mask: None,
        ..Default::default()
    };
    for flush_step in [0_u8, 1] {
        let url = format!("grpc://hook-only-queued-{flush_step}.invalid:50051");
        let (w, _, _) = make_worker(&url);
        registry.register(Arc::clone(&w)).expect("reg queued");
        monitor.apply_pushed_load(&w, 1, &push_w2(16), t0);
        monitor.flush_pushed();
        monitor.apply_pushed_load(&w, 0, &push_w2(16), t0 + Duration::from_millis(10));
        let asked = t0 + Duration::from_millis(20);
        monitor.apply_pushed_load(&w, 1, &push_w2(16), t0 + Duration::from_millis(30));
        if flush_step == 1 {
            monitor.flush_pushed();
        }
        publish_poll_at(
            &monitor,
            &w,
            asked,
            poll_rows(4, &[(1, 8), (2, 8), (3, 8)], asked, false),
        );
        assert_eq!(
            w.max_running_requests(),
            Some(32),
            "partial poll with complete queued window must update hook-only worker capacity (flush_step={flush_step})"
        );
    }

    let (w_trans, trans_calls, _) = make_worker("grpc://hook-only-transient.invalid:50051");
    registry.register(Arc::clone(&w_trans)).expect("reg trans");
    monitor.apply_pushed_load(&w_trans, 0, &push_w2(8), t0);
    monitor.apply_pushed_load(&w_trans, 1, &push_w2(8), t0);
    monitor.flush_pushed();
    monitor.apply_pushed_load(&w_trans, 0, &push_w2(64), t0 + Duration::from_millis(30));
    monitor.flush_pushed();
    assert_eq!(w_trans.max_running_requests(), Some(72));
    let calls_before = trans_calls.load(Ordering::Relaxed);
    let asked = t0 + Duration::from_millis(20);
    publish_poll_at(
        &monitor,
        &w_trans,
        asked,
        poll_rows(2, &[(1, 8), (2, 8)], asked, false),
    );
    assert_eq!(
        monitor
            .load_snapshot()
            .sample_for(&w_trans)
            .expect("transient union published")
            .running_window,
        Some(80)
    );
    assert_eq!(w_trans.max_running_requests(), Some(72));
    assert_eq!(
        trans_calls.load(Ordering::Relaxed),
        calls_before,
        "transient union without queued window must not invoke record_running_window"
    );
}
