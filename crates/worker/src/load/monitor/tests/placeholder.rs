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
