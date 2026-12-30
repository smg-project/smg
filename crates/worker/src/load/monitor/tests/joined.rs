use tokio::time;

use super::*;
use crate::test_support::RefusedAddress;

#[tokio::test]
async fn a_worker_that_joins_starts_idle_until_its_engine_answers() {
    let (registry, monitor) = build_monitor();
    monitor.start_event_loop();
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker = ready_worker(&format!("http://{}", silent.local_addr().unwrap()), "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let _asked = silent.accept().await.unwrap();
    let snapshot = monitor.load_snapshot();
    let (idle, _) = snapshot.report_for(&worker).expect("the starting record");
    assert_eq!(
        (idle.total_running_reqs(), idle.total_waiting_reqs()),
        (0, 0)
    );
    assert!(snapshot.report_or_kept(worker.url()).is_none());
}

#[tokio::test]
async fn each_ready_worker_holds_a_sample_after_a_start_or_a_rebuild() {
    let (registry, monitor) = build_monitor();
    let addresses = [(); 3].map(|()| RefusedAddress::reserve());
    let [early, reported, pending] = [0, 1, 2].map(|at| {
        let worker = ready_worker(&addresses[at].http_url(), "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        worker
    });
    pending.set_status(WorkerStatus::Pending);
    monitor.start_event_loop();
    let sample = |worker: &Arc<dyn Worker>| {
        let snapshot = monitor.load_snapshot();
        let sample = snapshot.sample_for(worker);
        sample.map(|sample| (sample.starting, sample.sampled_at, sample.publication))
    };
    let started = sample(&early).expect("started at the start");
    assert!(started.0 && sample(&reported).is_some_and(|(starting, ..)| starting));
    assert_eq!(sample(&pending), None);

    polled(&monitor, &reported, answer_of(0, 7));
    let report = sample(&reported).expect("its report");
    monitor.reconcile_from_registry();
    assert_eq!(sample(&early), Some(started), "kept as it was");
    let snapshot = monitor.load_snapshot();
    let (load, _) = snapshot.report_for(&reported).expect("the busy worker");
    assert_eq!(load.total_running_reqs(), 7, "still busy after lag");
    assert_eq!(sample(&reported), Some(report), "same time and publication");
    assert!(
        snapshot.report_or_kept_for(&reported).is_none(),
        "scoring reset"
    );
    assert_eq!(sample(&pending), None);

    monitor.stop().await;
    assert_eq!((sample(&early), sample(&reported)), (None, None));
    monitor.start_event_loop();
    for (worker, previous) in [(&early, started), (&reported, report)] {
        let (idle, _, publication) = sample(worker).expect("a new start");
        assert!(idle && publication > previous.2);
    }
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_queued_push_is_the_first_publication_at_join_or_startup() {
    enum Arrival {
        Pending,
        PendingAcrossRebuild,
        Ready,
    }
    for arrival in [
        Arrival::Pending,
        Arrival::PendingAcrossRebuild,
        Arrival::Ready,
    ] {
        for bootstrap in [false, true] {
            let (registry, monitor) = build_monitor();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://worker:8000")
                    .connection_mode(ConnectionMode::Grpc)
                    .model(ModelCard::new("m"))
                    .build(),
            );
            let id = registry.register(Arc::clone(&worker)).expect("registered");
            if matches!(arrival, Arrival::Ready) {
                registry.transition_status(&id, WorkerStatus::Ready);
            }
            let at = time::Instant::now().into_std();
            monitor.apply_pushed_load(&worker, 0, &pushed(7), at);
            if !matches!(arrival, Arrival::Ready) {
                monitor.flush_pushed();
                if matches!(arrival, Arrival::PendingAcrossRebuild) {
                    monitor.reconcile_from_registry();
                }
                assert!(monitor.load_snapshot().update_for(&worker).is_none());
                registry.transition_status(&id, WorkerStatus::Ready);
            }
            let before = monitor.load_state.publish_count();
            if bootstrap {
                monitor.start_event_loop();
            } else {
                monitor.ask_joined(&worker);
            }
            let snapshot = monitor.load_snapshot();
            let first = snapshot.sample_for(&worker).expect("first publication");
            assert_eq!(
                (first.starting, first.load.total_running_reqs()),
                (false, 7)
            );
            assert_eq!(first.sampled_at, at - PUSHED_ONE_WAY_MARGIN);
            monitor.flush_pushed();
            assert_eq!(monitor.load_state.publish_count(), before + 1);
            monitor.stop().await;
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_join_takes_only_its_own_queued_push_at_a_reused_url() {
    for pushes in [false, true] {
        let (monitor, old, next) = a_replaced_pusher_ahead_of_its_event();
        if pushes {
            monitor.apply_pushed_load(&next, 0, &pushed(9), time::Instant::now().into_std());
        }
        monitor.ask_joined(&next);
        let snapshot = monitor.load_snapshot();
        let first = snapshot
            .sample_for(&next)
            .expect("successor's first record");
        assert_eq!(first.starting, !pushes);
        assert_eq!(rows(first.load), vec![(0, if pushes { 9 } else { 0 })]);
        monitor.evict_worker_loads(&old);
        monitor.stop().await;
        assert_eq!(monitor.pending_pushed_len(), 0, "the displaced pusher");
    }
}

#[tokio::test(start_paused = true)]
async fn a_start_ends_the_predecessors_engine_series_before_eviction() {
    for recovery in [false, true] {
        for failed in [false, true] {
            let rendered = render_with_recorder(|| {
                let (registry, monitor) = build_monitor();
                let old = ready_worker("http://w:1", "m");
                let id = registry.register(Arc::clone(&old)).expect("registered");
                polled(&monitor, &old, answer_of(5, 7));
                if failed {
                    let at = time::Instant::now().into_std();
                    let failure = PollAnswer::new(at, 0, None, vec![(Arc::clone(&old), None)]);
                    let run = monitor.polls.lock().run;
                    monitor.publish_polled(run, "m", std::slice::from_ref(&old), vec![failure]);
                }
                let next = ready_worker(old.url(), "m");
                assert!(registry.replace(&id, Arc::clone(&next)));
                if recovery {
                    monitor.reconcile_from_registry();
                } else {
                    monitor.evict_worker_loads(&old);
                    monitor.ask_joined(&next);
                }
                let snapshot = monitor.load_snapshot();
                assert!(snapshot.sample_for(&next).expect("replacement").starting);
                assert!(snapshot.report_or_kept(next.url()).is_none());
            });
            assert!(
                running_series_of(&rendered, 5).ends_with(" -1"),
                "{rendered}"
            );
        }
    }
}

fn open_poll(
    monitor: &WorkerMonitor,
    members: &[Arc<dyn Worker>],
    asked: Instant,
    load: Option<WorkerLoadResponse>,
) -> OpenFetches {
    let mut open = OpenFetches::new(monitor);
    open.asked.push(Arc::clone(&members[0]));
    let mut answers = Vec::new();
    if let Some(load) = load {
        WorkerMonitor::scope_to_members(&mut answers, members, load);
    } else {
        answers.resize(members.len(), None);
    }
    let engine = members.iter().cloned().zip(answers).collect();
    let version = monitor.classic.as_ref().and_then(|sink| sink.version());
    let completed = PollAnswer::new(asked, 0, version, engine);
    open.answers.push(Box::pin(async move { completed }));
    open
}

async fn finish_poll(monitor: &Arc<WorkerMonitor>, open: OpenFetches) {
    let group = group_keys_for_worker(&open.asked[0]).pop().expect("group");
    finish_group(monitor, &group, open).await;
}

async fn finish_group(monitor: &Arc<WorkerMonitor>, group: &WorkerGroupKey, mut open: OpenFetches) {
    tick(monitor, group, &mut open).await;
}

async fn tick(monitor: &Arc<WorkerMonitor>, group: &WorkerGroupKey, open: &mut OpenFetches) {
    let now = time::Instant::now().into_std();
    poll_group(monitor, group, monitor.interval(), now, open, None, None).await;
}

fn assert_pushed(report: &WorkerLoadResponse) {
    assert_eq!(report.version, "pushed");
    assert_eq!(report.source, LoadReportSource::Events);
    assert!(chrono::DateTime::parse_from_rfc3339(&report.timestamp).is_ok());
}

#[tokio::test(start_paused = true)]
async fn an_omitted_rank_keeps_only_a_push_received_since_the_poll_began() {
    let now = time::Instant::now().into_std();
    let before = now - Duration::from_millis(1);
    for shared in [true, false] {
        for flushed in [true, false] {
            for (asked, at, keep) in [(before, now, true), (now, now, true), (now, before, false)] {
                let (registry, monitor) = build_monitor();
                let [zero, one] =
                    [0, 1].map(|rank| overload_member("http://engine:8000", Some(rank)));
                let mut members = Vec::new();
                if shared {
                    members.push(zero);
                }
                members.push(Arc::clone(&one));
                for member in &members {
                    registry.register(Arc::clone(member)).expect("registered");
                }
                let open = open_poll(&monitor, &members, asked, Some(answer_of(0, 2)));
                monitor.apply_pushed_load(&one, 1, &pushed(7), at);
                if flushed {
                    monitor.flush_pushed();
                }
                let before_poll = monitor.load_snapshot();
                finish_poll(&monitor, open).await;
                let result = || {
                    let snapshot = monitor.load_snapshot();
                    let update = snapshot.update_for(&one).expect("rank 1 outcome");
                    update.sample().map(|s| {
                        assert_pushed(s.load);
                        if flushed {
                            let previous = before_poll.get(one.url()).expect("flushed");
                            assert_eq!(s.load.timestamp, previous.timestamp);
                        }
                        (rows(s.load), s.sampled_at)
                    })
                };
                let case =
                    format!("shared={shared}, flushed={flushed}, asked={asked:?}, received={at:?}");
                let expected = keep.then(|| (vec![(1, 7)], at - PUSHED_ONE_WAY_MARGIN));
                assert_eq!(result(), expected, "{case}");
                monitor.flush_pushed();
                assert_eq!(result(), expected, "after flush, {case}");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_short_poll_keeps_newer_pushes_even_when_no_polled_rank_fits() {
    let now = time::Instant::now().into_std();
    let earlier = now - Duration::from_millis(1);
    for flushed in [false, true] {
        for listed in [false, true] {
            let (registry, monitor) = build_monitor();
            let worker = overload_worker("http://w:1");
            registry.register(Arc::clone(&worker)).expect("registered");
            let mut answer = answer_of(if listed { 1 } else { 64 }, 2);
            let dropped = value_bounds::bound_ranks(&mut answer.loads, None, true);
            answer.dp_rank_count = 65 - i32::try_from(dropped).expect("one rank at most");
            assert_eq!(answer.loads.is_empty(), !listed);
            let poll = PollAnswer::new(earlier, 0, None, vec![(Arc::clone(&worker), Some(answer))]);
            let record = PushedRecord::requests(7, 8);
            monitor.apply_pushed_load(&worker, 0, &record, now);
            let edges = registry.overload_edges();
            if flushed {
                monitor.flush_pushed();
            }
            let run = monitor.polls.lock().run;
            assert!(monitor.publish_polled(run, "m", std::slice::from_ref(&worker), vec![poll]));
            let snapshot = monitor.load_snapshot();
            let sample = snapshot.sample_for(&worker).expect("rank 0 pushed");
            let expected = if listed {
                vec![(0, 7), (1, 2)]
            } else {
                vec![(0, 7)]
            };
            assert_eq!(rows(sample.load), expected);
            assert_eq!(sample.load.dp_rank_count, if listed { 65 } else { 64 });
            assert_eq!(sample.sampled_at, now - PUSHED_ONE_WAY_MARGIN);
            if listed {
                assert_eq!(sample.load.source, LoadReportSource::Poll);
            } else {
                assert_pushed(sample.load);
            }
            assert!(worker.is_overloaded());
            assert_eq!(registry.overload_edges(), edges, "the veto never dropped");
            assert_eq!(monitor.pending_pushed_len(), 0);
            monitor.flush_pushed();
            assert!(Arc::ptr_eq(&snapshot, &monitor.load_snapshot()));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn an_empty_poll_publishes_only_the_ranks_the_sink_keeps() {
    let ranks = PolledRanks {
        newer: vec![1],
        leaving: vec![0],
    };
    let (registry, monitor, sink) = build_recording(PollMode::Poll, ranks, true, false);
    let worker = ready_worker("http://engine:8000", "m");
    registry.register(Arc::clone(&worker)).expect("registered");
    let at = time::Instant::now().into_std();
    let asked = at - Duration::from_millis(1);
    monitor.apply_pushed_load(&worker, 0, &pushed(3), asked - Duration::from_millis(1));
    let open = open_poll(
        &monitor,
        std::slice::from_ref(&worker),
        asked,
        Some(WorkerLoadResponse::default()),
    );
    monitor.apply_pushed_load(&worker, 1, &pushed(7), at);
    monitor.flush_pushed();
    finish_poll(&monitor, open).await;
    assert!(sink
        .said
        .lock()
        .iter()
        .any(|event| matches!(event, Said::ReportEmpty(_, true))));
    let snapshot = monitor.load_snapshot();
    let (report, sampled_at) = snapshot.report_for(&worker).expect("rank 1 survived");
    assert_pushed(report);
    assert_eq!(rows(report), vec![(1, 7)]);
    assert_eq!(sampled_at, at - PUSHED_ONE_WAY_MARGIN);
}

#[tokio::test(start_paused = true)]
async fn a_poll_carries_an_omitted_push_only_while_it_is_unpublished_or_newer() {
    let now = time::Instant::now().into_std();
    let before = now - Duration::from_millis(1);
    let mut partial = answer_of(0, 0);
    partial.dp_rank_count = 2;
    let mut short = answer_of(1, 0);
    short.loads.push(answer_of(2, 7).loads.remove(0));
    short.dp_rank_count = 3;
    let empty = WorkerLoadResponse::default();
    let mut full = answer_of(1, 0);
    full.loads[0].token_usage = 1.0;
    full.dp_rank_count = 2;
    let polled = Some(vec![(0, 0), (1, 7)]);
    let answered = Some(vec![(1, 0), (2, 7)]);
    let rank_one = Some(vec![(1, 7)]);
    let cases = [
        (false, &partial, before, polled.clone()),
        (false, &partial, now, polled.clone()),
        (false, &short, before, answered.clone()),
        (false, &short, now, Some(vec![(1, 7), (2, 7)])),
        (false, &empty, before, None),
        (false, &empty, now, rank_one.clone()),
        (false, &full, before, Some(vec![(1, 0)])),
        (false, &full, now, rank_one.clone()),
        (true, &partial, before, polled.clone()),
        (true, &partial, now, polled.clone()),
        (true, &short, before, answered.clone()),
        (true, &short, now, answered.clone()),
        (true, &empty, before, None),
        (true, &empty, now, rank_one.clone()),
        (true, &full, before, Some(vec![(1, 0)])),
        (true, &full, now, Some(vec![(1, 0)])),
    ];
    for (host, answer, received, published) in cases {
        let (registry, monitor) = if host {
            let registry = Arc::new(WorkerRegistry::new());
            let sink = Arc::new(BareSink);
            let monitor = WorkerMonitor::with_sink(Arc::clone(&registry), sink, 5, false, false);
            (registry, Arc::new(monitor))
        } else {
            build_monitor()
        };
        let worker = overload_worker("http://w:1");
        registry.register(Arc::clone(&worker)).expect("registered");
        monitor.apply_pushed_load(&worker, 0, &pushed(3), before - Duration::from_millis(1));
        monitor.flush_pushed();
        monitor.apply_pushed_load(&worker, 1, &pushed(7), received);
        let members = std::slice::from_ref(&worker);
        finish_poll(
            &monitor,
            open_poll(&monitor, members, now, Some(answer.clone())),
        )
        .await;
        let snapshot = monitor.load_snapshot();
        let case = format!(
            "host={host}, rows={:?}, received={received:?}",
            rows(answer)
        );
        assert_eq!(snapshot.get(worker.url()).map(rows), published, "{case}");
        // Only the gateway's sink judges: a published idle rank would halve the full one.
        let vetoed = !host && std::ptr::eq(answer, &full) && received == before;
        assert_eq!(worker.is_overloaded(), vetoed, "{case}");
        assert_eq!(monitor.pending_pushed_len(), 0, "{case}");
        monitor.flush_pushed();
        assert!(Arc::ptr_eq(&snapshot, &monitor.load_snapshot()), "{case}");
    }
}

#[derive(Default)]
struct CountedWriter(AtomicU64);

impl OverloadWriter for CountedWriter {
    fn version(&self) -> Option<(u64, u64)> {
        Some((1, 1))
    }

    fn write(&self, _: &Arc<dyn Worker>, _: bool, _: (u64, u64)) -> bool {
        self.0.fetch_add(1, Ordering::Relaxed);
        false
    }
}

impl LoadConsumer for CountedWriter {
    fn needs_loads(&self) -> bool {
        true
    }

    fn reconcile_in_flight(&self, _: &dyn Worker) {}

    fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
        Some(self)
    }
}

#[tokio::test(start_paused = true)]
async fn an_omitted_pre_poll_push_stays_out_of_the_polls_verdict_in_either_flush_order() {
    let now = time::Instant::now().into_std();
    let before = now - Duration::from_millis(1);
    let of = |mut answer: WorkerLoadResponse, ranks: i32| {
        answer.dp_rank_count = ranks;
        answer
    };
    let mut full = answer_of(1, 0);
    full.loads[0].token_usage = 1.0;
    let mut alone = answer_of(1, 0);
    alone.loads[0].max_total_num_tokens = 100;
    let saturated = || pushed(0).token_usage(1.0);
    let cases = [
        (
            1,
            PushedRecord::requests(0, 8),
            before,
            of(answer_of(0, 0), 2),
            false,
            true,
        ),
        (
            1,
            PushedRecord::requests(0, 8),
            before,
            of(WorkerLoadResponse::default(), 2),
            false,
            false,
        ),
        (0, pushed(0), before, of(full, 2), true, true),
        (1, saturated(), now, of(answer_of(1, 0), 2), true, false),
        (1, saturated(), now, of(alone, 1), true, false),
    ];
    for (writer, flushed) in [(false, false), (false, true), (true, false), (true, true)] {
        for (rank, record, received, answer, vetoed, reading) in &cases {
            let readings = Arc::new(CountedWriter::default());
            let (registry, monitor) = if writer {
                let registry = Arc::new(WorkerRegistry::new());
                let consumer = Arc::clone(&readings);
                let monitor = WorkerMonitor::new(Arc::clone(&registry), consumer, 5, false, false);
                (registry, Arc::new(monitor))
            } else {
                build_monitor()
            };
            let worker = overload_worker("http://w:1");
            registry.register(Arc::clone(&worker)).expect("registered");
            for idle in 0..2 {
                monitor.apply_pushed_load(
                    &worker,
                    idle,
                    &pushed(0),
                    before - Duration::from_millis(1),
                );
            }
            monitor.flush_pushed();
            monitor.apply_pushed_load(&worker, *rank, record, *received);
            if flushed {
                monitor.flush_pushed();
            }
            let case = format!(
                "writer={writer}, flushed={flushed}, pushed rank={rank}, polled {:?}",
                rows(answer)
            );
            let written = readings.0.load(Ordering::Relaxed);
            let members = std::slice::from_ref(&worker);
            finish_poll(
                &monitor,
                open_poll(&monitor, members, now, Some(answer.clone())),
            )
            .await;
            if writer {
                let polled = readings.0.load(Ordering::Relaxed) - written;
                assert_eq!(polled, u64::from(*reading), "{case}");
            } else {
                assert_eq!(worker.is_overloaded(), *vetoed, "{case}");
                let snapshot = monitor.load_snapshot();
                let report = snapshot.get(worker.url());
                let listed = !answer.loads.is_empty();
                assert_eq!(
                    report.is_some(),
                    listed,
                    "{case}: a poll of no rank withdraws"
                );
                let queued: i32 = report.map_or(0, |report| {
                    report
                        .current_ranks()
                        .map(|rank| rank.num_waiting_reqs)
                        .sum()
                });
                assert!(*vetoed || queued < 8, "{case}: the omitted push counts");
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn an_unflushed_push_omitted_by_a_partial_poll_carries_its_exclusion() {
    let now = time::Instant::now().into_std();
    let before = now - Duration::from_millis(1);
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w:1");
    registry.register(Arc::clone(&worker)).expect("registered");
    for idle in 0..2 {
        monitor.apply_pushed_load(&worker, idle, &pushed(0), before - Duration::from_millis(1));
    }
    monitor.flush_pushed();
    monitor.apply_pushed_load(&worker, 1, &PushedRecord::requests(0, 8), before);
    let mut partial = answer_of(0, 0);
    partial.dp_rank_count = 2;
    let members = std::slice::from_ref(&worker);
    finish_poll(&monitor, open_poll(&monitor, members, now, Some(partial))).await;
    let snapshot = monitor.load_snapshot();
    let report = snapshot.get(worker.url()).expect("published");
    let marks: Vec<_> = report
        .loads
        .iter()
        .map(|row| (row.dp_rank, row.num_waiting_reqs, row.verdict_excluded))
        .collect();
    assert_eq!(marks, [(0, 0, false), (1, 8, true)]);
}

#[tokio::test(start_paused = true)]
async fn a_poll_preserves_the_engines_wedged_veto() {
    let now = time::Instant::now().into_std();
    let later = now + Duration::from_millis(1);
    for (answered_rank, asked, replayed) in [(0, now, true), (1, now, true), (1, later, false)] {
        let (registry, monitor) = build_monitor();
        let worker = overload_member("http://engine:8000", Some(1));
        registry.register(Arc::clone(&worker)).expect("registered");
        let mut record = pushed(7);
        record.engine_silence = Some(Duration::from_secs(5));
        record.reports_every_step = true;
        monitor.apply_pushed_load(&worker, 1, &record, now);
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        let members = std::slice::from_ref(&worker);
        let poll = open_poll(&monitor, members, asked, Some(answer_of(answered_rank, 2)));
        finish_poll(&monitor, poll).await;
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        assert!(worker.runtime_state().unwrap().engine_stalled());
        let snapshot = monitor.load_snapshot();
        let report = snapshot.get(worker.url()).expect("rank 1");
        assert_eq!(rows(report), vec![(1, if replayed { 7 } else { 2 })]);
        if replayed {
            assert_pushed(report);
        }
        monitor.flush_pushed();
        assert!(Arc::ptr_eq(&monitor.load_snapshot(), &snapshot));
        record.engine_silence = Some(Duration::ZERO);
        monitor.apply_pushed_load(&worker, 1, &record, later + Duration::from_millis(1));
        assert_eq!(worker.stall_reason(), None);
        assert!(!worker.runtime_state().unwrap().engine_stalled());
    }
}

#[tokio::test(start_paused = true)]
async fn a_poll_preserves_the_engines_wedged_veto_with_a_fresh_tracked_dispatch() {
    let now = time::Instant::now().into_std();
    let later = now + Duration::from_millis(1);
    let (registry, monitor) = build_monitor();
    let worker = overload_member("http://engine:8000", Some(1));
    registry.register(Arc::clone(&worker)).expect("registered");
    let mut record = pushed(7);
    record.engine_silence = Some(Duration::from_secs(5));
    record.reports_every_step = true;
    monitor.apply_pushed_load(&worker, 1, &record, now);
    assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    worker.increment_load();
    worker.runtime_state().unwrap().note_tracked_started();
    let members = std::slice::from_ref(&worker);
    let poll = open_poll(&monitor, members, later, Some(answer_of(1, 2)));
    finish_poll(&monitor, poll).await;
    assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    assert!(worker.runtime_state().unwrap().engine_stalled());
    liveness::on_token_progress_at(&worker, liveness::now_ms());
    assert_eq!(worker.stall_reason(), None);
    assert!(!worker.runtime_state().unwrap().engine_stalled());
}

#[tokio::test(start_paused = true)]
async fn a_grpc_to_http_replacement_retires_the_predecessors_engine_wedge() {
    let now = time::Instant::now().into_std();
    let later = now + Duration::from_millis(1);
    let (registry, monitor) = build_monitor();
    let make = |mode: ConnectionMode| -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new("grpc://engine:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .dp_config(1, 2)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let grpc = make(ConnectionMode::Grpc);
    registry.register(Arc::clone(&grpc)).expect("registered");
    let mut record = pushed(7);
    record.engine_silence = Some(Duration::from_secs(5));
    record.reports_every_step = true;
    monitor.apply_pushed_load(&grpc, 1, &record, now);
    assert_eq!(grpc.stall_reason(), Some(StallReason::Wedged));
    assert!(grpc.runtime_state().unwrap().engine_stalled());

    let same_grpc = make(ConnectionMode::Grpc);
    registry.register_or_replace(Arc::clone(&same_grpc));
    assert_eq!(same_grpc.stall_reason(), Some(StallReason::Wedged));
    assert!(same_grpc.runtime_state().unwrap().engine_stalled());

    let http = make(ConnectionMode::Http);
    registry.register_or_replace(Arc::clone(&http));
    assert!(Arc::ptr_eq(
        &same_grpc.runtime_state().unwrap(),
        &http.runtime_state().unwrap(),
    ));
    monitor.apply_pushed_load(&grpc, 1, &record, later);
    let members = std::slice::from_ref(&http);
    let poll = open_poll(&monitor, members, later, Some(answer_of(1, 2)));
    finish_poll(&monitor, poll).await;
    liveness::sweep_with(
        &http,
        Duration::from_secs(2),
        Duration::from_secs(3),
        Duration::from_secs(15),
    );
    assert_eq!(http.stall_reason(), None);
    assert!(!http.runtime_state().unwrap().engine_stalled());
}

#[tokio::test(start_paused = true)]
async fn repeating_upsert_of_the_same_worker_keeps_liveness_reports_active() {
    let now = time::Instant::now().into_std();
    let later = now + Duration::from_millis(1);
    let (registry, monitor) = build_monitor();
    let worker = overload_member("grpc://engine:8000", Some(1));
    registry.register_or_replace(Arc::clone(&worker));
    registry.register_or_replace(Arc::clone(&worker));

    let mut record = pushed(7);
    record.engine_silence = Some(Duration::from_secs(5));
    record.reports_every_step = true;
    monitor.apply_pushed_load(&worker, 1, &record, now);
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Wedged),
        "re-upserting the current Arc must not suppress load liveness reports"
    );
    assert!(worker.runtime_state().unwrap().engine_stalled());

    record.engine_silence = Some(Duration::ZERO);
    monitor.apply_pushed_load(&worker, 1, &record, later);
    assert_eq!(worker.stall_reason(), None);
    assert!(!worker.runtime_state().unwrap().engine_stalled());
}

#[tokio::test(start_paused = true)]
async fn a_fresher_poll_calls_liveness_while_a_replayed_push_skips_it() {
    let now = time::Instant::now().into_std();
    let later = now + Duration::from_millis(1);
    for (asked, replayed) in [(now, true), (later, false)] {
        let (registry, monitor) = build_monitor();
        let worker = overload_member("http://engine:8000", Some(1));
        registry.register(Arc::clone(&worker)).expect("registered");
        monitor.apply_pushed_load(&worker, 1, &pushed(7), now);
        assert!(worker.set_stall(Some(StallReason::Wedged)));
        worker
            .runtime_state()
            .unwrap()
            .note_token_progress_at(liveness::now_ms());
        let poll = open_poll(
            &monitor,
            std::slice::from_ref(&worker),
            asked,
            Some(answer_of(1, 2)),
        );
        finish_poll(&monitor, poll).await;
        assert_eq!(
            worker.stall_reason(),
            replayed.then_some(StallReason::Wedged)
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_merged_poll_sets_the_veto_before_publication_and_never_again_at_tick_end() {
    let now = time::Instant::now().into_std();
    for (polled, pushed) in [(8, 0), (0, 8)] {
        let (registry, monitor) = build_monitor();
        let worker = overload_worker("http://w:1");
        registry.register(Arc::clone(&worker)).expect("registered");
        registry.set_worker_overloaded(&worker, polled == 0);
        let mut report = answer_of(0, 2);
        report.loads[0].num_waiting_reqs = polled;
        let mut engine = [(Arc::clone(&worker), Some(report))];
        let capacity = monitor.reconcile_engine(&mut engine, now);
        assert_eq!(worker.is_overloaded(), polled == 8, "after merge");
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(1, pushed), now);
        let report = engine[0].1.take().expect("merged report");
        let reports = [(Arc::clone(&worker), report, capacity[0])];
        monitor.end_tick(std::slice::from_ref(&worker), &reports);
        assert_eq!(worker.is_overloaded(), pushed == 8, "after a newer push");
    }
}

fn serving_two_models() -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new("http://w:1")
        .models(vec![ModelCard::new("a"), ModelCard::new("b")])
        .overload_defaults(OverloadThresholds {
            waiting_requests: Some(8),
            token_usage: None,
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn deliver_both(
    monitor: &WorkerMonitor,
    worker: &Arc<dyn Worker>,
    answers: [Option<WorkerLoadResponse>; 2],
    reversed: bool,
) {
    let now = time::Instant::now().into_std();
    let [first, second] =
        answers.map(|load| PollAnswer::new(now, 0, None, vec![(Arc::clone(worker), load)]));
    let mut polls = [("a", first), ("b", second)];
    if reversed {
        polls.reverse();
    }
    let run = monitor.polls.lock().run;
    for (model, poll) in polls {
        assert!(monitor.publish_polled(run, model, std::slice::from_ref(worker), vec![poll]));
    }
}

#[tokio::test(start_paused = true)]
async fn a_failure_retires_the_last_answer_in_either_delivery_order() {
    let now = time::Instant::now().into_std();
    for reversed in [true, false] {
        for running in [Some(7), Some(0), None] {
            let (registry, monitor) = build_monitor();
            let worker = serving_two_models();
            registry.register(Arc::clone(&worker)).expect("registered");
            monitor.ask_joined(&worker);
            let mut load = running.map(|n| answer_of(0, n)).unwrap_or_default();
            if running == Some(7) {
                load.loads[0].num_waiting_reqs = 8;
            }
            deliver_both(&monitor, &worker, [Some(load), None], reversed);
            let snapshot = monitor.load_snapshot();
            let update = snapshot
                .update_for(&worker)
                .expect("an answer or withdrawal");
            let sample = update
                .sample()
                .map(|s| (s.starting, rows(s.load), s.sampled_at));
            assert_eq!(sample, running.map(|n| (false, vec![(0, n)], now)));
            assert!(
                snapshot.get(worker.url()).is_none(),
                "failed after the answer"
            );
            assert_eq!(
                snapshot.report_or_kept_for(&worker).is_some(),
                running == Some(7)
            );
            assert!(!worker.is_overloaded(), "a failure clears the local veto");
            polled(&monitor, &worker, answer_of(0, 3));
            assert_eq!(
                monitor.load_snapshot().get(worker.url()).map(rows),
                Some(vec![(0, 3)])
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_failure_retires_an_earlier_push_even_before_its_flush() {
    let at = time::Instant::now().into_std();
    for flushed in [false, true] {
        let (registry, monitor) = build_monitor();
        let worker = overload_worker("http://w:1");
        registry.register(Arc::clone(&worker)).expect("registered");
        monitor.ask_joined(&worker);
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(7, 8), at);
        if flushed {
            monitor.flush_pushed();
        }
        let failed = PollAnswer::new(at, 0, None, vec![(Arc::clone(&worker), None)]);
        let run = monitor.polls.lock().run;
        assert!(monitor.publish_polled(run, "m", std::slice::from_ref(&worker), vec![failed]));
        let snapshot = monitor.load_snapshot();
        assert_eq!(
            snapshot.report_or_kept_for(&worker).map(rows),
            Some(vec![(0, 7)])
        );
        assert!(snapshot.get(worker.url()).is_none());
        assert!(!worker.is_overloaded());
        monitor.flush_pushed();
        assert!(Arc::ptr_eq(&snapshot, &monitor.load_snapshot()));
    }
}

#[tokio::test(start_paused = true)]
async fn a_buffered_failure_cannot_retire_a_push_received_after_it() {
    let at = time::Instant::now().into_std();
    for reversed in [false, true] {
        for flushed in [false, true] {
            let (registry, monitor) = build_monitor();
            let worker = serving_two_models();
            registry.register(Arc::clone(&worker)).expect("registered");
            let poll = |load| PollAnswer::new(at, 0, None, vec![(Arc::clone(&worker), load)]);
            let mut polls = [("a", poll(Some(answer_of(0, 2)))), ("b", poll(None))];
            if reversed {
                polls.reverse();
            }
            let [first, second] = polls;
            let run = monitor.polls.lock().run;
            let members = std::slice::from_ref(&worker);
            assert!(monitor.publish_polled(run, first.0, members, vec![first.1]));
            monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(7, 8), at);
            if flushed {
                monitor.flush_pushed();
            }
            assert!(monitor.publish_polled(run, second.0, members, vec![second.1]));
            monitor.flush_pushed();
            let snapshot = monitor.load_snapshot();
            assert_eq!(snapshot.get(worker.url()).map(rows), Some(vec![(0, 7)]));
            assert!(
                worker.is_overloaded(),
                "reversed={reversed}, flushed={flushed}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_latest_answer_updates_every_model_of_the_worker() {
    for reversed in [false, true] {
        let rendered = render_with_recorder(|| {
            let (registry, monitor) = build_monitor();
            let worker = serving_two_models();
            registry.register(Arc::clone(&worker)).expect("registered");
            let answers = [2, 7].map(|n| Some(answer_of(0, n)));
            deliver_both(&monitor, &worker, answers, reversed);
        });
        for model in ["a", "b"] {
            assert!(
                running_series_under(&rendered, model).ends_with(" 7"),
                "{rendered}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_buffered_poll_cannot_overwrite_a_later_completion() {
    for (buffered, newer, expected) in [
        (Some(answer_of(0, 2)), answer_of(1, 7), Some(7)),
        (Some(answer_of(1, 2)), answer_of(0, 7), None),
        (Some(answer_of(1, 2)), answer_of(1, 7), Some(7)),
        (None, answer_of(1, 7), Some(7)),
    ] {
        let (registry, monitor, sink) =
            build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://engine:8000")
                .models(vec![ModelCard::new("a"), ModelCard::new("b")])
                .dp_config(1, 2)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("registered");
        let members = std::slice::from_ref(&worker);
        let now = time::Instant::now().into_std();
        let first = open_poll(&monitor, members, now, buffered);
        let second = open_poll(&monitor, members, now - Duration::from_secs(1), Some(newer));
        time::advance(POLLED_PUBLISH_WINDOW).await;
        let groups = group_keys_for_worker(&worker);
        finish_group(&monitor, &groups[1], second).await;
        let latest = monitor.load_snapshot();
        let running = |snapshot: &LoadSnapshot| {
            snapshot
                .sample_for(&worker)
                .map(|s| s.load.total_running_reqs())
        };
        assert_eq!(running(&latest), expected);
        if let Some(sample) = latest.sample_for(&worker) {
            assert_eq!(
                sample.sampled_at, now,
                "the batch cannot date a report later"
            );
        }
        sink.said.lock().clear();
        finish_group(&monitor, &groups[0], first).await;
        let after = monitor.load_snapshot();
        assert_eq!(running(&after), expected);
        assert!(Arc::ptr_eq(&after, &latest));
        assert_eq!(*sink.said.lock(), [Said::Tick(1, vec![])]);
    }
}

#[tokio::test(start_paused = true)]
async fn a_turn_out_of_ready_and_back_keeps_the_order_of_the_answers() {
    let stale = [
        ("empty", Some(WorkerLoadResponse::default())),
        ("idle", Some(answer_of(0, 2))),
        ("failed", None),
    ];
    for turned in [false, true] {
        for (kind, older) in stale.clone() {
            let (registry, monitor) = build_monitor();
            let worker = serving_two_models();
            let id = registry.register(Arc::clone(&worker)).expect("registered");
            let now = time::Instant::now().into_std();
            let poll = |load| PollAnswer::new(now, 0, None, vec![(Arc::clone(&worker), load)]);
            let (older, newer) = (poll(older), poll(Some(answer_of(0, 7))));
            let run = monitor.polls.lock().run;
            let members = std::slice::from_ref(&worker);
            assert!(monitor.publish_polled(run, "b", members, vec![newer]));
            if turned {
                registry.transition_status(&id, WorkerStatus::NotReady);
                monitor.evict_worker_loads(&worker);
                registry.transition_status(&id, WorkerStatus::Ready);
            }
            assert!(monitor.publish_polled(run, "a", members, vec![older]));
            monitor.flush_pending_evictions();
            let snapshot = monitor.load_snapshot();
            let read = snapshot.get(worker.url()).map(rows);
            assert_eq!(read, Some(vec![(0, 7)]), "turned={turned}, {kind}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_shared_answer_still_updates_ranks_without_a_later_completion() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let members = [0, 1].map(|rank| overload_member("http://engine:8000", Some(rank)));
    for member in &members {
        registry.register(Arc::clone(member)).expect("registered");
    }
    let now = time::Instant::now().into_std();
    let first = open_poll(&monitor, &members, now, Some(answer_of(0, 2)));
    let second = open_poll(&monitor, &members[1..], now, Some(answer_of(1, 7)));
    finish_poll(&monitor, second).await;
    let latest = monitor.load_snapshot();
    let publication =
        |snapshot: &LoadSnapshot| snapshot.sample_for(&members[1]).unwrap().publication;
    sink.said.lock().clear();
    finish_poll(&monitor, first).await;
    let after = monitor.load_snapshot();
    assert_eq!(publication(&after), publication(&latest));
    for (member, running) in members.iter().zip([2, 7]) {
        assert_eq!(
            after.get(member.url()).unwrap().total_running_reqs(),
            running
        );
    }
    let rank_zero = members[0].url().to_string();
    assert_eq!(
        *sink.said.lock(),
        [
            Said::Report(vec![(rank_zero.clone(), Some(1), None)], true),
            Said::Tick(2, vec![(rank_zero, 1, false)]),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn a_push_at_the_end_of_a_tick_outlasts_every_poll_outcome() {
    for answer in [Some(answer_of(1, 3)), Some(answer_of(0, 2)), None] {
        let (registry, monitor, sink) =
            build_recording(PollMode::Poll, PolledRanks::default(), true, false);
        let worker = overload_member("http://engine:8000", Some(1));
        registry.register(Arc::clone(&worker)).expect("registered");
        let at = time::Instant::now().into_std();
        let open = open_poll(&monitor, std::slice::from_ref(&worker), at, answer);
        let publisher = Arc::clone(&monitor);
        let pusher = Arc::clone(&worker);
        *sink.on_tick.lock() = Some(Box::new(move || {
            publisher.apply_pushed_load(&pusher, 1, &pushed(7), at);
            publisher.flush_pushed();
        }));
        finish_poll(&monitor, open).await;
        let snapshot = monitor.load_snapshot();
        assert_eq!(snapshot.get(worker.url()).map(rows), Some(vec![(1, 7)]));
    }
}

#[tokio::test(start_paused = true)]
async fn a_reset_follows_the_runs_last_callback_and_its_loop_polls_on_in_the_next() {
    enum During {
        Tick(Option<WorkerLoadResponse>),
        Failure,
        TwoFailures,
        NoFetch,
    }
    for from_callback in [false, true] {
        for during in [
            During::Tick(Some(answer_of(1, 7))),
            During::Tick(Some(answer_of(0, 2))),
            During::Tick(None),
            During::Failure,
            During::TwoFailures,
            During::NoFetch,
        ] {
            let (registry, monitor, sink) =
                build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
            let worker = overload_member("http://engine:8000", Some(1));
            registry.register(Arc::clone(&worker)).expect("registered");
            let group = group_keys_for_worker(&worker).pop().expect("group");
            let now = time::Instant::now().into_std();
            let poll = |answer| open_poll(&monitor, std::slice::from_ref(&worker), now, answer);
            let mut members = 1;
            let (hook, mut open) = match during {
                During::Tick(answer) => (&sink.on_tick, poll(answer)),
                During::Failure => (&sink.on_failure, poll(None)),
                During::TwoFailures => {
                    let other = overload_member("http://other:8000", Some(1));
                    registry.register(Arc::clone(&other)).expect("registered");
                    members = 2;
                    let mut open = poll(None);
                    let second = open_poll(&monitor, std::slice::from_ref(&other), now, None);
                    open.answers.extend(second.answers);
                    (&sink.on_failure, open)
                }
                During::NoFetch => (&sink.on_tick, OpenFetches::new(&monitor)),
            };
            let mut reset = None;
            if from_callback {
                let restarted = Arc::clone(&monitor);
                *hook.lock() = Some(Box::new(move || restarted.start_event_loop()));
            } else {
                let (entered, inside) = mpsc::channel();
                let observer = Arc::clone(&monitor);
                let run = open.claims.run;
                *hook.lock() = Some(Box::new(move || {
                    entered.send(()).expect("callback started");
                    let mut order = observer.polls.lock();
                    observer.delivered.wait_while(&mut order, |o| o.run == run);
                    assert!(order.delivering.is_some());
                }));
                let control = Arc::clone(&monitor);
                reset = Some(std::thread::spawn(move || {
                    inside.recv().expect("inside the callback");
                    control.stop_all_groups();
                }));
            }
            tick(&monitor, &group, &mut open).await;
            assert!(hook.lock().take().is_none(), "callback did not run");
            if let Some(reset) = reset {
                reset.join().expect("reset completed");
            }
            let said = std::mem::take(&mut *sink.said.lock());
            let behind = said.iter().rev().position(|s| *s == Said::Reset);
            assert_eq!(behind, Some(0), "{said:?}");
            tick(&monitor, &group, &mut open).await;
            tick(&monitor, &group, &mut open).await;
            let said = sink.said.lock().clone();
            assert_eq!(
                said.last(),
                Some(&Said::Tick(members, Vec::new())),
                "{said:?}"
            );
            monitor.stop().await;
        }
    }
}

#[derive(Default)]
struct RestartsAtTrim(Mutex<Option<Weak<WorkerMonitor>>>);

impl LoadConsumer for RestartsAtTrim {
    fn needs_loads(&self) -> bool {
        true
    }

    fn reconcile_in_flight(&self, _: &dyn Worker) {
        let monitor = self.0.lock().take().and_then(|monitor| monitor.upgrade());
        if let Some(monitor) = monitor {
            monitor.start_event_loop();
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_restart_from_a_trim_leaves_no_rank_load_of_the_run_it_ended() {
    let registry = Arc::new(WorkerRegistry::new());
    let consumer = Arc::new(RestartsAtTrim::default());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::clone(&consumer),
        5,
        false,
        false,
    ));
    *consumer.0.lock() = Some(Arc::downgrade(&monitor));
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).expect("registered");
    let mut answer = answer_of(0, 2);
    answer.loads[0].max_total_num_tokens = 100;
    let now = time::Instant::now().into_std();
    let poll = PollAnswer::new(now, 0, None, vec![(Arc::clone(&worker), Some(answer))]);
    let run = monitor.polls.lock().run;
    assert!(monitor.publish_polled(run, "m", std::slice::from_ref(&worker), vec![poll]));
    assert!(consumer.0.lock().is_none(), "the trim restarted nothing");
    assert!(monitor
        .worker_load_manager
        .dp_cached_loads
        .read()
        .is_empty());
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn one_loop_of_the_run_asks_an_engine_for_all_its_ranks() {
    for (restarted, inside) in [(false, false), (false, true), (true, false)] {
        let (registry, monitor, sink) =
            build_recording(PollMode::Poll, PolledRanks::default(), true, false);
        let members = [0, 1].map(|rank| {
            let worker = BasicWorkerBuilder::new("http://engine:8000")
                .models(vec![ModelCard::new("a"), ModelCard::new("b")])
                .dp_config(rank, 2)
                .build();
            worker.set_status(WorkerStatus::Ready);
            let worker: Arc<dyn Worker> = Arc::new(worker);
            registry.register(Arc::clone(&worker)).expect("registered");
            worker
        });
        let groups = group_keys_for_worker(&members[0]);
        let (interval, now) = (monitor.interval(), time::Instant::now().into_std());
        let second = Arc::new(Mutex::new(OpenFetches::new(&monitor)));
        if inside {
            let beside = Arc::clone(&second);
            let (asker, group, workers) =
                (Arc::clone(&monitor), groups[1].clone(), members.clone());
            *sink.on_decision.lock() = Some(Box::new(move || {
                beside
                    .lock()
                    .ask(&asker, &group, interval, now, 0, &workers);
            }));
        }
        let mut first = OpenFetches::new(&monitor);
        first.ask(&monitor, &groups[0], interval, now, 0, &members);
        if restarted {
            monitor.stop_all_groups();
            *second.lock() = OpenFetches::new(&monitor);
        }
        let mut second = second.lock();
        if !inside {
            second.ask(&monitor, &groups[1], interval, now, 0, &members);
        }
        let case = format!("restarted={restarted}, inside={inside}");
        assert_eq!(first.claims.own.len(), 2, "{case}");
        assert_eq!(second.answers.len(), usize::from(restarted), "{case}");
        drop(first);
        if !restarted {
            second.ask(&monitor, &groups[1], interval, now, 0, &members);
        }
        assert_eq!(
            (second.answers.len(), second.claims.own.len()),
            (1, 2),
            "{case}"
        );
        assert_eq!(
            monitor.fetching.lock().len(),
            2,
            "the second's claims, {case}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_poll_from_a_stopped_run_cannot_publish_before_or_after_restart() {
    for restart_first in [false, true] {
        for answer in [Some(answer_of(1, 7)), Some(answer_of(0, 2)), None] {
            let (registry, monitor, sink) =
                build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
            let worker = overload_member("http://engine:8000", Some(1));
            registry.register(Arc::clone(&worker)).expect("registered");
            monitor.start_event_loop();
            let at = time::Instant::now().into_std();
            let open = open_poll(&monitor, std::slice::from_ref(&worker), at, answer);
            monitor.stop().await;
            if restart_first {
                monitor.start_event_loop();
                monitor.apply_pushed_load(&worker, 1, &pushed(4), at);
                monitor.flush_pushed();
            }
            let before = monitor.load_snapshot();
            finish_poll(&monitor, open).await;
            assert!(
                Arc::ptr_eq(&before, &monitor.load_snapshot()),
                "old poll published"
            );
            assert!(
                sink.failed_at.lock().is_none(),
                "old failure reached the sink"
            );
            if !restart_first {
                monitor.start_event_loop();
                let snapshot = monitor.load_snapshot();
                assert!(snapshot.sample_for(&worker).expect("restart").starting);
            }
            monitor.stop().await;
        }
    }
}

async fn comes_to(loads: &mut LoadReceiver, worker: &Arc<dyn Worker>, held: Option<bool>) -> bool {
    let holds = |loads: &Arc<LoadSnapshot>| loads.sample_for(worker).map(|s| s.starting) == held;
    let changed = loads.wait_for(holds);
    matches!(
        time::timeout(Duration::from_secs(60), changed).await,
        Ok(Ok(_))
    )
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_turns_ready_holding_no_record_starts_idle() {
    for left in [WorkerStatus::Failed, WorkerStatus::NotReady] {
        let (registry, monitor) = build_monitor();
        let address = RefusedAddress::reserve();
        let worker = ready_worker(&address.http_url(), "m");
        if left == WorkerStatus::Failed {
            worker.set_status(WorkerStatus::Pending);
        }
        let id = registry.register(Arc::clone(&worker)).expect("registered");
        monitor.start_event_loop();
        let mut loads = monitor.subscribe();
        registry.transition_status(&id, left);
        assert!(
            comes_to(&mut loads, &worker, None).await,
            "{left:?}: a record kept"
        );
        registry.transition_status(&id, WorkerStatus::Ready);
        assert!(
            comes_to(&mut loads, &worker, Some(true)).await,
            "{left:?}: no starting record"
        );
        monitor.stop().await;
    }
}

#[tokio::test]
async fn a_polled_report_is_sampled_when_the_poll_begins_not_when_its_answer_arrives() {
    use axum::{http::StatusCode, routing::get, Router};
    use tokio::{net::TcpListener, sync::oneshot, task::JoinSet};

    let (loads_tx, loads_rx) = oneshot::channel::<()>();
    let (loads_done_tx, loads_done_rx) = oneshot::channel::<()>();
    let (entered_tx, entered_rx) = oneshot::channel::<()>();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let loads_entered = Arc::new(Mutex::new(Some(loads_tx)));
    let loads_release = Arc::new(tokio::sync::Mutex::new(Some(loads_done_rx)));
    let entered = Arc::new(Mutex::new(Some(entered_tx)));
    let release = Arc::new(tokio::sync::Mutex::new(Some(release_rx)));
    let app = Router::new()
        .route(
            "/loads",
            get(move || {
                let entered = Arc::clone(&loads_entered);
                let release = Arc::clone(&loads_release);
                async move {
                    if let Some(tx) = entered.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release.lock().await.take() {
                        let _ = rx.await;
                    }
                    StatusCode::NOT_FOUND
                }
            }),
        )
        .route(
            "/v1/loads",
            get(move || {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                async move {
                    if let Some(tx) = entered.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release.lock().await.take() {
                        let _ = rx.await;
                    }
                    r#"{"dp_rank_count":1,"loads":[{"dp_rank":0,"num_running_reqs":3,"num_total_reqs":3}]}"#
                }
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let mut server = JoinSet::new();
    server.spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (registry, monitor) = build_monitor();
    let url = format!("http://{addr}");
    let worker = ready_worker(&url, "m");
    registry.register(Arc::clone(&worker)).expect("registered");
    let key = WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(10);
    let tick = time::Instant::now().into_std();
    let poll = poll_group_once(&monitor, &key, interval, tick);
    tokio::pin!(poll);

    // Socket I/O runs on the live clock; pause only while each handler blocks.
    tokio::select! {
        () = &mut poll => panic!("poll finished before reaching /loads"),
        res = loads_rx => res.expect("discovery /loads reached worker"),
    }
    time::pause();
    time::advance(Duration::from_secs(2)).await;
    let before_v1_loads = time::Instant::now().into_std();
    time::resume();
    let _ = loads_done_tx.send(());

    let after_read = tokio::select! {
        () = &mut poll => panic!("poll finished before reaching /v1/loads"),
        res = entered_rx => {
            res.expect("poll reached worker");
            let after_read = time::Instant::now().into_std();
            time::pause();
            time::advance(Duration::from_millis(15)).await;
            time::resume();
            let _ = release_tx.send(());
            after_read
        }
    };
    poll.await;
    let sampled_at = monitor
        .load_snapshot()
        .sample_for(&worker)
        .expect("published sample")
        .sampled_at;
    server.abort_all();
    assert!(
        sampled_at >= before_v1_loads && sampled_at <= after_read,
        "poll sampled_at ({sampled_at:?}) must lie in [{before_v1_loads:?}, {after_read:?}]"
    );
}

#[tokio::test]
async fn a_fallback_gauge_poll_is_sampled_when_the_fallback_begins_not_when_native_probing_started()
{
    use axum::{http::StatusCode, routing::get, Router};
    use tokio::{net::TcpListener, sync::oneshot, task::JoinSet};

    let (native_tx, native_rx) = oneshot::channel::<()>();
    let (native_done_tx, native_done_rx) = oneshot::channel::<()>();
    let (metrics_tx, metrics_rx) = oneshot::channel::<()>();
    let (metrics_done_tx, metrics_done_rx) = oneshot::channel::<()>();
    let native_entered = Arc::new(Mutex::new(Some(native_tx)));
    let native_release = Arc::new(tokio::sync::Mutex::new(Some(native_done_rx)));
    let metrics_entered = Arc::new(Mutex::new(Some(metrics_tx)));
    let metrics_release = Arc::new(tokio::sync::Mutex::new(Some(metrics_done_rx)));

    let app = Router::new()
        .route(
            "/v1/loads",
            get(move || {
                let entered = Arc::clone(&native_entered);
                let release = Arc::clone(&native_release);
                async move {
                    if let Some(tx) = entered.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release.lock().await.take() {
                        let _ = rx.await;
                    }
                    StatusCode::INTERNAL_SERVER_ERROR
                }
            }),
        )
        .route(
            "/metrics",
            get(move || {
                let entered = Arc::clone(&metrics_entered);
                let release = Arc::clone(&metrics_release);
                async move {
                    if let Some(tx) = entered.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = release.lock().await.take() {
                        let _ = rx.await;
                    }
                    "vllm:num_requests_running 2.0\nvllm:kv_cache_usage_perc 0.4\n"
                }
            }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let mut server = JoinSet::new();
    server.spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (registry, monitor) = build_monitor();
    let url = format!("http://{addr}");
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("registered");
    let key = WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(10);
    let tick = time::Instant::now().into_std();
    let poll = poll_group_once(&monitor, &key, interval, tick);
    tokio::pin!(poll);

    tokio::select! {
        () = &mut poll => panic!("poll finished before reaching /v1/loads"),
        res = native_rx => res.expect("native probe reached worker"),
    }
    time::pause();
    time::advance(Duration::from_secs(2)).await;
    let before_fallback = time::Instant::now().into_std();
    time::resume();
    let _ = native_done_tx.send(());

    let after_metrics_read = tokio::select! {
        () = &mut poll => panic!("poll finished before reaching /metrics"),
        res = metrics_rx => {
            res.expect("fallback /metrics reached worker");
            let after_read = time::Instant::now().into_std();
            time::pause();
            time::advance(Duration::from_millis(15)).await;
            time::resume();
            let _ = metrics_done_tx.send(());
            after_read
        }
    };
    poll.await;

    let sampled_at = monitor
        .load_snapshot()
        .sample_for(&worker)
        .expect("published fallback sample")
        .sampled_at;
    server.abort_all();
    assert!(
        sampled_at >= before_fallback && sampled_at <= after_metrics_read,
        "fallback sampled_at ({sampled_at:?}) must lie in [{before_fallback:?}, {after_metrics_read:?}]"
    );
}

#[tokio::test(start_paused = true)]
async fn a_fallback_poll_replaying_an_unchanged_push_preserves_its_publication() {
    for (host, verified) in [(false, false), (true, false), (false, true), (true, true)] {
        let (registry, monitor) = if host {
            let ranks = PolledRanks {
                newer: vec![0],
                leaving: Vec::new(),
            };
            let (registry, monitor, _) = build_recording(PollMode::Poll, ranks, true, false);
            (registry, monitor)
        } else {
            build_monitor()
        };
        let worker = overload_worker("http://w:1");
        registry.register(Arc::clone(&worker)).expect("registered");
        let asked = time::Instant::now().into_std();
        let received = asked + Duration::from_millis(1);
        if verified {
            let record = crate::common_proto::EngineLoad {
                running_requests: 3,
                dp_rank_count: Some(1),
                ..Default::default()
            };
            monitor.apply_pushed_load(&worker, 0, &record, received);
        } else {
            monitor.apply_pushed_load(&worker, 0, &pushed(3), received);
        }
        monitor.flush_pushed();
        let before = monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .expect("flushed push")
            .0
            .publication;
        let members = std::slice::from_ref(&worker);
        finish_poll(
            &monitor,
            open_poll(&monitor, members, asked, Some(answer_of(0, 9))),
        )
        .await;
        let snapshot = monitor.load_snapshot();
        let (after, _) = snapshot.scored_for(worker.as_ref()).expect("replayed push");
        assert_eq!(
            after.load.total_running_reqs(),
            3,
            "host={host}, verified={verified}"
        );
        assert_eq!(
            after.publication, before,
            "unchanged replay must keep publication (host={host}, verified={verified})"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn real_refreshes_and_metadata_changes_still_advance_publication() {
    let pub_of = |monitor: &WorkerMonitor, worker: &Arc<dyn Worker>| {
        monitor
            .load_snapshot()
            .scored_for(worker.as_ref())
            .expect("scored sample")
            .0
            .publication
    };

    // (a) Starting -> first push -> racing replay keeps pub -> newer poll & second push advance.
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w1:1");
    registry.register(Arc::clone(&worker)).expect("registered");
    monitor.publish_ready(vec![Arc::clone(&worker)], false);
    assert!(monitor
        .load_snapshot()
        .scored_for(worker.as_ref())
        .is_none());
    let t0 = time::Instant::now().into_std();
    let members = std::slice::from_ref(&worker);

    // Unpublished push carried by a fallback poll advances publication; a second replay keeps it.
    monitor.apply_pushed_load(&worker, 0, &pushed(3), t0 + Duration::from_millis(1));
    finish_poll(
        &monitor,
        open_poll(&monitor, members, t0, Some(answer_of(0, 9))),
    )
    .await;
    let first_push = pub_of(&monitor, &worker);
    finish_poll(
        &monitor,
        open_poll(&monitor, members, t0, Some(answer_of(0, 9))),
    )
    .await;
    assert_eq!(
        pub_of(&monitor, &worker),
        first_push,
        "second replay keeps pub"
    );

    // A second push with identical running count still advances publication.
    monitor.apply_pushed_load(&worker, 0, &pushed(3), t0 + Duration::from_millis(2));
    monitor.flush_pushed();
    let second_push = pub_of(&monitor, &worker);
    assert!(second_push > first_push, "new push advances publication");

    // A genuinely newer poll (asked > received) with identical counts advances publication.
    let later = t0 + Duration::from_millis(5);
    finish_poll(
        &monitor,
        open_poll(&monitor, members, later, Some(answer_of(0, 3))),
    )
    .await;
    let after_poll = pub_of(&monitor, &worker);
    assert!(after_poll > second_push, "newer poll advances publication");

    // Two consecutive identical polls without pushes each advance publication.
    let later2 = later + Duration::from_millis(5);
    finish_poll(
        &monitor,
        open_poll(&monitor, members, later2, Some(answer_of(0, 3))),
    )
    .await;
    let after_poll2 = pub_of(&monitor, &worker);
    assert!(after_poll2 > after_poll, "second poll advances publication");

    // Failed poll retires to KeptForScoring (same publication); a succeeding replay restores Live.
    monitor.apply_pushed_load(&worker, 0, &pushed(3), later2 + Duration::from_millis(1));
    monitor.flush_pushed();
    let live_push = pub_of(&monitor, &worker);
    finish_poll(&monitor, open_poll(&monitor, members, later2, None)).await;
    assert_eq!(
        pub_of(&monitor, &worker),
        live_push,
        "failed poll retains pub"
    );
    finish_poll(
        &monitor,
        open_poll(&monitor, members, later2, Some(answer_of(0, 9))),
    )
    .await;
    let restored = pub_of(&monitor, &worker);
    assert!(
        restored > live_push,
        "restoring Live from KeptForScoring advances pub"
    );

    // Changed rank-count metadata (poll widens dp_rank_count from 1 to 2) advances publication.
    let mut wider = answer_of(0, 9);
    wider.dp_rank_count = 2;
    finish_poll(&monitor, open_poll(&monitor, members, later2, Some(wider))).await;
    let widened = pub_of(&monitor, &worker);
    assert!(
        widened > restored,
        "dp_rank_count change advances publication"
    );

    // (b) Multi-rank cases: mixed pushed+polled, excluded rank, re-enabled rank, departed rank.
    let (registry, monitor) = build_monitor();
    let multi = overload_worker("http://w2:1");
    registry.register(Arc::clone(&multi)).expect("registered");
    let members = std::slice::from_ref(&multi);
    monitor.apply_pushed_load(&multi, 0, &pushed(2), t0 + Duration::from_millis(2));
    monitor.apply_pushed_load(&multi, 1, &pushed(4), t0);
    monitor.flush_pushed();
    let both_pushed = pub_of(&monitor, &multi);

    // Mixed poll: rank 0 kept from push (received=t0+2ms), rank 1 refreshed by poll (asked=t0+1ms).
    let mut two_ranks = answer_of(0, 9);
    two_ranks.dp_rank_count = 2;
    two_ranks.loads.push(answer_of(1, 5).loads.remove(0));
    finish_poll(
        &monitor,
        open_poll(
            &monitor,
            members,
            t0 + Duration::from_millis(1),
            Some(two_ranks),
        ),
    )
    .await;
    let after_mixed = pub_of(&monitor, &multi);
    assert!(after_mixed > both_pushed, "mixed poll advances publication");

    // Omitting rank 1 excludes it and advances publication; re-pushing rank 1 advances again.
    monitor.apply_pushed_load(&multi, 0, &pushed(2), t0 + Duration::from_millis(10));
    monitor.apply_pushed_load(&multi, 1, &pushed(4), t0 + Duration::from_millis(8));
    monitor.flush_pushed();
    let refreshed = pub_of(&monitor, &multi);
    let mut only_r0 = answer_of(0, 9);
    only_r0.dp_rank_count = 2;
    finish_poll(
        &monitor,
        open_poll(
            &monitor,
            members,
            t0 + Duration::from_millis(9),
            Some(only_r0),
        ),
    )
    .await;
    let after_exclude = pub_of(&monitor, &multi);
    assert!(
        after_exclude > refreshed,
        "excluding omitted rank advances pub"
    );

    monitor.apply_pushed_load(&multi, 1, &pushed(4), t0 + Duration::from_millis(11));
    monitor.flush_pushed();
    let after_reenable = pub_of(&monitor, &multi);
    assert!(
        after_reenable > after_exclude,
        "re-enabled rank advances pub"
    );

    // Departed rank (host sink reports rank 1 leaving) advances publication.
    let ranks = PolledRanks {
        newer: vec![0],
        leaving: vec![1],
    };
    let (registry, monitor, _) = build_recording(PollMode::Poll, ranks, true, false);
    let leaving = overload_worker("http://w3:1");
    registry.register(Arc::clone(&leaving)).expect("registered");
    let members = std::slice::from_ref(&leaving);
    monitor.apply_pushed_load(&leaving, 0, &pushed(2), t0 + Duration::from_millis(2));
    monitor.apply_pushed_load(&leaving, 1, &pushed(4), t0);
    monitor.flush_pushed();
    let before_leave = pub_of(&monitor, &leaving);
    finish_poll(
        &monitor,
        open_poll(
            &monitor,
            members,
            t0 + Duration::from_millis(1),
            Some(answer_of(0, 9)),
        ),
    )
    .await;
    let after_leave = pub_of(&monitor, &leaving);
    assert!(
        after_leave > before_leave,
        "departed rank advances publication"
    );
}

#[tokio::test(start_paused = true)]
async fn a_reversed_rank_fallback_poll_replay_preserves_publication_and_cursor() {
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w-rev:1");
    registry.register(Arc::clone(&worker)).expect("registered");
    let asked = time::Instant::now().into_std();
    let received = asked + Duration::from_millis(1);
    monitor.apply_pushed_load(&worker, 0, &pushed(2), received);
    monitor.apply_pushed_load(&worker, 1, &pushed(4), received);
    monitor.flush_pushed();
    let before = monitor.load_snapshot();
    let before_pub = before
        .scored_for(worker.as_ref())
        .expect("flushed push")
        .0
        .publication;
    let before_cursor = before.cursor();
    let before_rows = monitor.poll_totals().rows;

    let mut reversed = answer_of(1, 9);
    reversed.dp_rank_count = 2;
    reversed.loads.push(answer_of(0, 8).loads.remove(0));
    finish_poll(
        &monitor,
        open_poll(
            &monitor,
            std::slice::from_ref(&worker),
            asked,
            Some(reversed),
        ),
    )
    .await;

    let after = monitor.load_snapshot();
    let after_pub = after
        .scored_for(worker.as_ref())
        .expect("replayed push")
        .0
        .publication;
    assert_eq!(after_pub, before_pub);
    assert_eq!(after.cursor(), before_cursor);
    assert_eq!(monitor.poll_totals().rows, before_rows);

    let (ph_registry, ph_monitor) = build_monitor();
    let ph_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-rev-ph:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    ph_worker.set_status(WorkerStatus::Ready);
    ph_registry
        .register(Arc::clone(&ph_worker))
        .expect("registered");
    let ph_waiting = common::EngineLoad {
        waiting_requests: 2,
        waiting_uncached_tokens: Some(3_000),
        dp_rank_count: Some(2),
        ..Default::default()
    };
    let ph_rank = common::EngineLoad {
        waiting_uncached_tokens: Some(1_000),
        dp_rank_count: Some(0),
        age_ms: 15,
        ..Default::default()
    };
    ph_monitor.apply_pushed_load(&ph_worker, 0, &ph_waiting, received);
    ph_monitor.apply_pushed_load(&ph_worker, 1, &ph_rank, received);
    ph_monitor.flush_pushed();
    let before = ph_monitor.load_snapshot();
    assert!(before.has_placeholder_waiting());
    let before_overlap = before
        .overlap_ranks_for(ph_worker.as_ref())
        .expect("overlap ranks for mixed waiting + placeholder report")
        .to_vec();
    assert_eq!(before_overlap.len(), 2);
    assert_eq!(before_overlap[0].dp_rank, 0);
    assert_eq!(before_overlap[1].dp_rank, 1);
    let before_pub = before
        .scored_for(ph_worker.as_ref())
        .expect("flushed mixed push")
        .0
        .publication;
    let before_cursor = before.cursor();
    let before_rows = ph_monitor.poll_totals().rows;

    let mut reversed_ph = answer_of(1, 9);
    reversed_ph.dp_rank_count = 2;
    reversed_ph.loads.push(answer_of(0, 8).loads.remove(0));
    finish_poll(
        &ph_monitor,
        open_poll(
            &ph_monitor,
            std::slice::from_ref(&ph_worker),
            asked,
            Some(reversed_ph),
        ),
    )
    .await;

    let after = ph_monitor.load_snapshot();
    let after_pub = after
        .scored_for(ph_worker.as_ref())
        .expect("replayed mixed push")
        .0
        .publication;
    assert_eq!(after_pub, before_pub);
    assert_eq!(after.cursor(), before_cursor);
    assert_eq!(ph_monitor.poll_totals().rows, before_rows);
    assert!(after.has_placeholder_waiting());
    assert_eq!(
        after.overlap_ranks_for(ph_worker.as_ref()),
        Some(before_overlap.as_slice())
    );
}

#[tokio::test(start_paused = true)]
async fn suppressed_replays_do_not_increment_published_poll_rows() {
    let ranks = PolledRanks {
        newer: vec![0],
        leaving: Vec::new(),
    };
    let (registry, monitor, sink) = build_recording(PollMode::Poll, ranks, true, false);
    let replayed = overload_worker("http://w-rep:1");
    let fresh = overload_worker("http://w-fresh:1");
    registry
        .register(Arc::clone(&replayed))
        .expect("registered");
    let asked = time::Instant::now().into_std();
    let received = asked + Duration::from_millis(1);
    monitor.apply_pushed_load(&replayed, 0, &pushed(3), received);
    monitor.flush_pushed();

    let before_rows = monitor.poll_totals().rows;
    let single = std::slice::from_ref(&replayed);
    finish_poll(
        &monitor,
        open_poll(&monitor, single, asked, Some(answer_of(0, 9))),
    )
    .await;
    assert_eq!(monitor.poll_totals().rows, before_rows);

    registry.register(Arc::clone(&fresh)).expect("registered");
    sink.said.lock().clear();
    let run = monitor.polls.lock().run;
    let members = [Arc::clone(&replayed), Arc::clone(&fresh)];
    let mut fresh_load = answer_of(0, 5);
    fresh_load.dp_rank_count = 2;
    fresh_load.loads.push(answer_of(1, 6).loads.remove(0));
    let answers = vec![
        PollAnswer::new(
            asked,
            0,
            None,
            vec![(Arc::clone(&replayed), Some(answer_of(0, 9)))],
        ),
        PollAnswer::new(asked, 0, None, vec![(Arc::clone(&fresh), Some(fresh_load))]),
    ];
    assert!(monitor.publish_polled(run, replayed.model_id(), &members, answers));
    assert_eq!(monitor.poll_totals().rows, before_rows + 2);
    assert!(sink.said.lock().iter().any(|event| matches!(
        event,
        Said::Tick(2, reports) if reports.len() == 2
    )));
}
