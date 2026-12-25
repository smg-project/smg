use std::{
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    load::state::LoadSnapshot,
    model_card::ModelCard,
    test_support::{
        no_health_check, ready_worker, BasicWorkerBuilder, WorkerMonitor, WorkerRegistry,
    },
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerSpec, WorkerStatus},
};
use tokio::{sync::watch, task::JoinHandle};

use super::{keeping_spec, IncrementalSink, WaitingSample, MODEL};
use crate::{
    document::spec::{AppliedSpec, PolicySpec, API_VERSION},
    engine::{
        decision::Targets,
        framework::{Picker, TieBand},
        in_process::{
            lists::PublishedList, membership::Members, request::PlaceRequest, task::tests::settle,
            InProcess, WorkerLists,
        },
        records::worker_id,
        view::{Candidate, RequestFacts},
    },
    load::SignalCells,
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
    tracking::lease::Side,
};

fn least_load_doc(generation: u64, delay_ms: Option<u32>) -> AppliedSpec {
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = generation;
    doc.profiles
        .get_mut("least_load")
        .expect("least_load profile")
        .sent_report_delay_ms = delay_ms;
    AppliedSpec::validate(&doc).expect("valid least_load spec")
}

fn least_cost_doc(generation: u64) -> AppliedSpec {
    let doc: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": API_VERSION,
        "generation": generation,
        "profiles": {
            "least_load": {
                "filter": ["healthy", "not-overloaded", "not-tried"],
                "score": [{
                    "least-cost": {
                        "terms": { "load.running": 1, "sent.requests": 1 },
                        "unreported": "missing-as-zero"
                    }
                }],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "least_load" }]
    }))
    .expect("valid json");
    AppliedSpec::validate(&doc).expect("valid least-cost spec")
}

fn wait_next_micro(engine: &InProcess, prev: u64) -> Instant {
    loop {
        let now = Instant::now();
        if engine.clock.micros(now) > prev {
            return now;
        }
        std::hint::spin_loop();
    }
}

fn rank_load(running: i32, waiting: i32, waiting_tokens: i32, at: Instant) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting_tokens,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn single_snap(
    workers: &[Arc<dyn Worker>],
    rows: &[(usize, i32, i32, i32, Instant)],
) -> Arc<LoadSnapshot> {
    let loads = rows
        .iter()
        .map(|&(idx, running, waiting, waiting_tokens, at)| {
            (
                workers[idx].url().to_owned(),
                rank_load(running, waiting, waiting_tokens, at),
            )
        })
        .collect();
    LoadSnapshot::from_loads_with_sources_for_test(loads, |url| {
        workers.iter().find(|w| w.url() == url).cloned()
    })
}

fn dp_worker(url: &str, dp_size: usize) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url);
    spec.dp_size = Some(dp_size);
    let worker = BasicWorkerBuilder::from_spec(spec)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn run_static(engine: &'static InProcess) -> JoinHandle<()> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    task
}

async fn start_engine(
    spec: AppliedSpec,
    workers: &[Arc<dyn Worker>],
) -> (
    &'static InProcess,
    watch::Sender<Arc<LoadSnapshot>>,
    JoinHandle<()>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in workers {
        registry.register(Arc::clone(worker)).expect("registered");
    }
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    engine.set_registry(registry);
    engine.set_loads(rx);
    let task = run_static(engine).await;
    (engine, tx, task)
}

fn row_told(engine: &InProcess, worker: &dyn Worker) -> (u64, u64, u64) {
    let (credit, _) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("spec counts ended");
    let rank = (worker_id(worker), 0);
    credit
        .credits()
        .tally
        .load()
        .get(&rank)
        .map_or((0, 0, 0), |row| row.told_behind())
}

#[tokio::test]
async fn tell_loads_uses_delta_snapshots_for_ended_credit_and_refreshes_on_reload() {
    let a = ready_worker("http://ended-delta-a:8000", MODEL);
    let b = ready_worker("http://ended-delta-b:8000", MODEL);
    let list_a = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let list_b = PublishedList::new(Arc::from(vec![Arc::clone(&b)]));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a)).expect("registered a");
    registry.register(Arc::clone(&b)).expect("registered b");

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, Some(5_000)))));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    let mut on_a = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
        .expect("first on a");
    on_a.sent(Side::Single);
    let mut on_b = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent())))
        .expect("first on b");
    on_b.sent(Side::Single);

    let margin = Duration::from_millis(50);
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(128), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();
    engine.tell_loads(&mut members, &mut cells, &snap0);

    let (pub_b0, _, _) = snap0.scored_coverage_for(b.as_ref()).expect("b0 coverage");
    let (told_pub_b0, _, told_delay_b0) = row_told(engine, b.as_ref());
    assert_eq!(told_pub_b0, pub_b0, "gen 1 must report b's publication");
    assert_eq!(told_delay_b0, 5_000_000, "gen 1 must record 5s delay");

    // Reload to delay = 0 ms without follow_registry: next a-only delta must refresh b too.
    engine.apply(least_load_doc(2, None)).expect("reload gen 2");

    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(1), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let changed1: Vec<_> = snap1
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("incremental delta")
        .collect();
    assert_eq!(changed1, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap1);
    assert_eq!(members.as_ref().expect("follow").told_gen, Some(2));

    let (told_pub_b1, _, told_delay_b1) = row_told(engine, b.as_ref());
    assert_eq!(told_pub_b1, pub_b0);
    assert_eq!(
        told_delay_b1, 0,
        "generation change must refresh unchanged worker b's delay to 0"
    );

    // Second a-only delta under gen 2 takes the incremental delta path.
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(2), t2);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let changed2: Vec<_> = snap2
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("second incremental delta")
        .collect();
    assert_eq!(changed2, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap2);

    let (pub_a2, _, cov_a2) = snap2.scored_coverage_for(a.as_ref()).expect("a2 coverage");
    let (_, sampled_a2) = cov_a2.expect("complete sample");
    let (told_pub_a2, told_through_a2, told_delay_a2) = row_told(engine, a.as_ref());
    assert_eq!(
        (told_pub_a2, told_through_a2, told_delay_a2),
        (pub_a2, engine.clock.micros(sampled_a2), 0),
        "delta tell_loads must update a's ended-credit publication and cutoff"
    );
}

#[tokio::test]
async fn partially_indexed_reload_retains_delta_reports_for_unindexed_worker() {
    let a = ready_worker("http://ended-partidx-a:8000", MODEL);
    let b = ready_worker("http://ended-partidx-b:8000", MODEL);
    let list_a = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a)).expect("registered a");

    let mut rr = PolicySpec::preset("round_robin").expect("round_robin preset");
    rr.generation = 1;
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate(&rr).expect("valid round_robin spec"),
    )));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    // Reload to least_load before read_whole runs, so a still has told = None.
    engine
        .apply(least_load_doc(2, None))
        .expect("reload to least_load");
    registry.register(Arc::clone(&b)).expect("registered b");
    engine.follow_so_far(&mut members);

    let mut on_a = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
        .expect("first on a");
    on_a.sent(Side::Single);

    let margin = Duration::from_millis(50);
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(128), t0);
    monitor.flush_pushed_for_test();
    engine.tell_loads(&mut members, &mut cells, &monitor.load_snapshot());

    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(1), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let changed1: Vec<_> = snap1
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("a-only delta")
        .collect();
    assert_eq!(changed1, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap1);

    let (pub_a1, _, _) = snap1.scored_coverage_for(a.as_ref()).expect("a1 coverage");
    assert_eq!(
        row_told(engine, a.as_ref()).0,
        pub_a1,
        "a-only delta after reload must report a even while a has no told cell"
    );
}

#[tokio::test]
async fn newly_registered_worker_under_counts_ended_is_told_on_other_worker_delta() {
    let a = ready_worker("http://ended-untold-a:8000", MODEL);
    let b = ready_worker("http://ended-untold-b:8000", MODEL);
    let list_b = PublishedList::new(Arc::from(vec![Arc::clone(&b)]));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a)).expect("registered a");
    let id_b = registry.register(Arc::clone(&b)).expect("registered b");

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(least_load_doc(1, None))));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    // Establish initial snapshot containing both a and b, advancing told_cursor past snap0.
    let margin = Duration::from_millis(50);
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();
    engine.tell_loads(&mut members, &mut cells, &snap0);

    // Create b's credit row after snap0, then trigger stands() for b via registry.replace.
    let mut on_b = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent())))
        .expect("send on b");
    on_b.sent(Side::Single);
    assert_eq!(row_told(engine, b.as_ref()).0, 0);

    assert!(registry.replace(&id_b, Arc::clone(&b)));
    engine.follow_so_far(&mut members);

    // Next snapshot changes ONLY a; b is told only if stands recorded b in follow.untold.
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(1), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let changed1: Vec<_> = snap1
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("a-only delta")
        .collect();
    assert_eq!(changed1, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap1);

    let (pub_b, _, _) = snap1.scored_coverage_for(b.as_ref()).expect("b coverage");
    assert_eq!(
        row_told(engine, b.as_ref()).0,
        pub_b,
        "worker entering stands under counts_ended must be queued in untold for delta passes"
    );
}

#[tokio::test]
async fn pre_dispatch_report_does_not_precreate_rows_or_dirty_holds_any() {
    let a = ready_worker("http://ended-empty-a:8000", MODEL);
    let workers = vec![Arc::clone(&a)];
    let (engine, tx, task) = start_engine(least_load_doc(1, None), &workers).await;

    let t0 = Instant::now();
    tx.send_replace(single_snap(&workers, &[(0, 1, 0, 0, t0)]));
    settle().await;

    let holds_any = engine
        .spec()
        .engine()
        .counting_ended()
        .any(|(count, _)| count.pass(&RequestFacts::default()).holds_any());
    assert!(
        !holds_any,
        "reporting loads ahead of any dispatch must not precreate rows or dirty holds_any()"
    );
    task.abort();
}

#[tokio::test]
async fn incomplete_dp_ranks_yield_zero_sample_cutoff_while_complete_ranks_report() {
    let a = dp_worker("http://ended-dp-a:8000", 2);
    let workers = vec![Arc::clone(&a)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None), &workers).await;

    let mut on_a = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list.lent())))
        .expect("send on dp a");
    on_a.sent(Side::Single);

    let dp_snap = |complete: bool, excluded: bool, at: Instant| {
        let mut loads = vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            sampled_at: Some(at),
            ..Default::default()
        }];
        if complete {
            loads.push(SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 0,
                verdict_excluded: excluded,
                sampled_at: Some(at),
                ..Default::default()
            });
        }
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                a.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 2,
                    sampled_at: Some(at),
                    loads,
                    ..Default::default()
                },
            )],
            |_| Some(Arc::clone(&a)),
        )
    };

    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let snap_omitted = dp_snap(false, false, t0);
    let (pub0, _, _) = snap_omitted.scored_coverage_for(a.as_ref()).expect("pub0");
    tx.send_replace(snap_omitted);
    settle().await;
    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub0, 0, 0),
        "omitted DP rank must report zero cutoff"
    );

    let t1 = wait_next_micro(engine, engine.clock.micros(t0));
    let snap_excluded = dp_snap(true, true, t1);
    let (pub1, _, _) = snap_excluded.scored_coverage_for(a.as_ref()).expect("pub1");
    tx.send_replace(snap_excluded);
    settle().await;
    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub1, 0, 0),
        "excluded DP rank must report zero cutoff"
    );

    let t_under = wait_next_micro(engine, engine.clock.micros(t1));
    let snap_under = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(
            a.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                sampled_at: Some(t_under),
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(t_under),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )],
        |_| Some(Arc::clone(&a)),
    );
    let (pub_under, _, cov_under) = snap_under
        .scored_coverage_for(a.as_ref())
        .expect("pub_under");
    assert_eq!(
        cov_under,
        Some((1, t_under)),
        "one-row report with dp_rank_count: 1 must carry 1-rank coverage"
    );
    tx.send_replace(snap_under);
    settle().await;
    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub_under, 0, 0),
        "1-rank coverage on a 2-rank worker must report zero cutoff"
    );

    let t2 = wait_next_micro(engine, engine.clock.micros(t_under));
    let snap_complete = dp_snap(true, false, t2);
    let (pub2, _, _) = snap_complete.scored_coverage_for(a.as_ref()).expect("pub2");
    tx.send_replace(snap_complete);
    settle().await;
    let t2_micros = engine.clock.micros(t2);
    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub2, t2_micros, 0),
        "complete 2-rank report must install non-zero cutoff"
    );
    assert!(engine.loads.latest_sample.load(Ordering::Acquire) >= t2_micros);
    task.abort();
}

#[tokio::test]
async fn tell_loads_serves_both_keeps_loads_stage_and_counts_ended() {
    let a = ready_worker("http://ended-both-a:8000", MODEL);
    let b = ready_worker("http://ended-both-b:8000", MODEL);
    let list_a = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let list_b = PublishedList::new(Arc::from(vec![Arc::clone(&b)]));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a)).expect("registered a");

    let mut rr = PolicySpec::preset("round_robin").expect("round_robin preset");
    rr.generation = 1;
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate(&rr).expect("valid round_robin spec"),
    )));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    let mut members = None;
    engine.follow_registry(&mut members);
    let mut cells = SignalCells::default();

    // Reload to least_load with a keeps_loads picker before read_whole so a has told = None,
    // while newly registered b gets told = Some(...).
    let (spec, heard, _own) = keeping_spec("least_load", 2, false, false);
    engine.apply(spec).expect("apply keeping least_load");
    registry.register(Arc::clone(&b)).expect("registered b");
    engine.follow_so_far(&mut members);

    let mut on_a = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent())))
        .expect("send on a");
    on_a.sent(Side::Single);
    let mut on_b = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent())))
        .expect("send on b");
    on_b.sent(Side::Single);

    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let snap = single_snap(&workers, &[(0, 1, 0, 0, t0), (1, 1, 0, 0, t0)]);
    let (pub_a, _, _) = snap.scored_coverage_for(a.as_ref()).expect("pub_a");
    let (pub_b, _, _) = snap.scored_coverage_for(b.as_ref()).expect("pub_b");
    engine.tell_loads(&mut members, &mut cells, &snap);

    let t0_micros = engine.clock.micros(t0);
    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub_a, t0_micros, 0),
        "worker without told cell must still receive counts_ended report"
    );
    assert_eq!(
        row_told(engine, b.as_ref()),
        (pub_b, t0_micros, 0),
        "worker with told cell must receive counts_ended report"
    );
    let told = heard.told.lock();
    assert_eq!(
        told.len(),
        1,
        "keeps_loads stage must hear b (told = Some) and skip a (told = None)"
    );
    assert_eq!(told[0].worker, worker_id(b.as_ref()));
}

#[tokio::test]
async fn uses_loads_delivers_reports_when_only_counts_ended_is_set() {
    #[derive(Debug)]
    struct CountsOnly;

    impl Lifecycle for CountsOnly {}

    impl Picker for CountsOnly {
        fn name(&self) -> &'static str {
            "counts_only"
        }

        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            band: TieBand,
            out: &mut Targets,
        ) {
            Random.pick(facts, candidates, kept, scores, band, out);
        }
    }

    let mut stages = StageRegistry::builtin();
    stages
        .picker_with("counts_only", |ctx| -> Result<Box<dyn Picker>, _> {
            ctx.dispatch_credit().count_ended();
            Ok(Box::new(CountsOnly))
        })
        .expect("free picker name");
    let doc: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": API_VERSION,
        "generation": 1,
        "profiles": {
            "p": { "pick": "counts_only" }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("valid json");
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("valid spec");
    assert!(!spec.needs().loads && !spec.needs().signal_cells);
    assert!(!spec.engine().keeps_loads());

    let a = ready_worker("http://ended-uses-only-a:8000", MODEL);
    let workers = vec![Arc::clone(&a)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(spec, &workers).await;

    let mut on_a = engine
        .place(&PlaceRequest::of(MODEL, WorkerLists::Single(list.lent())))
        .expect("send on a");
    on_a.sent(Side::Single);

    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let snap = single_snap(&workers, &[(0, 1, 0, 0, t0)]);
    let (pub0, _, _) = snap.scored_coverage_for(a.as_ref()).expect("pub0");
    tx.send_replace(snap);
    settle().await;

    assert_eq!(
        row_told(engine, a.as_ref()),
        (pub0, engine.clock.micros(t0), 0),
        "uses_loads must deliver reports when only counts_ended is true"
    );
    task.abort();
}

#[tokio::test]
async fn manual_host_advances_latest_sample_across_non_counting_reload() {
    let a = ready_worker("http://ended-manual-a:8000", MODEL);
    let workers = vec![Arc::clone(&a)];
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(least_load_doc(1, None))));
    engine.joined(a.url());
    engine.set_loads(rx);
    let task = run_static(engine).await;

    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(&workers, &[(0, 0, 0, 0, t0)]));
    settle().await;
    let t0_micros = engine.clock.micros(t0);
    assert_eq!(
        engine.loads.latest_sample.load(Ordering::Acquire),
        t0_micros,
        "manual host must advance latest_sample on complete snapshot"
    );

    engine
        .apply(least_cost_doc(2))
        .expect("reload to least-cost");
    let t1 = wait_next_micro(engine, t0_micros);
    tx.send_replace(single_snap(&workers, &[(0, 1, 0, 0, t1)]));
    settle().await;
    let t1_micros = engine.clock.micros(t1);
    assert_eq!(
        engine.loads.latest_sample.load(Ordering::Acquire),
        t1_micros,
        "keep_loads must advance latest_sample under non-counting least-cost"
    );

    let mut rr = PolicySpec::preset("round_robin").expect("round_robin preset");
    rr.generation = 3;
    engine
        .apply(AppliedSpec::validate(&rr).expect("valid round_robin spec"))
        .expect("reload to round_robin");
    let t2 = wait_next_micro(engine, t1_micros);
    tx.send_replace(single_snap(&workers, &[(0, 0, 0, 0, t2)]));
    settle().await;
    let t2_micros = engine.clock.micros(t2);
    assert_eq!(
        engine.loads.latest_sample.load(Ordering::Acquire),
        t2_micros,
        "keep_loads must advance latest_sample even when uses_loads is false"
    );
    task.abort();
}
