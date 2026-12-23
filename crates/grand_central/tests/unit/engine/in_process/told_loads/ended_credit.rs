use std::{collections::HashMap, sync::Arc, time::Instant};

use smg_worker::{
    identity::basic::Worker,
    load::state::{LoadSnapshot, TestFeed},
    model_card::ModelCard,
    test_support::{no_health_check, ready_worker, BasicWorkerBuilder, WorkerRegistry},
    worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerSpec, WorkerStatus, WorkerType},
};
use tokio::{sync::watch, task::JoinHandle};

use super::MODEL;
use crate::{
    document::spec::{AppliedSpec, PolicySpec, API_VERSION},
    engine::{
        in_process::{
            lists::PublishedList, pair::PairLists, request::PlaceRequest, task::tests::settle,
            InProcess, WorkerLists,
        },
        records::worker_id,
        view::RequestFacts,
        PairAdmission, PartnerClasses,
    },
    tracking::{
        lease::{Outcome, Side, TransportClass},
        Placed, PlacedPair, RequestEnd,
    },
};

#[derive(Debug)]
struct OpenPair;

impl PairAdmission for OpenPair {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn least_load_doc(generation: u64, delay_ms: Option<u32>, sample: u32) -> AppliedSpec {
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = generation;
    doc.explain.sample = sample;
    let profile = doc
        .profiles
        .get_mut("least_load")
        .expect("least_load profile");
    profile.sent_report_delay_ms = delay_ms;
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

fn pair_least_load_doc(generation: u64) -> AppliedSpec {
    let mut doc = PolicySpec::pair_presets("least_load", "least_load").expect("pair preset");
    doc.generation = generation;
    AppliedSpec::validate(&doc).expect("valid pair spec")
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

fn typed_worker(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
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

#[tokio::test]
async fn unleased_single_completion_frees_worker_behind_stale_report() {
    let a = ready_worker("http://ended-unleased-a:8000", MODEL);
    let b = ready_worker("http://ended-unleased-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 0), &workers).await;

    // b has 128 waiting tokens (owed = 128); a is idle (owed = 0 < 128).
    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let mut first = engine.place(&req()).expect("places first");
    assert_eq!(first.worker.url(), a.url(), "idle a wins before busy b");
    first.sent(Side::Single);

    // Report arrives while `first` is running: a now reports running=1 (owed = 256 > 128).
    let after_send = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, after_send), (1, 0, 1, 128, after_send)],
    ));
    settle().await;

    // While `first` is still running, b wins (128 < 256).
    let while_busy = engine.place(&req()).expect("places while busy");
    assert_eq!(
        while_busy.worker.url(),
        b.url(),
        "b wins while a is still running"
    );
    drop(while_busy);

    // `first` completes strictly after the report was published.
    let _ = wait_next_micro(engine, engine.clock.micros(after_send));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    // Ahead of the next load report, a's completion subtracts from running=1 (owed = 0 < 128).
    let next = engine.place(&req()).expect("places after completion");
    assert_eq!(
        next.worker.url(),
        a.url(),
        "in-process least-load must free a ahead of the next report after completion"
    );
    task.abort();
}

#[tokio::test]
async fn placed_http_non_streaming_streaming_and_grpc_paths_honor_ok_and_ignore_errors() {
    let a = ready_worker("http://ended-placed-a:8000", MODEL);
    let b = ready_worker("http://ended-placed-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 0), &workers).await;
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    // 1. HTTP non-streaming 200 OK: guard_keeping_end -> report -> drop(guard) -> placed.ended(200).
    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;
    let placed = Placed::try_from(engine.place(&req()).expect("http ok")).expect("single");
    assert_eq!(placed.worker().url(), a.url());
    let guard = placed.guard_keeping_end(None);
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t1), (1, 0, 1, 128, t1)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    drop(guard);
    placed.ended(200, || true);
    assert_eq!(
        engine.place(&req()).expect("after http ok").worker.url(),
        a.url(),
        "HTTP non-streaming 200 OK must free a behind stale report"
    );

    // 2. HTTP non-streaming 504 Timeout: must NOT discount a.
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t2), (1, 0, 1, 128, t2)],
    ));
    settle().await;
    let placed = Placed::try_from(engine.place(&req()).expect("http 504")).expect("single");
    assert_eq!(placed.worker().url(), a.url());
    let guard = placed.guard_keeping_end(None);
    let t3 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t3), (1, 0, 1, 128, t3)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t3));
    drop(guard);
    placed.ended(504, || false);
    assert_eq!(
        engine.place(&req()).expect("after http 504").worker.url(),
        b.url(),
        "HTTP 504 timeout must not discount stale running count"
    );

    // 3. HTTP streaming / gRPC RequestEnd 200 OK (placed dropped before stream finishes).
    let t4 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t4), (1, 0, 1, 128, t4)],
    ));
    settle().await;
    let placed = Placed::try_from(engine.place(&req()).expect("stream ok")).expect("single");
    assert_eq!(placed.worker().url(), a.url());
    let guard = placed.guard(None);
    let end = placed.end_of(|| RequestEnd::of(&guard));
    assert!(
        !end.is_empty(),
        "least-load Placed must hand out RequestEnd"
    );
    drop(placed);
    let t5 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t5), (1, 0, 1, 128, t5)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t5));
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        engine.place(&req()).expect("after stream ok").worker.url(),
        a.url(),
        "stream/gRPC RequestEnd 200 OK must free a behind stale report"
    );

    // 4. Stream client disconnect (dropped without report): must NOT discount a.
    let t6 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t6), (1, 0, 1, 128, t6)],
    ));
    settle().await;
    let placed = Placed::try_from(engine.place(&req()).expect("stream drop")).expect("single");
    assert_eq!(placed.worker().url(), a.url());
    let guard = placed.guard(None);
    let end = placed.end_of(|| RequestEnd::of(&guard));
    drop(placed);
    let t7 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t7), (1, 0, 1, 128, t7)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t7));
    drop((end, guard));
    assert_eq!(
        engine
            .place(&req())
            .expect("after stream disconnect")
            .worker
            .url(),
        b.url(),
        "unreported stream disconnect must not discount stale running count"
    );

    task.abort();
}

#[tokio::test]
async fn leased_single_and_pair_decode_completions_free_worker_and_reject_wrong_served() {
    // Part A: Leased single (explain.sample = 1 forces a Lease / DecisionGuard).
    let a = ready_worker("http://ended-leased-a:8000", MODEL);
    let b = ready_worker("http://ended-leased-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 1), &workers).await;
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let mut first = engine.place(&req()).expect("leased first");
    assert!(first.leased(), "explain.sample forces leased placement");
    assert_eq!(first.worker.url(), a.url());
    first.sent(Side::Single);

    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t1), (1, 0, 1, 128, t1)],
    ));
    settle().await;

    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after leased single")
            .worker
            .url(),
        a.url(),
        "leased single completion must free a behind stale report"
    );

    // Wrong served worker on DecisionGuard::completed must not discount a.
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t2), (1, 0, 1, 128, t2)],
    ));
    settle().await;
    let mut wrong = engine.place(&req()).expect("wrong served");
    assert_eq!(wrong.worker.url(), a.url());
    wrong.sent(Side::Single);
    let t3 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t3), (1, 0, 1, 128, t3)],
    ));
    settle().await;
    let t4 = wait_next_micro(engine, engine.clock.micros(t3));
    if let Some(guard) = wrong.lease_mut() {
        guard.completed(
            &Outcome::reported(200, TransportClass::Ok)
                .with_served(Side::Single, worker_id(b.as_ref())),
            t4,
        );
    }
    drop(wrong);
    assert_eq!(
        engine
            .place(&req())
            .expect("after wrong served")
            .worker
            .url(),
        b.url(),
        "completion naming another worker must not discount a"
    );
    task.abort();

    // Part B: Leased PD pair (least-load on decode).
    let p = typed_worker("http://ended-pair-p:8000", WorkerType::Prefill);
    let da = typed_worker("http://ended-pair-da:8000", WorkerType::Decode);
    let db = typed_worker("http://ended-pair-db:8000", WorkerType::Decode);
    let all = vec![Arc::clone(&p), Arc::clone(&da), Arc::clone(&db)];
    let prefills = PublishedList::new(Arc::from(vec![Arc::clone(&p)]));
    let decodes = PublishedList::new(Arc::from(vec![Arc::clone(&da), Arc::clone(&db)]));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..]]);
    let (pair_engine, pair_tx, pair_task) = start_engine(pair_least_load_doc(1), &all).await;
    let pair_req = || {
        PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists::of(
                prefills.lent(),
                decodes.lent(),
                &classes,
                &OpenPair,
            )),
        )
    };

    // Decode prices running at 1.0 * mean (1024), db has 256 waiting tokens.
    let tp0 = Instant::now();
    pair_tx.send_replace(single_snap(
        &all,
        &[(0, 0, 0, 0, tp0), (1, 0, 0, 0, tp0), (2, 0, 1, 256, tp0)],
    ));
    settle().await;

    let placed_pair = PlacedPair::by_engine(
        pair_engine.place(&pair_req()).expect("pair places"),
        Default::default(),
    )
    .expect("pair");
    assert_eq!(placed_pair.decode.worker().url(), da.url());
    let pg = placed_pair.prefill.guard_keeping_end(None);
    let dg = placed_pair.decode.guard_keeping_end(None);
    drop(pg);
    placed_pair.prefill.ended(200, || true);

    let tp1 = wait_next_micro(pair_engine, pair_engine.clock.micros(Instant::now()));
    pair_tx.send_replace(single_snap(
        &all,
        &[(0, 0, 0, 0, tp1), (1, 1, 0, 0, tp1), (2, 0, 1, 256, tp1)],
    ));
    settle().await;

    // While decode is running on da, db wins (256 < 1024).
    let busy_pick = pair_engine.place(&pair_req()).expect("pair while busy");
    assert_eq!(busy_pick.decode.as_deref().map(Worker::url), Some(db.url()));
    drop(busy_pick);

    let _ = wait_next_micro(pair_engine, pair_engine.clock.micros(tp1));
    drop(dg);
    placed_pair.decode.ended(200, || true);

    // After decode finishes on da ahead of next report, da wins again (0 < 256).
    let after_decode = pair_engine.place(&pair_req()).expect("pair after decode");
    assert_eq!(
        after_decode.decode.as_deref().map(Worker::url),
        Some(da.url()),
        "in-process pair decode completion must free da ahead of next report"
    );
    pair_task.abort();
}

#[tokio::test]
async fn incomplete_ranks_pre_report_end_and_delayed_dispatch_never_discount() {
    // Part A: Multi-rank DP worker with incomplete rank coverage vs complete coverage.
    let a = dp_worker("http://ended-dp-a:8000", 2);
    let b = ready_worker("http://ended-dp-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 0), &workers).await;
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    let dp_snap = |complete: bool, excluded: bool, running_a: i32, at: Instant| {
        let mut loads_a = vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running_a,
            sampled_at: Some(at),
            ..Default::default()
        }];
        if complete {
            loads_a.push(SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 0,
                verdict_excluded: excluded,
                sampled_at: Some(at),
                ..Default::default()
            });
        }
        let load_a = WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(at),
            loads: loads_a,
            ..Default::default()
        };
        let load_b = rank_load(0, 1, 128, at);
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![(a.url().to_owned(), load_a), (b.url().to_owned(), load_b)],
            |url| workers.iter().find(|w| w.url() == url).cloned(),
        )
    };

    // Omitted rank 1: completion must NOT discount a.
    let t0 = Instant::now();
    tx.send_replace(dp_snap(true, false, 0, t0));
    settle().await;
    let mut p1 = engine.place(&req()).expect("dp p1");
    assert_eq!(p1.worker.url(), a.url());
    p1.sent(Side::Single);
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(false, false, 1, t1));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after omitted rank")
            .worker
            .url(),
        b.url(),
        "incomplete rank coverage (omitted rank) must not discount a"
    );

    // Excluded rank 1: completion must NOT discount a.
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 0, t2));
    settle().await;
    let mut p2 = engine.place(&req()).expect("dp p2");
    assert_eq!(p2.worker.url(), a.url());
    p2.sent(Side::Single);
    let t3 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, true, 1, t3));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t3));
    p2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after excluded rank")
            .worker
            .url(),
        b.url(),
        "incomplete rank coverage (verdict_excluded rank) must not discount a"
    );

    // Complete 2-rank report: completion MUST discount a.
    let t4 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 0, t4));
    settle().await;
    let mut p3 = engine.place(&req()).expect("dp p3");
    assert_eq!(p3.worker.url(), a.url());
    p3.sent(Side::Single);
    let t5 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 1, t5));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t5));
    p3.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after complete ranks")
            .worker
            .url(),
        a.url(),
        "complete 2-rank report must discount a"
    );

    // Part B: Pre-report completion (ended before report published_at): must NOT discount.
    let t6 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 0, t6));
    settle().await;
    let mut p4 = engine.place(&req()).expect("pre-report");
    assert_eq!(p4.worker.url(), a.url());
    p4.sent(Side::Single);
    p4.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let t7 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 1, t7));
    settle().await;
    assert_eq!(
        engine
            .place(&req())
            .expect("after pre-report end")
            .worker
            .url(),
        b.url(),
        "request that ended before report must not discount that report"
    );

    // Part C: Delayed dispatch (placed before report, dispatched AFTER report sampled): must NOT discount.
    let t8 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 0, t8));
    settle().await;
    let mut p5 = engine.place(&req()).expect("delayed dispatch");
    assert_eq!(p5.worker.url(), a.url());
    let t9 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(dp_snap(true, false, 1, t9));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t9));
    p5.sent(Side::Single);
    let _ = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    p5.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after delayed dispatch")
            .worker
            .url(),
        b.url(),
        "send dispatched after report sample must not discount that report"
    );

    task.abort();
}

#[tokio::test]
async fn report_delay_reload_and_send_replace_race_preserve_invariants() {
    let a = ready_worker("http://ended-race-a:8000", MODEL);
    let b = ready_worker("http://ended-race-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));

    // Part A: sent_report_delay_ms blocks completion credit within delay; reload to 0 enables it;
    // reload to least-cost disables it.
    let (engine, tx, task) = start_engine(least_load_doc(1, Some(5_000), 0), &workers).await;
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let mut p1 = engine.place(&req()).expect("delayed spec");
    assert_eq!(p1.worker.url(), a.url());
    p1.sent(Side::Single);
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t1), (1, 0, 1, 128, t1)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine.place(&req()).expect("within 5s delay").worker.url(),
        b.url(),
        "send inside sent_report_delay_ms must not be discounted"
    );

    // Reload to delay = 0 ms: completion now counts behind the refreshed report.
    engine
        .apply(least_load_doc(2, None, 0))
        .expect("reload gen 2");
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t2), (1, 0, 1, 128, t2)],
    ));
    settle().await;
    let mut p2 = engine.place(&req()).expect("gen 2");
    assert_eq!(p2.worker.url(), a.url());
    p2.sent(Side::Single);
    let t3 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t3), (1, 0, 1, 128, t3)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t3));
    p2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine.place(&req()).expect("after gen 2").worker.url(),
        a.url(),
        "reloading delay to 0 must enable completion credit"
    );

    // Reload to least-cost stops counting ended requests.
    engine.apply(least_cost_doc(3)).expect("reload gen 3");
    assert!(
        engine.spec().engine().counting_ended().next().is_none(),
        "least-cost must not count ended requests after reload"
    );
    task.abort();

    // Part B: Completion racing between monitor TestFeed::publish and engine.run() tell_loads.
    let mut rx = None;
    let feed = TestFeed::attached_to(|loads| rx = loads);
    let race_engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 0))));
    let registry = Arc::new(WorkerRegistry::new());
    for worker in &workers {
        registry.register(Arc::clone(worker)).expect("registered");
    }
    race_engine.set_registry(registry);
    race_engine.set_loads(rx.expect("feed rx"));
    let t_init = Instant::now();
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(0, 0, 0, t_init)),
        (b.url().to_owned(), rank_load(0, 1, 128, t_init)),
    ]));
    let race_task = run_static(race_engine).await;
    let r_req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    let mut inflight = race_engine.place(&r_req()).expect("race first");
    assert_eq!(inflight.worker.url(), a.url());
    inflight.sent(Side::Single);

    // In the current-thread runtime, `race_task` cannot poll until we yield: complete `inflight`
    // while snap2 sits unread in the watch channel, then let `race_task` catch up via `settle()`.
    let t_pub2 = wait_next_micro(race_engine, race_engine.clock.micros(Instant::now()));
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(1, 0, 0, t_pub2)),
        (b.url().to_owned(), rank_load(0, 1, 128, t_pub2)),
    ]));
    let _ = wait_next_micro(race_engine, race_engine.clock.micros(t_pub2));
    inflight.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    settle().await;
    assert_eq!(
        race_engine
            .place(&r_req())
            .expect("after race catchup")
            .worker
            .url(),
        a.url(),
        "completion between monitor publish and tell_loads must reconcile and survive tell_loads"
    );
    race_task.abort();
}

#[tokio::test]
async fn pre_dispatch_report_does_not_precreate_rows_or_dirty_holds_any() {
    let a = ready_worker("http://ended-empty-a:8000", MODEL);
    let workers = vec![Arc::clone(&a)];
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 0), &workers).await;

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
async fn leased_completion_with_unseen_snapshot_does_not_scan_registry() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::registry::{event::WorkerEvent, WorkerId as ObjectId};
    use tokio::sync::broadcast::Receiver;

    use crate::engine::{in_process::membership::Members, view::FixedFacts};

    struct CountingMembers {
        inner: Arc<WorkerRegistry>,
        standing_calls: AtomicUsize,
        facts_of_calls: AtomicUsize,
    }

    impl Members for CountingMembers {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.inner.subscribe_events()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.standing_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_all_with_ids()
        }

        fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
            self.facts_of_calls.fetch_add(1, Ordering::Relaxed);
            FixedFacts::default()
        }
    }

    let a = ready_worker("http://ended-unseen-leased-a:8000", MODEL);
    let b = ready_worker("http://ended-unseen-leased-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let registry = Arc::new(WorkerRegistry::new());
    for w in &workers {
        registry.register(Arc::clone(w)).expect("registered");
    }
    let counting = Arc::new(CountingMembers {
        inner: Arc::clone(&registry),
        standing_calls: AtomicUsize::new(0),
        facts_of_calls: AtomicUsize::new(0),
    });

    let mut rx = None;
    let feed = TestFeed::attached_to(|loads| rx = loads);
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.set_registry(Arc::clone(&counting) as Arc<dyn Members>);
    engine.set_loads(rx.expect("feed rx"));
    let t0 = Instant::now();
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(0, 0, 0, t0)),
        (b.url().to_owned(), rank_load(0, 1, 128, t0)),
    ]));
    let task = run_static(engine).await;

    counting.standing_calls.store(0, Ordering::Relaxed);
    counting.facts_of_calls.store(0, Ordering::Relaxed);

    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let mut first = engine.place(&req()).expect("leased first");
    assert!(first.leased(), "explain.sample forces leased placement");
    assert_eq!(first.worker.url(), a.url());
    first.sent(Side::Single);

    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(1, 0, 0, t1)),
        (b.url().to_owned(), rank_load(0, 1, 128, t1)),
    ]));
    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    assert_eq!(
        counting.standing_calls.load(Ordering::Relaxed),
        0,
        "leased completion with unseen snapshot must not scan the whole registry"
    );
    assert_eq!(
        counting.facts_of_calls.load(Ordering::Relaxed),
        0,
        "leased completion must not call Members::facts_of from a request thread"
    );

    settle().await;
    assert_eq!(
        engine
            .place(&req())
            .expect("after leased unseen completion")
            .worker
            .url(),
        a.url(),
        "leased completion must still credit a against the unseen snapshot in O(1)"
    );
    task.abort();
}

#[tokio::test]
async fn encode_end_on_unleased_placement_preserves_main_send_instant_and_credit() {
    let a = ready_worker("http://ended-enc-a:8000", MODEL);
    let b = ready_worker("http://ended-enc-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (engine, tx, task) = start_engine(least_load_doc(1, None, 0), &workers).await;
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));

    // Part 1: Encode end before main Side::Single send must not wipe the decision instant to 0.
    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let _ = wait_next_micro(engine, engine.clock.micros(t0));
    let mut first = engine.place(&req()).expect("first unleased");
    assert_eq!(first.worker.url(), a.url());
    first.ended(Side::Encode, Outcome::reported(200, TransportClass::Ok));

    // A report sampled before the real send must NOT release the send's dispatch credit.
    let before_send = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, before_send), (1, 0, 1, 128, before_send)],
    ));
    settle().await;

    let _ = wait_next_micro(engine, engine.clock.micros(before_send));
    first.sent(Side::Single);
    assert_eq!(
        engine
            .place(&req())
            .expect("while first is in flight")
            .worker
            .url(),
        b.url(),
        "encode end before main send must preserve dispatch credit against earlier report"
    );

    // Report sampled after the real send; main end must still credit completion.
    let after_send = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, after_send), (1, 0, 1, 128, after_send)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(after_send));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after main end following pre-send encode end")
            .worker
            .url(),
        a.url(),
        "main completion credit must survive an earlier encode end"
    );

    // Part 2: Encode end between main send and main end must not wipe the recorded send instant.
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t2), (1, 0, 1, 128, t2)],
    ));
    settle().await;
    let mut second = engine.place(&req()).expect("second unleased");
    assert_eq!(second.worker.url(), a.url());
    second.sent(Side::Single);
    second.ended(Side::Encode, Outcome::reported(200, TransportClass::Ok));

    let t3 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t3), (1, 0, 1, 128, t3)],
    ));
    settle().await;
    let _ = wait_next_micro(engine, engine.clock.micros(t3));
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after main end following mid-flight encode end")
            .worker
            .url(),
        a.url(),
        "encode end after main send must not erase send timestamp needed for completion credit"
    );

    task.abort();
}

#[tokio::test]
async fn tell_loads_uses_delta_snapshots_for_ended_credit_and_refreshes_on_reload() {
    use smg_worker::test_support::WorkerMonitor;

    use super::{IncrementalSink, WaitingSample};
    use crate::{engine::in_process::membership::Members, load::SignalCells};

    let a = ready_worker("http://ended-delta-a:8000", MODEL);
    let b = ready_worker("http://ended-delta-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list_a = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let list_b = PublishedList::new(Arc::from(vec![Arc::clone(&b)]));
    let registry = Arc::new(WorkerRegistry::new());
    for w in &workers {
        registry.register(Arc::clone(w)).expect("registered");
    }

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, Some(5_000), 0))));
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

    let req_a = || PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    let req_b = || PlaceRequest::of(MODEL, WorkerLists::Single(list_b.lent()));

    // Place a send on `b` before `snap0` so `b`'s row exists ahead of the reload.
    let mut on_b = engine.place(&req_b()).expect("first on b");
    on_b.sent(Side::Single);

    // Non-ZMQ `apply_pushed_load` subtracts `PUSHED_ONE_WAY_MARGIN`, so offset `received_at`
    // forward to place `sampled_at` cleanly behind each dispatch.
    let margin = std::time::Duration::from_millis(50);
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(128), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();
    engine.tell_loads(&mut members, &mut cells, &snap0);

    // Reload to delay = 0 ms without calling follow_registry: next delta must refresh all rows
    // (including `b`, even though only `a` changed in `snap1`).
    engine
        .apply(least_load_doc(2, None, 0))
        .expect("reload gen 2");

    let mut first = engine.place(&req_a()).expect("first on a");
    assert_eq!(first.worker.url(), a.url());
    first.sent(Side::Single);

    // Push a delta changing ONLY `a` (snapshot carries changed_since delta for `a`).
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(1), t1);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();
    let changed1: Vec<_> = snap1
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("LoadState push must yield an incremental delta")
        .collect();
    assert_eq!(changed1, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap1);
    assert_eq!(members.as_ref().expect("follow").told_gen, 2);

    // Push a second incremental delta changing ONLY `a` under the same generation (delta arm).
    let mut second = engine.place(&req_a()).expect("second on a");
    assert_eq!(second.worker.url(), a.url());
    second.sent(Side::Single);
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(2), t2);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let changed2: Vec<_> = snap2
        .changed_since(members.as_ref().expect("follow").told_cursor)
        .expect("second LoadState push must take the changed_since delta arm")
        .collect();
    assert_eq!(changed2, [a.url()]);
    engine.tell_loads(&mut members, &mut cells, &snap2);

    let (pub_a, pub_a_at, _) = snap2.scored_coverage_for(a.as_ref()).expect("a coverage");
    let (pub_b, pub_b_at, _) = snap2.scored_coverage_for(b.as_ref()).expect("b coverage");
    let latest_told = engine
        .clock
        .micros(pub_a_at)
        .max(engine.clock.micros(pub_b_at));
    let _ = wait_next_micro(engine, latest_told);
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    on_b.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let rank_a = (worker_id(a.as_ref()), 0);
    let rank_b = (worker_id(b.as_ref()), 0);
    let tally = credit_map.credits().tally.load();
    let done_a = tally
        .get(&rank_a)
        .map_or(0, |row| row.release_counting(0, pub_a, delay));
    let done_b = tally
        .get(&rank_b)
        .map_or(0, |row| row.release_counting(0, pub_b, delay));
    assert_eq!(
        done_a, 2,
        "delta tell_loads must update a's ended-credit publication and allow both completions"
    );
    assert_eq!(
        done_b, 1,
        "reload changing generation/delay must refresh unchanged worker b's row too"
    );
}

#[tokio::test]
async fn manual_membership_without_registry_still_credits_completions() {
    use std::sync::atomic::Ordering;

    let a = ready_worker("http://ended-manual-a:8000", MODEL);
    let b = ready_worker("http://ended-manual-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 0))));
    // Host manages membership manually (no set_registry): joined + set_loads + run.
    engine.joined(a.url());
    engine.joined(b.url());
    engine.set_loads(rx);
    let task = run_static(engine).await;

    let t0 = Instant::now();
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let mut first = engine.place(&req()).expect("manual first");
    assert_eq!(first.worker.url(), a.url());
    first.sent(Side::Single);

    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t1), (1, 0, 1, 128, t1)],
    ));
    settle().await;
    let t1_micros = engine.clock.micros(t1);
    assert_eq!(
        engine.loads.latest_sample.load(Ordering::Acquire),
        t1_micros,
        "manual-membership host must advance latest_sample when keeping a complete report"
    );
    let _ = wait_next_micro(engine, t1_micros);
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    assert_eq!(
        engine
            .place(&req())
            .expect("manual after completion")
            .worker
            .url(),
        a.url(),
        "manual-membership host without set_registry must still credit completions"
    );
    let after_t1 = wait_next_micro(engine, t1_micros);
    let seen = engine.loads.seen_published();
    assert!(
        engine.loads.may_count_ended_at(t1_micros, seen),
        "qualifying send at latest_sample must still check completion credit"
    );
    assert!(
        !engine
            .loads
            .may_count_ended_at(engine.clock.micros(after_t1), seen),
        "manual-membership host must skip record_ended for sends newer than the latest complete report"
    );
    task.abort();
}

#[tokio::test]
async fn direct_decision_guard_completed_credits_unseen_snapshot_in_o1() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::registry::{event::WorkerEvent, WorkerId as ObjectId};
    use tokio::sync::broadcast::Receiver;

    use crate::{
        engine::{
            in_process::{membership::Members, task::tests::asks},
            view::FixedFacts,
        },
        store::GatewayId,
        tracking::DecisionGuard,
    };

    struct CountingMembers {
        inner: Arc<WorkerRegistry>,
        standing_calls: AtomicUsize,
        facts_of_calls: AtomicUsize,
    }

    impl Members for CountingMembers {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.inner.subscribe_events()
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.standing_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.get_all_with_ids()
        }

        fn facts_of(&self, _worker: &Arc<dyn Worker>) -> FixedFacts {
            self.facts_of_calls.fetch_add(1, Ordering::Relaxed);
            FixedFacts::default()
        }
    }

    for use_registry in [true, false] {
        let tag = if use_registry { "registry" } else { "manual" };
        let a = ready_worker(&format!("http://ended-direct-{tag}-a:8000"), MODEL);
        let b = ready_worker(&format!("http://ended-direct-{tag}-b:8000"), MODEL);
        let workers = vec![Arc::clone(&a), Arc::clone(&b)];
        let list = PublishedList::new(Arc::from(workers.clone()));
        let registry = Arc::new(WorkerRegistry::new());
        for w in &workers {
            registry.register(Arc::clone(w)).expect("registered");
        }
        let counting = Arc::new(CountingMembers {
            inner: Arc::clone(&registry),
            standing_calls: AtomicUsize::new(0),
            facts_of_calls: AtomicUsize::new(0),
        });

        let mut rx = None;
        let feed = TestFeed::attached_to(|loads| rx = loads);
        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
        if use_registry {
            engine.set_registry(Arc::clone(&counting) as Arc<dyn Members>);
        } else {
            engine.joined(a.url());
            engine.joined(b.url());
        }
        engine.set_loads(rx.expect("feed rx"));
        let t0 = Instant::now();
        feed.publish(&HashMap::from([
            (a.url().to_owned(), rank_load(0, 0, 0, t0)),
            (b.url().to_owned(), rank_load(0, 1, 128, t0)),
        ]));
        let task = run_static(engine).await;

        counting.standing_calls.store(0, Ordering::Relaxed);
        counting.facts_of_calls.store(0, Ordering::Relaxed);

        let maker = asks(7, &list, None);
        let d_at = Instant::now();
        let mut guard = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &maker, d_at)
            .expect("direct guard decision");
        let picked = guard.take(0).expect("picked target");
        assert_eq!(picked.id, worker_id(a.as_ref()), "{tag}: must pick a");
        guard.dispatched(d_at);

        let t1 = wait_next_micro(engine, engine.clock.micros(d_at));
        feed.publish(&HashMap::from([
            (a.url().to_owned(), rank_load(1, 0, 0, t1)),
            (b.url().to_owned(), rank_load(0, 1, 128, t1)),
        ]));
        let t2 = wait_next_micro(engine, engine.clock.micros(t1));
        // Complete via DecisionGuard::completed BEFORE upkeep processes the new publication.
        guard.completed(
            &Outcome {
                served: picked.id,
                ..Outcome::reported(200, TransportClass::Ok)
            },
            t2,
        );
        drop(guard);

        assert_eq!(
            counting.standing_calls.load(Ordering::Relaxed),
            0,
            "{tag}: direct DecisionGuard::completed must not scan the registry"
        );
        assert_eq!(
            counting.facts_of_calls.load(Ordering::Relaxed),
            0,
            "{tag}: direct DecisionGuard::completed must not call Members::facts_of"
        );

        settle().await;
        let req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        assert_eq!(
            engine
                .place(&req)
                .expect("after direct guard completion")
                .worker
                .url(),
            a.url(),
            "{tag}: direct DecisionGuard::completed must credit a against the unseen snapshot"
        );
        task.abort();
    }
}

#[tokio::test]
async fn partially_indexed_reload_retains_delta_reports_for_unindexed_worker() {
    use smg_worker::test_support::WorkerMonitor;

    use super::{IncrementalSink, WaitingSample};
    use crate::{engine::in_process::membership::Members, load::SignalCells};

    let a = ready_worker("http://ended-partidx-a:8000", MODEL);
    let b = ready_worker("http://ended-partidx-b:8000", MODEL);
    let list_a = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a)).expect("registered a");

    let mut rr = PolicySpec::preset("round_robin").expect("round_robin preset");
    rr.generation = 1;
    let rr_spec = AppliedSpec::validate(&rr).expect("valid round_robin spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(rr_spec)));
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

    // Reload to least_load without running read_whole yet, then register b so only b has a told entry.
    engine
        .apply(least_load_doc(2, None, 0))
        .expect("reload to least_load");
    registry.register(Arc::clone(&b)).expect("registered b");
    engine.follow_so_far(&mut members);

    let margin = std::time::Duration::from_millis(50);
    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(128), t0);
    monitor.flush_pushed_for_test();
    let snap0 = monitor.load_snapshot();
    // Generation change triggers one full credit refresh while a still has no told entry.
    engine.tell_loads(&mut members, &mut cells, &snap0);

    let req_a = || PlaceRequest::of(MODEL, WorkerLists::Single(list_a.lent()));
    let mut first = engine.place(&req_a()).expect("first on a");
    first.sent(Side::Single);

    // Push an a-only delta while a still has no told entry.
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

    let (pub_a1, pub_a1_at, _) = snap1.scored_coverage_for(a.as_ref()).expect("a1 coverage");
    let _ = wait_next_micro(engine, engine.clock.micros(pub_a1_at));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let rank_a = (worker_id(a.as_ref()), 0);
    let done_a1 = credit_map
        .credits()
        .tally
        .load()
        .get(&rank_a)
        .map_or(0, |row| row.release_counting(0, pub_a1, delay));
    assert_eq!(
        done_a1, 1,
        "a-only delta after reload must not be skipped while a has no told entry"
    );

    // Once read_whole runs, every held worker has a told entry and subsequent deltas keep working.
    engine.follow_registry(&mut members);
    assert!(
        members
            .as_ref()
            .expect("follow")
            .joined()
            .any(|id| id == rank_a.0),
        "a must have a told entry after read_whole"
    );
    let mut second = engine.place(&req_a()).expect("second on a");
    second.sent(Side::Single);
    let t2 = wait_next_micro(engine, engine.clock.micros(Instant::now())) + margin;
    monitor.apply_pushed_load(&a, 0, &WaitingSample(2), t2);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    engine.tell_loads(&mut members, &mut cells, &snap2);
    let (pub_a2, pub_a2_at, _) = snap2.scored_coverage_for(a.as_ref()).expect("a2 coverage");
    let _ = wait_next_micro(engine, engine.clock.micros(pub_a2_at));
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let done_a2 = credit_map
        .credits()
        .tally
        .load()
        .get(&rank_a)
        .map_or(0, |row| row.release_counting(0, pub_a2, delay));
    assert_eq!(
        done_a2, 1,
        "a-only delta after read_whole must credit completion"
    );
}

#[tokio::test]
async fn direct_decision_guard_credits_after_reused_list_and_forget() {
    use crate::{engine::in_process::task::tests::asks, store::GatewayId, tracking::DecisionGuard};

    let a = ready_worker("http://ended-forget-a:8000", MODEL);
    let b = ready_worker("http://ended-forget-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let mut rx = None;
    let feed = TestFeed::attached_to(|loads| rx = loads);
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.joined(a.url());
    engine.joined(b.url());
    engine.set_loads(rx.expect("feed rx"));
    let t0 = Instant::now();
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(0, 0, 0, t0)),
        (b.url().to_owned(), rank_load(0, 1, 128, t0)),
    ]));
    let task = run_static(engine).await;

    // Warm the reused ListCell so its remembered slot bit is set before forget.
    let maker = asks(11, &list, None);
    for _ in 0..3 {
        let now = Instant::now();
        let mut g = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &maker, now)
            .expect("warmup decision");
        let picked = g.take(0).expect("picked");
        g.dispatched(now);
        g.completed(
            &Outcome {
                served: picked.id,
                ..Outcome::reported(200, TransportClass::Ok)
            },
            now,
        );
    }

    // Forget `a`, re-join it, and verify a subsequent direct guard completion still credits it.
    let epoch_before = engine.members.epoch();
    engine.forget(a.url());
    assert!(engine.members.epoch() > epoch_before);
    engine.joined(a.url());
    let d_at = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut guard = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &maker, d_at)
        .expect("post-forget decision");
    let picked = guard.take(0).expect("picked a");
    assert_eq!(picked.id, worker_id(a.as_ref()));
    assert!(
        list.lent()
            .cell
            .first_under(engine.document.load().applied)
            .expect("cached pool members")
            .remembered
            .contains(engine.members.epoch(), picked.position as usize),
        "remembered slot fast path must resume at the new removal epoch after forget"
    );
    guard.dispatched(d_at);

    let t1 = wait_next_micro(engine, engine.clock.micros(d_at));
    feed.publish(&HashMap::from([
        (a.url().to_owned(), rank_load(1, 0, 0, t1)),
        (b.url().to_owned(), rank_load(0, 1, 128, t1)),
    ]));
    let t2 = wait_next_micro(engine, engine.clock.micros(t1));
    guard.completed(
        &Outcome {
            served: picked.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t2,
    );
    drop(guard);

    settle().await;
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    assert_eq!(
        engine
            .place(&req)
            .expect("after post-forget completion")
            .worker
            .url(),
        a.url(),
        "direct guard completion after forget must still re-remember and credit the picked worker"
    );
    task.abort();
}

#[tokio::test]
async fn delayed_decision_on_stale_list_does_not_overwrite_replacement_handle() {
    use std::time::Duration;

    use smg_worker::test_support::WorkerMonitor;

    use super::{IncrementalSink, WaitingSample};
    use crate::{
        engine::in_process::{membership::Members, task::tests::asks},
        store::GatewayId,
        tracking::DecisionGuard,
    };

    let a_old = ready_worker("http://ended-stale-a:8000", MODEL);
    let b = ready_worker("http://ended-stale-b:8000", MODEL);
    let old_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_old), Arc::clone(&b)]));
    let registry = Arc::new(WorkerRegistry::new());
    let a_object = registry.register(Arc::clone(&a_old)).expect("reg a_old");
    registry.register(Arc::clone(&b)).expect("reg b");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    engine.set_loads(monitor.subscribe());
    let task = run_static(engine).await;

    let margin = Duration::from_millis(20);
    let t0 = Instant::now() + margin;
    monitor.apply_pushed_load(&a_old, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10_000), t0);
    monitor.flush_pushed_for_test();
    settle().await;

    // Warm `old_list` once so a second decision on it exercises stale-list remembering.
    let old_maker = asks(13, &old_list, None);
    let w_at = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut warm = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker, w_at)
        .expect("warm decision");
    let warm_pick = warm.take(0).expect("warm pick");
    warm.dispatched(w_at);
    warm.completed(
        &Outcome {
            served: warm_pick.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        w_at,
    );
    drop(warm);

    // Replace `a_old` at the same URL with `a_new`, keeping `old_list` alive.
    let a_new = ready_worker("http://ended-stale-a:8000", MODEL);
    assert!(registry.replace(&a_object, Arc::clone(&a_new)));
    settle().await;
    let new_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_new), Arc::clone(&b)]));
    let only_a = [worker_id(b.as_ref())];
    let only_b = [worker_id(a_old.as_ref())];
    let mut new_maker = asks(14, &new_list, None);
    new_maker.request.facts.tried = &only_a;

    let t_rep = Instant::now() + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(0), t_rep);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10_000), t_rep);
    monitor.flush_pushed_for_test();
    settle().await;

    let d_at = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut guard_a = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &new_maker, d_at)
        .expect("replacement decision");
    let picked_a = guard_a.take(0).expect("picked a_new");
    assert_eq!(picked_a.id, worker_id(a_new.as_ref()));
    guard_a.dispatched(d_at);

    // Delayed second decision on `old_list` selects `b`; it must not clobber `a_new`.
    let mut old_maker_b = asks(15, &old_list, None);
    old_maker_b.request.facts.tried = &only_b;
    let b_at = wait_next_micro(engine, engine.clock.micros(d_at));
    let mut guard_b = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker_b, b_at)
        .expect("stale decision");
    let picked_b = guard_b.take(0).expect("picked b");
    assert_eq!(picked_b.id, worker_id(b.as_ref()));
    guard_b.dispatched(b_at);
    guard_b.completed(
        &Outcome {
            served: picked_b.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        b_at,
    );
    drop(guard_b);

    // Keep the covering report for `a_new` strictly unseen before direct-guard completion.
    task.abort();
    let t1 = wait_next_micro(engine, engine.clock.micros(b_at)) + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(256), t1);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let (pub_a, pub_a_at, _) = snap
        .scored_coverage_for(a_new.as_ref())
        .expect("a_new coverage");
    let t2 = wait_next_micro(engine, engine.clock.micros(pub_a_at));
    guard_a.completed(
        &Outcome {
            served: picked_a.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t2,
    );
    drop(guard_a);

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let done = credit_map
        .credits()
        .tally
        .load()
        .get(&(worker_id(a_new.as_ref()), 0))
        .map_or(0, |row| row.release_counting(0, pub_a, delay));
    assert_eq!(
        done, 1,
        "delayed decision on stale list selecting b must not lose credit for replacement a_new"
    );

    // Even a stale decision selecting `a_old` itself must leave the live registry binding intact.
    let epoch_before = engine.members.epoch();
    engine.forget("http://ended-stale-unrelated:8000");
    assert!(
        engine.members.epoch() > epoch_before,
        "forgetting an unrelated address must advance the removal epoch"
    );
    let mut old_maker_a = asks(16, &old_list, None);
    old_maker_a.request.facts.tried = &only_a;
    let stale_a_at = wait_next_micro(engine, engine.clock.micros(t2));
    let mut stale_a =
        DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker_a, stale_a_at)
            .expect("stale a_old decision");
    assert_eq!(
        stale_a.take(0).expect("picked a_old").id,
        worker_id(a_old.as_ref())
    );
    drop(stale_a);
    assert!(
        old_list
            .lent()
            .cell
            .first_under(engine.document.load().applied)
            .expect("cached old_list members")
            .remembered
            .contains(engine.members.epoch(), 0),
        "stale pick at bumped epoch must reach Handed::remember and remark slot 0"
    );
    let bound = engine
        .members
        .object_of(worker_id(a_new.as_ref()))
        .expect("a_new remains bound");
    assert!(
        Arc::ptr_eq(&bound, &a_new),
        "stale list pick must not replace live registry-owned worker binding"
    );
}

#[tokio::test]
async fn manual_host_preserves_completion_credit_across_non_counting_reload() {
    use std::sync::atomic::Ordering;

    let a = ready_worker("http://ended-reload-manual-a:8000", MODEL);
    let b = ready_worker("http://ended-reload-manual-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 0))));
    engine.joined(a.url());
    engine.joined(b.url());
    engine.set_loads(rx);
    let task = run_static(engine).await;

    let t0 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 0, 0, 0, t0), (1, 0, 1, 128, t0)],
    ));
    settle().await;

    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let _ = wait_next_micro(engine, engine.clock.micros(t0));
    let mut first = engine.place(&req()).expect("initial least_load pick");
    assert_eq!(first.worker.url(), a.url());
    first.sent(Side::Single);

    // Reload to least-cost (same send settings, non-counting), keep a covering report, then restore.
    engine
        .apply(least_cost_doc(2))
        .expect("reload to least-cost");
    let t1 = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    tx.send_replace(single_snap(
        &workers,
        &[(0, 1, 0, 0, t1), (1, 0, 1, 128, t1)],
    ));
    settle().await;
    let kept_watermark = engine.loads.latest_sample.load(Ordering::Acquire);

    engine
        .apply(least_load_doc(3, None, 0))
        .expect("restore least_load");
    let _ = wait_next_micro(engine, engine.clock.micros(t1));
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    assert_eq!(
        engine
            .place(&req())
            .expect("pick after restoring least_load")
            .worker
            .url(),
        a.url(),
        "manual host must preserve completion credit across non-counting policy reload"
    );
    assert!(
        kept_watermark >= engine.clock.micros(t1),
        "kept snapshot under non-counting policy must advance latest_sample watermark"
    );
    task.abort();
}

#[test]
fn post_pick_workers_panic_does_not_escape_or_leak_lease() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use serde_json::json;

    use crate::{
        engine::{
            decision_engine::{Request, RequestMaker},
            in_process::LendsLists,
            view::{Constraints, Phase},
        },
        stages::registry::StageRegistry,
        store::GatewayId,
        tracking::DecisionGuard,
    };

    struct PanicAfterDecision<'a> {
        request: Request<'a>,
        list: &'a PublishedList,
        decode: Option<(&'a PublishedList, &'a PartnerClasses)>,
        made: AtomicBool,
        workers_after_make: AtomicUsize,
        panic_after: usize,
    }

    impl RequestMaker for PanicAfterDecision<'_> {
        fn model(&self) -> &str {
            self.request.facts.model
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.made.store(true, Ordering::Relaxed);
            self.request
        }
    }

    impl LendsLists for PanicAfterDecision<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            if self.made.load(Ordering::Relaxed)
                && self.workers_after_make.fetch_add(1, Ordering::Relaxed) >= self.panic_after
            {
                panic!("post-pick workers lookup must not run after lease issuance");
            }
            match self.decode {
                Some((decode, classes)) => WorkerLists::Pair(PairLists::of(
                    self.list.lent(),
                    decode.lent(),
                    classes,
                    &OpenPair,
                )),
                None => WorkerLists::Single(self.list.lent()),
            }
        }
    }

    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = 1;
    let admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
        }
    }))
    .expect("admission");
    doc.admissions.insert("one".to_owned(), admission);
    doc.bindings[0].admission = Some("one".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid admitted spec");
    let engine = InProcess::new(spec);

    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    let a = ready_worker("http://ended-panic-a:8000", MODEL);
    let list = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));
    let maker = PanicAfterDecision {
        request: Request::of(b"r1", facts),
        list: &list,
        decode: None,
        made: AtomicBool::new(false),
        workers_after_make: AtomicUsize::new(0),
        panic_after: 1,
    };
    let now = Instant::now();
    let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &maker, now)
        .expect("single decision must not panic after lease issuance");
    assert!(guard.take(0).is_some(), "first decision picks worker");
    drop(guard);

    let follow = PanicAfterDecision {
        request: Request::of(b"r2", facts),
        list: &list,
        decode: None,
        made: AtomicBool::new(false),
        workers_after_make: AtomicUsize::new(0),
        panic_after: 1,
    };
    let mut next = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &follow, now)
        .expect("lease released cleanly");
    assert!(
        next.take(0).is_some(),
        "released 1-slot lease must admit the next request"
    );
    drop(next);

    // Pair prefill (`decide_at`) and deferred decode (`decode_decided`) must reuse decision lists.
    let mut pair_doc = PolicySpec::pair_presets("least_load", "least_load").expect("pair preset");
    pair_doc.generation = 1;
    let pair_engine = InProcess::new(AppliedSpec::validate(&pair_doc).expect("valid pair spec"));
    let prefill = ready_worker("http://ended-panic-prefill:8000", MODEL);
    let decode = ready_worker("http://ended-panic-decode:8000", MODEL);
    let prefill_list = PublishedList::new(Arc::from(vec![Arc::clone(&prefill)]));
    let decode_list = PublishedList::new(Arc::from(vec![Arc::clone(&decode)]));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let mut prefill_req = Request::of(b"r3", facts);
    prefill_req.facts.phase = Phase::Prefill;
    prefill_req.constraints = Constraints {
        decode_later: true,
        ..Constraints::default()
    };
    let pair_maker = PanicAfterDecision {
        request: prefill_req,
        list: &prefill_list,
        decode: Some((&decode_list, &classes)),
        made: AtomicBool::new(false),
        workers_after_make: AtomicUsize::new(0),
        panic_after: 2,
    };
    let mut pair_guard =
        DecisionGuard::decide_under(&pair_engine, GatewayId::LOCAL, &pair_maker, now)
            .expect("prefill decision");
    assert!(pair_guard.take(0).is_some());
    pair_guard.dispatched(now);
    let mut decode_req = Request::of(b"r3", facts);
    decode_req.facts.phase = Phase::Decode;
    let decode_maker = PanicAfterDecision {
        request: decode_req,
        list: &prefill_list,
        decode: Some((&decode_list, &classes)),
        made: AtomicBool::new(false),
        workers_after_make: AtomicUsize::new(0),
        panic_after: 1,
    };
    let decode_decision = pair_guard
        .decide_decode_under(&decode_maker, now)
        .expect("decode decision must not panic after lease issuance");
    assert!(decode_decision.pick().is_some());
}

#[test]
fn manual_host_stale_list_displacement_heals_replacement_binding() {
    use crate::{engine::in_process::task::tests::asks, store::GatewayId, tracking::DecisionGuard};

    let a_old = ready_worker("http://ended-manual-displace-a:8000", MODEL);
    let a_new = ready_worker("http://ended-manual-displace-a:8000", MODEL);
    let b = ready_worker("http://ended-manual-displace-b:8000", MODEL);
    let id = worker_id(a_new.as_ref());
    assert_eq!(id, worker_id(a_old.as_ref()));

    let old_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_old), Arc::clone(&b)]));
    let new_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_new), Arc::clone(&b)]));
    let engine = InProcess::new(least_load_doc(1, None, 1));
    engine.joined(a_old.url());
    engine.joined(b.url());

    engine.forget(a_old.url());
    engine.joined(a_new.url());

    let only_a = [worker_id(b.as_ref())];
    let decide_a = |list: &PublishedList, seed: u64| {
        let mut maker = asks(seed, list, None);
        maker.request.facts.tried = &only_a;
        let now = Instant::now();
        let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &maker, now)
            .expect("decision picks a");
        assert_eq!(guard.take(0).expect("picked a").id, id);
        drop(guard);
    };

    decide_a(&new_list, 1);
    assert!(Arc::ptr_eq(
        &engine.members.object_of(id).expect("bound to a_new"),
        &a_new
    ));

    decide_a(&old_list, 2);
    assert!(Arc::ptr_eq(
        &engine.members.object_of(id).expect("displaced to a_old"),
        &a_old
    ));

    decide_a(&new_list, 3);
    assert!(
        Arc::ptr_eq(
            &engine.members.object_of(id).expect("healed to a_new"),
            &a_new
        ),
        "replacement list must rebind id to a_new after stale-list Picked displacement"
    );

    decide_a(&new_list, 4);
    assert!(
        new_list
            .lent()
            .cell
            .first_under(engine.document.load().applied)
            .expect("cached pool members")
            .remembered
            .contains(engine.members.epoch(), 0),
        "replacement list must resume remembered-slot fast path after healing"
    );
}

#[tokio::test(start_paused = true)]
async fn paused_clock_guard_keeping_end_credits_after_unstamped_test_feed_publish() {
    use std::time::Duration;

    use crate::engine::in_process::membership::Members;

    let a = ready_worker("http://ended-paused-a:8000", MODEL);
    let b = ready_worker("http://ended-paused-b:8000", MODEL);
    let workers = vec![Arc::clone(&a), Arc::clone(&b)];
    let list = PublishedList::new(Arc::from(workers.clone()));
    let registry = Arc::new(WorkerRegistry::new());
    for worker in &workers {
        registry.register(Arc::clone(worker)).expect("registered");
    }
    let mut rx = None;
    let feed = TestFeed::attached_to(|loads| rx = loads);
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 0))));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    engine.set_loads(rx.expect("feed rx"));
    let task = run_static(engine).await;

    let unstamped = |running, waiting, waiting_tokens| WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            num_waiting_uncached_tokens: waiting_tokens,
            ..Default::default()
        }],
        ..Default::default()
    };

    feed.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(0, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;

    // 1. Unleased `guard_keeping_end` path (`Kept::Send`).
    let req = || PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
    let placed = Placed::try_from(engine.place(&req()).expect("places a")).expect("single");
    assert_eq!(placed.worker().url(), a.url());
    let guard = placed.guard_keeping_end(None);

    tokio::time::advance(Duration::from_secs(1)).await;
    feed.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(1, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;
    assert_eq!(
        engine.place(&req()).expect("busy pick").worker.url(),
        b.url(),
        "b must win while a is running"
    );

    tokio::time::advance(Duration::from_secs(1)).await;
    drop(guard);
    placed.ended(200, || true);
    assert_eq!(
        engine
            .place(&req())
            .expect("after unleased completion")
            .worker
            .url(),
        a.url(),
        "paused-clock unleased completion credit must apply against unstamped TestFeed publication"
    );

    // 2. Direct `Placement::sent` + `Placement::ended` path after virtual time advances.
    tokio::time::advance(Duration::from_secs(1)).await;
    feed.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(0, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;
    let mut direct = engine.place(&req()).expect("places direct");
    assert_eq!(direct.worker.url(), a.url());
    direct.sent(Side::Single);

    tokio::time::advance(Duration::from_secs(1)).await;
    feed.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(1, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;

    tokio::time::advance(Duration::from_secs(1)).await;
    direct.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        engine
            .place(&req())
            .expect("after direct completion")
            .worker
            .url(),
        a.url(),
        "paused-clock direct Placement completion credit must apply against unstamped publication"
    );
    task.abort();

    // 3. Leased `guard_keeping_end` (`Told` / `SideEnd::reported`) path.
    let mut rx2 = None;
    let feed2 = TestFeed::attached_to(|loads| rx2 = loads);
    let leased: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    leased.set_registry(registry);
    leased.set_loads(rx2.expect("feed2 rx"));
    let task2 = run_static(leased).await;

    feed2.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(0, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;
    let placed2 = Placed::try_from(leased.place(&req()).expect("leased places a")).expect("single");
    assert_eq!(placed2.worker().url(), a.url());
    let guard2 = placed2.guard_keeping_end(None);

    tokio::time::advance(Duration::from_secs(1)).await;
    feed2.publish(&HashMap::from([
        (a.url().to_owned(), unstamped(1, 0, 0)),
        (b.url().to_owned(), unstamped(0, 1, 128)),
    ]));
    settle().await;

    tokio::time::advance(Duration::from_secs(1)).await;
    RequestEnd::of(&guard2).report(200, || true);
    drop((guard2, placed2));
    assert_eq!(
        leased
            .place(&req())
            .expect("after leased completion")
            .worker
            .url(),
        a.url(),
        "paused-clock leased completion credit must apply against unstamped TestFeed publication"
    );
    task2.abort();
}

#[tokio::test]
async fn manual_host_repeated_stale_pick_does_not_drop_direct_guard_credit() {
    use std::time::Duration;

    use smg_worker::test_support::WorkerMonitor;

    use super::{IncrementalSink, WaitingSample};
    use crate::{engine::in_process::task::tests::asks, store::GatewayId, tracking::DecisionGuard};

    let a_old = ready_worker("http://ended-manual-repeat-a:8000", MODEL);
    let a_new = ready_worker("http://ended-manual-repeat-a:8000", MODEL);
    let b = ready_worker("http://ended-manual-repeat-b:8000", MODEL);
    let id = worker_id(a_new.as_ref());
    assert_eq!(id, worker_id(a_old.as_ref()));

    let old_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_old), Arc::clone(&b)]));
    let new_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_new), Arc::clone(&b)]));

    // Registry feeds source-bound reports through WorkerMonitor; engine remains a manual host.
    let registry = Arc::new(WorkerRegistry::new());
    let a_object = registry.register(Arc::clone(&a_old)).expect("reg a_old");
    registry.register(Arc::clone(&b)).expect("reg b");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.joined(a_old.url());
    engine.joined(b.url());
    engine.set_loads(monitor.subscribe());
    let task = run_static(engine).await;

    let margin = Duration::from_millis(20);
    let t0 = Instant::now() + margin;
    monitor.apply_pushed_load(&a_old, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10_000), t0);
    monitor.flush_pushed_for_test();
    settle().await;

    engine.forget(a_old.url());
    engine.joined(a_new.url());
    assert!(registry.replace(&a_object, Arc::clone(&a_new)));

    let t_rep = Instant::now() + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(0), t_rep);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10_000), t_rep);
    monitor.flush_pushed_for_test();
    settle().await;

    let only_a = [worker_id(b.as_ref())];

    let mut old_maker1 = asks(21, &old_list, None);
    old_maker1.request.facts.tried = &only_a;
    let p1_at = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut warm_old = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker1, p1_at)
        .expect("first stale pick");
    assert_eq!(warm_old.take(0).expect("picked a_old").id, id);
    drop(warm_old);

    let mut new_maker = asks(22, &new_list, None);
    new_maker.request.facts.tried = &only_a;
    let d_at = wait_next_micro(engine, engine.clock.micros(p1_at));
    let mut guard_a = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &new_maker, d_at)
        .expect("replacement direct guard");
    let picked_a = guard_a.take(0).expect("picked a_new");
    assert_eq!(picked_a.id, id);
    guard_a.dispatched(d_at);

    let mut old_maker2 = asks(23, &old_list, None);
    old_maker2.request.facts.tried = &only_a;
    let s_at = wait_next_micro(engine, engine.clock.micros(d_at));
    let mut stale_again = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker2, s_at)
        .expect("second stale pick");
    assert_eq!(stale_again.take(0).expect("picked a_old again").id, id);
    drop(stale_again);
    assert!(
        Arc::ptr_eq(
            &engine.members.object_of(id).expect("displaced to a_old"),
            &a_old
        ),
        "second stale pick overwrites shared manual-host binding to a_old"
    );

    task.abort();
    let t1 = wait_next_micro(engine, engine.clock.micros(s_at)) + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(256), t1);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let (pub_a, pub_a_at, _) = snap
        .scored_coverage_for(a_new.as_ref())
        .expect("a_new source-bound coverage");
    let t2 = wait_next_micro(engine, engine.clock.micros(pub_a_at));
    guard_a.completed(
        &Outcome {
            served: picked_a.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t2,
    );
    drop(guard_a);

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let done = credit_map
        .credits()
        .tally
        .load()
        .get(&(id, 0))
        .map_or(0, |row| row.release_counting(0, pub_a, delay));
    assert_eq!(
        done, 1,
        "direct guard dispatched to a_new must credit source-bound report after repeated stale pick"
    );

    // Converse: a direct guard dispatched to a_old must not credit a_new's source-bound report.
    let mut old_maker3 = asks(24, &old_list, None);
    old_maker3.request.facts.tried = &only_a;
    let d_old = wait_next_micro(engine, engine.clock.micros(t2));
    let mut guard_old = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker3, d_old)
        .expect("stale direct guard");
    let picked_old = guard_old.take(0).expect("picked a_old");
    guard_old.dispatched(d_old);

    let mut new_maker2 = asks(25, &new_list, None);
    new_maker2.request.facts.tried = &only_a;
    let heal_at = wait_next_micro(engine, engine.clock.micros(d_old));
    let mut heal = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &new_maker2, heal_at)
        .expect("heal binding to a_new");
    assert_eq!(heal.take(0).expect("picked a_new").id, id);
    drop(heal);
    assert!(Arc::ptr_eq(
        &engine.members.object_of(id).expect("healed to a_new"),
        &a_new
    ));

    let t3 = wait_next_micro(engine, engine.clock.micros(heal_at)) + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(512), t3);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let (pub_a2, pub_a2_at, _) = snap2
        .scored_coverage_for(a_new.as_ref())
        .expect("second a_new source-bound coverage");
    let t4 = wait_next_micro(engine, engine.clock.micros(pub_a2_at));
    guard_old.completed(
        &Outcome {
            served: picked_old.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t4,
    );
    drop(guard_old);
    let done_old = credit_map
        .credits()
        .tally
        .load()
        .get(&(id, 0))
        .map_or(0, |row| row.release_counting(0, pub_a2, delay));
    assert_eq!(
        done_old, 0,
        "direct guard dispatched to a_old must not credit a_new's source-bound report"
    );
}

#[tokio::test(start_paused = true)]
async fn paused_clock_completion_reopens_sent_requests_capacity_after_joined() {
    use std::time::Duration;

    use serde_json::json;

    use crate::{
        engine::Unplaced, stages::registry::StageRegistry, tracking::lease::ReleaseReason,
    };

    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = 1;
    let admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
        }
    }))
    .expect("admission");
    doc.admissions.insert("one".to_owned(), admission);
    doc.bindings[0].admission = Some("one".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid admitted spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));

    let a = ready_worker("http://ended-paused-limit-a:8000", MODEL);
    let list = PublishedList::new(Arc::from(vec![Arc::clone(&a)]));

    tokio::time::advance(Duration::from_secs(2)).await;
    engine.joined(a.url());
    tokio::time::advance(Duration::from_secs(1)).await;

    let req = || {
        let mut r = PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()));
        r.priority = -100;
        r
    };
    let mut first = engine.place(&req()).expect("first request admitted");
    first.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) = engine.place(&req()) else {
        panic!("sent.requests limit of 1 must hold a second concurrent request");
    };
    engine.give_up(ticket, ReleaseReason::Abandoned);

    tokio::time::advance(Duration::from_secs(1)).await;
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);

    let second = engine.place(&req());
    assert!(
        second.is_ok(),
        "paused-clock completion must reopen sent.requests capacity without another report, got {second:?}"
    );
    let mut second = second.expect("second admitted");
    second.sent(Side::Single);
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(second);
}

#[test]
fn alternating_manual_host_lists_above_slot_63_reset_remembered_words_in_o1() {
    use crate::{
        engine::in_process::{task::tests::asks, RememberedSlots},
        store::GatewayId,
        tracking::DecisionGuard,
    };

    const TARGET_SLOT: usize = 65;
    const LIST_LEN: usize = 70;

    let a_old = ready_worker("http://ended-alt-slot65-a:8000", MODEL);
    let a_new = ready_worker("http://ended-alt-slot65-a:8000", MODEL);
    let id = worker_id(a_new.as_ref());
    let build_list = |slot65: &Arc<dyn Worker>, prefix: &str| {
        let workers: Vec<Arc<dyn Worker>> = (0..LIST_LEN)
            .map(|i| {
                if i == TARGET_SLOT {
                    Arc::clone(slot65)
                } else {
                    let w = ready_worker(&format!("http://{prefix}-{i}:8000"), MODEL);
                    w.set_status(WorkerStatus::NotReady);
                    w
                }
            })
            .collect();
        PublishedList::new(Arc::from(workers))
    };
    let old_list = build_list(&a_old, "ended-alt-old");
    let new_list = build_list(&a_new, "ended-alt-new");
    let engine = InProcess::new(least_load_doc(1, None, 1));
    engine.joined(a_old.url());

    let pick_slot = |list: &PublishedList, seed: u64| {
        let maker = asks(seed, list, None);
        let now = Instant::now();
        let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &maker, now)
            .expect("decision picks slot 65");
        let picked = guard.take(0).expect("target");
        assert_eq!((picked.position as usize, picked.id), (TARGET_SLOT, id));
        drop(guard);
    };

    // Verify per-switch invalidation work is O(1) independent of bitmap length past slot 63.
    const SMALL_LEN: usize = 128;
    const LARGE_LEN: usize = 64 * 8_192;
    const SWITCHES: u64 = 4_000;

    let small = RememberedSlots::default();
    let large = RememberedSlots::default();
    small.mark(1, TARGET_SLOT, SMALL_LEN);
    large.mark(1, TARGET_SLOT, LARGE_LEN);
    large.mark(1, 128, LARGE_LEN);
    assert!(large.contains(1, 128));

    let t_small = Instant::now();
    for epoch in 2..2 + SWITCHES {
        small.mark(epoch, TARGET_SLOT, SMALL_LEN);
    }
    let small_ns = t_small.elapsed().as_nanos();

    let t_large = Instant::now();
    for epoch in 2..2 + SWITCHES {
        large.mark(epoch, TARGET_SLOT, LARGE_LEN);
    }
    let large_ns = t_large.elapsed().as_nanos();

    assert!(large.contains(1 + SWITCHES, TARGET_SLOT));
    assert!(
        !large.contains(1 + SWITCHES, 128),
        "stale words must not read true after epoch advances"
    );
    assert!(
        large_ns <= small_ns.saturating_mul(20).max(5_000_000),
        "RememberedSlots invalidation must be O(1) per switch, not O(len/64): small={small_ns}ns large={large_ns}ns"
    );

    pick_slot(&old_list, 1);
    pick_slot(&new_list, 2);
    for round in 0..20u64 {
        let (active, other) = if round % 2 == 0 {
            (&old_list, &new_list)
        } else {
            (&new_list, &old_list)
        };
        let before = engine.members.epoch();
        pick_slot(active, 10 + round);
        let after = engine.members.epoch();
        assert!(after > before, "alternating manual-host picks bump epoch");
        let active_slots = &active
            .lent()
            .cell
            .first_under(engine.document.load().applied)
            .expect("cached active")
            .remembered;
        let other_slots = &other
            .lent()
            .cell
            .first_under(engine.document.load().applied)
            .expect("cached other")
            .remembered;
        assert!(active_slots.contains(after, TARGET_SLOT));
        assert!(!active_slots.contains(after, 0));
        assert!(!other_slots.contains(after, TARGET_SLOT));
    }
}

#[tokio::test]
async fn stale_lease_after_same_id_replacement_does_not_discount_replacement_report_with_upkeep() {
    use std::time::Duration;

    use smg_worker::test_support::WorkerMonitor;

    use super::{IncrementalSink, WaitingSample};
    use crate::{
        engine::in_process::{membership::Members, task::tests::asks},
        store::GatewayId,
        tracking::DecisionGuard,
    };

    let a_old = ready_worker("http://ended-sameid-replace-a:8000", MODEL);
    let a_new = ready_worker("http://ended-sameid-replace-a:8000", MODEL);
    let b = ready_worker("http://ended-sameid-replace-b:8000", MODEL);
    let id = worker_id(a_new.as_ref());
    assert_eq!(id, worker_id(a_old.as_ref()));

    let old_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_old), Arc::clone(&b)]));
    let old_only = PublishedList::new(Arc::from(vec![Arc::clone(&a_old)]));
    let new_list = PublishedList::new(Arc::from(vec![Arc::clone(&a_new), Arc::clone(&b)]));

    let registry = Arc::new(WorkerRegistry::new());
    let a_obj = registry.register(Arc::clone(&a_old)).expect("reg a_old");
    registry.register(Arc::clone(&b)).expect("reg b");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn Members>);
    engine.set_loads(monitor.subscribe());
    let task = run_static(engine).await;

    let margin = Duration::from_millis(20);
    let t0 = Instant::now() + margin;
    monitor.apply_pushed_load(&a_old, 0, &WaitingSample(0), t0);
    monitor.apply_pushed_load(&b, 0, &WaitingSample(10_000), t0);
    monitor.flush_pushed_for_test();
    settle().await;

    assert!(registry.replace(&a_obj, Arc::clone(&a_new)));
    settle().await;

    let only_a = [worker_id(b.as_ref())];
    let mut old_maker = asks(31, &old_list, None);
    old_maker.request.facts.tried = &only_a;
    let d_old = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut guard_old = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &old_maker, d_old)
        .expect("stale direct lease");
    let picked_old = guard_old.take(0).expect("picked a_old");
    assert_eq!(picked_old.id, id);
    guard_old.dispatched(d_old);

    let mut stale_placed = engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(old_only.lent()),
        ))
        .expect("stale placement");
    stale_placed.sent(Side::Single);

    let mut new_maker = asks(32, &new_list, None);
    new_maker.request.facts.tried = &only_a;
    let d_new = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut guard_new = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &new_maker, d_new)
        .expect("live replacement direct lease");
    let picked_new = guard_new.take(0).expect("picked a_new");
    assert_eq!(picked_new.id, id);
    guard_new.dispatched(d_new);

    // Upkeep tells a_new's complete post-send report to the shared (id, 0) credit row.
    let t1 = wait_next_micro(engine, engine.clock.micros(d_new)) + margin;
    monitor.apply_pushed_load(&a_new, 0, &WaitingSample(256), t1);
    monitor.flush_pushed_for_test();
    settle().await;

    let snap = monitor.load_snapshot();
    let (pub_new, pub_new_at, _) = snap
        .scored_coverage_for(a_new.as_ref())
        .expect("a_new source-bound coverage");
    assert!(snap.scored_coverage_for(a_old.as_ref()).is_none());
    let t_end = wait_next_micro(engine, engine.clock.micros(pub_new_at));

    guard_old.completed(
        &Outcome {
            served: picked_old.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t_end,
    );
    drop(guard_old);
    stale_placed.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(stale_placed);

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let done_stale = credit_map
        .credits()
        .tally
        .load()
        .get(&(id, 0))
        .map_or(0, |row| row.release_counting(0, pub_new, delay));
    assert_eq!(
        done_stale, 0,
        "stale handles from replaced worker must not discount replacement report after upkeep"
    );

    guard_new.completed(
        &Outcome {
            served: picked_new.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t_end,
    );
    drop(guard_new);
    let done_live = credit_map
        .credits()
        .tally
        .load()
        .get(&(id, 0))
        .map_or(0, |row| row.release_counting(0, pub_new, delay));
    assert_eq!(
        done_live, 1,
        "live lease on replacement worker must still credit its own report"
    );
    task.abort();
}

#[tokio::test]
async fn load_source_wrapping_host_catches_up_before_upkeep_tells_report() {
    use std::{
        ptr,
        sync::{atomic::AtomicUsize, Weak},
        time::Duration,
    };

    use parking_lot::Mutex;
    use smg_worker::{
        registry::{event::WorkerEvent, WorkerId as ObjectId},
        test_support::{counting_url_reads, WorkerMonitor},
    };
    use tokio::sync::broadcast::Receiver;

    use super::{IncrementalSink, WaitingSample};
    use crate::{
        engine::in_process::{membership::Members, task::tests::asks},
        store::GatewayId,
        tracking::DecisionGuard,
    };

    type LentPair = (Weak<dyn Worker>, Weak<dyn Worker>);

    struct LendsHost {
        registry: Arc<WorkerRegistry>,
        lent: Mutex<Vec<LentPair>>,
    }

    impl LendsHost {
        fn lend(&self, worker: &Arc<dyn Worker>) -> Arc<dyn Worker> {
            let lent = counting_url_reads(Arc::clone(worker), Arc::new(AtomicUsize::new(0)));
            self.lent
                .lock()
                .push((Arc::downgrade(&lent), Arc::downgrade(worker)));
            lent
        }
    }

    impl Members for LendsHost {
        fn events(&self) -> Receiver<WorkerEvent> {
            Members::events(&*self.registry)
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, worker)| (id, self.lend(&worker)))
                .collect()
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            Some(self.registry.get(id).map(|worker| self.lend(&worker)))
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            self.lent
                .lock()
                .iter()
                .rev()
                .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
                .map(|(_, canonical)| canonical.upgrade())
        }
    }

    let a_canon = ready_worker("http://ended-lends-catchup-a:8000", MODEL);
    let id = worker_id(a_canon.as_ref());
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&a_canon)).expect("reg a");
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        Arc::new(IncrementalSink),
        60,
        false,
        false,
    ));
    let host = Arc::new(LendsHost {
        registry: Arc::clone(&registry),
        lent: Mutex::default(),
    });

    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
    engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
    engine.set_loads(monitor.subscribe());
    let task = run_static(engine).await;

    let margin = Duration::from_millis(20);
    let t0 = Instant::now() + margin;
    monitor.apply_pushed_load(&a_canon, 0, &WaitingSample(0), t0);
    monitor.flush_pushed_for_test();
    settle().await;

    let w_a = host.lend(&a_canon);
    let wrapped_list = PublishedList::new(Arc::from(vec![Arc::clone(&w_a)]));

    let mut placed = engine
        .place(&PlaceRequest::of(
            MODEL,
            WorkerLists::Single(wrapped_list.lent()),
        ))
        .expect("placed on wrapped");
    placed.sent(Side::Single);

    let maker = asks(41, &wrapped_list, None);
    let d_at = wait_next_micro(engine, engine.clock.micros(Instant::now()));
    let mut guard = DecisionGuard::decide_under(engine, GatewayId::LOCAL, &maker, d_at)
        .expect("leased on wrapped");
    let picked = guard.take(0).expect("picked wrapped");
    assert_eq!(picked.id, id);
    guard.dispatched(d_at);

    // Stop upkeep before publishing so completion-time catch-up must resolve load_source.
    task.abort();
    let t1 = wait_next_micro(engine, engine.clock.micros(d_at)) + margin;
    monitor.apply_pushed_load(&a_canon, 0, &WaitingSample(256), t1);
    monitor.flush_pushed_for_test();

    let snap = monitor.load_snapshot();
    let (pub1, pub1_at, _) = snap
        .scored_coverage_for(a_canon.as_ref())
        .expect("canonical coverage");
    assert!(snap.scored_coverage_for(w_a.as_ref()).is_none());
    let t_end = wait_next_micro(engine, engine.clock.micros(pub1_at));

    let (credit_map, delay) = engine
        .standing_spec()
        .engine()
        .counting_ended()
        .next()
        .expect("least_load counts ended");
    let done_now = || {
        credit_map
            .credits()
            .tally
            .load()
            .get(&(id, 0))
            .map_or(0, |row| row.release_counting(0, pub1, delay))
    };

    placed.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(placed);
    assert_eq!(
        done_now(),
        1,
        "load_source wrapping host must catch up before upkeep on unleased completion"
    );

    guard.completed(
        &Outcome {
            served: picked.id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
        t_end,
    );
    drop(guard);
    assert_eq!(
        done_now(),
        2,
        "load_source wrapping host must catch up before upkeep on leased completion"
    );
}

#[tokio::test]
async fn panicking_reacquired_worker_drop_in_tell_loads_is_contained_on_delta_and_full_paths() {
    use std::{
        ptr,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Weak,
        },
        time::Duration,
    };

    use parking_lot::Mutex;
    use smg_worker::{
        identity::basic::RequestCompletionSink,
        registry::{event::WorkerEvent, WorkerId as ObjectId},
        test_support::WorkerMonitor,
    };
    use tokio::sync::broadcast::Receiver;

    use super::{IncrementalSink, WaitingSample};
    use crate::engine::in_process::membership::Members;

    #[derive(Debug)]
    struct DropsLoudly {
        armed: Arc<AtomicBool>,
        fired: Arc<AtomicUsize>,
    }

    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            if self.armed.load(Ordering::SeqCst) {
                self.fired.fetch_add(1, Ordering::SeqCst);
                panic!("temporary wrapper destructor panic");
            }
        }
    }

    type LentPair = (Weak<dyn Worker>, Weak<dyn Worker>);

    struct PanickingDropHost {
        registry: Arc<WorkerRegistry>,
        lent: Mutex<Vec<LentPair>>,
        indexed: bool,
        url_indexed: bool,
        panic_url: String,
        armed: Arc<AtomicBool>,
        fired: Arc<AtomicUsize>,
    }

    impl PanickingDropHost {
        fn lend(&self, canonical: &Arc<dyn Worker>) -> Arc<dyn Worker> {
            let temp = ready_worker(canonical.url(), MODEL);
            if canonical.url() == self.panic_url {
                temp.set_completion_sink(Some(Arc::new(DropsLoudly {
                    armed: Arc::clone(&self.armed),
                    fired: Arc::clone(&self.fired),
                })));
            }
            self.lent
                .lock()
                .push((Arc::downgrade(&temp), Arc::downgrade(canonical)));
            temp
        }
    }

    impl Members for PanickingDropHost {
        fn events(&self) -> Receiver<WorkerEvent> {
            Members::events(&*self.registry)
        }

        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            Members::standing(&*self.registry)
                .into_iter()
                .map(|(id, worker)| (id, self.lend(&worker)))
                .collect()
        }

        fn id_by_url(&self, url: &str) -> Option<Option<ObjectId>> {
            self.url_indexed.then(|| self.registry.get_id_by_url(url))
        }

        fn worker(&self, id: &ObjectId) -> Option<Option<Arc<dyn Worker>>> {
            self.indexed
                .then(|| self.registry.get(id).map(|worker| self.lend(&worker)))
        }

        fn load_source(
            &self,
            _id: &ObjectId,
            worker: &Arc<dyn Worker>,
        ) -> Option<Option<Arc<dyn Worker>>> {
            self.lent
                .lock()
                .iter()
                .rev()
                .find(|(wrapped, _)| ptr::addr_eq(wrapped.as_ptr(), Arc::as_ptr(worker)))
                .map(|(_, canonical)| canonical.upgrade())
        }
    }

    for (delta_path, indexed) in [(true, true), (true, false), (false, true), (false, false)] {
        let a = ready_worker(
            &format!("http://ended-drop-panic-{delta_path}-{indexed}-a:8000"),
            MODEL,
        );
        let b = ready_worker(
            &format!("http://ended-drop-panic-{delta_path}-{indexed}-b:8000"),
            MODEL,
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&a)).expect("reg a");
        registry.register(Arc::clone(&b)).expect("reg b");
        let monitor = Arc::new(WorkerMonitor::with_sink(
            Arc::clone(&registry),
            Arc::new(IncrementalSink),
            60,
            false,
            false,
        ));
        let armed = Arc::new(AtomicBool::new(false));
        let fired = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(PanickingDropHost {
            registry: Arc::clone(&registry),
            lent: Mutex::default(),
            indexed,
            url_indexed: delta_path,
            panic_url: a.url().to_owned(),
            armed: Arc::clone(&armed),
            fired: Arc::clone(&fired),
        });

        let engine: &'static InProcess =
            Box::leak(Box::new(InProcess::new(least_load_doc(1, None, 1))));
        engine.set_registry(Arc::clone(&host) as Arc<dyn Members>);
        engine.set_loads(monitor.subscribe());
        let task = run_static(engine).await;

        let margin = Duration::from_millis(20);
        let t0 = Instant::now() + margin;
        monitor.apply_pushed_load(&a, 0, &WaitingSample(0), t0);
        monitor.apply_pushed_load(&b, 0, &WaitingSample(100), t0);
        monitor.flush_pushed_for_test();
        settle().await;
        assert_eq!(engine.upkeep_faults(), 0);

        armed.store(true, Ordering::SeqCst);
        let t1 = wait_next_micro(engine, engine.clock.micros(t0)) + margin;
        monitor.apply_pushed_load(&a, 0, &WaitingSample(1), t1);
        monitor.flush_pushed_for_test();
        settle().await;
        armed.store(false, Ordering::SeqCst);

        assert!(
            fired.load(Ordering::SeqCst) >= 1,
            "temporary wrapper drop must panic (delta={delta_path}, indexed={indexed})"
        );
        assert!(
            !task.is_finished(),
            "panicking wrapper destructor must not terminate run_with (delta={delta_path}, indexed={indexed})"
        );
        assert!(
            engine.upkeep_faults() >= 1,
            "panicking wrapper destructor must count as upkeep fault (delta={delta_path}, indexed={indexed})"
        );

        let t2 = wait_next_micro(engine, engine.clock.micros(t1)) + margin;
        monitor.apply_pushed_load(&a, 0, &WaitingSample(2), t2);
        monitor.flush_pushed_for_test();
        settle().await;
        let snap2 = monitor.load_snapshot();
        let kept = engine.loads.newest();
        assert!(
            kept.as_ref().is_some_and(|s| Arc::ptr_eq(&s.1, &snap2)),
            "run_with must keep subsequent snapshots after contained drop panic (delta={delta_path}, indexed={indexed})"
        );
        let expected_sample = engine.clock.micros(
            snap2
                .latest_complete_at()
                .expect("snap2 complete sample timestamp"),
        );
        assert!(
            engine.loads.latest_sample.load(Ordering::Acquire) >= expected_sample,
            "run_with must advance latest_sample for subsequent snapshot (delta={delta_path}, indexed={indexed})"
        );
        task.abort();
    }
}
