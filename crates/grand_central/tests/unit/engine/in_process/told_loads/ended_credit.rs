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
