//! A load limit of the running window over a worker that states none.

use super::*;
use crate::engine::{framework::admission::edges::tests::logged, DecisionEngine};

/// The load limit of these cases: each worker's own running window.
fn of_the_window() -> Value {
    json!({ "single": [{
        "limit": "load.max_running",
        "metrics": [{ "name": "sent.requests" }],
    }] })
}

/// A ready worker at the place `at` whose label states `window`, or none.
fn windowed((at, window): (usize, Option<u16>)) -> Arc<dyn Worker> {
    let mut worker = <BasicWorkerBuilder>::new(url(at))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check());
    if let Some(window) = window {
        worker = worker.label("max_running_requests", window.to_string());
    }
    let worker = worker.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// The load limit's rows on `engine`'s page: each series' own word and its value.
fn rows(engine: &InProcess) -> Vec<String> {
    let mut page = String::new();
    engine.render_series(&mut page);
    let rows = page.lines().filter_map(|row| {
        let row = row.strip_prefix("smg_policy_admission_load_limit_")?;
        let (series, value) = (row.split('{').next()?, row.rsplit(' ').next()?);
        Some(format!("{series} {value}"))
    });
    rows.collect()
}

#[test]
fn a_replaced_worker_keeps_no_old_verdict() {
    let limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, limits);
    document
        .admissions
        .get_mut("batch")
        .expect("admission")
        .share = 0.5;
    let engine = hosted(&document);
    let place = |members: &PublishedList| {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement").kept()
    };
    let old = PublishedList::new(pool(1));
    let first = place(&old);
    assert_eq!(load_limits_of(engine), [(1.0, 2.0, 1)]);
    let replacement = PublishedList::new(pool(1));
    let second = place(&replacement);
    assert_eq!(counted(engine, Some(-100)), (2, 0));
    drop(first);
    assert_eq!(load_limits_of(engine), [(1.0, 2.0, 1)]);
    drop(second);
    assert_eq!(load_limits_of(engine), [(0.0, 2.0, 1)]);
}

/// It always has capacity, is counted apart and left out of the ratio, and is warned of once.
#[test]
fn a_worker_that_states_no_window_always_has_capacity_and_is_counted_apart() {
    let engine = hosted(&admitting(stock("round_robin"), 1, of_the_window()));
    let windows = [Some(2), None].into_iter().enumerate();
    let list: Arc<[_]> = windows.map(windowed).collect();
    let members = PublishedList::new(Arc::clone(&list));
    let sent = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement
    };
    let mut flying = Vec::new();
    let said = logged(|| {
        flying.extend((0..8).map(|_| sent()));
        for _ in 0..3 {
            engine.sweep(Instant::now());
        }
    });
    let passed = counted(engine, Some(-100));
    assert_eq!(passed, (8, 0), "one worker always has capacity");
    assert_eq!(load_limits_of(engine), [(2.0, 2.0, 2)]);
    let told = ["use_ratio 1", "workers 2", "workers_without_window 1"];
    assert_eq!(rows(engine), told);
    let warned = said
        .lines()
        .filter(|line| line.contains("no running window"));
    let warned: Vec<_> = warned.collect();
    assert_eq!(warned.len(), 1, "once a worker: {said}");
    let worker = format!("worker={}", url(1));
    assert!(warned[0].contains(&worker), "{said}");
    drop(flying);
}

/// No ceiling stands to read a use over: the ratio reads 0, not the 1 of a load limit with no worker.
#[test]
fn a_load_limit_whose_every_worker_states_no_window_reads_a_ratio_of_zero() {
    let engine = hosted(&admitting(stock("round_robin"), 1, of_the_window()));
    let list: Arc<[_]> = [None, None].into_iter().enumerate().map(windowed).collect();
    let members = PublishedList::new(Arc::clone(&list));
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    let flying: Vec<_> = (0..4)
        .map(|_| {
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Single);
            placement
        })
        .collect();
    assert_eq!(counted(engine, Some(-100)), (4, 0));
    assert_eq!(load_limits_of(engine), [(0.0, 0.0, 2)]);
    let told = ["use_ratio 0", "workers 2", "workers_without_window 2"];
    assert_eq!(rows(engine), told);
    drop(flying);
}
