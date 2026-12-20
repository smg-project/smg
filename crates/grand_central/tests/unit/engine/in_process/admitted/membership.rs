//! Load limits keep staying workers counted across another worker's join or leave.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    worker::WorkerType,
};

use super::{admitting, paired, pool, request, side, stock};
use crate::{
    document::spec::{AdmissionMode, AppliedSpec, PolicySpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{lists::PublishedList, task::tests::MODEL, InProcess, WorkerLists},
        records::worker_id,
        DecisionEngine, PartnerClasses, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::lease::{Membership, Side},
};

const MAX_AGE: Duration = Duration::from_secs(15);

fn enforced(mut document: PolicySpec, load_limits: Value) -> &'static InProcess {
    document = admitting(document, 1, load_limits);
    document.view.max_report_age_ms = Some(u64::try_from(MAX_AGE.as_millis()).expect("ms"));
    for admission in document.admissions.values_mut() {
        let scheduler = admission.scheduler.as_mut().expect("a scheduler");
        scheduler.mode = AdmissionMode::Enforce;
    }
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn limit_of_four(roles: &[&str]) -> Value {
    let rule = json!([{
        "limit": 4,
        "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
    }]);
    let mut map = serde_json::Map::new();
    for &role in roles {
        map.insert(role.to_owned(), rule.clone());
    }
    Value::Object(map)
}

fn reports(entries: &[(&Arc<dyn Worker>, i32)], at: Instant) -> Arc<LoadSnapshot> {
    let rows = entries
        .iter()
        .map(|(worker, queued)| {
            let mut report = one_rank_load_reqs_only(*queued, 0.0, 0.0);
            report.sampled_at = Some(at);
            (worker.url().to_owned(), report)
        })
        .collect();
    LoadSnapshot::from_loads_for_test(rows)
}

fn gauge_rows(engine: &InProcess, role: &str) -> (String, String) {
    let mut page = String::new();
    engine.render_series(&mut page);
    let labels = format!(r#"{{admission="batch",model="{MODEL}",role="{role}",load_limit="0"}}"#);
    let find = |metric: &str| {
        let prefix = format!("{metric}{labels} ");
        page.lines()
            .find_map(|line| line.strip_prefix(&prefix).map(str::to_owned))
            .unwrap_or_else(|| panic!("missing {prefix} in:\n{page}"))
    };
    (
        find("smg_policy_admission_load_limit_workers"),
        find("smg_policy_admission_load_limit_use_ratio"),
    )
}

#[test]
fn a_load_limit_keeps_its_staying_worker_after_another_worker_leaves() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&workers[0], 0), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle workers admit"),
    );
    assert_eq!(gauge_rows(engine, "single"), ("2".into(), "0".into()));

    let gone_url = workers[1].url().to_owned();
    let staying: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    drop((list, workers));
    let said = logged(|| {
        engine.forget(&gone_url);
        engine.sweep(start);
    });
    assert_eq!(
        gauge_rows(engine, "single"),
        ("1".into(), "0".into()),
        "staying worker must remain counted with use 0"
    );
    assert!(
        !said.contains("counts no worker"),
        "unexpected warn: {said}"
    );
    let next = PublishedList::new(staying);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(next.lent())))
            .expect("next request passes"),
    );
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
}

#[test]
fn a_load_limit_keeps_its_counted_worker_after_a_second_worker_joins() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let all = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&all[0], 0), (&all[1], 0)], start);
    engine.reported(&loads, start);
    let first_workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&all[0])]);
    let list = PublishedList::new(first_workers);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle worker admits"),
    );
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));

    drop(list);
    let said = logged(|| {
        engine.joined(all[1].url());
        engine.reported(&loads, start);
        engine.sweep(start);
    });
    assert_eq!(
        gauge_rows(engine, "single"),
        ("1".into(), "0".into()),
        "counted worker must remain counted with use 0 after join"
    );
    assert!(
        !said.contains("counts no worker"),
        "unexpected warn: {said}"
    );
    let next = PublishedList::new(Arc::clone(&all));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(next.lent())))
            .expect("next request passes"),
    );
    assert_eq!(gauge_rows(engine, "single"), ("2".into(), "0".into()));
}

#[test]
fn a_pair_fleet_prefill_limit_keeps_its_count_when_a_decode_worker_joins() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = enforced(presets, limit_of_four(&["prefill", "decode"]));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 2);
    let start = Instant::now();
    let loads = reports(
        &[(&prefills[0], 0), (&decodes[0], 0), (&decodes[1], 0)],
        start,
    );
    engine.reported(&loads, start);

    let p1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&prefills[0])]);
    let d1: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&decodes[0])]);
    let published = [PublishedList::new(p1), PublishedList::new(d1)];
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    drop(
        engine
            .place(&request(
                -100,
                0,
                WorkerLists::Pair(paired(&published, &classes)),
            ))
            .expect("idle pair admits"),
    );
    engine.sweep(start);
    assert_eq!(gauge_rows(engine, "prefill"), ("1".into(), "0".into()));
    assert_eq!(gauge_rows(engine, "decode"), ("1".into(), "0".into()));

    drop(published);
    let said = logged(|| {
        engine.joined(decodes[1].url());
        engine.sweep(start);
    });
    assert_eq!(
        gauge_rows(engine, "prefill"),
        ("1".into(), "0".into()),
        "prefill role must keep its count when a decode worker joins"
    );
    assert_eq!(
        gauge_rows(engine, "decode"),
        ("1".into(), "0".into()),
        "decode role must keep its count when a second decode worker joins"
    );
    assert!(
        !said.contains("counts no worker"),
        "unexpected warn: {said}"
    );
}

#[test]
fn a_worker_that_leaves_with_counted_sends_takes_its_sends_with_it() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&workers[0], 0), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    let mut on_gone = Vec::new();
    for _ in 0..4 {
        let mut placed = engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("placement")
            .kept();
        if Arc::ptr_eq(&placed.worker, &workers[1]) {
            placed.sent(Side::Single);
            on_gone.push(placed);
        }
    }
    assert_eq!(on_gone.len(), 2, "two counted sends on departing worker");
    assert_eq!(gauge_rows(engine, "single"), ("2".into(), "0.25".into()));

    let gone_url = workers[1].url().to_owned();
    drop((list, workers));
    engine.forget(&gone_url);
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
    engine.sweep(start);
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
    drop(on_gone);
    engine.sweep(start);
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
}

#[test]
fn counts_no_worker_still_fires_when_all_workers_leave_or_reports_expire() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&workers[0], 0), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle"),
    );
    let (u0, u1) = (workers[0].url().to_owned(), workers[1].url().to_owned());
    drop((list, workers));
    let said = logged(|| {
        engine.forget(&u0);
        engine.forget(&u1);
        engine.sweep(start);
    });
    assert_eq!(gauge_rows(engine, "single"), ("0".into(), "1".into()));
    assert_eq!(said.matches("counts no worker").count(), 1, "{said}");

    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let loads = reports(&[(&workers[0], 0), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle"),
    );
    let gone_url = workers[1].url().to_owned();
    drop((list, workers));
    engine.forget(&gone_url);
    engine.sweep(start);
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
    let stale = start + MAX_AGE + Duration::from_secs(1);
    let said = logged(|| engine.sweep(stale));
    assert_eq!(gauge_rows(engine, "single"), ("0".into(), "1".into()));
    assert_eq!(said.matches("counts no worker").count(), 1, "{said}");
}

#[test]
fn controller_membership_events_keep_staying_workers_and_drop_departed() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(3);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(&**w)).collect();
    let start = Instant::now();
    let loads = reports(
        &[(&workers[0], 0), (&workers[1], 0), (&workers[2], 0)],
        start,
    );
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle"),
    );
    drop((list, workers));
    let said = logged(|| {
        engine.on_membership(&Membership::Removed(ids[2]));
        engine.sweep(start);
    });
    assert_eq!(gauge_rows(engine, "single"), ("2".into(), "0".into()));
    assert!(!said.contains("counts no worker"), "{said}");

    let models = [MODEL.to_owned()];
    let said = logged(|| {
        engine.on_membership(&Membership::left(ids[1], &models));
        engine.sweep(start);
    });
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
    assert!(!said.contains("counts no worker"), "{said}");

    let said = logged(|| {
        engine.on_membership(&Membership::Snapshot(&[]));
        engine.sweep(start);
    });
    assert_eq!(gauge_rows(engine, "single"), ("0".into(), "1".into()));
    assert_eq!(said.matches("counts no worker").count(), 1, "{said}");
}

#[test]
fn a_full_staying_worker_still_holds_requests_after_an_idle_worker_leaves() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&workers[0], 4), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle worker admits"),
    );
    assert_eq!(gauge_rows(engine, "single"), ("2".into(), "0.5".into()));

    let gone_url = workers[1].url().to_owned();
    let staying: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&workers[0])]);
    drop((list, workers));
    engine.forget(&gone_url);
    engine.sweep(start);
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "1".into()));

    let next = PublishedList::new(staying);
    let outcome = engine.place(&request(-100, 0, WorkerLists::Single(next.lent())));
    assert!(
        matches!(outcome, Err(Unplaced::Held(_))),
        "staying full worker must still hold requests"
    );
}

#[test]
fn leave_before_list_drop_still_removes_departed_worker_and_keeps_survivor() {
    let engine = enforced(stock("round_robin"), limit_of_four(&["single"]));
    let workers = pool(2);
    let start = Instant::now();
    let loads = reports(&[(&workers[0], 0), (&workers[1], 0)], start);
    engine.reported(&loads, start);
    let list = PublishedList::new(Arc::clone(&workers));
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(list.lent())))
            .expect("idle"),
    );
    let gone_url = workers[1].url().to_owned();
    let said = logged(|| {
        engine.forget(&gone_url);
        drop((list, workers));
        engine.sweep(start);
    });
    assert_eq!(gauge_rows(engine, "single"), ("1".into(), "0".into()));
    assert!(
        !said.contains("counts no worker"),
        "unexpected warn: {said}"
    );
}
