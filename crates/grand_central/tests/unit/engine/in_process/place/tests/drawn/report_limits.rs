//! Draws under the gateway's default worker overload protection: load limits that read reports alone.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
    time::Duration,
};

use serde_json::{json, Value};
use smg_worker::{
    load::state::LoadSnapshot,
    runtime::PoolRoutingSummary,
    test_support::{panicking_reads, PANIC_ROUTING_STATE},
    worker::{NamedValue, WorkerLoadResponse},
};

use super::{super::bare::of_tokens, *};
use crate::{
    document::{spec::Match, PolicySettings, RoutingSettings},
    engine::{
        framework::admission::{at_refuses_step, at_the_put_out_look, clear_refuses_step},
        in_process::task::tests::monitor,
        records::RECORDS_WRITTEN,
    },
};

fn protected(shed: bool) -> PolicySpec {
    let settings = RoutingSettings {
        policy: PolicySettings::of_label("power_of_two").expect("a policy"),
        worker_overload_stated: (true, true),
        worker_overload_shed: shed,
        ..RoutingSettings::default()
    };
    let mut document = settings.policy_document().expect("the settings' document");
    assert!(!document.admissions.is_empty(), "the protection is on");
    document.generation = 1;
    document
}

/// A list whose summary says that each worker stands, as a gateway's does.
fn standing(list: &Arc<[Arc<dyn Worker>]>) -> PublishedList {
    PublishedList::with_summary(Arc::clone(list), PoolRoutingSummary::from_workers(list))
}

/// A worker over its limit has the least prompt tokens waiting: a draw that reads the prices alone
/// takes it from each pair.
fn usages(list: &[Arc<dyn Worker>], over: &[usize]) -> HashMap<String, WorkerLoadResponse> {
    let report = |(at, worker): (usize, &Arc<dyn Worker>)| {
        let (waiting, usage) = if over.contains(&at) {
            (0, 0.95)
        } else {
            (1_000_000, 0.2)
        };
        (
            worker.url().to_owned(),
            one_rank_load(waiting, usage, 1_000.0),
        )
    };
    list.iter().enumerate().map(report).collect()
}

fn report(engine: &InProcess, list: &[Arc<dyn Worker>], over: &[usize]) {
    let loads = LoadSnapshot::from_loads_for_test(usages(list, over).into_iter().collect());
    engine.reported(&loads, Instant::now());
}

fn place(engine: &'static InProcess, members: &PublishedList) -> WorkerId {
    let placed = engine.place(&stated(members, Prompt::NONE));
    placed.expect("a placement").id()
}

fn shed(refused: &Result<Placement<'_>, Unplaced>) -> bool {
    matches!(
        refused,
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    )
}

#[test]
fn a_draw_under_report_limits_reads_two_workers_while_none_is_over_one() {
    for size in [8, 64] {
        let engine = hosted(engine_of(&protected(false)));
        let list = pool(size);
        let members = standing(&list);
        let read = || {
            RECORDS_WRITTEN.with(|written| written.set(0));
            place(engine, &members);
            RECORDS_WRITTEN.with(Cell::get)
        };
        read();
        assert_eq!(read(), 2, "{size} workers, no report");
        report(engine, &list, &[]);
        assert_eq!(read(), 2, "{size} workers, each under its limits");
        report(engine, &list, &[3]);
        if size < DRAW_FROM {
            assert_eq!(read(), 8, "one is over a limit: the whole pass");
        }
        report(engine, &list, &[]);
        assert_eq!(read(), 2, "{size} workers, none over any more");
    }
}

#[test]
fn only_a_document_whose_limits_a_draw_can_honor_is_drawn_under_them() {
    let limited = |limit: Value| {
        let mut document = protected(false);
        for admission in document.admissions.values_mut() {
            *admission = serde_json::from_value(limit.clone()).expect("an admission");
        }
        document
    };
    let single = |metrics: &[&str]| {
        let metrics: Vec<_> = metrics.iter().map(|name| json!({ "name": name })).collect();
        json!({ "load_limits": { "single": [{ "limit": 9, "metrics": metrics }] } })
    };
    let mut rated = single(&["load.queued"]);
    rated["rate_limits"] = json!([{ "by": "admission", "requests_per_minute": 9 }]);
    let bound = |edit: &dyn Fn(&mut PolicySpec)| {
        let mut document = protected(false);
        edit(&mut document);
        document
    };
    let filtered = |filter: Value| {
        let filter: FilterSpec = serde_json::from_value(filter).expect("a filter");
        bound(&|document| {
            let profile = document.profiles.values_mut().next();
            profile.expect("the profile").filter.push(filter.clone());
        })
    };
    let capacity = json!({ "has-capacity": { "limits": [
        { "limit": 9, "metrics": [{ "name": "load.running" }] },
    ] } });
    let twin = |document: &mut PolicySpec| {
        let profile = document.profiles.values().next().cloned();
        let profile = profile.expect("the profile");
        document.profiles.insert("twin".to_owned(), profile);
    };
    let cases = [
        ("the gateway's default", protected(false), true),
        ("one that sheds", protected(true), true),
        ("one report limit", limited(single(&["load.queued"])), true),
        ("a request match beside", matched_by_size(false), true),
        ("a rate limit beside", limited(rated), false),
        (
            "the request's prompt",
            limited(single(&["load.queued", "request.prompt_tokens"])),
            false,
        ),
        (
            "the request's output",
            limited(single(&["load.queued", "request.max_output_tokens"])),
            false,
        ),
        ("the sends", limited(single(&["sent.requests"])), false),
        ("has-capacity", filtered(json!("has-capacity")), false),
        ("has-capacity's own limits", filtered(capacity), false),
        (
            "a label",
            bound(&|document| {
                document.view.labels = vec!["tier=gold".to_owned()];
                document.bindings[0].labels = vec!["tier=gold".to_owned()];
            }),
            false,
        ),
        (
            "a compare profile",
            bound(&|document| {
                twin(document);
                document.bindings[0].compare = Some(ShadowSpec::Profile("twin".into()));
            }),
            false,
        ),
        (
            "a canary",
            bound(&|document| {
                twin(document);
                let share = json!({ "profile": "twin", "percent": 1 });
                document.bindings[0].canary = serde_json::from_value(share).expect("a canary");
            }),
            false,
        ),
        (
            "a sessions rule",
            bound(&|document| {
                let rule = serde_json::from_value(json!({})).expect("a sessions rule");
                document.set_rule(0, Some(rule));
            }),
            false,
        ),
        (
            "a sampled decision",
            bound(&|document| document.explain.sample = 1),
            false,
        ),
    ];
    let catalog = StageRegistry::builtin().holding_labels();
    let mut wrong = Vec::new();
    for (what, document, drawn) in cases {
        match AppliedSpec::validate_in(&document, &catalog, &[]) {
            Ok(applied) => {
                let first = first_under(&InProcess::new(applied));
                if (first == SingleFirst::Drawn) != drawn {
                    wrong.push((what, format!("{first:?}")));
                }
            }
            Err(refused) => wrong.push((what, format!("{refused:?}"))),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Two bindings: the first takes a prompt of 8 tokens or more, the second any other.
fn matched_by_size(shed: bool) -> PolicySpec {
    let mut document = protected(shed);
    let mut binding = document.bindings[0].clone();
    let size = json!({ "model": "*", "prompt_tokens": { "min": 8 } });
    binding.matcher = serde_json::from_value::<Match>(size).expect("a match");
    document.bindings.insert(0, binding);
    document
}

#[test]
fn a_place_drawn_under_report_limits_is_the_ordinary_decisions_at_one_seed() {
    for sheds in [false, true] {
        for size in [2, 3, 8, 15, 16, 64] {
            let engine = hosted(engine_of(&protected(sheds)));
            let list = pool(size);
            let members = standing(&list);
            place(engine, &members);
            let all: Vec<_> = (0..size).collect();
            for over in [&[][..], &[1], &all[1..], &all, &[]] {
                report(engine, &list, over);
                let (placed, emptied) = held_among(engine, &members);
                let what = format!("{size} workers, {} over, sheds: {sheds}", over.len());
                if over.len() < size {
                    let missed = over.iter().any(|at| placed.contains(at));
                    assert!(!missed && emptied.is_empty(), "{what}: {placed:?}");
                    assert_eq!(placed.len() > 1, size - over.len() > 1, "{what}");
                } else {
                    assert_eq!(placed.is_empty(), sheds, "{what}: {placed:?}");
                }
            }
        }
    }
}

/// The monitor sets a worker's own flag from the same reports, at another moment than the engine
/// reads them. The engine's verdict goes ahead of it, unless the engine hears no report.
#[test]
fn a_flagged_worker_that_no_limit_refuses_is_still_picked() {
    let engine = hosted(engine_of(&protected(false)));
    let list = pool(8);
    let members = standing(&list);
    report(engine, &list, &[]);
    place(engine, &members);
    list[2].set_overloaded(true);
    let (placed, _) = held_among(engine, &members);
    assert!(placed.contains(&2), "{placed:?}");
    let admitted = engine.standing_spec().engine().admitted();
    admitted.expect("the admission").hear_no_report();
    let (placed, _) = held_among(engine, &members);
    assert!(!placed.contains(&2) && placed.len() > 1, "{placed:?}");
}

#[test]
fn a_ruled_or_passed_request_under_report_limits_is_answered_as_its_decision_answers() {
    for size in [8, 16, 64] {
        let engine = hosted(engine_of(&protected(true)));
        let list = pool(size);
        let members = standing(&list);
        place(engine, &members);
        let over = [0, 1, 2];
        report(engine, &list, &over);
        let refused = over.map(|at| worker_id(list[at].as_ref()));
        let anyone = |_: &dyn Worker| true;
        let plain = || stated(&members, Prompt::NONE);
        let ruled = || PlaceRequest {
            admits: Some(&anyone),
            ..plain()
        };
        let passed = |request| PlaceRequest {
            passed: true,
            ..request
        };
        for _ in 0..64 {
            let placed = engine.place(&ruled()).expect("a placement");
            assert!(!refused.contains(&placed.id()), "{size}: over its limit");
        }
        let every: Vec<_> = (0..size).collect();
        report(engine, &list, &every);
        assert!(
            shed(&engine.place(&plain())),
            "{size}: every worker is over"
        );
        assert!(shed(&engine.place(&ruled())), "{size}: and under a rule");
        for request in [passed(plain()), passed(ruled())] {
            let placed = engine.place(&request);
            assert!(placed.is_ok(), "{size}: judged where it passed: {placed:?}");
        }
    }
}

#[test]
fn only_the_prompt_size_whose_binding_names_the_limits_is_held_to_them() {
    for limited in [0, 1] {
        let mut document = matched_by_size(true);
        document.bindings[1 - limited].admission = None;
        let engine = hosted(engine_of(&document));
        assert_eq!(first_under(engine), SingleFirst::Drawn);
        let list = pool(8);
        let members = standing(&list);
        let over = worker_id(list[5].as_ref());
        let every: Vec<_> = (0..8).collect();
        for (at, tokens) in [&[7; 32][..], &[7; 4]].into_iter().enumerate() {
            let what = format!("binding {at}, limits on {limited}");
            let asked = || engine.place(&stated(&members, of_tokens(tokens)));
            report(engine, &list, &[5]);
            crate::same_seeds_each_run(0);
            let mut placed = (0..64).map(|_| asked().expect("a placement").id());
            assert_eq!(placed.any(|id| id == over), at != limited, "{what}");
            report(engine, &list, &every);
            assert_eq!(
                shed(&asked()),
                at == limited,
                "{what}: every worker is over"
            );
        }
    }
}

/// A second live list brings in a new registration, and its first judgment panics. The first
/// list's summary still says that the worker stands.
#[test]
fn a_worker_that_no_judgment_has_reached_is_refused_as_its_decision_refuses_it() {
    for size in [8, DRAW_FROM] {
        let engine = hosted(engine_of(&protected(false)));
        let list = pool(size);
        let members = standing(&list);
        place(engine, &members);
        let mask = Arc::new(AtomicU8::new(0));
        let mut others = list.to_vec();
        others[3] = panicking_reads(ready_worker(list[3].url(), MODEL), Arc::clone(&mask));
        let others = standing(&others.into());
        mask.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
        let asked = || drop(engine.place(&stated(&others, Prompt::NONE)));
        let _unwound = catch_unwind(AssertUnwindSafe(asked));
        let (placed, _) = held_among(engine, &members);
        assert!(!placed.contains(&3) && placed.len() > 1, "{placed:?}");
        mask.store(0, Ordering::SeqCst);
        engine.upkeep(Instant::now());
        let (placed, _) = held_among(engine, &members);
        assert!(placed.contains(&3), "judged by the sweep: {placed:?}");
    }
}

#[test]
fn a_list_asked_first_for_a_model_with_no_limit_keeps_the_limits_of_another() {
    let mut document = protected(false);
    let mut other = document.bindings[0].clone();
    "other".clone_into(&mut other.matcher.model);
    other.admission = None;
    document.bindings.insert(0, other);
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = standing(&list);
    let unlimited = PlaceRequest {
        model: "other",
        ..stated(&members, Prompt::NONE)
    };
    engine.place(&unlimited).expect("a placement");
    place(engine, &members);
    report(engine, &list, &[6]);
    let over = worker_id(list[6].as_ref());
    for _ in 0..64 {
        assert_ne!(place(engine, &members), over);
    }
    let mut placed = (0..256).map(|_| engine.place(&unlimited).expect("a placement").id());
    assert!(placed.any(|id| id == over), "no limit judges this model");
}

fn signal_drawn_spec(max_age_ms: u32, shed: bool) -> PolicySpec {
    let mut doc = protected(shed);
    doc.signals.insert(
        "held".to_owned(),
        serde_json::from_value(json!({ "unit": "tokens", "max_age_ms": max_age_ms }))
            .expect("signal"),
    );
    let adm = doc.admissions.values_mut().next().expect("admission");
    adm.load_limits = serde_json::from_value(json!({
        "single": [{ "limit": 5, "metrics": [{ "name": "signal.held" }], "reopen_at_percent": 100 }]
    }))
    .expect("load limits");
    doc
}

fn signal_load(waiting: i32, val: f64, at: Instant, age_ms: Option<u32>) -> WorkerLoadResponse {
    let mut r = one_rank_load(waiting, 0.2, 1_000.0);
    r.sampled_at = Some(at);
    r.loads[0].values = vec![NamedValue {
        name: "held".into(),
        unit: "tokens".into(),
        value: val,
        age_ms,
    }];
    r
}

#[test]
fn drawn_path_vetoes_expired_signal_without_request_path_restate() {
    let now = Instant::now();
    let start = now
        .checked_sub(Duration::from_secs(6))
        .expect("past origin");
    let applied = AppliedSpec::validate(&signal_drawn_spec(5_000, false)).expect("valid spec");
    let engine = hosted(InProcess::with_origin(applied, start));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(2);
    let members = standing(&list);
    let loads = LoadSnapshot::from_loads_for_test(vec![
        (list[0].url().to_owned(), signal_load(0, 1.0, start, None)),
        (
            list[1].url().to_owned(),
            signal_load(1_000_000, 1.0, now, None),
        ),
    ]);
    place(engine, &members);
    engine.reported(&loads, start);

    let restates = Arc::new(AtomicUsize::new(0));
    let hit = Arc::clone(&restates);
    at_the_put_out_look(move || {
        hit.fetch_add(1, Ordering::SeqCst);
    });
    let expired = worker_id(list[0].as_ref());
    for _ in 0..32 {
        assert_ne!(place(engine, &members), expired, "expired worker vetoed");
    }
    at_the_put_out_look(|| {});
    assert_eq!(
        restates.load(Ordering::SeqCst),
        0,
        "no request-path restate"
    );
}

#[test]
fn drawn_path_keeps_fast_draw_on_fresh_model_when_unrelated_model_expires() {
    let mut doc = signal_drawn_spec(5_000, false);
    let mut b_fresh = doc.bindings[0].clone();
    "model-b".clone_into(&mut b_fresh.matcher.model);
    let adm_b = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 5, "metrics": [{ "name": "load.queued" }], "reopen_at_percent": 100 }]
        }
    }))
    .expect("admission b");
    doc.admissions.insert("fresh".to_owned(), adm_b);
    b_fresh.admission = Some("fresh".to_owned());
    doc.bindings.insert(0, b_fresh);
    let now = Instant::now();
    let start = now
        .checked_sub(Duration::from_secs(6))
        .expect("past origin");
    let applied = AppliedSpec::validate(&doc).expect("valid spec");
    let engine = hosted(InProcess::with_origin(applied, start));
    assert_eq!(first_under(engine), SingleFirst::Drawn);

    let list_a = pool(2);
    let members_a = standing(&list_a);
    let list_b: Arc<[Arc<dyn Worker>]> = (2..10)
        .map(|i| ready_worker(&format!("http://drawn-b-{i}:8000"), "model-b") as Arc<dyn Worker>)
        .collect();
    let members_b = standing(&list_b);
    let req_b = PlaceRequest {
        model: "model-b",
        ..stated(&members_b, Prompt::NONE)
    };
    place(engine, &members_a);
    engine.place(&req_b).expect("staffs model B");
    let mut rows: Vec<_> = list_a
        .iter()
        .map(|w| (w.url().to_owned(), signal_load(0, 1.0, start, None)))
        .collect();
    rows.extend(
        list_b
            .iter()
            .map(|w| (w.url().to_owned(), signal_load(0, 1.0, now, None))),
    );
    engine.reported(&LoadSnapshot::from_loads_for_test(rows), start);

    let restates = Arc::new(AtomicUsize::new(0));
    let hit = Arc::clone(&restates);
    at_the_put_out_look(move || {
        hit.fetch_add(1, Ordering::SeqCst);
    });
    RECORDS_WRITTEN.with(|w| w.set(0));
    engine.place(&req_b).expect("fresh model B places");
    let written = RECORDS_WRITTEN.with(Cell::get);
    at_the_put_out_look(|| {});
    assert_eq!(
        restates.load(Ordering::SeqCst),
        0,
        "no request-path restate"
    );
    assert_eq!(written, 2, "fresh model B keeps 2-worker fast draw");
}

#[test]
fn drawn_path_vetoes_worker_when_shrink_report_clears_refusal_before_pick() {
    let now = Instant::now();
    let start = now
        .checked_sub(Duration::from_secs(3))
        .expect("past origin");
    let applied = AppliedSpec::validate(&signal_drawn_spec(2_000, false)).expect("valid spec");
    let engine = hosted(InProcess::with_origin(applied, start));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(2);
    let members = standing(&list);
    place(engine, &members);

    // Worker 0 has cheaper load (0 waiting) and starts fresh (expires at 4 s); worker 1 has 1M waiting.
    let initial = HashMap::from([
        (
            list[0].url().to_owned(),
            signal_load(0, 1.0, start + Duration::from_secs(2), None),
        ),
        (
            list[1].url().to_owned(),
            signal_load(1_000_000, 1.0, now, None),
        ),
    ]);
    let (feed, ch) = monitor(&initial);
    engine.set_loads(ch.clone());
    engine.reported(&ch.borrow(), start + Duration::from_secs(2));

    // Mid-drawn check: a newer report shrinks worker 0's valid_through to 2.6 s (< now = 3 s) with clear overload.
    let shrink_at = start + Duration::from_millis(2_500);
    let shrink = HashMap::from([
        (
            list[0].url().to_owned(),
            signal_load(0, 0.0, shrink_at, Some(1_900)),
        ),
        (
            list[1].url().to_owned(),
            signal_load(1_000_000, 1.0, now, None),
        ),
    ]);
    feed.publish(&shrink);
    let shrink_snap = Arc::clone(&ch.borrow());
    at_refuses_step(move || {
        engine.reported(&shrink_snap, shrink_at);
    });
    let picked = place(engine, &members);
    clear_refuses_step();
    assert_eq!(
        picked,
        worker_id(list[1].as_ref()),
        "shrink report clearing overload mid-refuses_one must not let draw pick expired worker"
    );
}

#[tokio::test(start_paused = true)]
async fn a_reload_judges_a_worker_over_its_limit_ahead_of_its_first_draw() {
    let engine = hosted(engine_of(&protected(false)));
    let list = pool(8);
    let members = standing(&list);
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&usages(&list, &[4]));
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    sleep(Duration::from_millis(1)).await;
    let over = worker_id(list[4].as_ref());
    for generation in 1..4 {
        let mut document = protected(false);
        document.generation = generation;
        if generation > 1 {
            let next = AppliedSpec::validate(&document).expect("the document validates");
            engine.apply(next).expect("a later number");
        }
        for _ in 0..32 {
            assert_ne!(place(engine, &members), over, "generation {generation}");
        }
    }
    task.abort();
}
