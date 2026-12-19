//! For requests that reach admission, only the first decision of a call is judged, and only
//! in held bands. Under `count-only`, a would-hold result permits immediate placement.
//! Send limits count owed sends at dispatch, even for retries and unheld bands. The model's
//! first request populates its pools regardless of band.

use std::{
    cell::Cell,
    collections::HashMap,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::one_rank_load_reqs_only,
    model_card::ModelCard,
    test_support::{no_health_check, ready_worker},
    worker::{WorkerLoadResponse, WorkerSpec, WorkerStatus, WorkerType},
};
use tokio::time::sleep;

use crate::{
    document::spec::{Admission, AppliedSpec, FilterSpec, PolicySpec, TenantSpec},
    engine::{
        decision::Targets,
        decision_engine::{Decides, Request, RequestMaker},
        framework::{admission::AdmissionResult, InTheWay, Picker, Place, TieBand},
        in_process::{
            lists::PublishedList,
            task::tests::{monitor, settle, url, MODEL},
            InProcess, LendsLists, WorkerLists,
        },
        records::RECORDS_WRITTEN,
        view::{Candidate, Phase, RequestFacts, WireModes},
        PairAdmission, PairLists, PartnerClasses, PlaceRequest,
    },
    stages::{pickers::push_drawn, registry::StageRegistry, Lifecycle},
    store::GatewayId,
    tracking::{lease::Side, Placement},
};

mod ended;
mod fleet;
mod labels;
mod limits;
mod sent_counts;
mod shared;
mod told;
mod window;

/// The first binding's `batch` scheduler defaults to `count-only` and holds all negative bands.
fn admitting(mut document: PolicySpec, number: u64, load_limits: Value) -> PolicySpec {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn stock(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a built-in preset")
}

fn applied(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

/// Leak the engine to match the host's process lifetime.
fn hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied(document))))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (0..workers).map(url);
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

/// Returns `batch` counts for the band in (passed, would hold) order.
fn counted(engine: &InProcess, band: Option<i32>) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == band {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::WouldHold => counts.1 = row.count,
                AdmissionResult::Held
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

/// Returns (use, ceiling, worker count) in role order, then by limit index.
fn load_limits_of(engine: &InProcess) -> Vec<(f64, f64, u32)> {
    let mut load_limits = Vec::new();
    let mut last: Option<(usize, usize)> = None;
    engine.admission_load_limits(|load_limit| {
        assert_eq!((load_limit.admission, load_limit.model), ("batch", MODEL));
        let roles = ["single", "prefill", "decode", "encode"];
        let role = roles.iter().position(|role| *role == load_limit.role);
        let told = (role.expect("a role"), load_limit.load_limit);
        let next = last.map_or((0, 0), |(role, index)| (role, index + 1));
        assert!(
            told == next || (told.0 > next.0 && told.1 == 0),
            "the load limits in role order, then each role's list by index: {last:?} {told:?}"
        );
        last = Some(told);
        load_limits.push((load_limit.used, load_limit.ceiling, load_limit.workers));
    });
    load_limits
}

fn request(priority: i32, attempt: u8, lists: WorkerLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        priority,
        attempt,
        ..PlaceRequest::of(MODEL, lists)
    }
}

#[test]
fn a_request_of_a_held_band_is_judged_counted_and_placed_at_once() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&admitting(stock("round_robin"), 1, load_limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |priority: i32, attempt: u8| {
        let request = request(priority, attempt, WorkerLists::Single(members.lent()));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement
    };
    let first: Vec<_> = (0..4).map(|_| sent(-100, 0)).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (4, 0),
        "each had room for its part"
    );
    assert_eq!(load_limits_of(engine), [(4.0, 4.0, 2)]);
    let fifth = sent(-100, 0);
    assert_eq!(
        counted(engine, Some(-100)),
        (4, 1),
        "the load limit is at its ceiling"
    );
    assert_eq!(
        load_limits_of(engine),
        [(5.0, 4.0, 2)],
        "placed all the same"
    );
    // Negative bands outside the four named by the contract share the `None` row.
    let other = sent(-7, 0);
    assert_eq!(counted(engine, None), (0, 1));
    let unheld = [sent(0, 0), sent(100, 0), sent(-100, 1)];
    assert_eq!(
        counted(engine, Some(-100)),
        (4, 1),
        "a later decision is not judged"
    );
    assert_eq!(
        counted(engine, Some(0)),
        (0, 0),
        "no row for a band not held"
    );
    assert_eq!(
        load_limits_of(engine),
        [(9.0, 4.0, 2)],
        "every send is in the load limit"
    );
    drop((first, fifth, other, unheld));
}

/// Each worker's ceiling is its own window, at the percent that the headroom leaves.
#[test]
fn a_load_limit_of_the_running_window_holds_each_worker_to_its_own() {
    let load_limits = json!({ "single": [{
        "limit": "load.max_running",
        "metrics": [{ "name": "sent.requests" }],
        "headroom_percent": 50,
    }] });
    let engine = hosted(&admitting(stock("round_robin"), 1, load_limits));
    let windowed = |(at, window): (usize, u16)| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .label("max_running_requests", window.to_string())
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    // Headroom leaves one and three sends. The rotation gives the fifth to the larger worker.
    let list: Arc<[_]> = [2, 6].into_iter().enumerate().map(windowed).collect();
    let members = PublishedList::new(Arc::clone(&list));
    let sent = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement
    };
    let first: Vec<_> = (0..4).map(|_| sent()).collect();
    assert_eq!(counted(engine, Some(-100)), (4, 0));
    let smaller = first.iter().filter(|p| Arc::ptr_eq(&p.worker, &list[0]));
    assert_eq!(smaller.count(), 1);
    assert_eq!(load_limits_of(engine), [(4.0, 4.0, 2)]);
    let fifth = sent();
    assert_eq!(counted(engine, Some(-100)), (4, 1), "both windows filled");
    drop((first, fifth));
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn side(name: &str, worker_type: WorkerType, count: usize) -> Arc<[Arc<dyn Worker>]> {
    let ready = |at: usize| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type,
            ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
        };
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    (0..count).map(ready).collect()
}

/// Each side counts its own sends. Either side at its ceiling determines the pair's answer.
#[test]
fn a_pair_is_judged_once_over_the_pool_of_each_side() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let sent = || {
        let lists = PairLists {
            prefill: published[0].lent(),
            decode: published[1].lent(),
            classes: &classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        };
        let request = request(-100, 0, WorkerLists::Pair(lists));
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Prefill);
        placement.sent(Side::Decode);
        placement
    };
    let first = [sent(), sent()];
    assert_eq!(counted(engine, Some(-100)), (2, 0), "one answer a pair");
    assert_eq!(load_limits_of(engine), [(2.0, 2.0, 2), (2.0, 4.0, 2)]);
    let third = sent();
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 1),
        "the prefills' load limit is full"
    );
    assert_eq!(load_limits_of(engine), [(3.0, 2.0, 2), (3.0, 4.0, 2)]);
    drop((first, third));
}

fn paired<'a>(published: &'a [PublishedList; 2], classes: &'a PartnerClasses) -> PairLists<'a> {
    PairLists {
        prefill: published[0].lent(),
        decode: published[1].lent(),
        classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    }
}

/// Admission runs outside the pair decision, so draws still write fewer than all 16 rows here.
#[test]
fn a_pair_under_an_admission_is_judged_once_and_keeps_its_draws() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    let draws = |document: &PolicySpec| applied(document).engine().pairs_drawn();
    assert!(draws(&presets), "a pair that picks of two draws");
    let admitted = admitting(presets, 1, load_limits);
    assert!(draws(&admitted), "and draws under an admission that is on");
    let engine = hosted(&admitted);
    let prefills = side("prefill", WorkerType::Prefill, 8);
    let decodes = side("decode", WorkerType::Decode, 8);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let all: Vec<u32> = (0..8).collect();
    let classes = PartnerClasses::number(8, (0..8).map(|_| all.as_slice()));
    let written = || {
        let request = request(-100, 0, WorkerLists::Pair(paired(&published, &classes)));
        RECORDS_WRITTEN.with(|written| written.set(0));
        drop(engine.place(&request).expect("a placement"));
        RECORDS_WRITTEN.with(Cell::get)
    };
    // The lists' first decision fills their cells.
    let _filled = written();
    assert_eq!(counted(engine, Some(-100)), (1, 0), "judged, once");
    assert!((1..16).contains(&written()), "its draws, behind the judge");
    assert_eq!(counted(engine, Some(-100)), (2, 0), "one answer a pair");
}

#[test]
fn a_pair_of_a_band_not_held_enters_its_lists_in_the_load_limits() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    assert!(
        load_limits_of(engine).is_empty(),
        "no request of the model yet"
    );
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    drop(engine.place(&request).expect("a placement"));
    assert_eq!(
        counted(engine, Some(0)),
        (0, 0),
        "no row for a band not held"
    );
    assert_eq!(counted(engine, Some(-100)), (0, 0));
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the prefills are entered"
    );
}

struct Hands<'a>(Request<'a>, PairLists<'a>);

impl RequestMaker for Hands<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }
}

impl LendsLists for Hands<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Pair(self.1)
    }
}

/// Neither entry signals a retry here, so both calls count as first decisions.
#[test]
fn a_pair_decided_with_no_lease_is_judged_at_each_first_decision() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = paired(&published, &classes);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        priority: -100,
        ..RequestFacts::default()
    };
    let stated = Request::of(b"request", facts);
    let now = Instant::now();
    let mut request = stated;
    let own = lists.decide(engine, None, now, &mut request, None);
    assert!(own.pick().is_some(), "no pick: {own:?}");
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "the lists' own decision"
    );
    let asked = engine.decide_without_lease(&Hands(stated, lists), now);
    let (asked, _) = asked.expect("a decision");
    assert!(asked.pick().is_some(), "no pick: {asked:?}");
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 0),
        "a deciding thread's first decision"
    );
}

/// The tenant cap applies to the host's request before admission and again on decode retry.
/// Only the first decision counts the cut.
#[test]
fn a_pair_handed_made_is_judged_in_its_band_as_cut_to_its_tenants_highest() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = admitting(presets, 1, load_limits);
    let highest = TenantSpec {
        max_priority: Some(-100),
        ..TenantSpec::default()
    };
    document.tenants.insert("*".to_owned(), highest);
    let catalog = StageRegistry::builtin().stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = paired(&published, &classes);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        priority: 7,
        ..RequestFacts::default()
    };
    let counts_one = || {
        let mut page = String::new();
        engine.render_series(&mut page);
        page.contains("smg_policy_tenant_priority_cut_total 1\n")
    };
    let now = Instant::now();
    let mut request = Request::of(b"request", facts);
    let first = lists.decide(&engine, None, now, &mut request, None);
    assert_eq!(request.facts.priority, -100, "in the host's own request");
    assert_eq!(counted(&engine, Some(-100)), (1, 0), "judged as cut");
    assert!(counts_one(), "the first decision is counted");
    let held = first.pick().and_then(|pick| pick.targets.first());
    let held = *held.expect("a target");
    let mut again = Request::of(b"request", facts);
    let _ = lists.decide(&engine, None, now, &mut again, Some(&held));
    assert_eq!(again.facts.priority, -100, "the decode decided again too");
    assert!(counts_one(), "and it counts nothing");
}

/// Under `count-only` below full share, a pair decided without a lease sees existing bookings.
/// Its own part ends immediately because no lease event can release it.
#[test]
fn a_pair_decided_with_no_lease_at_a_share_under_one_is_counted_and_books_nothing() {
    let load_limits =
        json!({ "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = admitting(presets, 1, load_limits);
    let admission = document.admissions.get_mut("batch");
    admission.expect("the admission").share = 0.5;
    let engine = hosted(&document);
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = paired(&published, &classes);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        priority: -100,
        ..RequestFacts::default()
    };
    let stated = Request::of(b"request", facts);
    let now = Instant::now();
    let decide = || {
        let mut request = stated;
        lists.decide(engine, None, now, &mut request, None)
    };

    // At half share each prefill has one slot. Retaining both bookings would block the third pass.
    for _ in 0..4 {
        let own = decide();
        assert!(own.pick().is_some(), "no pick: {own:?}");
    }
    assert_eq!(
        counted(engine, Some(-100)),
        (4, 0),
        "the lists' own decision"
    );
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 4.0, 2)],
        "nothing stays booked"
    );

    let placing = request(-100, 0, WorkerLists::Pair(lists));
    let place = |_| engine.place(&placing).expect("a placement");
    let placed: Vec<_> = (0..2).map(place).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (6, 0),
        "a placed pair is counted once"
    );
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "two parts stand booked"
    );
    let own = decide();
    assert!(own.pick().is_some(), "placed at once: {own:?}");
    assert_eq!(
        counted(engine, Some(-100)),
        (6, 1),
        "judged against the room the kept bookings leave"
    );
    let asked = engine.decide_without_lease(&Hands(stated, lists), now);
    let (asked, _) = asked.expect("a decision");
    assert!(asked.pick().is_some(), "no pick: {asked:?}");
    assert_eq!(
        counted(engine, Some(-100)),
        (6, 2),
        "a deciding thread's first decision"
    );
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "neither books a part"
    );
    drop(placed);
}

/// Both entry points check the wires before any other decision test.
#[test]
fn a_pair_declined_for_its_wires_is_not_judged() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = paired(&published, &classes);
    let facts = RequestFacts {
        model: MODEL,
        phase: Phase::Prefill,
        priority: -100,
        ..RequestFacts::default()
    };
    let stated = Request::of(b"request", facts);
    // No worker of either list is dialed on the wire the request states.
    let mut undialed = stated;
    undialed.constraints.wire_modes = WireModes::ZMQ;
    let now = Instant::now();
    let asked = engine.decide_without_lease(&Hands(undialed, lists), now);
    let (asked, _) = asked.expect("an answer");
    assert!(asked.pick().is_none(), "not declined: {asked:?}");
    let leased = engine.decide_under(GatewayId::LOCAL, &Hands(undialed, lists), now);
    assert!(leased.is_ok(), "an answer");
    assert_eq!(
        counted(engine, Some(-100)),
        (0, 0),
        "declined ahead of the judge"
    );
    let leased = engine.decide_under(GatewayId::LOCAL, &Hands(stated, lists), now);
    assert!(leased.is_ok(), "an answer");
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "judged where no wire is stated"
    );
}

/// Waiting requests by worker index, sampled now.
fn queued(waiting: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&waiting| WorkerLoadResponse {
        sampled_at,
        ..one_rank_load_reqs_only(waiting, 0.0, 0.0)
    };
    let stated = waiting.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// The first ask uses the current snapshot. Later snapshots update limits without a request.
/// Here upkeep excludes workers whose reports exceed the view's age limit.
#[tokio::test(start_paused = true)]
async fn the_load_limits_follow_the_snapshots_and_the_upkeep_of_the_engines_task() {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    assert!(
        engine.spec().needs().loads,
        "the document asks for the reports"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&queued(&[3, 4]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    assert!(
        load_limits_of(engine).is_empty(),
        "no load limit ahead of a model's first ask"
    );
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&request).expect("a placement"));
    assert_eq!(load_limits_of(engine), [(7.0, 20.0, 2)]);
    assert_eq!(counted(engine, Some(-100)), (1, 0));

    feed.publish(&queued(&[3, 9]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(12.0, 20.0, 2)],
        "restated by the snapshot"
    );

    sleep(Duration::from_secs(16)).await;
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 0.0, 0)],
        "both reports are stale"
    );
    drop(engine.place(&request).expect("a placement"));
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 1),
        "no counted worker, no room"
    );

    // With no workers counted, held bands have no room. A fresh report restores one worker here.
    feed.publish(&queued(&[1]));
    settle().await;
    assert_eq!(load_limits_of(engine), [(1.0, 10.0, 1)]);
    task.abort();
}

/// Admission counts a pinned send hidden from the profile through upkeep until a report
/// sampled after dispatch accounts for it.
#[tokio::test(start_paused = true)]
async fn a_send_its_sessions_rule_keeps_from_the_profile_is_in_its_admissions_load_limit() {
    let load_limits =
        json!({ "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&queued(&[0, 0]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let talks = [("x-talk", "talk-1")];
    let sent = || {
        let request = PlaceRequest {
            headers: &talks,
            ..request(-100, 0, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement
    };
    let own_count_holds = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").untold_holds()
    };
    // The profile handles the first request for the key. The next follows the pin.
    let first = sent();
    assert_eq!(load_limits_of(engine), [(1.0, 20.0, 2)]);
    assert!(!own_count_holds(), "a send its stages hear of");
    let next = sent();
    assert!(Arc::ptr_eq(&next.worker, &first.worker), "the pin");
    assert!(own_count_holds(), "the admissions' own count took the send");
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)], "at its dispatch");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)], "behind a restate");
    feed.publish(&queued(&[0, 0]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 20.0, 2)],
        "ended by the reports"
    );
    drop((first, next));
    task.abort();
}

/// The admission count persists while a load limit counts sends, even if bindings change.
/// It must cover pinned sends still unreported and earlier picks dispatched after the change.
#[tokio::test(start_paused = true)]
async fn a_spec_that_drops_the_rule_keeps_the_sends_the_rule_kept() {
    let load_limits =
        || json!({ "single": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits());
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let (feed, channel) = monitor(&queued(&[0, 0]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let talks = [("x-talk", "talk-1")];
    let placed = || {
        let request = PlaceRequest {
            headers: &talks,
            ..request(-100, 0, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement")
    };
    let own_count_holds = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").untold_holds()
    };
    // Both pinned picks precede the spec change, but their dispatches straddle it.
    let mut first = placed();
    first.sent(Side::Single);
    let mut before = placed();
    before.sent(Side::Single);
    let mut behind = placed();
    assert!(Arc::ptr_eq(&behind.worker, &first.worker), "the pin");
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)]);

    let later = applied(&admitting(stock("round_robin"), 2, load_limits()));
    engine
        .apply(later)
        .expect("a number above the standing one");
    assert!(own_count_holds(), "the later engine went on from the count");
    // At full share under `count-only`, this placement populates the limits without adding a send.
    let fresh = placed();
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 20.0, 2)],
        "the kept send stands behind the apply"
    );
    sleep(Duration::from_secs(2)).await;
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 20.0, 2)],
        "and behind a restate"
    );
    behind.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(3.0, 20.0, 2)], "at its dispatch");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(load_limits_of(engine), [(3.0, 20.0, 2)], "behind a restate");
    feed.publish(&queued(&[0, 0]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 20.0, 2)],
        "ended by the reports"
    );
    drop((first, before, behind, fresh));
    task.abort();
}

/// Counts follow an admission name across spec changes. Removing it breaks continuity.
#[test]
fn a_count_goes_on_under_a_later_document_that_keeps_its_name() {
    let load_limits =
        || json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&admitting(stock("round_robin"), 1, load_limits()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        drop(engine.place(&request).expect("a placement"));
    };
    (0..3).for_each(|_| place());
    assert_eq!(counted(engine, Some(-100)), (3, 0));

    let kept = applied(&admitting(stock("random"), 2, load_limits()));
    engine.apply(kept).expect("a number above the standing one");
    assert_eq!(counted(engine, Some(-100)), (3, 0), "the name stands");
    place();
    assert_eq!(counted(engine, Some(-100)), (4, 0));

    let mut none = stock("round_robin");
    none.generation = 3;
    engine
        .apply(applied(&none))
        .expect("a number above the standing one");
    let mut told = 0;
    engine.admission_counts(|_| told += 1);
    assert_eq!(told, 0, "no admission, no count");
    place();

    let back = applied(&admitting(stock("round_robin"), 4, load_limits()));
    engine.apply(back).expect("a number above the standing one");
    assert_eq!(
        counted(engine, Some(-100)),
        (0, 0),
        "a name that comes back"
    );
    place();
    assert_eq!(counted(engine, Some(-100)), (1, 0));
}

/// An admission with no binding naming it is off.
#[test]
fn a_place_under_an_admission_that_is_on_is_not_one_pick() {
    let load_limits =
        || json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let place = |document: &PolicySpec| {
        let engine = hosted(document);
        match engine.spec().place_for(MODEL, Phase::Single) {
            Place::Alone(_) => None,
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            other => panic!("no place: {other:?}"),
        }
    };
    let on = admitting(stock("round_robin"), 1, load_limits());
    assert_eq!(place(&on), Some(InTheWay::Admission));
    let mut unnamed = on;
    unnamed.bindings[0].admission = None;
    assert_eq!(place(&unnamed), None);
}

/// Without the healthy filter, unsendable targets force all three decisions for one request.
#[test]
fn a_call_that_decides_again_judges_its_request_once() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    let profile = document.profiles.get_mut("round_robin");
    let filters = &mut profile.expect("the preset's profile").filter;
    filters.retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    let engine = hosted(&admitting(document, 1, load_limits));
    let list = pool(2);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    let (passed, would_hold) = counted(engine, Some(-100));
    assert_eq!(passed + would_hold, 1, "three decisions, one judgment");
}

struct Within {
    engine: OnceLock<&'static InProcess>,
    /// The workers of the requests placed from inside: all ready.
    workers: Arc<[Arc<dyn Worker>]>,
    /// Whether a pick of this picker stands inside another of its thread.
    inside: AtomicBool,
    /// The requests placed from inside that took a worker.
    placed: AtomicUsize,
}

/// Each outer pick places one request on its own ready workers, then returns the filtered
/// workers in list order.
struct PlacesWithin(Arc<Within>);

impl fmt::Debug for PlacesWithin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PlacesWithin")
    }
}

impl Lifecycle for PlacesWithin {}

impl Picker for PlacesWithin {
    fn name(&self) -> &'static str {
        "places-within"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        let within = &self.0;
        if !within.inside.swap(true, Ordering::Relaxed) {
            let engine = within.engine.get().expect("the engine stands");
            let members = PublishedList::new(Arc::clone(&within.workers));
            let own = request(-100, 0, WorkerLists::Single(members.lent()));
            if engine.place(&own).is_ok() {
                within.placed.fetch_add(1, Ordering::Relaxed);
            }
            within.inside.store(false, Ordering::Relaxed);
        }
        push_drawn(candidates, kept, out);
    }
}

/// A nested request starts its own call even inside another call's retry on the same thread.
#[test]
fn a_request_a_stage_places_inside_another_calls_later_ask_is_judged() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    let healthy = FilterSpec::Name("healthy".to_owned());
    for profile in document.profiles.values_mut() {
        profile.pick = "places-within".into();
        profile.filter.retain(|filter| *filter != healthy);
    }
    let within = Arc::new(Within {
        engine: OnceLock::new(),
        workers: pool(2),
        inside: AtomicBool::new(false),
        placed: AtomicUsize::new(0),
    });
    let mut catalog = StageRegistry::builtin();
    let picker = Arc::clone(&within);
    let added = catalog.picker("places-within", move || {
        Box::new(PlacesWithin(Arc::clone(&picker)))
    });
    added.expect("a free name");
    let document = admitting(document, 1, load_limits);
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )));
    assert!(within.engine.set(engine).is_ok(), "set once");
    let list = pool(2);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = request(-100, 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    let inside = within.placed.load(Ordering::Relaxed);
    assert!(inside >= 2, "the call decided again: {inside} decisions");
    let judged = u64::try_from(inside).expect("a small count") + 1;
    let (passed, would_hold) = counted(engine, Some(-100));
    assert_eq!(
        passed + would_hold,
        judged,
        "the call once, and each request placed from inside it once"
    );
}

/// With no sendable prefill, the pair exhausts its retries on the same request.
#[test]
fn a_pairs_call_that_decides_again_judges_its_pair_once() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let mut presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    for profile in presets.profiles.values_mut() {
        let filters = &mut profile.filter;
        filters.retain(|filter| *filter != FilterSpec::Name("healthy".to_owned()));
    }
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    for worker in prefills.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = PairLists {
        prefill: published[0].lent(),
        decode: published[1].lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let request = request(-100, 0, WorkerLists::Pair(lists));
    assert!(engine.place(&request).is_err(), "no prefill can be sent to");
    let (passed, would_hold) = counted(engine, Some(-100));
    assert_eq!(passed + would_hold, 1, "the call's asks, one judgment");
}

/// Naming a worker spends the spare attempts up front. The sole decision is still the first ask.
#[test]
fn a_request_that_names_its_worker_is_judged_once() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&admitting(stock("consistent_hashing"), 1, load_limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest {
        headers: &[("x-smg-target-worker", "1")],
        ..request(-100, 0, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[1]), "the named worker");
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "one decision, one judgment"
    );
}

/// An unleased placement can predate admission. Its owed send counts immediately under the
/// spec in force at dispatch.
#[test]
fn a_send_that_no_lease_states_is_in_the_load_limits_of_the_document_in_force() {
    let engine = hosted(&stock("power_of_two"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut early = place();
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let on = applied(&admitting(stock("power_of_two"), 2, load_limits));
    engine.apply(on).expect("a number above the standing one");
    let mut judged = place();
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
    early.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send that no lease states"
    );
    judged.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "a dispatch beside it"
    );
}

/// The `plain` binding bypasses admission. When counts serve only load limits, a plain pick
/// owes a send if a pool has already named any worker on its list. Otherwise it owes none,
/// even if the pool names a worker before dispatch. The limit then misses the send until
/// the worker reports it.
fn beside_a_plain_model(mut document: PolicySpec) -> PolicySpec {
    let mut plain = document.bindings[0].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);
    document
}

/// A thread takes lease IDs in runs. Only its first lease here advances the engine counter,
/// so both plain picks must precede that lease.
#[test]
fn a_place_beside_another_bindings_admission_owes_its_send_once_a_pool_names_its_list() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    let engine = hosted(&document);
    let words = engine.loaded().document;
    assert!(words.first_ask.owes_sends_unadmitted && !words.owes_sends_alone);
    assert!(
        words.first_ask.sends_serve_load_limits,
        "no stage reads a count"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ids = || engine.leases.0.load(Ordering::Relaxed);
    let before = ids();
    let plain = || {
        let request = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("plain", lists())
        };
        engine.place(&request).expect("a placement")
    };
    let mut early = [plain(), plain()];
    assert_eq!(ids(), before, "neither takes an id");
    let owed = early.each_ref().map(|placement| placement.owes_events());
    assert_eq!(owed, [false; 2], "no pool named a worker of the list");
    let mut judged = engine
        .place(&request(-100, 0, lists()))
        .expect("a placement");
    assert!(ids() > before, "the admission's own binding is leased");
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
    for placement in &mut early {
        placement.sent(Side::Single);
    }
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "a send placed ahead of the pool's first request moves no load limit"
    );
    let mut sent = 0.0;
    for mut placement in [plain(), plain()] {
        assert!(placement.owes_events(), "a send is owed");
        placement.sent(Side::Single);
        sent += 1.0;
        assert_eq!(
            load_limits_of(engine),
            [(sent, 200.0, 2)],
            "its worker's load limit"
        );
    }
    judged.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "a dispatch beside them"
    );
}

/// The two-row draw reads send counts across the list. Even before a pool names a worker,
/// these plain placements owe sends without taking lease IDs.
#[test]
fn a_decision_over_bare_facts_beside_another_bindings_admission_holds_no_lease() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = beside_a_plain_model(admitting(stock("power_of_two"), 1, load_limits));
    let engine = hosted(&document);
    let words = engine.loaded().document;
    let owed = (
        words.first_ask.owes_sends_unadmitted,
        words.owes_sends_alone,
    );
    assert_eq!(owed, (true, false), "beside an admission's load limits");
    assert!(
        !words.first_ask.sends_serve_load_limits,
        "a stage reads a count of sends"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ids = || engine.leases.0.load(Ordering::Relaxed);
    let before = ids();
    let plain = || {
        let request = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("plain", lists())
        };
        let placement = engine.place(&request).expect("a placement");
        assert!(placement.owes_events(), "a send is owed");
        placement
    };
    let mut early = [plain(), plain()];
    assert_eq!(ids(), before, "neither takes an id");
    let mut judged = engine
        .place(&request(-100, 0, lists()))
        .expect("a placement");
    assert!(ids() > before, "the admission's own binding is leased");
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
    let mut sent = 0.0;
    for placement in &mut early {
        placement.sent(Side::Single);
        sent += 1.0;
        assert_eq!(
            load_limits_of(engine),
            [(sent, 200.0, 2)],
            "its worker's load limit"
        );
    }
    judged.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "a dispatch beside them"
    );
}

fn beside_a_load_limit_of_sends(number: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    beside_a_plain_model(admitting(stock("round_robin"), number, load_limits))
}

/// With unchanged roles, pool membership for send accounting survives the push, even before
/// the admitted model's first request under the new spec.
#[test]
fn a_pushed_document_keeps_the_workers_its_standing_pools_named() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    drop(engine.place(&request(-100, 0, lists())));
    let pushed = applied(&beside_a_load_limit_of_sends(2));
    engine
        .apply(pushed)
        .expect("a number above the standing one");
    let plain = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", lists())
    };
    let mut placement = engine.place(&plain).expect("a placement");
    assert!(placement.owes_events(), "the push listed nobody anew");
    placement.sent(Side::Single);
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "nothing is missed"
    );
}

/// Upkeep removes members of a dropped list from the limits but remembers them for send
/// accounting across list replacements.
#[test]
fn a_pool_between_two_lists_of_its_host_keeps_its_workers_owing() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let next: Arc<[Arc<dyn Worker>]> = list.iter().cloned().collect();
    let first = PublishedList::new(Arc::clone(&list));
    drop(engine.place(&request(-100, 0, WorkerLists::Single(first.lent()))));
    drop((first, list));
    engine.upkeep(Instant::now());
    let members = PublishedList::new(Arc::clone(&next));
    let lists = || WorkerLists::Single(members.lent());
    let plain = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", lists())
    };
    let mut placement = engine.place(&plain).expect("a placement");
    assert!(placement.owes_events(), "the pool's workers stay named");
    placement.sent(Side::Single);
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "nothing is missed"
    );
}

/// A whole pass holds the panic of a read that restores a registration. It counts with the
/// upkeep's faults where it is held: at a sweep, and at the first request of another list.
#[test]
fn a_restoring_read_that_panics_counts_an_upkeep_fault_where_it_is_held() {
    use crate::engine::{
        decision_engine::DecisionEngine, framework::admission::tests::interleaved::at_the_url,
    };

    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let (standing, replaced) = (pool(1), pool(1));
    let first = PublishedList::new(Arc::clone(&standing));
    drop(engine.place(&request(-100, 0, WorkerLists::Single(first.lent()))));
    let second = PublishedList::new(Arc::clone(&replaced));
    drop(engine.place(&request(-100, 0, WorkerLists::Single(second.lent()))));
    // The key holds the dropped list's object: each whole pass restores the standing one.
    drop((second, replaced));
    at_the_url(|| panic!("the sweep's restoring read"));
    engine.upkeep(Instant::now());
    assert_eq!(engine.upkeep_faults(), 1, "the sweep counts the read");

    // The joining list's own read passes, and the restoring read behind it panics.
    let other: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(&url(1), MODEL)]);
    let third = PublishedList::new(Arc::clone(&other));
    at_the_url(|| at_the_url(|| panic!("the join's restoring read")));
    let placed = engine.place(&request(-100, 0, WorkerLists::Single(third.lent())));
    assert!(placed.is_ok(), "the joining list's request is placed");
    assert_eq!(engine.upkeep_faults(), 2, "the join counts the read");
    assert_eq!(engine.faults(), 0, "no decision panicked");
    engine.upkeep(Instant::now());
    assert_eq!(
        engine.upkeep_faults(),
        2,
        "a sweep that restores counts none"
    );
}

/// These cases stay within the report age limit.
fn beside_a_load_limit_of_reports() -> PolicySpec {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    document.view.max_report_age_ms = Some(15_000);
    document
}

/// Returns whether the plain placement owed an event.
fn plain_sent(engine: &'static InProcess, list: &PublishedList) -> bool {
    let request = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", WorkerLists::Single(list.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    let owed = placement.owes_events();
    placement.sent(Side::Single);
    owed
}

/// Name the list's workers to the pool without dispatching a request.
fn judged_over(engine: &'static InProcess, list: &PublishedList) {
    let request = request(-100, 0, WorkerLists::Single(list.lent()));
    drop(engine.place(&request).expect("a placement"));
}

/// Reports from both workers sampled after all three sends cover the two early sends and
/// retire the one already counted.
#[tokio::test(start_paused = true)]
async fn a_send_ahead_of_its_pools_first_request_is_stated_by_its_workers_report() {
    let engine = hosted(&beside_a_load_limit_of_reports());
    assert!(engine.loaded().document.first_ask.sends_serve_load_limits);
    let members = PublishedList::new(pool(2));
    let (feed, channel) = monitor(&queued(&[0, 0]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let early = [plain_sent(engine, &members), plain_sent(engine, &members)];
    assert_eq!(early, [false; 2], "no pool named a worker of the list");
    judged_over(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 20.0, 2)],
        "short by the two sends"
    );
    assert!(plain_sent(engine, &members), "a pool names its workers");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 20.0, 2)],
        "a send that is owed"
    );
    sleep(Duration::from_secs(2)).await;
    feed.publish(&queued(&[2, 1]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 20.0, 2)],
        "the reports state them"
    );
    task.abort();
}

/// Until the pool names the new worker, a plain pick still owes no send if its list shares
/// no other worker with a pool.
#[tokio::test(start_paused = true)]
async fn a_send_to_a_worker_ahead_of_its_pools_next_request_is_stated_by_its_report() {
    let engine = hosted(&beside_a_load_limit_of_reports());
    let (feed, channel) = monitor(&queued(&[0, 0, 0]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let all = pool(3);
    let listing = |places: &[usize]| {
        let workers = places.iter().map(|&at| Arc::clone(&all[at]));
        PublishedList::new(workers.collect())
    };
    let (pooled, plain) = (listing(&[0]), listing(&[1]));
    judged_over(engine, &pooled);
    assert!(!plain_sent(engine, &plain), "a list of no pool's worker");
    // The third registers for both models: each model's next list holds it.
    let (pooled, plain) = (listing(&[0, 2]), listing(&[1, 2]));
    let early = [plain_sent(engine, &plain), plain_sent(engine, &plain)];
    assert_eq!(early, [false; 2], "no pool named the new worker");
    // Round robin sends one of the two early requests to the new worker.
    judged_over(engine, &pooled);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 20.0, 2)],
        "short by its one send"
    );
    sleep(Duration::from_secs(2)).await;
    feed.publish(&queued(&[0, 2, 1]));
    settle().await;
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 20.0, 2)],
        "its report states it"
    );
    assert!(plain_sent(engine, &plain), "a pool names its worker");
    task.abort();
}

/// The new stage inherits only sends the previous counts held. It misses unowed sends in
/// flight until it reads a report sampled after them.
#[test]
fn a_stage_that_a_pushed_document_brings_reads_no_send_that_owed_none() {
    use crate::engine::{records::worker_id, view::LoadRow};
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    assert!(!plain_sent(engine, &members), "no pool named its worker");
    judged_over(engine, &members);
    assert!(plain_sent(engine, &members), "a pool names its workers");
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let pushed = beside_a_plain_model(admitting(stock("power_of_two"), 2, load_limits));
    let pushed = engine.apply(applied(&pushed));
    pushed.expect("a number above the standing one");
    let words = engine.loaded().document;
    assert!(
        !words.first_ask.sends_serve_load_limits,
        "a stage reads a count of sends"
    );
    // `sampled` uses the engine clock in microseconds. `None` means no report.
    let read = |sampled: Option<u64>| {
        let document = engine.in_force();
        let counts = document.spec.engine().sent_credits.iter();
        let over = counts.map(|count| {
            let pass = count.pass(&RequestFacts::default());
            let row = |worker: &Arc<dyn Worker>| Candidate {
                id: worker_id(worker.as_ref()),
                load: sampled.map(|_| LoadRow::default()),
                load_sampled_at_micros: sampled.unwrap_or(0),
                ..Candidate::default()
            };
            let sent = list.iter().map(|worker| pass.of(&row(worker)).requests);
            sent.map(u64::from).sum::<u64>()
        });
        over.collect::<Vec<u64>>()
    };
    let held = read(None);
    assert!(!held.is_empty(), "the stage's count stands");
    assert_eq!(held, vec![1; held.len()], "the send that was owed, alone");
    // A report sampled a minute behind the sends, past any report delay.
    let behind = Instant::now() + Duration::from_secs(60);
    let held = read(Some(engine.clock.micros(behind)));
    assert_eq!(held, vec![0; held.len()], "the report states both sends");
}

/// A profile bound to an admission load limit that reads sends may set `sent_ttl_ms` and
/// `sent_report_delay_ms` even when no stage in that profile reads the count; an unadmitted
/// sibling profile with no send-reading stage is still refused.
#[test]
fn a_spec_whose_counts_serve_its_load_limits_alone_accepts_sent_settings_on_bound_profiles_only() {
    let mut document = beside_a_load_limit_of_sends(1);
    for profile in document.profiles.values_mut() {
        profile.sent_ttl_ms = Some(1_000);
        profile.sent_report_delay_ms = Some(50);
    }
    let catalog = StageRegistry::builtin();
    let built = AppliedSpec::validate_in(&document, &catalog, &[])
        .expect("bound load limit reads sent.requests");
    assert!(built.engine().sends_serve_load_limits());
    assert_eq!(built.engine().sent_credits[0].settings.ttl_ms, Some(1_000));
    assert_eq!(
        built.engine().sent_credits[0].settings.report_delay_ms,
        Some(50)
    );

    // Give the unadmitted `plain` binding its own profile with `sent_ttl_ms`: refused.
    let mut plain_profile = document.profiles["round_robin"].clone();
    plain_profile.sent_report_delay_ms = None;
    document
        .profiles
        .insert("plain_only".to_owned(), plain_profile);
    document.bindings[0].profile = Some("plain_only".into());
    let refused = AppliedSpec::validate_in(&document, &catalog, &[]).err();
    let why = format!("{:?}", refused.expect("unadmitted profile has no reader"));
    assert!(why.contains("profiles.plain_only.sent_ttl_ms"), "{why}");
}

/// The plain pick can bypass request construction. The admitted model needs a decision,
/// as does a plain pick that finds no worker.
#[test]
fn a_place_beside_another_bindings_admission_is_asked_ahead_of_its_maker() {
    use crate::engine::{decision::ShedReason, in_process::document::SingleFirst, Unplaced};
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let alone = admitting(stock("round_robin"), 1, load_limits);
    let first = hosted(&alone).in_force().single_first;
    assert_eq!(first, SingleFirst::Decision, "no place one pick decides");
    let engine = hosted(&beside_a_plain_model(alone));
    assert_eq!(engine.in_force().single_first, SingleFirst::Owing);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let plain = || PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", lists())
    };
    let mut went = [0_u64; 4];
    for _ in 0..8 {
        let placement = engine.place(&plain()).expect("a placement");
        assert!(!placement.owes_events(), "no send is owed");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken);
        went[at.expect("a worker of the list")] += 1;
    }
    assert_eq!(went, [2; 4], "the rotation's turns");
    assert_eq!(counted(engine, Some(-100)), (0, 0), "none is judged");
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    let (passed, would_hold) = counted(engine, Some(-100));
    assert_eq!(passed + would_hold, 1, "one decision, one judgment");
    let placement = engine.place(&plain()).expect("a placement");
    assert!(placement.owes_events(), "a send is owed");
    drop(placement);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&plain()).err(), Some(shed));
}

/// A route rule forces a decision first, even when its pass can pick the place.
#[test]
fn a_pick_inside_a_decision_owes_its_send_once_a_pool_names_its_list() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    assert!(engine.loaded().document.first_ask.sends_serve_load_limits);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let admits = |_: &dyn Worker| true;
    let ruled = || PlaceRequest {
        priority: -100,
        admits: Some(&admits),
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    };
    let early = engine.place(&ruled()).expect("a placement");
    assert!(!early.owes_events(), "no pool named a worker of the list");
    judged_over(engine, &members);
    let later = engine.place(&ruled()).expect("a placement");
    assert!(later.owes_events(), "a send is owed");
}

/// A cached no-pick result applies only to its model. A different model on the same list
/// consults the spec and may still use one pick.
#[test]
fn a_list_whose_word_names_no_pick_is_asked_a_decision_by_that_words_model_alone() {
    use crate::engine::in_process::document::SingleFirst;
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    let engine = hosted(&document);
    assert_eq!(engine.in_force().single_first, SingleFirst::Owing);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    for asked in 1..=3 {
        let judged = engine.place(&request(-100, 0, lists()));
        assert!(judged.is_ok(), "the admission's own request is placed");
        let (passed, would_hold) = counted(engine, Some(-100));
        assert_eq!(passed + would_hold, asked, "one judgment a request");
    }
    let plain = || PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", lists())
    };
    let mut went = [0_u64; 4];
    for _ in 0..8 {
        let placement = engine.place(&plain()).expect("a placement");
        assert!(placement.owes_events(), "a send is owed");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken);
        went[at.expect("a worker of the list")] += 1;
    }
    assert_eq!(went, [2; 4], "the rotation's turns");
    let (passed, would_hold) = counted(engine, Some(-100));
    assert_eq!(passed + would_hold, 3, "no plain request is judged");
    let admits = |_: &dyn Worker| true;
    let ruled = PlaceRequest {
        admits: Some(&admits),
        ..plain()
    };
    assert!(engine.place(&ruled).is_ok(), "a request that states a rule");
}

/// With an unordered picker, a rejected worker joins the misses. The retry makes a full
/// decision over workers the rule accepts. Only the leased placement owes a send here.
#[test]
fn a_rule_that_refuses_a_pick_beside_an_admission_is_answered_by_a_leased_decision() {
    use crate::engine::records::worker_id;
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = beside_a_plain_model(admitting(stock("random"), 1, load_limits));
    let engine = hosted(&document);
    assert!(engine.loaded().document.first_ask.owes_sends_unadmitted);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ids = || engine.leases.0.load(Ordering::Relaxed);
    // Reject whichever worker the random draw names first.
    let refused = OnceLock::new();
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        *refused.get_or_init(|| id) != id
    };
    let before = ids();
    let ruled = PlaceRequest {
        priority: -100,
        admits: Some(&admits),
        ..PlaceRequest::of("plain", lists())
    };
    let mut placement = engine.place(&ruled).expect("a placement");
    let turned = refused.get().copied().expect("the rule was asked");
    let taken = worker_id(placement.worker.as_ref());
    assert_ne!(taken, turned, "a worker the rule takes");
    assert!(ids() > before, "the decision behind the miss is leased");
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(load_limits_of(engine), [(0.0, 400.0, 4)]);
    placement.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(1.0, 400.0, 4)], "the one send");
}

/// The plain pick reports no cached share, so its send counts the whole prompt like the
/// leased dispatch here.
#[test]
fn a_send_owed_under_no_lease_is_in_a_load_limit_of_the_tokens_left_to_prefill() {
    use crate::engine::Prompt;
    let load_limits =
        json!({ "single": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }] });
    let document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    let engine = hosted(&document);
    let words = engine.loaded().document;
    assert!(words.first_ask.owes_sends_unadmitted);
    assert!(
        words.first_ask.sends_serve_load_limits,
        "no stage reads a count"
    );
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ids = [7_u32; 300];
    let prompt = Prompt {
        tokens: Some(&ids),
        ..Prompt::NONE
    };
    let held = PlaceRequest {
        prompt,
        ..request(-100, 0, lists())
    };
    let mut judged = engine.place(&held).expect("a placement");
    assert_eq!(counted(engine, Some(-100)), (1, 0), "sized whole, it fits");
    assert_eq!(load_limits_of(engine), [(0.0, 8192.0, 2)]);
    let plain = PlaceRequest {
        prompt,
        ..PlaceRequest::of("plain", lists())
    };
    let mut owed = engine.place(&plain).expect("a placement");
    assert!(owed.owes_events(), "a send is owed");
    owed.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(300.0, 8192.0, 2)],
        "by its worker"
    );
    judged.sent(Side::Single);
    assert_eq!(
        load_limits_of(engine),
        [(600.0, 8192.0, 2)],
        "a dispatch too"
    );
}

/// Every lifecycle end of an unleased counts send reports send and end once in order.
#[test]
fn an_unleased_counts_send_reports_send_and_end_once_through_every_end() {
    use ended::swept;

    use crate::tracking::lease::{Outcome, TransportClass};

    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    let engine = hosted(&document);
    assert!(engine.loaded().document.first_ask.owes_sends_unadmitted);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    let ok = || Outcome::reported(200, TransportClass::Ok);

    // One leased send names the pool and stays standing so double-ends show up.
    let mut standing = engine.place(&request(-100, 0, lists())).expect("leased");
    standing.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)]);

    let place = || {
        let asked = PlaceRequest::of("plain", lists());
        let placement = engine.place(&asked).expect("unleased placement");
        assert!(!placement.leased() && placement.owes_events());
        placement
    };

    // 1. Dropped unsent: zero sends, zero ends.
    drop(place());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "dropped unsent");

    // 2. Sent then ended: one send, one end; repeated calls and drop say nothing.
    let mut sent_ended = place();
    sent_ended.sent(Side::Single);
    sent_ended.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "sent once");
    assert!(sent_ended.owes_events());
    sent_ended.ended(Side::Single, ok());
    assert!(!sent_ended.owes_events());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "ended once");
    sent_ended.ended(Side::Single, ok());
    drop(sent_ended);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "no second end");

    // 3. Sent then dropped without an explicit end: one send, one end at drop.
    let mut sent_dropped = place();
    sent_dropped.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "sent");
    drop(sent_dropped);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "ended at drop");

    // 4. Ended unsent: send is counted first, then ended once.
    let mut ended_unsent = place();
    ended_unsent.ended(Side::Single, ok());
    assert!(!ended_unsent.owes_events());
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "send counted before end"
    );
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "ended once");
    drop(ended_unsent);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "drop adds none");

    // 5. Split into sides: unsent side leaves nothing; sent side counts and ends once.
    let (unsent_side, decode) = place().kept().sides();
    assert!(decode.is_none());
    drop(unsent_side);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "unsent side");

    let (mut sent_side, decode) = place().kept().sides();
    assert!(decode.is_none());
    sent_side.sent();
    sent_side.sent();
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "side sent once");
    drop(sent_side);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "side ended once");

    // 6. Concurrent placements and cross-thread drop reuse rooms with no stale state.
    let mut pair = [place(), place()];
    pair[0].sent(Side::Single);
    pair[1].sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(3.0, 200.0, 2)], "two in flight");
    let [first, second] = pair;
    let first = first.kept();
    let second = second.kept();
    std::thread::spawn(move || drop(first))
        .join()
        .expect("worker joined");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "one left");
    drop(second);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "both ended");

    drop(standing);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// Pass both sent placements to `then`, leased first. The host's string tree records the
/// leased worker as holding the entire text when the unleased pick reads it.
fn owed_behind_a_leased_send_of_text(
    then: impl FnOnce(&'static InProcess, Placement<'_>, Placement<'_>),
) {
    use crate::engine::{
        in_process::single::tests::{lending_text, Words},
        Prompt,
    };
    let load_limits =
        json!({ "single": [{ "limit": 8192, "metrics": [{ "name": "sent.uncached_tokens" }] }] });
    let document = beside_a_plain_model(admitting(stock("cache_aware"), 1, load_limits));
    let (engine, _tree) = lending_text(applied(&document));
    let engine: &'static InProcess = Box::leak(Box::new(engine));
    assert!(engine.loaded().document.first_ask.owes_sends_unadmitted);
    let members = PublishedList::new(pool(2));
    let lists = || WorkerLists::Single(members.lent());
    // Four bytes a token: a text of 4,096 tokens.
    let text = "a".repeat(16_384);
    let entry = Words(&text);
    let prompt = Prompt {
        text: Some(entry.0),
        entry: Some(&entry),
        ..Prompt::NONE
    };
    let leased = PlaceRequest {
        prompt,
        ..request(-100, 0, lists())
    };
    let mut leased = engine.place(&leased).expect("a placement");
    leased.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(4096.0, 16384.0, 2)], "a miss");
    let plain = PlaceRequest {
        prompt,
        ..PlaceRequest::of("plain", lists())
    };
    let mut owed = engine.place(&plain).expect("a placement");
    assert!(owed.owes_events(), "a send is owed");
    assert!(Arc::ptr_eq(&owed.worker, &leased.worker), "its holder");
    assert_eq!(owed.overlap.blocks, owed.overlap.of, "held whole");
    owed.sent(Side::Single);
    then(engine, leased, owed);
}

/// For text alone here, `sent.uncached_tokens` subtracts cached tokens from the estimate.
/// A full hit still counts the floor, including after upkeep.
#[test]
fn a_send_of_text_owed_under_no_lease_counts_what_its_holder_leaves() {
    owed_behind_a_leased_send_of_text(|engine, _leased, _owed| {
        let floored = [(4096.0 + 1024.0, 16384.0, 2)];
        assert_eq!(load_limits_of(engine), floored, "the floor");
        engine.admitted_swept(Instant::now());
        assert_eq!(load_limits_of(engine), floored, "by the count too");
    });
}

/// The end must use the same cached share as dispatch to return exactly the floor before
/// any report arrives.
#[test]
fn the_end_of_a_send_of_text_owed_under_no_lease_gives_back_what_it_counted() {
    owed_behind_a_leased_send_of_text(|engine, leased, owed| {
        engine.admitted_swept(Instant::now());
        let floored = [(4096.0 + 1024.0, 16384.0, 2)];
        assert_eq!(load_limits_of(engine), floored, "the floor");
        drop(owed);
        engine.admitted_swept(Instant::now());
        assert_eq!(
            load_limits_of(engine),
            [(4096.0, 16384.0, 2)],
            "its end takes the floor out, ahead of any report"
        );
        drop(leased);
        engine.admitted_swept(Instant::now());
        assert_eq!(load_limits_of(engine), [(0.0, 16384.0, 2)]);
    });
}
