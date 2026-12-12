//! The cases of the admission step of the engine over worker lists: a
//! request of a held band is judged ahead of its decision, counted and
//! placed at once, and the load limits follow the sends, the load snapshots the
//! engine's task takes, its upkeep and a later document.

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
mod shared;
mod told;
mod window;

/// `document` under the generation `number`, whose first binding names
/// the admission `batch`: on, under `count-only`, holding every band under
/// zero, with `load_limits`.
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

/// `document` as applied by a host that states each request's priority
/// band.
fn applied(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().stating_priorities();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

/// The engine of `document`, as its host holds it: for the life of the
/// process.
fn hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied(document))))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (0..workers).map(url);
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

/// What `engine` counted of the admission `batch` in `band`: the requests
/// that passed, then those it would hold.
fn counted(engine: &InProcess, band: Option<i32>) -> (u64, u64) {
    let mut counts = (0, 0);
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == band {
            match row.result {
                AdmissionResult::Passed => counts.0 = row.count,
                AdmissionResult::WouldHold => counts.1 = row.count,
                // The answers of an admission that holds requests.
                AdmissionResult::Held
                | AdmissionResult::Full
                | AdmissionResult::Closed
                | AdmissionResult::BandFull => {}
            }
        }
    });
    counts
}

/// Each load limit of `engine` as a reader is told it: its use, its ceiling and
/// the workers it counts.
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

/// One request of the band `priority` over `lists`, at the decision
/// `attempt` of its call.
fn request(priority: i32, attempt: u8, lists: WorkerLists<'_>) -> PlaceRequest<'_> {
    PlaceRequest {
        priority,
        attempt,
        ..PlaceRequest::of(MODEL, lists)
    }
}

/// A request of a band its admission holds is judged against the load limits
/// ahead of its decision and counted by the answer. Under `count-only` it is
/// placed at once whatever the answer: a request with room for its part
/// passes, and one with none is counted as one the admission would hold.
/// A send is in its load limit from its dispatch on. A request of a band the
/// admission does not hold is not judged, and neither is a later decision
/// of a call.
#[test]
fn a_request_of_a_held_band_is_judged_counted_and_placed_at_once() {
    // Two workers of two sends each: the load limit's ceiling is four.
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
    // A band under zero that is none of the contract's four is counted
    // with every other such band.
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
    // Windows of 2 and 6: a half of each is 1 and 3. The rotation sends by turns, and the
    // worker of 6 has the fifth.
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
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 4.0, 2)],
        "2 over 1, 2 under 3"
    );
    let fifth = sent();
    assert_eq!(counted(engine, Some(-100)), (5, 0), "one stood under its 3");
    let sixth = sent();
    assert_eq!(
        counted(engine, Some(-100)),
        (5, 1),
        "each at its own ceiling"
    );
    drop((first, fifth, sixth));
}

/// The admission of a pair's caller in these cases: every worker is
/// admitted.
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

/// A side's list of `count` ready workers of `worker_type`.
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

/// A pair is judged once, ahead of its two sides, over both roles:
/// its prefills' load limit reads the prefills and its decodes' load limit
/// the decodes, and each side's send is in its own side's load limit. A
/// load limit that is at its ceiling makes the answer for the pair.
#[test]
fn a_pair_is_judged_once_over_the_pool_of_each_side() {
    // Two prefills of one send each, and two decodes of two.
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

/// The lists of a pair's caller over `published`, the prefills' list and
/// then the decodes': every worker is admitted, and its host holds
/// neither side to places.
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

/// A pair whose binding names an admission that is on is judged behind
/// its entry, ahead of its decision and not in it, and is then decided as
/// any pair is: by its draws where its binding's pair draws. The binding
/// keeps its word of the draw. A pair decided by its draws over 8 and 8
/// under a pick of two writes the rows they ask about, some and never
/// all, where a whole pass writes sixteen.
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

/// A pair of a band its admission does not hold is counted in no row, and
/// its first decision enters its lists' workers in the load limits all the
/// same: the load limits are told from the model's first request on,
/// whatever its band.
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

/// A pair's request stated ahead with the lists its host hands for it, as
/// a deciding thread hands the engine one.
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

/// A pair's first decision is judged at the entries that issue no lease
/// too: the lists' own decision ([`PairLists::decide`]) and the one a
/// deciding thread asks ([`InProcess::decide_without_lease`]). No call
/// says there that it decides again, so each first decision is judged,
/// once.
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

/// A pair that its host hands made, over its own lists, is cut to its
/// tenant's highest band ahead of the judge, in the host's own request
/// (`tenants`). The admission counts it in the band it was cut to, and
/// the engine counts the first decision whose band it lowered. The decode
/// decided again is cut too, and counts nothing.
#[test]
fn a_pair_handed_made_is_judged_in_its_band_as_cut_to_its_tenants_highest() {
    let load_limits =
        json!({ "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = admitting(presets, 1, load_limits);
    let highest = TenantSpec {
        max_priority: Some(-100),
    };
    document.tenants.insert("*".to_owned(), highest);
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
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
    // Whether the engine's page counts one request as cut.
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

/// Under `count-only` at a `share` under 1 a pair's first decision is judged
/// at the entries that issue no lease too. It is counted against the room
/// that the kept bookings leave, and its own part ends at once: no
/// lease's word would end it.
#[test]
fn a_pair_decided_with_no_lease_at_a_share_under_one_is_counted_and_books_nothing() {
    // Two prefills of two sends each: this host's half of a prefill's room
    // is one.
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

    // Four in a row pass: a part that stayed booked on each prefill would
    // leave the third no room.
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

    // Two placed pairs keep their parts booked, one on each prefill: this
    // host's half of each.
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

/// A pair that its decision declines for its wires is not judged: the
/// decline stands ahead of every test of the decision, at the entry that
/// issues a lease and at a deciding thread's. The same request with no
/// wire stated is judged at the entry that issues a lease.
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

/// One report a worker of the list: the worker at each place with that
/// many requests waiting, sampled now.
fn queued(waiting: &[i32]) -> HashMap<String, WorkerLoadResponse> {
    let sampled_at = Some(tokio::time::Instant::now().into_std());
    let report = |&waiting| WorkerLoadResponse {
        sampled_at,
        ..one_rank_load_reqs_only(waiting, 0.0, 0.0)
    };
    let stated = waiting.iter().map(report).enumerate();
    stated.map(|(at, report)| (url(at), report)).collect()
}

/// The load limits read the load snapshots the engine's own task takes of
/// its host's channel: a list's first ask reads its workers' reports in the
/// snapshot at hand, and each later snapshot restates the load limits with
/// no request. The task's upkeep takes a worker out of a load limit once
/// its report is older than the view's limit. A load limit that counts no
/// worker has no room: its gate reads closed for the bands the admission
/// holds.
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

    // A fresh report of one worker opens the gate again for that worker.
    feed.publish(&queued(&[1]));
    settle().await;
    assert_eq!(load_limits_of(engine), [(1.0, 10.0, 1)]);
    task.abort();
}

/// A request that its binding's sessions rule places alone and keeps from
/// the profile is told to no count of sends: the admissions' own count
/// takes its send. So its load limit counts it from its dispatch on, and behind
/// the restates of the engine's upkeep, until a report sampled behind the
/// send states it.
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
    // The key's first request is its profile's: a count of sends takes it.
    let first = sent();
    assert_eq!(load_limits_of(engine), [(1.0, 20.0, 2)]);
    assert!(!own_count_holds(), "a send its stages hear of");
    // Its next follows the pin: the rule places it alone.
    let next = sent();
    assert!(Arc::ptr_eq(&next.worker, &first.worker), "the pin");
    assert!(own_count_holds(), "the admissions' own count took the send");
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)], "at its dispatch");
    // The upkeep restates the load limits: each count states its send.
    sleep(Duration::from_secs(2)).await;
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)], "behind a restate");
    // A report of each worker sampled behind the sends ends both.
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

/// A spec that drops the sessions rule keeps the sends that rule kept from
/// the profile. The admissions' own count stands for a load limit that counts
/// sends, whatever the bindings say, and the later engine goes on from the
/// standing one's. So a kept send that no report states yet stays in its
/// load limit behind the apply, and a pick the earlier spec kept is counted at
/// its send behind the apply too.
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
    // The key's first request is its profile's. The next two follow the
    // pin: the rule keeps both from the profile. One goes ahead of the
    // apply, and one waits for its send.
    let mut first = placed();
    first.sent(Side::Single);
    let mut before = placed();
    before.sent(Side::Single);
    let mut behind = placed();
    assert!(Arc::ptr_eq(&behind.worker, &first.worker), "the pin");
    assert_eq!(load_limits_of(engine), [(2.0, 20.0, 2)]);

    // The later spec states no sessions rule.
    let later = applied(&admitting(stock("round_robin"), 2, load_limits()));
    engine
        .apply(later)
        .expect("a number above the standing one");
    assert!(own_count_holds(), "the later engine went on from the count");
    // A request of the later spec makes its load limits: its stages place it,
    // and under `count-only` it adds nothing ahead of its send.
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
    // The pick the earlier spec kept goes: the count takes its send.
    behind.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(3.0, 20.0, 2)], "at its dispatch");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(load_limits_of(engine), [(3.0, 20.0, 2)], "behind a restate");
    // A report of each worker sampled behind the sends ends the three.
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

/// A count is its admission's, by name: a later document that keeps the
/// name goes on from the count, whatever else it changes. A document that
/// names no admission tells no count. A name that comes back in a later
/// document starts at zero.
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

/// A place whose binding names an admission that is on asks more of a
/// decision than one pick of its picker, and says so by name. The same
/// admission with no binding that names it is off, and leaves the place
/// as it was: one pick.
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

/// A call that decides again decides the same request: where none of a
/// decision's targets can be sent to, the call makes three decisions,
/// and its request is judged and counted once.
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

/// What [`PlacesWithin`] places from inside a decision, and what it keeps
/// of it.
struct Within {
    /// The engine, once it stands.
    engine: OnceLock<&'static InProcess>,
    /// The workers of the requests placed from inside: all ready.
    workers: Arc<[Arc<dyn Worker>]>,
    /// Whether a pick of this picker stands inside another of its thread.
    inside: AtomicBool,
    /// The requests placed from inside that took a worker.
    placed: AtomicUsize,
}

/// A picker that names every worker the filters keep, in the list's
/// order. From inside each pick it is asked for a request it did not
/// place itself, it places one request of its own, over its own workers.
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

/// A request is judged at the first ask of its own call. A stage may place
/// a request from inside a decision of its thread, and that decision may
/// be another call's later ask: the call that asks again is judged once,
/// and each request placed from inside one of its decisions is judged once
/// too, at whichever ask it stands inside.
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
    let mut catalog = StageRegistry::builtin().stating_priorities();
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

/// A pair's call that decides again judges its pair once: no prefill can
/// be sent to, so the call makes every ask it has, and each ask behind the
/// first decides the same request.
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

/// A request that names its worker is judged as any other. Its call makes
/// one decision and spends its other asks ahead of it: that decision is
/// the call's first ask all the same.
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

/// A placement that holds no lease states its send by itself, and the
/// engine in force at the send counts it. Made under a document that turns
/// no admission on, it may be sent under a later one that turns one on.
/// The send is then in that document's load limits at once, as a dispatch is,
/// and not first at its worker's next restate.
#[test]
fn a_send_that_no_lease_states_is_in_the_load_limits_of_the_document_in_force() {
    let engine = hosted(&stock("power_of_two"));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    // Placed under no admission: the placement owes its send alone.
    let mut early = place();
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    let on = applied(&admitting(stock("power_of_two"), 2, load_limits));
    engine.apply(on).expect("a number above the standing one");
    // A request of the held band is judged: its list staffs the load limits.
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

/// `document` with a binding of the model `plain` ahead of its own: a copy
/// of its first binding that names no admission. A request of `plain` is
/// then placed beside the admission every other model's binding names.
fn beside_a_plain_model(mut document: PolicySpec) -> PolicySpec {
    let mut plain = document.bindings[0].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);
    document
}

/// The place one pick decides for a request whose own binding names no
/// admission holds no lease for the admission of another binding: it
/// takes no id of the engine's counter. Its placement owes its send where
/// a pool of that admission's load limits ever named a worker of its list: the
/// load limit holds that send at once, as it holds a dispatch. A request of the
/// binding that names the admission keeps its lease.
///
/// The document's counts of sends serve its load limits alone, so a list no
/// pool named owes no send: no load limit reads it. The two requests placed
/// ahead of the pool's first request owe none, and their sends move no load
/// limit when the pool's list then names their workers: the load limit is
/// short by them until a report of each worker states them. Each request
/// placed behind that first request owes its send.
///
/// A thread takes its ids in runs, so the counter moves at a thread's
/// first lease of an engine and at no lease behind it: the two early
/// requests are placed ahead of every lease.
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
    // First attempts: one pick decides the place of each.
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
    // A request of the held band is judged: its list staffs the load limits,
    // and names the list's workers from here on.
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

/// A decision made with no request built holds no lease beside another
/// binding's admission either. The model with no admission is decided over
/// its request's bare facts, by a draw of two rows: its placement takes no
/// id of the engine's counter and owes its send, and the load limit of the
/// other binding's admission holds that send at once, as it holds a
/// dispatch. A request of the binding that names the admission keeps its
/// lease.
///
/// The draw reads a count of sends over every worker of its list, so the
/// document's counts serve more than its load limits
/// (`FirstAsk::sends_serve_load_limits` says no). Each such place owes its send
/// whether or not a pool named a worker of its list: the two requests
/// placed ahead of the pool's first request owe theirs.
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
    // A request of the held band is judged: its list staffs the load limits.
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

/// The document of the cases below: `round_robin` under the generation
/// `number`, an admission whose one load limit counts sends at its first
/// binding, and a binding of the model `plain` that names none.
fn beside_a_load_limit_of_sends(number: u64) -> PolicySpec {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] });
    beside_a_plain_model(admitting(stock("round_robin"), number, load_limits))
}

/// A pushed document that names the same roles lists nobody anew: the
/// workers the standing pools' lists named go on with the counts of sends.
/// A plain request placed behind the push, ahead of every request of the
/// admission's model under the new document, owes its send, and the load limit
/// holds that send when its pool is first asked. A plain push misses
/// nothing.
#[test]
fn a_pushed_document_keeps_the_workers_its_standing_pools_named() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = || WorkerLists::Single(members.lent());
    // The pool's first request names the list's workers.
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
    // The pool's first request under the pushed document reads that send.
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "nothing is missed"
    );
}

/// Between two lists of its host a pool is that pool still. A member whose
/// list fell leaves the load limits at the upkeep's pass, and stays among the
/// workers a pool's list named: a plain request over the host's next list
/// of those workers owes its send, and the load limit holds that send when the
/// pool takes the list. A list made anew misses nothing.
#[test]
fn a_pool_between_two_lists_of_its_host_keeps_its_workers_owing() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let next: Arc<[Arc<dyn Worker>]> = list.iter().cloned().collect();
    let first = PublishedList::new(Arc::clone(&list));
    drop(engine.place(&request(-100, 0, WorkerLists::Single(first.lent()))));
    // The host makes its list anew: the first falls, and the upkeep's
    // pass takes its members out of the load limits.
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
    // The pool takes the next list at its model's next request.
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "nothing is missed"
    );
}

/// The document of the cases of a load limit's bound: `round_robin` beside
/// a plain model ([`beside_a_plain_model`]), with an admission whose one
/// load limit reads what each worker was sent and what its report says
/// waits at it, under an age limit of reports that no case reaches.
fn beside_a_load_limit_of_reports() -> PolicySpec {
    let load_limits = json!({ "single": [{ "limit": 10, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = beside_a_plain_model(admitting(stock("round_robin"), 1, load_limits));
    document.view.max_report_age_ms = Some(15_000);
    document
}

/// One request of the model `plain` placed over `list` and sent: whether
/// its placement owed an event.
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

/// One request of the admission's own model placed over `list` and given
/// up ahead of its send: its list is named to the model's pool.
fn judged_over(engine: &'static InProcess, list: &PublishedList) {
    let request = request(-100, 0, WorkerLists::Single(list.lent()));
    drop(engine.place(&request).expect("a placement"));
}

/// The bound of a place that owes no send, at a pool's first request. Two
/// plain requests are placed and sent ahead of it: no pool named a worker
/// of their list, so they owe none, and the load limit that then takes
/// those workers is short by the two. A plain request placed behind it owes
/// its send, and the load limit holds that one at once. A report of each
/// worker sampled behind the sends states all three: the count lets its one
/// go there, and from there the load limit reads what a load limit that had
/// counted every send reads.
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

/// The bound at a registration. A worker that registers stands in its
/// host's next lists. Until a request of the admission's model names it to
/// its pool, a plain place over a list that shares no other worker with a
/// pool owes no send: the load limit that then takes the worker is short by its
/// send, until its report states it. From the pool's request on the list
/// names a worker of a pool, and each place over it owes its send.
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
    // The first worker serves the admission's model and the second the
    // plain one: the two lists share no worker.
    let (pooled, plain) = (listing(&[0]), listing(&[1]));
    judged_over(engine, &pooled);
    assert!(!plain_sent(engine, &plain), "a list of no pool's worker");
    // The third registers for both models: each model's next list holds it.
    let (pooled, plain) = (listing(&[0, 2]), listing(&[1, 2]));
    let early = [plain_sent(engine, &plain), plain_sent(engine, &plain)];
    assert_eq!(early, [false; 2], "no pool named the new worker");
    // The pool's next request names the new worker to it: one of the two
    // sends went to that worker, by the rotation's turns.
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

/// The bound at a pushed document that brings a stage that reads a count
/// of sends. Each count of the pushed engine goes on from what the standing
/// counts hold, and under a document whose counts served its load limits alone
/// those hold no send of a place that owed none. So the stage reads such a
/// worker short by its sends in flight at the push: of the two sends here,
/// one placed ahead of the pool's first request and one behind it, the
/// counts hold the second alone. A report of the worker sampled behind the
/// sends states both, and a count's read of that row lets its send go: from
/// there the stage reads what it would have read.
#[test]
fn a_stage_that_a_pushed_document_brings_reads_no_send_that_owed_none() {
    use crate::engine::{records::worker_id, view::LoadRow};
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    assert!(!plain_sent(engine, &members), "no pool named its worker");
    judged_over(engine, &members);
    assert!(plain_sent(engine, &members), "a pool names its workers");
    // The pushed document draws two rows by what each was sent.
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
    // What each count in force reads over the list, of rows whose reports
    // were sampled at `sampled` on the engine's clock: no report at `None`.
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

/// A spec whose counts of sends serve its load limits alone writes no time
/// limit of a send. A profile that writes `sent_ttl_ms` is refused unless
/// one of its stages reads the count, and a stage that reads it keeps every
/// owed send (`FirstAsk::sends_serve_load_limits` says no). So a send that
/// such a spec's load limit counts ends at a report of its worker, and at
/// no instant of its own: the bound of a place that owes no send names that
/// report and no time limit.
#[test]
fn a_spec_whose_counts_serve_its_load_limits_alone_writes_no_time_limit_of_a_send() {
    let mut document = beside_a_load_limit_of_sends(1);
    for profile in document.profiles.values_mut() {
        profile.sent_ttl_ms = Some(1_000);
    }
    let catalog = StageRegistry::builtin().stating_priorities();
    let refused = AppliedSpec::validate_in(&document, &catalog, &[]).err();
    let why = format!("{:?}", refused.expect("no stage reads the count"));
    assert!(why.contains("sent_ttl_ms"), "{why}");
}

/// Under such a document the placing call asks a plain single request's
/// place first, ahead of the request's maker: one pick decides the plain
/// model's place, and the request of the admission's own binding is made.
/// A plain request of the model with no admission is answered by that
/// pick: the rotation's turns and no judgment. Its placement owes its
/// send once a pool of the admission's load limits named a worker of its list,
/// and none ahead of that: no load limit reads a send over such a list
/// (`FirstAsk::sends_serve_load_limits`). A request of the admission's own
/// binding has no pick by its list's word: it is asked its decision
/// behind that word, and judged once. A plain request whose pick keeps
/// nobody is asked its decision too, which sheds it as a decision asked
/// first does. The admission's document alone names no place one pick
/// decides, and asks a decision first.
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
        // No pool of the admission's load limits named a worker of the list
        // yet: a send over it moves no load limit, and none is owed.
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
    // That request's list staffs the load limits: its workers stand in a pool,
    // and the next pick over the list owes its send.
    let placement = engine.place(&plain()).expect("a placement");
    assert!(placement.owes_events(), "a send is owed");
    drop(placement);
    // No worker is ready: the pick keeps nobody, and its decision sheds.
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

/// A request that states a route's rule is asked a decision first, and
/// that decision's pass picks its place. The place owes its send as the
/// pick ahead of a request's maker does: none over a list that shares no
/// worker with a pool of a load limit, and one once a pool took a worker of the
/// list.
#[test]
fn a_pick_inside_a_decision_owes_its_send_once_a_pool_names_its_list() {
    let engine = hosted(&beside_a_load_limit_of_sends(1));
    assert!(engine.loaded().document.first_ask.sends_serve_load_limits);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // A rule that takes every worker: its request is asked a decision.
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

/// A list whose first request is of the admission's own binding keeps the
/// word that no pick decides that model's place. The call reads the kind
/// of that word first, and asks each later request of the list its
/// decision behind it, where the request's model is compared with the
/// word's. A request of the admission's binding is decided and judged
/// once, as the list's first was. A plain request of the model with no
/// admission, lent the same list, is not the word's: the document answers
/// it, one pick decides its place, and its placement owes its send. A
/// request that states a route's rule is asked as under any document.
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
    // The list's first request is the admission's own: its word names no
    // pick, and each request behind it is judged once.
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
    // A rule that takes every worker: its request is asked a decision.
    let admits = |_: &dyn Worker| true;
    let ruled = PlaceRequest {
        admits: Some(&admits),
        ..plain()
    };
    assert!(engine.place(&ruled).is_ok(), "a request that states a rule");
}

/// A route's rule that refuses the pick of such a place, under a picker
/// that keeps no order. The request states a rule, so it is asked a
/// decision first, and that decision's pass picks its place. The worker
/// the rule refuses joins the ones the call missed, the rule is asked of
/// the list, and the call's next ask is a whole decision among the workers
/// the rule takes. That decision keeps its lease beside the admission. So
/// the placement stands on a worker the rule takes, under a lease, and the
/// load limit holds its one send: the refused pick owed none.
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
    // The rule refuses the first worker it is asked of, whichever the draw
    // names, and takes every other.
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
    // A request of the held band is judged: its list staffs the load limits.
    let judged = engine.place(&request(-100, 0, lists()));
    assert!(judged.is_ok(), "the admission's own request is placed");
    assert_eq!(load_limits_of(engine), [(0.0, 400.0, 4)]);
    placement.sent(Side::Single);
    assert_eq!(load_limits_of(engine), [(1.0, 400.0, 4)], "the one send");
}

/// A load limit that reads the tokens left to prefill holds the send that a
/// placement owes under no lease, by its worker, as a load limit of whole sends
/// does. The place one pick decides states no holding, so its send counts
/// its whole prompt, and so does the dispatch of the request that the
/// admission's own binding leases.
///
/// The document's counts of sends serve its load limits alone, so the plain
/// request is placed behind the pool's first request, whose list names
/// the workers: a place decided ahead of that request owes no send.
#[test]
fn a_send_owed_under_no_lease_is_in_a_load_limit_of_the_tokens_left_to_prefill() {
    use crate::engine::Prompt;
    // Two workers of 4,096 tokens each: the load limit's ceiling is 8,192.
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
    // A request of the held band is judged: its list staffs the load limits,
    // and names the list's workers from here on.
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

/// Two requests of one text of 4,096 tokens under an engine of its own,
/// each behind its send: a request of the held band, leased, and a request
/// of the plain model, whose send is owed under no lease. The string tree
/// that the host lends holds the text whole for the worker that the leased
/// request went to, and the owed pick states so of that worker. `then` is
/// handed the engine, the leased placement and the owed one.
fn owed_behind_a_leased_send_of_text(
    then: impl FnOnce(&'static InProcess, Placement<'_>, Placement<'_>),
) {
    use crate::engine::{
        in_process::single::tests::{lending_text, Words},
        Prompt,
    };
    // Two workers of 8,192 tokens each: the load limit's ceiling is 16,384.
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
    // A request of the held band is judged: its list staffs the load limits.
    // Nobody holds its text, and the tree holds it for its worker from here.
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

/// Such a send of text alone counts on that load limit by its text's bytes
/// over four, less what its pick states that its worker holds. The string
/// tree its host lends holds the text whole for the worker that a leased
/// request of it went to. So the owed send counts the floor of the count
/// that the load limit reads, and the engine's upkeep reads the same of
/// that count.
#[test]
fn a_send_of_text_owed_under_no_lease_counts_what_its_holder_leaves() {
    owed_behind_a_leased_send_of_text(|engine, _leased, _owed| {
        let floored = [(4096.0 + 1024.0, 16384.0, 2)];
        assert_eq!(load_limits_of(engine), floored, "the floor");
        engine.admitted_swept(Instant::now());
        assert_eq!(load_limits_of(engine), floored, "by the count too");
    });
}

/// The end of such a send gives back what the send put in. The spec's
/// count credits a send's remainder, and the owed send stated the share
/// its pick read: it counted the floor, and its end takes the floor out.
/// Behind that end the load limit reads the leased request's send alone,
/// ahead of any report: the send and its end read the same share. The
/// leased request's own end then leaves the load limit empty.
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
