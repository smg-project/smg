use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::no_health_check,
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::{
    admitting, applied, beside_a_plain_model, counted, hosted, load_limits_of, paired, pool,
    request, side, stock,
};
use crate::{
    document::spec::{Admission, AppliedSpec, FilterSpec, PolicySpec, ScoreSpec, ScoreStage},
    engine::{
        decision::Target,
        in_process::{
            lists::PublishedList,
            membership::tests::{handed, registry, remove},
            task::tests::{url, MODEL},
            InProcess, WorkerLists,
        },
        Candidate, DecisionEngine, PartnerClasses, PlaceRequest, RequestFacts, Ticket, Turn,
        Unplaced, WorkerId,
    },
    stages::{registry::StageRegistry, Lifecycle},
    tracking::{
        lease::{EventKind, Lease, Membership, Outcome, Side, TransportClass},
        Placement,
    },
};

mod counts;
mod kept;
mod pushes;
mod report_limits;

fn sends_alone(capacity: u32) -> Value {
    json!({ "single": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }] })
}

fn run() -> (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList) {
    let load_limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let document = admitting(stock("round_robin"), 1, load_limits);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 1);
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 2)]);
    (engine, list, members)
}

pub(super) fn asked(engine: &'static InProcess, members: &PublishedList) {
    let asked = request(0, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("a placement"));
}

pub(super) fn reported(engine: &InProcess, list: &[Arc<dyn Worker>], waiting: i32) {
    reported_each(engine, list, |_| waiting);
}

/// Keep sends outside the sample's microsecond. With no report delay, a send in that
/// microsecond counts as reported.
pub(super) fn reported_each(
    engine: &InProcess,
    list: &[Arc<dyn Worker>],
    waiting: impl Fn(&Arc<dyn Worker>) -> i32,
) {
    thread::sleep(Duration::from_millis(2));
    let sampled = Instant::now();
    let report = |worker: &Arc<dyn Worker>| {
        let mut report = one_rank_load_reqs_only(waiting(worker), 0.0, 0.0);
        report.sampled_at = Some(sampled);
        (worker.url().to_owned(), report)
    };
    let loads = LoadSnapshot::from_loads_for_test(list.iter().map(report).collect());
    engine.admitted_loads(&loads, sampled);
    thread::sleep(Duration::from_millis(2));
}

pub(super) fn sent<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    priority: i32,
) -> Placement<'a> {
    let request = request(priority, 0, WorkerLists::Single(members.lent()));
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    placement
}

pub(super) fn swept(engine: &InProcess) {
    engine.admitted_swept(Instant::now());
}

#[test]
fn a_load_limit_reads_its_report_alone_once_the_sends_behind_it_have_ended() {
    let (engine, _list, members) = run();
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    assert_eq!(
        load_limits_of(engine),
        [(8.0, 4.0, 2)],
        "an end reaches a load limit at its worker's next restate"
    );
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "what the reports state, and no send that ended"
    );
    let passed = sent(engine, &members, -100);
    assert_eq!(
        counted(engine, Some(-100)),
        (1, 0),
        "the load limit stands clear"
    );
    drop(passed);
}

fn holding(mut document: PolicySpec, load_limits: Value) -> &'static InProcess {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 1, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

#[tokio::test]
async fn a_ticket_gets_its_turn_once_the_sends_ahead_of_it_have_ended() {
    let engine = holding(stock("round_robin"), sends_alone(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let mut fitted: Vec<_> = (0..2).map(|_| place(None).expect("room")).collect();
    for placement in &mut fitted {
        placement.sent(Side::Single);
    }
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop(place(Some(ticket)).expect("its turn came"));
}

#[test]
fn the_ended_sends_stay_out_of_a_load_limit_at_every_pass_of_the_upkeep() {
    let (engine, _list, members) = run();
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    for pass in 0..3 {
        swept(engine);
        assert_eq!(load_limits_of(engine), [(2.0, 4.0, 2)], "at pass {pass}");
    }
}

#[test]
fn a_send_in_flight_counts_until_its_end_is_told() {
    let (engine, _list, members) = run();
    let flying: Vec<_> = (0..6).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(load_limits_of(engine), [(8.0, 4.0, 2)], "no end was told");
    let held = engine.place(&request(-100, 0, WorkerLists::Single(members.lent())));
    assert!(matches!(held, Err(Unplaced::Held(_))));
    assert_eq!(
        counted(engine, Some(-100)),
        (0, 1),
        "no worker has capacity under the load limit"
    );
    drop(flying);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 4.0, 2)],
        "the reports alone once the sends ended"
    );
}

fn tokens_left() -> Value {
    json!({ "single": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }] })
}

fn sent_of<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    ids: &'a [u32],
) -> Placement<'a> {
    use crate::engine::Prompt;
    let prompt = Prompt {
        tokens: Some(ids),
        ..Prompt::NONE
    };
    let request = PlaceRequest {
        prompt,
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    placement
}

#[test]
fn a_load_limit_of_the_tokens_left_to_prefill_reads_its_sends_in_flight() {
    let engine = hosted(&admitting(stock("round_robin"), 1, tokens_left()));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let ids = [7_u32; 300];
    let flying: Vec<_> = (0..3).map(|_| sent_of(engine, &members, &ids)).collect();
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(900.0, 8192.0, 2)],
        "no end was told"
    );
    drop(flying);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 8192.0, 2)],
        "no send that ended"
    );
}

#[test]
fn an_end_takes_no_send_that_a_report_states() {
    let (engine, list, members) = run();
    let stated: Vec<_> = (0..4).map(|_| sent(engine, &members, 0)).collect();
    reported(engine, &list, 3);
    let flying = sent(engine, &members, 0);
    drop(stated);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(7.0, 4.0, 2)],
        "the reports and the one send behind them, and not less"
    );
    drop(flying);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(6.0, 4.0, 2)],
        "the end took its send"
    );
    reported(engine, &list, 1);
    let next = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 4.0, 2)],
        "the reports and both sends: the ends ahead of the report are forgotten"
    );
    drop(next);
}

#[test]
fn a_profiles_stage_reads_an_ended_send_until_a_report_states_it() {
    let mut document = stock("round_robin");
    let room = json!({ "has-room": { "used": { "sent.requests": 1 }, "capacity_per_worker": 1 } });
    let room: FilterSpec = serde_json::from_value(room).expect("a rule of `has-room`");
    let profile = document.profiles.get_mut("round_robin");
    profile.expect("the preset's profile").filter.push(room);
    let engine = hosted(&admitting(document, 1, sends_alone(100)));
    let list = pool(2);
    let first = PublishedList::new(list[..1].into());
    let both = PublishedList::new(Arc::clone(&list));
    for _ in 0..2 {
        drop(sent(engine, &first, 0));
    }
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "the load limit lets the ended sends go"
    );
    let later = [sent(engine, &both, 0), sent(engine, &both, 0)];
    for placement in &later {
        assert_eq!(
            placement.worker.url(),
            list[1].url(),
            "the filter reads the first worker's two sends still"
        );
    }
    drop(later);
}

#[test]
fn a_pairs_side_leaves_its_own_load_limit_at_its_own_end() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let placed = || {
        let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
        engine.place(&request).expect("a placement")
    };
    let mut pairs = [placed(), placed(), placed()];
    for pair in &mut pairs {
        pair.sent(Side::Prefill);
        pair.sent(Side::Decode);
    }
    assert_eq!(load_limits_of(engine), [(3.0, 100.0, 1), (3.0, 100.0, 1)]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    pairs[0].ended(Side::Prefill, ended);
    pairs[0].ended(Side::Prefill, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (3.0, 100.0, 1)],
        "the prefill's end, said twice, takes one send of the prefills' load limit"
    );
    pairs[1].ended(Side::Decode, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "the decode's end takes the decodes'"
    );
    let mut unsent = placed();
    unsent.sent(Side::Prefill);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(3.0, 100.0, 1), (3.0, 100.0, 1)]);
    drop(unsent);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "the prefill's end, and the release of a decode that never went"
    );
    drop(pairs);
}

#[test]
fn a_document_with_a_load_limit_takes_a_single_requests_end_in_either_mode() {
    let takes = |engine: &InProcess| {
        let document = engine.in_force();
        let hears = document.spec.engine().hears();
        (
            document.takes(EventKind::Completed),
            hears.contains(EventKind::Completed),
        )
    };
    let mut unscheduled = stock("round_robin");
    unscheduled.generation = 1;
    let bare: Admission =
        serde_json::from_value(json!({ "load_limits": sends_alone(100) })).expect("an admission");
    unscheduled.admissions.insert("batch".to_owned(), bare);
    unscheduled.bindings[0].admission = Some("batch".to_owned());
    let unscheduled = hosted(&unscheduled);
    let holding = holding(stock("round_robin"), sends_alone(100));
    assert_eq!(takes(unscheduled), (true, true), "without a scheduler");
    assert_eq!(takes(holding), (true, true), "with a scheduler");
    assert_eq!(
        takes(hosted(&stock("round_robin"))),
        (false, false),
        "no load limit"
    );
    for engine in [unscheduled, holding] {
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let flying = sent(engine, &members, -100);
        swept(engine);
        assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)]);
        drop(flying);
        swept(engine);
        assert_eq!(
            load_limits_of(engine),
            [(0.0, 200.0, 2)],
            "its end was told"
        );
    }
}

#[test]
fn an_end_follows_the_counts_report_delay_and_takes_nothing_under_a_time_limit() {
    let load_limits = || json!({ "single": [{ "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let hosted_with = |ttl_ms: Option<u32>, delay_ms: Option<u32>| {
        let mut document = stock("least_load");
        let profile = document.profiles.get_mut("least_load");
        let profile = profile.expect("the preset's profile");
        (profile.sent_ttl_ms, profile.sent_report_delay_ms) = (ttl_ms, delay_ms);
        let document = admitting(document, 1, load_limits());
        let engine = hosted(&document);
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        asked(engine, &members);
        (engine, list, members)
    };
    let (engine, list, members) = hosted_with(None, Some(60_000));
    let inside = sent(engine, &members, 0);
    reported(engine, &list, 1);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "the report states no send made inside its delay"
    );
    drop(inside);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "its end takes it"
    );

    let (engine, list, members) = hosted_with(Some(60_000), None);
    reported(engine, &list, 1);
    drop(sent(engine, &members, 0));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "a count under a time limit keeps the send to its limit"
    );
}

#[test]
fn a_send_to_any_rank_of_a_worker_ends_on_that_workers_member() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let mut spec = WorkerSpec::new("http://wide:8000".to_owned());
    spec.dp_size = Some(4);
    let wide = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(no_health_check())
        .build();
    wide.set_status(WorkerStatus::Ready);
    let list: Arc<[Arc<dyn Worker>]> = [Arc::new(wide) as Arc<dyn Worker>].into();
    let members = PublishedList::new(Arc::clone(&list));
    let flying: Vec<_> = (0..8).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(load_limits_of(engine), [(8.0, 100.0, 1)]);
    drop(flying);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "each rank's sends ended"
    );
}

#[test]
fn a_send_counted_under_one_document_ends_once_under_the_next() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = [sent(engine, &members, 0), sent(engine, &members, 0)];
    let next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 200.0, 2)],
        "the sends of both documents"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "each ended once, and the sends in flight count on"
    );
    drop(late);
}

#[test]
fn the_counts_of_a_logging_admission_follow_the_sends_in_flight() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(2)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..4 {
        drop(sent(engine, &members, 0));
    }
    swept(engine);
    let passed = sent(engine, &members, -100);
    assert_eq!(counted(engine, Some(-100)), (1, 0), "the four sends ended");
    let flying: Vec<_> = (0..3).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    let held = engine.place(&request(-100, 0, WorkerLists::Single(members.lent())));
    assert!(matches!(held, Err(Unplaced::Held(_))));
    assert_eq!(counted(engine, Some(-100)), (1, 1), "four sends fly");
    drop((passed, flying));
}

#[test]
fn an_end_told_ahead_of_a_push_stays_out_behind_it() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let flying = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "one send flies");
    let next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the six that ended stay out behind the push"
    );
    drop(flying);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

#[test]
fn an_end_told_between_a_push_and_the_next_first_ask_stays_out() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let flying: Vec<_> = (0..4).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(load_limits_of(engine), [(4.0, 200.0, 2)]);
    let next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    drop(flying);
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "each end found its row ahead of the load limits' first ask"
    );
}

/// At settlement a rank keeps at most 57,344 sends.
#[test]
fn a_row_past_its_far_bound_reads_its_sends_in_flight() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..60_000 {
        drop(sent(engine, &members, 0));
    }
    let flying: Vec<_> = (0..3).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 100.0, 1)],
        "the three in flight"
    );
    drop(flying);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

#[test]
fn two_sends_decided_in_one_order_and_sent_in_the_other_both_end() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = || {
        let request = request(0, 0, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut first = placed();
    thread::sleep(Duration::from_millis(2));
    let mut second = placed();
    second.sent(Side::Single);
    thread::sleep(Duration::from_millis(2));
    first.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 100.0, 1)]);
    drop((first, second));
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)], "both ended");
}

#[test]
fn an_end_of_a_send_to_a_worker_that_left_takes_nothing_where_it_stands_again() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let early: Vec<_> = (0..3).map(|_| sent(engine, &members, 0)).collect();
    engine.forget(list[0].url());
    engine.joined(list[0].url());
    thread::sleep(Duration::from_millis(2));
    let late: Vec<_> = (0..2).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the sends since the worker stands again"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "an end of the worker that left takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

fn counting(number: u64, ttl_ms: Option<u32>, delay_ms: Option<u32>) -> PolicySpec {
    admitting(under(ttl_ms, delay_ms), number, sends_alone(100))
}

fn under(ttl_ms: Option<u32>, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = stock("least_load");
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    (profile.sent_ttl_ms, profile.sent_report_delay_ms) = (ttl_ms, delay_ms);
    document
}

fn decided<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = request(0, 0, WorkerLists::Single(members.lent()));
    engine.place(&request).expect("a placement")
}

#[test]
fn a_send_owed_beside_an_admission_leaves_its_load_limit_at_its_requests_end() {
    let load_limited = admitting(stock("round_robin"), 1, sends_alone(100));
    let engine = hosted(&beside_a_plain_model(load_limited));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let plain = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&plain).expect("a placement");
    assert!(placement.owes_events(), "a send is owed");
    placement.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "behind the upkeep's pass"
    );
    drop(placement);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its request's end takes it"
    );
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its worker's report finds nothing of it"
    );
}

fn plain(members: &PublishedList) -> PlaceRequest<'_> {
    PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    }
}

fn beside(number: u64) -> PolicySpec {
    beside_a_plain_model(admitting(stock("round_robin"), number, sends_alone(100)))
}

#[test]
fn the_end_of_a_send_owed_beside_an_admission_is_told_once() {
    let engine = hosted(&beside(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let mut first = engine.place(&plain(&members)).expect("a placement");
    let mut second = engine.place(&plain(&members)).expect("a placement");
    first.sent(Side::Single);
    second.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "two sends");
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(!first.owes_events(), "its end was said");
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the end's word takes its send"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the placement let go behind it takes nothing more"
    );
    drop(second);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A failed send still counts as sent, so `ended` must record it first.
#[test]
fn a_send_owed_that_its_end_says_first_ends_at_that_word() {
    let engine = hosted(&beside(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let mut placement = engine.place(&plain(&members)).expect("a placement");
    assert!(placement.owes_events(), "a send is owed");
    placement.ended(
        Side::Single,
        Outcome::reported(502, TransportClass::ConnectFailed),
    );
    assert!(!placement.owes_events(), "the send and its end were said");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

#[test]
fn the_end_of_a_send_owed_that_a_report_stated_takes_nothing() {
    let engine = hosted(&beside(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let mut early = engine.place(&plain(&members)).expect("a placement");
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "ahead of the report"
    );
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the report states it"
    );
    let mut late = engine.place(&plain(&members)).expect("a placement");
    late.sent(Side::Single);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the end of a send its report stated takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

#[test]
fn a_send_said_under_the_document_before_counts_to_its_workers_next_report() {
    let engine = hosted(&beside(1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let mut placement = engine.place(&plain(&members)).expect("a placement");
    placement.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "ahead of the push"
    );
    engine
        .apply(applied(&beside(2)))
        .expect("a number above the standing one");
    asked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the next document reads it on"
    );
    drop(placement);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "its end is told to no count"
    );
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its worker's report states it"
    );
}

#[test]
fn requests_sent_in_turn_do_not_fill_a_sends_load_limit() {
    let engine = holding(stock("round_robin"), sends_alone(4));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let req = request(-100, 0, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };
    let ok = Outcome::reported(200, TransportClass::Ok);
    for turn in 1..=12 {
        let mut placement =
            place().unwrap_or_else(|why| panic!("request {turn} of 12 was not placed: {why:?}"));
        placement.sent(Side::Single);
        placement.ended(Side::Single, ok);
    }
    let flying: Vec<_> = (13..=16)
        .map(|turn| {
            let mut placement = place()
                .unwrap_or_else(|why| panic!("in-flight request {turn} was not placed: {why:?}"));
            placement.sent(Side::Single);
            placement
        })
        .collect();
    assert!(
        matches!(place(), Err(Unplaced::Held(_))),
        "a fifth request must be held while four remain in flight"
    );
    drop(flying);
}

#[test]
fn requests_sent_in_turn_do_not_fill_a_limit_of_one_on_running_and_sends() {
    let load_limits = json!({
        "single": [{
            "limit": 1,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
        }]
    });
    let document = stock("round_robin");
    let engine = holding(document, load_limits);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let now = Instant::now();
    let sampled = now
        .checked_sub(Duration::from_secs(1))
        .expect("a second before now");
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.loads[0].num_running_reqs = 0;
    report.sampled_at = Some(sampled);
    let loads = LoadSnapshot::from_loads_for_test([(list[0].url().to_owned(), report)].into());
    engine.admitted_loads(&loads, now);
    let place = || {
        let req = request(-100, 0, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };
    let ok = Outcome::reported(200, TransportClass::Ok);
    for turn in 1..=6 {
        let mut placement =
            place().unwrap_or_else(|why| panic!("request {turn} of 6 was not placed: {why:?}"));
        placement.sent(Side::Single);
        placement.ended(Side::Single, ok);
    }
    let mut flying = place().expect("a request passes when the worker is idle");
    flying.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) = place() else {
        panic!("a second request must be held while one remains in flight");
    };
    engine.give_up(ticket, crate::tracking::ReleaseReason::ClientGone);
    flying.ended(Side::Single, ok);
    drop(flying);
    let mut after = place().expect("ending the in-flight request reopens room at once");
    after.sent(Side::Single);
    after.ended(Side::Single, ok);
}

#[tokio::test]
async fn a_waiting_ticket_gets_its_turn_at_request_end_without_a_sweep() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    let engine = holding(stock("round_robin"), sends_alone(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        let req = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&req)
    };
    let mut first = place(None).expect("room for first request");
    first.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) = place(None) else {
        panic!("second request must be held while first is in flight");
    };
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    let mut wait = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(
        wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "ending the in-flight send must wake the waiting ticket without a sweep"
    );
    drop(place(Some(ticket)).expect("the ticket's turn came"));
}

#[test]
fn concurrent_sends_and_ends_never_drop_count_below_in_flight() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    };

    let engine = holding(stock("round_robin"), sends_alone(2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut anchor = engine
        .place(&request(-100, 0, WorkerLists::Single(members.lent())))
        .expect("anchor fits under limit 2");
    anchor.sent(Side::Single);
    let ok = Outcome::reported(200, TransportClass::Ok);
    let start = Barrier::new(4);
    let placed_count = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..100 {
                    let req = request(-100, 0, WorkerLists::Single(members.lent()));
                    match engine.place(&req) {
                        Ok(mut placed) => {
                            placed_count.fetch_add(1, Ordering::Relaxed);
                            placed.sent(Side::Single);
                            placed.ended(Side::Single, ok);
                        }
                        Err(Unplaced::Held(ticket)) => {
                            engine.give_up(ticket, crate::tracking::ReleaseReason::ClientGone);
                        }
                        Err(_) => {}
                    }
                }
            });
        }
    });
    assert!(
        placed_count.load(Ordering::Relaxed) >= 4,
        "ended sends must reopen capacity under limit 2 without a sweep"
    );
    let hold_two = Barrier::new(2);
    let release_two = Barrier::new(2);
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut second = engine
                .place(&request(-100, 0, WorkerLists::Single(members.lent())))
                .expect("second known send fits beside the anchor");
            second.sent(Side::Single);
            hold_two.wait();
            release_two.wait();
            second.ended(Side::Single, ok);
        });
        hold_two.wait();
        assert!(
            matches!(
                engine.place(&request(-100, 0, WorkerLists::Single(members.lent()))),
                Err(Unplaced::Held(_))
            ),
            "a fresh request must be held while both known sends stay in flight without a sweep"
        );
        swept(engine);
        assert_eq!(
            load_limits_of(engine),
            [(2.0, 2.0, 1)],
            "both known sends stay counted"
        );
        release_two.wait();
    });
    anchor.ended(Side::Single, ok);
    drop(anchor);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 2.0, 1)]);
}

#[test]
fn ended_send_after_worker_join_reopens_under_zero_report_at() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": ["least-load"],
                "pick": "best",
                "sent_report_delay_ms": 10000
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 1000 }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid spec"),
    )));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    thread::sleep(Duration::from_millis(2));
    engine.joined(list[0].url());
    asked(engine, &members);
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.loads[0].num_running_reqs = 0;
    report.sampled_at = None;
    let loads = LoadSnapshot::from_loads_for_test([(list[0].url().to_owned(), report)].into());
    engine.admitted_loads(&loads, Instant::now());

    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut first = engine
        .place(&request(-100, 0, WorkerLists::Single(members.lent())))
        .expect("first request passes on idle worker");
    first.sent(Side::Single);
    first.ended(Side::Single, ok);
    drop(first);

    let mut second = engine
        .place(&request(-100, 0, WorkerLists::Single(members.lent())))
        .expect("ending send after worker join must reopen under report_at = 0");
    second.sent(Side::Single);
    second.ended(Side::Single, ok);
}

#[tokio::test]
async fn unreported_report_rule_does_not_suppress_first_fit_end_wake() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Poll, Wake, Waker},
    };

    struct Flag(AtomicBool);
    impl Wake for Flag {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    use crate::engine::Prompt;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 10, "metrics": [{ "name": "load.queued" }] },
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] }
                    ]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 1000,
                        "starvation_threshold_ms": 500,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid spec"),
    )));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50: Vec<u32> = (0..50).collect();
    let tokens70: Vec<u32> = (0..70).collect();
    let place = |tokens: &[u32], ticket: Option<Ticket>| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                ticket,
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let ok = Outcome::reported(200, TransportClass::Ok);
    let mut a = place(&tokens50, None).expect("first 50 tokens fit");
    a.sent(Side::Single);
    let mut b = place(&tokens50, None).expect("second 50 tokens cross 100/100");
    b.sent(Side::Single);
    let Err(Unplaced::Held(ticket)) = place(&tokens70, None) else {
        panic!("70-token request must wait at 100/100");
    };
    let flag = Arc::new(Flag(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&flag));
    let mut cx = Context::from_waker(&waker);
    let mut wait = pin!(engine.turn(ticket));
    assert!(wait.as_mut().poll(&mut cx).is_pending());

    a.ended(Side::Single, ok);
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    flag.0.store(false, Ordering::SeqCst);

    b.ended(Side::Single, ok);
    assert!(
        flag.0.load(Ordering::SeqCst),
        "second 50-token end must wake 70-token first-fit ticket despite unreported load.queued rule"
    );
    assert_eq!(wait.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop((a, b, place(&tokens70, Some(ticket)).expect("turn places")));
}

#[test]
fn ended_send_under_sent_ttl_ms_does_not_owe_a_first_fit_wake() {
    use crate::engine::Prompt;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "round-robin", "sent_ttl_ms": 60000 }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 4,
                        "timeout_ms": 1000,
                        "starvation_threshold_ms": 500,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "batch" }]
    }))
    .expect("valid spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid spec"),
    )));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let tokens50: Vec<u32> = (0..50).collect();
    let tokens70: Vec<u32> = (0..70).collect();
    let place = |tokens: &[u32]| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            })
            .map(Placement::kept)
    };
    let mut first = place(&tokens50).expect("50 tokens fit");
    first.sent(Side::Single);
    let transient = place(&tokens50).expect("crosses 100/100");
    let Err(Unplaced::Held(_ticket)) = place(&tokens70) else {
        panic!("70-token request must wait");
    };
    drop(transient);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted exists");
    let _ = admitted.takes_owed();

    admitted.ended_on((first.id(), 0));
    assert!(
        !admitted.takes_owed(),
        "sent_ttl_ms end frees nothing and must not owe a wake pass"
    );
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
}
