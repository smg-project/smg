//! With default timing, a limit on queued requests and local sends adds only sends still
//! in flight since the report. Profile stages reading the same count see even ended sends
//! until reported. A report delay shifts the cutoff. With a time limit, completion alone
//! cannot remove a send before expiry.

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

/// `capacity` applies per worker, even without a report.
fn sends_alone(capacity: u32) -> Value {
    json!({ "single": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }] })
}

/// `batch` starts with one queued request per worker against a limit of two per worker.
fn run() -> (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList) {
    let load_limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 1);
    assert_eq!(load_limits_of(engine), [(2.0, 4.0, 2)]);
    (engine, list, members)
}

/// The first ask registers the list's workers with the load limits even if dropped unsent.
pub(super) fn asked(engine: &'static InProcess, members: &PublishedList) {
    let asked = request(0, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("a placement"));
}

/// Report `waiting` queued requests per worker via the same snapshot update as the engine task.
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

/// Dropping the placement signals the request's end.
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

/// The engine task sweeps load limits once a second.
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

/// The first binding's `batch` queue holds all negative priorities, with room for one ticket.
fn holding(mut document: PolicySpec, load_limits: Value) -> &'static InProcess {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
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

/// A sweep can give the ticket its turn without a new report.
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

/// Each sweep must subtract ended sends again because the side still counts them.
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

/// Until the host signals the end, sweeps still count the send between reports.
#[test]
fn a_send_in_flight_counts_until_its_end_is_told() {
    let (engine, _list, members) = run();
    let flying: Vec<_> = (0..6).map(|_| sent(engine, &members, 0)).collect();
    swept(engine);
    assert_eq!(load_limits_of(engine), [(8.0, 4.0, 2)], "no end was told");
    let held = sent(engine, &members, -100);
    assert_eq!(
        counted(engine, Some(-100)),
        (0, 1),
        "no worker has capacity under the load limit"
    );
    drop(flying);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 4.0, 2)],
        "the reports, and the one send still in flight"
    );
    drop(held);
}

fn tokens_left() -> Value {
    json!({ "single": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }] })
}

/// As in [`sent`], drop signals the end. Priority zero bypasses holding here.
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

/// `sent.uncached_tokens` counts tokens left to prefill subject to the side's floor. With no
/// cached blocks here, the send and its end account for the full prompt.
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

/// A report resets the ended count for sends it covers. Their ends cannot cancel later sends.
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

/// Here `has-room` allows at most one prior send, so two ended sends override round-robin.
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

/// Ending a side twice removes one send. Release ends an unsent decode issued with its prefill.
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

/// A load limit needs single-request completions in `enforce` and at full `share` in
/// `count-only`. A spec without a load limit needs no extra completion events for sends.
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
    let logging = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let holding = holding(stock("round_robin"), sends_alone(100));
    assert_eq!(takes(logging), (true, true), "under `count-only`");
    assert_eq!(takes(holding), (true, true), "under `enforce`");
    assert_eq!(
        takes(hosted(&stock("round_robin"))),
        (false, false),
        "no load limit"
    );
    for engine in [logging, holding] {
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

/// A send inside the delay survives the report until its end here. A timed count ignores
/// ends because sends can expire between reports without resetting the ended count.
#[test]
fn an_end_follows_the_counts_report_delay_and_takes_nothing_under_a_time_limit() {
    let load_limits = || json!({ "single": [{ "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] });
    let hosted_with = |ttl_ms: Option<u32>, delay_ms: Option<u32>| {
        let mut document = stock("least_load");
        let profile = document.profiles.get_mut("least_load");
        let profile = profile.expect("the preset's profile");
        (profile.sent_ttl_ms, profile.sent_report_delay_ms) = (ttl_ms, delay_ms);
        let mut document = admitting(document, 1, load_limits());
        document.view.max_report_age_ms = Some(15_000);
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

/// All ranks of one worker share a single load-limit membership.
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

/// The new spec inherits the count, so its limits must handle ends for inherited sends.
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
    let held = sent(engine, &members, -100);
    assert_eq!(counted(engine, Some(-100)), (1, 1), "four sends fly");
    drop((passed, flying, held));
}

/// When a push hands rows on unchanged, their ended counts survive even without a report.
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

/// An end can use the inherited row before the new spec sees its first list.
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

/// At settlement a rank keeps at most 57,344 sends. Discarding the oldest outside the folds
/// must also remove them from the ended count, even without reports.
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

/// With no prior row or membership change, the cutoff is zero even if dispatch order reverses.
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

/// Removal drops the row and records how far it counted. Even without a report, the next
/// row excludes ends for sends to the previous registration.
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

/// The preset has no admission.
fn under(ttl_ms: Option<u32>, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = stock("least_load");
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    (profile.sent_ttl_ms, profile.sent_report_delay_ms) = (ttl_ms, delay_ms);
    document
}

/// The caller controls dispatch timing across a spec or membership change.
fn decided<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = request(0, 0, WorkerLists::Single(members.lent()));
    engine.place(&request).expect("a placement")
}

/// With no lease here, the plain placement reports dispatch and, under the same spec, the end.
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

/// [`beside_a_plain_model`] exempts `plain` from the other models' admission.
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

/// A plain placement reports its end only while the spec that counted its send is in force.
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
