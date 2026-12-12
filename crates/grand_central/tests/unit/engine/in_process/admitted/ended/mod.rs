//! The cases of a send that leaves an admission's load limit at its
//! request's end: between two load reports a load limit reads its workers'
//! reports and the sends since that are still in flight.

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

/// One load limit of the `single` role that counts this host's sends alone,
/// `capacity` a worker: a worker with no report is counted too.
fn sends_alone(capacity: u32) -> Value {
    json!({ "single": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }] })
}

/// The engine of the cases that read reports, its list of two workers,
/// and the list as its host publishes it. The admission `batch` states
/// one load limit of the `single` role: the requests each worker's report
/// says wait on it and this host's sends since, two a worker. The list
/// was asked, and a report of each worker was read: one request waits on
/// each, of a limit of four.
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

/// The model's first ask over `members`: it enters the list's workers in
/// the load limits. The request is given up unsent.
pub(super) fn asked(engine: &'static InProcess, members: &PublishedList) {
    let asked = request(0, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("a placement"));
}

/// Each worker of `list` reports `waiting` requests in its queue, sampled
/// now, and the load limits are told the snapshot as the engine's task tells
/// them. The sample stands apart from the sends on either side of it: a
/// send made in the sample's own microsecond reads as one that the report
/// states.
pub(super) fn reported(engine: &InProcess, list: &[Arc<dyn Worker>], waiting: i32) {
    reported_each(engine, list, |_| waiting);
}

/// [`reported`] with each worker's own count of `waiting` requests.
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

/// One request of the band `priority` over `members`, placed and sent.
/// Its placement says the request's end where it is dropped.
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

/// The upkeep's pass over the load limits, as the engine's task runs it once a
/// second.
pub(super) fn swept(engine: &InProcess) {
    engine.admitted_swept(Instant::now());
}

/// More sends than a load limit's ceiling, each ended at once, behind one
/// report and ahead of the next: the upkeep's pass reads the report alone.
/// The load limit stands clear, and a request of a held band passes.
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

/// `document` under the generation 1, whose first binding names the
/// admission `batch`: on, under `enforce`, holding every band under zero
/// with `load_limits` and one ticket at the most. Its engine, under a host
/// that holds requests.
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
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// Under `enforce` a ticket that waits gets its turn where the sends
/// ahead of it have ended, with no new report: the upkeep's pass reads
/// the load limits without them and opens the room.
#[tokio::test]
async fn a_ticket_gets_its_turn_once_the_sends_ahead_of_it_have_ended() {
    // Two workers of one send each: the load limit's ceiling is two.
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

/// The upkeep reads the side's count of sends again at each pass, and
/// that count holds an ended send until its worker's next report: every
/// pass takes the ended sends out, and not the first alone.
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

/// A send in flight counts: a request whose end was not told stands in
/// its load limit across the upkeep's passes, as it does on a host that tells
/// no end. Its end takes it out at the next pass.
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

/// One load limit of the `single` role that reads the tokens of this host's
/// sends that are left to prefill, 4,096 a worker.
fn tokens_left() -> Value {
    json!({ "single": [{ "limit": 4096, "metrics": [{ "name": "sent.uncached_tokens" }] }] })
}

/// One request of the prompt `ids` over `members`, of a band that no
/// admission here holds, placed and sent. Its placement says the request's
/// end where it is dropped.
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

/// A load limit's own metric leaves out an ended send as each `sent.` metric
/// does. It reads the sends in flight of its side's count under the floor. No
/// worker holds a block of these prompts, so a send counts its whole
/// prompt there, and its end gives back as much.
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

/// Nothing is taken twice. A send that a report states leaves the count
/// with that report, and its end takes nothing more: the load limit reads the
/// report and the sends behind it. And the ends ahead of a report are
/// forgotten with it: a send behind that report counts whole.
#[test]
fn an_end_takes_no_send_that_a_report_states() {
    let (engine, list, members) = run();
    // Sends, then a report sampled behind them, then their ends.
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
    // That send's end, a report, and a send to each worker.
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

/// The side's count of sends keeps its answer: a stage of the profile
/// reads every send until a report states it, ended or not. Here the
/// profile's own `has-room` gives a worker room while it holds one send
/// at the most. Two sends go to the first worker and end, and the load limit
/// lets them go. The filter reads them still: each later request finds
/// room at the second worker alone, where the profile's own order would
/// take the two in turn.
#[test]
fn a_profiles_stage_reads_an_ended_send_until_a_report_states_it() {
    let mut document = stock("round_robin");
    let room = json!({ "has-room": { "used": { "sent.requests": 1 }, "capacity_per_worker": 1 } });
    let room: FilterSpec = serde_json::from_value(room).expect("a rule of `has-room`");
    let profile = document.profiles.get_mut("round_robin");
    profile.expect("the preset's profile").filter.push(room);
    let engine = hosted(&admitting(document, 1, sends_alone(100)));
    let list = pool(2);
    // The first worker's own list, and the list of both.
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

/// A pair's side leaves its own side's load limit at its own end: the prefill's
/// end takes the prefill's send out of the prefills' load limit, and the
/// decode's end the decode's out of the decodes'. A side that is ended
/// twice takes one send. A decode that was issued with its prefill and
/// never sent leaves at the release that ends it.
#[test]
fn a_pairs_side_leaves_its_own_load_limit_at_its_own_end() {
    let load_limits = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&admitting(presets, 1, load_limits));
    // One worker a side: every send of a side is one member's.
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
    // A decode is counted where it is issued, with its prefill.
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

/// A document whose admission states a load limit takes a single request's
/// end, under `count-only` at the whole `share` and under `enforce`: the
/// request's placement tells it, and its send leaves the load limit. A document
/// with no load limit takes no end that it did not take.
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

/// An end follows the count's own rule. Under a report delay a send made
/// inside the delay stands in the count behind a report, and its end
/// behind that report takes it. Under a time limit the count lets a send
/// go between two reports, where no restate starts anew: an end takes
/// nothing there, and the load limit reads each send to its limit.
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
    // A send, then a report sampled behind it and inside the delay.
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

/// A send to any rank of a worker object ends on that object's member:
/// an object of four ranks is one member of its load limit, whichever of its
/// ranks a send names.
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

/// A send counted under one document and ended under the next is taken
/// once, by the load limits of the document in force: they count the sends the
/// next document's count took over, and the end of each takes it out.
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

/// The counts of an admission under `count-only` follow the same use: a
/// request of a held band passes where the sends ahead of it have ended,
/// and is counted as one the admission would hold while they fly.
#[test]
fn the_counts_of_a_logging_admission_follow_the_sends_in_flight() {
    // Two workers of two sends each: the load limit's ceiling is four.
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

/// A push hands the count's rows on, and each row's ended sends with it:
/// a send that ended under the standing document stays out of the load limits
/// of the next one, under workers with no report.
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

/// An end told between a push and the first ask of the next document's
/// engine finds its row in the count, and waits for no list: the send
/// stays out of the load limits that ask enters.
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

/// A count keeps 57,344 sends of a rank at the most, and past that lets
/// go the oldest outside its folds. What it lets go leaves the row's
/// ended sends too: past the bound a load limit still reads the sends in
/// flight, under a worker with no report.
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

/// Two requests of one worker, decided in one order and sent in the
/// other, at a rank the count holds no row of yet. The row counts its
/// ended sends behind instant zero, so both end, and the load limit reads
/// nothing of them.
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

/// A worker that leaves the count and stands again. The count drops its
/// row at the word of its leaving, and notes the instant the row counted
/// through. The row that stands for it again counts its ended sends
/// behind that note: an end of a send to the worker that left takes
/// nothing of it, under a worker with no report.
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

/// The document of the two cases of a push under other settings of the
/// count: the stock `least_load` under the generation `number`, whose
/// profile sets the time limit and the report delay given, with one
/// load limit of this host's sends alone.
fn counting(number: u64, ttl_ms: Option<u32>, delay_ms: Option<u32>) -> PolicySpec {
    admitting(under(ttl_ms, delay_ms), number, sends_alone(100))
}

/// The stock `least_load` whose profile sets the time limit and the
/// report delay given on its count of sends, with no admission.
fn under(ttl_ms: Option<u32>, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = stock("least_load");
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    (profile.sent_ttl_ms, profile.sent_report_delay_ms) = (ttl_ms, delay_ms);
    document
}

/// One request of the band zero over `members`, placed and not sent yet:
/// its send is made by the case, behind a push.
fn decided<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = request(0, 0, WorkerLists::Single(members.lent()));
    engine.place(&request).expect("a placement")
}

/// A plain model's send beside another binding's admission. Its place holds
/// no lease, and its placement states its send and its end. Each count
/// records the send whole: the load limit of that admission reads it across
/// the upkeep's pass, from its dispatch to its request's end. The end takes
/// it, and its worker's next report finds nothing of it left to state.
#[test]
fn a_send_owed_beside_an_admission_leaves_its_load_limit_at_its_requests_end() {
    let load_limited = admitting(stock("round_robin"), 1, sends_alone(100));
    let engine = hosted(&beside_a_plain_model(load_limited));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // A request of the admission's own model staffs the load limits.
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

/// A request of the plain model over `members`: its binding names no
/// admission, beside the one every other model's binding names
/// ([`beside_a_plain_model`]).
fn plain(members: &PublishedList) -> PlaceRequest<'_> {
    PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    }
}

/// The document of the cases of a plain model's send beside an admission:
/// the stock `round_robin` under the generation `number`, with one load
/// limit of this host's sends alone, and the plain model's binding ahead
/// of its own.
fn beside(number: u64) -> PolicySpec {
    beside_a_plain_model(admitting(stock("round_robin"), number, sends_alone(100)))
}

/// The end's word of such a placement tells the send's end, and tells it
/// once: the placement let go behind that word takes nothing more, so the
/// plain send beside it still reads whole.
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

/// An end with no send said: a request whose send failed was sent, so its
/// end says the send first, and ends it there. The load limit reads
/// nothing of it behind the upkeep's next pass.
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

/// A report of each worker comes between a plain send and its end. The
/// report states the send, and each row's ended sends start anew at it:
/// the end takes nothing, so a plain send made since reads whole.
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

/// A plain send whose document was succeeded between its send and its
/// end. Its placement states the document that counted its send, and
/// tells its end while that document stands. Under the next one it tells
/// none: the send counts to its worker's next report, as it did.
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
