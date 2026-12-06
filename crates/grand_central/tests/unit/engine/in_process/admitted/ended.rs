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
    document::spec::{
        Admission, AppliedSpec, BindingAdmission, FilterSpec, PolicySpec, ScoreSpec, ScoreStage,
    },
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

/// One load limit over the plan's one pool that counts this host's sends alone,
/// `capacity` a worker: a worker with no report is counted too.
fn sends_alone(capacity: u32) -> Value {
    json!([{ "used": { "sent.requests": 1 }, "capacity": capacity }])
}

/// The engine of the cases that read reports, its list of two workers,
/// and the list as its host publishes it. The admission `batch` states
/// one load limit over the plan's one pool: the requests each worker's report
/// says wait on it and this host's sends since, two a worker. The list
/// was asked, and a report of each worker was read: one request waits on
/// each, of a limit of four.
fn run() -> (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList) {
    let load_limits = json!([{ "used": { "load.queued": 1, "sent.requests": 1 }, "capacity": 2 }]);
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
fn asked(engine: &'static InProcess, members: &PublishedList) {
    let asked = request(0, 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("a placement"));
}

/// Each worker of `list` reports `waiting` requests in its queue, sampled
/// now, and the load limits are told the snapshot as the engine's task tells
/// them. The sample stands apart from the sends on either side of it: a
/// send made in the sample's own microsecond reads as one that the report
/// states.
fn reported(engine: &InProcess, list: &[Arc<dyn Worker>], waiting: i32) {
    thread::sleep(Duration::from_millis(2));
    let sampled = Instant::now();
    let report = |worker: &Arc<dyn Worker>| {
        let mut report = one_rank_load_reqs_only(waiting, 0.0, 0.0);
        report.sampled_at = Some(sampled);
        (worker.url().to_owned(), report)
    };
    let loads = LoadSnapshot::from_loads_for_test(list.iter().map(report).collect());
    engine.admitted_loads(&loads, sampled);
    thread::sleep(Duration::from_millis(2));
}

/// One request of the band `priority` over `members`, placed and sent.
/// Its placement says the request's end where it is dropped.
fn sent<'a>(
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
fn swept(engine: &InProcess) {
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
        "enabled": true,
        "mode": "enforce",
        "load_limits": load_limits,
        "queue_timeout_ms": 1000,
        "queue_size": 1,
        "retry_after_s": { "min": 1, "max": 2 },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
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
        "the load limit stands crossed"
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

/// One load limit over the plan's one pool that reads the tokens of this host's
/// sends that are left to prefill, 4,096 a worker.
fn tokens_left() -> Value {
    json!([{ "used": { "sent.uncached_tokens": 1 }, "capacity": 4096 }])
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

/// A load limit's own term leaves out an ended send as each `sent.` term does:
/// it reads the sends in flight of its side's count under the floor. No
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
    let room = json!({ "has-room": { "used": { "sent.requests": 1 }, "capacity": 1 } });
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
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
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
    let load_limits =
        || json!([{ "used": { "load.queued": 1, "sent.requests": 1 }, "capacity": 100 }]);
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

/// A push under another report delay of a load limit's count, under no time
/// limit: the count that stood goes on, and the count built for the next
/// document reads its rows by the next delay. So a send in flight at the
/// push counts until its end, and one that had ended counts no more.
#[test]
fn a_push_under_another_report_delay_reads_each_earlier_send_until_its_end() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    thread::sleep(Duration::from_millis(2));
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "and the sends since"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the earlier send's end takes it out"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// Two such pushes, each under another delay again: the one count goes
/// on across both, and the load limit reads a send of each earlier document
/// until that send ends.
#[test]
fn a_second_push_under_another_report_delay_reads_each_earlier_documents_sends() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let next = applied(&counting(3, None, Some(30_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "one of each document"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the first one's end"
    );
    drop(second);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the second one's end"
    );
}

/// The count that a load limit's own term reads goes on across a push that
/// keeps its three settings: the term reads a send in flight at the push
/// until that send ends. It credits a remainder, so no count that a push
/// leaves behind takes it on under another report delay: under no time
/// limit, as here, the term starts with no send there, and the end of a
/// send in flight at the push takes nothing.
#[test]
fn the_count_of_the_tokens_left_goes_on_under_its_own_settings_alone() {
    let left = |number, delay_ms| admitting(under(None, delay_ms), number, tokens_left());
    let engine = hosted(&left(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = [7_u32; 300];
    let early = sent_of(engine, &members, &ids);
    let next = applied(&left(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(300.0, 8192.0, 2)],
        "the send in flight"
    );
    let next = applied(&left(3, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 8192.0, 2)],
        "no count takes it on"
    );
    thread::sleep(Duration::from_millis(2));
    let late = sent_of(engine, &members, &ids);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(300.0, 8192.0, 2)],
        "the earlier send's end takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 8192.0, 2)]);
}

/// A send decided two such pushes back and sent behind the second: the
/// one count takes it as it takes a send of the document in force, and
/// its end takes it out.
#[test]
fn a_send_decided_two_pushes_back_counts_and_ends_on_the_one_count() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let next = applied(&counting(3, None, Some(30_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 200.0, 2)],
        "it counts, with two"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "and its end takes it out"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the first document's send ended"
    );
    drop(second);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A membership change reaches the count that goes on. A worker's send
/// is in flight at a push under another delay, and the worker leaves and
/// returns. Its row leaves the count, and takes the send with it: the
/// load limit reads nothing of the worker behind its return, and the send's
/// end takes nothing.
#[test]
fn a_worker_that_leaves_behind_such_a_push_takes_its_earlier_sends_with_it() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the send in flight"
    );
    thread::sleep(Duration::from_millis(2));
    engine.forget(list[0].url());
    engine.joined(list[0].url());
    asked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "it left with its row"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

/// `document` with a second profile, `stood`, that no binding names:
/// the stock `least_load`'s, under the settings the preset states.
fn beside_stood(mut document: PolicySpec) -> PolicySpec {
    let stood = stock("least_load").profiles.get("least_load").cloned();
    let stood = stood.expect("the preset's profile");
    document.profiles.insert("stood".to_owned(), stood);
    document
}

/// Where another profile of the next document keeps the settings the load
/// limit's count stood under, the standing count stays with the load limit:
/// the load limit's count goes on with it and reads its rows by the next
/// delay. The other profile's count, which no load limit reads, is built
/// new and takes a copy. So the load limit reads each earlier send until
/// its end.
#[test]
fn a_load_limits_count_goes_on_where_another_profile_keeps_the_settings_before() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside_stood(counting(2, None, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// The same where the other profile stood ahead of the push and nothing
/// of it changes. Its stages hold the standing count, which goes on
/// under the load limit's next delay: so the push builds that profile anew
/// over a count of its own, a copy of the standing sends that it reads
/// whole. The load limit's count is the standing one.
#[test]
fn a_profile_that_keeps_the_settings_of_a_load_limits_count_is_built_anew_over_a_copy() {
    let engine = hosted(&beside_stood(counting(1, None, None)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let was = engine.document.load_full();
    let next = applied(&beside_stood(counting(2, None, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    // The profiles in their names' order: `least_load`, then `stood`.
    assert!(
        !Arc::ptr_eq(&now.profiles()[1], &was.profiles()[1]),
        "the profile that keeps the settings is built anew"
    );
    let stands = &was.sent_credits[0];
    let goes_on = now
        .sent_credits
        .iter()
        .filter(|count| Arc::ptr_eq(count, stands));
    assert_eq!(
        goes_on.count(),
        1,
        "one count goes on with the standing one"
    );
    let row = Candidate {
        id: WorkerId::from_address(early.worker.url()),
        ..Candidate::default()
    };
    let own = now
        .sent_credits
        .iter()
        .find(|count| !Arc::ptr_eq(count, stands));
    let own = own.expect("the other profile's count, its own");
    let held = own.read(&RequestFacts::default(), &row).requests;
    assert_eq!(held, 1, "the copy holds the earlier send whole");
    // A later send is told to each count once: the copy shares no row
    // with the count the load limit reads.
    let later = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "each send once");
    drop(early);
    drop(later);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and each end takes its send out of the load limit"
    );
}

/// The same where the load limit's own profile credits a send's remainder.
/// That profile's stages read a count of their own, and no profile
/// reads the load limit's whole count but one that stands under its two
/// settings. A push changes the report delay of the load limit's profile, and
/// the other profile keeps the settings before. The standing count is
/// found by the load limit that read it, and no profile's name is asked: the
/// load limit reads on.
#[test]
fn a_load_limits_count_goes_on_where_its_own_profile_credits_a_remainder() {
    let engine = hosted(&beside_stood(crediting(1, None)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside_stood(crediting(2, Some(60_000))));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// And where the push binds the load limit's pool to another profile, under
/// another report delay, while the profile it named before stands on
/// under the old settings. No profile of the next document bears the
/// name of one that read the standing count: the load limit that read it
/// finds it, and reads on.
#[test]
fn a_load_limits_count_goes_on_where_its_pool_is_bound_to_another_profile() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = counting(2, None, None);
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(60_000);
    next.profiles.insert("other".to_owned(), other);
    next.bindings[0].profile = Some("other".into());
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// And across a second push. Behind the first, the load limit's count follows
/// the standing count, which the engine holds in its place. The second
/// changes the delay again, and another profile keeps the delay
/// between. The standing count is found by the rows that the load limit's
/// handle reads: the load limit reads a send of each earlier document.
#[test]
fn a_load_limits_count_that_follows_one_goes_on_beside_a_profile_that_keeps_its_delay() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let second = sent(engine, &members, 0);
    let mut next = counting(3, None, Some(30_000));
    let between = stock("least_load").profiles.get("least_load").cloned();
    let mut between = between.expect("the preset's profile");
    between.sent_report_delay_ms = Some(60_000);
    next.profiles.insert("stood".to_owned(), between);
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "one of each document"
    );
    drop(first);
    drop(second);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and each end takes its send out"
    );
}

/// Two load limits on one count. A pair's two profiles stand under the same
/// settings, and each side's load limit reads the one count. A push changes
/// the prefill profile's report delay alone. The standing count stays
/// with the load limit that keeps the settings, the decodes'. The prefills'
/// load limit takes a copy of it with its ended sends and is told each later
/// word: it reads its send in flight until that send ends.
#[test]
fn of_two_load_limits_on_one_count_the_load_limit_whose_delay_changes_reads_its_sends_on() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(presets(), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let mut next = admitting(presets(), 2, load_limits);
    let prefill = next
        .profiles
        .get_mut("prefill")
        .expect("the prefills' profile");
    prefill.sent_report_delay_ms = Some(60_000);
    engine
        .apply(applied(&next))
        .expect("a number above the standing one");
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads its side's send in flight"
    );
    // The load limit whose delay changed reads a count of its own: the
    // standing count stays with the load limit whose settings stand.
    let now = engine.document.load_full();
    let counts = &now.spec.engine().sent_credits;
    let delayed = |delay_ms| delay_ms == Some(60_000);
    let own = counts
        .iter()
        .any(|count| delayed(count.settings.report_delay_ms));
    assert!(own, "the changed load limit's count is no standing one");
    // The next engine tells each of its counts itself: the standing
    // count hands none of its words on.
    let mut later = engine.place(&request).expect("a placement");
    later.sent(Side::Prefill);
    later.sent(Side::Decode);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "a send of the next engine counts once"
    );
    drop((pair, later));
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1), (0.0, 100.0, 1)],
        "and each side's end takes its send"
    );
}

/// One standing count goes on with one count. A pair's two profiles
/// and a third, which no load limit reads, stand under one count. A push
/// changes both sides' report delays, each to its own: two load limits' counts
/// read the standing count, and the third profile keeps its settings.
/// The first of the two counts goes on with it: no two counts share
/// rows under two delays. The second takes a copy of it with its ended
/// sends and is told each later word. So each load limit reads its side's
/// send in flight until that send ends.
#[test]
fn of_two_load_limits_counts_that_read_one_standing_count_each_reads_its_sends_on() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(beside_stood(presets()), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let mut next = admitting(beside_stood(presets()), 2, load_limits);
    for (name, delay_ms) in [("prefill", 60_000), ("decode", 30_000)] {
        let profile = next.profiles.get_mut(name).expect("a side's profile");
        profile.sent_report_delay_ms = Some(delay_ms);
    }
    let was = engine.document.load_full();
    engine
        .apply(applied(&next))
        .expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let stands = &was.sent_credits[0];
    let goes_on = now
        .sent_credits
        .iter()
        .filter(|count| Arc::ptr_eq(count, stands));
    assert_eq!(
        goes_on.count(),
        1,
        "one count goes on with the standing one"
    );
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    let reads = || -> Vec<f64> {
        load_limits_of(engine)
            .iter()
            .map(|load_limit| load_limit.0)
            .collect()
    };
    assert_eq!(
        reads(),
        [1.0, 1.0],
        "each load limit reads its send in flight"
    );
    drop(pair);
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(reads(), [0.0, 0.0], "and each side's end takes its send");
}

/// A copy that is told on misses no word of a thread that still speaks
/// to the engine that stood. Two load limits read one count, and a push
/// changes the prefills' report delay: the prefills' load limit takes a copy
/// of the standing count. Behind the push's last step the engine that
/// stood is told a pair's two sends, to workers that neither count had
/// heard of, and then the end of the earlier pair. The copy counts the
/// late send on that worker's row, and the end takes the earlier send
/// out of it.
#[test]
fn a_copy_that_is_told_on_takes_each_word_told_behind_a_pushs_last_step() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
    let presets = || PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let engine = hosted(&admitting(presets(), 1, load_limits.clone()));
    // Two lists a side, one worker each: the pairs behind the push go
    // to the second.
    let prefills = ["prefill", "late-prefill"].map(|name| side(name, WorkerType::Prefill, 1));
    let decodes = ["decode", "late-decode"].map(|name| side(name, WorkerType::Decode, 1));
    let lists =
        |at: usize| [&prefills[at], &decodes[at]].map(|list| PublishedList::new(Arc::clone(list)));
    let published = [lists(0), lists(1)];
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let both = |at: usize| {
        let lists = WorkerLists::Pair(paired(&published[at], &classes));
        let mut pair = engine.place(&request(0, 0, lists)).expect("a placement");
        pair.sent(Side::Prefill);
        pair.sent(Side::Decode);
        pair
    };
    let ended = both(0);
    let mut document = admitting(presets(), 2, load_limits);
    let prefill = document.profiles.get_mut("prefill");
    prefill.expect("the prefills' profile").sent_report_delay_ms = Some(60_000);
    let mut next = applied(&document);
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    // The prefills' count under the next delay is the copy.
    let counts = next.engine().sent_credits.iter();
    let mut delayed = counts.filter(|count| count.settings.report_delay_ms == Some(60_000));
    let copy = delayed.next().expect("the prefills' count");
    let flying = || {
        prefills.each_ref().map(|list| {
            let row = Candidate {
                id: WorkerId::from_address(list[0].url()),
                ..Candidate::default()
            };
            copy.pass(&RequestFacts::default()).flying(&row).requests
        })
    };
    assert_eq!(flying(), [1, 0], "the send in flight at the push");
    // Told to the engine that still stands, behind the copy's read.
    let late = both(1);
    assert_eq!(flying(), [1, 1], "a send to a worker first heard of there");
    drop(ended);
    assert_eq!(flying(), [0, 1], "and the end of the earlier send");
    drop(late);
    assert_eq!(flying(), [0, 0]);
}

/// A pair's document under the generation `number` whose two bindings
/// each name an admission of two load limits. The stock binding names
/// `batch`. A copy of it for the model `model-b`, over a copy of each
/// profile, names `other`. `delays` states the report delays of the
/// two prefills' profiles, the stock binding's first. Under no delay
/// the four load limits read one count.
fn two_models(number: u64, delays: [Option<u32>; 2]) -> PolicySpec {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
    let presets = PolicySpec::pair_presets("least_load", "least_load").expect("presets");
    let mut document = admitting(presets, number, load_limits);
    let mut other = document.bindings[0].clone();
    "model-b".clone_into(&mut other.matcher.model);
    for (side, live) in &mut other.profiles {
        let copy = format!("{side}-of-model-b");
        let profile = document.profiles[&*live].clone();
        document.profiles.insert(copy.clone(), profile);
        *live = copy;
    }
    let batch = document.admissions["batch"].clone();
    document.admissions.insert("other".to_owned(), batch);
    other.admission = Some(BindingAdmission::Named("other".to_owned()));
    document.bindings.insert(0, other);
    for (name, delay_ms) in ["prefill", "prefill-of-model-b"].into_iter().zip(delays) {
        let profile = document.profiles.get_mut(name);
        profile.expect("a prefills' profile").sent_report_delay_ms = delay_ms;
    }
    document
}

/// A copy of a copy reads on where a later push drops the copy between
/// them. Four load limits read one count. A push states the two prefills'
/// load limits under two report delays: the first load limit's count takes
/// a copy of the standing count, and the second load limit's a copy of that
/// copy. A second push states both under the second delay, and the first
/// copy falls with the engine that held it. A thread that still speaks to
/// the first engine then tells a pair's two sends, to workers that no count
/// had heard of, and the end of the earlier pair. The standing count hands
/// each word to the last copy itself.
#[test]
fn a_copy_of_a_copy_reads_on_where_a_later_push_drops_the_copy_between() {
    let engine = hosted(&two_models(1, [None, None]));
    let prefills = ["prefill", "late-prefill"].map(|name| side(name, WorkerType::Prefill, 1));
    let decodes = ["decode", "late-decode"].map(|name| side(name, WorkerType::Decode, 1));
    let lists =
        |at: usize| [&prefills[at], &decodes[at]].map(|list| PublishedList::new(Arc::clone(list)));
    let published = [lists(0), lists(1)];
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let both = |at: usize| {
        let lists = WorkerLists::Pair(paired(&published[at], &classes));
        let mut pair = engine.place(&request(0, 0, lists)).expect("a placement");
        pair.sent(Side::Prefill);
        pair.sent(Side::Decode);
        pair
    };
    let ended = both(0);
    // Each push as an apply runs it, with the first engine left in force.
    let over = |document: &PolicySpec, stood: &AppliedSpec| {
        let mut next = applied(document);
        next.keep_from(stood);
        next.engine().succeed(stood.engine());
        next.engine().succeed_again(stood.engine(), None);
        next
    };
    let under = |spec: &AppliedSpec, delay_ms: u32| {
        let mut counts = spec.engine().sent_credits.iter();
        let count = counts.find(|count| count.settings.report_delay_ms == Some(delay_ms));
        Arc::clone(count.expect("a prefills' count"))
    };
    let standing = engine.document.load_full();
    let second = over(&two_models(2, [Some(60_000), Some(30_000)]), &standing.spec);
    let third = over(&two_models(3, [Some(30_000); 2]), &second);
    let between = Arc::downgrade(&under(&second, 60_000));
    let last = under(&third, 30_000);
    let stands = Arc::ptr_eq(&last, &under(&second, 30_000));
    assert!(stands, "the last copy goes on under the third engine");
    drop(second);
    assert_eq!(between.strong_count(), 0, "the copy between fell");
    let flying = || {
        prefills.each_ref().map(|list| {
            let row = Candidate {
                id: WorkerId::from_address(list[0].url()),
                ..Candidate::default()
            };
            last.pass(&RequestFacts::default()).flying(&row).requests
        })
    };
    assert_eq!(flying(), [1, 0], "the send in flight at the pushes");
    let late = both(1);
    assert_eq!(flying(), [1, 1], "a send told to the first engine since");
    drop(ended);
    assert_eq!(flying(), [0, 1], "and the end of the earlier send");
    drop(late);
    assert_eq!(flying(), [0, 0]);
}

/// A load limit's count goes on with the count its load limit read where a push
/// leaves that one behind beside another. A second profile, which no
/// binding names, stands under a shorter delay, and its count stands
/// first. The push drops that profile and changes the load limit's delay: the
/// load limit's count goes on with its own, and not with the first one left.
#[test]
fn a_load_limits_count_goes_on_with_the_count_its_load_limit_read_among_those_left() {
    let mut document = counting(1, None, Some(30_000));
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(1_000);
    document.profiles.insert("a_other".to_owned(), other);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let flies = sent(engine, &members, 0);
    let was = engine.document.load_full();
    engine
        .apply(applied(&counting(2, None, Some(60_000))))
        .expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let read = |count: &Arc<_>| Arc::ptr_eq(count, &now.sent_credits[0]);
    let read = was.sent_credits.iter().position(read);
    let delay = read.map(|at| was.sent_credits[at].settings.report_delay_ms);
    assert_eq!(delay, Some(Some(30_000)), "the count its load limit read");
    drop(flies);
}

/// A pair's prefills stand under a load limit, with a pair in flight, and a
/// push states the decodes' load limit beside it. `before` and `behind` are
/// the report delays of the decodes' profile under the two documents.
/// The answer is what the two load limits read behind the push, the prefills'
/// first.
fn decodes_load_limit_stated_anew(
    before: Option<u32>,
    behind: Option<u32>,
) -> Vec<(f64, f64, u32)> {
    let load_limit =
        |pool: &str| json!({ "pool": pool, "used": { "sent.requests": 1 }, "capacity": 100 });
    let presets = |delay_ms: Option<u32>| {
        let presets = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = presets.expect("presets");
        let decode = document.profiles.get_mut("decode");
        decode.expect("the decodes' profile").sent_report_delay_ms = delay_ms;
        document
    };
    let engine = hosted(&admitting(
        presets(before),
        1,
        json!([load_limit("prefill")]),
    ));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    let load_limits = json!([load_limit("prefill"), load_limit("decode")]);
    let next = applied(&admitting(presets(behind), 2, load_limits));
    engine.apply(next).expect("a number above the standing one");
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    let read = load_limits_of(engine);
    drop(pair);
    read
}

/// A load limit stated anew beside a load limit that stood, under settings
/// that a standing count stands under: its count is that standing count,
/// which took each send and each end under the document before. The
/// decodes' new load limit reads the decode in flight.
#[test]
fn a_load_limit_stated_anew_beside_another_reads_the_sends_in_flight() {
    let read = decodes_load_limit_stated_anew(None, None);
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// The same under a report delay that no standing count stands under,
/// where the push leaves a count behind: the decodes' profile stood
/// under a delay of its own, and the push changes it. The new load limit's
/// count goes on with the count left, and reads the decode in flight.
#[test]
fn a_load_limit_stated_anew_under_another_delay_goes_on_with_a_count_left() {
    let read = decodes_load_limit_stated_anew(Some(30_000), Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
}

/// And where the push leaves none: both profiles stood under one count,
/// which the prefills' load limit keeps. The new load limit read no count
/// ahead of the push, so its count takes a copy and the load limit starts
/// with no send.
#[test]
fn a_load_limit_stated_anew_under_another_delay_starts_with_no_send() {
    let read = decodes_load_limit_stated_anew(None, Some(60_000));
    assert_eq!(read, [(1.0, 100.0, 1), (0.0, 100.0, 1)]);
}

/// A load limit under an admission of another name is a load limit stated
/// anew: an admission is told from another by its name across a push. The
/// push renames the admission and changes its profile's report delay, and
/// another profile keeps the settings before. No load limit read a count
/// under the new name, so the load limit starts with no send.
#[test]
fn a_load_limit_under_an_admission_of_another_name_is_stated_anew() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = beside_stood(counting(2, None, Some(60_000)));
    let batch = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("other".to_owned(), batch);
    next.bindings[0].admission = Some(BindingAdmission::Named("other".to_owned()));
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let mut read = Vec::new();
    engine.admission_load_limits(|load_limit| {
        read.push((load_limit.admission.to_owned(), load_limit.used));
    });
    assert_eq!(read, [("other".to_owned(), 0.0)], "none of the name before");
    drop(early);
}

/// A pair's two load limits stand under two report delays, each on a count of
/// its own, and a third profile stands under the decodes' settings. A
/// push changes the decodes' delay. The decodes' load limit finds the count
/// that the load limit of its own pool read, not the prefills': it reads on,
/// and so do the prefills.
#[test]
fn a_pairs_load_limit_goes_on_with_the_count_that_its_own_pools_load_limit_read() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 100 },
    ]);
    let presets = |delay_ms: u32| {
        let presets = PolicySpec::pair_presets("least_load", "least_load");
        let mut document = presets.expect("presets");
        let decode = document.profiles.get_mut("decode");
        decode.expect("the decodes' profile").sent_report_delay_ms = Some(delay_ms);
        let stood = stock("least_load").profiles.get("least_load").cloned();
        let mut stood = stood.expect("the preset's profile");
        stood.sent_report_delay_ms = Some(30_000);
        document.profiles.insert("stood".to_owned(), stood);
        document
    };
    let engine = hosted(&admitting(presets(30_000), 1, load_limits.clone()));
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let request = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    let mut pair = engine.place(&request).expect("a placement");
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1), (1.0, 100.0, 1)]);
    let next = applied(&admitting(presets(60_000), 2, load_limits));
    engine.apply(next).expect("a number above the standing one");
    // The load limits read at the placing call: one more pair asks.
    drop(engine.place(&request).expect("a placement"));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "each load limit reads on"
    );
    drop(pair);
}

/// A load limit stated again behind a document that states none. No end
/// reaches a count under that document, so the load limit's return reads each
/// send the count holds as ended: a send that ended meanwhile is read by
/// no load limit, on no count.
#[test]
fn a_load_limit_stated_again_behind_a_document_with_none_reads_no_send_that_ended_meanwhile() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    let mut plain = under(None, Some(60_000));
    plain.generation = 3;
    let next = applied(&plain);
    engine.apply(next).expect("a number above the standing one");
    drop(early);
    let next = applied(&counting(4, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its end reached no count, and no load limit reads it"
    );
}

/// Two counts of the next document find no standing count under their
/// settings, and the push leaves one behind: the load limit's count goes on
/// with it, whatever the order of the two. The other profile's name
/// sorts ahead of the load limit's, and its count stands first.
#[test]
fn a_load_limits_count_goes_on_with_the_count_left_whatever_its_place() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let mut next = counting(2, None, Some(60_000));
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(30_000);
    next.profiles.insert("a_other".to_owned(), other);
    let next = applied(&next);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A count that no load limit reads goes on with no count left. The next
/// document changes the report delay of a profile beside the load limit's,
/// and its load limit stands as it stood. That profile's count finds no
/// standing count under its settings, and the push leaves the count it
/// read behind: both count each send whole under no time limit, as a
/// load limit's count and the count it goes on with do. The count is the next
/// engine's own all the same, and takes a copy: the load limit's count alone
/// is a standing one.
#[test]
fn a_count_that_no_load_limit_reads_goes_on_with_no_count_left() {
    let beside = |number: u64, delay_ms: u32| {
        let mut next = counting(number, None, None);
        let other = stock("least_load").profiles.get("least_load").cloned();
        let mut other = other.expect("the preset's profile");
        other.sent_report_delay_ms = Some(delay_ms);
        next.profiles.insert("a_other".to_owned(), other);
        next
    };
    let engine = hosted(&beside(1, 30_000));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let was = engine.document.load_full();
    let next = applied(&beside(2, 45_000));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    assert_eq!((was.sent_credits.len(), now.sent_credits.len()), (2, 2));
    let kept = |own: &&Arc<_>| was.sent_credits.iter().any(|at| Arc::ptr_eq(own, at));
    assert_eq!(
        now.sent_credits.iter().filter(kept).count(),
        1,
        "the load limit's count goes on, and the other profile's is its own"
    );
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)], "and its end");
}

/// The count that goes on is read by the next document's delay. A send
/// is in flight at a push that raises the delay, and its worker's
/// report is sampled behind the send and sooner than the next delay:
/// the report leaves the send counted, where the delay before would
/// have let it go.
#[test]
fn a_count_that_goes_on_is_read_by_a_raised_delay() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "a report sooner than the delay behind the send"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)], "its end");
}

/// And by a lowered one: the report that the delay before kept from
/// letting the send go lets it go under the next document, and the
/// send's end takes nothing more.
#[test]
fn a_count_that_goes_on_is_read_by_a_lowered_delay() {
    let engine = hosted(&counting(1, None, Some(60_000)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let early = sent(engine, &members, 0);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "kept by the delay"
    );
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the next report states it"
    );
    drop(early);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A count that went on under another delay is found under the settings
/// its document reads it under, and not under those it was made under.
/// The next document adds a profile under the settings the count was
/// made under, whose name sorts ahead of the load limit's: that profile takes
/// a count of its own, and each send is counted once. So it is across a
/// push that changes nothing, where each count is the standing one.
#[test]
fn a_count_that_went_on_is_found_under_the_settings_it_is_read_under() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let beside = |number: u64| {
        let mut next = counting(number, None, Some(60_000));
        let plain = stock("least_load").profiles.get("least_load").cloned();
        let plain = plain.expect("the preset's profile");
        next.profiles.insert("a_plain".to_owned(), plain);
        applied(&next)
    };
    let next = beside(3);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let late = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "each send once");
    let next = beside(4);
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "and behind a push that changes nothing"
    );
    drop(early);
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// At a take-over too, a count that went on under another delay is
/// found under the settings its document reads it under. The load limit's
/// delay changes, and its count goes on with the standing one. The
/// next document states no admission, and its profile reads a count
/// under the settings that standing count was made under. No count of
/// that document goes on with the standing one, so the profile's count
/// takes a copy of its sends and shares no row with it: a send under
/// the next document is in that document's count alone.
#[test]
fn a_count_under_the_settings_a_count_that_went_on_was_made_under_takes_a_copy() {
    use crate::tracking::DispatchCredit;
    let engine = hosted(&counting(1, None, None));
    // One worker: the later send lands on the row that holds the earlier one.
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    let was = engine.document.load_full();
    let mut plain = under(None, None);
    plain.generation = 3;
    let next = applied(&plain);
    engine.apply(next).expect("a number above the standing one");
    let now = engine.document.load_full();
    let (was, now) = (was.spec.engine(), now.spec.engine());
    let (stands, own) = (&was.sent_credits[0], &now.sent_credits[0]);
    assert!(!Arc::ptr_eq(own, stands), "the next document's own count");
    let held = |count: &DispatchCredit| {
        let row = |worker: &Arc<dyn Worker>| Candidate {
            id: WorkerId::from_address(worker.url()),
            ..Candidate::default()
        };
        let read = |row: Candidate| count.read(&RequestFacts::default(), &row).requests;
        list.iter().map(row).map(read).sum::<u32>()
    };
    assert_eq!((held(stands), held(own)), (1, 1), "the earlier send");
    let late = sent(engine, &members, 0);
    assert_eq!(
        (held(stands), held(own)),
        (1, 2),
        "a send under the next document is in its own count alone"
    );
    drop(early);
    drop(late);
}

/// The stock `cache_aware` under the generation `number`, whose profile
/// credits a send's remainder and sets the report delay given, with one
/// load limit of this host's sends alone. The profile's stages read a count of
/// their own, by that remainder, and the load limit reads a second one, which
/// counts each send whole.
fn crediting(number: u64, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = stock("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    profile.sent_report_delay_ms = delay_ms;
    for stage in &mut profile.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(prefix)) = stage {
            let spill = prefix.spill.get_or_insert_with(Default::default);
            spill.uncached_credit = Some(true);
        }
    }
    admitting(document, number, sends_alone(100))
}

/// A push that changes the report delay of a profile that credits a
/// send's remainder leaves two counts behind: the profile's own, which
/// stands first, and the load limit's, which counts each send whole. The
/// load limit's count goes on with the whole one, and reads a send in flight
/// as it stood: one request, whatever the profile's count holds of it.
#[test]
fn a_load_limits_count_goes_on_with_the_whole_count_a_push_leaves() {
    let engine = hosted(&crediting(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&crediting(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A push that turns the uncached credit of the load limit's profile on moves
/// no load limit. The profile's stages read a count of their own from there,
/// by a send's remainder. The load limit's count is whole under the same two
/// settings: it is the standing count, and the load limit reads on.
#[test]
fn a_profile_that_turns_the_uncached_credit_on_moves_no_load_limit() {
    let plain = admitting(stock("cache_aware"), 1, sends_alone(100));
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&crediting(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A push that changes the report delay of the load limit's profile to one
/// that another standing count stands under: the load limit's count is that
/// standing count, which took every send and each end, and the load limit
/// reads on.
#[test]
fn a_load_limits_count_under_a_delay_that_another_count_stands_under_is_that_count() {
    let beside = |number: u64, delay_ms: Option<u32>| {
        let mut document = counting(number, None, delay_ms);
        let other = stock("least_load").profiles.get("least_load").cloned();
        let mut other = other.expect("the preset's profile");
        other.sent_report_delay_ms = Some(60_000);
        document.profiles.insert("a_other".to_owned(), other);
        document
    };
    let engine = hosted(&beside(1, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&beside(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// Pushes one after another, each with a send in flight that ends under
/// the next document: the report delay changed twice, a time limit set,
/// the limit lifted, the delay changed again. Each document is asked
/// under a list of its own: a list keeps what a document made of it for
/// the list's life. Once the thread has let the last document replaced
/// go, no count of an earlier engine stands but the one the engine goes
/// on with.
#[test]
fn the_counts_of_the_documents_replaced_go_with_them() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let count = || {
        let document = engine.document.load_full();
        Arc::downgrade(&document.spec.engine().sent_credits[0])
    };
    let mut made = vec![count()];
    let settings = [
        (None, Some(2_000)),
        (None, Some(3_000)),
        (Some(60_000), Some(3_000)),
        (None, Some(3_000)),
        (None, Some(6_000)),
    ];
    for (number, (ttl_ms, delay_ms)) in (2..).zip(settings) {
        let members = PublishedList::new(Arc::clone(&list));
        let early = sent(engine, &members, 0);
        let next = applied(&counting(number, ttl_ms, delay_ms));
        engine.apply(next).expect("a number above the standing one");
        drop(early);
        made.push(count());
    }
    // The thread keeps the document it read last: its next entry lets
    // the last one replaced go.
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    swept(engine);
    let stands = made.iter().filter_map(std::sync::Weak::upgrade);
    let stands: Vec<_> = stands.collect();
    let first = stands.first().expect("the engine's count stands");
    assert!(
        stands.iter().all(|count| Arc::ptr_eq(count, first)),
        "one count stands, of {} handles",
        stands.len()
    );
}

/// A push that lifts a count's time limit copies the sends of a count
/// that took no end: which of them ended is known to nobody. The copy
/// reads each as ended, so the load limits read the sends from the push on.
/// A send in flight at the push is not read, and its end takes nothing.
#[test]
fn a_push_that_lifts_a_time_limit_reads_the_sends_from_the_push_on() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(7.0, 200.0, 2)],
        "a count under a time limit keeps each send to its limit"
    );
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "none of the copy"
    );
    thread::sleep(Duration::from_millis(2));
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "the sends since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the end of a copied send takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A push that sets a time limit on a load limit's count leaves the load
/// limit's sends as they stand. The count under the limit is a copy, and no
/// end is taken under a time limit: the load limit reads a send in flight
/// at the push, and reads it on past its end, to the limit.
#[test]
fn a_push_that_sets_a_time_limit_leaves_the_load_limits_sends_as_they_stand() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, Some(60_000), None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "no end is taken under a time limit"
    );
}

/// A push that lifts the time limit of a load limit's count goes on where it
/// leaves a whole count under no time limit behind: another profile's,
/// which took every send and each end. The load limit's count goes on with
/// that one: the load limit reads a send in flight at the push, and the
/// send's end takes it out.
#[test]
fn a_push_that_lifts_a_time_limit_goes_on_with_a_whole_count_left() {
    let mut standing = counting(1, Some(60_000), None);
    let other = stock("least_load").profiles.get("least_load").cloned();
    let mut other = other.expect("the preset's profile");
    other.sent_report_delay_ms = Some(30_000);
    standing.profiles.insert("a_other".to_owned(), other);
    let engine = hosted(&standing);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let early = sent(engine, &members, 0);
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the send in flight"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A push that turns the first load limit on takes over a count whose sends
/// took no end: which of them ended is known to nobody. The count reads
/// each as ended, so the load limits read the sends from the push on, under
/// workers with no report. A send in flight at the push is not read, and
/// its end takes nothing.
#[test]
fn a_push_that_turns_the_first_load_limit_on_reads_the_sends_from_the_push_on() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..6 {
        drop(sent(engine, &members, 0));
    }
    let early = sent(engine, &members, 0);
    let next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "none of the sends ahead of the push"
    );
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)], "the sends since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "the end of a send ahead of the push takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// A send decided ahead of its worker's leave and made while the worker
/// is away, whose request ends behind that worker's return. No row that
/// stands took the send. The row that stands for the worker again counts
/// its ended sends behind the change's instant, so the end takes nothing
/// of the sends since, under a worker with no report.
#[test]
fn an_end_of_a_send_made_while_its_worker_was_away_takes_nothing_behind_the_return() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let placed = request(0, 0, WorkerLists::Single(members.lent()));
    let mut early = engine.place(&placed).expect("a placement");
    thread::sleep(Duration::from_millis(2));
    engine.forget(list[0].url());
    early.sent(Side::Single);
    engine.joined(list[0].url());
    thread::sleep(Duration::from_millis(2));
    let late = sent(engine, &members, 0);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)], "the send since");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the end of a send made while the worker was away takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

/// One request of the band zero over `members`, placed and not sent yet:
/// its send is made by the case, behind a push.
fn decided<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = request(0, 0, WorkerLists::Single(members.lent()));
    engine.place(&request).expect("a placement")
}

/// A send decided ahead of a push that turns the first load limit on, and
/// sent behind it. Its place held no lease under the document before,
/// so its placement states the send and no end, as a plain place's
/// does beside an admission. Each count records it whole: the load limit
/// reads it past its request's end, until its worker's next report
/// states it.
#[test]
fn a_send_decided_ahead_of_the_first_load_limit_and_sent_behind_it_counts_to_the_next_report() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    assert!(early.owes_events(), "a send is owed, under no lease");
    let next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "ahead of its end"
    );
    let late = sent(engine, &members, 0);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 200.0, 2)],
        "behind it too, and the send since"
    );
    drop(late);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "no count takes its end"
    );
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its worker's report states it"
    );
}

/// A send under a lease, decided ahead of a push that lifts its count's
/// time limit and sent behind it. The next count's rows are a copy,
/// which takes ends from the next document's leases on: the send joins
/// its row's ended sends at its dispatch, and reads as nothing on the
/// load limit, ahead of its end and behind it.
#[test]
fn a_send_decided_ahead_of_a_lifted_time_limit_and_sent_behind_it_reads_as_nothing() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "ahead of its end"
    );
    let late = sent(engine, &members, 0);
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "behind it: the send since"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 200.0, 2)]);
}

/// Between two documents that state a load limit under two report delays, a
/// send decided under the first and sent under the second counts on the
/// count that goes on, and its end takes it out.
#[test]
fn a_send_decided_under_another_report_delay_and_sent_behind_the_push_counts_and_ends() {
    let engine = hosted(&counting(1, None, None));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&counting(2, None, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// Between two documents that both state a load limit, a send decided under
/// the first and sent under the second still counts, and its end takes
/// it out: the count took every end until the push, and takes them on.
#[test]
fn a_send_decided_under_one_line_and_sent_under_the_next_counts_and_ends() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut early = decided(engine, &members);
    let next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 200.0, 2)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "and its end takes it out"
    );
}

/// A send told to the engine that stood while a push does its own work:
/// behind the next engine's take-over of the counts and ahead of the
/// store that puts its document in force. No word ends it. The push's
/// last step reads the count's held sends as ended once more, so the
/// load limit reads nothing of it, under a worker with no report.
#[test]
fn a_send_told_while_a_push_takes_over_reads_as_nothing() {
    let mut plain = stock("least_load");
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The count holds a row of the worker ahead of the push.
    drop(sent(engine, &members, 0));
    let mut early = decided(engine, &members);
    // The next document's engine keeps the standing count and takes the
    // counts over, as a push has it do first, and the send is told to
    // the engine that still stands.
    let mut next = applied(&admitting(stock("least_load"), 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    early.sent(Side::Single);
    let row = Candidate {
        id: WorkerId::from_address(list[0].url()),
        ..Candidate::default()
    };
    let flying = || {
        let count = &next.engine().sent_credits[0];
        count.pass(&RequestFacts::default()).flying(&row).requests
    };
    assert_eq!(flying(), 1, "the take-over read the row ahead of the send");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(flying(), 0, "the push's last step reads it as ended");
    drop(early);
}

/// A store's word of membership states its instant to the counts of
/// sends, as a gateway's word does: the worker it names is noted beside
/// that instant, with a row or with none. So the end of a send decided
/// ahead of the word, which no row took, takes nothing of the row that
/// stands for the worker behind it.
#[test]
fn a_stores_word_of_membership_states_its_instant_to_the_counts() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let id = WorkerId::from_address(list[0].url());
    let document = engine.document.load_full();
    let lease = |issued_micros| Lease {
        generation: document.spec.generation(),
        issued_micros,
        tokens: 1,
        ..Lease::default()
    };
    thread::sleep(Duration::from_millis(2));
    let early = lease(engine.clock.micros(Instant::now()));
    thread::sleep(Duration::from_millis(2));
    engine.on_membership(&Membership::Removed(id));
    thread::sleep(Duration::from_millis(2));
    let count = &document.spec.engine().sent_credits[0];
    let target = Target {
        id,
        ..Target::default()
    };
    let later = lease(engine.clock.micros(Instant::now()));
    count.dispatched(&later, &target, Side::Single, 0, || true);
    count.send_ended(0, (id, 0), &early, Side::Single, 0);
    let row = Candidate {
        id,
        ..Candidate::default()
    };
    let flying = count.pass(&RequestFacts::default()).flying(&row).requests;
    assert_eq!(flying, 1, "the row's own send stands");
}

/// What the first count of `spec`'s engine reads of the sends in flight
/// to the first rank of the worker at `url(at)`, as a load limit reads it.
fn flying_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.pass(&RequestFacts::default()).flying(&row).requests
}

/// What the first count of `spec`'s engine holds of sends to the first
/// rank of the worker at `url(at)`, as a stage that reads it whole.
fn held_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let count = &spec.engine().sent_credits[0];
    count.read(&RequestFacts::default(), &row).requests
}

/// A push that lifts the count's time limit copies each row where the
/// next engine takes over, and once more as its last step: the second
/// copy holds each send the standing count took, for the stages that
/// read the count whole. The copy takes ends from the next document's
/// leases alone, so its load limits read none of the sends it holds, whatever
/// the engine that stood is told around that step: an end and two sends
/// ahead of it, and an end behind it and ahead of the store.
#[test]
fn a_copy_reads_no_word_told_around_a_pushs_last_step() {
    let engine = hosted(&counting(1, Some(60_000), None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let [ended, flies] = [sent(engine, &members, 0), sent(engine, &members, 0)];
    let mut next = applied(&counting(2, None, None));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    // Told to the engine that still stands: an end and two sends.
    drop(ended);
    let late = [sent(engine, &members, 0), sent(engine, &members, 0)];
    assert_eq!(held_at(&next, 0), 2, "the copy as the take-over read it");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(held_at(&next, 0), 4, "each send the standing count took");
    assert_eq!(flying_at(&next, 0), 0, "a load limit reads none of them");
    // An end told behind the last step: the copy's row never hears it.
    drop(flies);
    assert_eq!(flying_at(&next, 0), 0, "and no end is missed");
    drop(late);
}

/// A push under the count's own settings goes on with the standing
/// count: the next engine holds that count itself, and no map is taken
/// over. A rank's first send told to the engine that stood while the
/// push does its work enters the one map. The next engine's load limit counts
/// it at once, and the send's end takes its own part.
#[test]
fn a_rank_first_heard_while_a_push_does_its_work_enters_the_one_map() {
    let engine = hosted(&admitting(stock("round_robin"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let mut next = applied(&admitting(stock("round_robin"), 2, sends_alone(100)));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    // The worker's first send, told to the engine that still stands.
    let first = sent(engine, &members, 0);
    assert_eq!(flying_at(&next, 0), 1, "the one map holds the rank");
    next.engine().succeed_again(standing.spec.engine(), None);
    assert_eq!(flying_at(&next, 0), 1, "behind the last step too");
    drop(first);
    assert_eq!(flying_at(&next, 0), 0, "its end takes its own part");
}

/// The second take-over brings back a row that the standing count holds
/// under an id that stands no more: a worker left the registry between
/// its decision and its send. The list told behind that take-over drops
/// the row again, so a copy does not hold the rank once the push
/// returns. A count under the standing count's settings is that count
/// itself and takes nothing over.
#[test]
fn a_row_under_an_id_that_stands_no_more_is_dropped_at_a_pushs_last_step() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    let live = registry(2);
    engine.set_registry(handed(&live));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let mut late = decided(engine, &members);
    let gone = usize::from(late.worker.url() == url(1));
    remove(&live, gone);
    late.sent(Side::Single);
    let standing = engine.document.load_full();
    assert_eq!(flying_at(&standing.spec, gone), 1, "the rank is entered");
    // The later document's count stands under a time limit: it is built
    // new, and takes a copy.
    let later = applied(&counting(2, Some(60_000), None));
    let pushed = engine.apply(later);
    pushed.expect("a number above the standing one");
    let document = engine.document.load_full();
    let row = Candidate {
        id: WorkerId::from_address(&url(gone)),
        ..Candidate::default()
    };
    let count = &document.spec.engine().sent_credits[0];
    assert!(!Arc::ptr_eq(count, &standing.spec.engine().sent_credits[0]));
    assert_eq!(
        count.read(&RequestFacts::default(), &row).requests,
        0,
        "the list dropped the row behind the second copy"
    );
    drop(late);
}

/// A push tells each worker that stands as joined to the stages built
/// new. That is no change of membership, and no count hears it: a count
/// under the standing count's settings is that count itself. So a send
/// decided ahead of the push and sent behind its store, to a rank the
/// count held no row of, lays a row that counts its ended sends behind
/// the worker's true last change: its end takes its own part, under a
/// worker with no report.
#[test]
fn a_send_decided_ahead_of_a_push_ends_on_the_row_it_lays_behind_it() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    engine.set_registry(handed(&registry(1)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    thread::sleep(Duration::from_millis(2));
    let mut early = decided(engine, &members);
    thread::sleep(Duration::from_millis(2));
    // The later document's profile has another text: it is built anew,
    // and its count goes on.
    let mut later = stock("least_load");
    let profile = later.profiles.get_mut("least_load");
    profile.expect("the preset's profile").filter.reverse();
    let pushed = engine.apply(applied(&admitting(later, 2, sends_alone(100))));
    pushed.expect("a number above the standing one");
    asked(engine, &members);
    early.sent(Side::Single);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)], "it counts");
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 100.0, 1)],
        "its end takes its own part"
    );
}

/// A push that builds a profile anew under its count's settings goes
/// on with the standing count: no reader of the count is kept, and the
/// next engine still holds the standing count itself. So a rank's first
/// send that the engine that stood is told behind the push's last step
/// is counted by the next engine's load limit, and the end of that send takes
/// its own part: a later send to the rank stands whole.
#[test]
fn a_rank_first_heard_behind_a_pushs_last_step_is_counted_and_ends_on_its_own_row() {
    let engine = hosted(&admitting(stock("least_load"), 1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The later document's profile has another text: it is built anew.
    let mut later = stock("least_load");
    let profile = later.profiles.get_mut("least_load");
    profile.expect("the preset's profile").filter.reverse();
    let mut next = applied(&admitting(later, 2, sends_alone(100)));
    let standing = engine.document.load_full();
    // The push's own steps on the counts: the keep, the take-over, and
    // the take-over once more as its last step.
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    // The worker's first send, told to the engine that still stands.
    let early = sent(engine, &members, 0);
    assert_eq!(
        flying_at(&next, 0),
        1,
        "the next engine's load limit counts it"
    );
    // A later send to the rank, told to the next engine's count, and the
    // early send's end.
    let target = Target {
        id: WorkerId::from_address(list[0].url()),
        ..Target::default()
    };
    let late = Lease {
        generation: 2,
        issued_micros: engine.clock.micros(Instant::now()),
        tokens: 1,
        ..Lease::default()
    };
    let count = &next.engine().sent_credits[0];
    count.dispatched(&late, &target, Side::Single, 0, || true);
    assert_eq!(flying_at(&next, 0), 2, "both sends");
    drop(early);
    assert_eq!(flying_at(&next, 0), 1, "the later send stands whole");
}

/// The document of the two cases of a pick kept from its profile: the
/// stock `round_robin` whose binding's sessions rule keeps the picks it
/// places from the profile, with one load limit of this host's sends alone.
/// A key's first request is its profile's, and each later one follows
/// the pin: the rule places it alone.
fn keeping() -> PolicySpec {
    let mut document = admitting(stock("round_robin"), 1, sends_alone(100));
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.bindings[0].sessions = Some(rule.expect("a sessions rule"));
    document
}

/// One request of the key `talk-1` over `members`, placed and sent.
fn talked<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Placement<'a> {
    let request = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    placement
}

/// The end of a pick that its sessions rule keeps from the profile is
/// told to the admissions' own count, which took its send: the send
/// leaves its load limit there. The side's count never took it: its ended
/// sends do not move, and the send of the key's first request counts on
/// beside it.
#[test]
fn an_end_of_a_pick_kept_from_its_profile_leaves_its_load_limit_by_the_own_count() {
    let engine = hosted(&keeping());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let kept = talked(engine, &members);
    assert!(Arc::ptr_eq(&kept.worker, &first.worker), "the pin");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 200.0, 2)]);
    drop(kept);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 200.0, 2)],
        "the kept send left, and the side's count reads what it read"
    );
    drop(first);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "the profile's send ended"
    );
}

/// A load limit reads the admissions' own count less its ended sends, as it
/// reads a side's count. Past a row's far bound the count holds fewer
/// sends than it took, and the load limit still reads the kept sends in
/// flight.
#[test]
fn a_load_limit_reads_the_kept_sends_in_flight_past_a_rows_far_bound() {
    let engine = hosted(&keeping());
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    for _ in 0..60_000 {
        drop(talked(engine, &members));
    }
    let flying: Vec<_> = (0..3).map(|_| talked(engine, &members)).collect();
    swept(engine);
    let document = engine.document.load_full();
    assert!(
        own_at(&document.spec, 0) < 60_000,
        "the far bound let sends go"
    );
    assert_eq!(
        load_limits_of(engine),
        [(4.0, 100.0, 1)],
        "the three kept sends in flight, and the profile's send"
    );
    drop(flying);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    drop(first);
}

/// The document of [`counting`] under the generation `number` and the
/// report delay given, whose binding's sessions rule keeps the picks it
/// places from the profile, as [`keeping`]'s does: a stage of its
/// profile reads the count of sends, so the profile states a delay.
fn keeping_under(number: u64, delay_ms: Option<u32>) -> PolicySpec {
    let mut document = counting(number, None, delay_ms);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.bindings[0].sessions = Some(rule.expect("a sessions rule"));
    document
}

/// What the admissions' own count of `spec`'s first pool holds of sends
/// to the worker at `url(at)`.
fn own_at(spec: &AppliedSpec, at: usize) -> u32 {
    let row = Candidate {
        id: WorkerId::from_address(&url(at)),
        ..Candidate::default()
    };
    let admitted = spec.engine().admitted();
    admitted.expect("an admission is on").untold_sent(0, &row)
}

/// One push with picks kept from the profile, to a document under the
/// report delay given. A key's first request is its profile's. The next
/// engine takes over, and the engine that still stands is then told the
/// worker's first pick that the rule places alone. The answer is what
/// the next document's own count holds of that pick: behind the first
/// take-over, and behind the push's last step.
fn told_while_a_push_works(delay_ms: Option<u32>) -> (u32, u32) {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let mut next = applied(&keeping_under(2, delay_ms));
    let standing = engine.document.load_full();
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    let kept = talked(engine, &members);
    assert_eq!(own_at(&standing.spec, 0), 1, "the standing count took it");
    let between = own_at(&next, 0);
    next.engine().succeed_again(standing.spec.engine(), None);
    let held = own_at(&next, 0);
    drop(kept);
    drop(first);
    (between, held)
}

/// A push under another report delay, with picks kept from the profile.
/// The admissions' own count is built new and takes a copy where the
/// next engine takes over, and once more as the push's last step, as a
/// count of sends does. A pick that the standing engine is told between
/// the two is in no copy until the second holds it.
#[test]
fn a_kept_pick_told_while_a_push_does_its_work_is_in_the_next_copy() {
    assert_eq!(told_while_a_push_works(Some(60_000)), (0, 1));
}

/// A push under the standing settings. The admissions' own count
/// follows the standing one from the first take-over on: a row that a
/// worker's first kept pick lays behind it stands in the one set of
/// entries. The next count reads the pick at once, and once behind
/// the push's last step.
#[test]
fn a_workers_first_kept_pick_told_while_a_push_does_its_work_is_in_the_next_count() {
    assert_eq!(told_while_a_push_works(None), (1, 1));
}

/// A pick told ahead of a push's first take-over is counted once behind
/// its last step. Under another report delay the second copy is made
/// anew from the standing count and stands in the place of the first.
/// Under the standing count's settings the own count follows the
/// standing one, and the second run finds it so.
#[test]
fn a_pick_told_ahead_of_a_pushs_first_take_over_is_counted_once_behind_its_last_step() {
    for delay_ms in [Some(60_000), None] {
        let engine = hosted(&keeping_under(1, None));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let first = talked(engine, &members);
        let early = talked(engine, &members);
        let mut next = applied(&keeping_under(2, delay_ms));
        let standing = engine.document.load_full();
        next.keep_from(&standing.spec);
        next.engine().succeed(standing.spec.engine());
        assert_eq!(own_at(&next, 0), 1, "the first take-over holds it");
        next.engine().succeed_again(standing.spec.engine(), None);
        assert_eq!(own_at(&next, 0), 1, "and the second holds it once");
        drop(early);
        drop(first);
    }
}

/// The second copy brings back a row that the standing own count holds
/// under an id that stands no more: a worker left the registry between
/// a kept pick's decision and its send. The list told behind that copy
/// drops the row again, as it drops such a row of a count of sends.
#[test]
fn an_own_counts_row_under_an_id_that_stands_no_more_is_dropped_at_a_pushs_last_step() {
    let engine = hosted(&keeping_under(1, None));
    let live = registry(2);
    engine.set_registry(handed(&live));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let gone = usize::from(first.worker.url() == url(1));
    let again = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Single(members.lent()))
    };
    let mut late = engine.place(&again).expect("a placement");
    remove(&live, gone);
    late.sent(Side::Single);
    let standing = engine.document.load_full();
    assert_eq!(own_at(&standing.spec, gone), 1, "the row is entered");
    let pushed = engine.apply(applied(&keeping_under(2, Some(60_000))));
    pushed.expect("a number above the standing one");
    let document = engine.document.load_full();
    assert_eq!(
        own_at(&document.spec, gone),
        0,
        "the list dropped the row behind the second copy"
    );
    drop(late);
    drop(first);
}

/// `document` whose first binding's sessions rule keeps the picks it
/// places from the profile, by the header `x-talk`, as [`keeping`]'s
/// does.
fn kept_by(mut document: PolicySpec) -> PolicySpec {
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
    document.bindings[0].sessions = Some(rule.expect("a sessions rule"));
    document
}

/// The stock `round_robin` under the generation `number`, whose rule
/// keeps its picks from the profile ([`kept_by`]), with the admission's
/// load limits `load_limits`.
fn keeping_with(number: u64, load_limits: Value) -> PolicySpec {
    kept_by(admitting(stock("round_robin"), number, load_limits))
}

/// Under a time limit the admissions' own count takes no end, as a
/// side's count takes none there: a kept pick counts on its load limit past
/// its request's end, to that limit.
#[test]
fn a_kept_pick_under_a_time_limit_counts_to_its_limit() {
    let engine = hosted(&kept_by(counting(1, Some(60_000), None)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the kept pick counts on behind its end"
    );
    drop(first);
}

/// A push under the standing settings: the admissions' own count goes on
/// with the standing count's entries and their ended sends, and takes
/// ends on as that count did. A kept pick in flight at the push counts
/// on, and its end under the next document takes it out.
#[test]
fn a_kept_pick_in_flight_at_a_push_under_the_standing_settings_ends_behind_it() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    let early = talked(engine, &members);
    let next = applied(&keeping_under(2, None));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the kept pick in flight and the profile's send, less the pick that ended"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "its end takes it out"
    );
    drop(first);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(0.0, 100.0, 1)]);
}

/// A push under another report delay: the admissions' own count is a
/// copy, and takes ends from the next document's leases on. It reads
/// each kept pick it holds as ended, so a pick in flight at the push
/// leaves the load limit there, and its end takes nothing of a later pick.
#[test]
fn a_push_under_another_report_delay_reads_a_kept_pick_in_flight_as_ended() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let early = talked(engine, &members);
    let next = applied(&keeping_under(2, Some(60_000)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the profile's send, whose count goes on: the copy reads the kept pick as ended"
    );
    thread::sleep(Duration::from_millis(2));
    let late = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "and a kept pick since"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the earlier pick's end takes nothing"
    );
    drop(late);
    swept(engine);
    assert_eq!(load_limits_of(engine), [(1.0, 100.0, 1)]);
    drop(first);
}

/// A push that sets a time limit: the admissions' own count under the
/// limit is a copy of the kept sends that stand, and takes no end. The
/// load limit reads a kept pick in flight at the push, and reads it on past
/// its end, to its time limit. It reads again a kept pick that ended ahead
/// of the push: the standing count holds an ended send until its
/// worker's next report, and a count under a time limit reads no send
/// as ended.
#[test]
fn a_push_that_sets_a_time_limit_leaves_the_kept_sends_as_they_stand() {
    let engine = hosted(&keeping_under(1, None));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    drop(talked(engine, &members));
    let early = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1)],
        "the profile's send and the kept pick in flight"
    );
    let next = applied(&kept_by(counting(2, Some(60_000), None)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 100.0, 1)],
        "each send that stands, the ended pick too"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(3.0, 100.0, 1)],
        "no end is taken under a time limit"
    );
    drop(first);
}

/// A kept pick sent under a spec with no admission ends behind the push
/// that states the first load limit: no count of the admissions' own stood,
/// and no row took its send. The next spec's own count takes ends from
/// its own leases on, so that end takes nothing of the row a later kept
/// pick lays for its worker.
#[test]
fn a_kept_pick_sent_under_a_spec_with_no_admission_takes_nothing_at_its_end() {
    let mut plain = kept_by(stock("round_robin"));
    plain.generation = 1;
    let engine = hosted(&plain);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let first = talked(engine, &members);
    let early = talked(engine, &members);
    let next = applied(&keeping_with(2, sends_alone(100)));
    engine.apply(next).expect("a number above the standing one");
    asked(engine, &members);
    let late = talked(engine, &members);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the pick since the push"
    );
    drop(early);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1)],
        "the end of a send that no row took takes nothing"
    );
    drop(late);
    drop(first);
}

/// A kept pick told to the engine before a push, behind the push's last
/// step and as its worker's first, counts under the next engine too. The
/// next engine's own count follows the standing one under the same two
/// settings: the two read one set of entries.
#[test]
fn a_kept_pick_told_to_the_engine_before_a_push_counts_under_the_next_one() {
    let engine = hosted(&keeping_with(1, sends_alone(100)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The key's first request is its profile's: no own count takes it.
    let first = talked(engine, &members);
    // The push as an apply runs it, with the first engine left in force.
    let standing = engine.document.load_full();
    let mut next = applied(&keeping_with(2, sends_alone(100)));
    next.keep_from(&standing.spec);
    next.engine().succeed(standing.spec.engine());
    next.engine().succeed_again(standing.spec.engine(), None);
    let own = || {
        let admitted = next.engine().admitted().expect("an admission is on");
        let row = Candidate {
            id: WorkerId::from_address(list[0].url()),
            ..Candidate::default()
        };
        admitted.untold_sent(0, &row)
    };
    assert_eq!(own(), 0, "no kept pick yet");
    let late = talked(engine, &members);
    assert_eq!(own(), 1, "a kept pick told to the first engine since");
    drop(late);
    drop(first);
}

/// The document of the cases of a pair whose sides a sessions rule keeps
/// from their profiles: the stock pair of `round_robin` under the
/// generation `number`, with one load limit a pool. The prefills' load
/// limit reads this host's sends. The decodes' reads them too, or the
/// workers' reports alone: no term of that pool reads a send then, and the
/// admissions keep no count of their own for it.
fn keeping_pairs(number: u64, decode_sends: bool) -> PolicySpec {
    let decode = if decode_sends {
        "sent.requests"
    } else {
        "load.queued"
    };
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 100 },
        { "pool": "decode", "used": { decode: 1 }, "capacity": 100 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = kept_by(admitting(presets, number, load_limits));
    document.view.max_report_age_ms = Some(15_000);
    document
}

/// The two lists of a pair's bed, the prefills' first.
type Sides = [Arc<[Arc<dyn Worker>]>; 2];

/// One worker a side, and the two lists as their host publishes them:
/// every send of a side is one member's.
fn one_a_side() -> (Sides, [PublishedList; 2]) {
    let sides = [
        side("prefill", WorkerType::Prefill, 1),
        side("decode", WorkerType::Decode, 1),
    ];
    let published = [&sides[0], &sides[1]].map(|list| PublishedList::new(Arc::clone(list)));
    (sides, published)
}

/// One pair of the key `talk-1` over `published`, placed and not sent.
/// The key's first pair is its profiles', and each later one follows the
/// pin on both sides: the rule places it alone.
fn talk_paired<'a>(
    engine: &'static InProcess,
    published: &'a [PublishedList; 2],
    classes: &'a PartnerClasses,
) -> Placement<'a> {
    let request = PlaceRequest {
        headers: &[("x-talk", "talk-1")],
        ..request(0, 0, WorkerLists::Pair(paired(published, classes)))
    };
    engine.place(&request).expect("a placement")
}

/// [`talk_paired`], sent on both sides.
fn talked_pair<'a>(
    engine: &'static InProcess,
    published: &'a [PublishedList; 2],
    classes: &'a PartnerClasses,
) -> Placement<'a> {
    let mut pair = talk_paired(engine, published, classes);
    pair.sent(Side::Prefill);
    pair.sent(Side::Decode);
    pair
}

/// What the admissions' own counts of the engine's document hold of the
/// one worker of each side: the prefills' pool first.
fn own_of_sides(engine: &InProcess, sides: &Sides) -> [u32; 2] {
    let document = engine.document.load_full();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    [0, 1].map(|pool| {
        let row = Candidate {
            id: WorkerId::from_address(sides[pool][0].url()),
            ..Candidate::default()
        };
        admitted.untold_sent(pool, &row)
    })
}

/// What the decodes' load limit of the engine's document reads, behind the
/// upkeep's pass.
fn decodes_use(engine: &InProcess) -> f64 {
    swept(engine);
    load_limits_of(engine)[1].0
}

/// A pair's side that its sessions rule keeps from the profile leaves
/// its own pool's load limit at its own end: the admissions' own count of that
/// pool takes the end, and the other pool's does not move.
#[test]
fn a_kept_side_of_a_pair_leaves_its_own_pools_load_limit_at_its_own_end() {
    let engine = hosted(&keeping_pairs(1, true));
    let (sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut kept = talked_pair(engine, &published, &classes);
    assert_eq!(
        own_of_sides(engine, &sides),
        [1, 1],
        "the rule keeps both sides of the key's later pair"
    );
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 100.0, 1), (2.0, 100.0, 1)]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    kept.ended(Side::Prefill, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (2.0, 100.0, 1)],
        "the kept prefill's end takes the prefills'"
    );
    kept.ended(Side::Decode, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "the kept decode's end takes the decodes'"
    );
    drop(kept);
    drop(first);
}

/// A host may list one worker on both sides of a pair. The admissions
/// keep a count of their own a pool, and an end is told to the counts
/// of its own side's pool alone, as its send was. So that worker's kept
/// prefill counts on behind the end of its kept decode.
#[test]
fn a_kept_decodes_end_leaves_the_prefills_count_of_a_worker_on_both_sides() {
    let engine = hosted(&keeping_pairs(1, true));
    let both = side("both", WorkerType::Regular, 1);
    let published = [&both, &both].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let ended = Outcome::reported(200, TransportClass::Ok);
    // The key's first pair is its profiles': it ends, and the load limits
    // read the kept pair alone.
    let mut first = talked_pair(engine, &published, &classes);
    first.ended(Side::Prefill, ended);
    first.ended(Side::Decode, ended);
    let mut kept = talked_pair(engine, &published, &classes);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (1.0, 100.0, 1)],
        "the kept pair, a side a load limit"
    );
    kept.ended(Side::Decode, ended);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(1.0, 100.0, 1), (0.0, 100.0, 1)],
        "the kept prefill counts on"
    );
    drop(kept);
    drop(first);
}

/// A kept decode that was issued with its prefill and never sent is
/// released in the place of its send. No count took it: the admissions'
/// own count takes a kept side at its dispatch. So the release ends
/// nothing there, and a later kept decode of that worker counts whole.
#[test]
fn a_kept_decode_released_in_the_place_of_its_send_ends_nothing() {
    let engine = hosted(&keeping_pairs(1, true));
    let (sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut unsent = talk_paired(engine, &published, &classes);
    unsent.sent(Side::Prefill);
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        own_of_sides(engine, &sides),
        [2, 1],
        "two kept prefills, and the one kept decode that went"
    );
    drop(unsent);
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(2.0, 100.0, 1), (2.0, 100.0, 1)],
        "the unsent pair's prefill ended, and its decode's release took nothing"
    );
    drop(late);
    drop(first);
}

/// The first load limit that reads the decodes' sends, behind a document
/// whose decodes' load limit read reports alone: no count of the admissions'
/// own stood for that pool. The next document's takes ends from its own
/// leases on. A kept decode decided under the document before and sent
/// behind the push is born ended there: the load limit reads nothing of it,
/// ahead of its end and behind it. It reads the decode of the key's
/// first pair, which its stages heard of, and the late pair's.
#[test]
fn a_kept_decode_decided_ahead_of_its_pools_first_load_limit_of_sends_reads_as_nothing() {
    let engine = hosted(&keeping_pairs(1, false));
    let (sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talk_paired(engine, &published, &classes);
    early.sent(Side::Prefill);
    let next = applied(&keeping_pairs(2, true));
    engine.apply(next).expect("a number above the standing one");
    early.sent(Side::Decode);
    assert_eq!(
        own_of_sides(engine, &sides)[1],
        1,
        "the decodes' own count took the send"
    );
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(decodes_use(engine), 2.0, "ahead of the early decode's end");
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(decodes_use(engine), 2.0, "and behind it");
    drop(late);
    drop(early);
    drop(first);
}

/// A kept decode that is born ended under one document stays ended
/// under the next: a push under the standing settings carries the
/// generation the own count takes ends from, as it carries a side's
/// count's. So the decode's end takes nothing of the count that goes on
/// from the first: the load limit reads on the decode of the key's first
/// pair, which its stages heard of, and the late pair's.
#[test]
fn a_kept_decode_born_ended_stays_ended_across_the_next_push() {
    let engine = hosted(&keeping_pairs(1, false));
    let (_sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talk_paired(engine, &published, &classes);
    early.sent(Side::Prefill);
    for number in [2, 3] {
        let next = applied(&keeping_pairs(number, true));
        engine.apply(next).expect("a number above the standing one");
        if number == 2 {
            early.sent(Side::Decode);
        }
    }
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the first pair's decode and the late pair's"
    );
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the end of a decode that was born ended takes nothing"
    );
    drop(late);
    drop(early);
    drop(first);
}

/// A kept decode sent under a document that kept no count of the
/// admissions' own for its pool ends behind the push that states the
/// pool's first load limit of sends: no row took its send. Its end takes
/// nothing of the row a later kept decode lays for its worker: the load limit
/// reads on that decode, and the one of the key's first pair, which its
/// stages heard of.
#[test]
fn a_kept_decode_sent_ahead_of_its_pools_first_load_limit_of_sends_takes_nothing_at_its_end() {
    let engine = hosted(&keeping_pairs(1, false));
    let (_sides, published) = one_a_side();
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let first = talked_pair(engine, &published, &classes);
    let mut early = talked_pair(engine, &published, &classes);
    let next = applied(&keeping_pairs(2, true));
    engine.apply(next).expect("a number above the standing one");
    let late = talked_pair(engine, &published, &classes);
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the first pair's decode and the late pair's"
    );
    early.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(
        decodes_use(engine),
        2.0,
        "the end of a send that no row took takes nothing"
    );
    drop(late);
    drop(early);
    drop(first);
}

/// A plain model's send beside another binding's admission. Its place holds
/// no lease, its placement states its send, and no count takes an end of
/// it. Each count records it whole, as a count records a send under a
/// document with no load limit: the load limit of that admission reads it
/// across the upkeep's pass and past its request's end, until its worker's
/// next report states it.
#[test]
fn a_send_owed_beside_an_admission_counts_to_its_workers_next_report() {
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
        [(1.0, 200.0, 2)],
        "no count takes its end"
    );
    reported(engine, &list, 0);
    assert_eq!(
        load_limits_of(engine),
        [(0.0, 200.0, 2)],
        "its worker's report states it"
    );
}
