//! The cases of a host's `share` of each worker's room under a load limit,
//! between two load reports: what the host sent to a worker since its
//! report stays on the host's side of the share across the upkeep's
//! passes, until a report states it or its request ends.

use std::{
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{identity::basic::Worker, worker::WorkerType};

use super::{
    admitting, counted,
    ended::{asked, reported, sent, swept},
    hosted, load_limits_of, paired, pool, request, side, stock,
};
use crate::{
    document::spec::{AdmissionMode, AppliedSpec, PolicySpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{lists::PublishedList, task::tests::MODEL, InProcess, WorkerLists},
        DecisionEngine, PartnerClasses, PlaceRequest, Prompt, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, ReleaseReason, Side, TransportClass},
        Placement,
    },
};

/// `document` whose first binding names the admission `batch`: on, holding
/// every band under zero with `load_limits`, eight tickets at the most and
/// the `share` of each load limit's room. The admission's mode is the
/// one [`admitting`] writes, `count-only`.
fn at_a_share(document: PolicySpec, share: f64, load_limits: Value) -> PolicySpec {
    let mut document = admitting(document, 1, load_limits);
    for admission in document.admissions.values_mut() {
        admission.share = share;
    }
    document
}

/// The engine of [`at_a_share`] under `enforce`, whose host holds
/// requests.
fn sharing(document: PolicySpec, share: f64, load_limits: Value) -> &'static InProcess {
    let mut document = at_a_share(document, share, load_limits);
    for admission in document.admissions.values_mut() {
        let scheduler = admission.scheduler.as_mut().expect("a scheduler");
        scheduler.mode = AdmissionMode::Enforce;
    }
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// One load limit of the `single` role: the requests each worker's
/// report says wait on it and this host's sends since, twelve a worker.
fn queued_and_sent() -> Value {
    json!({ "single": [{ "limit": 12, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }] })
}

/// The list of two workers of the cases over one pool, and the list as
/// its host publishes it. The list was asked of `engine`, and a report of
/// each worker was read that states nothing: 0 of 24.
pub(super) fn staffed(engine: &'static InProcess) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(load_limits_of(engine), [(0.0, 24.0, 2)]);
    (list, members)
}

/// The engine of the cases over one pool, under `enforce` and `share`,
/// with its list ([`staffed`]) under the load limit of
/// [`queued_and_sent`].
fn run(share: f64) -> (&'static InProcess, Arc<[Arc<dyn Worker>]>, PublishedList) {
    let mut document = stock("round_robin");
    document.view.max_report_age_ms = Some(15_000);
    let engine = sharing(document, share, queued_and_sent());
    let (list, members) = staffed(engine);
    (engine, list, members)
}

/// One request of the held band, as `asks` places it: sent where it
/// passes, and its ticket given up where it is held.
fn held<'a>(
    engine: &'static InProcess,
    asks: &PlaceRequest<'a>,
    sides: &[Side],
) -> Option<Placement<'a>> {
    match engine.place(asks) {
        Ok(mut placement) => {
            for side in sides {
                placement.sent(*side);
            }
            Some(placement)
        }
        Err(Unplaced::Held(ticket)) => {
            engine.give_up(ticket, ReleaseReason::ClientGone);
            None
        }
        Err(other) => panic!("neither placed nor held: {other:?}"),
    }
}

/// Held requests over `members` ask one after another until one does not
/// pass: the placements of those that passed, each sent and in flight.
fn passing<'a>(engine: &'static InProcess, members: &'a PublishedList) -> Vec<Placement<'a>> {
    passing_to(engine, members, usize::MAX - 1)
}

/// [`passing`], at most one past `most`.
pub(super) fn passing_to<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
    most: usize,
) -> Vec<Placement<'a>> {
    let asks = request(-100, 0, WorkerLists::Single(members.lent()));
    let placed = std::iter::from_fn(|| held(engine, &asks, &[Side::Single]));
    placed.take(most + 1).collect()
}

/// A quarter of a worker's twelve is three requests: three pass on each
/// of the two workers, and the seventh request is held. The upkeep's pass
/// restates the six sends into their workers' parts, where they are this
/// host's own still: no held request passes behind that pass, nor behind
/// the next two.
#[test]
fn a_hosts_share_is_not_handed_out_again_at_the_upkeeps_pass() {
    let (engine, _list, members) = run(0.25);
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 6, "a quarter of each worker's 12");
    for pass in 0..3 {
        swept(engine);
        assert_eq!(load_limits_of(engine), [(6.0, 24.0, 2)], "at pass {pass}");
        let more = passing(engine, &members);
        assert_eq!(more.len(), 0, "behind pass {pass}: the share is used up");
    }
    drop(flying);
}

/// The band that is not held uses the share up. Its sends are this
/// host's too: with three of them out on each worker no held request
/// passes, though each worker stands far under its limit. Behind the
/// upkeep's pass none passes either.
#[test]
fn the_sends_of_a_band_not_held_use_the_share_up() {
    let (engine, _list, members) = run(0.25);
    let flying: Vec<_> = (0..6).map(|_| sent(engine, &members, 0)).collect();
    let ahead = passing(engine, &members);
    assert_eq!(ahead.len(), 0, "each worker's three are out");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(6.0, 24.0, 2)], "6 of 24");
    let behind = passing(engine, &members);
    assert_eq!(behind.len(), 0, "the upkeep's pass hands out nothing");
    drop((flying, ahead));
}

/// With a ticket waiting, the upkeep's wake hands out no turn past the
/// share: the ticket waits across the passes. A report that states the
/// sends opens the share of each worker's room that is left, and the
/// ticket's turn comes behind it.
#[tokio::test]
async fn the_upkeeps_wake_hands_no_turn_out_past_the_share() {
    let (engine, list, members) = run(0.25);
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 6, "a quarter of each worker's 12");
    // A request is made for each call, between two awaits.
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the share is used up: {waits:?}");
    };
    let waiting = |engine: &InProcess| {
        let waiting = engine.tickets.waiting();
        waiting.iter().map(|(_, tickets)| *tickets).sum::<u32>()
    };
    for pass in 0..3 {
        engine.sweep(Instant::now());
        assert_eq!(waiting(engine), 1, "no turn at pass {pass}");
    }
    // Each worker's report states four requests, the three that were sent
    // to it among them. Their ends take nothing behind it.
    reported(engine, &list, 4);
    drop(flying);
    assert_eq!(engine.turn(ticket).await, Turn::Now, "a quarter of each 8");
    drop(place(Some(ticket)).expect("its turn came"));
}

/// A report gives the share back, and the upkeep's pass behind it hands
/// out no more. Each worker's report states four requests, the host's
/// three sends to it among them, so the host's side falls to nothing: a
/// quarter of the room that a worker has left is two requests, and two
/// pass on each. The pass restates those four as the host's own.
#[test]
fn a_report_that_states_the_sends_gives_the_share_back_once() {
    let (engine, list, members) = run(0.25);
    let first = passing(engine, &members);
    assert_eq!(first.len(), 6, "a quarter of each worker's 12");
    reported(engine, &list, 4);
    assert_eq!(
        load_limits_of(engine),
        [(8.0, 24.0, 2)],
        "the reports hold eight"
    );
    let second = passing(engine, &members);
    assert_eq!(second.len(), 4, "a quarter of each worker's 8, no fifth");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(12.0, 24.0, 2)]);
    let third = passing(engine, &members);
    assert_eq!(third.len(), 0, "the four are this host's own");
    drop((first, second));
}

/// The whole share reads as it did, under `enforce`: a host that keeps
/// no share books by what its workers hold and the ceiling alone, across
/// the upkeep's pass too.
#[test]
fn the_whole_share_passes_the_whole_room_across_the_upkeeps_pass() {
    let (engine, _list, members) = run(1.0);
    let flying: Vec<_> = (0..6).map(|_| sent(engine, &members, -100)).collect();
    swept(engine);
    assert_eq!(load_limits_of(engine), [(6.0, 24.0, 2)]);
    let more = passing_to(engine, &members, 18);
    assert_eq!(more.len(), 18, "the room that is left, whole");
    drop((flying, more));
}

/// A send that ended leaves the host's side at its worker's next restate,
/// and the share opens by it. Four of the six sends end, two of each
/// worker's: one is out on each. Behind the upkeep's pass two more pass on
/// each worker.
#[test]
fn an_ended_send_gives_its_share_back_at_the_next_pass() {
    let (engine, _list, members) = run(0.25);
    let mut flying = passing(engine, &members);
    assert_eq!(flying.len(), 6, "a quarter of each worker's 12");
    // The profile sends by turns: the first two went to one worker each.
    flying.truncate(2);
    let ahead = passing(engine, &members);
    assert_eq!(ahead.len(), 0, "an end moves no load limit by itself");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 24.0, 2)], "two are out");
    // A quarter of a worker's 11 left, less three quarters of its one send
    // that is out, is two requests.
    let more = passing(engine, &members);
    assert_eq!(more.len(), 4, "two more on each worker, no fifth");
    drop((flying, more));
}

/// A pair keeps to its share of each side's load limit, by that side's
/// own sends. Half of the prefill's room of 8 is four pairs: those four
/// pass, and they use that share up while half of the decode's 16 stands
/// open. Behind the upkeep's pass no pair passes. The prefills of two
/// pairs end: two more pairs pass, by the prefills' load limit alone.
#[test]
fn a_pair_keeps_to_its_share_of_each_sides_load_limit() {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 16, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = sharing(presets, 0.5, load_limits);
    // One worker a side: every send of a side is one member's.
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let entered = request(0, 0, WorkerLists::Pair(paired(&published, &classes)));
    drop(engine.place(&entered).expect("a placement"));
    let asks = request(-100, 0, WorkerLists::Pair(paired(&published, &classes)));
    let both = [Side::Prefill, Side::Decode];
    let passing = || -> Vec<_> { std::iter::from_fn(|| held(engine, &asks, &both)).collect() };
    let mut flying = passing();
    assert_eq!(flying.len(), 4, "half of the prefill's 8");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(4.0, 8.0, 1), (4.0, 16.0, 1)]);
    assert_eq!(passing().len(), 0, "the four are this host's own");
    let ended = Outcome::reported(200, TransportClass::Ok);
    for pair in &mut flying[..2] {
        pair.ended(Side::Prefill, ended);
    }
    swept(engine);
    assert_eq!(load_limits_of(engine), [(2.0, 8.0, 1), (4.0, 16.0, 1)]);
    // The prefill: half of 6, less half of the two that are out, is two
    // pairs. The decode: half of 12, less half of the four that are out,
    // is four.
    let more = passing();
    assert_eq!(more.len(), 2, "by the prefills' load limit");
    drop((flying, more));
}

/// Under `count-only` at a `share` under 1 the count reads what `enforce`
/// would hold, by the same rule. Six requests pass, a quarter of each
/// worker's twelve, and the next three are counted `would-hold`: two
/// ahead of the upkeep's pass and one behind it, where the sends stand in
/// their workers' parts as this host's own.
#[test]
fn a_count_only_admission_counts_by_the_share_across_the_upkeeps_pass() {
    let mut document = stock("round_robin");
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&at_a_share(document, 0.25, queued_and_sent()));
    let (_list, members) = staffed(engine);
    let mut flying: Vec<_> = (0..8).map(|_| sent(engine, &members, -100)).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (6, 2),
        "a quarter of each worker's 12"
    );
    // The eighth was placed all the same: its request ends here, so seven
    // sends are out at the pass.
    drop(flying.pop());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(7.0, 24.0, 2)]);
    flying.push(sent(engine, &members, -100));
    assert_eq!(
        counted(engine, Some(-100)),
        (6, 3),
        "the seven are this host's own behind the pass"
    );
    drop(flying);
}

/// The share's rule keeps a load limit's own metric on the host's side
/// too: the tokens of this host's sends that are left to prefill. No
/// worker holds a block of these prompts, so a send counts its 300
/// tokens whole. A quarter of a worker's 1,200 is one such prompt: one
/// passes on each worker, and the next three are counted `would-hold`,
/// two ahead of the upkeep's pass and one behind it.
#[test]
fn the_tokens_left_to_prefill_stay_on_the_hosts_side_across_the_upkeeps_pass() {
    let load_limits =
        json!({ "single": [{ "limit": 1200, "metrics": [{ "name": "sent.uncached_tokens" }] }] });
    let engine = hosted(&at_a_share(stock("round_robin"), 0.25, load_limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    let ids = [7_u32; 300];
    let sent = || {
        let prompt = Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..request(-100, 0, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        placement
    };
    let mut flying: Vec<_> = (0..4).map(|_| sent()).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 2),
        "a quarter of each worker's 1,200"
    );
    // The fourth was placed all the same: its request ends here, so three
    // prompts are out at the pass.
    drop(flying.pop());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(900.0, 2400.0, 2)]);
    flying.push(sent());
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 3),
        "the three prompts are this host's own behind the pass"
    );
    drop(flying);
}

/// A request larger than this host's share of a load limit's room is
/// placed on an idle pool. Two workers hold 500 tokens each here, and a
/// host at a quarter keeps 250 of the 1,000. A request at the share
/// passes, and so does one over the whole ceiling, by the rule of a part
/// that no room takes. A request between the two passes as well: nothing
/// is out, so no end and no report can bring it more room, and a ticket
/// would wait out its queue's timeout and be refused.
#[tokio::test]
async fn a_request_over_a_hosts_share_is_placed_on_an_idle_pool() {
    let load_limits =
        json!({ "single": [{ "limit": 500, "metrics": [{ "name": "sent.tokens" }] }] });
    let engine = sharing(stock("round_robin"), 0.25, load_limits);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 0);
    assert_eq!(load_limits_of(engine), [(0.0, 1000.0, 2)]);
    let ids = [7_u32; 1001];
    // A request is made for each call, between two awaits. Its placement
    // is given up at once: the pool is idle again for the next.
    let place = |tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|_| ())
    };
    // Each request's tokens with how its ticket's wait ended, and `None`
    // for a request that took no ticket.
    let mut told = Vec::new();
    for tokens in [250, 251, 1000, 1001] {
        let waited = match place(tokens, None) {
            Ok(()) => None,
            Err(Unplaced::Held(ticket)) => {
                let turn = engine.turn(ticket).await;
                if turn == Turn::Now {
                    place(tokens, Some(ticket)).expect("its turn came");
                }
                Some(turn)
            }
            Err(other) => panic!("{tokens} tokens: neither placed nor held: {other:?}"),
        };
        told.push((tokens, waited));
        assert_eq!(
            load_limits_of(engine),
            [(0.0, 1000.0, 2)],
            "idle again behind {tokens} tokens"
        );
    }
    assert_eq!(
        told,
        [(250, None), (251, None), (1000, None), (1001, None)],
        "an idle pool takes each request with no wait"
    );
}

/// The catalog of a host of these cases that states the count of hosts
/// that decide alone.
fn stating_hosts() -> StageRegistry {
    StageRegistry::builtin()
        .stating_priorities()
        .holding_requests()
        .stating_hosts()
}

/// `document` under the generation `number`, with the load limit of
/// [`queued_and_sent`] under `enforce`, whose admission leaves `share`
/// out and so reads `auto`, as a host that states the count of hosts
/// applies it.
fn following(mut document: PolicySpec, number: u64) -> AppliedSpec {
    document.view.max_report_age_ms = Some(15_000);
    let mut document = admitting(document, number, queued_and_sent());
    for admission in document.admissions.values_mut() {
        assert!(admission.share_is_auto(), "a share left out");
        let scheduler = admission.scheduler.as_mut().expect("a scheduler");
        scheduler.mode = AdmissionMode::Enforce;
    }
    let applied = AppliedSpec::validate_in(&document, &stating_hosts(), &[]);
    applied.expect("the document validates")
}

/// The engine of [`following`] over the stock rotation, for the life of
/// the process.
pub(super) fn auto() -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(following(stock("round_robin"), 1))))
}

/// `hosts` as a host states it.
pub(super) fn count(hosts: u32) -> NonZeroU32 {
    NonZeroU32::new(hosts).expect("a count above zero")
}

/// The row of the count of hosts on `engine`'s page.
fn hosts_row(engine: &InProcess) -> String {
    let mut page = String::new();
    engine.render_series(&mut page);
    let row = page.lines().find(|row| row.starts_with("smg_policy_hosts"));
    row.expect("the row of the count").to_owned()
}

/// Under `share: auto` the part is zero until the host states a count:
/// each worker takes one request of the host and no second, ahead of the
/// upkeep's pass and behind it. The count is one store, and the upkeep's pass
/// states the amounts anew, as the first pass does: at four hosts a
/// quarter of each worker's 12 pass, three on each. A count that moves
/// turns the part at the next pass, up and down, and nothing placed is
/// taken back: twelve stand at two hosts, none more at eight, and the
/// whole room at one.
#[test]
fn a_count_of_hosts_turns_the_part_of_a_load_limit_at_the_upkeeps_pass() {
    let waiting = auto();
    let (_list, members) = staffed(waiting);
    assert_eq!(hosts_row(waiting), "smg_policy_hosts 0");
    let first = passing(waiting, &members);
    assert_eq!(first.len(), 2, "a part of zero: one a worker");
    swept(waiting);
    assert_eq!(passing(waiting, &members).len(), 0, "no count, no second");
    drop(first);

    let engine = auto();
    let (_list, members) = staffed(engine);
    engine.set_hosts(count(4));
    assert_eq!(hosts_row(engine), "smg_policy_hosts 4");
    swept(engine);
    let mut flying = passing(engine, &members);
    assert_eq!(flying.len(), 6, "a quarter of each worker's 12");
    // The same count again turns nothing.
    engine.set_hosts(count(4));
    swept(engine);
    assert_eq!(passing(engine, &members).len(), 0);
    for (hosts, more, stand) in [(2, 6, 12), (8, 0, 12), (1, 12, 24), (3, 0, 24)] {
        engine.set_hosts(count(hosts));
        assert_eq!(
            passing_to(engine, &members, 0).len(),
            0,
            "ahead of the pass"
        );
        swept(engine);
        flying.extend(passing_to(engine, &members, more));
        assert_eq!(flying.len(), stand, "{more} more at {hosts} hosts");
        assert_eq!(load_limits_of(engine), [(stand as f64, 24.0, 2)]);
        assert_eq!(hosts_row(engine), format!("smg_policy_hosts {hosts}"));
    }
    drop(flying);
}

/// The page tells the wait for a first count: from the first pass with none to the one that takes it.
#[test]
fn the_wait_for_a_first_count_of_hosts_is_told_and_kept() {
    let waited = |engine: &InProcess| {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let micros = admitted.expect("an admission is on").waited_micros();
        let mut page = String::new();
        engine.render_series(&mut page);
        let row = format!("smg_policy_hosts_wait_seconds {}", micros as f64 / 1e6);
        assert!(page.lines().any(|line| line == row), "{row}: {page}");
        micros
    };
    let (numbered, _list, _members) = run(0.5);
    swept(numbered);
    assert_eq!(waited(numbered), 0, "a share of its own waits for no count");

    let engine = auto();
    let (_list, members) = staffed(engine);
    assert_eq!(waited(engine), 0, "ahead of any pass");
    let first = passing(engine, &members);
    assert_eq!(first.len(), 2, "a part of zero: one a worker");
    let start = Instant::now();
    let pass = |seconds: u64| {
        engine.sweep(start + Duration::from_secs(seconds));
        waited(engine)
    };
    assert_eq!(pass(0), 0, "the wait runs from the first pass");
    assert_eq!(pass(2), 2_000_000);
    assert_eq!(pass(7), 7_000_000, "it grows with each pass");
    assert_eq!(passing(engine, &members).len(), 0, "no count, no second");

    engine.set_hosts(count(1));
    assert_eq!(waited(engine), 7_000_000, "a count turns no pass");
    assert_eq!(pass(9), 9_000_000, "the pass that takes the count");
    assert_eq!(pass(12), 9_000_000, "kept once a count is in force");
    drop(first);
}

/// A turn of the count states the amounts anew in place: each load limit
/// keeps its last report, and the request right behind the turn is judged
/// on it, not held for the next one. Each worker's report says that three
/// requests wait: six of 24. At two hosts the part is a half of the nine
/// that a worker's report leaves: each worker takes requests while it
/// stands under that, five on each.
#[test]
fn a_load_limit_keeps_its_last_report_across_a_turn_of_the_count() {
    let engine = auto();
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    asked(engine, &members);
    reported(engine, &list, 3);
    assert_eq!(load_limits_of(engine), [(6.0, 24.0, 2)]);
    engine.set_hosts(count(2));
    swept(engine);
    assert_eq!(
        load_limits_of(engine),
        [(6.0, 24.0, 2)],
        "the report stands behind the turn"
    );
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 10, "under a half of each worker's 9 left");
    drop(flying);
}

/// The count is the engine's, and no document's: a document put in force
/// behind the host's word stands at the count from its first request on,
/// with no pass of the upkeep between.
#[test]
fn a_document_put_in_force_stands_at_the_count_stated_before_it() {
    let engine = auto();
    engine.set_hosts(count(4));
    let next = following(stock("round_robin"), 2);
    engine.apply(next).expect("a later generation");
    let (_list, members) = staffed(engine);
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 6, "a quarter of each worker's 12");
    drop(flying);
}

/// The engine says whether it reads `auto` as a share of 0 for want of a
/// count: under a document whose live admission has a share of `auto`,
/// until the upkeep's pass behind the host's first count. The call alone ends
/// no wait: the amounts stand at no count until that pass, and a host
/// that turned ready at the call would send its requests into the wait.
/// A document with no such admission never waits, whatever was or was
/// not stated: a number, no admission at all, and an `auto` that no
/// binding names.
#[test]
fn an_engine_awaits_a_count_under_auto_alone() {
    let engine = auto();
    assert!(engine.awaits_hosts());
    engine.set_hosts(count(1));
    assert!(engine.awaits_hosts(), "the amounts stand at no count yet");
    swept(engine);
    assert!(!engine.awaits_hosts(), "from the pass behind the count on");
    engine.set_hosts(count(5));
    assert!(!engine.awaits_hosts());
    swept(engine);
    assert!(!engine.awaits_hosts());

    let aged = || {
        let mut document = stock("round_robin");
        document.view.max_report_age_ms = Some(15_000);
        document
    };
    let mut unnamed = admitting(aged(), 1, queued_and_sent());
    unnamed.bindings[0].admission = None;
    let plain = stock("round_robin");
    let numbered = at_a_share(aged(), 0.5, queued_and_sent());
    for document in [&unnamed, &plain, &numbered] {
        let applied = AppliedSpec::validate_in(document, &stating_hosts(), &[]);
        let engine = InProcess::new(applied.expect("the document validates"));
        assert!(!engine.awaits_hosts(), "no count stated");
        engine.set_hosts(count(3));
        assert!(!engine.awaits_hosts(), "a count stated");
    }

    // A document whose live admission has the share, put in force on an
    // engine that was told no count, waits; one with no admission behind
    // it does not.
    let engine = InProcess::new(applied_plain(1));
    assert!(!engine.awaits_hosts());
    engine
        .apply(following(stock("round_robin"), 2))
        .expect("a later generation");
    assert!(engine.awaits_hosts());
    engine.apply(applied_plain(3)).expect("a later generation");
    assert!(!engine.awaits_hosts());

    // On an engine that was told a count, a document of that share stands
    // at it from its start: no pass of the upkeep between.
    engine.set_hosts(count(2));
    engine
        .apply(following(stock("round_robin"), 4))
        .expect("a later generation");
    assert!(!engine.awaits_hosts(), "it stands at the count");
}

/// Under `count-only` a hold whose `share` is `auto` holds nobody while
/// no count is in force, as ever: each request is placed. Its count reads
/// what `enforce` would do there: a part of nothing passes one request a
/// worker, and each one behind them counts as `would-hold`. Behind the
/// upkeep at one host the whole room is the host's, and the next request
/// passes.
#[test]
fn a_count_only_hold_under_auto_counts_what_it_would_hold_until_a_count() {
    let mut document = stock("round_robin");
    document.view.max_report_age_ms = Some(15_000);
    let document = admitting(document, 1, queued_and_sent());
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .stating_hosts();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let (_list, members) = staffed(engine);
    assert!(engine.awaits_hosts());
    let mut flying: Vec<_> = (0..4).map(|_| sent(engine, &members, -100)).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (2, 2),
        "a part of nothing passes one a worker, and each was placed"
    );
    engine.set_hosts(count(1));
    swept(engine);
    flying.push(sent(engine, &members, -100));
    assert_eq!(
        counted(engine, Some(-100)),
        (3, 2),
        "the whole room at one host"
    );
    drop(flying);
}

/// A host that states no count of hosts is one host alone. An admission
/// whose `share` is `auto` takes the whole there, the word written or the
/// key left out, and awaits no count: the whole room of 24 passes. A
/// count stated to such an engine turns nothing, since its catalog does
/// not say that it states one. The engine says that it stands alone in
/// one line at the document's start, and in no warning. A host that
/// states its count says no such line, and neither does a document whose
/// admission writes a number.
#[test]
fn a_host_that_states_no_count_is_one_host_alone() {
    let aged = || {
        let mut document = stock("round_robin");
        document.view.max_report_age_ms = Some(15_000);
        document
    };
    let enforced = |mut document: PolicySpec| {
        for admission in document.admissions.values_mut() {
            let scheduler = admission.scheduler.as_mut().expect("a scheduler");
            scheduler.mode = AdmissionMode::Enforce;
        }
        document
    };
    let alone = || {
        StageRegistry::builtin()
            .stating_priorities()
            .holding_requests()
    };
    let left_out = enforced(admitting(aged(), 1, queued_and_sent()));
    let mut written = left_out.clone();
    for admission in written.admissions.values_mut() {
        assert!(admission.share_is_auto(), "a share left out");
        admission.share = 0.0;
    }
    assert_eq!(written, left_out, "the word is what a share left out reads");
    let applied = AppliedSpec::validate_in(&left_out, &alone(), &[]);
    let applied = applied.expect("the document validates");
    let said = logged(|| InProcess::warn_of_start(&applied));
    let ours: Vec<&str> = said
        .lines()
        .filter(|row| row.contains("one host alone"))
        .collect();
    assert_eq!(ours.len(), 1, "one line a start: {said}");
    assert!(ours[0].contains(" INFO "), "and no warning: {said}");

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    assert!(!engine.awaits_hosts(), "a host alone awaits no count");
    let (_list, members) = staffed(engine);
    engine.set_hosts(count(4));
    swept(engine);
    assert!(!engine.awaits_hosts());
    let flying = passing_to(engine, &members, 24);
    assert_eq!(flying.len(), 24, "the whole room, whatever count is stated");
    drop(flying);

    let counted = AppliedSpec::validate_in(&left_out, &stating_hosts(), &[]);
    let numbered = at_a_share(aged(), 0.5, queued_and_sent());
    let numbered = AppliedSpec::validate_in(&numbered, &alone(), &[]);
    for quiet in [counted, numbered] {
        let quiet = quiet.expect("the document validates");
        let said = logged(|| InProcess::warn_of_start(&quiet));
        assert!(!said.contains("one host alone"), "{said}");
    }
}

/// The stock rotation under the generation `number`, with no admission.
fn applied_plain(number: u64) -> AppliedSpec {
    let mut document = stock("round_robin");
    document.generation = number;
    let applied = AppliedSpec::validate_in(&document, &stating_hosts(), &[]);
    applied.expect("the document validates")
}

/// A request that arrives ahead of the host's first count, behind the one
/// that each worker takes of this host, takes a ticket under `share: auto`:
/// no worker has room for a second. The count is one
/// store, and turns nothing by itself. The upkeep that takes it restates
/// each worker, and its tickets' pass wakes the orders: the ticket's turn
/// comes behind that upkeep, with no report and no other request between.
#[tokio::test]
async fn a_ticket_filed_ahead_of_the_first_count_takes_its_turn_at_the_upkeeps_pass() {
    let engine = auto();
    let (_list, members) = staffed(engine);
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let sent = || {
        let mut placement = place(None).expect("a worker's first of this host");
        placement.sent(Side::Single);
        placement
    };
    let first = [sent(), sent()];
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("a part of zero: {waits:?}");
    };
    engine.set_hosts(count(1));
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, 1),
        "the count turns nothing ahead of the pass"
    );
    engine.sweep(Instant::now());
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "the whole room at one host"
    );
    drop(place(Some(ticket)).expect("its turn came"));
    drop(first);
}
