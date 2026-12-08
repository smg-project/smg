//! The cases of a host's `share` of a load limit's room between two load
//! reports: what the host sent since the reports stays on its side of the
//! share across the upkeep's passes, until a report states it or its
//! request ends.

use std::{sync::Arc, time::Instant};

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

/// One load limit over the plan's one pool: the requests each worker's
/// report says wait on it and this host's sends since, twelve a worker.
fn queued_and_sent() -> Value {
    json!([{ "used": { "load.queued": 1, "sent.requests": 1 }, "capacity_per_worker": 12 }])
}

/// The list of two workers of the cases over one pool, and the list as
/// its host publishes it. The list was asked of `engine`, and a report of
/// each worker was read that states nothing: 0 of 24.
fn staffed(engine: &'static InProcess) -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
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
    let asks = request(-100, 0, WorkerLists::Single(members.lent()));
    std::iter::from_fn(|| held(engine, &asks, &[Side::Single])).collect()
}

/// A quarter of a room of 24 is six requests: those six pass and one
/// request more, and the eighth is held. The upkeep's pass restates the
/// seven sends into their workers' parts, where they are this host's own
/// still: no held request passes behind that pass, nor behind the next
/// two.
#[test]
fn a_hosts_share_is_not_handed_out_again_at_the_upkeeps_pass() {
    let (engine, _list, members) = run(0.25);
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 7, "a quarter of 24, and one more");
    for pass in 0..3 {
        swept(engine);
        assert_eq!(load_limits_of(engine), [(7.0, 24.0, 2)], "at pass {pass}");
        let more = passing(engine, &members);
        assert_eq!(more.len(), 0, "behind pass {pass}: the share is used up");
    }
    drop(flying);
}

/// The band that is not held uses the share up. Its sends are this
/// host's too: with the share's six of them out, one held request passes,
/// the one part more, and no second, though the load limit stands far
/// under its ceiling. Behind the upkeep's pass none passes.
#[test]
fn the_sends_of_a_band_not_held_use_the_share_up() {
    let (engine, _list, members) = run(0.25);
    let flying: Vec<_> = (0..6).map(|_| sent(engine, &members, 0)).collect();
    let ahead = passing(engine, &members);
    assert_eq!(ahead.len(), 1, "the share's six are out: one part more");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(7.0, 24.0, 2)], "7 of 24");
    let behind = passing(engine, &members);
    assert_eq!(behind.len(), 0, "the upkeep's pass hands out nothing");
    drop((flying, ahead));
}

/// With a ticket waiting, the upkeep's wake hands out no turn past the
/// share: the ticket waits across the passes. A report that states the
/// sends opens the share of the room that is left, and the ticket's turn
/// comes behind it.
#[tokio::test]
async fn the_upkeeps_wake_hands_no_turn_out_past_the_share() {
    let (engine, list, members) = run(0.25);
    let flying = passing(engine, &members);
    assert_eq!(flying.len(), 7, "a quarter of 24, and one more");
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
    // Each worker's report states four requests, the seven that were sent
    // among them. Their ends take nothing behind it.
    reported(engine, &list, 4);
    drop(flying);
    assert_eq!(engine.turn(ticket).await, Turn::Now, "a quarter of 16");
    drop(place(Some(ticket)).expect("its turn came"));
}

/// A report gives the share back, and the upkeep's pass behind it hands
/// out no more. The reports state eight requests, the host's seven sends
/// among them, so the host's side falls to nothing: a quarter of the room
/// that is left is four requests, and one more passes beside them. The
/// pass restates those five as the host's own.
#[test]
fn a_report_that_states_the_sends_gives_the_share_back_once() {
    let (engine, list, members) = run(0.25);
    let first = passing(engine, &members);
    assert_eq!(first.len(), 7, "a quarter of 24, and one more");
    reported(engine, &list, 4);
    assert_eq!(
        load_limits_of(engine),
        [(8.0, 24.0, 2)],
        "the reports hold eight"
    );
    let second = passing(engine, &members);
    assert_eq!(second.len(), 5, "a quarter of 16 and one more, no sixth");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(13.0, 24.0, 2)]);
    let third = passing(engine, &members);
    assert_eq!(third.len(), 0, "the five are this host's own");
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
    let more = passing(engine, &members);
    assert_eq!(more.len(), 18, "the room that is left, whole");
    drop((flying, more));
}

/// A send that ended leaves the host's side at its worker's next restate,
/// and the share opens by it. Four of the seven sends end: three are out.
/// Behind the upkeep's pass three more pass inside the share, and one
/// beside them.
#[test]
fn an_ended_send_gives_its_share_back_at_the_next_pass() {
    let (engine, _list, members) = run(0.25);
    let mut flying = passing(engine, &members);
    assert_eq!(flying.len(), 7, "a quarter of 24, and one more");
    flying.truncate(3);
    let ahead = passing(engine, &members);
    assert_eq!(ahead.len(), 0, "an end moves no load limit by itself");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(3.0, 24.0, 2)], "three are out");
    // A quarter of 21, less three quarters of the three that are out, is
    // three: three requests stand inside it, and one more passes.
    let more = passing(engine, &members);
    assert_eq!(more.len(), 4, "three inside the share, one more, no fifth");
    drop((flying, more));
}

/// A pair keeps to its share of each side's load limit, by that side's
/// own sends. Half of the prefills' room of 8 is four pairs: those four
/// pass and one pair more, and they use that share up while half of the
/// decodes' 16 stands open. Behind the upkeep's pass no pair passes. The
/// prefills of two pairs end: two more pairs pass, by the prefills' load
/// limit alone.
#[test]
fn a_pair_keeps_to_its_share_of_each_sides_load_limit() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 8 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 16 },
    ]);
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
    assert_eq!(flying.len(), 5, "half of the prefills' 8, and one more");
    swept(engine);
    assert_eq!(load_limits_of(engine), [(5.0, 8.0, 1), (5.0, 16.0, 1)]);
    assert_eq!(passing().len(), 0, "the five are this host's own");
    let ended = Outcome::reported(200, TransportClass::Ok);
    for pair in &mut flying[..2] {
        pair.ended(Side::Prefill, ended);
    }
    swept(engine);
    assert_eq!(load_limits_of(engine), [(3.0, 8.0, 1), (5.0, 16.0, 1)]);
    // The prefills: half of 5, less half of the three that are out, is
    // one pair, and one more passes beside it. The decodes: half of 11,
    // less half of the five that are out, is three.
    let more = passing();
    assert_eq!(more.len(), 2, "by the prefills' load limit");
    drop((flying, more));
}

/// Under `count-only` at a `share` under 1 the count reads what `enforce`
/// would hold, by the same rule. Seven requests pass a quarter of a room
/// of 24, its six and one more, and the next two are counted
/// `would-hold`: one ahead of the upkeep's pass and one behind it, where
/// the seven sends stand in their workers' parts as this host's own.
#[test]
fn a_count_only_admission_counts_by_the_share_across_the_upkeeps_pass() {
    let mut document = stock("round_robin");
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&at_a_share(document, 0.25, queued_and_sent()));
    let (_list, members) = staffed(engine);
    let mut flying: Vec<_> = (0..8).map(|_| sent(engine, &members, -100)).collect();
    assert_eq!(
        counted(engine, Some(-100)),
        (7, 1),
        "a quarter of 24, and one more"
    );
    // The eighth was placed all the same: its request ends here, so seven
    // sends are out at the pass.
    drop(flying.pop());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(7.0, 24.0, 2)]);
    flying.push(sent(engine, &members, -100));
    assert_eq!(
        counted(engine, Some(-100)),
        (7, 2),
        "the seven are this host's own behind the pass"
    );
    drop(flying);
}

/// The share's rule keeps a load limit's own term on the host's side
/// too: the tokens of this host's sends that are left to prefill. No
/// worker holds a block of these prompts, so a send counts its 300
/// tokens whole. A quarter of a room of 2,400 is two such prompts: those
/// two pass and one more, and the next two are counted `would-hold`, one
/// ahead of the upkeep's pass and one behind it.
#[test]
fn the_tokens_left_to_prefill_stay_on_the_hosts_side_across_the_upkeeps_pass() {
    let load_limits =
        json!([{ "used": { "sent.uncached_tokens": 1 }, "capacity_per_worker": 1200 }]);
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
        (3, 1),
        "a quarter of 2,400, and one more"
    );
    // The fourth was placed all the same: its request ends here, so three
    // prompts are out at the pass.
    drop(flying.pop());
    swept(engine);
    assert_eq!(load_limits_of(engine), [(900.0, 2400.0, 2)]);
    flying.push(sent());
    assert_eq!(
        counted(engine, Some(-100)),
        (3, 2),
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
    let load_limits = json!([{ "used": { "sent.tokens": 1 }, "capacity_per_worker": 500 }]);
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
