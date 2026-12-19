//! Live admission bookings survive spec reloads and settle across generations.

use std::{
    cell::Cell,
    future::Future,
    pin::pin,
    rc::Rc,
    task::{Context, Poll, Waker},
};

use super::*;
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            at_the_in_flight_read,
            booked::tests::{records, tables},
            Part,
        },
        records::{worker_id, DecisionClock},
    },
    tracking::{DecisionGuard, Placement},
};

fn single_requests(limit: u32) -> Value {
    json!({ "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }] })
}

fn pair_requests(prefill: u32, decode: u32) -> Value {
    json!({
        "prefill": [{ "limit": prefill, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": decode, "metrics": [{ "name": "sent.requests" }] }],
    })
}

fn pair_spec(generation: u64, prefill: u32, decode: u32) -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc = holding(presets, generation, pair_requests(prefill, decode), 8);
    doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
    doc
}

fn single_pair_sides() -> Sides {
    let prefills = side("prefill", WorkerType::Prefill, 1);
    let decodes = side("decode", WorkerType::Decode, 1);
    Sides {
        published: [prefills, decodes].map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    }
}

fn record_count(engine: &InProcess) -> usize {
    let document = engine.in_force();
    document
        .spec
        .engine()
        .admitted()
        .map_or(0, |admitted| records(admitted))
}

#[tokio::test]
async fn an_unsent_single_keeps_its_booking_across_a_reload_and_releases_once() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(1), 8));
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let gen1 = engine.spec();
    let first = place(None).expect("gen 1 has room");
    assert_eq!(held(engine), (vec![1.0], 1));

    engine
        .apply(validated(&holding(
            stock("round_robin"),
            2,
            single_requests(1),
            8,
        )))
        .expect("gen 2 applies");

    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("gen 2 must hold while gen 1 unsent booking is live");
    };
    assert_eq!(held(engine), (vec![1.0], 1));

    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
    assert_eq!(
        on_workers(gen1.engine().admitted().expect("gen 1 admission")).0,
        vec![vec![0.0]]
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let second = place(Some(ticket)).expect("woken ticket places");
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(second);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn an_unsent_single_dispatched_across_a_reload_converts_once_without_double_counting() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(2), 8));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));

    let gen1 = engine.spec();
    let mut first = place().expect("gen 1 has room");
    engine
        .apply(validated(&holding(
            stock("round_robin"),
            2,
            single_requests(2),
            8,
        )))
        .expect("gen 2 applies");

    let second = place().expect("gen 2 has room for one more");
    assert_eq!(held(engine), (vec![2.0], 2));

    first.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "dispatch converts booking once"
    );
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![2.0], 1));

    drop(first);
    drop(second);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
    assert_eq!(
        on_workers(gen1.engine().admitted().expect("gen 1 admission")).0,
        vec![vec![0.0]]
    );
}

#[tokio::test]
async fn a_pair_in_prefill_keeps_its_decode_booking_across_a_reload() {
    let engine = hosted(&pair_spec(1, 4, 1));
    let sides = single_pair_sides();
    let place = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            ticket,
            ..sides.request(true)
        })
    };

    let gen1 = engine.spec();
    let mut first = place(None).expect("gen 1 pair places");
    first.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 1));

    engine
        .apply(validated(&pair_spec(2, 4, 1)))
        .expect("gen 2 applies");

    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("gen 2 must hold while gen 1 pair's decode booking is live");
    };
    assert_eq!(held(engine), (vec![1.0, 1.0], 1));

    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    // Prefill ending without decode releases the cross-gen decode booking and wakes waiters.
    drop(first);
    assert_eq!(held(engine).0[1], 0.0);
    assert_eq!(held(engine).1, 0);
    assert_eq!(record_count(engine), 0);
    assert_eq!(
        on_workers(gen1.engine().admitted().expect("gen 1 admission")).0[1],
        vec![0.0]
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let mut second = place(Some(ticket)).expect("woken pair places");
    second.sent(Side::Prefill);
    engine
        .apply(validated(&pair_spec(3, 4, 2)))
        .expect("gen 3 applies");
    let third = place(None).expect("gen 3 decode limit 2 admits one more");
    assert_eq!(held(engine).0[1], 2.0);
    assert_eq!(held(engine).1, 2);

    second.sent(Side::Decode);
    assert_eq!(
        held(engine).0[1],
        2.0,
        "cross-gen decode dispatch converts without double-counting"
    );
    assert_eq!(held(engine).1, 1);

    drop(second);
    drop(third);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_pair_decode_again_across_a_reload_settles_and_restores_its_booking() {
    let engine = hosted(&pair_spec(1, 4, 2));
    let sides = Sides::two();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let asked = || PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&asked()).expect("gen 1 pair places");
    first.sent(Side::Prefill);

    engine
        .apply(validated(&pair_spec(2, 4, 2)))
        .expect("gen 2 applies");

    let mut second = engine.place(&asked()).expect("gen 2 staffs and places");
    second.sent(Side::Prefill);
    assert_eq!(held(engine).0[1], 2.0);
    assert_eq!(held(engine).1, 2);

    // Failed decode_again restores the cross-gen decode booking on gen 2's worker;
    // sweep drains the rolled-back decode_issued send tally (as in decode_call.rs).
    refuses.set(true);
    assert_eq!(first.decode_again(&asked()), Err(Unplaced::NoWorkers));
    refuses.set(false);
    assert_eq!(held(engine).1, 2);
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0[1], 2.0);
    assert_eq!(held(engine).1, 2);

    // Successful decode_again ends the booking as decode_issued counts the send.
    assert_eq!(first.decode_again(&asked()), Ok(()));
    assert_eq!(held(engine).0[1], 2.0);
    assert_eq!(held(engine).1, 1);
    first.sent(Side::Decode);

    drop(first);
    drop(second);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn same_seed_across_generations_does_not_collide_and_plain_reload_clears_bookings() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(2), 8));
    let members = PublishedList::new(pool(1));
    let decide_seeded = |seed: u64| {
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.seed = seed;
        let outcome = decided(engine, &asks);
        DecisionGuard::holding(engine, GatewayId::LOCAL, outcome, false, Instant::now())
    };

    let g1 = decide_seeded(42);
    assert_eq!(held(engine), (vec![1.0], 1));

    engine
        .apply(validated(&holding(
            stock("round_robin"),
            2,
            single_requests(2),
            8,
        )))
        .expect("gen 2 applies");

    let g2 = decide_seeded(42);
    assert_eq!(held(engine), (vec![2.0], 2));

    drop(g1);
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(g2);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);

    // Reloading to a plain spec with no admission still clears cross-gen bookings on release and dispatch.
    let unsent = decide_seeded(99);
    let mut sent = decide_seeded(100);
    let mut plain = stock("round_robin");
    plain.generation = 3;
    engine
        .apply(validated(&plain))
        .expect("gen 3 plain applies");
    drop(unsent);
    sent.dispatched(Instant::now());
    drop(sent);

    engine
        .apply(validated(&holding(
            stock("round_robin"),
            4,
            single_requests(1),
            8,
        )))
        .expect("gen 4 applies");
    let fresh = engine
        .place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
        .expect("no zombie booking leaked through plain spec");
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(fresh);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn sized_and_in_flight_ahead_bookings_rebind_across_a_reload_without_leaks() {
    // Part 1: unsized sent.tokens booking rebinds onto sized sent.uncached_tokens at whole prompt.
    let tokens_spec = |generation: u64, metric: &str| {
        let ll = json!({ "single": [{ "limit": 200, "metrics": [{ "name": metric }] }] });
        holding(stock("round_robin"), generation, ll, 8)
    };
    let engine = hosted(&tokens_spec(1, "sent.tokens"));
    let members = PublishedList::new(pool(1));
    let tokens = vec![1_u32; 200];
    let place = |ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        })
    };

    let first = place(None).expect("gen 1 places");
    engine
        .apply(validated(&tokens_spec(2, "sent.uncached_tokens")))
        .expect("gen 2 sized applies");
    let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
        panic!("gen 2 sized limit must account for rebound gen 1 booking");
    };
    assert_eq!(held(engine), (vec![200.0], 1));

    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop(place(Some(ticket)).expect("woken ticket places"));
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);

    // Part 2: sent.in_flight booking with live ahead() guard rebinds cleanly across reload.
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let in_flight_spec = |generation: u64| {
        let ll = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.in_flight" }] }] });
        let doc = holding(stock("round_robin"), generation, ll, 8);
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
    };
    let engine_if: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1))));
    let list_if = pool(1);
    let members_if = PublishedList::new(Arc::clone(&list_if));
    let place_if = |ticket: Option<Ticket>| {
        engine_if
            .place(&request(
                -100,
                0,
                ticket,
                WorkerLists::Single(members_if.lent()),
            ))
            .map(Placement::kept)
    };

    let p1 = place_if(None).expect("gen 1 places");
    let g_ahead = p1.guard_ahead(None);
    assert_eq!(list_if[0].load(), 1);

    engine_if.apply(in_flight_spec(2)).expect("gen 2 applies");
    let Err(Unplaced::Held(t2)) = place_if(None).map(|_| ()) else {
        panic!("gen 2 must hold at 1/1 while gen 1 ahead guard is live");
    };
    let mut turn2 = pin!(engine_if.turn(t2));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn2.as_mut().poll(&mut cx).is_pending());

    // Dropping the ahead guard while p1 is still unsent must restore the unsent unit onto gen 2.
    drop(g_ahead);
    assert_eq!(list_if[0].load(), 0);
    assert!(
        turn2.as_mut().poll(&mut cx).is_pending(),
        "restored unsent unit on gen 2 must keep waiter held"
    );
    assert!(
        matches!(place_if(None).map(|_| ()), Err(Unplaced::Held(_))),
        "gen 2 must still see 1/1 after ahead guard drops before send"
    );

    // Dropping p1 releases the restored unit once (not negative) and wakes t2.
    drop(p1);
    assert_eq!(turn2.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert_eq!(held(engine_if), (vec![0.0], 0));
    assert_eq!(record_count(engine_if), 0);
    let p2 = place_if(Some(t2)).expect("woken ticket places");
    drop(p2);
    assert_eq!(held(engine_if), (vec![0.0], 0));
    assert_eq!(record_count(engine_if), 0);
}

fn single_gen(generation: u64) -> AppliedSpec {
    validated(&holding(
        stock("round_robin"),
        generation,
        single_requests(1),
        8,
    ))
}

/// A request of generation 1 that was paused ahead of its list's first ask staffs its pool late.
#[test]
fn an_earlier_documents_first_ask_takes_no_booking_from_the_document_in_force() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(1), 8));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let gen1 = engine.spec();
    engine.apply(single_gen(2)).expect("gen 2 applies");
    let first = place().expect("gen 2 has room");
    assert_eq!(held(engine), (vec![1.0], 1));

    let admitted = gen1.engine().admitted().expect("gen 1 admission");
    let limits = admitted.load_limits(0, MODEL).expect("gen 1 limits");
    let ids = [worker_id(&*list[0])];
    let clock = DecisionClock::new();
    let _ = admitted.staffed(
        &limits,
        0,
        (&list, &ids, None),
        None,
        &clock,
        Instant::now(),
    );

    assert_eq!(
        held(engine),
        (vec![1.0], 1),
        "gen 2 still counts its own booking"
    );
    assert!(
        matches!(place().map(|_| ()), Err(Unplaced::Held(_))),
        "gen 2 still holds at its limit"
    );
    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

/// A request of generation 1 that was inside its pick across the reload books its part late.
#[test]
fn a_part_booked_late_under_an_earlier_document_counts_under_the_one_in_force() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(1), 8));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    drop(place().expect("gen 1 staffs its pool"));
    let gen1 = engine.spec();
    engine.apply(single_gen(2)).expect("gen 2 applies");
    drop(place().expect("gen 2 staffs its pool"));
    assert_eq!(held(engine), (vec![0.0], 0));

    let admitted = gen1.engine().admitted().expect("gen 1 admission");
    let limits = admitted.load_limits(0, MODEL).expect("gen 1 limits");
    let picked = Target {
        id: worker_id(&*list[0]),
        ..Target::default()
    };
    assert!(admitted.record(Key::Seed(7), &limits, Part::default(), FIRST, &picked));

    assert_eq!(
        held(engine),
        (vec![1.0], 1),
        "gen 2 counts the late booking"
    );
    assert!(
        matches!(place().map(|_| ()), Err(Unplaced::Held(_))),
        "gen 2 holds behind the late booking"
    );
    admitted.unbook(Key::Seed(7), FIRST);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

/// A thread read generation 1's document ahead of the reload and tells its lease's release behind it.
#[tokio::test]
async fn a_release_told_under_a_replaced_document_wakes_the_ticket_of_the_one_in_force() {
    let engine = hosted(&holding(stock("round_robin"), 1, single_requests(1), 8));
    let members = PublishedList::new(pool(1));
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let replaced = engine.in_force();
    engine.apply(single_gen(2)).expect("gen 2 applies");

    let lists = WorkerLists::Single(members.lent());
    let Err(Unplaced::Held(ticket)) = engine.place(&request(-100, 0, None, lists)).map(|_| ())
    else {
        panic!("gen 2 holds while gen 1's booking stands");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let lent = HeldDecision {
        decision: &outcome.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: lease.session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    let released = Said::Released(None, ReleaseReason::Abandoned);
    engine.told_in_line(&replaced, &lent, released);

    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert_eq!(record_count(engine), 0);
}

/// Counts this thread's reads of a worker's live load while `counting` says so.
fn count_live_reads(reads: Rc<Cell<u32>>, counting: Rc<Cell<bool>>) {
    at_the_in_flight_read(move || {
        if counting.get() {
            reads.set(reads.get() + 1);
            count_live_reads(reads, counting);
        }
    });
}

#[test]
fn a_lists_first_ask_behind_a_reload_reads_live_load_no_more_for_more_bookings() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64| {
        let limits =
            json!({ "single": [{ "limit": 64, "metrics": [{ "name": "sent.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, limits, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let reads_at_the_first_ask = |standing: usize| {
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1))));
        let members = PublishedList::new(pool(1));
        let place = || {
            let lists = WorkerLists::Single(members.lent());
            engine
                .place(&request(-100, 0, None, lists))
                .expect("room under 64")
        };
        let booked: Vec<_> = (0..standing).map(|_| place()).collect();
        engine.apply(spec(2)).expect("gen 2 applies");

        let (reads, counting) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(true)));
        count_live_reads(Rc::clone(&reads), Rc::clone(&counting));
        let asked = place();
        counting.set(false);
        assert_eq!(held(engine), (vec![(standing + 1) as f64], standing + 1));
        drop((asked, booked));
        assert_eq!(held(engine), (vec![0.0], 0));
        reads.get()
    };
    assert_eq!(
        reads_at_the_first_ask(8),
        reads_at_the_first_ask(1),
        "the first ask reads its worker's live load as often with eight bookings standing as with one"
    );
}

#[test]
fn a_guard_made_before_a_reload_turns_sent_in_flight_on_counts_its_request_once() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64, metric: &str| {
        let limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": metric }] }] });
        let document = holding(stock("round_robin"), generation, limits, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1, "sent.requests"))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let lists = WorkerLists::Single(members.lent());
        engine
            .place(&request(-100, 0, None, lists))
            .map(Placement::kept)
    };
    let first = place().expect("gen 1 places");
    let guard = first.guard_ahead(None);
    assert_eq!(list[0].load(), 1);

    engine
        .apply(spec(2, "sent.in_flight"))
        .expect("gen 2 applies");
    let second = place().expect("one request in flight leaves room under a limit of two");
    assert_eq!(held(engine).0, vec![2.0]);

    drop(guard);
    drop((first, second));
    assert_eq!(list[0].load(), 0);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_guard_made_behind_a_reload_takes_the_unit_of_its_earlier_documents_booking() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64| {
        let limits =
            json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.in_flight" }] }] });
        let document = holding(stock("round_robin"), generation, limits, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let lists = WorkerLists::Single(members.lent());
        let placed = engine.place(&request(-100, 0, None, lists));
        placed.map(Placement::kept).expect("room under four")
    };
    let first = place();
    engine.apply(spec(2)).expect("gen 2 applies");
    let second = place();
    assert_eq!(held(engine).0, vec![2.0], "two unsent requests, unguarded");

    let guard = first.guard_ahead(None);
    assert_eq!(list[0].load(), 1);
    assert_eq!(
        held(engine).0,
        vec![2.0],
        "the guard carries its request's unit"
    );
    drop(guard);
    assert_eq!(
        held(engine).0,
        vec![2.0],
        "unsent still, and unguarded again"
    );
    drop(first);
    assert_eq!(held(engine).0, vec![1.0]);
    drop(second);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn the_engine_lets_go_of_the_bookings_of_a_document_that_is_gone() {
    let spec = |generation: u64| holding(stock("round_robin"), generation, single_requests(8), 8);
    let engine = hosted(&spec(1));
    let members = PublishedList::new(pool(1));
    let place = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let standing = place().expect("gen 1 places");
    for generation in 2..8 {
        engine.apply(validated(&spec(generation))).expect("applies");
        drop(place().expect("room under eight"));
    }
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("an admission");
    assert!(
        tables(admitted) <= 4,
        "gen 1's, which books, and the newest: {} of seven",
        tables(admitted)
    );
    assert_eq!(held(engine), (vec![1.0], 1), "gen 1's booking stands");
    drop(standing);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}
