//! Shared booking slots, single-owner take-over, in-place dispatch conversion, and wakes across
//! spec reloads.

use std::{
    cell::Cell,
    future::Future,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc, Mutex,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use smg_worker::{identity::basic::WorkerLoadGuard, test_support::without_runtime_state};

use super::*;
use crate::{
    engine::{
        decision::Target,
        framework::admission::{
            at_the_after_credit_write, at_the_before_credit, at_the_credit, at_the_in_flight_read,
            at_the_put_out_look, at_the_sent_add, at_the_sent_tally, at_the_tally_add,
            booked::{self, tests::records, Key, FIRST},
            clear_set_step, on_set_step, on_worker_load, Part,
        },
        records::{worker_id, DecisionClock},
    },
    tracking::{
        rank_credit::tests::{at_the_after_counts_read, at_the_before_held_add},
        PlacedPair, Placement, Stated,
    },
};

fn single_requests(limit: u32) -> Value {
    json!({ "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }] })
}

fn single_spec(generation: u64, limit: u32) -> PolicySpec {
    holding(stock("round_robin"), generation, single_requests(limit), 8)
}

fn plain_spec(generation: u64) -> PolicySpec {
    let mut doc = stock("round_robin");
    doc.generation = generation;
    doc
}

fn pair_spec(generation: u64, prefill: u32, decode: u32) -> PolicySpec {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut doc = holding(
        presets,
        generation,
        json!({
            "prefill": [{ "limit": prefill, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": decode, "metrics": [{ "name": "sent.requests" }] }],
        }),
        8,
    );
    doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
    doc
}

fn token_spec(generation: u64, metric: &str, limit: u32) -> PolicySpec {
    let ll = json!({ "single": [{ "limit": limit, "metrics": [{ "name": metric }] }] });
    holding(stock("round_robin"), generation, ll, 8)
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
    let admitted = document.spec.engine().admitted().expect("an admission");
    records(admitted)
}

fn place_now<'a>(
    engine: &'static InProcess,
    members: &'a PublishedList,
) -> Result<Placement<'a>, Unplaced> {
    engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())))
}

#[test]
fn a_reload_counts_an_earlier_singles_unsent_booking_and_releases_or_dispatches_it() {
    let engine = hosted(&single_spec(1, 1));
    let members = PublishedList::new(pool(1));
    let first = place_now(engine, &members).expect("room under gen 1");
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 sees gen 1's unsent booking on the shared slot");
    };
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    let mut second = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(members.lent()),
        ))
        .expect("room reopened after gen 1 released");
    engine
        .apply(validated(&single_spec(3, 1)))
        .expect("applies");
    assert!(
        matches!(
            place_now(engine, &members).map(|_| ()),
            Err(Unplaced::Held(_))
        ),
        "gen 3 sees gen 2's booking"
    );
    second.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "dispatch converted without double-counting"
    );
    drop(second);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn a_reload_wakes_a_ticket_held_under_the_new_document_when_an_earlier_lease_releases() {
    let engine = hosted(&single_spec(1, 1));
    let members = PublishedList::new(pool(1));
    let first = place_now(engine, &members).expect("room under gen 1");
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 must hold while gen 1's booking stands");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());
    drop(first);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken ticket places");
    drop(placed);
}

#[tokio::test]
async fn a_release_told_under_a_replaced_document_wakes_the_ticket_of_the_one_in_force() {
    let engine = hosted(&single_spec(1, 1));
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
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies");

    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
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
    engine.told_in_line(
        &replaced,
        &lent,
        Said::Released(None, ReleaseReason::Abandoned),
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[tokio::test]
async fn a_reload_counts_an_earlier_pairs_bookings_and_settles_prefill_decode_and_decode_again() {
    let engine = hosted(&pair_spec(1, 4, 1));
    let sides = single_pair_sides();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let req = |ticket: Option<Ticket>| PlaceRequest {
        admits: Some(&admits),
        ticket,
        ..sides.request(true)
    };
    let mut pair = engine.place(&req(None)).expect("room under gen 1");
    pair.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 1));

    engine
        .apply(validated(&pair_spec(2, 4, 1)))
        .expect("gen 2 applies");
    let Err(Unplaced::Held(ticket)) = engine.place(&req(None)).map(|_| ()) else {
        panic!("gen 2 must hold while gen 1's decode booking stands");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    refuses.set(true);
    assert_eq!(pair.decode_again(&req(None)), Err(Unplaced::NoWorkers));
    refuses.set(false);
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0[1],
        1.0,
        "failed decode_again restored booking"
    );
    assert_eq!(held(engine).1, 1);

    assert_eq!(pair.decode_again(&req(None)), Ok(()));
    assert_eq!(
        held(engine).0[1],
        1.0,
        "decode call ended booking and gen 2 counted send"
    );
    drop(pair);
    engine.sweep(Instant::now());
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let second = engine.place(&req(Some(ticket))).expect("woken pair places");
    drop(second);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn same_seed_across_generations_does_not_collide_and_plain_reload_clears_bookings() {
    let engine = hosted(&single_spec(1, 1));
    let members = PublishedList::new(pool(1));
    let mut sent = place_now(engine, &members).expect("gen 1");
    engine
        .apply(validated(&plain_spec(2)))
        .expect("plain gen 2");
    sent.sent(Side::Single);
    drop(sent);
    engine.apply(validated(&single_spec(3, 1))).expect("gen 3");
    let fresh = place_now(engine, &members).expect("no zombie booking leaked through plain gen 2");
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(fresh);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_reload_to_a_sized_limit_counts_an_earlier_unsized_booking_and_converts_it() {
    let engine = hosted(&token_spec(1, "sent.tokens", 200));
    let members = PublishedList::new(pool(1));
    let tokens = vec![1_u32; 200];
    let place_200 = || {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
    };
    let mut first = place_200().expect("gen 1 unsized books 200 tokens");
    engine
        .apply(validated(&token_spec(2, "sent.uncached_tokens", 200)))
        .expect("applies sized gen 2");
    assert!(
        matches!(place_200().map(|_| ()), Err(Unplaced::Held(_))),
        "gen 2 sized limit reads gen 1's 200 prompt tokens"
    );
    assert_eq!(held(engine), (vec![200.0], 1));
    first.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![200.0], 0),
        "dispatch converted 200 tokens in place"
    );
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0));
    drop(first);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_reload_that_renames_an_admission_ends_the_old_booking_and_counts_the_send_on_the_new() {
    let engine = hosted(&single_spec(1, 2));
    let members = PublishedList::new(pool(1));
    let mut first = place_now(engine, &members).expect("gen 1 under batch");
    let mut gen2 = single_spec(2, 2);
    let batch = gen2.admissions.remove("batch").expect("batch");
    gen2.admissions.insert("other".to_owned(), batch);
    gen2.bindings[0].admission = Some("other".to_owned());
    engine
        .apply(validated(&gen2))
        .expect("applies renamed gen 2");
    drop(place_now(engine, &members).expect("gen 2 staffs other"));
    assert_eq!(
        held(engine),
        (vec![0.0], 1),
        "other has 0 load; gen 1 still holds 1 booking"
    );
    first.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "gen 1 booking ended and gen 2 other counted the send"
    );
    drop(first);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_part_booked_late_under_an_earlier_document_counts_under_the_one_in_force() {
    let engine = hosted(&single_spec(1, 1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(place_now(engine, &members).expect("gen 1 staffs its pool"));
    let gen1 = engine.spec();
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("gen 2 applies");
    drop(place_now(engine, &members).expect("gen 2 staffs its pool"));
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
    assert!(matches!(
        place_now(engine, &members).map(|_| ()),
        Err(Unplaced::Held(_))
    ));
    admitted.unbook(Key::Seed(7), FIRST);
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_dispatch_across_a_reload_closes_no_worker_under_its_limit() {
    let spec = |generation: u64| {
        let limit = json!({
            "limit": 3,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }]
        });
        holding(
            stock("round_robin"),
            generation,
            json!({ "single": [limit] }),
            8,
        )
    };
    let engine = hosted(&spec(1));
    let members = PublishedList::new(pool(1));
    let mut first = place_now(engine, &members).expect("1/3 under gen 1");
    engine.apply(validated(&spec(2))).expect("applies gen 2");
    let second = place_now(engine, &members).expect("2/3 under gen 2");
    assert_eq!(held(engine), (vec![2.0], 2));

    first.sent(Side::Single);
    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "converted in place without peaking to 3.0"
    );
    let third = place_now(engine, &members).expect("worker stayed open below limit 3");
    assert_eq!(held(engine), (vec![3.0], 2));
    drop((first, second, third));
}

#[test]
fn a_delayed_decode_issue_across_a_reload_converts_in_place_and_restores_on_retry() {
    let spec = |generation: u64| {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let limits = json!({
            "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }],
        });
        let mut doc = holding(presets, generation, limits, 8);
        doc.plans.pd_pair.decode = DecodePick::AfterPrefill;
        doc
    };
    let engine = hosted(&spec(1));
    let sides = single_pair_sides();
    let refuses = Cell::new(false);
    let admits = |_: &dyn Worker| !refuses.get();
    let req = PlaceRequest {
        admits: Some(&admits),
        ..sides.request(true)
    };

    let mut first = engine.place(&req).expect("1/3 under gen 1");
    first.sent(Side::Prefill);
    engine.apply(validated(&spec(2))).expect("applies gen 2");
    let second = engine.place(&req).expect("2/3 under gen 2");
    assert_eq!(held(engine).0[1], 2.0);

    refuses.set(true);
    assert_eq!(first.decode_again(&req), Err(Unplaced::NoWorkers));
    refuses.set(false);
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0[1],
        2.0,
        "failed cross-reload decode walk restored booking"
    );

    assert_eq!(first.decode_again(&req), Ok(()));
    assert_eq!(
        held(engine).0[1],
        2.0,
        "cross-reload delayed decode converted in place without peaking to 3.0"
    );
    let third = engine
        .place(&req)
        .expect("decode worker stayed open below limit 3");
    assert_eq!(held(engine).0[1], 3.0);
    drop((first, second, third));
    engine.sweep(Instant::now());
    assert_eq!(record_count(engine), 0);
}

#[test]
fn an_earlier_documents_late_restate_takes_no_send_from_the_document_in_force() {
    let engine = hosted(&single_spec(1, 2));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let gen1 = engine.spec();
    let mut first = place_now(engine, &members).expect("gen 1 has room");
    engine
        .apply(validated(&single_spec(2, 2)))
        .expect("gen 2 applies");
    let second = place_now(engine, &members).expect("gen 2 has room for one more");
    first.sent(Side::Single);

    let earlier = gen1.engine().admitted().expect("gen 1 admission");
    let limits = earlier.load_limits(0, MODEL).expect("gen 1 limits");
    let (ids, clock) = ([worker_id(&*list[0])], DecisionClock::new());
    let _ = earlier.staffed(
        &limits,
        0,
        (&list, &ids, None),
        None,
        &clock,
        Instant::now(),
    );

    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "the send still counts under the document in force"
    );
    assert!(matches!(
        place_now(engine, &members).map(|_| ()),
        Err(Unplaced::Held(_))
    ));
    drop((first, second));
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_worker_registered_again_behind_a_reload_takes_no_booking_of_the_one_that_retired() {
    let engine = hosted(&single_spec(1, 1));
    let retired = PublishedList::new(pool(1));
    let first = place_now(engine, &retired)
        .map(Placement::kept)
        .expect("booked on retired worker");
    drop(retired);
    engine.sweep(Instant::now());
    assert_eq!(held(engine), (vec![0.0], 1));

    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies");
    let again = PublishedList::new(pool(1));
    let second = place_now(engine, &again).expect("new worker starts with a fresh slot");
    assert_eq!(held(engine).0, vec![1.0]);
    drop(first);
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(second);
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[test]
fn a_worker_replaced_at_the_same_address_without_a_sweep_starts_with_a_fresh_slot() {
    let engine = hosted(&single_spec(1, 1));
    let old_list = pool(1);
    let old_members = PublishedList::new(Arc::clone(&old_list));
    let first = place_now(engine, &old_members)
        .map(Placement::kept)
        .expect("booked on old registration");
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies gen 2");

    let new_list = pool(1);
    let new_members = PublishedList::new(Arc::clone(&new_list));
    let second = place_now(engine, &new_members)
        .expect("replacement registration gets a fresh slot without waiting for gen 1 sweep");
    assert_eq!(held(engine).0, vec![1.0]);
    drop(first);
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(second);
    assert_eq!(held(engine), (vec![0.0], 0));

    let engine = hosted(&single_spec(1, 1));
    let gen1 = engine.spec();
    let old_list = pool(1);
    let new_list = pool(1);
    let new_members = PublishedList::new(Arc::clone(&new_list));
    engine
        .apply(validated(&single_spec(2, 1)))
        .expect("applies gen 2");
    let second = place_now(engine, &new_members).expect("gen 2 installs new registration's slot");

    let earlier = gen1.engine().admitted().expect("gen 1 admission");
    let limits = earlier.load_limits(0, MODEL).expect("gen 1 limits");
    let (ids, clock) = ([worker_id(&*old_list[0])], DecisionClock::new());
    let _ = earlier.staffed(
        &limits,
        0,
        (&old_list, &ids, None),
        None,
        &clock,
        Instant::now(),
    );

    engine
        .apply(validated(&single_spec(3, 1)))
        .expect("applies gen 3");
    assert!(
        matches!(
            place_now(engine, &new_members).map(|_| ()),
            Err(Unplaced::Held(_))
        ),
        "late gen 1 join for old registration did not overwrite gen 2's live slot"
    );
    drop(second);
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[tokio::test]
async fn a_late_pick_behind_an_expired_owner_counts_under_the_next_generation_and_releases() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64, metrics: Value| {
        let limits = json!({ "single": [{ "limit": 1, "metrics": metrics }] });
        let document = holding(stock("round_robin"), generation, limits, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let requests = json!([{ "name": "sent.requests" }]);
    let both = json!([{ "name": "sent.requests" }, { "name": "candidate.in_flight" }]);

    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1, both))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(place_now(engine, &members).expect("gen 1 staffs its pool"));
    let gen1 = engine.spec();

    engine.apply(spec(2, requests.clone())).expect("gen 2");
    drop(place_now(engine, &members).expect("gen 2 takes slot ownership"));
    let gen2_admitted = Arc::downgrade(engine.spec().engine().admitted().expect("gen 2 admission"));

    engine.apply(spec(3, requests)).expect("gen 3");
    let _ = engine.in_force();
    assert_eq!(
        gen2_admitted.strong_count(),
        0,
        "gen 2 owner expired before gen 3 staffed"
    );

    let admitted1 = gen1.engine().admitted().expect("gen 1 admission");
    let limits1 = admitted1.load_limits(0, MODEL).expect("gen 1 limits");
    let id = worker_id(&*list[0]);
    let picked = Target {
        id,
        ..Target::default()
    };
    assert!(admitted1.record(Key::Seed(9), &limits1, Part::default(), FIRST, &picked));

    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 3 must count late gen 1 pick made while gen 2 owner was expired");
    };
    assert_eq!(held(engine), (vec![1.0], 1));
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    admitted1.unbook(Key::Seed(9), FIRST);
    engine.wake_owed(&engine.in_force());
    assert_eq!(held(engine), (vec![0.0], 0));
    assert_eq!(
        admitted1.in_flight_of((id, 0)),
        vec![0],
        "release did not underflow unsent_in_flight on gen 1"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken gen 3 ticket places");
    drop(placed);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_late_pick_that_unwinds_in_the_next_documents_load_read_leaves_nothing_booked() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let spec = |generation: u64, metrics: Value| {
        let limits = json!({ "single": [{ "limit": 4, "metrics": metrics }] });
        let document = holding(stock("round_robin"), generation, limits, 8);
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates")
    };
    let requests = json!([{ "name": "sent.requests" }]);
    let both = json!([{ "name": "sent.requests" }, { "name": "candidate.in_flight" }]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1, requests))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    drop(place_now(engine, &members).expect("gen 1 staffs its pool"));
    let gen1 = engine.spec();
    engine.apply(spec(2, both)).expect("gen 2 applies");
    drop(place_now(engine, &members).expect("gen 2 staffs its pool"));
    assert_eq!(held(engine), (vec![0.0], 0));

    let admitted = gen1.engine().admitted().expect("gen 1 admission");
    let limits = admitted.load_limits(0, MODEL).expect("gen 1 limits");
    let picked = Target {
        id: worker_id(&*list[0]),
        ..Target::default()
    };
    at_the_in_flight_read(|| panic!("the worker's load read panics"));
    let booked = catch_unwind(AssertUnwindSafe(|| {
        admitted.record(Key::Seed(7), &limits, Part::default(), FIRST, &picked)
    }));
    assert!(booked.is_err(), "the pick unwound in the load read");
    assert_eq!(
        held(engine),
        (vec![0.0], 0),
        "a pick that unwound left nothing on its worker"
    );
}

fn in_flight_spec(generation: u64, limit: u32) -> AppliedSpec {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let limits =
        json!({ "single": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let doc = holding(stock("round_robin"), generation, limits, 8);
    AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
}

#[tokio::test]
async fn a_reload_keeps_unsent_in_flight_and_ahead_guard_restore_across_generations() {
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1, 1))));
    let members = PublishedList::new(pool(1));
    let first = place_now(engine, &members).expect("room under gen 1");

    engine.apply(in_flight_spec(2, 1)).expect("applies gen 2");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 must hold while gen 1's unsent candidate.in_flight booking stands");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let second = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken gen 2 ticket places");

    let ahead = second.guard_ahead(None);
    engine.apply(in_flight_spec(3, 1)).expect("applies gen 3");
    let Err(Unplaced::Held(ticket2)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 3 must hold while gen 2's ahead guard stands");
    };
    let mut turn2 = pin!(engine.turn(ticket2));
    assert!(turn2.as_mut().poll(&mut cx).is_pending());

    drop(ahead);
    assert!(
        turn2.as_mut().poll(&mut cx).is_pending(),
        "dropping gen 2's ahead guard before send must restore unsent_in_flight on shared slot"
    );
    let Err(Unplaced::Held(extra)) = place_now(engine, &members).map(|_| ()) else {
        panic!("worker stays held while unsent booking stands");
    };
    engine.give_up(extra, ReleaseReason::Abandoned);

    drop(second);
    assert_eq!(turn2.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket2),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken gen 3 ticket places after gen 2 booking drops");
    drop(placed);

    engine.apply(in_flight_spec(4, 2)).expect("applies gen 4");
    let third = place_now(engine, &members).expect("1/2 under gen 4");
    engine.apply(in_flight_spec(5, 2)).expect("applies gen 5");
    let ahead3 = third.guard_ahead(None);
    let fourth =
        place_now(engine, &members).expect("cross-reload guard_ahead must not double-count");
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2 of 2 fills limit");
    };
    engine.give_up(full, ReleaseReason::Abandoned);
    drop((ahead3, third, fourth));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_late_pick_after_takeover_pairs_its_guard_ahead_without_double_counting() {
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1, 2))));
    let members = PublishedList::new(pool(1));
    drop(place_now(engine, &members).expect("gen 1 staffs its pool"));

    let reloaded = Cell::new(false);
    let admits = |_: &dyn Worker| {
        if !reloaded.replace(true) {
            engine.apply(in_flight_spec(2, 2)).expect("applies gen 2");
            drop(place_now(engine, &members).expect("gen 2 takes slot ownership"));
        }
        true
    };
    let req = PlaceRequest {
        admits: Some(&admits),
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    };
    let first = engine
        .place(&req)
        .expect("late gen 1 pick completes after gen 2 took over");
    assert!(reloaded.get(), "gen 2 applied mid-pick");

    let ahead = first.guard_ahead(None);
    let second = place_now(engine, &members)
        .expect("late gen 1 pick paired guard_ahead must count as 1 of 2, not 2");
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2 of 2 fills limit");
    };
    engine.give_up(full, ReleaseReason::Abandoned);
    drop((ahead, first, second));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_dispatch_told_under_a_replaced_document_keeps_a_closed_worker_closed() {
    let spec = |generation: u64| {
        let ll = json!({
            "single": [{
                "limit": 2,
                "reopen_at_percent": 25,
                "metrics": [{ "name": "sent.requests" }],
            }]
        });
        holding(stock("round_robin"), generation, ll, 8)
    };
    let engine = hosted(&spec(1));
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

    engine.apply(validated(&spec(2))).expect("applies gen 2");
    let second = place_now(engine, &members).expect("2/2 under gen 2 closes worker");
    drop(second);
    let Err(Unplaced::Held(probe)) = place_now(engine, &members).map(|_| ()) else {
        panic!("worker stays closed at 1/2 above 25% reopen");
    };
    engine.give_up(probe, ReleaseReason::Abandoned);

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
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    engine.told_in_line(&replaced, &lent, Said::Dispatched(dispatch, Instant::now()));
    assert_eq!(held(engine).0, vec![1.0]);
    let Err(Unplaced::Held(probe)) = place_now(engine, &members).map(|_| ()) else {
        panic!("dispatch under captured gen 1 must not reopen closed worker");
    };
    engine.give_up(probe, ReleaseReason::Abandoned);
    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    let third = place_now(engine, &members).expect("completion reopens worker");
    drop(third);
    assert_eq!(record_count(engine), 0);

    let two_spec = |generation: u64| {
        let mut doc = spec(generation);
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };
    let engine = hosted(&two_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    fn other_req(m: &PublishedList) -> PlaceRequest<'_> {
        PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(m.lent()))
        }
    }
    drop(
        engine
            .place(&other_req(&other_members))
            .expect("gen 1 staffs other"),
    );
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

    engine
        .apply(validated(&two_spec(2)))
        .expect("applies gen 2");
    drop(
        engine
            .place(&other_req(&other_members))
            .expect("gen 2 staffs other"),
    );
    let second = place_now(engine, &members).expect("2/2 closes gate");
    drop(second);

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
    engine.told_in_line(&replaced, &lent, Said::Dispatched(dispatch, Instant::now()));
    assert_eq!(
        held(engine).0,
        vec![1.0, 1.0],
        "converted slot is excluded by identity while sibling membership counts the send"
    );
    let Err(Unplaced::Held(probe)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gate stays closed");
    };
    engine.give_up(probe, ReleaseReason::Abandoned);
    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, vec![0.0, 0.0]);
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn a_completion_told_under_a_replaced_document_wakes_a_new_generations_ticket_without_a_sweep(
) {
    let engine = hosted(&single_spec(1, 3));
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
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    let replaced = engine.in_force();
    engine.told_in_line(&replaced, &lent, Said::Dispatched(dispatch, Instant::now()));
    let second = place_now(engine, &members).expect("2/3 under gen 1 leaves gen 1 unmarked");

    engine
        .apply(validated(&single_spec(2, 2)))
        .expect("applies gen 2 at limit 2");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 must hold at 2/2");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "gen 2 ticket must wake without a sweep when gen 1 completion frees shared credit"
    );
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken gen 2 ticket places");
    drop((second, third));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_guard_ahead_acquired_while_in_flight_is_disabled_does_not_double_count_when_restored() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let single_req_spec = |generation: u64, limit: u32| {
        AppliedSpec::validate_in(&single_spec(generation, limit), &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1, 2))));
    let members = PublishedList::new(pool(1));
    let first = place_now(engine, &members).expect("1/2 under gen 1");

    engine
        .apply(single_req_spec(2, 2))
        .expect("applies gen 2 without candidate.in_flight");
    let ahead = first.guard_ahead(None);

    engine
        .apply(in_flight_spec(3, 2))
        .expect("restores candidate.in_flight in gen 3");
    let second = place_now(engine, &members).expect(
        "guard_ahead acquired while candidate.in_flight was disabled must count once when restored",
    );
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2 of 2 fills gen 3 limit");
    };
    engine.give_up(full, ReleaseReason::Abandoned);
    drop(second);

    drop(ahead);
    let second_after_restore = place_now(engine, &members)
        .expect("dropping paired ahead guard restores unsent unit without double-counting");
    let Err(Unplaced::Held(full2)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2 of 2 fills gen 3 limit after ahead guard restore");
    };
    engine.give_up(full2, ReleaseReason::Abandoned);
    drop((second_after_restore, first));
    assert_eq!(record_count(engine), 0);

    let first_plain = place_now(engine, &members).expect("1/2 under gen 3");
    engine
        .apply(AppliedSpec::validate_in(&plain_spec(4), &catalog, &[]).expect("validates"))
        .expect("applies gen 4 without admission");
    let ahead_plain = first_plain.guard_ahead(None);
    engine
        .apply(in_flight_spec(5, 2))
        .expect("restores candidate.in_flight in gen 5");
    let second_plain = place_now(engine, &members).expect(
        "guard_ahead acquired under plain spec must count once when candidate.in_flight returns",
    );
    let Err(Unplaced::Held(full3)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2 of 2 fills gen 5 limit");
    };
    engine.give_up(full3, ReleaseReason::Abandoned);
    drop((ahead_plain, first_plain, second_plain));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_prefill_unsent_ahead_acquired_while_in_flight_is_disabled_does_not_double_count_when_restored()
{
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let pair_prefill = |generation: u64, metric: &str| {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let limits = json!({
            "prefill": [{ "limit": 2, "metrics": [{ "name": metric }] }],
        });
        let doc = holding(presets, generation, limits, 8);
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
    };
    let pair_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(pair_prefill(
        1,
        "candidate.in_flight",
    ))));
    let sides = single_pair_sides();
    let place_pair = || pair_engine.place(&sides.request(false));
    let placed_a = PlacedPair::by_engine(place_pair().expect("pair 1/2"), Stated::nothing())
        .expect("pair answers");
    let (worker_a, unsent_a, _) = placed_a.prefill.unsent();
    let mut unsent_a = unsent_a.expect("prefill owes send");

    pair_engine
        .apply(pair_prefill(2, "sent.requests"))
        .expect("applies gen 2 without candidate.in_flight");
    let prefill_ahead = unsent_a.ahead(worker_a, None);

    pair_engine
        .apply(pair_prefill(3, "candidate.in_flight"))
        .expect("restores candidate.in_flight in gen 3");
    let pair_b = place_pair().expect(
        "Unsent::ahead acquired while candidate.in_flight was disabled must count once when restored",
    );
    let Err(Unplaced::Held(pair_full)) = place_pair().map(|_| ()) else {
        panic!("2 of 2 fills gen 3 prefill limit");
    };
    pair_engine.give_up(pair_full, ReleaseReason::Abandoned);
    drop((prefill_ahead, unsent_a, placed_a.decode, pair_b));
    assert_eq!(record_count(pair_engine), 0);
}

#[tokio::test]
async fn a_captured_dispatch_conversion_wakes_a_ticket_after_a_concurrent_completion() {
    let engine = hosted(&single_spec(1, 2));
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
    let key = (
        lease.generation,
        booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
    );
    let replaced = engine.in_force();

    engine
        .apply(validated(&single_spec(2, 2)))
        .expect("applies gen 2");
    let outcome_b = decided(engine, &asks);
    let lease_b = outcome_b.lease.expect("B lease").lease;
    let target_b = *outcome_b
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("B target");
    let gen2 = engine.in_force();
    let lent_b = HeldDecision {
        decision: &outcome_b.decision,
        lease: &lease_b,
        index: 0,
        target: &target_b,
        decode: HeldDecode {
            session: lease_b.session,
            tokens: lease_b.tokens,
            chars: lease_b.chars,
            bytes: lease_b.bytes,
            chosen: false,
        },
    };
    let dispatch_b = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    engine.told_in_line(&gen2, &lent_b, Said::Dispatched(dispatch_b, Instant::now()));

    let Err(Unplaced::Held(ticket_c)) = place_now(engine, &members).map(|_| ()) else {
        panic!("C must wait at 2/2");
    };
    let mut turn_c = pin!(engine.turn(ticket_c));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn_c.as_mut().poll(&mut cx).is_pending());

    at_the_credit(move || {
        let lent_b = HeldDecision {
            decision: &outcome_b.decision,
            lease: &lease_b,
            index: 0,
            target: &target_b,
            decode: HeldDecode {
                session: lease_b.session,
                tokens: lease_b.tokens,
                chars: lease_b.chars,
                bytes: lease_b.bytes,
                chosen: false,
            },
        };
        engine.told_in_line(
            &gen2,
            &lent_b,
            Said::Completed(Outcome {
                served: target_b.id,
                ..Outcome::reported(200, TransportClass::Ok)
            }),
        );
    });
    replaced
        .spec
        .engine()
        .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
    engine.wake_owed(&replaced);

    assert_eq!(
        turn_c.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "equal-size captured dispatch conversion must rejudge newer owner and wake C without a sweep"
    );
    let c = engine
        .place(&PlaceRequest {
            ticket: Some(ticket_c),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken C places at 2/2");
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
    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    drop(c);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn overlapping_cross_reload_dispatch_conversion_does_not_falsely_mark_worker() {
    let reopen_spec = |generation: u64| {
        let limits = json!({
            "single": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }]
        });
        holding(stock("round_robin"), generation, limits, 8)
    };
    let engine = hosted(&reopen_spec(1));
    let members = PublishedList::new(pool(1));
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome_a = decided(engine, &asks);
    let lease_a = outcome_a.lease.expect("A lease").lease;
    let target_a = *outcome_a
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("A target");

    engine
        .apply(validated(&reopen_spec(2)))
        .expect("applies gen 2 at limit 3 with 50% reopen");
    let outcome_b = decided(engine, &asks);
    let lease_b = outcome_b.lease.expect("B lease").lease;
    let target_b = *outcome_b
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("B target");
    let key_b = (
        lease_b.generation,
        booked::booked(&outcome_b.decision, &lease_b).expect("B booking key"),
    );
    let gen2 = engine.in_force();
    let gen2_hook = engine.in_force();
    let outcome_a_hook = outcome_a.decision;
    let lease_a_hook = lease_a;
    at_the_credit(move || {
        let lent_a = HeldDecision {
            decision: &outcome_a_hook,
            lease: &lease_a_hook,
            index: 0,
            target: &target_a,
            decode: HeldDecode {
                session: lease_a_hook.session,
                tokens: lease_a_hook.tokens,
                chars: lease_a_hook.chars,
                bytes: lease_a_hook.bytes,
                chosen: false,
            },
        };
        let dispatch_a = Dispatch {
            target_index: 0,
            side: Side::Single,
            since_decision_micros: 0,
        };
        engine.told_apart(
            &gen2_hook,
            &lent_a,
            Said::Dispatched(dispatch_a, Instant::now()),
        );
    });
    gen2.spec
        .engine()
        .dispatched_held(&lease_b, &target_b, Side::Single, 0, || true, key_b);

    let c = place_now(engine, &members).expect(
        "overlapping pending conversion must not falsely mark worker at 3/3 and strand it above 50%",
    );
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("3/3 fills the worker limit");
    };
    engine.give_up(full, ReleaseReason::Abandoned);

    let done = Outcome {
        served: target_b.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    let lent_a = HeldDecision {
        decision: &outcome_a.decision,
        lease: &lease_a,
        index: 0,
        target: &target_a,
        decode: HeldDecode {
            session: lease_a.session,
            tokens: lease_a.tokens,
            chars: lease_a.chars,
            bytes: lease_a.bytes,
            chosen: false,
        },
    };
    engine.told_apart(&gen2, &lent_a, Said::Completed(done));
    let lent_b = HeldDecision {
        decision: &outcome_b.decision,
        lease: &lease_b,
        index: 0,
        target: &target_b,
        decode: HeldDecode {
            session: lease_b.session,
            tokens: lease_b.tokens,
            chars: lease_b.chars,
            bytes: lease_b.bytes,
            chosen: false,
        },
    };
    engine.told_in_line(&gen2, &lent_b, Said::Completed(done));
    drop(c);
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn a_retained_booking_taken_on_an_alternate_worker_keeps_the_booked_worker_closed_at_limit() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let passthrough_in_flight = |generation: u64, limit: u32| {
        let limits = json!({ "single": [{ "limit": limit, "metrics": [{ "name": "candidate.in_flight" }] }] });
        let doc = holding(stock("passthrough"), generation, limits, 8);
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(passthrough_in_flight(1, 1))));
    let list = pool(2);
    let (worker_a, worker_b) = (Arc::clone(&list[0]), Arc::clone(&list[1]));
    let a_and_b = PublishedList::new(Arc::from([Arc::clone(&worker_a), Arc::clone(&worker_b)]));
    let only_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));

    drop(place_now(engine, &a_and_b).expect("warmup staffs A and B"));

    let flip_a = Arc::clone(&worker_a);
    at_the_in_flight_read(move || {
        flip_a.set_status(WorkerStatus::NotReady);
    });
    let mut placed = place_now(engine, &a_and_b).expect("falls back to alternate B");
    worker_a.set_status(WorkerStatus::Ready);
    assert_eq!(
        placed.worker.url(),
        worker_b.url(),
        "walk must select alternate worker B"
    );
    let booked_first = placed
        .lease_mut()
        .expect("leased")
        .decision()
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("booked target")
        .id;
    assert_eq!(
        booked_first,
        worker_id(worker_a.as_ref()),
        "booking must stand on worker A"
    );

    engine
        .apply(AppliedSpec::validate_in(&plain_spec(2), &catalog, &[]).expect("validates"))
        .expect("disables candidate.in_flight in gen 2");
    let ahead = placed.guard_ahead(None);
    assert_eq!((worker_a.load(), worker_b.load()), (0, 1));

    engine
        .apply(passthrough_in_flight(3, 1))
        .expect("restores candidate.in_flight at limit 1 in gen 3");
    let closed_before_drop = match place_now(engine, &only_a) {
        Ok(warmup) => {
            drop(warmup);
            false
        }
        Err(Unplaced::Held(ticket)) => {
            engine.give_up(ticket, ReleaseReason::Abandoned);
            true
        }
        Err(other) => panic!("unexpected result staffing A: {other:?}"),
    };

    drop(ahead);
    let Err(Unplaced::Held(ticket)) = place_now(engine, &only_a).map(|_| ()) else {
        panic!("booked worker A must stay closed at limit 1 after alternate B's ahead guard drops");
    };
    assert!(
        closed_before_drop,
        "booked worker A must stay closed while alternate B's ahead guard is held"
    );
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(placed);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let after = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(only_a.lent()))
        })
        .expect("woken ticket places on A after A's booking releases");
    drop(after);
    assert_eq!((worker_a.load(), worker_b.load()), (0, 0));
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn a_reload_from_sent_requests_to_sent_in_flight_keeps_unsent_bookings_and_guard_transfers() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let req_spec = |generation: u64, limit: u32| {
        AppliedSpec::validate_in(&single_spec(generation, limit), &catalog, &[]).expect("validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(req_spec(1, 1))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));

    let first = place_now(engine, &members).expect("books 1/1 under gen 1 sent.requests");
    engine
        .apply(in_flight_spec(2, 1))
        .expect("reloads to gen 2 candidate.in_flight at limit 1");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("reloading from sent.requests to candidate.in_flight at limit 1 must hold behind unsent booking");
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut cx).is_pending());

    drop(first);
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing gen 1 sent.requests booking wakes gen 2 candidate.in_flight waiter"
    );
    let woken = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken ticket places under gen 2");
    drop(woken);
    assert_eq!(record_count(engine), 0);

    engine
        .apply(req_spec(3, 2))
        .expect("reloads to gen 3 sent.requests at limit 2");
    let a = place_now(engine, &members).expect("books A under gen 3 sent.requests");
    let ahead = a.guard_ahead(None);
    assert_eq!(list[0].load(), 1);

    engine
        .apply(in_flight_spec(4, 2))
        .expect("reloads to gen 4 candidate.in_flight at limit 2");
    let b = place_now(engine, &members).expect(
        "guard_ahead acquired under sent.requests must count once when candidate.in_flight turns on",
    );
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("2/2 fills gen 4 candidate.in_flight limit");
    };
    engine.give_up(full, ReleaseReason::Abandoned);

    drop(ahead);
    assert_eq!(list[0].load(), 0);
    let Err(Unplaced::Held(still_full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("dropping gen 3 ahead guard restores unsent unit so 2/2 stays full under gen 4");
    };
    engine.give_up(still_full, ReleaseReason::Abandoned);
    drop((a, b));
    assert_eq!(list[0].load(), 0);
    assert_eq!(record_count(engine), 0);

    let pair_prefill = |generation: u64, metric: &str| {
        let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        let limits = json!({
            "prefill": [{ "limit": 2, "metrics": [{ "name": metric }] }],
        });
        let doc = holding(presets, generation, limits, 8);
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates")
    };
    let pair_engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(pair_prefill(1, "sent.requests"))));
    let sides = single_pair_sides();
    let place_pair = || pair_engine.place(&sides.request(false));
    let placed_a = PlacedPair::by_engine(place_pair().expect("pair 1/2"), Stated::nothing())
        .expect("pair answers");
    let (worker_a, unsent_a, _) = placed_a.prefill.unsent();
    let mut unsent_a = unsent_a.expect("prefill owes send");
    let prefill_ahead = unsent_a.ahead(worker_a, None);

    pair_engine
        .apply(pair_prefill(2, "candidate.in_flight"))
        .expect("reloads pair prefill to candidate.in_flight at limit 2");
    let pair_b = place_pair().expect(
        "prefill Unsent::ahead acquired under sent.requests must count once under candidate.in_flight",
    );
    let Err(Unplaced::Held(pair_full)) = place_pair().map(|_| ()) else {
        panic!("2/2 fills pair prefill candidate.in_flight limit");
    };
    pair_engine.give_up(pair_full, ReleaseReason::Abandoned);
    drop((prefill_ahead, unsent_a, placed_a.decode, pair_b));
    assert_eq!(record_count(pair_engine), 0);
}

#[test]
fn a_captured_dispatch_notifies_sibling_memberships_first_staffed_after_reload() {
    let two_spec = |generation: u64| {
        let mut doc = single_spec(generation, 1);
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };
    let engine = hosted(&two_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff ONLY admission A ("batch") in generation 1, then capture its dispatch.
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

    // Reload to generation 2 and staff BOTH A ("batch") and B ("other") on the same worker.
    engine
        .apply(validated(&two_spec(2)))
        .expect("applies gen 2");
    drop(engine.place(&other_req()).expect("gen 2 staffs B at 0/1"));
    let Err(Unplaced::Held(probe_a)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 staffs A closed at 1/1 behind gen 1's booking");
    };
    engine.give_up(probe_a, ReleaseReason::Abandoned);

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
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    engine.told_in_line(&replaced, &lent, Said::Dispatched(dispatch, Instant::now()));

    let Err(Unplaced::Held(held_b)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("captured gen 1 dispatch must close gen 2 sibling B at sent.requests = 1 without restate");
    };
    engine.give_up(held_b, ReleaseReason::Abandoned);

    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    engine.sweep(Instant::now());
    drop(
        engine
            .place(&other_req())
            .expect("B reopens after completion and sweep"),
    );
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn a_reload_restate_between_credit_and_conversion_does_not_latch_a_false_mark() {
    let reopen_spec = |generation: u64, ttl_ms: Option<u32>| {
        let rule = json!({
            "limit": 2,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "sent.requests" }],
        });
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({ "single": [rule] }),
            8,
        );
        if let Some(ttl) = ttl_ms {
            for profile in doc.profiles.values_mut() {
                profile.sent_ttl_ms = Some(ttl);
            }
        }
        doc
    };

    // Part A: default sent.requests (takes_ends == true) reopens immediately on conversion.
    let engine = hosted(&reopen_spec(1, None));
    let members = Arc::new(PublishedList::new(pool(1)));
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let key = (
        lease.generation,
        booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
    );
    let replaced = engine.in_force();

    let queued_mid_pause: Arc<parking_lot::Mutex<Option<Ticket>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let queued_hook = Arc::clone(&queued_mid_pause);
    let members_hook = Arc::clone(&members);
    let gen2_spec = validated(&reopen_spec(2, None));
    at_the_credit(move || {
        engine.apply(gen2_spec).expect("applies gen 2 mid-dispatch");
        if let Err(Unplaced::Held(t)) = place_now(engine, &members_hook) {
            *queued_hook.lock() = Some(t);
        }
    });
    replaced
        .spec
        .engine()
        .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
    engine.wake_owed(&replaced);

    if let Some(ticket) = queued_mid_pause.lock().take() {
        let mut turn = pin!(engine.turn(ticket));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(
            turn.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "conversion must clear provisional mark and wake ticket queued during pause without sweep"
        );
        engine.give_up(ticket, ReleaseReason::Abandoned);
    }

    engine.sweep(Instant::now());
    let b = place_now(engine, &members).expect(
        "restate between credit and conversion must not latch 2/2 mark at 1/2 under 25% reopen",
    );
    let Err(Unplaced::Held(full)) = place_now(engine, &members).map(|_| ()) else {
        panic!("genuine 2/2 fills limit 2");
    };
    engine.give_up(full, ReleaseReason::Abandoned);

    // Dropping B after genuine 2/2 leaves 1/2 (> 25% reopen): real hysteresis stays closed.
    drop(b);
    let Err(Unplaced::Held(hysteresis)) = place_now(engine, &members).map(|_| ()) else {
        panic!("genuine 2/2 -> 1/2 must preserve 25% reopen hysteresis");
    };
    engine.give_up(hysteresis, ReleaseReason::Abandoned);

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
    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    engine.sweep(Instant::now());
    drop(place_now(engine, &members).expect("completion reopens worker"));
    assert_eq!(record_count(engine), 0);

    // Part B: finite sent_ttl_ms (takes_ends == false) clears the provisional mark on sweep.
    let ttl_engine = hosted(&reopen_spec(1, Some(60_000)));
    let ttl_members = Arc::new(PublishedList::new(pool(1)));
    let mut ttl_asks = Asks::of(stated(), Some(&ttl_members));
    ttl_asks.request.facts.priority = -100;
    let ttl_out = decided(ttl_engine, &ttl_asks);
    let ttl_lease = ttl_out.lease.expect("ttl lease").lease;
    let ttl_target = *ttl_out
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("ttl target");
    let ttl_key = (
        ttl_lease.generation,
        booked::booked(&ttl_out.decision, &ttl_lease).expect("ttl booking key"),
    );
    let ttl_replaced = ttl_engine.in_force();
    let ttl_members_hook = Arc::clone(&ttl_members);
    let ttl_gen2 = validated(&reopen_spec(2, Some(60_000)));
    at_the_credit(move || {
        ttl_engine
            .apply(ttl_gen2)
            .expect("applies ttl gen 2 mid-dispatch");
        if let Err(Unplaced::Held(t)) = place_now(ttl_engine, &ttl_members_hook) {
            ttl_engine.give_up(t, ReleaseReason::Abandoned);
        }
    });
    ttl_replaced.spec.engine().dispatched_held(
        &ttl_lease,
        &ttl_target,
        Side::Single,
        0,
        || true,
        ttl_key,
    );
    ttl_engine.sweep(Instant::now());
    let ttl_b = place_now(ttl_engine, &ttl_members)
        .expect("finite sent_ttl_ms provisional mark must clear on subsequent sweep at 1/2");
    drop(ttl_b);
    assert_eq!(record_count(ttl_engine), 0);
}

#[tokio::test]
async fn a_release_captured_under_a_plain_document_wakes_a_restored_generations_ticket() {
    let engine = hosted(&single_spec(1, 1));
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

    engine
        .apply(validated(&plain_spec(2)))
        .expect("applies plain gen 2 without admission");
    let plain_gen2 = engine.in_force();

    engine
        .apply(validated(&single_spec(3, 1)))
        .expect("restores admission at limit 1 in gen 3");
    let Err(Unplaced::Held(ticket)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 3 must hold behind gen 1's shared-slot booking");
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
    engine.told_apart(
        &plain_gen2,
        &lent,
        Said::Released(Some(Side::Single), ReleaseReason::ClientGone),
    );
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing gen 1 booking under captured plain gen 2 must wake gen 3's ticket immediately"
    );
    let woken = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        })
        .expect("woken gen 3 ticket places");
    drop(woken);
    assert_eq!(record_count(engine), 0);

    // Also verify `in_flight_released_at` under a captured plain gen 2 wakes gen 3's ticket.
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let unobs_worker: Arc<dyn Worker> = without_runtime_state(pool(1)[0].clone());
    let unobs_members = PublishedList::new(Arc::from([Arc::clone(&unobs_worker)]));
    let if_engine: &'static InProcess = Box::leak(Box::new(InProcess::new(in_flight_spec(1, 1))));
    let raw_guard = WorkerLoadGuard::with_key(Arc::clone(&unobs_worker), None);

    if_engine
        .apply(AppliedSpec::validate_in(&plain_spec(2), &catalog, &[]).expect("validates"))
        .expect("applies plain gen 2");
    let plain_if_gen2 = if_engine.in_force();

    if_engine
        .apply(in_flight_spec(3, 1))
        .expect("restores candidate.in_flight at limit 1 in gen 3");
    let Err(Unplaced::Held(if_ticket)) = place_now(if_engine, &unobs_members).map(|_| ()) else {
        panic!("gen 3 candidate.in_flight must hold behind live raw guard");
    };
    let mut if_turn = pin!(if_engine.turn(if_ticket));
    assert!(if_turn.as_mut().poll(&mut cx).is_pending());

    drop(raw_guard);
    if_engine.in_flight_released_at(&plain_if_gen2, worker_id(unobs_worker.as_ref()), 0);
    assert_eq!(
        if_turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "in_flight_released_at under captured plain gen 2 must rejudge and wake gen 3's ticket"
    );
    let if_woken = if_engine
        .place(&PlaceRequest {
            ticket: Some(if_ticket),
            ..request(-100, 0, None, WorkerLists::Single(unobs_members.lent()))
        })
        .expect("woken gen 3 candidate.in_flight ticket places");
    drop(if_woken);
    assert_eq!(record_count(if_engine), 0);
}

#[tokio::test]
async fn a_load_panic_during_equal_size_cross_reload_conversion_closes_upper_in_flight_band() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let banded_in_flight = |generation: u64| {
        let doc = queued(
            holding(
                stock("round_robin"),
                generation,
                json!({ "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }] }),
                4,
            ),
            json!([
                { "priority": -11, "size": 4, "timeout_ms": 1000, "limit_percent": 50 },
                { "priority": -1, "size": 4, "timeout_ms": 1000 }
            ]),
        );
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates banded candidate.in_flight")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(banded_in_flight(1))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place_band = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut a = place_band(-1, None).expect("A books 1/2 under gen 1");
    let ahead = a.guard_ahead(None);
    assert_eq!(list[0].load(), 1);

    engine
        .apply(banded_in_flight(2))
        .expect("reloads to gen 2 banded candidate.in_flight");
    let Err(Unplaced::Held(low_closed)) = place_band(-11, None).map(|_| ()) else {
        panic!("50% lower band closes at 1/2 in gen 2");
    };
    engine.give_up(low_closed, ReleaseReason::Abandoned);
    drop(place_band(-1, None).expect("100% upper band stays open at 1/2 before load panic"));

    let armed = Arc::new(AtomicBool::new(true));
    let armed_in = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_in.load(SeqCst) {
            panic_any("worker load panic on cross-reload conversion recheck");
        }
    });

    a.sent(Side::Single);
    let Err(Unplaced::Held(high_closed)) = place_band(-1, None).map(|_| ()) else {
        panic!("latched Worker::load panic during equal-size cross-reload conversion must close upper 100% band");
    };

    armed.store(false, SeqCst);
    drop(ahead);
    engine.sweep(Instant::now());
    let mut turn = pin!(engine.turn(high_closed));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "sweep after worker load recovers wakes the held upper-band ticket"
    );
    let recovered = place_band(-1, Some(high_closed)).expect("upper band places after recovery");
    let done = Outcome {
        served: worker_id(list[0].as_ref()),
        ..Outcome::reported(200, TransportClass::Ok)
    };
    a.ended(Side::Single, done);
    drop((a, recovered));
    assert_eq!(list[0].load(), 0);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn overlapping_dispatch_without_credit_read_keeps_reopen_hysteresis() {
    let reopen_spec = |generation: u64| {
        let rule = json!({
            "limit": 2,
            "reopen_at_percent": 25,
            "metrics": [{ "name": "sent.requests" }],
        });
        holding(
            stock("round_robin"),
            generation,
            json!({ "single": [rule] }),
            8,
        )
    };
    let engine = hosted(&reopen_spec(1));
    let list = pool(1);
    let members = Arc::new(PublishedList::new(Arc::clone(&list)));
    let mut a = place_now(engine, &members).expect("A books 1/2");
    let members_hook = Arc::clone(&members);
    let stayed_closed_mid_pause = Arc::new(AtomicBool::new(false));
    let closed_hook = Arc::clone(&stayed_closed_mid_pause);
    at_the_credit(move || {
        let b = place_now(engine, &members_hook).expect("B books genuine 2/2 while A converts");
        let Err(Unplaced::Held(at_full)) = place_now(engine, &members_hook).map(|_| ()) else {
            panic!("2/2 must close worker");
        };
        engine.give_up(at_full, ReleaseReason::Abandoned);
        drop(b);
        if let Err(Unplaced::Held(hysteresis)) = place_now(engine, &members_hook).map(|_| ()) {
            closed_hook.store(true, SeqCst);
            engine.give_up(hysteresis, ReleaseReason::Abandoned);
        }
    });
    a.sent(Side::Single);
    assert!(
        stayed_closed_mid_pause.load(SeqCst),
        "cancelling B after genuine 2/2 without a credit read must stay closed at 1/2 under 25% reopen"
    );
    let Err(Unplaced::Held(still_closed)) = place_now(engine, &members).map(|_| ()) else {
        panic!("worker must stay closed at 1/2 after A finishes converting under 25% reopen");
    };
    engine.give_up(still_closed, ReleaseReason::Abandoned);
    let done = Outcome {
        served: worker_id(list[0].as_ref()),
        ..Outcome::reported(200, TransportClass::Ok)
    };
    a.ended(Side::Single, done);
    drop(a);
    engine.sweep(Instant::now());
    drop(place_now(engine, &members).expect("completion reopens worker at 0/2"));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_captured_dispatch_notifies_active_siblings_across_consecutive_reloads() {
    let two_spec = |generation: u64| {
        let mut doc = single_spec(generation, 1);
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };
    let engine = hosted(&two_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(Arc::clone(&list));
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Part A: gen 1 staffs A and B; gen 2 (retained) staffs only A; gen 3 staffs only B.
    drop(engine.place(&other_req()).expect("gen 1 staffs B at 0/1"));
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let gen1 = engine.in_force();

    engine
        .apply(validated(&two_spec(2)))
        .expect("applies gen 2");
    let Err(Unplaced::Held(probe_a)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 staffs A closed at 1/1 behind gen 1's booking");
    };
    engine.give_up(probe_a, ReleaseReason::Abandoned);
    let _retained_gen2 = engine.in_force();

    engine
        .apply(validated(&two_spec(3)))
        .expect("applies gen 3");
    drop(
        engine
            .place(&other_req())
            .expect("gen 3 staffs only B at 0/1"),
    );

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
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    engine.told_in_line(&gen1, &lent, Said::Dispatched(dispatch, Instant::now()));

    let Err(Unplaced::Held(held_b)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("captured gen 1 dispatch must close gen 3 sibling B across consecutive reloads");
    };
    engine.give_up(held_b, ReleaseReason::Abandoned);

    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&gen1, &lent, Said::Completed(done));
    engine.sweep(Instant::now());
    drop(
        engine
            .place(&other_req())
            .expect("gen 3 sibling B reopens after completion and sweep"),
    );
    assert_eq!(record_count(engine), 0);

    // Part B: fast-path owner (gen 4 staffs only A, gen 5 staffs only B so gen 4 still owns A).
    let engine2 = hosted(&two_spec(4));
    let list2 = pool(1);
    let members2 = PublishedList::new(Arc::clone(&list2));
    let other_members2 = PublishedList::new(list2);
    let other_req2 = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members2.lent()))
    };
    let mut asks2 = Asks::of(stated(), Some(&members2));
    asks2.request.facts.priority = -100;
    let out2 = decided(engine2, &asks2);
    let lease2 = out2.lease.expect("a lease").lease;
    let target2 = *out2
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let gen4 = engine2.in_force();

    engine2
        .apply(validated(&two_spec(5)))
        .expect("applies gen 5");
    drop(
        engine2
            .place(&other_req2())
            .expect("gen 5 staffs only B at 0/1"),
    );
    let lent2 = HeldDecision {
        decision: &out2.decision,
        lease: &lease2,
        index: 0,
        target: &target2,
        decode: HeldDecode {
            session: lease2.session,
            tokens: lease2.tokens,
            chars: lease2.chars,
            bytes: lease2.bytes,
            chosen: false,
        },
    };
    engine2.told_in_line(&gen4, &lent2, Said::Dispatched(dispatch, Instant::now()));
    let Err(Unplaced::Held(held_b2)) = engine2.place(&other_req2()).map(|_| ()) else {
        panic!("captured gen 4 dispatch whose owner stayed in gen 4 must close gen 5 sibling B");
    };
    engine2.give_up(held_b2, ReleaseReason::Abandoned);
    let done2 = Outcome {
        served: target2.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine2.told_in_line(&gen4, &lent2, Said::Completed(done2));
    engine2.sweep(Instant::now());
    drop(engine2.place(&other_req2()).expect("gen 5 B reopens"));
    assert_eq!(record_count(engine2), 0);
}

#[test]
fn a_sibling_notified_after_credit_hook_sweep_does_not_latch_false_overload() {
    let two_ttl_spec = |generation: u64, picker: &str| {
        let mut doc = holding(
            stock(picker),
            generation,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    // Part A: shared DispatchCredit (kept across reload); sweep at credit hook leaves B open.
    for (picker_gen2, expect_open_before_sweep) in [
        ("round_robin", true),
        ("round_robin", false),
        ("random", false),
    ] {
        let engine = hosted(&two_ttl_spec(1, "round_robin"));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let other_members = PublishedList::new(list);
        let other_req = || PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
        };

        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        let outcome = decided(engine, &asks);
        let lease = outcome.lease.expect("a lease").lease;
        let target = *outcome
            .decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("a target");
        let key = (
            lease.generation,
            booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
        );
        let replaced = engine.in_force();

        engine
            .apply(validated(&two_ttl_spec(2, picker_gen2)))
            .expect("applies gen 2");
        drop(engine.place(&other_req()).expect("gen 2 staffs B at 0/2"));
        drop(place_now(engine, &members).expect("gen 2 staffs A at 1/2"));

        at_the_credit(move || {
            engine.sweep(Instant::now());
        });
        replaced
            .spec
            .engine()
            .dispatched_held(&lease, &target, Side::Single, 0, || true, key);

        if expect_open_before_sweep {
            drop(engine.place(&other_req()).expect(
                "sibling B whose restate already saw the shared credit must stay open immediately",
            ));
            // Restore clean 1/2 state (the probe above booked 2/2 and dropped back to 1/2).
            let Err(Unplaced::Held(hysteresis)) = engine.place(&other_req()).map(|_| ()) else {
                panic!("genuine 2/2 -> 1/2 on B must preserve 25% reopen hysteresis");
            };
            engine.give_up(hysteresis, ReleaseReason::Abandoned);
            assert_eq!(record_count(engine), 0);
            continue;
        }

        engine.sweep(Instant::now());
        let b2 = engine
            .place(&other_req())
            .expect("sibling B must not latch a false 2/2 overload after sweep at credit hook");
        drop(b2);
        let Err(Unplaced::Held(hysteresis)) = engine.place(&other_req()).map(|_| ()) else {
            panic!("genuine 2/2 -> 1/2 on B must preserve 25% reopen hysteresis");
        };
        engine.give_up(hysteresis, ReleaseReason::Abandoned);
        assert_eq!(record_count(engine), 0);
    }
}

#[tokio::test]
async fn a_captured_completion_rejudges_and_wakes_a_sibling_first_staffed_after_reload() {
    let two_spec = |generation: u64, limit_a: u32, limit_b: u32| {
        let mut doc = single_spec(generation, limit_a);
        let mut other = doc.admissions["batch"].clone();
        other.load_limits = serde_json::from_value(single_requests(limit_b)).expect("limits");
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };
    fn make_lent<'a>(
        decision: &'a Decision,
        lease: &'a Lease,
        target: &'a Target,
    ) -> HeldDecision<'a> {
        HeldDecision {
            decision,
            lease,
            index: 0,
            target,
            decode: HeldDecode {
                session: lease.session,
                tokens: lease.tokens,
                chars: lease.chars,
                bytes: lease.bytes,
                chosen: false,
            },
        }
    }
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };

    // Part A: gen 1 staffs only A (limit 2); gen 2 staffs A and B (limit 2).
    // Part B: gen 1 staffs only A (limit 3, gen1.owes.1 == 0); gen 2 staffs only B (limit 2).
    for (limit_a_gen1, staff_a_in_gen2) in [(2, true), (3, false)] {
        let engine = hosted(&two_spec(1, limit_a_gen1, 2));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let other_members = PublishedList::new(list);
        let other_req = |ticket: Option<Ticket>| PlaceRequest {
            model: "other-model",
            ..request(-100, 0, ticket, WorkerLists::Single(other_members.lent()))
        };

        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        let out_x = decided(engine, &asks);
        let lease_x = out_x.lease.expect("lease X").lease;
        let target_x = *out_x
            .decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("target X");
        let gen1 = engine.in_force();
        let lent_x = make_lent(&out_x.decision, &lease_x, &target_x);
        engine.told_in_line(&gen1, &lent_x, Said::Dispatched(dispatch, Instant::now()));

        let out_y = decided(engine, &asks);
        let lease_y = out_y.lease.expect("lease Y").lease;
        let target_y = *out_y
            .decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("target Y");
        let lent_y = make_lent(&out_y.decision, &lease_y, &target_y);

        engine
            .apply(validated(&two_spec(2, 2, 2)))
            .expect("applies gen 2");
        if staff_a_in_gen2 {
            let Err(Unplaced::Held(probe_a)) = place_now(engine, &members).map(|_| ()) else {
                panic!("gen 2 staffs A closed at 2/2 behind X + Y");
            };
            engine.give_up(probe_a, ReleaseReason::Abandoned);
        }
        drop(
            engine
                .place(&other_req(None))
                .expect("gen 2 staffs B open at 1/2 behind X's credit"),
        );

        // Resume Y's captured gen 1 dispatch to close gen 2 sibling B at 2/2.
        engine.told_in_line(&gen1, &lent_y, Said::Dispatched(dispatch, Instant::now()));
        let Err(Unplaced::Held(ticket_b)) = engine.place(&other_req(None)).map(|_| ()) else {
            panic!("Y's captured dispatch must close gen 2 sibling B at 2/2");
        };
        let mut turn = pin!(engine.turn(ticket_b));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(turn.as_mut().poll(&mut cx).is_pending());

        // Resume X's captured gen 1 completion: must rejudge gen 2 B and wake its ticket without sweep.
        let done = Outcome {
            served: target_x.id,
            ..Outcome::reported(200, TransportClass::Ok)
        };
        engine.told_in_line(&gen1, &lent_x, Said::Completed(done));
        assert_eq!(
            turn.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "captured gen 1 completion must rejudge gen 2 sibling B and wake its ticket without a sweep"
        );
        let woken = engine
            .place(&other_req(Some(ticket_b)))
            .expect("woken gen 2 sibling B ticket places at 1/2");
        let done_y = Outcome {
            served: target_y.id,
            ..Outcome::reported(200, TransportClass::Ok)
        };
        engine.told_in_line(&gen1, &lent_y, Said::Completed(done_y));
        drop(woken);
        assert_eq!(record_count(engine), 0);
    }
}

#[test]
fn a_load_panic_during_conversion_recheck_confirms_provisional_mark_under_finite_ttl() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let mixed_ttl_spec = |generation: u64| {
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 50,
                    "metrics": [
                        { "name": "sent.requests" },
                        { "name": "candidate.in_flight" },
                    ],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates mixed finite-TTL spec")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(mixed_ttl_spec(1))));
    let list = pool(1);
    let members = Arc::new(PublishedList::new(Arc::clone(&list)));

    let mut a = place_now(engine, &members).expect("A books under gen 1");
    let ahead = a.guard_ahead(None);
    assert_eq!(list[0].load(), 1);

    let armed = Arc::new(AtomicBool::new(false));
    let armed_in = Arc::clone(&armed);
    let _hook = on_worker_load(move |_| {
        if armed_in.load(SeqCst) {
            panic_any("worker load panic during finite-TTL conversion recheck");
        }
    });

    let gen2 = mixed_ttl_spec(2);
    let members_hook = Arc::clone(&members);
    let armed_hook = Arc::clone(&armed);
    at_the_credit(move || {
        engine.apply(gen2).expect("applies gen 2 at credit hook");
        // Gen 2 join restates: credit(1) + on(1) + in_flight(1) = 3/3 -> provisional mark.
        let Err(Unplaced::Held(t)) = place_now(engine, &members_hook).map(|_| ()) else {
            panic!("gen 2 join restate at credit hook must close provisionally at 3/3");
        };
        engine.give_up(t, ReleaseReason::Abandoned);
        // Arm load panic for the conversion recheck immediately after the credit hook returns.
        armed_hook.store(true, SeqCst);
    });

    a.sent(Side::Single);
    armed.store(false, SeqCst);

    // Recovery restate reads 1 (credit) + 1 (in_flight) = 2/3, above the 50% (1.5) reopen threshold.
    engine.sweep(Instant::now());
    let Err(Unplaced::Held(stayed_closed)) = place_now(engine, &members).map(|_| ()) else {
        panic!("infinite load-panic sentinel during conversion recheck must confirm provisional mark so 2/3 stays closed above 50% reopen");
    };
    engine.give_up(stayed_closed, ReleaseReason::Abandoned);

    // Dropping the ahead guard brings load to 1/3 <= 1.5, reopening on sweep.
    drop(ahead);
    engine.sweep(Instant::now());
    let after = place_now(engine, &members).expect("worker reopens at 1/3 <= 1.5 after guard drop");
    drop((a, after));
    assert_eq!(list[0].load(), 0);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_sweep_between_sibling_on_and_sent_add_does_not_latch_false_overload() {
    let two_ttl_spec = |generation: u64| {
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    let engine = hosted(&two_ttl_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let key = (
        lease.generation,
        booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
    );
    let replaced = engine.in_force();

    engine
        .apply(validated(&two_ttl_spec(2)))
        .expect("applies gen 2");
    drop(engine.place(&other_req()).expect("gen 2 staffs B at 0/2"));
    drop(place_now(engine, &members).expect("gen 2 staffs A at 1/2"));

    let join_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let join_in = Arc::clone(&join_slot);
    at_the_sent_add(move || {
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            engine.sweep(Instant::now());
            let _ = done_tx.send(());
        });
        started_rx.recv().expect("sweep thread started");
        // Allow an unlocked sweep to finish between on.add and sent.add; if serialized under the
        // slot owner lock, the sweep waits until this hook returns and finishes before join.
        let _ = done_rx.recv_timeout(Duration::from_millis(50));
        *join_in.lock().expect("join slot") = Some(handle);
    });
    replaced
        .spec
        .engine()
        .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
    if let Some(handle) = join_slot.lock().expect("join slot").take() {
        handle.join().expect("sweep thread finished");
    }

    engine.sweep(Instant::now());
    let b2 = engine.place(&other_req()).expect(
        "sibling B must not latch a false 2/2 overload when sweeping between on.add and sent.add",
    );
    drop(b2);
    let Err(Unplaced::Held(hysteresis)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("genuine 2/2 -> 1/2 on B must preserve 25% reopen hysteresis");
    };
    engine.give_up(hysteresis, ReleaseReason::Abandoned);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_sweep_underway_at_look_hook_does_not_latch_false_overload_on_sibling() {
    let two_ttl_spec = |generation: u64| {
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({
                "single": [{
                    "limit": 2,
                    "reopen_at_percent": 25,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    let engine = hosted(&two_ttl_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff only A in generation 1 and capture its dispatch.
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let key = (
        lease.generation,
        booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
    );
    let replaced = engine.in_force();

    // Staff only B in generation 2 on the same worker with a shared finite TTL.
    engine
        .apply(validated(&two_ttl_spec(2)))
        .expect("applies gen 2");
    drop(engine.place(&other_req()).expect("gen 2 staffs B at 0/2"));

    at_the_put_out_look(move || {
        replaced
            .spec
            .engine()
            .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
    });
    engine.sweep(Instant::now());

    // Next sweep drains A's sent tally; B must be open at 1/2 rather than latched at 2/2.
    engine.sweep(Instant::now());
    let b2 = engine.place(&other_req()).expect(
        "sibling B must not latch a false 2/2 overload from a dispatch during its look hook",
    );
    drop(b2);
    let Err(Unplaced::Held(hysteresis)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("genuine 2/2 -> 1/2 on B must preserve 25% reopen hysteresis");
    };
    engine.give_up(hysteresis, ReleaseReason::Abandoned);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_sweep_before_credit_write_keeps_genuine_sibling_overload_latched() {
    let three_ttl_spec = || {
        let mut doc = holding(
            stock("round_robin"),
            1,
            json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    for sweep_at_set in [false, true] {
        let engine = hosted(&three_ttl_spec());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let other_members = PublishedList::new(list);
        let other_req = || PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
        };

        // Give B one prior send in the shared credit and one unsent booking at limit 3.
        let mut b_prior = engine.place(&other_req()).expect("B prior placement");
        b_prior.sent(Side::Single);
        engine.sweep(Instant::now());

        let b_unsent = engine.place(&other_req()).expect("B unsent booking at 2/3");

        if sweep_at_set {
            let mut asks = Asks::of(stated(), Some(&members));
            asks.request.facts.priority = -100;
            let outcome = decided(engine, &asks);
            let lease = outcome.lease.expect("a lease").lease;
            let target = *outcome
                .decision
                .pick()
                .and_then(|pick| pick.targets.first())
                .expect("a target");
            let key = (
                lease.generation,
                booked::booked(&outcome.decision, &lease).expect("A booking key"),
            );
            let current = engine.in_force();
            // Dispatch A after B's sweep already read the prior credit (at R7 / set hook).
            let dispatch = Mutex::new(Some((current, lease, target, key)));
            on_set_step(move || {
                if let Some((doc, lease, target, key)) = dispatch.lock().expect("dispatch").take() {
                    doc.spec.engine().dispatched_held(
                        &lease,
                        &target,
                        Side::Single,
                        0,
                        || true,
                        key,
                    );
                }
            });
            engine.sweep(Instant::now());
            clear_set_step();
        } else {
            let mut a = place_now(engine, &members).expect("A books on shared worker");
            // Sweep between restate_epoch sampling and A's credit write.
            at_the_before_credit(move || {
                engine.sweep(Instant::now());
            });
            a.sent(Side::Single);
            drop(a);
        }

        // Cancelling B's unsent booking before the next sweep leaves 2/3 > 50% (1.5): must stay closed.
        drop(b_unsent);
        let Err(Unplaced::Held(stayed_closed)) = engine.place(&other_req()).map(|_| ()) else {
            panic!("genuine 3/3 sibling overload after pre-write sweep must stay latched at 2/3 (sweep_at_set={sweep_at_set})");
        };
        engine.give_up(stayed_closed, ReleaseReason::Abandoned);

        engine.sweep(Instant::now());
        let Err(Unplaced::Held(still_closed)) = engine.place(&other_req()).map(|_| ()) else {
            panic!(
                "2/3 must remain closed after sweep above 50% reopen (sweep_at_set={sweep_at_set})"
            );
        };
        engine.give_up(still_closed, ReleaseReason::Abandoned);
        drop(b_prior);
        assert_eq!(record_count(engine), 0);
    }
}

#[test]
fn a_covered_credit_sibling_fast_path_closes_finite_in_flight_band_after_load_panic() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let mut doc = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 4,
                "metrics": [{ "name": "sent.requests" }],
            }]
        }),
        8,
    );
    let mut other = doc.admissions["batch"].clone();
    other.load_limits = serde_json::from_value(json!({
        "single": [
            {
                "limit": 4,
                "metrics": [
                    { "name": "sent.requests" },
                    { "name": "candidate.in_flight" },
                ],
            },
            {
                "limit": "load.max_running",
                "metrics": [{ "name": "candidate.in_flight" }],
            }
        ]
    }))
    .expect("sibling B limits");
    doc.admissions.insert("other".to_owned(), other);
    let mut binding = doc.bindings[0].clone();
    binding.matcher.model = "other-model".to_owned();
    binding.admission = Some("other".to_owned());
    doc.bindings.insert(0, binding);

    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(Arc::clone(&list));
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff observable FIFO sibling B and A on the same worker (no max_running window).
    drop(engine.place(&other_req()).expect("staffs B at 0/4"));
    let mut a = place_now(engine, &members).expect("A books on shared worker");

    let armed = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let armed_in = Arc::clone(&armed);
    let reads_in = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        if armed_in.load(SeqCst) && reads_in.fetch_add(1, SeqCst) == 1 {
            panic_any("worker load panic on unbounded load.max_running rule");
        }
    });

    let armed_hook = Arc::clone(&armed);
    at_the_credit(move || {
        armed_hook.store(true, SeqCst);
        engine.sweep(Instant::now());
        armed_hook.store(false, SeqCst);
    });
    a.sent(Side::Single);

    let Err(Unplaced::Held(closed)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("covered-credit fast path must close finite candidate.in_flight band when load_panicked is latched");
    };
    engine.give_up(closed, ReleaseReason::Abandoned);

    // A clean sweep clears load_panicked and reopens sibling B.
    engine.sweep(Instant::now());
    let reopened = engine
        .place(&other_req())
        .expect("sibling B reopens after load panic heals on sweep");
    drop((a, reopened));
    assert_eq!(list[0].load(), 0);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_sweep_reads_finite_ttl_credit_count_and_seq_as_coherent_snapshot() {
    let three_ttl_spec = || {
        let mut doc = holding(
            stock("round_robin"),
            1,
            json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    for pause_in_record in [false, true] {
        let engine = hosted(&three_ttl_spec());
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let other_members = PublishedList::new(list);
        let other_req = || PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
        };

        let mut b_prior = engine.place(&other_req()).expect("B prior placement");
        b_prior.sent(Side::Single);
        engine.sweep(Instant::now());

        let b_unsent = engine.place(&other_req()).expect("B unsent booking at 2/3");

        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        let outcome = decided(engine, &asks);
        let lease = outcome.lease.expect("a lease").lease;
        let target = *outcome
            .decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("a target");
        let key = (
            lease.generation,
            booked::booked(&outcome.decision, &lease).expect("A booking key"),
        );
        let current = engine.in_force();

        if pause_in_record {
            let join_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> =
                Arc::new(Mutex::new(None));
            let join_in = Arc::clone(&join_slot);
            at_the_before_held_add(move || {
                let (started_tx, started_rx) = mpsc::channel();
                let (done_tx, done_rx) = mpsc::channel();
                let handle = std::thread::spawn(move || {
                    let _ = started_tx.send(());
                    engine.sweep(Instant::now());
                    let _ = done_tx.send(());
                });
                started_rx.recv().expect("sweep thread started");
                let _ = done_rx.recv_timeout(Duration::from_millis(50));
                *join_in.lock().expect("join slot") = Some(handle);
            });
            current
                .spec
                .engine()
                .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
            let handle = join_slot.lock().expect("join slot").take();
            if let Some(handle) = handle {
                handle.join().expect("sweep thread finished");
            }
        } else {
            let (proceed_tx, proceed_rx) = mpsc::channel();
            let join_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> =
                Arc::new(Mutex::new(None));
            let join_in = Arc::clone(&join_slot);
            at_the_after_counts_read(move || {
                let (started_tx, started_rx) = mpsc::channel();
                let (credit_tx, credit_rx) = mpsc::channel();
                let handle = std::thread::spawn(move || {
                    at_the_credit(move || {
                        let _ = credit_tx.send(());
                        let _ = proceed_rx.recv();
                    });
                    let _ = started_tx.send(());
                    engine.in_force().spec.engine().dispatched_held(
                        &lease,
                        &target,
                        Side::Single,
                        0,
                        || true,
                        key,
                    );
                });
                started_rx.recv().expect("dispatch thread started");
                let _ = credit_rx.recv_timeout(Duration::from_millis(50));
                *join_in.lock().expect("join slot") = Some(handle);
            });
            engine.sweep(Instant::now());
            let _ = proceed_tx.send(());
            let handle = join_slot.lock().expect("join slot").take();
            if let Some(handle) = handle {
                handle.join().expect("dispatch thread finished");
            }
        }

        drop(b_unsent);
        let Err(Unplaced::Held(stayed_closed)) = engine.place(&other_req()).map(|_| ()) else {
            panic!(
                "genuine 3/3 sibling overload must stay latched at 2/3 (pause_in_record={pause_in_record})"
            );
        };
        engine.give_up(stayed_closed, ReleaseReason::Abandoned);

        engine.sweep(Instant::now());
        let Err(Unplaced::Held(still_closed)) = engine.place(&other_req()).map(|_| ()) else {
            panic!(
                "2/3 must remain closed after sweep above 50% reopen (pause_in_record={pause_in_record})"
            );
        };
        engine.give_up(still_closed, ReleaseReason::Abandoned);
        drop(b_prior);
        assert_eq!(record_count(engine), 0);
    }
}

#[test]
fn a_dispatch_at_look_hook_keeps_genuine_sibling_overload_latched() {
    let three_ttl_spec = |generation: u64| {
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(60_000);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    let engine = hosted(&three_ttl_spec(1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff only A in generation 1 and capture its dispatch.
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    let lease = outcome.lease.expect("a lease").lease;
    let target = *outcome
        .decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .expect("a target");
    let key = (
        lease.generation,
        booked::booked(&outcome.decision, &lease).expect("gen 1 booking key"),
    );
    let replaced = engine.in_force();

    // Staff only B in generation 2 with one prior swept send and one unsent booking at limit 3.
    engine
        .apply(validated(&three_ttl_spec(2)))
        .expect("applies gen 2");
    let mut b_prior = engine.place(&other_req()).expect("B prior placement");
    b_prior.sent(Side::Single);
    engine.sweep(Instant::now());
    let b_unsent = engine.place(&other_req()).expect("B unsent booking at 2/3");

    at_the_put_out_look(move || {
        replaced
            .spec
            .engine()
            .dispatched_held(&lease, &target, Side::Single, 0, || true, key);
    });
    engine.sweep(Instant::now());

    // Cancelling B's unsent booking and sweeping leaves 2/3 > 50% (1.5): genuine overload stays latched.
    drop(b_unsent);
    let Err(Unplaced::Held(closed_before)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("genuine 3/3 sibling overload after look-hook dispatch must stay latched at 2/3");
    };
    engine.give_up(closed_before, ReleaseReason::Abandoned);

    engine.sweep(Instant::now());
    let Err(Unplaced::Held(closed_after)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("genuine 3/3 sibling overload after look-hook dispatch must stay closed at 2/3 after sweep");
    };
    engine.give_up(closed_after, ReleaseReason::Abandoned);
    drop(b_prior);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_finite_ttl_reload_during_dispatch_does_not_latch_false_sibling_overload() {
    let ttl_spec = |generation: u64, ttl_ms: u32| {
        let mut doc = holding(
            stock("round_robin"),
            generation,
            json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 50,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }),
            8,
        );
        for profile in doc.profiles.values_mut() {
            profile.sent_ttl_ms = Some(ttl_ms);
        }
        let other = doc.admissions["batch"].clone();
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    // Part 1: reload with a different finite TTL after A writes its credit, before sampling window.after.
    let engine = hosted(&ttl_spec(1, 60_000));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(list)));
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    let mut a = place_now(engine, &members).expect("A books in gen 1");
    let b_slot: std::rc::Rc<std::cell::RefCell<Option<Placement<'static>>>> =
        std::rc::Rc::new(std::cell::RefCell::new(None));
    let b_in = std::rc::Rc::clone(&b_slot);
    at_the_after_credit_write(move || {
        engine
            .apply(validated(&ttl_spec(2, 30_000)))
            .expect("applies gen 2 with different finite TTL");
        let req = PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
        };
        let b_unsent = engine.place(&req).expect("B books once in gen 2");
        *b_in.borrow_mut() = Some(b_unsent);
        engine.sweep(Instant::now());
    });
    a.sent(Side::Single);

    engine.sweep(Instant::now());
    let b2 = engine.place(&other_req()).expect(
        "sibling B must not stay falsely closed at 2/3 after a finite-TTL reload during dispatch",
    );
    drop(b2);
    let Err(Unplaced::Held(hysteresis)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("genuine 3/3 -> 2/3 on B must preserve 50% reopen hysteresis");
    };
    engine.give_up(hysteresis, ReleaseReason::Abandoned);
    drop((a, b_slot.borrow_mut().take()));
    assert_eq!(record_count(engine), 0);

    // Part 2 (converse): reload with a different finite TTL before A writes credit must still latch 3/3.
    let engine = hosted(&ttl_spec(1, 60_000));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };
    let mut b_prior = engine
        .place(&other_req())
        .expect("B prior placement in gen 1");
    b_prior.sent(Side::Single);
    engine.sweep(Instant::now());
    let mut a = place_now(engine, &members).expect("A books in gen 1");
    engine
        .apply(validated(&ttl_spec(2, 30_000)))
        .expect("applies gen 2 before A writes credit");
    let b_unsent = engine.place(&other_req()).expect("B books once in gen 2");
    engine.sweep(Instant::now());
    a.sent(Side::Single);

    drop(b_unsent);
    let Err(Unplaced::Held(closed)) = engine.place(&other_req()).map(|_| ()) else {
        panic!(
            "genuine 3/3 sibling overload when A writes after TTL reload must stay closed at 2/3"
        );
    };
    engine.give_up(closed, ReleaseReason::Abandoned);
    drop((a, b_prior));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_non_overlapping_sibling_send_closes_finite_in_flight_band_after_load_panic() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let mut doc = holding(
        stock("round_robin"),
        1,
        json!({
            "single": [{
                "limit": 4,
                "metrics": [{ "name": "sent.requests" }],
            }]
        }),
        8,
    );
    let mut other = doc.admissions["batch"].clone();
    other.load_limits = serde_json::from_value(json!({
        "single": [
            {
                "limit": 4,
                "metrics": [
                    { "name": "sent.requests" },
                    { "name": "candidate.in_flight" },
                ],
            },
            {
                "limit": "load.max_running",
                "metrics": [{ "name": "candidate.in_flight" }],
            }
        ]
    }))
    .expect("sibling B limits");
    doc.admissions.insert("other".to_owned(), other);
    let mut binding = doc.bindings[0].clone();
    binding.matcher.model = "other-model".to_owned();
    binding.admission = Some("other".to_owned());
    doc.bindings.insert(0, binding);

    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("validates spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(Arc::clone(&list));
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff B and retain one unsent B booking; book A on the same worker.
    let b_unsent = engine
        .place(&other_req())
        .expect("B retains one unsent booking");
    let mut a = place_now(engine, &members).expect("A books on shared worker");

    let armed = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let armed_in = Arc::clone(&armed);
    let reads_in = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        if armed_in.load(SeqCst) && reads_in.fetch_add(1, SeqCst) == 1 {
            panic_any("worker load panic on unbounded load.max_running rule");
        }
    });

    let armed_hook = Arc::clone(&armed);
    at_the_before_credit(move || {
        engine.sweep(Instant::now());
        armed_hook.store(true, SeqCst);
    });
    a.sent(Side::Single);
    armed.store(false, SeqCst);

    let Err(Unplaced::Held(closed)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("non-overlapping sibling send must close finite candidate.in_flight band after load panic");
    };
    engine.give_up(closed, ReleaseReason::Abandoned);

    engine.sweep(Instant::now());
    let reopened = engine
        .place(&other_req())
        .expect("sibling B reopens after load panic heals on sweep");
    drop((a, b_unsent, reopened));
    assert_eq!(list[0].load(), 0);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_finite_ttl_reload_during_dispatch_republishes_has_capacity_room() {
    let cap_ttl_spec = |generation: u64, ttl_ms: u32| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "profiles": {
                "default": {
                    "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                    "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": "missing-as-zero" } }],
                    "pick": "best",
                    "sent_ttl_ms": ttl_ms,
                }
            },
            "admissions": {
                "batch": {
                    "load_limits": {
                        "single": [{
                            "limit": 3,
                            "metrics": [
                                { "name": "sent.requests" },
                                { "name": "request.max_output_tokens" },
                            ],
                        }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                    },
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }],
        }))
        .expect("valid has-capacity finite-TTL spec")
    };

    for (ttl2, before_epoch) in [(60_000, false), (30_000, false), (60_000, true)] {
        let engine = hosted(&cap_ttl_spec(1, 60_000));
        let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
        let req = |max_output_tokens: u32| PlaceRequest {
            max_output_tokens,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        };

        let mut a = engine.place(&req(0)).expect("A books in gen 1");
        let gen2 = cap_ttl_spec(2, ttl2);
        let hook_completed = Arc::new(AtomicBool::new(false));
        let hook_done = Arc::clone(&hook_completed);
        let reload_and_staff = move || {
            engine.apply(validated(&gen2)).expect("applies gen 2");
            let probe = engine.place(&PlaceRequest {
                max_output_tokens: 2,
                ..request(-100, 0, None, WorkerLists::Single(members.lent()))
            });
            assert!(
                matches!(
                    probe,
                    Err(Unplaced::Shed {
                        reason: ShedReason::Saturated,
                        ..
                    })
                ),
                "ttl2={ttl2} before_epoch={before_epoch}: probe must staff gen 2 and shed before A retires: {probe:?}"
            );
            hook_done.store(true, SeqCst);
        };
        if before_epoch {
            at_the_after_credit_write(reload_and_staff);
        } else {
            at_the_credit(reload_and_staff);
        }
        a.sent(Side::Single);
        assert!(
            hook_completed.load(SeqCst),
            "ttl2={ttl2} before_epoch={before_epoch}: reload hook must complete without panicking"
        );
        assert_eq!(engine.in_force().spec.generation(), 2);
        assert_eq!(engine.unheard(), 0);

        let fits = engine.place(&req(1)).unwrap_or_else(|err| {
            panic!(
                "ttl2={ttl2} before_epoch={before_epoch}: one-token output cap reaches 2/3 and must fit without waiting for a sweep: {err:?}"
            )
        });
        drop(fits);

        let full = engine.place(&req(2));
        assert!(
            matches!(
                full,
                Err(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "ttl2={ttl2} before_epoch={before_epoch}: two-token output cap reaches 3/3 and must still shed: {full:?}"
        );
        drop(a);
        assert_eq!(record_count(engine), 0);
    }
}

#[test]
fn a_room_publication_load_panic_closes_a_newly_staffed_siblings_queue() {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let two_spec = |generation: u64| {
        let mut doc = single_spec(generation, 1);
        let mut other = doc.admissions["batch"].clone();
        other.load_limits = serde_json::from_value(json!({
            "single": [{
                "limit": 8,
                "metrics": [
                    { "name": "sent.requests" },
                    { "name": "candidate.in_flight" },
                    { "name": "request.max_output_tokens" },
                ],
            }]
        }))
        .expect("sibling B limits");
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };
    let validate = |generation: u64| {
        AppliedSpec::validate_in(&two_spec(generation), &catalog, &[])
            .expect("validates two-admission spec")
    };

    // Part 1: panic on the second load read during publish_request_room must close sibling B's queue.
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(validate(1))));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(Arc::clone(&list));
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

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

    engine.apply(validate(2)).expect("applies gen 2");
    drop(engine.place(&other_req()).expect("gen 2 staffs B at 0/8"));
    let Err(Unplaced::Held(probe_a)) = place_now(engine, &members).map(|_| ()) else {
        panic!("gen 2 staffs A closed at 1/1 behind gen 1's booking");
    };
    engine.give_up(probe_a, ReleaseReason::Abandoned);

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
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };

    let armed = Arc::new(AtomicBool::new(true));
    let reads = Arc::new(AtomicUsize::new(0));
    let armed_cb = Arc::clone(&armed);
    let reads_cb = Arc::clone(&reads);
    let _hook = on_worker_load(move |_| {
        if armed_cb.load(SeqCst) && reads_cb.fetch_add(1, SeqCst) == 1 {
            panic_any("worker load panic during room publication");
        }
    });
    engine.told_in_line(&replaced, &lent, Said::Dispatched(dispatch, Instant::now()));
    armed.store(false, SeqCst);
    assert_eq!(
        reads.load(SeqCst),
        2,
        "threshold read succeeds and room-publication read panics"
    );

    let Err(Unplaced::Held(held_b)) = engine.place(&other_req()).map(|_| ()) else {
        panic!("room-publication load panic must close newly staffed sibling B's queue");
    };
    engine.give_up(held_b, ReleaseReason::Abandoned);

    let done = Outcome {
        served: target.id,
        ..Outcome::reported(200, TransportClass::Ok)
    };
    engine.told_in_line(&replaced, &lent, Said::Completed(done));
    engine.sweep(Instant::now());
    drop(
        engine
            .place(&other_req())
            .expect("B reopens after load panic heals on sweep"),
    );
    assert_eq!(record_count(engine), 0);

    // Part 2: panic payload destructor re-entering sweep must see closed marks and unlocked room_lock.
    struct ReenterOnDrop {
        engine: &'static InProcess,
        other_members: &'static PublishedList,
        armed: Arc<AtomicBool>,
        saw_closed: Arc<AtomicBool>,
        reentered: Arc<AtomicBool>,
    }
    impl Drop for ReenterOnDrop {
        fn drop(&mut self) {
            self.armed.store(false, SeqCst);
            let req = PlaceRequest {
                model: "other-model",
                ..request(
                    -100,
                    0,
                    None,
                    WorkerLists::Single(self.other_members.lent()),
                )
            };
            if let Err(Unplaced::Held(ticket)) = self.engine.place(&req) {
                self.saw_closed.store(true, SeqCst);
                self.engine.give_up(ticket, ReleaseReason::Abandoned);
            }
            self.engine.sweep(Instant::now());
            self.reentered.store(true, SeqCst);
        }
    }

    let saw_closed = Arc::new(AtomicBool::new(false));
    let reentered = Arc::new(AtomicBool::new(false));
    let saw_closed_bg = Arc::clone(&saw_closed);
    let reentered_bg = Arc::clone(&reentered);
    let gen1_spec = validate(1);
    let gen2_spec = validate(2);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let engine2: &'static InProcess = Box::leak(Box::new(InProcess::new(gen1_spec)));
        let list2 = pool(1);
        let members2 = PublishedList::new(Arc::clone(&list2));
        let other_members2: &'static PublishedList = Box::leak(Box::new(PublishedList::new(list2)));
        let other_req2 = || PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(other_members2.lent()))
        };
        let mut asks2 = Asks::of(stated(), Some(&members2));
        asks2.request.facts.priority = -100;
        let outcome2 = decided(engine2, &asks2);
        let lease2 = outcome2.lease.expect("a lease").lease;
        let target2 = *outcome2
            .decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .expect("a target");
        let replaced2 = engine2.in_force();
        engine2.apply(gen2_spec).expect("applies gen 2");
        drop(engine2.place(&other_req2()).expect("gen 2 staffs B at 0/8"));
        let Err(Unplaced::Held(probe_a2)) = place_now(engine2, &members2).map(|_| ()) else {
            panic!("gen 2 staffs A closed at 1/1 behind gen 1's booking");
        };
        engine2.give_up(probe_a2, ReleaseReason::Abandoned);

        let lent2 = HeldDecision {
            decision: &outcome2.decision,
            lease: &lease2,
            index: 0,
            target: &target2,
            decode: HeldDecode {
                session: lease2.session,
                tokens: lease2.tokens,
                chars: lease2.chars,
                bytes: lease2.bytes,
                chosen: false,
            },
        };
        let armed2 = Arc::new(AtomicBool::new(true));
        let reads2 = Arc::new(AtomicUsize::new(0));
        let armed2_cb = Arc::clone(&armed2);
        let reads2_cb = Arc::clone(&reads2);
        let _hook2 = on_worker_load(move |_| {
            if armed2_cb.load(SeqCst) && reads2_cb.fetch_add(1, SeqCst) == 1 {
                panic_any(ReenterOnDrop {
                    engine: engine2,
                    other_members: other_members2,
                    armed: Arc::clone(&armed2_cb),
                    saw_closed: Arc::clone(&saw_closed_bg),
                    reentered: Arc::clone(&reentered_bg),
                });
            }
        });
        engine2.told_in_line(
            &replaced2,
            &lent2,
            Said::Dispatched(dispatch, Instant::now()),
        );
        let done2 = Outcome {
            served: target2.id,
            ..Outcome::reported(200, TransportClass::Ok)
        };
        engine2.told_in_line(&replaced2, &lent2, Said::Completed(done2));
        drop(
            engine2
                .place(&other_req2())
                .expect("B reopens after re-entrant sweep heals panic"),
        );
        assert_eq!(record_count(engine2), 0);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("re-entrant sweep during room-publication panic payload drop must not deadlock");
    assert!(
        saw_closed.load(SeqCst),
        "queue must already be closed before panic payload drops"
    );
    assert!(
        reentered.load(SeqCst),
        "panic payload drop must re-enter sweep cleanly"
    );
}

#[test]
fn a_reused_credit_sequence_after_forget_and_rejoin_does_not_suppress_sibling_dispatch() {
    use crate::tracking::{Membership, Outcome, TransportClass};

    let two_spec = {
        let mut doc = single_spec(1, 10);
        let mut other = doc.admissions["batch"].clone();
        other.load_limits = serde_json::from_value(json!({
            "single": [{
                "limit": 1,
                "metrics": [{ "name": "sent.requests" }],
            }]
        }))
        .expect("sibling B limit 1");
        doc.admissions.insert("other".to_owned(), other);
        let mut binding = doc.bindings[0].clone();
        binding.matcher.model = "other-model".to_owned();
        binding.admission = Some("other".to_owned());
        doc.bindings.insert(0, binding);
        doc
    };

    let engine = hosted(&two_spec);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = PublishedList::new(list);
    let other_req = || PlaceRequest {
        model: "other-model",
        ..request(-100, 0, None, WorkerLists::Single(other_members.lent()))
    };

    // Staff B and A on the same cached worker lists.
    drop(engine.place(&other_req()).expect("B staffs at 0/1"));
    let mut a1 = place_now(engine, &members).expect("A places first request");
    let worker_id = a1.id();
    a1.sent(Side::Single);
    a1.ended(
        Side::Single,
        Outcome {
            served: worker_id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
    );
    drop(a1);

    // Sweep so B records 0 flying requests and credit_seq = 1 on the old RankCredit row.
    engine.sweep(Instant::now());

    // Forget and rejoin the worker while reusing the same cached PublishedLists.
    engine.on_membership(&Membership::Removed(worker_id));
    engine.on_membership(&Membership::Added(worker_id));

    // A's next dispatch creates a fresh RankCredit row whose write sequence starts at 1 again.
    let mut a2 = place_now(engine, &members).expect("A places second request");
    a2.sent(Side::Single);

    let b = engine.place(&other_req());
    assert!(
        matches!(b, Err(Unplaced::Held(_))),
        "reused credit sequence after forget/rejoin must not suppress sibling dispatch on B: {b:?}"
    );
    if let Err(Unplaced::Held(ticket)) = b {
        engine.give_up(ticket, ReleaseReason::Abandoned);
    }
    a2.ended(
        Side::Single,
        Outcome {
            served: worker_id,
            ..Outcome::reported(200, TransportClass::Ok)
        },
    );
    drop(a2);
    assert_eq!(record_count(engine), 0);
}

#[tokio::test]
async fn cancelling_sibling_booking_during_nonzero_token_dispatch_wakes_waiting_ticket() {
    let spec = {
        let mut doc = single_spec(1, 3);
        doc.admissions.get_mut("batch").expect("batch").load_limits =
            serde_json::from_value(json!({
                "single": [{
                    "limit": 3,
                    "reopen_at_percent": 100,
                    "metrics": [{ "name": "sent.requests" }],
                }]
            }))
            .expect("limit 3 reopen 100");
        doc
    };

    let engine = hosted(&spec);
    let members = PublishedList::new(pool(1));
    let prompt = [1_u32; 64];
    let tok_req = || {
        let mut req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        req.prompt.tokens = Some(&prompt);
        req
    };

    let mut x = engine.place(&tok_req()).expect("X places at 1/3");
    x.sent(Side::Single);
    let mut a = engine.place(&tok_req()).expect("A books at 2/3");
    let b = engine.place(&tok_req()).expect("B books at 3/3");
    let Err(Unplaced::Held(ticket_c)) = engine.place(&tok_req()) else {
        panic!("C must wait at 3/3");
    };
    let mut turn_c = Box::pin(engine.turn(ticket_c));
    let mut cx = Context::from_waker(Waker::noop());
    assert_eq!(turn_c.as_mut().poll(&mut cx), Poll::Pending);

    let b_slot = Arc::new(parking_lot::Mutex::new(Some(b.kept())));
    let b_cancel = Arc::clone(&b_slot);
    at_the_credit(move || {
        drop(b_cancel.lock().take());
    });
    a.sent(Side::Single);

    assert_eq!(
        turn_c.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "cancelling B during A's dispatch must wake waiting ticket C without a sweep"
    );
    engine.give_up(ticket_c, ReleaseReason::Abandoned);
    drop(a);
    drop(x);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_finite_ttl_token_dispatch_during_sweep_keeps_genuine_overload_latched() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", "not-overloaded"],
                "pick": "round-robin",
                "sent_ttl_ms": 60_000,
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "sent.tokens" }],
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }],
    }))
    .expect("valid finite-TTL sent.tokens spec");

    let engine = hosted(&spec);
    let members = PublishedList::new(pool(1));
    const TWO_TOKENS: [u32; 2] = [1; 2];
    const ONE_TOKEN: [u32; 1] = [1; 1];
    let req_with = |tokens: &'static [u32]| {
        let mut req = request(-100, 0, None, WorkerLists::Single(members.lent()));
        req.prompt.tokens = Some(tokens);
        req
    };

    let mut a = engine.place(&req_with(&TWO_TOKENS)).expect("A books 2/3");

    let join_slot: Arc<Mutex<Option<std::thread::JoinHandle<()>>>> = Arc::new(Mutex::new(None));
    let join_in = Arc::clone(&join_slot);
    let hook_completed = Arc::new(AtomicBool::new(false));
    let hook_done = Arc::clone(&hook_completed);
    let drained_mid_add = Arc::new(AtomicBool::new(false));
    let drained_flag = Arc::clone(&drained_mid_add);
    at_the_sent_tally(move || {
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            engine.sweep(Instant::now());
            let _ = done_tx.send(());
        });
        started_rx.recv().expect("sweep thread started");
        if done_rx.recv_timeout(Duration::from_millis(50)).is_ok() {
            drained_flag.store(true, SeqCst);
        }
        *join_in.lock().expect("join slot") = Some(handle);
        hook_done.store(true, SeqCst);
    });
    a.sent(Side::Single);

    assert!(
        hook_completed.load(SeqCst),
        "tally publication hook must run during A's dispatch"
    );
    assert_eq!(engine.unheard(), 0);
    let handle = join_slot
        .lock()
        .expect("join slot")
        .take()
        .expect("sweep thread spawned");
    handle.join().expect("sweep thread finished");

    let b = engine
        .place(&req_with(&ONE_TOKEN))
        .expect("B books genuine 3/3 after A's dispatch and concurrent sweep");
    drop(b);
    engine.sweep(Instant::now());
    let c = engine.place(&req_with(&ONE_TOKEN));
    assert!(
        matches!(c, Err(Unplaced::Held(_))),
        "genuine 3/3 overload must stay latched at 2/3 under 50% reopening: {c:?}"
    );
    assert!(
        !drained_mid_add.load(SeqCst),
        "sweep must serialize with SentTally publication rather than draining tokens mid-add"
    );
    if let Err(Unplaced::Held(ticket)) = c {
        engine.give_up(ticket, ReleaseReason::Abandoned);
    }
    drop(a);
    assert_eq!(record_count(engine), 0);
}

#[test]
fn concurrent_bookings_across_shards_mark_worker_at_combined_limit() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["not-overloaded"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 6,
                        "metrics": [
                            { "name": "sent.requests", "multiplier": 2.0 },
                            { "name": "sent.tokens", "multiplier": 1.0 },
                        ],
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "batch" }],
    }))
    .expect("valid combined sent.requests + sent.tokens spec");

    let engine = hosted(&spec);
    let members = Arc::new(PublishedList::new(pool(1)));
    const ONE_TOKEN: [u32; 1] = [1];
    fn make_req(list: &PublishedList) -> PlaceRequest<'_> {
        let mut req = request(-100, 0, None, WorkerLists::Single(list.lent()));
        req.prompt.tokens = Some(&ONE_TOKEN);
        req
    }

    drop(engine.place(&make_req(&members)).expect("staffs worker"));
    engine.sweep(Instant::now());

    let members_b = Arc::clone(&members);
    let b_slot: Arc<Mutex<Option<Placement>>> = Arc::new(Mutex::new(None));
    let b_in = Arc::clone(&b_slot);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_done = Arc::clone(&hook_ran);
    at_the_tally_add(move || {
        let b = std::thread::spawn(move || {
            let mut req = request(-100, 0, None, WorkerLists::Single(members_b.lent()));
            req.prompt.tokens = Some(&ONE_TOKEN);
            engine
                .place(&req)
                .expect("B adds (1 req, 1 tok) on another shard while A is paused at 5/6")
                .kept()
        })
        .join()
        .expect("B thread finished");
        *b_in.lock().expect("b slot") = Some(b);
        hook_done.store(true, SeqCst);
    });

    let a = engine
        .place(&make_req(&members))
        .expect("A books (1 req, 1 tok)");
    assert!(hook_ran.load(SeqCst), "tally add hook must run");
    let b = b_slot.lock().expect("b slot").take().expect("B placed");

    let c = engine.place(&make_req(&members));
    assert!(
        matches!(c, Err(Unplaced::Held(_))),
        "concurrent bookings reaching 2*2 + 2 = 6/6 must mark worker overloaded: {c:?}"
    );
    if let Err(Unplaced::Held(ticket)) = c {
        engine.give_up(ticket, ReleaseReason::Abandoned);
    }
    drop((a, b));
    assert_eq!(record_count(engine), 0);
}

#[test]
fn a_superseded_row_dispatch_notification_after_remove_and_rejoin_does_not_latch_sibling() {
    use crate::tracking::Membership;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["not-overloaded"],
                "pick": "round-robin",
                "sent_ttl_ms": 60_000,
            }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [{ "name": "sent.requests" }],
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            },
            "other": {
                "load_limits": {
                    "single": [{
                        "limit": 2,
                        "reopen_at_percent": 25,
                        "metrics": [{ "name": "sent.requests" }],
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            },
        },
        "bindings": [
            { "match": { "model": "other-model" }, "profile": "default", "admission": "other" },
            { "match": { "model": "*" }, "profile": "default", "admission": "batch" },
        ],
    }))
    .expect("valid shared finite-TTL sibling spec");

    let engine = hosted(&spec);
    let list = pool(1);
    let id = worker_id(list[0].as_ref());
    let members = PublishedList::new(Arc::clone(&list));
    let other_members = Arc::new(PublishedList::new(list));
    fn other_req(list: &PublishedList) -> PlaceRequest<'_> {
        PlaceRequest {
            model: "other-model",
            ..request(-100, 0, None, WorkerLists::Single(list.lent()))
        }
    }

    drop(engine.place(&other_req(&other_members)).expect("staffs B"));
    let mut a = place_now(engine, &members).expect("A books on shared worker");

    let other_hook = Arc::clone(&other_members);
    let hook_completed = Arc::new(AtomicBool::new(false));
    let hook_done = Arc::clone(&hook_completed);
    at_the_after_credit_write(move || {
        engine.on_membership(&Membership::Removed(id));
        engine.on_membership(&Membership::Added(id));
        let mut b1 = engine
            .place(&other_req(&other_hook))
            .expect("B dispatches once on replacement row");
        b1.sent(Side::Single);
        drop(b1);
        engine.sweep(Instant::now());
        hook_done.store(true, SeqCst);
    });
    a.sent(Side::Single);

    assert!(
        hook_completed.load(SeqCst),
        "after-credit-write hook must complete"
    );
    assert_eq!(engine.unheard(), 0);

    engine.sweep(Instant::now());
    let b2 = engine
        .place(&other_req(&other_members))
        .expect("superseded old-row notification must be discarded so B stays open at 1/2");
    drop((a, b2));
    assert_eq!(record_count(engine), 0);
}
