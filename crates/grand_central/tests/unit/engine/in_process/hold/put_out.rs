//! A band that may put a placed request out, in a host's own process, from
//! the document to the refusal: a queue of an admission's scheduler says
//! `can_preempt`, an arrival of its bands that takes a ticket puts one
//! placed request of a lower band out, and the end of that request hands
//! its room to the ticket.

use std::{
    fmt,
    future::Future,
    num::NonZeroU16,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, OnceLock,
    },
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

use super::*;
use crate::{
    engine::{in_process::task::tests::reports, Preemptible, Refusal, WorkerId},
    tracking::Placement,
};

/// `document`, whose admission `batch` holds its bands in two queues: the
/// bands from -10 to -1, which may put a placed request of a lower band
/// out, and every band under them. Each keeps the size of the document's
/// one queue, which is the cap of both.
pub(super) fn putting_out(document: PolicySpec) -> PolicySpec {
    let scheduler = document.admissions["batch"].scheduler.as_ref();
    let size = scheduler.expect("a scheduler").queues[0].size;
    let right = json!({ "min": -10, "max": -1 });
    let queues = json!([
        { "priority": right, "size": size, "timeout_ms": 1000, "can_preempt": true },
        { "priority": { "max": -11 }, "size": size, "timeout_ms": 1000 },
    ]);
    queued(document, queues)
}

/// The engine of an admission whose load limit counts two requests, over
/// two workers of one send each, under entries that may put a request out
/// ([`putting_out`]): it holds `queue_size` tickets at the most.
fn engine_of_two(queue_size: u16) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, queue_size);
    hosted(&putting_out(document))
}

/// What the wait `wait` ends with, where its request was put out: `None`
/// while it was not. One poll, with a waker that wakes nobody.
fn put_out(wait: &Preemptible) -> Option<Unplaced> {
    let mut ended = pin!(wait.preempted());
    let mut cx = Context::from_waker(Waker::noop());
    match ended.as_mut().poll(&mut cx) {
        Poll::Ready(refusal) => Some(refusal),
        Poll::Pending => None,
    }
}

/// How many requests of the band -100 `engine` counted as put out by an
/// arrival of a band outside the contract's four: `None` while it counted
/// none, since a pair with such a band is told only where it counted.
fn counted_out(engine: &InProcess) -> Option<u64> {
    let mut count = None;
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    admitted.expect("an admission is on").put_outs(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.by.is_none() {
            count = Some(row.count);
        }
    });
    count
}

/// An arrival of a band whose queue says `can_preempt` finds the load limit
/// full: it takes a ticket, and the request of the lower band that was
/// placed last is put out. That request's wait ends with the refusal of its
/// own kind, under a hint of one second, and no byte of its answer may go.
/// The request placed first stands. Where the host ends the request put
/// out and lets its wait go, the arrival's ticket takes its turn in that
/// call: no report and no pass of the upkeep comes between.
#[tokio::test]
async fn an_arrival_with_the_right_puts_out_the_request_placed_last_and_takes_its_room() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (first, second) = (first.expect("room"), second.expect("room"));
    let first_wait = first_wait.expect("a band under the queue is listed");
    let second_wait = second_wait.expect("a band under the queue is listed");
    assert_eq!(counted_out(engine), None, "nobody was put out yet");

    let (arrival, own_wait) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert!(
        own_wait.is_none(),
        "a request that is not placed is listed nowhere"
    );
    assert!(
        put_out(&first_wait).is_none(),
        "the request placed first stands"
    );
    let refusal = put_out(&second_wait).expect("the request placed last is put out");
    let retry_after = NonZeroU16::new(1);
    assert_eq!(refusal.refusal(), Some(Refusal::Preempted { retry_after }));
    assert!(!second_wait.first_byte(), "no byte of its answer may go");
    assert_eq!(counted_out(engine), Some(1));
    assert_eq!(
        held(engine),
        (vec![2.0], 2),
        "its part stands until its host ends it"
    );

    // The host ends the request it was told to give up, then lets the wait
    // go: the room is handed to the ticket there.
    drop(second);
    drop(second_wait);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [2.0], "the turn booked the arrival's part");
    let (placed, wait) = place(-5, Some(ticket));
    let placed = placed.expect("its turn came");
    assert!(
        wait.is_none(),
        "no queue with the right lies over the arrival's band"
    );
    // One arrival, one request put out: the first stands to its first byte.
    assert!(put_out(&first_wait).is_none());
    assert!(first_wait.first_byte());
    drop((first, placed, first_wait));
}

/// An arrival puts a request out of a pool whose ceiling reads a step off
/// its decimal. Ten workers under a limit of 3 and a headroom of 20 percent
/// hold 24 requests, and the sum of their bounds reads 23.999999999999996.
/// The arrival lacks one request's room, and a placed request of one
/// serves: the use less its part fits the ceiling. A lack worked as a
/// difference reads a step over 1, which no request of one would serve.
#[test]
fn an_arrival_puts_a_request_out_of_a_pool_whose_sum_reads_a_step_under() {
    let load_limits = json!({
        "single": [{ "limit": 3, "metrics": [{ "name": "sent.requests" }], "headroom_percent": 20 }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(10));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let placed: Vec<_> = (0..24)
        .map(|_| {
            let (placed, wait) = place(-100);
            let wait = wait.expect("a band under the queue is listed");
            (placed.expect("under the ceiling of 24"), wait)
        })
        .collect();
    assert_eq!(counted_out(engine), None, "nobody was put out yet");
    let (arrival, _) = place(-5);
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "the pool is full: the arrival takes a ticket"
    );
    assert_eq!(counted_out(engine), Some(1), "a request of one serves");
    drop(placed);
}

/// An arrival puts out the one request whose end frees the whole pool.
/// Under a limit of 0.1 at 0.1 a token, an idle worker takes a request of
/// 40,960 tokens: a part over the whole ceiling books on a quiet pool. An
/// arrival of one token then lacks its room, and that request's end leaves
/// it: 4096.1 stands against 0.1 and the 4096 that the end frees. No side
/// of the test subtracts: the sum less the freed part reads a step over
/// 0.1, and would pass that request over.
#[test]
fn an_arrival_puts_out_the_one_request_that_holds_the_whole_pool() {
    let load_limits = json!({
        "single": [{ "limit": 0.1, "metrics": [{ "name": "sent.tokens", "multiplier": 0.1 }] }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(1));
    let ids = vec![7_u32; 40_960];
    let place = |priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, None, lists)
        };
        engine.preemptible(|| engine.place(&request))
    };
    let (large, wait) = place(-100, 40_960);
    let large = large.expect("a part over the whole ceiling, on a quiet pool");
    let wait = wait.expect("a band under the queue is listed");
    assert_eq!(counted_out(engine), None, "nobody was put out yet");
    let (arrival, _) = place(-5, 1);
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "the pool is full: the arrival takes a ticket"
    );
    assert_eq!(counted_out(engine), Some(1), "its end frees the pool");
    assert!(put_out(&wait).is_some(), "the request is put out");
    drop((large, wait));
}

/// An arrival over the whole ceiling puts nobody out whose end leaves the
/// load limit at its ceiling. One worker under a limit of 0.3 clears at 100
/// percent. Its report states three requests in its queue at 0.1 each, and
/// one token is booked at 0.1: the use is 0.4. An arrival of four tokens is
/// over the whole ceiling. The end of the one-token request would leave a
/// use of 0.3: at the mark, and at the ceiling, where the booking closes.
/// So that request stands.
#[test]
fn an_arrival_puts_nobody_out_whose_end_leaves_the_ceiling_reached() {
    let load_limits = json!({
        "single": [{
            "limit": 0.3,
            "metrics": [
                { "name": "load.queued", "multiplier": 0.1 },
                { "name": "sent.tokens", "multiplier": 0.1 },
            ],
            "reopen_at_percent": 100,
        }],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    // The worker's report, sampled now: it states `waiting` requests in its
    // queue.
    let report = |waiting: i32| {
        thread::sleep(Duration::from_millis(2));
        let sampled = Instant::now();
        let stated = list.iter().map(|worker| {
            let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
            load.sampled_at = Some(sampled);
            (worker.url().to_owned(), load)
        });
        let loads = LoadSnapshot::from_loads_for_test(stated.collect());
        engine.admitted_loads(&loads, sampled);
        thread::sleep(Duration::from_millis(2));
    };
    let ids = [7_u32; 4];
    let place = |priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, None, lists)
        };
        engine.preemptible(|| engine.place(&request))
    };
    // The first ask enters the worker in the load limits: a request of a
    // band that the admission holds none of, given up unsent.
    drop(place(0, 1).0.expect("a placement"));
    report(0);
    let (small, wait) = place(-100, 1);
    let small = small.expect("one token under a ceiling of three");
    let wait = wait.expect("a band under the queue is listed");
    report(3);
    let (arrival, _) = place(-5, 4);
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "the load limit is crossed: the arrival takes a ticket"
    );
    assert_eq!(
        counted_out(engine),
        None,
        "its end leaves the ceiling reached"
    );
    assert!(put_out(&wait).is_none(), "the request stands");
    drop((small, wait));
}

/// One request put out hands one room on, once, at the end of its
/// placement: whether its host lets the wait go ahead of that end or behind
/// it. Two tickets wait here, and one takes a turn. The load limit stands
/// crossed all along: it clears at a quarter of its ceiling, and one request
/// stays placed. So no pass gives a ticket a turn by the order's own rule.
#[tokio::test]
async fn a_request_put_out_hands_one_room_on_whichever_end_comes_first() {
    for wait_first in [false, true] {
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 25 }],
        });
        let document = holding(stock("round_robin"), 1, load_limits, 4);
        let engine = hosted(&putting_out(document));
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, ticket: Option<Ticket>| {
            let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
            engine.preemptible(|| engine.place(&request))
        };
        let (first, first_wait) = place(-100, None);
        let (second, second_wait) = place(-100, None);
        let (arrival, _) = place(-5, None);
        let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
        let (behind, _) = place(-5, None);
        let Err(Unplaced::Held(behind)) = behind.map(|_| ()) else {
            panic!("the load limit is full: the second arrival takes a ticket");
        };
        let second_wait = second_wait.expect("listed");
        assert!(
            put_out(&second_wait).is_some(),
            "the request placed last is put out"
        );
        assert_eq!(counted_out(engine), Some(1), "one request, for the first");

        if wait_first {
            // The wait goes first: the request's part still stands booked,
            // and nothing is handed on.
            drop(second_wait);
            assert_eq!(held(engine), (vec![2.0], 2));
            drop(second);
        } else {
            drop(second);
            assert_eq!(
                held(engine).0,
                [2.0],
                "the room went on at the placement's end"
            );
            drop(second_wait);
        }
        // One part left and one entered: the first ticket's turn came in
        // that call, and the ticket behind it waits on.
        assert_eq!(held(engine).0, [2.0], "{wait_first}");
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let (waits, _) = place(-5, Some(behind));
        assert!(
            matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
            "one room, handed on once: {wait_first}"
        );
        drop((first, first_wait));
    }
}

/// A pair of the contract's bands is told at zero where the arrival's queue
/// may put a request of the other band out, and no other pair is told
/// while nobody was put out.
#[test]
fn a_pair_of_named_bands_is_told_at_zero() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let queues = json!([
        { "priority": { "min": 0, "max": 0 }, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        { "priority": { "max": -1 }, "size": 4, "timeout_ms": 1000 },
    ]);
    let engine = hosted(&queued(document, queues));
    let in_force = engine.in_force();
    let admitted = in_force.spec.engine().admitted();
    let mut rows = Vec::new();
    let admitted = admitted.expect("an admission is on");
    admitted.put_outs(|row| rows.push((row.band, row.by, row.count)));
    assert_eq!(rows, [(Some(-100), Some(0), 0)]);
}

/// A request whose host placed it by the plain call took no wait: nobody
/// puts it out. The arrival takes its ticket and waits as any held request
/// does.
#[test]
fn a_request_whose_host_took_no_wait_is_never_put_out() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100).expect("room")).collect();
    let arrival = place(-5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None);
    assert_eq!(held(engine), (vec![2.0], 2));
    drop(fitted);
}

/// A request whose first byte went is put out by nobody, and neither is one
/// of the arrival's own queue: the arrival waits on its ticket.
#[test]
fn a_request_that_sent_its_first_byte_and_a_request_of_the_arrivals_queue_stand() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (sent, sent_wait) = place(-100);
    let sent_wait = sent_wait.expect("listed");
    assert!(sent_wait.first_byte(), "its first byte goes");
    // A request of the queue's own bands is listed nowhere: no queue with
    // the right lies over it.
    let (peer, peer_wait) = place(-5);
    assert!(peer_wait.is_none());
    let (arrival, _) = place(-5);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(put_out(&sent_wait).is_none());
    assert_eq!(counted_out(engine), None);
    drop((sent, peer, sent_wait));
}

/// A request that waited on a ticket is listed where it takes its turn up,
/// through the call that takes the wait: an arrival with the right puts it
/// out as it puts out a request that passed at once.
#[tokio::test]
async fn a_request_that_took_its_tickets_turn_up_may_be_put_out() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100, None)).collect();
    let (held_back, _) = place(-100, None);
    let Err(Unplaced::Held(ticket)) = held_back.map(|_| ()) else {
        panic!("the load limit is full: the request takes a ticket");
    };
    assert_eq!(counted_out(engine), None, "its band has no right");
    // Both requests that fit end, and the upkeep's pass gives the turn.
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (turned, turned_wait) = place(-100, Some(ticket));
    let turned = turned.expect("its turn came");
    let turned_wait = turned_wait.expect("listed where it takes its turn up");
    // The other place goes to a request whose host took no wait: the one
    // that took its turn up is the one listed request.
    let plain = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let plain = engine.place(&plain).expect("room");
    let (arrival, _) = place(-5, None);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&turned_wait).is_some(),
        "the request that took its turn up is put out"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((turned, plain, turned_wait));
}

/// The room of a request put out is not kept for the arrival: it goes to
/// the order's first ticket. And an arrival behind a ticket of its own band
/// puts nobody out: the room would go to that ticket.
#[tokio::test]
async fn an_arrival_behind_a_ticket_of_its_band_puts_nobody_out() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100, None)).collect();
    let (first, _) = place(-5, None);
    let Err(Unplaced::Held(first)) = first.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert_eq!(counted_out(engine), Some(1));
    // A second arrival of the band stands behind the first one's ticket.
    let (second, _) = place(-5, None);
    assert!(matches!(second.map(|_| ()), Err(Unplaced::Held(_))));
    assert_eq!(
        counted_out(engine),
        Some(1),
        "one request was put out, for the first"
    );
    // The request put out ends: the first ticket takes the room.
    let mut out = None;
    let mut stands = Vec::new();
    for (placement, wait) in fitted {
        let wait = wait.expect("listed");
        if put_out(&wait).is_some() {
            out = Some((placement, wait));
        } else {
            stands.push((placement, wait));
        }
    }
    let (placement, wait) = out.expect("one of the two was put out");
    drop(placement);
    drop(wait);
    assert_eq!(engine.turn(first).await, Turn::Now);
    drop(stands);
}

/// An arrival that the admission's cap refuses takes no ticket, and puts
/// nobody out, though its ticket would stand first: the look comes behind
/// a ticket's filing alone. The cap is one ticket here, and a request of a
/// band with no right holds it.
#[test]
fn an_arrival_that_the_cap_refuses_puts_nobody_out() {
    let engine = engine_of_two(1);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100)).collect();
    let (waits, _) = place(-100);
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "the cap's one ticket"
    );
    let (refused, _) = place(-5);
    let refused = refused.map(|_| ()).expect_err("the cap is reached");
    assert!(
        matches!(refused.refusal(), Some(Refusal::Full { .. })),
        "{refused:?}"
    );
    assert_eq!(
        counted_out(engine),
        None,
        "an arrival that takes no ticket puts nobody out"
    );
    for (_, wait) in &fitted {
        let wait = wait.as_ref().expect("listed");
        assert!(put_out(wait).is_none());
    }
    drop(fitted);
}

/// The engine of an admission over a pair's two roles, under entries that
/// may put a request out ([`putting_out`]): each prefill counts `prefills`
/// requests and each decode `decodes`, over two workers a side.
fn engine_of_pairs(prefills: u32, decodes: u32) -> &'static InProcess {
    let load_limits = json!({
        "prefill": [{ "limit": prefills, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": decodes, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    hosted(&putting_out(holding(presets, 1, load_limits, 8)))
}

/// A pair is listed once, by the part it books on both its pools, and it is
/// put out whole. An arrival that lacks room on the prefills' load limit
/// puts the pair placed last out. The pair's wait is one: its host ends the
/// request whole, and that end hands the room to the arrival's ticket.
#[tokio::test]
async fn a_pair_is_listed_once_and_put_out_whole() {
    // Two prefills of one send each, and two decodes of four.
    let engine = engine_of_pairs(1, 4);
    let sides = Sides::two();
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Pair(sides.lists()));
        engine.preemptible(|| engine.place(&request))
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (first, second) = (first.expect("room"), second.expect("room"));
    let first_wait = first_wait.expect("a pair under the queue is listed");
    let second_wait = second_wait.expect("a pair under the queue is listed");
    assert_eq!(held(engine), (vec![2.0, 2.0], 2));

    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the prefills' load limit is full: the arrival takes a ticket");
    };
    assert!(
        put_out(&first_wait).is_none(),
        "the pair placed first stands"
    );
    assert!(
        put_out(&second_wait).is_some(),
        "the pair placed last is put out"
    );
    assert_eq!(counted_out(engine), Some(1), "one pair, counted once");
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 2),
        "its part stands on both pools until its host ends it"
    );

    drop(second);
    drop(second_wait);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (placed, _) = place(-5, Some(ticket));
    let placed = placed.expect("its turn came");
    drop((first, placed, first_wait));
}

/// The part a pair is listed by answers for either of its pools: an arrival
/// that lacks room on the decodes' load limit alone puts the pair placed
/// last out too.
#[test]
fn a_listed_pair_answers_for_a_lack_on_its_decodes_pool() {
    // Two prefills of four sends each, and two decodes of one.
    let engine = engine_of_pairs(4, 1);
    let sides = Sides::two();
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Pair(sides.lists()));
        engine.preemptible(|| engine.place(&request))
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100)).collect();
    let (arrival, _) = place(-5);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    let waits = fitted
        .iter()
        .map(|(_, wait)| wait.as_ref().expect("listed"));
    let out: Vec<_> = waits.map(|wait| put_out(wait).is_some()).collect();
    assert_eq!(out, [false, true], "the pair placed last is put out");
    assert_eq!(counted_out(engine), Some(1));
    drop(fitted);
}

/// The word acts under `enforce` alone. Under `count-only` every request is
/// placed: none is listed, nobody is put out, and no pair of bands is told.
#[test]
fn under_count_only_the_word_lists_no_request() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let batch = document.admissions.get_mut("batch");
    let scheduler = batch.expect("the admission").scheduler.as_mut();
    let scheduler = scheduler.expect("a scheduler");
    scheduler.mode = serde_json::from_value(json!("count-only")).expect("a mode");
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let (placed, wait) = engine.preemptible(|| engine.place(&request));
    placed.expect("every request is placed");
    assert!(wait.is_none());
    assert_eq!(counted_out(engine), None);
}

/// A host that asks a controller hears no load report: a load limit that
/// reads one counts no worker there, and holds no request that states no
/// ticket. So it is under entries that may put a request out: an arrival
/// that does not fit there goes on with no ticket, and puts nobody out.
#[cfg(feature = "follower")]
#[test]
fn an_arrival_is_held_under_no_load_limit_whose_report_its_host_never_hears() {
    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    engine.asks_a_controller();
    let members = PublishedList::new(pool(2));
    for priority in [-100, -5] {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        let (placed, wait) = engine.preemptible(|| engine.place(&request));
        let _placed = placed.expect("no load limit holds it: its host hears no report");
        assert!(
            wait.is_none(),
            "a request that booked no part stands listed nowhere"
        );
    }
    assert_eq!(counted_out(engine), None);
}

/// The end of the side `side` of a request that the worker `served` took,
/// as its host says it.
fn ended_ok(side: Side, served: WorkerId) -> Outcome {
    Outcome {
        side,
        served,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

/// A listing ends where its placement ends, whatever its host does with
/// the wait: an arrival puts out no request whose placement is gone. The
/// wait of such a request never ends, and its first byte may go. The room
/// that the request left is taken here by one whose host takes no wait, so
/// the one listing an arrival could find is the one that ended.
#[test]
fn a_request_whose_placement_ended_is_put_out_by_nobody() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let plain = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = plain(-100).expect("room");
    let gone = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let (gone, wait) = engine.preemptible(|| engine.place(&gone));
    let wait = wait.expect("a band under the queue is listed");
    // Its host gives the request up, and keeps the wait.
    drop(gone.expect("room"));
    let third = plain(-100).expect("the room of the request that ended");
    let arrival = plain(-5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its placement is gone");
    assert!(put_out(&wait).is_none(), "its wait never ends");
    assert!(wait.first_byte(), "an ended listing passes the first byte");
    drop((first, third, wait));
}

/// So does the listing of a request that was sent, at the end its host
/// says: the upkeep's pass reads the load limit less that send, and a
/// request whose host takes no wait fills the room.
#[test]
fn a_sent_request_whose_end_was_said_is_put_out_by_nobody() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let plain = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = plain(-100).expect("room");
    let sent = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let (sent, wait) = engine.preemptible(|| engine.place(&sent));
    let (mut sent, wait) = (sent.expect("room"), wait.expect("listed"));
    sent.sent(Side::Single);
    let end = ended_ok(Side::Single, sent.id());
    sent.ended(Side::Single, end);
    engine.sweep(Instant::now());
    let third = plain(-100).expect("the room of the request that ended");
    let arrival = plain(-5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its request ended");
    assert!(put_out(&wait).is_none());
    assert!(wait.first_byte());
    drop((first, sent, third, wait));
}

/// A pair's listing ends at the first end of either of its sides: from
/// there the pair runs on, and nobody puts it out. Its prefill's room went
/// with that end, so an arrival that lacks room on the prefills' load limit
/// would free none by it. A pair whose host takes no wait fills that room
/// here, behind the upkeep's pass.
#[test]
fn a_pair_whose_prefill_ended_is_put_out_by_nobody() {
    // Two prefills of one send each, and two decodes of four.
    let engine = engine_of_pairs(1, 4);
    let sides = Sides::two();
    let plain = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Pair(sides.lists()));
        engine.place(&request)
    };
    let first = plain(-100).expect("room");
    let listed = request(-100, 0, None, WorkerLists::Pair(sides.lists()));
    let (listed, wait) = engine.preemptible(|| engine.place(&listed));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    let end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, end);
    engine.sweep(Instant::now());
    let third = plain(-100).expect("the room of the prefill that ended");
    let arrival = plain(-5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its prefill ended");
    assert!(put_out(&wait).is_none());
    assert!(wait.first_byte(), "an ended listing passes the first byte");
    drop((first, listed, third, wait));
}

/// A request that was sent stands in its worker's sums until a report or
/// the upkeep's pass restates the worker. Where such a request is put out,
/// the end of its placement restates its own worker first, and hands its
/// room on in that call: the ticket's one booking is judged by sums that
/// read the request no more. The ticket's request is placed at once, with
/// no report and no pass of the upkeep between. A pass ahead of that end
/// changes nothing: the request still runs, and its send stands.
#[test]
fn a_sent_request_put_out_hands_its_room_on_at_its_end() {
    for sweeps_first in [false, true] {
        let engine = engine_of_two(4);
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, ticket: Option<Ticket>| {
            let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
            engine.preemptible(|| engine.place(&request))
        };
        let (first, first_wait) = place(-100, None);
        let (second, second_wait) = place(-100, None);
        let (mut first, mut second) = (first.expect("room"), second.expect("room"));
        first.sent(Side::Single);
        second.sent(Side::Single);
        assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
        let (arrival, _) = place(-5, None);
        let Err(Unplaced::Held(mut ticket)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
        let second_wait = second_wait.expect("listed");
        assert!(
            put_out(&second_wait).is_some(),
            "the request placed last is put out"
        );
        if sweeps_first {
            engine.sweep(Instant::now());
            assert_eq!(held(engine).0, [2.0], "both sends stand: neither ended");
            let (waits, _) = place(-5, Some(ticket));
            let Err(Unplaced::Held(still)) = waits.map(|_| ()) else {
                panic!("no room went on yet");
            };
            ticket = still;
        }
        // Its host ends its call to the worker, and ends the placement.
        drop(second);
        assert_eq!(
            held(engine).0,
            [2.0],
            "the send that stays, and the turn's booking: {sweeps_first}"
        );
        let (placed, _) = place(-5, Some(ticket));
        let placed = placed.expect("the ticket's turn came in that call");
        assert_eq!(held(engine), (vec![2.0], 1), "one left, and one entered");
        drop(second_wait);
        engine.sweep(Instant::now());
        assert_eq!(held(engine).0, [2.0], "the upkeep's pass reads the same");
        drop((first, first_wait, placed));
    }
}

/// The end of a request that was put out restates that request's own
/// worker, and no other: a send that ended on another worker stands in the
/// sums until a report or the upkeep's pass, as it does where nobody is put
/// out. Two requests are sent here, and one is put out. The other ends
/// first, by its own word, and its send stands. The end of the request put
/// out frees its own room alone, which the ticket takes. The upkeep's pass
/// then reads the other send no more.
#[test]
fn the_end_of_a_request_put_out_restates_its_own_worker_and_no_other() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // The request that stands ends by its own word: nobody put it out, so
    // its send waits in its worker's sums for a restate.
    let end = ended_ok(Side::Single, first.id());
    first.ended(Side::Single, end);
    assert_eq!(held(engine), (vec![2.0], 0), "an end restates nothing");
    // The request put out ends: its own worker is restated, and no other.
    drop(second);
    let (placed, _) = place(-5, Some(ticket));
    let placed = placed.expect("the ticket's turn came in that call");
    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "the other worker's ended send, and the ticket's part"
    );
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine),
        (vec![1.0], 1),
        "the upkeep reads the ended send no more"
    );
    drop((first, first_wait, second_wait, placed));
}

/// A picker that names every worker the filters keep, in the list's order,
/// and runs the engine's upkeep from inside each completion it hears: a
/// refresh of the load limits' sums in the middle of a lease's last word.
struct SweepsAtAnEnd(Arc<OnceLock<&'static InProcess>>);

impl fmt::Debug for SweepsAtAnEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SweepsAtAnEnd")
    }
}

impl Lifecycle for SweepsAtAnEnd {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        if let Some(engine) = self.0.get() {
            engine.sweep(Instant::now());
        }
    }
}

impl Picker for SweepsAtAnEnd {
    fn name(&self) -> &'static str {
        "sweeps-at-an-end"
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
        push_drawn(candidates, kept, out);
    }
}

/// The engine of an admission whose load limit counts two requests, over
/// two workers of one send each, under queues that may put a request out
/// and a picker that runs the upkeep inside each completion
/// ([`SweepsAtAnEnd`]).
fn engine_sweeping_at_an_end() -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    for profile in document.profiles.values_mut() {
        profile.pick = "sweeps-at-an-end".into();
    }
    let stands = Arc::new(OnceLock::new());
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let lent = Arc::clone(&stands);
    let added = catalog.picker("sweeps-at-an-end", move || {
        Box::new(SweepsAtAnEnd(Arc::clone(&lent)))
    });
    added.expect("a free name");
    let document = putting_out(holding(document, 1, load_limits, 4));
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )));
    assert!(stands.set(engine).is_ok(), "set once");
    engine
}

/// A refresh of the sums may land inside the last word of a request that
/// was sent and put out: behind the count of its send's end. The refresh
/// gives the room to the first ticket by the order's own rule. The hand-on
/// behind the word restates the worker once more and finds the room taken:
/// its one booking is tried against every sum, so the ticket behind waits
/// on. A booking made in the place of the part that left took the room a
/// second time here.
#[tokio::test]
async fn a_refresh_inside_a_sent_requests_end_hands_its_room_on_once() {
    let engine = engine_sweeping_at_an_end();
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let (behind, _) = place(-5, None);
    let Err(Unplaced::Held(behind)) = behind.map(|_| ()) else {
        panic!("the load limit is full: the second arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // Its host says the end of the request it gave up, and the picker's
    // upkeep runs inside that word.
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(held(engine).0, [2.0], "one request left, and one entered");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (waits, _) = place(-5, Some(behind));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "one room, handed on once"
    );
    drop((first, first_wait, second, second_wait));
}

/// A picker that names every worker the filters keep, in the list's order,
/// and tells the engine a load snapshot from inside each completion it
/// hears, as a host that reads its load monitor's channel itself tells one
/// ([`InProcess::reported`]): a report that restates a worker's part of
/// the load limits' sums in the middle of a lease's last word.
struct ReportsAtAnEnd {
    stands: Arc<OnceLock<&'static InProcess>>,
    loads: Arc<LoadSnapshot>,
}

impl fmt::Debug for ReportsAtAnEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReportsAtAnEnd")
    }
}

impl Lifecycle for ReportsAtAnEnd {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        if let Some(engine) = self.stands.get() {
            engine.reported(&self.loads, Instant::now());
        }
    }
}

impl Picker for ReportsAtAnEnd {
    fn name(&self) -> &'static str {
        "reports-at-an-end"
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
        push_drawn(candidates, kept, out);
    }
}

/// The engine of [`engine_sweeping_at_an_end`]'s document under a picker
/// that tells the engine `loads` inside each completion
/// ([`ReportsAtAnEnd`]).
fn engine_reporting_at_an_end(loads: &Arc<LoadSnapshot>) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    for profile in document.profiles.values_mut() {
        profile.pick = "reports-at-an-end".into();
    }
    let stands = Arc::new(OnceLock::new());
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let (lent, told) = (Arc::clone(&stands), Arc::clone(loads));
    let added = catalog.picker("reports-at-an-end", move || {
        let (stands, loads) = (Arc::clone(&lent), Arc::clone(&told));
        Box::new(ReportsAtAnEnd { stands, loads })
    });
    added.expect("a free name");
    let document = putting_out(holding(document, 1, load_limits, 4));
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )));
    assert!(stands.set(engine).is_ok(), "set once");
    engine
}

/// A report may land inside the last word of a request that was sent and
/// put out, as the upkeep's pass may
/// ([`a_refresh_inside_a_sent_requests_end_hands_its_room_on_once`]): a host
/// that reads its load monitor's channel itself tells the engine a snapshot
/// behind the count of that send's end. The report restates the request's
/// worker with no send of it, and wakes the tickets on the sums it left:
/// the first ticket takes the room by the order's own rule. The hand-on
/// behind the word finds the room taken, since its one booking is tried
/// against every sum, and the ticket behind it waits on. A booking made in
/// the place of the part that left took the room a second time here.
#[tokio::test]
async fn a_report_inside_a_sent_requests_end_hands_its_room_on_once() {
    // One report a worker of the two: the engine reads each for the first
    // time inside the end, so the snapshot restates both.
    let loads = LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect());
    let engine = engine_reporting_at_an_end(&loads);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let (behind, _) = place(-5, None);
    let Err(Unplaced::Held(behind)) = behind.map(|_| ()) else {
        panic!("the load limit is full: the second arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // Its host says the end of the request it gave up, and the picker
    // tells the engine the snapshot inside that word.
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(
        held(engine).0,
        [2.0],
        "the send that stays, and the one turn's booking"
    );
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (waits, _) = place(-5, Some(behind));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "one room, handed on once"
    );
    drop((first, first_wait, second, second_wait));
}

/// A report may land ahead of the end of a request that was sent and put
/// out, sampled behind its send. The worker states the send itself from
/// there, so the engine's own count lets it go, and the request's part
/// leaves the sums before its host says its end. The tickets that wait
/// take that room at the report, by the load limits' own rule. The end of
/// the placement then finds no part of the request in the sums: a ticket
/// booked in its place would take a room that went already. Two requests
/// are sent here, and one snapshot states both workers behind the sends.
/// Two tickets take the two rooms at the report, and the third waits on
/// across the end of the request put out and the upkeep's pass behind it.
#[tokio::test]
async fn a_report_ahead_of_a_sent_requests_end_hands_its_room_on_once() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let held_back = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full: {other:?}"),
    };
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
    // Three arrivals with the right take tickets, and the first of them
    // puts the request placed last out.
    let one = held_back(place(-5, None).0);
    let two = held_back(place(-5, None).0);
    let three = held_back(place(-5, None).0);
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // One report a worker, sampled behind both sends: each worker states
    // its send itself from here, and the engine's count lets both go.
    let loads = LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect());
    engine.reported(&loads, Instant::now());
    assert_eq!(
        held(engine).0,
        [2.0],
        "the two rooms the report opened, each booked by a ticket's turn"
    );
    assert_eq!(engine.turn(one).await, Turn::Now);
    assert_eq!(engine.turn(two).await, Turn::Now);
    // Its host says the end of the request it gave up. No part of that
    // request stands in the sums, so no room goes on in its place.
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(
        held(engine).0,
        [2.0],
        "the request's part left with the report: its end frees no room"
    );
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [2.0], "nor does the upkeep's pass find one");
    let (waits, _) = place(-5, Some(three));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "the third ticket waits on"
    );
    drop((first, first_wait, second, second_wait));
}

/// Says its name on a channel where it is dropped. Each thread of
/// [`a_report_the_upkeep_and_a_victims_end_at_once_all_end`] holds one, so
/// its end reaches the case by a panic too.
struct SaysItsEnd(mpsc::Sender<&'static str>, &'static str);

impl Drop for SaysItsEnd {
    fn drop(&mut self) {
        // The case may have given its wait up: nobody hears the name then.
        let _unheard = self.0.send(self.1);
    }
}

/// One report a worker of the two, sampled where it is made.
fn sampled_now() -> Arc<LoadSnapshot> {
    LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect())
}

/// One round of [`a_report_the_upkeep_and_a_victims_end_at_once_all_end`],
/// on the thread that runs them. Two requests are placed and sent. An
/// arrival with the right finds the load limit full, takes a ticket and
/// puts the request placed last out. That request's host ends it, and the
/// arrival is placed on its ticket.
///
/// A request that finds no room asks on its ticket until it is placed. A
/// request judged while a worker is restated may read that worker's sends
/// twice for a moment, and an arrival's one look may then find nobody to
/// put out. The request placed last then ends as any request does, and a
/// pass of the upkeep frees its room. A report sampled anew may also let a
/// send go ahead of the arrival, or read an ended send as one in flight.
///
/// Where `exact`, no report lets a send go. The arrival then always takes
/// a ticket, and the load limit of two reads no more than two behind its
/// placement. Elsewhere the round reads no sum.
///
/// The round says each of its steps to `stood`, and each answer that held
/// a request of it. Each such word wakes the two loops for a turn.
fn a_victim_ends(
    engine: &'static InProcess,
    members: &PublishedList,
    exact: bool,
    round: usize,
    stood: &Stood,
) {
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    // A request of the band `priority` enters, on `ticket` where it holds
    // one: where it is held, it asks again until its turn has come.
    let enters = |priority: i32, mut ticket: Option<Ticket>| loop {
        match place(priority, ticket.take()) {
            (Ok(placed), wait) => break (placed, wait),
            (Err(Unplaced::Held(again)), _) => {
                stood.asks_again();
                ticket = Some(again);
                thread::yield_now();
            }
            (Err(refused), _) => {
                panic!("round {round}, exact {exact}: the band {priority} is refused: {refused:?}")
            }
        }
    };
    // The round's own pass: what the round before ended leaves the sums.
    stood.at(round, 0);
    engine.sweep(Instant::now());
    stood.at(round, 1);
    let (mut first, first_wait) = enters(-100, None);
    stood.at(round, 2);
    let (mut second, second_wait) = enters(-100, None);
    stood.at(round, 3);
    first.sent(Side::Single);
    second.sent(Side::Single);
    stood.at(round, 4);
    let looked = place(-5, None).0;
    stood.at(round, 5);
    let arrival = match looked {
        // A report let a send go ahead of the arrival: nobody is put out.
        Ok(placed) if !exact => {
            drop(second);
            placed
        }
        Ok(_) => panic!("round {round}: both sends stand, and the arrival found room"),
        Err(Unplaced::Held(ticket)) => {
            // Its host ends the request placed last: the one the arrival
            // put out, where its look found one.
            drop(second);
            stood.at(round, 6);
            enters(-5, Some(ticket)).0
        }
        Err(refused) => panic!("round {round}, exact {exact}: the arrival is refused: {refused:?}"),
    };
    stood.at(round, 7);
    if exact {
        let used = held(engine).0;
        assert!(
            used.iter().all(|&read| read <= 2.0),
            "round {round}: the load limit of two reads {used:?}"
        );
    }
    drop((first, first_wait, second_wait, arrival));
}

/// The steps of one round ([`a_victim_ends`]), as its thread says them.
const STEPS: [&str; 8] = [
    "the round's own pass of the upkeep",
    "the first request's enter",
    "the second request's enter",
    "the two sends",
    "the arrival's look",
    "the end of the request placed last",
    "the arrival's ask on its ticket",
    "the round's last reads and drops",
];

/// Where the three threads stand: the round of the rounds' thread and the
/// step of it, how many answers held a request of its rounds so far, and
/// how many turns each loop made. Each thread writes its own word, and the
/// case reads them where its wait runs out.
///
/// It is the loops' pace too. Each step of the rounds, and each answer
/// that held a request of them, adds to one count and wakes the two loops.
/// A loop takes one turn where that count moved since its last look, and
/// parks where it stands ([`Self::stepped`]).
#[derive(Default)]
struct Stood {
    /// The round, over the step's number in the low eight bits.
    at: AtomicUsize,
    held: AtomicUsize,
    /// The reports' tellings and the upkeep's passes so far.
    told: AtomicUsize,
    swept: AtomicUsize,
    /// How many steps the rounds made so far, an answer that held a request
    /// counted as one.
    steps: AtomicUsize,
    /// The two loops' threads, which a step wakes.
    loops: OnceLock<[thread::Thread; 2]>,
}

/// One read of [`Stood`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct StoodAt {
    round: usize,
    step: &'static str,
    held: usize,
    told: usize,
    swept: usize,
}

impl Stood {
    /// The rounds' thread enters `step` of `round`, and wakes the two loops.
    fn at(&self, round: usize, step: usize) {
        self.at.store(round << 8 | step, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.wake_loops();
    }

    /// An answer held a request of the rounds, which asks again: the two
    /// loops are woken for it too, since a held request's turn comes with
    /// a report or a pass of the upkeep.
    fn asks_again(&self) {
        self.held.fetch_add(1, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.wake_loops();
    }

    /// Wakes the two loops, once they are named.
    fn wake_loops(&self) {
        for woken in self.loops.get().into_iter().flatten() {
            woken.unpark();
        }
    }

    /// Whether the rounds made a step since the loop that asks last looked:
    /// `seen` is that loop's own read of the count.
    fn stepped(&self, seen: &mut usize) -> bool {
        let steps = self.steps.load(Ordering::Relaxed);
        let came = steps != *seen;
        *seen = steps;
        came
    }

    fn read(&self) -> StoodAt {
        let at = self.at.load(Ordering::Relaxed);
        StoodAt {
            round: at >> 8,
            step: STEPS.get(at & 0xff).copied().unwrap_or("no step"),
            held: self.held.load(Ordering::Relaxed),
            told: self.told.load(Ordering::Relaxed),
            swept: self.swept.load(Ordering::Relaxed),
        }
    }
}

impl fmt::Display for StoodAt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            round,
            step,
            held,
            told,
            swept,
        } = self;
        write!(
            f,
            "round {round} at {step}, behind {held} held answers, {told} tellings of the \
             reports' loop and {swept} passes of the upkeep's"
        )
    }
}

/// What the engine holds, for the text of a wait that ran out: the load
/// limit's sums, how many requests book a part, the rooms owed, and the
/// file of tickets with each ticket's turn. It is read on a thread of its
/// own: where a lock is held for ever the read never ends, and the text
/// says that.
fn engine_holds(engine: &'static InProcess) -> String {
    let (tells, hears) = mpsc::channel();
    thread::spawn(move || {
        let (used, booked) = held(engine);
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let room = admitted.and_then(|admitted| admitted.load_limits(0, MODEL));
        // The list's own print states its count of rooms owed.
        let list = room.map(|room| format!("{:?}", room.put_out_list()));
        let owed = list.as_deref().and_then(|list| list.split("owed: ").nth(1));
        let owed = owed
            .and_then(|rest| rest.split(',').next())
            .unwrap_or("unread");
        let tickets = format!("{:?}", engine.tickets);
        let _unheard = tells.send(format!(
            "the load limit reads {used:?}, {booked} requests book a part, the rooms owed \
             read {owed}, and the file of tickets reads {tickets:.4000}"
        ));
    });
    match hears.recv_timeout(Duration::from_secs(10)) {
        Ok(read) => read,
        Err(mpsc::RecvTimeoutError::Timeout) => {
            "the engine was not read within ten seconds: a lock is held".to_owned()
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => "the engine's read panicked".to_owned(),
    }
}

/// A report, the upkeep's pass and the end of a request put out may run at
/// once, each on a thread of its own. A report and the upkeep's pass
/// restate the workers and then wake the tickets. The end of a request put
/// out restates that request's worker and then hands its room on. Each
/// takes the restates' lock and lets it go ahead of the lock of the file
/// of tickets, so none waits on another forever. Two threads loop here,
/// one over reports and one over the upkeep's pass, while a third runs
/// rounds of a request put out and ended ([`a_victim_ends`]). The case
/// fails by name where a thread does not end within a minute.
///
/// Each loop takes one turn for each step of the rounds, and parks where
/// none came ([`Stood::stepped`]). A lock of the engine goes to the thread
/// that takes it first, not to the one that waited longest. Two loops that
/// ran back to back could so keep the rounds' thread off a lock for as
/// long as they ran. Loops that follow the rounds leave both locks free
/// behind each turn. A telling and a pass are still woken at every step,
/// to run beside that step and the ones behind it.
///
/// A wait that runs out tells a slow run from a stuck one. It names the
/// round and the step where the rounds' thread stood, how many answers
/// held a request so far, and how many turns each loop made: read twice,
/// two seconds apart ([`Stood`]). It then tells what the engine holds
/// behind the loops' flag: the load limit's sums, the requests that book a
/// part, the rooms owed and the file of tickets ([`engine_holds`]).
///
/// It runs twice. The reports' thread first tells one snapshot again and
/// again, sampled ahead of every send: each telling takes both locks and
/// wakes the tickets, and lets no send go. The sums are exact there, and
/// each round reads the load limit of two at two or under.
///
/// The thread then samples a snapshot anew at each telling. A report that
/// is sampled ahead of a send and told behind that send's end reads the
/// send as one in flight, until a later release lets it go. That is the
/// rule of the engine's count of sends, where nobody is put out too
/// (`RankCredit::start_ended`). The sums may so read a request that ended:
/// a round there asserts that its requests are placed, and no sum.
///
/// Behind the threads of either run the sums are read once more. One
/// snapshot sampled behind every send lets each go, and one pass of the
/// upkeep follows: the load limit reads zero, and no request books a part.
#[test]
fn a_report_the_upkeep_and_a_victims_end_at_once_all_end() {
    /// How many requests are put out and ended in each run.
    const ROUNDS: usize = 256;
    for anew in [false, true] {
        let engine = engine_of_two(4);
        let members = Arc::new(PublishedList::new(pool(2)));
        let stop = Arc::new(AtomicBool::new(false));
        let (says, ends) = mpsc::channel();
        let stood = Arc::new(Stood::default());
        let reports_loop = {
            let (stop, its_end) = (Arc::clone(&stop), SaysItsEnd(says.clone(), "the reports"));
            let stood = Arc::clone(&stood);
            // Sampled here, ahead of every send of the rounds.
            let standing = sampled_now();
            thread::spawn(move || {
                let _its_end = its_end;
                let mut seen = 0;
                while !stop.load(Ordering::Relaxed) {
                    // One telling for each step: no step, no turn.
                    if !stood.stepped(&mut seen) {
                        thread::park();
                        continue;
                    }
                    if anew {
                        engine.reported(&sampled_now(), Instant::now());
                    } else {
                        engine.reported(&standing, Instant::now());
                    }
                    stood.told.fetch_add(1, Ordering::Relaxed);
                }
            })
        };
        let upkeep_loop = {
            let (stop, its_end) = (Arc::clone(&stop), SaysItsEnd(says.clone(), "the upkeep"));
            let stood = Arc::clone(&stood);
            thread::spawn(move || {
                let _its_end = its_end;
                let mut seen = 0;
                while !stop.load(Ordering::Relaxed) {
                    // One pass for each step, as the reports' loop tells.
                    if !stood.stepped(&mut seen) {
                        thread::park();
                        continue;
                    }
                    engine.sweep(Instant::now());
                    stood.swept.fetch_add(1, Ordering::Relaxed);
                }
            })
        };
        let loops = [reports_loop.thread().clone(), upkeep_loop.thread().clone()];
        assert!(stood.loops.set(loops).is_ok(), "the loops are named once");
        let rounds = {
            let (members, its_end) = (Arc::clone(&members), SaysItsEnd(says, "the rounds"));
            let stood = Arc::clone(&stood);
            thread::spawn(move || {
                let _its_end = its_end;
                for round in 0..ROUNDS {
                    a_victim_ends(engine, &members, !anew, round, &stood);
                }
            })
        };
        // The rounds end first, and the two loops behind the flag: the
        // first name that comes raises it, and so does a wait that runs out.
        let mut names = Vec::new();
        while names.len() < 3 {
            match ends.recv_timeout(Duration::from_secs(60)) {
                Ok(name) => {
                    stop.store(true, Ordering::Relaxed);
                    stood.wake_loops();
                    names.push(name);
                }
                Err(_) => {
                    // Two reads of the three threads, two seconds apart and
                    // ahead of the flag: a slow run moves between them, and
                    // a stuck one does not.
                    let first = stood.read();
                    thread::sleep(Duration::from_secs(2));
                    let later = stood.read();
                    stop.store(true, Ordering::Relaxed);
                    stood.wake_loops();
                    let moved = if names.contains(&"the rounds") {
                        "the rounds had ended, and a loop stood still behind the flag"
                    } else if (later.round, later.step) != (first.round, first.step) {
                        "the rounds moved on"
                    } else if later.held != first.held {
                        "the same step, and its request asked on"
                    } else {
                        "the rounds' thread did not move"
                    };
                    panic!(
                        "sampled anew {anew}: a thread did not end within a minute: these ended, \
                         {names:?}. Of {ROUNDS} rounds the threads stood in {first}. Two seconds \
                         later they stood in {later}: {moved}. Behind the flag, {}.",
                        engine_holds(engine)
                    );
                }
            }
        }
        for ended in [reports_loop, upkeep_loop, rounds] {
            if let Err(panicked) = ended.join() {
                std::panic::resume_unwind(panicked);
            }
        }
        engine.reported(&sampled_now(), Instant::now());
        engine.sweep(Instant::now());
        assert_eq!(
            held(engine),
            (vec![0.0], 0),
            "sampled anew {anew}: every request ended, and the load limit keeps no part"
        );
        assert_eq!(
            engine.upkeep_faults(),
            0,
            "sampled anew {anew}: a report panicked under the engine's catch"
        );
    }
}

/// A room that no ticket takes at the end of the request put out is owed
/// to its order, once: the upkeep's pass offers it again, over the load
/// limit that still stands crossed. A larger request of a higher band
/// stands first here, and the room that left does not hold its part. Each
/// pass owes the room on until a second request ends: the pass behind that
/// end gives the first ticket its turn, and the ticket behind it waits on.
/// The host of the request put out keeps its wait all along.
#[tokio::test]
async fn a_room_that_no_ticket_takes_at_the_end_is_owed_to_the_upkeep() {
    // Two workers of fifty tokens each: the load limit's ceiling is a
    // hundred, and it clears at twenty-five.
    let load_limits = json!({
        "single": [{ "limit": 50, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 25 }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(2));
    let ids = [7_u32; 60];
    // A request of `tokens` tokens: through the call that takes a host's
    // wait under `waits`, and by the plain call else.
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>, waits: bool| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, lists)
        };
        if waits {
            engine.preemptible(|| engine.place(&request))
        } else {
            (engine.place(&request), None)
        }
    };
    let held_back = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no room for it: {other:?}"),
    };
    let (stays, _) = place(-100, 30, None, false);
    let (ends, _) = place(-100, 30, None, false);
    let (out, wait) = place(-100, 40, None, true);
    let (stays, ends, out) = (
        stays.expect("room"),
        ends.expect("room"),
        out.expect("room"),
    );
    let wait = wait.expect("a band under the queue is listed");
    assert_eq!(held(engine).0, [100.0]);

    let small = held_back(place(-5, 40, None, false).0);
    assert!(
        put_out(&wait).is_some(),
        "the one listed request serves the arrival"
    );
    // A larger request of a higher band stands first from here on. The
    // list holds no request more, so it puts nobody out.
    let large = held_back(place(-1, 60, None, false).0);
    assert_eq!(counted_out(engine), Some(1));

    // The request put out ends. The room it leaves does not hold the first
    // ticket's part, and no ticket passes that one: the room is owed.
    drop(out);
    assert_eq!(held(engine).0, [60.0], "no ticket took the room");
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [60.0], "nor at the upkeep's pass");

    // A second request ends. No end but a put-out's hands a room on, and
    // the load limit stands crossed: the owed room gives the turn.
    drop(ends);
    assert_eq!(held(engine).0, [30.0]);
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [90.0], "the first ticket took the room");
    assert_eq!(engine.turn(large).await, Turn::Now);
    // One room was owed: the ticket behind waits on.
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [90.0], "one room, owed once");
    let (waits, _) = place(-5, 40, Some(small), false);
    assert!(matches!(waits.map(|_| ()), Err(Unplaced::Held(_))));
    drop((stays, wait));
}

/// A worker may leave its pool between the word that puts its request out
/// and that request's end: its host's next list names it no more, and the
/// upkeep's pass takes its part and its limit out of the load limit.
/// The request's end then frees no room of the pool that stands, and hands
/// none on. The worker that stays is full of the first request's send: no
/// booking is judged in the place of a part that left with its worker, and
/// the ticket takes no turn, at that end or at the upkeep's next pass.
#[test]
fn a_request_put_out_whose_worker_left_hands_no_room_on_at_its_end() {
    let engine = engine_of_two(4);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // One request over the list `over`, through the call that takes a
    // host's wait: its placement is kept past the list it was placed over.
    let place = |over: &PublishedList, priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(over.lent()));
        let (placed, wait) = engine.preemptible(|| engine.place(&request));
        (placed.map(Placement::kept), wait)
    };
    let (first, first_wait) = place(&members, -100, None);
    let (second, second_wait) = place(&members, -100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_ne!(first.id(), second.id(), "a worker each");
    assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
    let (arrival, _) = place(&members, -5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // The second request's worker leaves. Its host's next list names the
    // first request's worker alone, and the arrival asks it. The list that
    // held both falls, and the upkeep's pass takes the worker that left out
    // of the load limit, with its send and its limit.
    let stays: Arc<[Arc<dyn Worker>]> = [Arc::clone(&first.worker)].into();
    let next = PublishedList::new(stays);
    let (again, _) = place(&next, -5, Some(ticket));
    let Err(Unplaced::Held(ticket)) = again.map(|_| ()) else {
        panic!("no request ended: the arrival waits on");
    };
    drop((members, list));
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0,
        [1.0],
        "one worker stands, full of the first request's send"
    );
    // Its host ends its call to the worker that left, and ends the
    // placement. No part of that request stands in the load limit.
    drop(second);
    assert_eq!(
        held(engine).0,
        [1.0],
        "no booking in the place of a part that left with its worker"
    );
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [1.0], "nor at the upkeep's next pass");
    let (waits, _) = place(&next, -5, Some(ticket));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "the ticket takes no turn"
    );
    drop((first, first_wait, second_wait));
}

/// A pair that is given up says its sides' ends one by one. Where the
/// first of them leaves no room that a ticket takes, the pair's listing
/// stays with the engine and owes the room to the pair's next word. A pair
/// whose host says no word more would keep that listing for ever: the
/// upkeep's pass offers the owed room once more and drops the listing.
/// The room is the pass's own from there, and the pass behind the pair's
/// last word hands it to the ticket.
#[test]
fn a_pairs_owing_listing_leaves_the_engine_at_the_upkeeps_pass() {
    // Two prefills of four sends each, and two decodes of one.
    let engine = engine_of_pairs(4, 1);
    let sides = Sides::two();
    // A pair of the band `priority`: through the call that takes a host's
    // wait under `waits`, and by the plain call else.
    let place = |priority: i32, ticket: Option<Ticket>, waits: bool| {
        let request = request(priority, 0, ticket, WorkerLists::Pair(sides.lists()));
        if waits {
            engine.preemptible(|| engine.place(&request))
        } else {
            (engine.place(&request), None)
        }
    };
    let (stays, _) = place(-100, None, false);
    let (out, wait) = place(-100, None, true);
    let (stays, mut out) = (stays.expect("room"), out.expect("room"));
    let wait = wait.expect("a pair under the queue is listed");
    assert_eq!(engine.listings.kept(), 1, "the one pair whose host waits");
    let (arrival, _) = place(-5, None, false);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the decodes' load limit is full: the arrival takes a ticket");
    };
    assert!(put_out(&wait).is_some(), "the listed pair is put out");

    // Its host says the end of the pair's prefill, and no word more. The
    // pair's decode stands booked still: the room that left holds no pair,
    // no ticket takes it, and the listing owes it.
    out.sent(Side::Prefill);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        engine.listings.kept(),
        1,
        "the listing waits for the pair's next word"
    );

    // The upkeep's pass offers the owed room again, and the listing leaves.
    engine.sweep(Instant::now());
    assert_eq!(
        engine.listings.kept(),
        0,
        "no owing listing outlives the pass"
    );
    let (waits, _) = place(-5, Some(ticket), false);
    let Err(Unplaced::Held(ticket)) = waits.map(|_| ()) else {
        panic!("the decodes' load limit is full still: the ticket waits on");
    };

    // The pair's host gives the pair up at last. Its decode's booking ends
    // with no listing to read, and the upkeep's next pass hands the owed
    // room to the ticket.
    drop(out);
    engine.sweep(Instant::now());
    let (placed, _) = place(-5, Some(ticket), false);
    let placed = placed.expect("its turn came");
    drop((stays, placed, wait));
}

/// What [`PlacesWithin`] places from inside a pick, and what it keeps of it.
struct Within {
    /// The engine, once it stands.
    engine: OnceLock<&'static InProcess>,
    /// The workers of the requests placed from inside: all ready.
    workers: Arc<[Arc<dyn Worker>]>,
    /// Whether the request placed from inside goes through the call that
    /// takes a host's wait.
    waits: bool,
    /// Whether a pick of this picker stands inside another of its thread.
    inside: AtomicBool,
    /// The requests placed from inside, each with the wait its call took.
    placed: Mutex<Vec<(Placement<'static>, Option<Preemptible>)>>,
}

/// A picker that names every worker the filters keep, in the list's order.
/// From inside each pick it is asked for a request it did not place itself,
/// it places one request of the band -100 over its own workers.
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
            let engine = *within.engine.get().expect("the engine stands");
            let members = PublishedList::new(Arc::clone(&within.workers));
            let own = request(-100, 0, None, WorkerLists::Single(members.lent()));
            let (placed, wait) = if within.waits {
                engine.preemptible(|| engine.place(&own))
            } else {
                (engine.place(&own), None)
            };
            if let Ok(placed) = placed {
                within.placed.lock().push((placed.kept(), wait));
            }
            within.inside.store(false, Ordering::Relaxed);
        }
        push_drawn(candidates, kept, out);
    }
}

/// The engine of an admission whose queues may put a request out, under a
/// picker that places one request from inside each pick ([`PlacesWithin`]):
/// through the call that takes a host's wait, under `waits`.
fn engine_placing_within(waits: bool) -> (&'static InProcess, Arc<Within>) {
    let load_limits =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    for profile in document.profiles.values_mut() {
        profile.pick = "places-within".into();
    }
    let within = Arc::new(Within {
        engine: OnceLock::new(),
        workers: pool(2),
        waits,
        inside: AtomicBool::new(false),
        placed: Mutex::default(),
    });
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let picker = Arc::clone(&within);
    let added = catalog.picker("places-within", move || {
        Box::new(PlacesWithin(Arc::clone(&picker)))
    });
    added.expect("a free name");
    let document = putting_out(holding(document, 1, load_limits, 4));
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )));
    assert!(within.engine.set(engine).is_ok(), "set once");
    (engine, within)
}

/// A stage may place a request from inside a decision of its thread. That
/// request is another call's. The call that takes a host's wait lists the
/// request it placed itself, by that request's own offer, and never by the
/// offer of one placed within it. The outer request is of the queue's own
/// band here, which nobody may put out, and the one placed within is of a
/// band under the queue.
#[test]
fn a_request_placed_within_another_call_lends_it_no_listing() {
    let (engine, within) = engine_placing_within(false);
    let members = PublishedList::new(pool(2));
    let outer = request(-5, 0, None, WorkerLists::Single(members.lent()));
    let (placed, wait) = engine.preemptible(|| engine.place(&outer));
    let placed = placed.expect("room");
    assert_eq!(within.placed.lock().len(), 1, "one request, placed within");
    assert!(
        wait.is_none(),
        "no queue with the right lies over the outer request's band"
    );
    drop(placed);
}

/// A call through the entry that takes a host's wait, made from inside
/// another such call, keeps the outer call's word and its offer: each call
/// lists the request it placed itself.
#[test]
fn a_call_that_takes_the_wait_within_another_keeps_the_outer_calls_word() {
    let (engine, within) = engine_placing_within(true);
    let members = PublishedList::new(pool(2));
    let outer = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let (placed, wait) = engine.preemptible(|| engine.place(&outer));
    let placed = placed.expect("room");
    let inner = within
        .placed
        .lock()
        .pop()
        .expect("one request, placed within");
    assert!(inner.1.is_some(), "the call within lists its own request");
    assert!(wait.is_some(), "and the outer call lists its own");
    drop((placed, inner, wait));
}

/// A host reads by one load whether an admission of the document in force
/// may put a placed request out. The word turns with the document.
#[test]
fn a_host_reads_whether_an_admission_may_put_a_request_out() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let plain = |number| holding(stock("round_robin"), number, load_limits.clone(), 4);
    let engine = hosted(&plain(1));
    assert!(!engine.can_preempt(), "no queue states the right");
    let next = validated(&putting_out(plain(2)));
    engine.apply(next).expect("a number above the standing");
    assert!(engine.can_preempt());
    engine
        .apply(validated(&plain(3)))
        .expect("a number above the standing");
    assert!(!engine.can_preempt(), "the word left with its document");
}

/// The engine keeps a listing by its lease's number until the placement's
/// end or the wait's drop, whichever comes first: none stays behind both.
/// A send ends no listing.
#[test]
fn no_listing_outlives_its_wait_and_its_placement() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let (placed, wait) = place();
    assert_eq!(engine.listings.kept(), 1, "{wait:?}");
    drop(wait);
    assert_eq!(engine.listings.kept(), 0, "the wait took its listing");
    drop(placed);
    let (placed, wait) = place();
    let mut placed = placed.expect("room");
    placed.sent(Side::Single);
    assert_eq!(engine.listings.kept(), 1, "a send ends no listing");
    drop(placed);
    assert_eq!(engine.listings.kept(), 0, "the placement's end took it");
    drop(wait);
    assert_eq!(engine.listings.kept(), 0);
}

/// The engine of an admission over a pair's two roles, under entries that
/// may put a request out ([`putting_out`]), whose pool of the side `short`
/// runs short: its two workers hold two sends each, and the other pool's
/// two hold eight. Each load limit clears at a quarter of its ceiling. So
/// the short pool's load limit stands crossed from its fourth pair until
/// one pair is left, and no pass gives a ticket a turn there by the order's
/// own rule.
fn engine_of_pairs_short_on(short: Side) -> &'static InProcess {
    let load_limit = |side: Side| {
        let held = if side == short { 2 } else { 8 };
        json!({
            "limit": held,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 25,
        })
    };
    let load_limits = json!({
        "prefill": [load_limit(Side::Prefill)],
        "decode": [load_limit(Side::Decode)],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    hosted(&putting_out(holding(presets, 1, load_limits, 8)))
}

/// What the cases of a dispatched pair that is put out share. Four pairs of
/// the band -100 fill the short pool of `engine`
/// ([`engine_of_pairs_short_on`]), each with its prefill sent, and the
/// pair placed last alone took its host's wait. Two arrivals of the band -5
/// take a ticket each, and the first puts that pair out. It answers the
/// three pairs that run on, the pair put out with its wait, and the two
/// tickets, the first ahead.
fn a_dispatched_pair_is_put_out<'s>(
    engine: &'static InProcess,
    sides: &'s Sides,
) -> (Vec<Placement<'s>>, Placement<'s>, Preemptible, [Ticket; 2]) {
    let pair = |priority: i32| request(priority, 0, None, WorkerLists::Pair(sides.lists()));
    let mut plain: Vec<_> = (0..3)
        .map(|_| engine.place(&pair(-100)).expect("room"))
        .collect();
    let listed = pair(-100);
    let (out, wait) = engine.preemptible(|| engine.place(&listed));
    let mut out = out.expect("room");
    let wait = wait.expect("a pair under the queue is listed");
    for placed in plain.iter_mut().chain([&mut out]) {
        placed.sent(Side::Prefill);
    }
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 0),
        "four prefills sent, and four decodes issued"
    );
    let held_back = |answer: Result<Placement<'_>, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the short pool is full: {other:?}"),
    };
    let tickets = [(); 2].map(|()| held_back(engine.place(&pair(-5))));
    assert!(put_out(&wait).is_some(), "the one listed pair is put out");
    assert_eq!(counted_out(engine), Some(1), "one pair, counted once");
    (plain, out, wait, tickets)
}

/// What stands behind the words of a dispatched pair that was put out: one
/// room went on, and no second. The first ticket's turn came, and its pair
/// is placed here, behind a pass of the upkeep. Then a pair whose host took
/// no wait ends. No end but a put-out's hands a room on, and the short
/// pool's load limit stands crossed. So the ticket behind waits on across
/// the next pass, though the short pool has room for its pair: a second
/// room, owed or handed on at a word of the pair put out, would give it the
/// turn there.
async fn one_room_went_on(
    engine: &'static InProcess,
    sides: &Sides,
    mut plain: Vec<Placement<'_>>,
    [first, behind]: [Ticket; 2],
) {
    let pair = |ticket: Ticket| request(-5, 0, Some(ticket), WorkerLists::Pair(sides.lists()));
    assert_eq!(
        engine.turn(first).await,
        Turn::Now,
        "the room of the pair put out"
    );
    engine.sweep(Instant::now());
    let placed = engine.place(&pair(first)).expect("its turn came");
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 1),
        "three pairs run on, and the first ticket's pair took the fourth place"
    );
    let waits = pair(behind);
    let waits_on = |why: &str| {
        let still = engine.place(&waits).map(|_| ());
        assert!(matches!(still, Err(Unplaced::Held(_))), "{why}: {still:?}");
    };
    waits_on("the short pool is full");

    // A pair whose host took no wait ends, whole, and the upkeep passes.
    drop(plain.pop());
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0,
        [3.0, 3.0],
        "no ticket took the room of a pair that nobody put out"
    );
    waits_on("one room, handed on once");
    drop((placed, plain));
}

/// A pair whose prefill was sent says two words where its host gives it up
/// whole: its prefill's end, of class cancelled, and then its decode's
/// release by name. Put out by an arrival that lacks room on the prefills'
/// load limit, the pair leaves its room at the first word, and the room
/// goes on there, in that call. The second word finds no listing: one room,
/// once.
#[tokio::test]
async fn a_dispatched_pair_given_up_whole_hands_its_room_on_at_its_prefills_end() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Prefill), Sides::two());
    let (plain, out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    drop((out, wait));
    one_room_went_on(engine, &sides, plain, tickets).await;
}

/// Put out by an arrival that lacks room on the decodes' load limit, such a
/// pair leaves no room at its first word: its decode stands in the sums
/// until the second. The room is owed at the first, and the second takes it
/// back and hands it on in the same call: no pass of the upkeep comes
/// between the pair's end and the ticket's turn.
#[tokio::test]
async fn a_dispatched_pair_given_up_whole_hands_its_room_on_at_its_decodes_release() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Decode), Sides::two());
    let (plain, out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    drop((out, wait));
    one_room_went_on(engine, &sides, plain, tickets).await;
}

/// The host of a dispatched pair that was put out may say its prefill's end
/// and give the pair up behind it. Where the arrival lacks room on the
/// prefills' load limit, the room goes on at the prefill's end: one part
/// left that pool and one entered, and the decode stands beside the turn's
/// booking. The upkeep passes, and the pair's release hands nothing on: one
/// room, once, across both words.
#[tokio::test]
async fn a_dispatched_pair_whose_prefill_ends_ahead_of_its_release_hands_one_room_on() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Prefill), Sides::two());
    let (plain, mut out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        held(engine).0,
        [4.0, 5.0],
        "the prefill left, and the first ticket's turn booked its part"
    );
    engine.sweep(Instant::now());
    drop((out, wait));
    one_room_went_on(engine, &sides, plain, tickets).await;
}

/// Where the arrival lacks room on the decodes' load limit, the prefill's
/// end of a dispatched pair that was put out leaves no room: the room is
/// owed, and the pair's listing waits for its next word. The release takes
/// the owed room back and hands it on, in its own call.
#[tokio::test]
async fn a_room_owed_at_a_pairs_prefills_end_goes_on_at_its_release() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Decode), Sides::two());
    let (plain, mut out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![3.0, 4.0], 0),
        "the prefill left, and its decode stands: no ticket's part fits yet"
    );
    drop((out, wait));
    one_room_went_on(engine, &sides, plain, tickets).await;
}

/// A pass of the upkeep between the two words of such a pair, or the drop
/// of its host's wait there, ends the pair's listing ahead of its release.
/// The room is the upkeep's from there: the release hands nothing on in its
/// call, and the pass behind it reads the decode no more and hands the room
/// on. One room, once, whichever comes between.
#[tokio::test]
async fn a_room_owed_at_a_pairs_prefills_end_is_the_upkeeps_behind_a_pass_or_the_waits_drop() {
    for pass_between in [true, false] {
        let (engine, sides) = (engine_of_pairs_short_on(Side::Decode), Sides::two());
        let (plain, mut out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
        let waits = request(-5, 0, Some(tickets[0]), WorkerLists::Pair(sides.lists()));
        let waits_on = |why: &str| {
            let still = engine.place(&waits).map(|_| ());
            let held = matches!(still, Err(Unplaced::Held(_)));
            assert!(held, "a pass between ({pass_between}), {why}: {still:?}");
        };
        let end = ended_ok(Side::Prefill, out.id());
        out.ended(Side::Prefill, end);
        waits_on("the decode stands in the sums");
        let mut wait = Some(wait);
        if pass_between {
            engine.sweep(Instant::now());
        } else {
            wait = None;
        }
        waits_on("the room is owed still");
        drop(out);
        waits_on("the release found no listing");
        engine.sweep(Instant::now());
        one_room_went_on(engine, &sides, plain, tickets).await;
        drop(wait);
    }
}

/// A worker that turns not ready leaves the sums at the upkeep's pass, its
/// part and its limit both: a request that was sent to it leaves the
/// load limit there, ahead of its end. Where that request was put out, its
/// end hands on no room that the load limit lacks: the pool's one worker
/// left holds its one send, so the ticket waits on, and the load limit
/// reads no more than its ceiling. The room is owed, and it comes with the
/// worker: where the worker stands ready again, the pass hands it on.
#[tokio::test]
async fn a_request_put_out_whose_worker_left_the_sums_hands_on_no_room_the_load_limit_lacks() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    let mut stays = engine.place(&single(-100, None)).expect("room");
    let listed = single(-100, None);
    let (out, wait) = engine.preemptible(|| engine.place(&listed));
    let mut out = out.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    assert_ne!(stays.id(), out.id(), "one request a worker");
    stays.sent(Side::Single);
    out.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
    let Err(Unplaced::Held(ticket)) = engine.place(&single(-5, None)).map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert!(
        put_out(&wait).is_some(),
        "the one listed request is put out"
    );

    // Its worker turns not ready ahead of the word of its host: the
    // upkeep's pass counts the worker no more, and its send with it.
    let worker = Arc::clone(&out.worker);
    worker.set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0,
        [1.0],
        "one worker is counted, and its one send fills the load limit"
    );

    // The host ends the request it was told to give up.
    drop((out, wait));
    let waits = single(-5, Some(ticket));
    for pass in 0..2 {
        assert_eq!(
            held(engine).0,
            [1.0],
            "pass {pass}: no part entered: the load limit has no room"
        );
        let still = engine.place(&waits).map(|_| ());
        assert!(
            matches!(still, Err(Unplaced::Held(_))),
            "pass {pass}: the ticket waits on: {still:?}"
        );
        engine.sweep(Instant::now());
    }

    // The worker stands ready again: the pool counts two, and the pass
    // hands the owed room on.
    worker.set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        held(engine).0,
        [2.0],
        "the send that stays and the part the turn booked"
    );
    drop(stays);
}

/// One report a worker of the two: the worker at each place states
/// `queued[place]` requests in its queue.
fn stating_queued(queued: [i32; 2]) -> Arc<LoadSnapshot> {
    let reports = queued.into_iter().enumerate();
    let reports = reports.map(|(at, queued)| (url(at), one_rank_load_reqs_only(queued, 0.0, 0.0)));
    LoadSnapshot::from_loads_for_test(reports.collect())
}

/// A load limit that reads a worker's report reads a request there from the
/// first report sampled behind its send: the worker states it, and the
/// engine's own count lets it go. The end of such a request moves no sum,
/// and neither does a restate of its worker: the report states the request
/// until the worker's next one. Where the request was put out, its end
/// hands on no room that the load limit lacks: the ticket waits on, and
/// the load limit reads no more than its ceiling. The room is owed. The
/// worker's next report states the request no more. The load limit stands
/// crossed still, so the report gives no ticket a turn, and the upkeep's
/// pass behind it hands the owed room on.
#[tokio::test]
async fn a_request_put_out_that_a_report_states_hands_its_room_on_behind_the_next_report() {
    let load_limits = json!({
        "single": [{
            "limit": 1,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
            "reopen_at_percent": 25,
        }],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    // A load limit that reads a report counts no worker ahead of one: the
    // first request waits for each worker's first report.
    let Err(Unplaced::Held(first)) = engine.place(&single(-100, None)).map(|_| ()) else {
        panic!("no worker is counted ahead of its first report");
    };
    engine.reported(&stating_queued([0, 0]), Instant::now());
    assert_eq!(engine.turn(first).await, Turn::Now, "two workers of one");
    let mut stays = engine.place(&single(-100, Some(first))).expect("room");
    let listed = single(-100, None);
    let (out, wait) = engine.preemptible(|| engine.place(&listed));
    let mut out = out.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    stays.sent(Side::Single);
    out.sent(Side::Single);
    // Each worker states its request, in a report sampled behind the sends.
    engine.reported(&stating_queued([1, 1]), Instant::now());
    assert_eq!(
        held(engine),
        (vec![2.0], 0),
        "each report states one request"
    );
    let Err(Unplaced::Held(ticket)) = engine.place(&single(-5, None)).map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert!(
        put_out(&wait).is_some(),
        "the one listed request is put out"
    );
    let waits = single(-5, Some(ticket));
    let waits_on = |why: &str| {
        let still = engine.place(&waits).map(|_| ());
        assert!(matches!(still, Err(Unplaced::Held(_))), "{why}: {still:?}");
    };

    // The host ends the request it was told to give up, and the upkeep
    // passes: the worker's report states the request still.
    let left = [0, 1].map(|at| i32::from(out.worker.url() != url(at)));
    drop((out, wait));
    for pass in 0..2 {
        assert_eq!(
            held(engine).0,
            [2.0],
            "pass {pass}: no part entered: the report states the request"
        );
        waits_on("no room in the sums");
        engine.sweep(Instant::now());
    }

    // The worker's next report states the request no more.
    engine.reported(&stating_queued(left), Instant::now());
    assert_eq!(held(engine).0, [1.0], "the request left the sums");
    waits_on("the load limit stands crossed: a report gives no turn there");
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now, "the pass hands it on");
    assert_eq!(
        held(engine).0,
        [2.0],
        "the request that stays and the part the turn booked"
    );
    drop(stays);
}

/// A gate that reads a report closes at its ceiling. A limit of 4 less 75
/// percent of headroom is 1: a report of one request in the worker's queue
/// fills the gate, and an arrival waits, though the load limit that counts
/// sends has room for it. A ceiling a step over 1 would stand open at that
/// report. A use within one part in two to the 40th of a ceiling is at it:
/// 0.31 less 40 percent reads a step over 0.186, and three requests in the
/// queue at a multiplier of 0.062 are 0.186 and close the gate.
#[test]
fn a_gate_that_reads_a_report_closes_at_its_ceiling() {
    gates_close(&[(4.0, 1.0, 75, 0, 1), (0.31, 0.062, 40, 2, 3)]);
}

/// A report of three closes the gate. One worker under a limit of 3 and a
/// headroom of 1 percent has a ceiling of 2.97, and three requests in its
/// queue at a multiplier of 0.99 read 2.9699999999999998, a step under it:
/// the gate is full there. A report of two leaves it open.
#[test]
fn a_report_of_three_closes_the_gate() {
    gates_close(&[(3.0, 0.99, 1, 2, 3)]);
}

/// A gate stands open at one report and is full at the next: each row is
/// the gate's limit, its metric's multiplier and its headroom percent, then
/// a queue that leaves the gate open and one that closes it. At the second
/// an arrival waits, though the load limit that counts sends has room.
fn gates_close(rows: &[(f64, f64, u8, i32, i32)]) {
    for &(limit, multiplier, headroom, open, full) in rows {
        let load_limits = json!({
            "single": [
                { "limit": 8, "metrics": [{ "name": "sent.requests" }] },
                {
                    "limit": limit,
                    "metrics": [{ "name": "load.queued", "multiplier": multiplier }],
                    "headroom_percent": headroom,
                },
            ],
        });
        let mut document = holding(stock("round_robin"), 1, load_limits, 4);
        // A spec whose load limit reads a report states a report's oldest
        // age.
        document.view.max_report_age_ms = Some(15_000);
        let engine = hosted(&document);
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        // The worker's report, sampled now: it states `waiting` requests in
        // its queue.
        let report = |waiting: i32| {
            thread::sleep(Duration::from_millis(2));
            let sampled = Instant::now();
            let stated = list.iter().map(|worker| {
                let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
                load.sampled_at = Some(sampled);
                (worker.url().to_owned(), load)
            });
            let loads = LoadSnapshot::from_loads_for_test(stated.collect());
            engine.admitted_loads(&loads, sampled);
            thread::sleep(Duration::from_millis(2));
        };
        let place = |priority: i32| {
            let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request)
        };
        // The first ask enters the worker in the load limits: a request of
        // a band that the admission holds none of, given up unsent.
        drop(place(0).expect("a placement"));
        report(open);
        drop(place(-100).expect("the gate is open"));
        report(full);
        let arrival = place(-100).map(|_| ());
        assert!(
            matches!(arrival, Err(Unplaced::Held(_))),
            "{limit} less {headroom} percent: the gate is full at a queue of {full}: {arrival:?}"
        );
    }
}

/// A load limit that reads a report alone gates: no request's end moves
/// its use, and its workers' next report does. Where such a gate stands
/// full, an arrival takes a ticket and puts a placed request out. That
/// request's end frees a room of the load limit that counts sends, and
/// none of the gate: the ticket's one booking is tried against every sum,
/// so its ask is held still. In that wait one request stays put out for
/// the one that waits: the ticket's later ask looks for nobody, and so does
/// an arrival of its band behind it. The gate's next report opens it, and
/// the ticket's request is placed.
#[test]
fn a_gate_that_reads_a_report_stays_shut_to_the_ticket_until_its_next_report() {
    // Two workers: four requests sent at the most, and two requests in the
    // workers' queues by their own reports.
    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }, { "limit": 1, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    // A spec whose load limit reads a report states a report's oldest age.
    document.view.max_report_age_ms = Some(15_000);
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    // One report a worker of the list, sampled now and apart from the sends
    // on either side of it: the worker at each place states the queue that
    // `queues` names there.
    let report = |queues: [i32; 2]| {
        thread::sleep(Duration::from_millis(2));
        let sampled = Instant::now();
        let stated = list.iter().zip(queues).map(|(worker, waiting)| {
            let mut load = one_rank_load_reqs_only(waiting, 0.0, 0.0);
            load.sampled_at = Some(sampled);
            (worker.url().to_owned(), load)
        });
        let loads = LoadSnapshot::from_loads_for_test(stated.collect());
        engine.admitted_loads(&loads, sampled);
        thread::sleep(Duration::from_millis(2));
    };
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    // The model's first ask enters the list's workers in the load limits:
    // a request of a band that the admission holds none of, given up
    // unsent. The first report reads both queues empty.
    drop(place(0, None).0.expect("a placement"));
    report([0, 0]);
    let (first, first_wait) = place(-100, None);
    let (second, second_wait) = place(-100, None);
    let (mut first, mut second) = (first.expect("room"), second.expect("room"));
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0, 0.0], 0), "two sends, no queue");

    // Each worker's next report states its send and one request in its
    // queue: the engine's own count lets the sends go, and the gate is full.
    report([1, 1]);
    assert_eq!(held(engine).0, [0.0, 2.0], "the gate is full");
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the gate is full: the arrival takes a ticket");
    };
    let second_wait = second_wait.expect("listed");
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );

    // Its host ends its call to the worker, and ends the placement. No
    // report came: the gate stands full, and no booking passes it.
    let left = second.worker.url().to_owned();
    drop(second);
    let (waits, _) = place(-5, Some(ticket));
    let Err(Unplaced::Held(ticket)) = waits.map(|_| ()) else {
        panic!("the gate is full still: the ticket's ask is held");
    };
    assert_eq!(held(engine), (vec![0.0, 2.0], 0), "none passed the gate");
    // The ticket asked again, and an arrival of its band comes behind it:
    // neither puts the request placed first out.
    let first_wait = first_wait.expect("listed");
    let (behind, _) = place(-5, None);
    let Err(Unplaced::Held(_)) = behind.map(|_| ()) else {
        panic!("the gate is full: the arrival behind takes a ticket");
    };
    assert!(
        put_out(&first_wait).is_none(),
        "one request is put out for one that waits"
    );

    // The next report of the worker that the request left states an empty
    // queue: the gate opens, and the ticket's request is placed.
    report(std::array::from_fn(|at| i32::from(list[at].url() != left)));
    let (placed, _) = place(-5, Some(ticket));
    let placed = placed.expect("the gate opened: the ticket's turn came");
    drop((first, first_wait, second_wait, placed));
}

/// A count under a time limit takes no end: its load limit reads each send
/// to that limit, whatever its host says, and no end frees room there. So
/// an arrival that lacks room on such a load limit puts nobody out, though
/// a request of a lower band stands listed: that request would go for
/// nothing. The first engine holds a listed request whose send still
/// counts. The second holds two whose sends passed their limit, and whose
/// room two other requests took: they stand in no sum, and nobody puts
/// them out either.
#[test]
fn an_arrival_that_lacks_room_under_a_time_limit_puts_nobody_out() {
    // A profile whose stage reads the count of sends, each send for most
    // of a second, and a load limit of one request a worker.
    let limit_ms = 800;
    let engine_of = |workers: usize| {
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let mut document = stock("least_load");
        let profile = document.profiles.get_mut("least_load");
        profile.expect("the preset's profile").sent_ttl_ms = Some(limit_ms);
        let engine = hosted(&putting_out(holding(document, 1, load_limits, 4)));
        (engine, PublishedList::new(pool(workers)))
    };
    let held_back = |answer: Result<Placement<'_>, Unplaced>| {
        let held = matches!(answer, Err(Unplaced::Held(_)));
        assert!(held, "the load limit is full: the arrival takes a ticket");
    };

    // One listed request, sent: its send counts, and its end would free
    // no room.
    let (engine, members) = engine_of(1);
    let single = |priority: i32| request(priority, 0, None, WorkerLists::Single(members.lent()));
    let listed = single(-100);
    let (placed, wait) = engine.preemptible(|| engine.place(&listed));
    let mut placed = placed.expect("room");
    let wait = wait.expect("a band under the queue is listed");
    placed.sent(Side::Single);
    assert_eq!(held(engine).0, [1.0], "one send");
    held_back(engine.place(&single(-5)));
    assert!(
        put_out(&wait).is_none(),
        "no end frees room under a time limit"
    );
    drop((placed, wait));

    // Two listed requests, sent. The pass behind their limit reads them no
    // more, and two requests whose host took no wait take their room.
    let (engine, members) = engine_of(2);
    let single = |priority: i32| request(priority, 0, None, WorkerLists::Single(members.lent()));
    let asks = [single(-100), single(-100)];
    let listed = asks.each_ref().map(|ask| {
        let (placed, wait) = engine.preemptible(|| engine.place(ask));
        let mut placed = placed.expect("room");
        placed.sent(Side::Single);
        (placed, wait.expect("a band under the queue is listed"))
    });
    let sent_by = Instant::now();
    assert_eq!(held(engine).0, [2.0], "two sends");
    engine.sweep(sent_by + Duration::from_millis(u64::from(limit_ms) + 1));
    assert_eq!(held(engine).0, [0.0], "both sends passed their limit");
    let unlisted = [single(-100), single(-100)];
    let unlisted = unlisted
        .each_ref()
        .map(|ask| engine.place(ask).expect("room"));
    assert_eq!(held(engine).0, [2.0], "two bookings");
    held_back(engine.place(&single(-5)));
    for (_, wait) in &listed {
        assert!(
            put_out(wait).is_none(),
            "a request that stands in no sum is put out by nobody"
        );
    }
    drop((listed, unlisted));
}
