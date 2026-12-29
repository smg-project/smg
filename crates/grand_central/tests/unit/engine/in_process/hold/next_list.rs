//! A pool that lost its worker list has one waiting request ask the next, in its place.

use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};

use smg_worker::load::state::one_rank_load_reqs_only;

use super::*;
use crate::{engine::in_process::task::tests::publish_reports, tracking::Placement};

fn limited(generation: u64, load_limits: Value) -> PolicySpec {
    let document = if load_limits.get("single").is_some() {
        stock("round_robin")
    } else {
        PolicySpec::pair_presets("round_robin", "round_robin").expect("presets")
    };
    let queues = json!([{ "priority": -1, "size": 8, "timeout_ms": 60_000 }]);
    queued(holding(document, generation, load_limits, 8), queues)
}

fn one_each() -> Value {
    json!({ "single": [{
        "limit": 1,
        "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
    }] })
}

fn states(engine: &InProcess, workers: &[Arc<dyn Worker>], queued: &[i32]) {
    let report = |(worker, &queued): (&Arc<dyn Worker>, &i32)| {
        let report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        (worker.url().to_owned(), report)
    };
    let reports: HashMap<_, _> = workers.iter().zip(queued).map(report).collect();
    publish_reports(engine, &reports);
}

type Waiting = Pin<Box<dyn Future<Output = Turn>>>;

/// Requests that wait, each by its place in the queue.
struct Waits {
    engine: &'static InProcess,
    turns: Vec<(usize, Ticket, Waiting)>,
}

impl Waits {
    fn of(engine: &'static InProcess, count: usize, lists: &dyn Fn() -> Answer) -> Self {
        let mut waits = Self {
            engine,
            turns: Vec::new(),
        };
        for at in 0..count {
            waits.on(at, held_by(lists()));
        }
        waits
    }

    fn on(&mut self, at: usize, ticket: Ticket) {
        let turn = Box::pin(self.engine.turn(ticket));
        self.turns.push((at, ticket, turn));
    }

    fn turned(&mut self) -> Vec<(usize, Ticket)> {
        let mut cx = Context::from_waker(Waker::noop());
        let mut turned = Vec::new();
        self.turns
            .retain_mut(|(at, ticket, turn)| match turn.as_mut().poll(&mut cx) {
                Poll::Pending => true,
                Poll::Ready(turn) => {
                    assert_eq!(turn, Turn::Now);
                    turned.push((*at, *ticket));
                    false
                }
            });
        turned
    }

    fn one_turned(&mut self) -> (usize, Ticket) {
        let turned = self.turned();
        assert_eq!(turned.len(), 1, "one turn: {turned:?}");
        turned[0]
    }
}

type Answer = Result<Placement<'static>, Unplaced>;

#[track_caller]
fn held_by(answer: Answer) -> Ticket {
    match answer {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room: {other:?}"),
    }
}

fn single(engine: &'static InProcess, list: &PublishedList, ticket: Option<Ticket>) -> Answer {
    let request = request(-100, 0, ticket, WorkerLists::Single(list.lent()));
    engine.place(&request).map(|placed| placed.kept())
}

#[tokio::test]
async fn a_request_that_asks_the_next_list_waits_on_in_its_place_where_every_worker_is_full() {
    let workers = pool(1);
    let engine = hosted(&limited(1, one_each()));
    states(engine, &workers, &[1]);
    let list = PublishedList::new(Arc::clone(&workers));
    let mut waits = Waits::of(engine, 3, &|| single(engine, &list, None));
    drop(list);
    let mut next = PublishedList::new(Arc::clone(&workers));
    for _ in 0..2 {
        engine.sweep(Instant::now());
        let (at, ticket) = waits.one_turned();
        let again = held_by(single(engine, &next, Some(ticket)));
        assert_eq!(again.id, ticket.id);
        assert!(again.max_wait_micros < ticket.max_wait_micros, "one wait");
        waits.on(at, again);
        assert_eq!(waits.turned(), [], "no worker has room");
        // A second change of the list: one is told to ask again.
        next = PublishedList::new(Arc::clone(&workers));
    }

    drop(single(engine, &next, None));
    states(engine, &workers, &[0]);
    engine.sweep(Instant::now());
    for place in 0..3 {
        let (at, ticket) = waits.one_turned();
        assert_eq!(at, place, "by arrival");
        drop(single(engine, &next, Some(ticket)).expect("the turn booked its room"));
    }
}

#[tokio::test]
async fn the_room_that_the_next_list_brings_goes_to_the_requests_ahead_first() {
    for room in 0..=3 {
        let workers = pool(1 + room);
        let engine = hosted(&limited(1, one_each()));
        states(engine, &workers, &[1, 0, 0, 0][..=room]);
        let full: Arc<[_]> = Arc::from([Arc::clone(&workers[0])]);
        let list = PublishedList::new(full);
        let mut waits = Waits::of(engine, 3, &|| single(engine, &list, None));
        drop(list);
        let next = PublishedList::new(workers);
        engine.sweep(Instant::now());
        let mut placed = Vec::new();
        loop {
            let turned = waits.turned();
            if turned.is_empty() {
                break;
            }
            for (at, ticket) in turned {
                match single(engine, &next, Some(ticket)) {
                    Ok(on) => placed.push((at, on)),
                    answer => waits.on(at, held_by(answer)),
                }
            }
        }
        placed.sort_by_key(|(at, _)| *at);
        let went: Vec<_> = placed.iter().map(|(at, _)| *at).collect();
        assert_eq!(went, (0..room).collect::<Vec<_>>(), "room for {room}");
        assert_eq!(held(engine).1, room, "each books its part");
    }
}

#[tokio::test]
async fn a_pair_that_asks_the_next_lists_books_both_pools_or_neither() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    for gone in [&[0][..], &[1], &[0, 1]] {
        let engine = hosted(&limited(1, load_limits.clone()));
        let mut sides = Sides::two();
        let prefills = Arc::clone(sides.published[0].workers());
        states(engine, &prefills, &[1, 1]);
        let place = |sides: &Sides, ticket| {
            let request = PlaceRequest {
                ticket,
                ..sides.request(false)
            };
            engine.place(&request).map(|placed| placed.kept())
        };
        let mut waits = Waits::of(engine, 2, &|| place(&sides, None));
        for &pool in gone {
            let workers = Arc::clone(sides.published[pool].workers());
            sides.published[pool] = PublishedList::new(workers);
        }
        engine.sweep(Instant::now());
        let (at, ticket) = waits.one_turned();
        let again = held_by(place(&sides, Some(ticket)));
        assert_eq!(again.id, ticket.id, "pools {gone:?}");
        assert_eq!(stood(engine).1, 0, "no turn is out: pools {gone:?}");
        waits.on(at, again);

        states(engine, &prefills, &[0, 0]);
        engine.sweep(Instant::now());
        for (_, ticket) in waits.turned() {
            place(&sides, Some(ticket)).expect("both pools have room");
        }
        assert_eq!(waits.turns.len(), 0, "pools {gone:?}");
    }
}

/// The later spec's load limits know no worker until a request asks the list.
#[tokio::test]
async fn a_request_that_asks_the_list_behind_a_pushed_spec_is_judged_under_it() {
    for ready in [true, false] {
        let workers = pool(1);
        let engine = hosted(&limited(1, one_each()));
        states(engine, &workers, &[1]);
        let list = PublishedList::new(Arc::clone(&workers));
        let mut waits = Waits::of(engine, 1, &|| single(engine, &list, None));
        engine
            .apply(validated(&limited(2, one_each())))
            .expect("a later spec");
        if !ready {
            workers[0].set_status(WorkerStatus::NotReady);
        }
        engine.sweep(Instant::now());
        let (_, ticket) = waits.one_turned();
        let again = held_by(single(engine, &list, Some(ticket)));
        assert_eq!(again.id, ticket.id, "ready: {ready}");
    }
}

#[tokio::test]
async fn a_request_that_asks_a_list_with_no_worker_is_shed() {
    let workers = pool(1);
    let engine = hosted(&limited(1, one_each()));
    states(engine, &workers, &[1]);
    let list = PublishedList::new(workers);
    let mut waits = Waits::of(engine, 2, &|| single(engine, &list, None));
    drop(list);
    engine.sweep(Instant::now());
    let (_, ticket) = waits.one_turned();
    let answer = single(engine, &PublishedList::new(pool(0)), Some(ticket));
    let reason = ShedReason::NoEndpoints;
    assert!(matches!(answer, Err(Unplaced::Shed { reason: why, .. }) if why == reason));
    assert_eq!(waits.turned().len(), 1, "the other waits for nothing");
}

#[tokio::test]
async fn a_later_request_that_brings_the_next_list_takes_no_room_from_one_out_to_ask_it() {
    let workers = pool(3);
    let engine = hosted(&limited(1, one_each()));
    states(engine, &workers, &[1, 0, 0]);
    let list = PublishedList::new(Arc::from([Arc::clone(&workers[0])]));
    let mut waits = Waits::of(engine, 2, &|| single(engine, &list, None));
    drop(list);
    engine.sweep(Instant::now());
    let asks = waits.one_turned();
    let next = PublishedList::new(workers);
    let late = held_by(single(engine, &next, None));
    let turned = [asks, waits.one_turned()];
    let placed = turned.map(|(_, ticket)| single(engine, &next, Some(ticket)).expect("its room"));
    assert_eq!(held(engine).1, 2, "each booked its part");
    engine.give_up(late, ReleaseReason::ClientGone);
    drop(placed);
}

#[tokio::test]
async fn a_request_that_does_not_come_back_holds_the_others_up_for_one_check() {
    for gone in [true, false] {
        let workers = pool(1);
        let engine = hosted(&limited(1, one_each()));
        states(engine, &workers, &[1]);
        let list = PublishedList::new(Arc::clone(&workers));
        let mut waits = Waits::of(engine, 2, &|| single(engine, &list, None));
        drop(list);
        engine.sweep(Instant::now());
        let (first, slow) = waits.one_turned();
        if gone {
            engine.give_up(slow, ReleaseReason::ClientGone);
        }
        engine.sweep(Instant::now());
        let (second, asks) = waits.one_turned();
        assert_ne!(first, second);
        let next = PublishedList::new(Arc::clone(&workers));
        let again = held_by(single(engine, &next, Some(asks)));
        waits.on(second, again);

        states(engine, &workers, &[0]);
        engine.sweep(Instant::now());
        let turned = if gone { waits.one_turned().1 } else { slow };
        assert_eq!(waits.turned(), [], "gone: {gone}: one has the room");
        single(engine, &next, Some(turned)).expect("its room");
    }
}
