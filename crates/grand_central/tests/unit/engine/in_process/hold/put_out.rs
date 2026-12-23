use std::{
    fmt,
    future::Future,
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
    engine::{
        framework::{
            admission::{
                booked::Measure,
                edges::tests::logged,
                put_out::{Carried, PutOut},
                BandEntries, LoadLimits, Part, TicketEnd,
            },
            Filter,
        },
        in_process::{
            task::tests::reports,
            tickets::{self, until_taken, Back, PutBack, Rooms, Terms},
            InForce,
        },
        view::Constraints,
        Preemptible, Refusal, WorkerId,
    },
    tracking::{lease::DISPATCH_TTL, Placement},
};

mod reports;

pub(super) fn putting_out(document: PolicySpec) -> PolicySpec {
    reaching(document, "before_first_byte")
}

fn reaching(document: PolicySpec, reach: &str) -> PolicySpec {
    let scheduler = document.admissions["batch"].scheduler.as_ref();
    let size = scheduler.expect("a scheduler").queues[0].size;
    let queues = json!([
        { "priority": -1, "size": size, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": size, "timeout_ms": 1000, "preemptible": reach },
    ]);
    queued(document, queues)
}

fn one_per_worker() -> Value {
    json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] })
}

fn engine_of_two(queue_size: u16) -> &'static InProcess {
    let document = holding(stock("round_robin"), 1, one_per_worker(), queue_size);
    hosted(&putting_out(document))
}

/// Pin the route when checking one worker's load. A profile may pick a full worker even
/// when another has room.
fn single_on(
    engine: &'static InProcess,
    members: &PublishedList,
    at: usize,
    priority: i32,
    ticket: Option<Ticket>,
) -> Result<Placement<'static>, Unplaced> {
    let worker = &members.workers()[at];
    let rule = |candidate: &dyn Worker| candidate.url() == worker.url();
    let ask = PlaceRequest {
        admits: Some(&rule),
        ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    engine.place(&ask).map(Placement::kept)
}

fn two_listed(
    engine: &'static InProcess,
    members: &PublishedList,
) -> [(Placement<'static>, Preemptible); 2] {
    [0, 1].map(|at| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, members, at, -100, None));
        (placed.expect("room"), wait.expect("listed"))
    })
}

pub(super) fn put_out(wait: &Preemptible) -> Option<Unplaced> {
    let mut ended = pin!(wait.preempted());
    let mut cx = Context::from_waker(Waker::noop());
    match ended.as_mut().poll(&mut cx) {
        Poll::Ready(refusal) => Some(refusal),
        Poll::Pending => None,
    }
}

fn waiting(engine: &InProcess) -> u32 {
    let waiting = engine.tickets.waiting();
    waiting.iter().map(|(_, tickets)| tickets).sum()
}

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

/// `take_owed` consumes one room. Restore it after checking that at most one is owed
/// for the single eviction in these cases.
pub(super) fn room_is_owed(engine: &InProcess) -> bool {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("an admission");
    let room = admitted
        .load_limits(0, MODEL)
        .expect("the model's load limits");
    let list = room.put_out_list().expect("a list");
    let owed = list.take_owed();
    if owed {
        assert!(!list.take_owed(), "one request put out, one room owed");
        list.owe();
    }
    owed
}

#[tokio::test]
async fn an_arrival_with_the_right_puts_out_the_request_placed_last_and_takes_its_room() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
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
    let back = put_out(&second_wait).expect("the request placed last is put out");
    assert!(matches!(back, Unplaced::Held(_)), "put back: {back:?}");
    assert_eq!(
        back.refusal(),
        None,
        "a request put back is refused nothing"
    );
    assert!(!second_wait.first_byte(), "no byte of its answer may go");
    assert_eq!(counted_out(engine), Some(1));
    assert_eq!(
        waiting(engine),
        2,
        "the arrival's ticket and the put-back's"
    );
    assert_eq!(
        held(engine),
        (vec![2.0], 2),
        "its part stands until its host ends it"
    );

    drop(second);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 0.0]], 1),
        "the request left its worker, and the turn that is out puts nothing on it"
    );
    drop(second_wait);
    assert_eq!(waiting(engine), 0, "one turned, one given up");
    let (placed, wait) = engine.preemptible(|| single_on(engine, &members, 1, -5, Some(ticket)));
    let placed = placed.expect("its turn came");
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 1.0]], 0),
        "the arrival's part, on the worker that the request left: no turn is out"
    );
    assert!(
        wait.is_none(),
        "no queue with the right lies over the arrival's band"
    );
    assert!(put_out(&first_wait).is_none());
    assert!(first_wait.first_byte());
    drop((first, placed, first_wait));
}

#[test]
fn an_arrival_puts_a_request_out_of_a_worker_over_a_ceiling_of_a_fraction() {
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
    let placed: Vec<_> = (0..30)
        .map(|_| {
            let (placed, wait) = place(-100);
            let wait = wait.expect("a band under the queue is listed");
            (placed.expect("a worker under its ceiling of 2.4"), wait)
        })
        .collect();
    assert_eq!(counted_out(engine), None, "nobody was put out yet");
    let (arrival, _) = place(-5);
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "each worker is over: the arrival takes a ticket"
    );
    assert_eq!(counted_out(engine), Some(1), "a request of one serves");
    drop(placed);
}

#[test]
fn an_arrival_puts_out_the_one_request_that_holds_the_whole_pool() {
    let load_limits = json!({
        "single": [{ "limit": 0.1, "metrics": [{ "name": "sent.tokens", "multiplier": 0.1 }] }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(1));
    // At this size the sum less the freed part reads over 0.1, so an engine that subtracts fails.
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
    let document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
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

/// To keep the put-back ticket, call `turn` before dropping the old wait.
#[tokio::test]
async fn a_request_put_out_ahead_of_its_first_byte_is_put_back_first_in_its_queue() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (earlier, _) = place(-100, None);
    let Err(Unplaced::Held(earlier)) = earlier.map(|_| ()) else {
        panic!("the load limit is full: the request takes a ticket");
    };
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let back = put_out(&second_wait).expect("the request placed last is put out");
    let Unplaced::Held(back) = back else {
        panic!("put back, and not refused: {back:?}");
    };
    assert!(!second_wait.first_byte(), "no byte of its answer may go");
    assert_eq!(put_out(&second_wait), Some(Unplaced::Held(back)), "once");

    let turn = engine.turn(back);
    drop(second);
    drop(second_wait);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = single_on(engine, &members, 1, -5, Some(ticket));
    let placed = placed.expect("its turn came");

    drop(placed);
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    let (again, wait) = place(-100, Some(back));
    let again = again.expect("its turn came");
    assert!(
        wait.is_none(),
        "a request that was put back is listed no more"
    );
    let (waits, _) = place(-100, Some(earlier));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "the earlier ticket waits on behind it"
    );
    drop((first, first_wait, again));
}

#[derive(Debug)]
struct PanicOnceFilter(Arc<AtomicBool>);

impl Filter for PanicOnceFilter {
    fn name(&self) -> &'static str {
        "panic_once"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        assert!(
            !self.0.swap(false, Ordering::SeqCst),
            "simulated post-admit filter panic"
        );
        true
    }
}

fn putting_out_with_panic(
    queue_size: u16,
) -> (
    PolicySpec,
    Arc<AtomicBool>,
    StageRegistry,
    &'static InProcess,
) {
    let mut doc = putting_out(holding(
        stock("round_robin"),
        1,
        one_per_worker(),
        queue_size,
    ));
    for profile in doc.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("panic_once".to_owned()));
    }
    let armed = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let flag = Arc::clone(&armed);
    catalog
        .filter("panic_once", move || {
            Box::new(PanicOnceFilter(Arc::clone(&flag)))
        })
        .expect("free filter name");
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let engine = Box::leak(Box::new(InProcess::new(applied)));
    (doc, armed, catalog, engine)
}

#[tokio::test]
async fn a_put_back_that_unwinds_after_admit_is_not_relisted_on_retry_or_requeue() {
    let (_, armed, _, engine) = putting_out_with_panic(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };

    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (arrival, _) = place(-5, None);
    let arrival = arrival.map(|_| ());
    let Err(Unplaced::Held(ticket)) = arrival else {
        panic!("the load limit is full: {arrival:?}");
    };
    let Unplaced::Held(back) = put_out(&second_wait).expect("second is put out") else {
        panic!("put back must be held");
    };
    let turn = engine.turn(back);
    drop((second, second_wait));
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = single_on(engine, &members, 1, -5, Some(ticket)).expect("turn came");
    drop(placed);
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);

    armed.store(true, Ordering::SeqCst);
    let (fault, _) = place(-100, Some(back));
    assert_eq!(
        fault.err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    let (again, wait) = place(-100, Some(back));
    let again = again.expect("put-back retry places after unwind");
    assert!(
        wait.is_none(),
        "put-back retry arriving directly after unwind must not be relisted"
    );
    drop(again);

    let (second2, second2_wait) = place(-100, None);
    let second2 = second2.expect("fills second worker");
    let second2_wait = second2_wait.expect("listed");
    let (arrival2, _) = place(-5, None);
    let arrival2 = arrival2.map(|_| ());
    let Err(Unplaced::Held(ticket2)) = arrival2 else {
        panic!("the load limit is full: {arrival2:?}");
    };
    let Unplaced::Held(back2) = put_out(&second2_wait).expect("second2 is put out") else {
        panic!("put back must be held");
    };
    let turn2 = engine.turn(back2);
    drop((second2, second2_wait));
    assert_eq!(engine.turn(ticket2).await, Turn::Now);
    let placed2 = single_on(engine, &members, 1, -5, Some(ticket2)).expect("turn came");
    drop(placed2);
    engine.sweep(Instant::now());
    assert_eq!(turn2.await, Turn::Now);

    armed.store(true, Ordering::SeqCst);
    let (fault2, _) = place(-100, Some(back2));
    assert_eq!(
        fault2.err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    let (blocker, blocker_wait) = place(-100, None);
    let blocker = blocker.expect("fills slot before put-back retry");
    let (requeued, _) = place(-100, Some(back2));
    let Err(Unplaced::Held(back2_again)) = requeued.map(|_| ()) else {
        panic!("put-back retry while busy must queue");
    };
    assert_eq!(back2_again.id, back2.id);
    let turn2_again = engine.turn(back2_again);
    drop((blocker, blocker_wait));
    engine.sweep(Instant::now());
    assert_eq!(turn2_again.await, Turn::Now);

    let (again2, wait2) = place(-100, Some(back2_again));
    let again2 = again2.expect("requeued put-back places");
    assert!(
        wait2.is_none(),
        "put-back requeued after unwind must not be relisted"
    );
    drop((first, first_wait, again2));
}

#[tokio::test]
async fn a_restored_ticket_offered_for_preemption_keeps_its_wait_and_charge_spec() {
    let (doc1, armed, catalog, engine) = putting_out_with_panic(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let gen1 = Rooms::number(&*engine.in_force());

    let [(mut first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    first.sent(Side::Single);
    let (third, _) = place(-100, None);
    let third = third.map(|_| ());
    let Err(Unplaced::Held(waited)) = third else {
        panic!("the load limit is full: {third:?}");
    };
    let whole = waited.max_wait_micros;
    assert!(whole > 900_000, "queue timeout: {whole}");

    tokio::time::sleep(Duration::from_millis(45)).await;
    drop((first, first_wait));
    assert_eq!(engine.turn(waited).await, Turn::Now);
    drop((second, second_wait));

    let mut doc2 = doc1;
    doc2.generation = 2;
    let applied2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("gen 2 validates");
    engine.apply(applied2).expect("apply gen 2");
    let gen2 = Rooms::number(&*engine.in_force());
    assert_ne!(gen1, gen2);

    let (filler, filler_wait) = place(-100, None);
    let filler = filler.expect("fills one worker on gen 2");

    armed.store(true, Ordering::SeqCst);
    let (fault, _) = place(-100, Some(waited));
    assert_eq!(
        fault.err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );

    let (retried, retried_wait) = place(-100, Some(waited));
    let retried = retried.expect("restored ticket places on gen 2");
    let retried_wait = retried_wait.expect("restored ticket is listed for preemption");

    let (arrival, _) = place(-5, None);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    let Unplaced::Held(back) = put_out(&retried_wait).expect("restored placement is put out")
    else {
        panic!("put back must be held");
    };
    assert!(
        back.max_wait_micros <= whole - 40_000,
        "restored preemption offer must deduct prior wait: {} of {whole}",
        back.max_wait_micros
    );
    assert_eq!(
        engine
            .tickets
            .own_under(back.id, GatewayId::LOCAL, "batch", MODEL, FIRST)
            .map(|(under, _)| under),
        Some(gen1),
        "restored preemption offer must preserve original charging spec"
    );
    drop((filler, filler_wait, retried, retried_wait));
}

/// The upper queue's four-ticket limit also caps both queues together.
fn engine_over(under: &Value) -> &'static InProcess {
    let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        under,
    ]);
    hosted(&queued(document, queues))
}

fn ended_by(engine: &InProcess, end: &str) -> u64 {
    let mut page = String::new();
    engine.render_series(&mut page);
    let label = format!(r#"end="{end}""#);
    let counts = page.lines().filter_map(|line| {
        let row = line.strip_prefix("smg_policy_admission_tickets_total{")?;
        let (labels, count) = row.split_once("} ")?;
        let ours = labels.contains(r#"admission="batch""#) && labels.contains(&label);
        ours.then(|| count.parse::<u64>().expect("a count"))
    });
    counts.sum()
}

/// A put-back must deduct time spent on the first ticket from the queue timeout.
#[tokio::test]
async fn a_put_back_waits_what_its_first_ticket_left_it() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(mut first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    first.sent(Side::Single);
    let (third, _) = place(-100, None);
    let Err(Unplaced::Held(waited)) = third.map(|_| ()) else {
        panic!("the load limit is full: the request takes a ticket");
    };
    let whole = waited.max_wait_micros;
    assert!(whole > 900_000, "its queue's longest wait: {whole}");

    tokio::time::sleep(Duration::from_millis(45)).await;
    drop((first, first_wait));
    assert_eq!(engine.turn(waited).await, Turn::Now);
    let (third, third_wait) =
        engine.preemptible(|| single_on(engine, &members, 0, -100, Some(waited)));
    let third = third.expect("its turn came");
    let third_wait = third_wait.expect("a request that took its turn up is listed");

    let (arrival, _) = place(-5, None);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    let back = put_out(&third_wait).expect("the request placed last is put out");
    let Unplaced::Held(back) = back else {
        panic!("put back, and not refused: {back:?}");
    };
    assert!(
        back.max_wait_micros <= whole - 40_000,
        "the wait that its first ticket left: {} of {whole}",
        back.max_wait_micros
    );
    assert!(back.max_wait_micros > 0, "and some of it is left");
    drop((second, second_wait, third, third_wait));
}

#[test]
fn a_put_back_is_filed_where_its_queue_is_full() {
    let under = json!({
        "priority": -11,
        "size": 1,
        "timeout_ms": 1000,
        "preemptible": "before_first_byte",
    });
    let engine = engine_over(&under);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (earlier, _) = place(-100, None);
    assert!(
        matches!(earlier.map(|_| ()), Err(Unplaced::Held(_))),
        "the queue's one ticket"
    );
    let (over, _) = place(-100, None);
    let over = over.map(|_| ()).expect_err("the queue is full");
    assert!(
        matches!(over, Unplaced::Shed { .. }),
        "an arrival is refused there: {over:?}"
    );

    let (arrival, _) = place(-5, None);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    let back = put_out(&second_wait).expect("the request placed last is put out");
    assert!(
        matches!(back, Unplaced::Held(_)),
        "put back over a full queue: {back:?}"
    );
    assert_eq!(
        waiting(engine),
        3,
        "the queue's own ticket, the arrival's and the put-back's"
    );
    drop((first, first_wait, second, second_wait));
}

/// Dropping the wait before calling `turn` cancels the put-back without counting a ticket end.
#[tokio::test]
async fn a_wait_let_go_ahead_of_the_taking_gives_the_put_backs_ticket_up() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (earlier, _) = place(-100, None);
    let Err(Unplaced::Held(earlier)) = earlier.map(|_| ()) else {
        panic!("the load limit is full: the request takes a ticket");
    };
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let back = put_out(&second_wait).expect("the request placed last is put out");
    let Unplaced::Held(back) = back else {
        panic!("put back, and not refused: {back:?}");
    };
    assert_eq!(waiting(engine), 3);

    drop(second);
    drop(second_wait);
    assert_eq!(
        waiting(engine),
        1,
        "the arrival's turn came, and the put-back's ticket left"
    );
    assert_eq!(
        ended_by(engine, "client"),
        0,
        "no client gave a held request up"
    );
    assert_eq!(engine.turn(back).await, Turn::Now, "it names no ticket");
    let (again, _) = place(-100, Some(back));
    let Err(Unplaced::Held(behind)) = again.map(|_| ()) else {
        panic!("no room: it waits as a new arrival");
    };
    assert_ne!(behind.id, back.id, "a ticket of its own");

    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = single_on(engine, &members, 1, -5, Some(ticket));
    drop(placed.expect("its turn came"));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(earlier).await, Turn::Now);
    drop((first, first_wait));
}

#[tokio::test]
async fn letting_go_of_an_unread_turn_gives_the_next_ticket_its_turn() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    let back = put_out(&second_wait).expect("the request placed last is put out");
    let Unplaced::Held(back) = back else {
        panic!("put back, and not refused: {back:?}");
    };

    drop(second);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = single_on(engine, &members, 1, -5, Some(ticket));
    let placed = placed.expect("its turn came");
    let (later, _) = place(-100, None);
    let Err(Unplaced::Held(later)) = later.map(|_| ()) else {
        panic!("the load limit is full: the request takes a ticket");
    };
    assert_eq!(waiting(engine), 2, "the put-back's ticket and a later one");

    drop((first, first_wait));
    engine.sweep(Instant::now());
    assert_eq!(waiting(engine), 1, "the put-back's turn came");
    assert!(
        engine.tickets.turned_for(back.id, MODEL, FIRST),
        "the turn is the put-back's"
    );
    assert_eq!(stood(engine), (vec![vec![0.0, 1.0]], 1));

    drop(second_wait);
    assert!(
        engine.tickets.waiter(back.id).is_none(),
        "the put-back's ticket left the file"
    );
    assert!(engine.tickets.turned_for(later.id, MODEL, FIRST));
    assert_eq!(stood(engine), (vec![vec![0.0, 1.0]], 1));
    let ends = [ended_by(engine, "client"), ended_by(engine, "abandoned")];
    assert_eq!(ends, [0, 0], "the engine counts no end for it");

    assert_eq!(waiting(engine), 0, "the later ticket took the room");
    assert_eq!(engine.turn(later).await, Turn::Now);
    let (again, _) = place(-100, Some(later));
    drop((again.expect("its turn came"), placed));
}

#[test]
fn a_give_up_of_an_untaken_ticket_that_is_lent_an_earlier_document_says_so() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let asked = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("room"));
    let earlier = engine.in_force();
    let room = Rooms::room(&*earlier, "batch", MODEL, FIRST).expect("the load limits");
    let back = PutBack {
        room: &room,
        lent: Some(&*room),
        model: MODEL,
        band: -100,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    let now = Instant::now();
    let filed = engine.tickets.put_back(&back, &*earlier, now);
    let Back::Filed { id, .. } = filed else {
        panic!("filed: {filed:?}");
    };

    let next = putting_out(holding(stock("round_robin"), 2, one_per_worker(), 4));
    engine
        .apply(validated(&next))
        .expect("a number above the standing one");
    assert!(
        !engine.tickets.give_up_untaken(id, &*earlier, now),
        "lent an earlier document"
    );
    assert!(engine.tickets.waiter(id).is_some(), "it takes nothing off");
    assert!(engine.tickets.give_up_untaken(id, &*engine.in_force(), now));
    assert!(
        engine.tickets.waiter(id).is_none(),
        "under the document in force the ticket leaves"
    );
}

#[test]
fn a_give_up_that_pushes_meet_is_asked_until_it_is_taken() {
    let asks = AtomicUsize::new(0);
    until_taken(|| asks.fetch_add(1, Ordering::Relaxed) == 2);
    assert_eq!(asks.load(Ordering::Relaxed), 3, "asked a third time");
}

#[test]
fn a_put_back_that_two_pushes_meet_is_filed_at_the_third_ask() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (arrival, _) = place(-5);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));

    let push = move |number| {
        let next = putting_out(holding(stock("round_robin"), number, one_per_worker(), 4));
        engine
            .apply(validated(&next))
            .expect("a number above the standing one");
    };
    at_the_file(move || {
        push(2);
        at_the_file(move || push(3));
    });
    let Some(Unplaced::Held(back)) = put_out(&second_wait) else {
        panic!("put back across two pushes, and not refused");
    };
    assert_eq!(engine.in_force().spec.generation(), 3, "both pushes landed");
    assert!(
        engine.tickets.waiter(back.id).is_some(),
        "its ticket is on file"
    );
    drop((first, first_wait, second, second_wait));
}

#[tokio::test]
async fn a_put_back_filed_where_its_own_room_stands_owed_takes_it_in_that_call() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };

    engine.give_up(ticket, ReleaseReason::ClientGone);
    drop(second);
    assert_eq!(
        (waiting(engine), held(engine).0),
        (0, vec![1.0]),
        "no ticket took the room"
    );

    assert!(room_is_owed(engine));
    let Some(Unplaced::Held(back)) = put_out(&second_wait) else {
        panic!("a request that sent no byte is put back");
    };
    assert_eq!(waiting(engine), 0, "its turn came at the filing");
    assert!(
        engine.tickets.turned_for(back.id, MODEL, FIRST),
        "the turn is the put-back's"
    );
    assert!(!room_is_owed(engine));
    assert_eq!(stood(engine), (vec![vec![1.0, 0.0]], 1));
    assert_eq!(engine.turn(back).await, Turn::Now);
    let (again, _) = place(-100, Some(back));
    drop((again.expect("its turn came"), second_wait));
    drop((first, first_wait));
}

#[test]
fn a_turn_booked_ahead_of_an_unheld_put_backs_own_ends_its_booking() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let asked = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("room"));
    let document = engine.in_force();
    let room = Rooms::room(&*document, "batch", MODEL, FIRST).expect("the load limits");
    let back = |lent| PutBack {
        room: &room,
        lent,
        model: MODEL,
        band: -100,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    let now = Instant::now();
    let filed = engine
        .tickets
        .put_back(&back(Some(&*room)), &*document, now);
    let Back::Filed { id, .. } = filed else {
        panic!("filed: {filed:?}");
    };
    assert!(
        engine.tickets.turned_for(id, MODEL, FIRST),
        "room stands open: the filing's wake gave the turn"
    );
    assert_eq!(stood(engine), (vec![vec![0.0, 0.0]], 1));

    engine.tickets.filed_back(id, &back(None), &*document, now);
    assert!(
        engine.tickets.turned_for(id, MODEL, FIRST),
        "its turn stands"
    );
    assert_eq!(stood(engine), (vec![vec![0.0, 0.0]], 0));
    engine.sweep(now + DISPATCH_TTL + DISPATCH_TTL);
    assert!(
        engine.tickets.waiter(id).is_none(),
        "the upkeep ended the turn that nobody took up"
    );
    assert_eq!(
        ended_by(engine, "abandoned"),
        0,
        "and counted no end for it"
    );
}

#[test]
fn a_filings_second_hold_under_an_earlier_document_gives_the_ticket_no_turn() {
    let engine = engine_of_two(4);
    let earlier = engine.in_force();
    let next = putting_out(holding(stock("round_robin"), 2, one_per_worker(), 4));
    engine
        .apply(validated(&next))
        .expect("a number above the standing one");
    let members = PublishedList::new(pool(2));
    let placed = [0, 1].map(|at| single_on(engine, &members, at, -100, None).expect("room"));
    let later = engine.in_force();
    let room = Rooms::room(&*later, "batch", MODEL, FIRST).expect("the load limits");
    let back = |lent| PutBack {
        room: &room,
        lent,
        model: MODEL,
        band: -100,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    let now = Instant::now();
    let filed = engine.tickets.put_back(&back(Some(&*room)), &*later, now);
    let Back::Filed { id, .. } = filed else {
        panic!("filed: {filed:?}");
    };
    assert_eq!(waiting(engine), 1, "no room stands open: the ticket waits");

    engine.tickets.filed_back(id, &back(None), &*earlier, now);
    assert!(
        !engine.tickets.turned_for(id, MODEL, FIRST),
        "the hold under the earlier document gives no turn"
    );
    assert_eq!(waiting(engine), 1, "the ticket waits on");
    drop(placed);
}

#[tokio::test]
async fn a_bands_pass_follows_a_put_backs_turn_in_the_same_call() {
    let ids = [7_u32; 100];
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        {
            "priority": -11,
            "size": 4,
            "timeout_ms": 5000,
            "starvation_threshold_ms": 4999,
            "order": "best-fit",
            "preemptible": "before_first_byte",
        },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 4),
        queues,
    ));
    let members = PublishedList::new(pool(2));
    let place = |at: usize, priority: i32, tokens: usize, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let worker = &members.workers()[at];
        let rule = |candidate: &dyn Worker| candidate.url() == worker.url();
        let request = PlaceRequest {
            prompt,
            admits: Some(&rule),
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(Placement::kept)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no room for it: {other:?}"),
    };
    let stays = [0, 1].map(|at| place(at, -100, 40, None).expect("room"));
    let mut ends = place(0, -100, 60, None).expect("room");
    ends.sent(Side::Single);
    let (victim, victim_wait) = engine.preemptible(|| place(1, -100, 60, None));
    let victim = victim.expect("room");
    let victim_wait = victim_wait.expect("a band under the queue is listed");
    let large = waits(place(0, -100, 100, None));
    let small = waits(place(0, -100, 30, None));
    let arrival = waits(place(1, -5, 60, None));
    let back = put_out(&victim_wait).expect("the request placed last is put out");
    let Unplaced::Held(back) = back else {
        panic!("put back, and not refused: {back:?}");
    };

    let turn = engine.turn(back);
    drop(victim);
    drop(victim_wait);
    assert_eq!(engine.turn(arrival).await, Turn::Now);
    let mut placed = place(1, -5, 60, Some(arrival)).expect("its turn came");
    placed.sent(Side::Single);
    assert_eq!(stood(engine), (vec![vec![100.0, 100.0]], 0));

    drop((ends, placed));
    engine.sweep(Instant::now());
    assert_eq!(stood(engine), (vec![vec![40.0, 40.0]], 2));
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, FIRST);
    assert_eq!([back, large, small].map(turned), [true, false, true]);
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(engine.turn(small).await, Turn::Now);
    drop(stays);
}

#[test]
fn a_put_backs_ticket_states_the_document_that_charged_its_request() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let asked = request(-100, 0, None, WorkerLists::Single(members.lent()));
    drop(engine.place(&asked).expect("room"));
    let document = engine.in_force();
    let in_force = Rooms::number(&*document);
    let room = Rooms::room(&*document, "batch", MODEL, FIRST).expect("the load limits");
    let file = |under: Option<u64>| {
        let back = PutBack {
            room: &room,
            lent: Some(&*room),
            model: MODEL,
            band: -100,
            part: Part::default(),
            pools: FIRST,
            carried: Carried {
                under,
                ..Carried::default()
            },
        };
        let filed = engine.tickets.put_back(&back, &*document, Instant::now());
        let Back::Filed { id, .. } = filed else {
            panic!("filed: {filed:?}");
        };
        id
    };
    let (own, earlier) = (file(None), file(Some(in_force.wrapping_sub(1))));
    let under = |id| engine.tickets.turned_under(id, MODEL, FIRST);
    assert_eq!(under(own), Some(in_force), "the document that listed it");
    assert_eq!(
        under(earlier),
        Some(in_force.wrapping_sub(1)),
        "the document that issued its first ticket"
    );
}

#[test]
fn a_request_of_a_queue_that_says_never_is_handed_no_wait() {
    for never in [json!({}), json!({ "preemptible": "never" })] {
        let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
        let mut middle = json!({ "priority": -11, "size": 4, "timeout_ms": 1000 });
        if let Some(word) = never.get("preemptible") {
            middle["preemptible"] = word.clone();
        }
        let queues = json!([
            { "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true },
            middle,
            { "priority": -51, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
        ]);
        let engine = hosted(&queued(document, queues));
        let members = PublishedList::new(pool(2));
        let place = |priority: i32| {
            let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
            engine.preemptible(|| engine.place(&request))
        };
        let (first, first_wait) = place(-20);
        let (second, second_wait) = place(-20);
        let placed = (first.expect("room"), second.expect("room"));
        assert!(
            first_wait.is_none() && second_wait.is_none(),
            "{never}: nobody puts such a request out"
        );
        let (arrival, _) = place(-5);
        assert!(
            matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
            "{never}: the arrival waits"
        );
        assert_eq!(counted_out(engine), None, "{never}");
        assert_eq!(held(engine), (vec![2.0], 2), "{never}: both stand");
        drop(placed);
    }
}

#[test]
fn a_queues_word_with_no_queue_over_it_that_evicts_loads_with_one_warning() {
    let warned = |said: &str| {
        let ours = |line: &&str| line.contains("so the word has no effect");
        said.lines().filter(ours).count()
    };
    let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 1000 },
        { "priority": -11, "size": 4, "timeout_ms": 1000, "preemptible": "always" },
    ]);
    let unreached = queued(document.clone(), queues);
    let mut started = None;
    let said = logged(|| started = Some(hosted(&unreached)));
    assert_eq!(warned(&said), 1, "once: {said}");
    let path = "queues=admissions.batch.scheduler.queues[1].preemptible";
    for stated in ["WARN", "generation=1", path] {
        assert!(said.contains(stated), "{stated}: {said}");
    }
    let engine = started.expect("the engine started");
    let members = PublishedList::new(pool(2));
    let request = request(-20, 0, None, WorkerLists::Single(members.lent()));
    let (placed, wait) = engine.preemptible(|| engine.place(&request));
    assert!(
        placed.is_ok() && wait.is_none(),
        "nothing reaches the queue"
    );

    let said = logged(|| _ = InProcess::new(validated(&putting_out(document))));
    assert_eq!(warned(&said), 0, "a queue over it has the right: {said}");
    let mut off = unreached;
    off.bindings[0].admission = None;
    let said = logged(|| _ = InProcess::new(validated(&off)));
    assert_eq!(warned(&said), 0, "no binding names the admission: {said}");
}

#[tokio::test]
async fn under_always_a_request_put_out_behind_its_first_byte_ends() {
    let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
    let engine = hosted(&reaching(document, "always"));
    let members = PublishedList::new(pool(3));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    assert!(first_wait.first_byte() && second_wait.first_byte());
    let (third, third_wait) = engine.preemptible(|| single_on(engine, &members, 2, -100, None));
    let third = third.expect("room");
    let third_wait = third_wait.expect("listed until commit");
    assert!(third_wait.commit());

    let (arrival, _) = place(-5, None);
    let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
        panic!("the load limit is full: the arrival takes a ticket");
    };
    assert!(put_out(&first_wait).is_none(), "the first stream stands");
    assert!(put_out(&third_wait).is_none(), "the commit stands");
    let cut = put_out(&second_wait).expect("put out behind its first byte");
    assert!(
        matches!(cut.refusal(), Some(Refusal::Preempted { .. })),
        "it ends: {cut:?}"
    );
    assert!(second_wait.first_byte(), "its first byte went");
    assert_eq!(waiting(engine), 1, "the arrival's ticket alone");
    assert_eq!(counted_out(engine), Some(1));

    drop(second);
    drop(second_wait);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (placed, _) = place(-5, Some(ticket));
    drop((third, third_wait));
    drop((first, first_wait, placed.expect("its turn came")));
}

#[test]
fn under_always_a_request_that_sent_nothing_is_put_out_first() {
    let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
    let engine = hosted(&reaching(document, "always"));
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    assert!(second_wait.first_byte(), "the request placed last streams");

    let (arrival, _) = place(-5);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(put_out(&second_wait).is_none(), "the stream stands");
    let back = put_out(&first_wait).expect("the request that sent nothing");
    assert!(matches!(back, Unplaced::Held(_)), "put back: {back:?}");
    assert!(!first_wait.first_byte(), "no byte of its answer may go");
    drop((first, first_wait, second, second_wait));
}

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
        let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
        let (arrival, _) = place(-5, None);
        let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
        let (behind, _) = place(-5, None);
        let Err(Unplaced::Held(behind)) = behind.map(|_| ()) else {
            panic!("the load limit is full: the second arrival takes a ticket");
        };
        assert!(
            put_out(&second_wait).is_some(),
            "the request placed last is put out"
        );
        assert_eq!(counted_out(engine), Some(1), "one request, for the first");

        if wait_first {
            drop(second_wait);
            assert_eq!(held(engine), (vec![2.0], 2));
            assert!(
                !engine.tickets.turned_for(ticket.id, MODEL, FIRST),
                "a wait let go frees no worker"
            );
            drop(second);
        } else {
            drop(second);
            assert!(
                engine.tickets.turned_for(ticket.id, MODEL, FIRST),
                "the room went on at the placement's end"
            );
            drop(second_wait);
        }
        assert_eq!(stood(engine), (vec![vec![1.0, 0.0]], 1), "{wait_first}");
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let (waits, _) = place(-5, Some(behind));
        assert!(
            matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
            "one room, handed on once: {wait_first}"
        );
        let placed = single_on(engine, &members, 1, -5, Some(ticket)).expect("its turn came");
        assert_eq!(stood(engine), (vec![vec![1.0, 1.0]], 0), "{wait_first}");
        assert!(
            !engine.tickets.turned_for(behind.id, MODEL, FIRST),
            "no worker has room: {wait_first}"
        );
        drop(placed);
        assert_eq!(
            engine.turn(behind).await,
            Turn::Now,
            "a request given up frees its worker: {wait_first}"
        );
        drop((first, first_wait));
    }
}

#[test]
fn a_pair_of_named_bands_is_told_at_zero() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let queues = json!([
        { "priority": 0, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -1, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(document, queues));
    let in_force = engine.in_force();
    let admitted = in_force.spec.engine().admitted();
    let mut rows = Vec::new();
    let admitted = admitted.expect("an admission is on");
    admitted.put_outs(|row| rows.push((row.band, row.by, row.count)));
    assert_eq!(rows, [(Some(-100), Some(0), 0)]);
}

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
    let (peer, peer_wait) = place(-5);
    assert!(peer_wait.is_none());
    let (arrival, _) = place(-5);
    assert!(matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(put_out(&sent_wait).is_none());
    assert_eq!(counted_out(engine), None);
    drop((sent, peer, sent_wait));
}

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
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (turned, turned_wait) = place(-100, Some(ticket));
    let turned = turned.expect("its turn came");
    let turned_wait = turned_wait.expect("listed where it takes its turn up");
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
    let (second, _) = place(-5, None);
    assert!(matches!(second.map(|_| ()), Err(Unplaced::Held(_))));
    assert_eq!(
        counted_out(engine),
        Some(1),
        "one request was put out, for the first"
    );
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

#[tokio::test]
async fn under_a_share_a_request_goes_where_its_end_leaves_its_worker_room_for_the_host() {
    for (listed_there, goes) in [(3_u32, false), (2, true)] {
        let load_limits =
            json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
        let mut document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
        let batch = document.admissions.get_mut("batch");
        batch.expect("the admission").share = 0.5;
        let engine = hosted(&document);
        let members = PublishedList::new(pool(2));
        // A third request can pass on the first worker's room but be routed to the second.
        let mut listed: Vec<_> = (0..listed_there)
            .map(|_| {
                let (placed, wait) =
                    engine.preemptible(|| single_on(engine, &members, 1, -100, None));
                (placed.expect("room"), wait.expect("listed"))
            })
            .collect();
        let plain = [(); 2].map(|()| single_on(engine, &members, 0, -100, None).expect("room"));
        assert_eq!(
            stood(engine),
            (vec![vec![2.0, f64::from(listed_there)]], 0),
            "each worker holds this host's half of it, or more"
        );
        let arrival = request(-5, 0, None, WorkerLists::Single(members.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&arrival).map(|_| ()) else {
            panic!("no worker has room for this host: the arrival takes a ticket");
        };
        let out: Vec<bool> = listed
            .iter()
            .map(|(_, wait)| put_out(wait).is_some())
            .collect();
        let last_goes: Vec<bool> = (1..=listed_there)
            .map(|place| goes && place == listed_there)
            .collect();
        assert_eq!(
            out, last_goes,
            "{listed_there} listed requests on the worker"
        );
        assert_eq!(counted_out(engine), goes.then_some(1));
        if goes {
            drop(listed.pop());
            assert_eq!(engine.turn(ticket).await, Turn::Now);
            assert_eq!(
                stood(engine),
                (vec![vec![2.0, 1.0]], 1),
                "the request left its worker, and the turn puts nothing on it"
            );
        }
        drop((listed, plain));
    }
}

fn engine_of_pairs(prefills: u32, decodes: u32) -> &'static InProcess {
    let load_limits = json!({
        "prefill": [{ "limit": prefills, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": decodes, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    hosted(&putting_out(holding(presets, 1, load_limits, 8)))
}

fn pair_on(
    engine: &'static InProcess,
    sides: &Sides,
    at: usize,
    priority: i32,
    ticket: Option<Ticket>,
) -> Result<Placement<'static>, Unplaced> {
    let rule = |candidate: &dyn Worker| {
        sides
            .published
            .iter()
            .any(|side| candidate.url() == side.workers()[at].url())
    };
    let ask = PlaceRequest {
        admits: Some(&rule),
        ..request(priority, 0, ticket, WorkerLists::Pair(sides.lists()))
    };
    engine.place(&ask).map(Placement::kept)
}

#[tokio::test]
async fn a_pair_is_listed_once_and_put_out_whole() {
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

#[test]
fn a_listed_pair_answers_for_a_lack_on_its_decodes_pool() {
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

#[cfg(feature = "follower")]
#[test]
fn an_arrival_is_held_under_no_load_limit_whose_report_its_host_never_hears() {
    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
    });
    let document = putting_out(holding(stock("round_robin"), 1, load_limits, 4));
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

#[test]
fn a_request_whose_placement_ended_is_put_out_by_nobody() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let plain = |at, priority| single_on(engine, &members, at, priority, None);
    let first = plain(0, -100).expect("room");
    let (gone, wait) = engine.preemptible(|| plain(1, -100));
    let wait = wait.expect("a band under the queue is listed");
    drop(gone.expect("room"));
    let third = plain(1, -100).expect("the worker of the request that ended");
    let arrival = plain(1, -5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its placement is gone");
    assert!(put_out(&wait).is_none(), "its wait never ends");
    assert!(wait.first_byte(), "an ended listing passes the first byte");
    drop((first, third, wait));
}

#[test]
fn a_sent_request_whose_end_was_said_is_put_out_by_nobody() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let plain = |at, priority| single_on(engine, &members, at, priority, None);
    let first = plain(0, -100).expect("room");
    let (sent, wait) = engine.preemptible(|| plain(1, -100));
    let (mut sent, wait) = (sent.expect("room"), wait.expect("listed"));
    sent.sent(Side::Single);
    let end = ended_ok(Side::Single, sent.id());
    sent.ended(Side::Single, end);
    engine.sweep(Instant::now());
    let third = plain(1, -100).expect("the worker of the send that ended");
    let arrival = plain(1, -5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its request ended");
    assert!(put_out(&wait).is_none());
    assert!(wait.first_byte());
    drop((first, sent, third, wait));
}

#[test]
fn a_pair_whose_prefill_ended_is_put_out_by_nobody() {
    let engine = engine_of_pairs(1, 4);
    let sides = Sides::two();
    let plain = |at, priority| pair_on(engine, &sides, at, priority, None);
    let first = plain(0, -100).expect("room");
    let (listed, wait) = engine.preemptible(|| plain(1, -100));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    let end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, end);
    engine.sweep(Instant::now());
    let third = plain(1, -100).expect("the prefill of the side that ended");
    let arrival = plain(1, -5).map(|_| ());
    assert!(matches!(arrival, Err(Unplaced::Held(_))), "{arrival:?}");
    assert_eq!(counted_out(engine), None, "its prefill ended");
    assert!(put_out(&wait).is_none());
    assert!(wait.first_byte(), "an ended listing passes the first byte");
    drop((first, listed, third, wait));
}

#[test]
fn a_sent_request_put_out_hands_its_room_on_at_its_end() {
    for sweeps_first in [false, true] {
        let engine = engine_of_two(4);
        let members = PublishedList::new(pool(2));
        let place = |priority: i32, ticket: Option<Ticket>| {
            let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
            engine.preemptible(|| engine.place(&request))
        };
        let [(mut first, first_wait), (mut second, second_wait)] = two_listed(engine, &members);
        first.sent(Side::Single);
        second.sent(Side::Single);
        assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
        let (arrival, _) = place(-5, None);
        let Err(Unplaced::Held(mut ticket)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: the arrival takes a ticket");
        };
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
        drop(second);
        assert_eq!(
            stood(engine),
            (vec![vec![1.0, 0.0]], 1),
            "the send that stays, and the ticket's turn: {sweeps_first}"
        );
        let placed = single_on(engine, &members, 1, -5, Some(ticket))
            .expect("the ticket's turn came in that call");
        assert_eq!(
            stood(engine),
            (vec![vec![1.0, 1.0]], 0),
            "one left its worker, and one entered there: {sweeps_first}"
        );
        assert_eq!(
            held(engine),
            (vec![2.0], 1),
            "one send, and one part ahead of its send"
        );
        drop(second_wait);
        engine.sweep(Instant::now());
        assert_eq!(held(engine).0, [2.0], "the upkeep's pass reads the same");
        drop((first, first_wait, placed));
    }
}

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
    let end = ended_ok(Side::Single, first.id());
    first.ended(Side::Single, end);
    assert_eq!(held(engine), (vec![2.0], 0), "an end restates nothing");
    drop((second, second_wait));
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
    drop((first, first_wait, placed));
}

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

fn engine_sweeping_at_an_end() -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    for profile in document.profiles.values_mut() {
        profile.pick = "sweeps-at-an-end".into();
    }
    let stands = Arc::new(OnceLock::new());
    let mut catalog = StageRegistry::builtin().holding_requests();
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

#[tokio::test]
async fn a_refresh_inside_a_sent_requests_end_hands_its_room_on_once() {
    let engine = engine_sweeping_at_an_end();
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(mut first, first_wait), (mut second, second_wait)] = two_listed(engine, &members);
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
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 0.0]], 1),
        "the send that stays, and one turn: a turn puts nothing on a worker"
    );
    assert!(room_is_owed(engine), "the hand-on found the one turn out");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (waits, _) = place(-5, Some(behind));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "one room, handed on once"
    );
    drop((first, first_wait, second, second_wait));
}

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

fn engine_reporting_at_an_end(loads: &Arc<LoadSnapshot>) -> &'static InProcess {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    for profile in document.profiles.values_mut() {
        profile.pick = "reports-at-an-end".into();
    }
    let stands = Arc::new(OnceLock::new());
    let mut catalog = StageRegistry::builtin().holding_requests();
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

#[tokio::test]
async fn a_report_inside_a_sent_requests_end_hands_its_room_on_once() {
    let loads = LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect());
    let engine = engine_reporting_at_an_end(&loads);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(mut first, first_wait), (mut second, second_wait)] = two_listed(engine, &members);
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
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 0.0]], 1),
        "the send that stays, and one turn: a turn puts nothing on a worker"
    );
    assert!(room_is_owed(engine), "the hand-on found the one turn out");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let (waits, _) = place(-5, Some(behind));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "one room, handed on once"
    );
    drop((first, first_wait, second, second_wait));
}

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
    let [(mut first, first_wait), (mut second, second_wait)] = two_listed(engine, &members);
    first.sent(Side::Single);
    second.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 0), "two sends, and no booking");
    let one = held_back(place(-5, None).0);
    let two = held_back(place(-5, None).0);
    let three = held_back(place(-5, None).0);
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    let loads = LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect());
    engine.reported(&loads, Instant::now());
    assert_eq!(
        stood(engine),
        (vec![vec![0.0, 0.0]], 2),
        "both sends left with the report: a turn for each worker, and nothing on either"
    );
    assert_eq!(engine.turn(one).await, Turn::Now);
    assert_eq!(engine.turn(two).await, Turn::Now);
    assert!(
        !engine.tickets.turned_for(three.id, MODEL, FIRST),
        "two workers with room, and two turns out"
    );
    let end = ended_ok(Side::Single, second.id());
    second.ended(Side::Single, end);
    assert_eq!(
        stood(engine),
        (vec![vec![0.0, 0.0]], 2),
        "the request's part left with the report: its end frees no worker"
    );
    engine.sweep(Instant::now());
    assert_eq!(
        stood(engine),
        (vec![vec![0.0, 0.0]], 2),
        "nor does the upkeep's pass find one"
    );
    let (waits, _) = place(-5, Some(three));
    assert!(
        matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
        "the third ticket waits on"
    );
    let one = single_on(engine, &members, 0, -5, Some(one)).expect("the first turn");
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 0.0]], 1),
        "its part, at its placing call: one turn is out still"
    );
    let two = single_on(engine, &members, 1, -5, Some(two)).expect("the second turn");
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 1.0]], 0),
        "and the second one's"
    );
    drop((first, first_wait, second, second_wait, one, two));
}

struct SaysItsEnd(mpsc::Sender<&'static str>, &'static str);

impl Drop for SaysItsEnd {
    fn drop(&mut self) {
        let _unheard = self.0.send(self.1);
    }
}

fn sampled_now() -> Arc<LoadSnapshot> {
    LoadSnapshot::from_loads_for_test(reports(2, 0).into_iter().collect())
}

fn a_victim_ends(
    engine: &'static InProcess,
    members: &PublishedList,
    exact: bool,
    round: usize,
    stood: &Stood,
) {
    let place = |priority: i32, at: Option<usize>, ticket: Option<Ticket>| {
        let placing = || match at {
            Some(at) => single_on(engine, members, at, priority, ticket),
            None => {
                let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
                engine.place(&request).map(Placement::kept)
            }
        };
        engine.preemptible(placing)
    };
    let enters = |priority: i32, at: Option<usize>, mut ticket: Option<Ticket>| loop {
        match place(priority, at, ticket.take()) {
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
    stood.at(round, 0);
    engine.sweep(Instant::now());
    stood.at(round, 1);
    let (mut first, first_wait) = enters(-100, Some(0), None);
    stood.at(round, 2);
    let (mut second, second_wait) = enters(-100, Some(1), None);
    stood.at(round, 3);
    first.sent(Side::Single);
    second.sent(Side::Single);
    stood.at(round, 4);
    let looked = place(-5, None, None).0;
    stood.at(round, 5);
    let arrival = match looked {
        Ok(placed) if !exact => {
            drop(second);
            placed
        }
        Ok(_) => panic!("round {round}: both sends stand, and the arrival found room"),
        Err(Unplaced::Held(ticket)) => {
            drop(second);
            stood.at(round, 6);
            enters(-5, None, Some(ticket)).0
        }
        Err(refused) => panic!("round {round}, exact {exact}: the arrival is refused: {refused:?}"),
    };
    stood.at(round, 7);
    if exact {
        engine.sweep(Instant::now());
        let used = held(engine).0;
        assert!(
            used.iter().all(|&read| read <= 2.0),
            "round {round}: the load limit of two reads {used:?}"
        );
    }
    drop((first, first_wait, second_wait, arrival));
}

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

/// Each loop takes at most one turn per step: without that pacing, back-to-back lock acquisitions
/// could starve the rounds thread because the locks do not favor the longest waiter.
#[derive(Default)]
struct Stood {
    at: AtomicUsize,
    held: AtomicUsize,
    told: AtomicUsize,
    swept: AtomicUsize,
    steps: AtomicUsize,
    loops: OnceLock<[thread::Thread; 2]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct StoodAt {
    round: usize,
    step: &'static str,
    held: usize,
    told: usize,
    swept: usize,
}

impl Stood {
    fn at(&self, round: usize, step: usize) {
        self.at.store(round << 8 | step, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.wake_loops();
    }

    fn asks_again(&self) {
        self.held.fetch_add(1, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.wake_loops();
    }

    fn wake_loops(&self) {
        for woken in self.loops.get().into_iter().flatten() {
            woken.unpark();
        }
    }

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

/// Read diagnostics on a separate thread so a stuck engine lock cannot block the timeout.
fn engine_holds(engine: &'static InProcess) -> String {
    let (tells, hears) = mpsc::channel();
    thread::spawn(move || {
        let (used, booked) = held(engine);
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        let room = admitted.and_then(|admitted| admitted.load_limits(0, MODEL));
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

/// Reports, upkeep and the victim's end must release the restate lock before locking the
/// ticket file to wake waiters or hand on room.
#[test]
fn a_report_the_upkeep_and_a_victims_end_at_once_all_end() {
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
            // A report sampled before a send but delivered after it ends can count it as in flight
            // until a later release, even without eviction (`RankCredit::start_ended`).
            let standing = sampled_now();
            thread::spawn(move || {
                let _its_end = its_end;
                let mut seen = 0;
                while !stop.load(Ordering::Relaxed) {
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
        let mut names = Vec::new();
        while names.len() < 3 {
            match ends.recv_timeout(Duration::from_secs(60)) {
                Ok(name) => {
                    stop.store(true, Ordering::Relaxed);
                    stood.wake_loops();
                    names.push(name);
                }
                Err(_) => {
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

#[tokio::test]
async fn a_room_that_no_ticket_takes_at_the_end_is_owed_to_the_upkeep() {
    let load_limits = json!({
        "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 90 }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000, "order": "first-fit", "starvation_threshold_ms": 4999 },
        { "priority": -5, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(document, queues));
    let members = PublishedList::new(pool(1));
    let ids = [7_u32; 60];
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
    let (stays, mut ends, out) = (
        stays.expect("room"),
        ends.expect("room"),
        out.expect("room"),
    );
    let wait = wait.expect("a band under the queue is listed");
    ends.sent(Side::Single);
    assert_eq!(held(engine).0, [100.0]);

    let small = held_back(place(-5, 40, None, false).0);
    assert!(
        put_out(&wait).is_some(),
        "the one listed request serves the arrival"
    );
    let large = held_back(place(-1, 60, None, false).0);
    assert_eq!(counted_out(engine), Some(1));

    drop(out);
    assert_eq!(stood(engine), (vec![vec![60.0]], 0));
    assert!(room_is_owed(engine));
    engine.sweep(Instant::now());
    assert_eq!(stood(engine), (vec![vec![60.0]], 0));
    assert!(room_is_owed(engine));

    drop(ends);
    engine.sweep(Instant::now());
    assert_eq!(stood(engine), (vec![vec![30.0]], 1));
    assert!(!room_is_owed(engine));
    assert_eq!(engine.turn(large).await, Turn::Now);
    engine.sweep(Instant::now());
    assert_eq!(stood(engine), (vec![vec![30.0]], 1), "one room, owed once");
    let (waits, _) = place(-5, 40, Some(small), false);
    assert!(matches!(waits.map(|_| ()), Err(Unplaced::Held(_))));
    drop((stays, wait));
}

#[test]
fn a_request_put_out_whose_worker_left_hands_no_room_on_at_its_end() {
    let engine = engine_of_two(4);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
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

#[test]
fn a_pairs_owing_listing_leaves_the_engine_at_the_upkeeps_pass() {
    let engine = engine_of_pairs(4, 1);
    let sides = Sides::two();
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

    out.sent(Side::Prefill);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        engine.listings.kept(),
        1,
        "the listing waits for the pair's next word"
    );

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

    drop(out);
    engine.sweep(Instant::now());
    let (placed, _) = place(-5, Some(ticket), false);
    let placed = placed.expect("its turn came");
    drop((stays, placed, wait));
}

struct Within {
    engine: OnceLock<&'static InProcess>,
    workers: Arc<[Arc<dyn Worker>]>,
    waits: bool,
    inside: AtomicBool,
    placed: Mutex<Vec<(Placement<'static>, Option<Preemptible>)>>,
}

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
    let mut catalog = StageRegistry::builtin().holding_requests();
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

fn engine_of_pairs_short_on(short: Side) -> &'static InProcess {
    let load_limit = |side: Side| {
        let held = if side == short { 2 } else { 8 };
        json!({
            "limit": held,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 50,
        })
    };
    let load_limits = json!({
        "prefill": [load_limit(Side::Prefill)],
        "decode": [load_limit(Side::Decode)],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    hosted(&putting_out(holding(presets, 1, load_limits, 8)))
}

fn a_dispatched_pair_is_put_out<'s>(
    engine: &'static InProcess,
    sides: &'s Sides,
) -> (Vec<Placement<'s>>, Placement<'s>, Preemptible, [Ticket; 2]) {
    let mut plain: Vec<_> = [0, 1, 0]
        .map(|at| pair_on(engine, sides, at, -100, None).expect("room"))
        .into();
    let (out, wait) = engine.preemptible(|| pair_on(engine, sides, 1, -100, None));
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
    let arrival = request(-5, 0, None, WorkerLists::Pair(sides.lists()));
    let tickets = [(); 2].map(|()| held_back(engine.place(&arrival)));
    assert!(put_out(&wait).is_some(), "the one listed pair is put out");
    assert_eq!(counted_out(engine), Some(1), "one pair, counted once");
    (plain, out, wait, tickets)
}

fn take_first_pair(
    engine: &'static InProcess,
    sides: &Sides,
    [first, behind]: [Ticket; 2],
) -> Placement<'static> {
    let waits = request(-5, 0, Some(behind), WorkerLists::Pair(sides.lists()));
    let still = engine.place(&waits).map(|_| ());
    assert!(
        matches!(still, Err(Unplaced::Held(_))),
        "one worker with room, and one turn out: {still:?}"
    );
    pair_on(engine, sides, 1, -5, Some(first)).expect("the room of the pair put out")
}

async fn one_room_went_on(
    engine: &'static InProcess,
    sides: &Sides,
    mut plain: Vec<Placement<'_>>,
    placed: Placement<'_>,
    behind: Ticket,
) {
    let waits = request(-5, 0, Some(behind), WorkerLists::Pair(sides.lists()));
    let waits_on = |why: &str| {
        let still = engine.place(&waits).map(|_| ());
        assert!(matches!(still, Err(Unplaced::Held(_))), "{why}: {still:?}");
    };
    assert!(!room_is_owed(engine), "one room, handed on once");
    waits_on("the short pool is full");
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 1),
        "three pairs run on, and the first ticket's pair took the fourth place"
    );
    waits_on("the pass found no worker with room, and no room owed");

    drop(plain.pop());
    assert_eq!(
        engine.turn(behind).await,
        Turn::Now,
        "ending the pair frees its worker and wakes the waiting ticket"
    );
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine),
        (vec![3.0, 3.0], 1),
        "a turn puts nothing on it"
    );
    let next = pair_on(engine, sides, 0, -5, Some(behind)).expect("its turn came");
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 2),
        "the second ticket's pair"
    );
    drop((next, placed, plain));
}

#[tokio::test]
async fn a_dispatched_pair_given_up_whole_hands_its_room_on_at_its_prefills_end() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Prefill), Sides::two());
    let (plain, out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    drop((out, wait));
    assert_eq!(
        held(engine),
        (vec![3.0, 4.0], 0),
        "the prefill left at the first word, and the decode stands until a pass"
    );
    let placed = take_first_pair(engine, &sides, tickets);
    one_room_went_on(engine, &sides, plain, placed, tickets[1]).await;
}

#[tokio::test]
async fn a_dispatched_pair_given_up_whole_hands_its_room_on_at_its_decodes_release() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Decode), Sides::two());
    let (plain, out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    drop((out, wait));
    assert_eq!(
        held(engine),
        (vec![3.0, 3.0], 0),
        "each word restated the pair's workers: both sides left"
    );
    let placed = take_first_pair(engine, &sides, tickets);
    one_room_went_on(engine, &sides, plain, placed, tickets[1]).await;
}

#[tokio::test]
async fn a_dispatched_pair_whose_prefill_ends_ahead_of_its_release_hands_one_room_on() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Prefill), Sides::two());
    let (plain, mut out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![3.0, 4.0], 0),
        "the prefill left, and its decode stands"
    );
    let placed = take_first_pair(engine, &sides, tickets);
    assert_eq!(
        held(engine),
        (vec![4.0, 5.0], 1),
        "the first ticket's pair, beside the decode of the pair put out"
    );
    engine.sweep(Instant::now());
    drop((out, wait));
    one_room_went_on(engine, &sides, plain, placed, tickets[1]).await;
}

#[tokio::test]
async fn a_room_owed_at_a_pairs_prefills_end_goes_on_at_its_release() {
    let (engine, sides) = (engine_of_pairs_short_on(Side::Decode), Sides::two());
    let (plain, mut out, wait, tickets) = a_dispatched_pair_is_put_out(engine, &sides);
    let end = ended_ok(Side::Prefill, out.id());
    out.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![3.0, 4.0], 0),
        "the prefill left, and its decode stands: no decode has room yet"
    );
    let waits = pair_on(engine, &sides, 1, -5, Some(tickets[0])).map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the first ticket waits on: {waits:?}"
    );
    assert!(room_is_owed(engine), "no ticket took the room at that word");
    drop((out, wait));
    let placed = take_first_pair(engine, &sides, tickets);
    one_room_went_on(engine, &sides, plain, placed, tickets[1]).await;
}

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
        waits_on("the pair's decode stands: no decode has room");
        assert_eq!(
            engine.listings.kept(),
            1,
            "the owing listing waits for the pair's next word"
        );
        let mut wait = Some(wait);
        if pass_between {
            engine.sweep(Instant::now());
        } else {
            wait = None;
        }
        assert_eq!(engine.listings.kept(), 0, "the owing listing left");
        assert!(room_is_owed(engine), "the room is the upkeep's");
        waits_on("the room is owed still");
        drop(out);
        let placed = take_first_pair(engine, &sides, tickets);
        engine.sweep(Instant::now());
        one_room_went_on(engine, &sides, plain, placed, tickets[1]).await;
        drop(wait);
    }
}

#[tokio::test]
async fn a_request_put_out_whose_worker_left_the_sums_hands_on_no_room_the_load_limit_lacks() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let single = |priority: i32, ticket: Option<Ticket>| {
        request(priority, 0, ticket, WorkerLists::Single(members.lent()))
    };
    let mut stays = single_on(engine, &members, 0, -100, None).expect("room");
    let (out, wait) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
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

    let worker = Arc::clone(&out.worker);
    worker.set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    assert_eq!(
        held(engine).0,
        [1.0],
        "one worker is counted, and its one send fills the load limit"
    );

    drop((out, wait));
    let waits = single(-5, Some(ticket));
    for pass in 0..2 {
        assert!(room_is_owed(engine), "pass {pass}: no ticket took the room");
        assert_eq!(
            held(engine).0,
            [1.0],
            "pass {pass}: no part entered: no worker has room"
        );
        let still = engine.place(&waits).map(|_| ());
        assert!(
            matches!(still, Err(Unplaced::Held(_))),
            "pass {pass}: the ticket waits on: {still:?}"
        );
        engine.sweep(Instant::now());
    }

    worker.set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert!(!room_is_owed(engine), "the pass handed the room on");
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "the send that stays: a turn puts nothing on a worker"
    );
    let placed = single_on(engine, &members, 1, -5, Some(ticket)).expect("its turn came");
    assert_eq!(
        held(engine),
        (vec![2.0], 1),
        "the send that stays, and the part of the ticket's request"
    );
    drop((stays, placed));
}

#[tokio::test]
async fn multiple_high_priority_arrivals_preempt_each_victim_as_promoted_to_head() {
    let document = holding(stock("round_robin"), 1, one_per_worker(), 8);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(4));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };

    let mut victims: Vec<_> = (0..4)
        .map(|at| {
            let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
            (at, placed.expect("room"), wait.expect("listed"))
        })
        .collect();

    let mut tickets = Vec::new();
    for _ in 0..4 {
        let (arrival, _) = place(-5, None);
        let Err(Unplaced::Held(ticket)) = arrival.map(|_| ()) else {
            panic!("the load limit is full: each burst arrival takes a ticket");
        };
        tickets.push(ticket);
    }
    assert_eq!(
        counted_out(engine),
        Some(1),
        "only the initial head preempts while all arrivals wait behind it"
    );

    let mut granted = Vec::new();
    for (step, ticket) in tickets.into_iter().enumerate() {
        let pos = victims
            .iter()
            .position(|(_, _, wait)| put_out(wait).is_some())
            .unwrap_or_else(|| {
                panic!("step {step}: promoted head must preempt a remaining victim")
            });
        let (at, victim_placed, victim_wait) = victims.remove(pos);
        drop(victim_placed);
        drop(victim_wait);

        let expected = u64::try_from((step + 2).min(4)).unwrap();
        assert_eq!(
            counted_out(engine),
            Some(expected),
            "step {step}: next promoted head preempts another victim"
        );
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let placed = single_on(engine, &members, at, -5, Some(ticket))
            .expect("promoted ticket takes the freed worker");
        granted.push(placed);
    }

    assert!(victims.is_empty());
    drop(granted);
}

#[tokio::test]
async fn canceling_head_ticket_promotes_next_arrival_to_preempt_a_remaining_victim() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(v0, w0), (v1, w1)] = two_listed(engine, &members);

    let (first, _) = place(-5, None);
    let Err(Unplaced::Held(t1)) = first.map(|_| ()) else {
        panic!("full: first arrival takes a ticket");
    };
    let (second, _) = place(-5, None);
    let Err(Unplaced::Held(t2)) = second.map(|_| ()) else {
        panic!("full: second arrival takes a ticket");
    };
    assert_eq!(counted_out(engine), Some(1));

    drop(engine.turn(t1));
    assert_eq!(
        counted_out(engine),
        Some(2),
        "canceling head promotes waiting ticket to preempt the remaining victim"
    );
    assert!(put_out(&w0).is_some() && put_out(&w1).is_some());

    drop((v0, w0));
    assert_eq!(engine.turn(t2).await, Turn::Now);
    drop((v1, w1));
}

#[tokio::test]
async fn promoted_head_preempts_second_victim_sharing_one_worker_after_first_turn_places() {
    let two_per_worker =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, two_per_worker, 8);
    let engine = hosted(&putting_out(document));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };

    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v0, w0) = (v0.expect("room"), w0.expect("listed"));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = (v1.expect("room"), w1.expect("listed"));

    let (first, _) = place(-5, None);
    let Err(Unplaced::Held(t1)) = first.map(|_| ()) else {
        panic!("worker full: first arrival takes a ticket");
    };
    let (second, _) = place(-5, None);
    let Err(Unplaced::Held(t2)) = second.map(|_| ()) else {
        panic!("worker full: second arrival takes a ticket");
    };
    assert_eq!(counted_out(engine), Some(1));

    let ((evicted_v, evicted_w), (remaining_v, remaining_w)) = if put_out(&w1).is_some() {
        ((v1, w1), (v0, w0))
    } else {
        assert!(put_out(&w0).is_some(), "one victim must be put out");
        ((v0, w0), (v1, w1))
    };
    drop((evicted_v, evicted_w));
    assert_eq!(engine.turn(t1).await, Turn::Now);

    let placed_first = single_on(engine, &members, 0, -5, Some(t1))
        .expect("first promoted ticket fills the shared worker");
    assert_eq!(
        counted_out(engine),
        Some(2),
        "promoted second ticket must preempt the co-located victim once the first turn fills the worker"
    );
    assert!(put_out(&remaining_w).is_some());

    drop((remaining_v, remaining_w));
    assert_eq!(engine.turn(t2).await, Turn::Now);
    let placed_second = single_on(engine, &members, 0, -5, Some(t2))
        .expect("second ticket takes the room freed by the co-located victim");
    drop((placed_first, placed_second));
}

#[tokio::test]
async fn aged_promoted_head_evicts_by_whole_ceiling_without_sizing() {
    let load_limits = json!({
        "single": [{ "limit": 10, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 80 }],
    });
    let document = holding(stock("round_robin"), 1, load_limits.clone(), 8);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000 },
        { "priority": -5, "size": 4, "timeout_ms": 5000, "order": "first-fit", "starvation_threshold_ms": 20, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 5000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(document, queues));
    let members = PublishedList::new(pool(1));
    let ids = [7_u32; 10];
    let place = |priority: i32, tokens: usize, ticket: Option<Ticket>, waits: bool| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, WorkerLists::Single(members.lent()))
        };
        if waits {
            engine.preemptible(|| engine.place(&request))
        } else {
            (engine.place(&request), None)
        }
    };
    let held_back = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected Held: {other:?}"),
    };

    let (v_old, w_old) = place(-100, 8, None, true);
    let (v_old, w_old) = (v_old.expect("old victim"), w_old.expect("old listed"));
    let (v_new, w_new) = place(-100, 2, None, true);
    let (v_new, w_new) = (v_new.expect("new victim"), w_new.expect("new listed"));

    let t_top = held_back(place(-1, 1, None, false).0);
    let t_aged = held_back(place(-5, 3, None, false).0);
    assert_eq!(counted_out(engine), None);

    tokio::time::sleep(Duration::from_millis(35)).await;
    drop(engine.turn(t_top));
    assert_eq!(counted_out(engine), Some(1));
    assert!(
        put_out(&w_new).is_some(),
        "aged promoted head must skip sizing and evict the newer 2-token victim"
    );
    assert!(
        put_out(&w_old).is_none(),
        "older 8-token victim must stay when the newer 2-token victim reopens the 80% ceiling"
    );
    drop((v_new, w_new));
    assert_eq!(engine.turn(t_aged).await, Turn::Now);
    drop((v_old, w_old));

    let document2 = holding(stock("round_robin"), 1, load_limits, 8);
    let queues2 = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000 },
        { "priority": -5, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "starvation_threshold_ms": 20, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "preemptible": "before_first_byte" },
    ]);
    let engine2 = hosted(&queued(document2, queues2));
    let members2 = PublishedList::new(pool(1));
    let place2 = |priority: i32, tokens: usize, ticket: Option<Ticket>, waits: bool| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..request(priority, 0, ticket, WorkerLists::Single(members2.lent()))
        };
        if waits {
            engine2.preemptible(|| engine2.place(&request))
        } else {
            (engine2.place(&request), None)
        }
    };
    let (v_res, w_res) = place2(-100, 2, None, true);
    let (v_res, w_res) = (v_res.expect("victim"), w_res.expect("listed"));
    let (top_fill, _) = place2(-1, 8, None, false);
    let top_fill = top_fill.expect("top fills remaining 8 tokens");
    let t_top2 = held_back(place2(-1, 1, None, false).0);
    let t_aged2 = held_back(place2(-5, 1, None, false).0);
    tokio::time::sleep(Duration::from_millis(35)).await;
    drop(engine2.turn(t_top2));
    assert_eq!(
        counted_out(engine2),
        Some(1),
        "aged promoted head must use whole ceiling (reopen 8) rather than reserved level ceiling (reopen 4)"
    );
    assert!(put_out(&w_res).is_some());
    drop((v_res, w_res, top_fill, engine2.turn(t_aged2)));
}

#[tokio::test]
async fn starved_exit_with_reserved_capacity_arrived_caller_evicts_for_promoted_lower_band() {
    #[derive(Debug)]
    struct RejectAll(Arc<AtomicBool>);
    impl Filter for RejectAll {
        fn name(&self) -> &'static str {
            "reject_all"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            !self.0.load(Ordering::SeqCst)
        }
    }

    let setup = || {
        let load_limits = json!({
            "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        });
        let mut document = holding(stock("round_robin"), 1, load_limits, 8);
        for profile in document.profiles.values_mut() {
            profile
                .filter
                .push(FilterSpec::Name("reject_all".to_owned()));
        }
        let queues = json!([
            { "priority": -1, "size": 4, "timeout_ms": 5000 },
            { "priority": -3, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "starvation_threshold_ms": 20 },
            { "priority": -5, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "can_preempt": true },
            { "priority": -11, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "preemptible": "before_first_byte" },
        ]);
        let reject = Arc::new(AtomicBool::new(false));
        let mut catalog = StageRegistry::builtin().holding_requests();
        let flag = Arc::clone(&reject);
        catalog
            .filter("reject_all", move || Box::new(RejectAll(Arc::clone(&flag))))
            .expect("free filter name");
        let applied =
            AppliedSpec::validate_in(&queued(document, queues), &catalog, &[]).expect("spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
        let members = PublishedList::new(pool(2));
        let listed = |at: usize| {
            let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
            (placed.expect("victim"), wait.expect("listed"))
        };
        let v0 = listed(0);
        let v1 = listed(0);
        let v2 = listed(1);
        let v3 = listed(1);
        (engine, members, reject, [v0, v1, v2, v3])
    };
    let decide = |engine: &'static InProcess,
                  members: &PublishedList,
                  priority: i32,
                  seed: u64,
                  stalled: &[u32],
                  at: Instant| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.seed = seed;
        req.constraints.stalled = stalled;
        let ask = Asks::of(req, Some(members));
        let (outcome, _) = engine
            .decide_at(&ask, || at)
            .expect("decision")
            .whole()
            .expect("whole decision");
        outcome.decision
    };
    let queued_ticket = |decision: Decision| match decision {
        Decision::Queue(queue) => Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        },
        other => panic!("expected Queue: {other:?}"),
    };

    // Case 1: top-band arrival pinned to the newest victim's worker (w1) records its pick first,
    // so the promoted head skips w1 (3/4, evicting leaves 2/4 closed for band -5) and evicts on w0.
    let (engine, members, _reject, [(v0, w0), (v1, w1), (v2, w2), (v3, w3)]) = setup();
    let t0 = Instant::now();
    let s = queued_ticket(decide(engine, &members, -3, 1, &[], t0));
    let h = queued_ticket(decide(engine, &members, -5, 2, &[], t0));
    assert_eq!(counted_out(engine), None, "head -3 has no preemption right");

    let later = t0 + Duration::from_millis(35);
    let arrived = decide(engine, &members, -1, 3, &[0], later);
    let pick = arrived.pick().expect("top-band arrival picks w1");
    assert_eq!(pick.targets.first().expect("target").position, 1);
    assert_eq!(
        counted_out(engine),
        Some(1),
        "promoted lower-band head must evict after top-band arrival records its pick"
    );
    assert!(
        put_out(&w3).is_none() && put_out(&w2).is_none(),
        "must not waste eviction on w1 after top-band arrival raised w1 to 3/4"
    );
    assert!(
        put_out(&w1).is_some(),
        "must evict newest victim on w0 (2/4 -> 1/4) so band -5 reopens"
    );
    let s_placed = single_on(engine, &members, 1, -3, Some(s)).expect("s takes its turn on w1");
    drop((v1, w1));
    assert_eq!(engine.turn(h).await, Turn::Now);
    drop((s_placed, v0, w0, v2, w2, v3, w3));

    // Case 2: if the top-band arrival fails placement (Shed), the deferred seek still runs.
    let (engine2, members2, reject2, [(v0, w0), (v1, w1), (v2, w2), (v3, w3)]) = setup();
    let s2 = queued_ticket(decide(engine2, &members2, -3, 11, &[], t0));
    let h2 = queued_ticket(decide(engine2, &members2, -5, 12, &[], t0));
    assert_eq!(counted_out(engine2), None);
    reject2.store(true, Ordering::SeqCst);
    let shed = decide(engine2, &members2, -1, 13, &[], later);
    reject2.store(false, Ordering::SeqCst);
    assert!(
        matches!(shed, Decision::Shed(_)),
        "rejecting all workers sheds the top-band arrival: {shed:?}"
    );
    assert_eq!(
        counted_out(engine2),
        Some(1),
        "deferred seek must still run when top-band arrival fails placement"
    );
    assert!(put_out(&w3).is_some());
    let s2_placed = single_on(engine2, &members2, 0, -3, Some(s2)).expect("s2 takes turn on w0");
    drop((v3, w3));
    assert_eq!(engine2.turn(h2).await, Turn::Now);
    drop((s2_placed, v0, w0, v1, w1, v2, w2));
}

#[tokio::test]
async fn dropping_starved_turn_during_arrived_filtering_does_not_evict_before_pick() {
    #[derive(Debug)]
    struct DropTurnOnce(
        Arc<Mutex<Option<(&'static InProcess, Ticket)>>>,
        Arc<AtomicBool>,
    );
    impl Filter for DropTurnOnce {
        fn name(&self) -> &'static str {
            "drop_turn_once"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if let Some((engine, ticket)) = self.0.lock().take() {
                drop(engine.turn(ticket));
                self.1
                    .store(counted_out(engine).is_some(), Ordering::SeqCst);
            }
            true
        }
    }

    let load_limits = json!({
        "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("drop_turn_once".to_owned()));
    }
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000 },
        { "priority": -3, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "starvation_threshold_ms": 20 },
        { "priority": -5, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "preemptible": "before_first_byte" },
    ]);
    let target = Arc::new(Mutex::new(None));
    let pre_pick_evicted = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let shared = Arc::clone(&target);
    let seen = Arc::clone(&pre_pick_evicted);
    catalog
        .filter("drop_turn_once", move || {
            Box::new(DropTurnOnce(Arc::clone(&shared), Arc::clone(&seen)))
        })
        .expect("free filter name");
    let applied = AppliedSpec::validate_in(&queued(document, queues), &catalog, &[]).expect("spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let members = PublishedList::new(pool(2));
    let listed = |at: usize| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        (placed.expect("victim"), wait.expect("listed"))
    };
    let (v0, w0) = listed(0);
    let (v1, w1) = listed(0);
    let (v2, w2) = listed(1);
    let (v3, w3) = listed(1);
    let decide = |priority: i32, seed: u64, stalled: &[u32], at: Instant| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.seed = seed;
        req.constraints.stalled = stalled;
        let ask = Asks::of(req, Some(&members));
        engine
            .decide_at(&ask, || at)
            .expect("decision")
            .whole()
            .expect("whole decision")
            .0
            .decision
    };
    let queued_ticket = |decision: Decision| match decision {
        Decision::Queue(queue) => Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        },
        other => panic!("expected Queue: {other:?}"),
    };

    let t0 = Instant::now();
    let s = queued_ticket(decide(-3, 1, &[], t0));
    let h = queued_ticket(decide(-5, 2, &[], t0));
    assert_eq!(counted_out(engine), None);

    *target.lock() = Some((engine, s));

    let arrived = decide(-1, 3, &[0], t0 + Duration::from_millis(35));
    let pick = arrived.pick().expect("top-band arrival picks w1");
    assert_eq!(pick.targets.first().expect("target").position, 1);
    assert!(
        !pre_pick_evicted.load(Ordering::SeqCst),
        "dropping engine.turn(s) during filtering must not evict before the arrival records its pick"
    );
    assert_eq!(counted_out(engine), Some(1));
    assert!(
        put_out(&w3).is_none() && put_out(&w2).is_none(),
        "must not waste eviction on w1 after top-band arrival raised w1 to 3/4"
    );
    assert!(
        put_out(&w1).is_some(),
        "must evict newest victim on w0 (2/4 -> 1/4) after arrival records pick on w1"
    );
    drop((v1, w1));
    assert_eq!(engine.turn(h).await, Turn::Now);
    drop((v0, w0, v2, w2, v3, w3));
}

#[tokio::test]
async fn promoted_head_expiring_during_arrived_filtering_does_not_evict() {
    #[derive(Debug)]
    struct DelayOnce(Arc<AtomicBool>);
    impl Filter for DelayOnce {
        fn name(&self) -> &'static str {
            "delay_once"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            if self.0.swap(false, Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(55));
            }
            true
        }
    }

    let load_limits = json!({
        "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("delay_once".to_owned()));
    }
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000 },
        { "priority": -3, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "starvation_threshold_ms": 20 },
        { "priority": -5, "size": 4, "timeout_ms": 40, "limit_percent": 50, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "preemptible": "before_first_byte" },
    ]);
    let armed = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let flag = Arc::clone(&armed);
    catalog
        .filter("delay_once", move || Box::new(DelayOnce(Arc::clone(&flag))))
        .expect("free filter name");
    let applied = AppliedSpec::validate_in(&queued(document, queues), &catalog, &[]).expect("spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let members = PublishedList::new(pool(2));
    let listed = |at: usize| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        (placed.expect("victim"), wait.expect("listed"))
    };
    let (v0, w0) = listed(0);
    let (v1, w1) = listed(0);
    let (v2, w2) = listed(1);
    let (v3, w3) = listed(1);
    let decide = |priority: i32, seed: u64, at: Instant| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.seed = seed;
        let ask = Asks::of(req, Some(&members));
        engine
            .decide_at(&ask, || at)
            .expect("decision")
            .whole()
            .expect("whole decision")
            .0
            .decision
    };
    let queued_ticket = |decision: Decision| match decision {
        Decision::Queue(queue) => Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        },
        other => panic!("expected Queue: {other:?}"),
    };

    let t0 = Instant::now();
    let s = queued_ticket(decide(-3, 1, t0));
    let h = queued_ticket(decide(-5, 2, t0));
    assert_eq!(counted_out(engine), None);

    armed.store(true, Ordering::SeqCst);
    let arrived = decide(-1, 3, t0 + Duration::from_millis(25));
    assert!(arrived.pick().is_some());
    assert_eq!(
        counted_out(engine),
        None,
        "promoted head whose deadline elapsed during filtering must not evict"
    );
    drop((
        engine.turn(s),
        engine.turn(h),
        v0,
        w0,
        v1,
        w1,
        v2,
        w2,
        v3,
        w3,
    ));
}

#[tokio::test]
async fn filter_panic_on_arrived_caller_drains_owed_wake_for_promoted_head() {
    let load_limits = json!({
        "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    for profile in document.profiles.values_mut() {
        profile
            .filter
            .push(FilterSpec::Name("panic_once".to_owned()));
    }
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000 },
        { "priority": -3, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "starvation_threshold_ms": 20 },
        { "priority": -5, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 5000, "limit_percent": 50, "preemptible": "before_first_byte" },
    ]);
    let armed = Arc::new(AtomicBool::new(false));
    let mut catalog = StageRegistry::builtin().holding_requests();
    let flag = Arc::clone(&armed);
    catalog
        .filter("panic_once", move || {
            Box::new(PanicOnceFilter(Arc::clone(&flag)))
        })
        .expect("free filter name");
    let applied = AppliedSpec::validate_in(&queued(document, queues), &catalog, &[]).expect("spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let members = PublishedList::new(pool(2));
    let listed = |at: usize| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        (placed.expect("victim"), wait.expect("listed"))
    };
    let (v0, w0) = listed(0);
    let (v1, w1) = listed(0);
    let (v2, w2) = listed(1);
    let (v3, w3) = listed(1);
    let decide = |priority: i32, seed: u64, at: Instant| {
        let mut req = stated();
        req.facts.priority = priority;
        req.facts.seed = seed;
        let ask = Asks::of(req, Some(&members));
        engine.decide_at(&ask, || at)
    };
    let queued_ticket = |decision: Decision| match decision {
        Decision::Queue(queue) => Ticket {
            id: queue.ticket,
            max_wait_micros: queue.max_wait_micros,
        },
        other => panic!("expected Queue: {other:?}"),
    };

    let t0 = Instant::now();
    let s = queued_ticket(
        decide(-3, 1, t0)
            .expect("s decision")
            .whole()
            .expect("whole")
            .0
            .decision,
    );
    let h = queued_ticket(
        decide(-5, 2, t0)
            .expect("h decision")
            .whole()
            .expect("whole")
            .0
            .decision,
    );
    assert_eq!(counted_out(engine), None);

    armed.store(true, Ordering::SeqCst);
    let fault = decide(-1, 3, t0 + Duration::from_millis(35));
    assert_eq!(fault.err(), Some(DecisionRefused::Faulted));
    assert_eq!(
        counted_out(engine),
        Some(1),
        "post-admission filter panic must drain owed wakes so the promoted head evicts immediately"
    );
    assert!(put_out(&w3).is_some());
    let s_placed = single_on(engine, &members, 0, -3, Some(s)).expect("s takes turn on w0");
    drop((v3, w3));
    assert_eq!(engine.turn(h).await, Turn::Now);
    drop((s_placed, v0, w0, v1, w1, v2, w2));
}

#[tokio::test]
async fn arrived_reservation_released_and_owed_when_old_order_seek_panics() {
    use std::task::Wake;

    struct PanicWaker;
    impl Wake for PanicWaker {
        fn wake(self: Arc<Self>) {
            panic!("old order victim waker panic");
        }
        fn wake_by_ref(self: &Arc<Self>) {
            panic!("old order victim waker panic");
        }
    }

    let load_limits = json!({
        "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 8);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 60_000 },
        { "priority": -3, "size": 4, "timeout_ms": 60_000, "limit_percent": 50, "starvation_threshold_ms": 1_000 },
        { "priority": -5, "size": 4, "timeout_ms": 60_000, "limit_percent": 50, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 60_000, "limit_percent": 50, "preemptible": "before_first_byte" },
    ]);
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&queued(document, queues), &catalog, &[]).expect("spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let old_workers: Arc<[Arc<dyn Worker>]> = ["http://old0", "http://old1"]
        .into_iter()
        .map(|u| ready_worker(u, "old"))
        .collect();
    let members_old = PublishedList::new(old_workers);
    let members = PublishedList::new(pool(2));
    let place_on = |list: &PublishedList, model: &'static str, at: usize| {
        let worker = &list.workers()[at];
        let rule = |candidate: &dyn Worker| candidate.url() == worker.url();
        let (placed, wait) = engine.preemptible(|| {
            let mut ask = PlaceRequest {
                admits: Some(&rule),
                ..request(-100, 0, None, WorkerLists::Single(list.lent()))
            };
            ask.model = model;
            engine.place(&ask).map(Placement::kept)
        });
        (placed.expect("victim"), wait.expect("listed"))
    };
    let (vo0, wo0) = place_on(&members_old, "old", 0);
    let (vo1, wo1) = place_on(&members_old, "old", 0);
    let (vo2, wo2) = place_on(&members_old, "old", 1);
    let (vo3, wo3) = place_on(&members_old, "old", 1);
    let (v0, w0) = place_on(&members, MODEL, 0);
    let (v1, w1) = place_on(&members, MODEL, 0);
    let (v2, w2) = place_on(&members, MODEL, 1);
    let (v3, w3) = place_on(&members, MODEL, 1);

    let queue_at =
        |list: &PublishedList, model: &'static str, priority: i32, seed: u64, at: Instant| {
            let mut req = stated();
            req.facts.model = model;
            req.facts.priority = priority;
            req.facts.seed = seed;
            let ask = Asks::of(req, Some(list));
            match engine
                .decide_at(&ask, || at)
                .expect("decision")
                .whole()
                .expect("whole")
                .0
                .decision
            {
                Decision::Queue(queue) => Ticket {
                    id: queue.ticket,
                    max_wait_micros: queue.max_wait_micros,
                },
                other => panic!("expected Queue: {other:?}"),
            }
        };

    let t0 = Instant::now() - Duration::from_secs(10);
    let a1 = queue_at(&members_old, "old", -3, 1, t0);
    let a2 = queue_at(&members_old, "old", -5, 2, t0);
    let s = queue_at(&members, MODEL, -3, 3, t0);
    let h = queue_at(&members, MODEL, -5, 4, t0);
    assert!(put_out(&w3).is_none());

    let fault = {
        let waker = Waker::from(Arc::new(PanicWaker));
        let mut cx = Context::from_waker(&waker);
        let mut old_wait = pin!(wo3.preempted());
        assert!(old_wait.as_mut().poll(&mut cx).is_pending());
        let ask = request(-1, 0, Some(a1), WorkerLists::Single(members.lent()));
        engine.place(&ask)
    };
    assert!(
        matches!(fault, Err(Unplaced::Refused(DecisionRefused::Faulted))),
        "expected Unplaced::Refused(Faulted): {fault:?}"
    );
    assert!(
        put_out(&w3).is_some(),
        "unwind in old-order seek must release new-order Arrived reservation and drain owed wake"
    );

    let s_placed = single_on(engine, &members, 0, -3, Some(s)).expect("s takes turn on w0");
    drop((v3, w3));
    assert_eq!(engine.turn(h).await, Turn::Now);
    drop((a2, s_placed, vo0, wo0, vo1, wo1, vo2, wo2, vo3, wo3));
    drop((v0, w0, v1, w1, v2, w2));
}

fn list_standing(engine: &InProcess) -> usize {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted().expect("an admission");
    let room = admitted
        .load_limits(0, MODEL)
        .expect("the model's load limits");
    room.put_out_list().expect("a list").held().1
}

fn engine_of_pairs_with_limits(load_limits: Value, later: bool) -> &'static InProcess {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = putting_out(holding(presets, 1, load_limits, 8));
    if later {
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    }
    hosted(&document)
}

#[tokio::test]
async fn a_pair_whose_prefill_ended_stays_preemptible_during_decode_and_hands_its_room_on() {
    use crate::tracking::{PlacedPair, Stated};

    for decode_only in [true, false] {
        for via_placed_pair in [false, true] {
            let load_limits = if decode_only {
                json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] })
            } else {
                json!({
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
                })
            };
            let engine = engine_of_pairs_with_limits(load_limits, false);
            let sides = Sides::two();
            let case = format!("decode_only={decode_only}, via_placed_pair={via_placed_pair}");
            let first = pair_on(engine, &sides, 0, -100, None).expect("room on worker 0");
            let (listed, wait) = engine.preemptible(|| pair_on(engine, &sides, 1, -100, None));
            let (mut listed, wait) = (listed.expect("room on worker 1"), wait.expect("listed"));

            let split = if via_placed_pair {
                let pair = PlacedPair::by_engine(listed, Stated::nothing()).expect("pair");
                let prefill_guard = pair.prefill.guard(None);
                let decode_guard = pair.decode.guard(None);
                drop(prefill_guard);
                Ok((pair, decode_guard))
            } else {
                listed.sent(Side::Prefill);
                listed.sent(Side::Decode);
                let end = ended_ok(Side::Prefill, listed.id());
                listed.ended(Side::Prefill, end);
                Err(listed)
            };

            engine.sweep(Instant::now());
            assert_eq!(engine.listings.kept(), 1, "{case}: decode still running");
            assert_eq!(list_standing(engine), 1, "{case}: still listed for decode");

            let Err(Unplaced::Held(ticket)) = pair_on(engine, &sides, 1, -5, None) else {
                panic!("{case}: decode worker 1 is full");
            };
            assert_eq!(
                counted_out(engine),
                Some(1),
                "{case}: evicted during decode"
            );
            assert!(put_out(&wait).is_some(), "{case}: wait notified");
            assert!(!wait.first_byte(), "{case}: no first byte may go");

            match split {
                Ok((pair, decode_guard)) => {
                    drop(decode_guard);
                    drop(pair);
                }
                Err(mut placement) => {
                    let cancelled = Outcome {
                        side: Side::Decode,
                        served: placement.decode_id().expect("decode worker"),
                        ..Outcome::reported(499, TransportClass::Cancelled)
                    };
                    placement.ended(Side::Decode, cancelled);
                    drop(placement);
                }
            }
            assert_eq!(engine.listings.kept(), 0, "{case}: listing cleaned up");
            assert_eq!(list_standing(engine), 0, "{case}: list cleaned up");
            assert_eq!(
                engine.turn(ticket).await,
                Turn::Now,
                "{case}: decode end hands room on"
            );
            let placed = pair_on(engine, &sides, 1, -5, Some(ticket)).expect("its turn came");
            drop((first, placed, wait));
            assert_eq!(engine.listings.kept(), 0, "{case}: no listing leaked");
        }
    }
}

#[test]
fn a_pair_under_a_decode_limit_stops_preemption_at_first_byte_and_cleans_up_at_decode_end() {
    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    // First byte committed before arrival prevents decode-phase eviction and leaves no listing.
    let engine = engine_of_pairs_with_limits(decode_only(), false);
    let sides = Sides::two();
    let first = pair_on(engine, &sides, 0, -100, None).expect("room");
    let (listed, wait) = engine.preemptible(|| pair_on(engine, &sides, 1, -100, None));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(
        engine.listings.kept(),
        1,
        "still listed ahead of first byte"
    );
    assert!(wait.commit(), "first byte commits before eviction");
    assert_eq!(list_standing(engine), 0, "committed leaves live list");
    let arrival = pair_on(engine, &sides, 1, -5, None);
    assert!(matches!(arrival, Err(Unplaced::Held(_))));
    assert_eq!(counted_out(engine), None, "committed decode is spared");
    assert!(put_out(&wait).is_none());
    let decode_end = ended_ok(Side::Decode, listed.decode_id().expect("decode"));
    listed.ended(Side::Decode, decode_end);
    assert_eq!(engine.listings.kept(), 0, "decode end drops listing");
    drop((first, listed, wait));

    // Normal decode completion without explicit commit removes the listing cleanly.
    let engine = engine_of_pairs_with_limits(decode_only(), false);
    let sides = Sides::two();
    let first = pair_on(engine, &sides, 0, -100, None).expect("room");
    let (listed, wait) = engine.preemptible(|| pair_on(engine, &sides, 1, -100, None));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(engine.listings.kept(), 1);
    let decode_end = ended_ok(Side::Decode, listed.decode_id().expect("decode"));
    listed.ended(Side::Decode, decode_end);
    assert_eq!(engine.listings.kept(), 0, "decode completion drops listing");
    assert_eq!(list_standing(engine), 0);
    engine.sweep(Instant::now());
    let third = pair_on(engine, &sides, 1, -100, None).expect("decode worker free");
    let arrival = pair_on(engine, &sides, 1, -5, None);
    assert!(matches!(arrival, Err(Unplaced::Held(_))));
    assert_eq!(counted_out(engine), None);
    assert!(put_out(&wait).is_none());
    drop((first, listed, third, wait));
}

#[tokio::test]
async fn an_after_prefill_pair_keeps_its_listing_past_prefill_only_once_its_decode_is_issued() {
    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(
        engine.listings.kept(),
        0,
        "after-prefill with no decode call must not leak listing"
    );
    assert_eq!(list_standing(engine), 0);
    drop((listed, wait));

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    assert_eq!(listed.decode_again(&sides.request(true)), Ok(()));
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(engine.listings.kept(), 1, "issued decode remains listed");
    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("the one ready decode worker is full");
    };
    assert_eq!(counted_out(engine), Some(1));
    assert!(put_out(&wait).is_some());
    drop(listed);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop(wait);
}

#[test]
fn a_pair_under_a_prefill_only_limit_releases_its_listing_when_prefill_completes() {
    let load_limits =
        json!({ "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = engine_of_pairs_with_limits(load_limits, false);
    let sides = Sides::two();
    let first = pair_on(engine, &sides, 0, -100, None).expect("room on worker 0");
    let (listed, wait) = engine.preemptible(|| pair_on(engine, &sides, 1, -100, None));
    let (mut listed, wait) = (listed.expect("room on worker 1"), wait.expect("listed"));
    assert_eq!(engine.listings.kept(), 1);
    listed.sent(Side::Prefill);
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(
        engine.listings.kept(),
        0,
        "prefill-only limit releases listing at prefill completion"
    );
    assert_eq!(list_standing(engine), 0, "no live listing remains");
    engine.sweep(Instant::now());
    let third = pair_on(engine, &sides, 1, -100, None).expect("prefill worker 1 reopened");
    let arrival = pair_on(engine, &sides, 1, -5, None);
    assert!(matches!(arrival, Err(Unplaced::Held(_))));
    assert_eq!(
        counted_out(engine),
        None,
        "completed prefill is not evicted"
    );
    assert!(put_out(&wait).is_none());
    assert!(wait.first_byte());
    let decode_end = ended_ok(Side::Decode, listed.decode_id().expect("decode"));
    listed.ended(Side::Decode, decode_end);
    assert_eq!(engine.listings.kept(), 0);
    drop((first, listed, third, wait));
}

#[tokio::test]
async fn an_epd_request_stays_preemptible_during_decode_after_prefill_completes() {
    use crate::{
        engine::{framework::EncodeItems, EncodeLists, EncoderFacts, Identity},
        store::EncodeHandoff,
        tracking::{PlacedPair, Stated},
    };

    let load_limits =
        json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&putting_out(holding(presets, 1, load_limits, 8)));
    let sides = Sides::two();
    let encoders = PublishedList::new(pool(1));
    let keys = [Identity::hashed(1)];
    let facts = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }];
    let place_epd = |at: usize, priority: i32, ticket: Option<Ticket>| {
        let rule = |candidate: &dyn Worker| {
            sides
                .published
                .iter()
                .any(|side| candidate.url() == side.workers()[at].url())
                || candidate.url() == encoders.workers()[0].url()
        };
        let lists = EncodeLists {
            pair: sides.lists(),
            encoders: encoders.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &facts,
            prefill_classes: &[1, 1],
            prepared_input: false,
        };
        let ask = PlaceRequest {
            admits: Some(&rule),
            encode: Some(EncodeItems {
                keys: &keys,
                ..EncodeItems::default()
            }),
            ..request(priority, 0, ticket, WorkerLists::Encode(lists))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let first = place_epd(0, -100, None).expect("room on worker 0");
    let (listed, wait) = engine.preemptible(|| place_epd(1, -100, None));
    let (listed, wait) = (listed.expect("room on worker 1"), wait.expect("listed"));
    let pair = PlacedPair::by_engine(listed, Stated::nothing()).expect("epd pair");
    let prefill_guard = pair.prefill.guard(None);
    let decode_guard = pair.decode.guard(None);
    drop(prefill_guard);

    engine.sweep(Instant::now());
    assert_eq!(engine.listings.kept(), 1, "epd decode still running");
    let Err(Unplaced::Held(ticket)) = place_epd(1, -5, None) else {
        panic!("decode worker 1 is full");
    };
    assert_eq!(counted_out(engine), Some(1), "epd evicted during decode");
    assert!(put_out(&wait).is_some());
    drop(decode_guard);
    drop(pair);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place_epd(1, -5, Some(ticket)).expect("its turn came");
    drop((first, placed, wait));
}

#[tokio::test]
async fn a_failed_after_prefill_decode_retry_keeps_the_pair_preemptible_and_leaks_nothing() {
    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    // Failed decode commit restores the listing so a retry stays preemptible during decode.
    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    let reject = |_: &dyn Worker| false;
    let failed = PlaceRequest {
        admits: Some(&reject),
        ..sides.request(true)
    };
    assert_eq!(listed.decode_again(&failed), Err(Unplaced::NoWorkers));
    assert_eq!(engine.listings.kept(), 1, "listing survives failed retry");
    assert_eq!(listed.decode_again(&sides.request(true)), Ok(()));
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("decode worker is full");
    };
    assert_eq!(counted_out(engine), Some(1));
    assert!(put_out(&wait).is_some());
    drop(listed);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop(wait);

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);
    let failed = PlaceRequest {
        admits: Some(&reject),
        ..sides.request(true)
    };
    assert_eq!(listed.decode_again(&failed), Err(Unplaced::NoWorkers));
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    drop((listed, wait));
}

#[test]
fn dropping_an_unissued_decode_from_a_split_after_prefill_pair_releases_the_listing() {
    use crate::tracking::{PlacedPair, Stated};

    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    for decode_first in [true, false] {
        let engine = engine_of_pairs_with_limits(decode_only(), true);
        let sides = Sides::two();
        sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
        let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
        let (listed, wait) = (listed.expect("room"), wait.expect("listed"));
        let PlacedPair {
            prefill, decode, ..
        } = PlacedPair::by_engine(listed, Stated::nothing()).expect("pair");
        let prefill_guard = prefill.guard(None);

        if decode_first {
            drop(decode);
            drop(prefill_guard);
            drop(prefill);
        } else {
            drop(prefill_guard);
            drop(prefill);
            drop(decode);
        }

        engine.sweep(Instant::now());
        assert_eq!(
            engine.listings.kept(),
            0,
            "decode_first={decode_first}: finished pair must not remain listed"
        );
        assert_eq!(
            list_standing(engine),
            0,
            "decode_first={decode_first}: finished pair must leave live list"
        );

        let next = engine
            .place(&sides.request(true))
            .expect("decode worker reopened");
        let high = PlaceRequest {
            priority: -5,
            ..sides.request(true)
        };
        assert!(matches!(engine.place(&high), Err(Unplaced::Held(_))));
        assert_eq!(
            counted_out(engine),
            None,
            "decode_first={decode_first}: finished pair must not be evicted"
        );
        assert!(put_out(&wait).is_none());
        drop((next, wait));
    }
}

#[tokio::test]
async fn an_after_prefill_decode_moving_to_another_worker_updates_and_restores_its_listing() {
    use crate::engine::records::worker_id;

    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d1 = worker_id(sides.published[1].workers()[1].as_ref());
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    let first_id = listed.decode_id().expect("initial decode");
    let first_idx = usize::from(first_id != d0);
    let other_idx = 1 - first_idx;
    let other_id = if other_idx == 0 { d0 } else { d1 };
    listed.sent(Side::Prefill);
    sides.published[1].workers()[first_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    assert_eq!(listed.decode_again(&sides.request(true)), Ok(()));
    assert_eq!(
        listed.decode_id(),
        Some(other_id),
        "decode_again moves to the other decode worker"
    );
    listed.sent(Side::Decode);
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(engine.listings.kept(), 1, "moved decode stays listed");
    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("moved decode worker is full");
    };
    assert_eq!(
        counted_out(engine),
        Some(1),
        "arrival blocked on moved decode worker evicts the pair"
    );
    assert!(put_out(&wait).is_some());
    drop(listed);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..high
        })
        .expect("its turn came on the moved decode worker");
    assert_eq!(placed.decode_id(), Some(other_id));
    drop((placed, wait));

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d1 = worker_id(sides.published[1].workers()[1].as_ref());
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    let first_idx = usize::from(listed.decode_id() != Some(d0));
    let other_idx = 1 - first_idx;
    let other_id = if other_idx == 0 { d0 } else { d1 };
    listed.sent(Side::Prefill);
    sides.published[1].workers()[first_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    let tried = std::cell::Cell::new(None);
    let reject = |worker: &dyn Worker| {
        tried.set(Some(worker_id(worker)));
        false
    };
    let failed = PlaceRequest {
        admits: Some(&reject),
        ..sides.request(true)
    };
    assert_eq!(listed.decode_again(&failed), Err(Unplaced::NoWorkers));
    assert_eq!(
        tried.get(),
        Some(other_id),
        "failed decode_again targeted the moved decode worker"
    );
    sides.published[1].workers()[first_idx].set_status(WorkerStatus::Ready);
    sides.published[1].workers()[other_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("original decode worker holds restored booking");
    };
    assert_eq!(
        counted_out(engine),
        Some(1),
        "commit failure restored listing to original decode worker"
    );
    assert!(put_out(&wait).is_some());
    drop(listed);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop(wait);
}

#[tokio::test]
async fn an_after_prefill_pair_whose_prefill_ends_before_decode_dispatch_stays_preemptible() {
    use crate::{
        engine::records::worker_id,
        tracking::{PlacedPair, Stated},
    };

    let decode_only =
        || json!({ "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });

    let engine = engine_of_pairs_with_limits(decode_only(), true);
    let sides = Sides::two();
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d1 = worker_id(sides.published[1].workers()[1].as_ref());
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (listed, wait) = (listed.expect("room"), wait.expect("listed"));
    let first_idx = usize::from(listed.decode_id() != Some(d0));
    let other_id = if first_idx == 0 { d1 } else { d0 };
    let PlacedPair {
        prefill, decode, ..
    } = PlacedPair::by_engine(listed, Stated::nothing()).expect("pair");
    let prefill_guard = prefill.guard(None);
    let ahead = decode.ahead(None);
    sides.published[1].workers()[first_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    drop(prefill_guard);
    drop(prefill);

    // `Of::decode_again` delivers the held prefill end immediately after issue, ahead of dispatch.
    let (moved, ahead) = decode.decode_again(ahead, |side, _, _| {
        side.decode_again(&sides.request(true)).ok()
    });
    let moved = moved.expect("decode issued");
    assert_eq!(worker_id(moved.worker().as_ref()), other_id);
    assert_eq!(
        engine.listings.kept(),
        1,
        "issue-time decode_owed keeps listing when prefill ends before decode dispatch"
    );
    assert_eq!(list_standing(engine), 1);

    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("moved decode worker is full");
    };
    assert_eq!(counted_out(engine), Some(1));
    assert!(put_out(&wait).is_some());

    drop((ahead, moved, decode));
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..high
        })
        .expect("waiting ticket gets its turn after unsent decode drops");
    assert_eq!(placed.decode_id(), Some(other_id));
    drop((placed, wait));
}

#[tokio::test]
async fn an_after_prefill_decode_dispatched_at_fallback_index_updates_its_listing() {
    use crate::engine::records::worker_id;

    let decode_two =
        json!({ "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });

    let engine = engine_of_pairs_with_limits(decode_two, true);
    let sides = Sides::two();
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let (listed, wait) = engine.preemptible(|| engine.place(&sides.request(true)));
    let (mut listed, wait) = (listed.expect("room"), wait.expect("listed"));
    listed.sent(Side::Prefill);

    let passed = std::cell::Cell::new(None);
    let skip_first = |worker: &dyn Worker| {
        let id = worker_id(worker);
        match passed.get() {
            None => {
                passed.set(Some(id));
                false
            }
            Some(first) => id != first,
        }
    };
    let fallback = PlaceRequest {
        admits: Some(&skip_first),
        ..sides.request(true)
    };
    assert_eq!(listed.decode_again(&fallback), Ok(()));
    let passed_id = passed.get().expect("walk rejected targets[0]");
    let first_target = listed
        .lease_mut()
        .expect("leased")
        .decision()
        .pick()
        .expect("pick")
        .targets
        .first()
        .expect("first target")
        .pair
        .expect("pair")
        .decode_id;
    assert_eq!(
        first_target, passed_id,
        "decode_listed counted targets[0] before walk fell back to index 1"
    );
    let taken_id = listed.decode_id().expect("fallback decode");
    assert_ne!(taken_id, passed_id, "walk took target_index 1");

    listed.sent(Side::Decode);
    let passed_idx = usize::from(passed_id != d0);
    sides.published[1].workers()[passed_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    let fill = engine
        .place(&sides.request(true))
        .expect("second slot fills fallback decode worker");
    assert_eq!(fill.decode_id(), Some(taken_id));
    let prefill_end = ended_ok(Side::Prefill, listed.id());
    listed.ended(Side::Prefill, prefill_end);
    assert_eq!(engine.listings.kept(), 1, "fallback decode stays listed");

    let high = PlaceRequest {
        priority: -5,
        ..sides.request(true)
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&high) else {
        panic!("fallback decode worker is full");
    };
    assert_eq!(
        counted_out(engine),
        Some(1),
        "arrival blocked on index-1 decode worker evicts the pair"
    );
    assert!(put_out(&wait).is_some());
    drop(listed);
    assert_eq!(engine.listings.kept(), 0);
    assert_eq!(list_standing(engine), 0);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..high
        })
        .expect("its turn came on the fallback decode worker");
    assert_eq!(placed.decode_id(), Some(taken_id));
    drop((fill, placed, wait));
}

#[test]
fn moving_a_decode_listing_updates_worker_and_token_credit_atomically() {
    use crate::engine::records::worker_id;

    let load_limits = json!({
        "decode": [{
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 50,
        }],
    });
    let engine = engine_of_pairs_with_limits(load_limits, true);
    let sides = Sides::two();
    let ids = [1_u32; 105];
    let sized = |tokens: usize| Prompt {
        tokens: Some(&ids[..tokens]),
        ..Prompt::NONE
    };
    let d0 = worker_id(sides.published[1].workers()[0].as_ref());
    let d1 = worker_id(sides.published[1].workers()[1].as_ref());

    let (listed, wait) = engine.preemptible(|| {
        let ask = PlaceRequest {
            prompt: sized(90),
            ..sides.request(true)
        };
        engine.place(&ask)
    });
    let (mut listed, wait) = (listed.expect("room on worker A"), wait.expect("listed"));
    let first_id = listed.decode_id().expect("initial decode");
    let first_idx = usize::from(first_id != d0);
    let other_idx = 1 - first_idx;
    let other_id = if other_idx == 0 { d0 } else { d1 };
    listed.sent(Side::Prefill);

    sides.published[1].workers()[first_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    let mut fill = engine
        .place(&PlaceRequest {
            prompt: sized(10),
            ..sides.request(true)
        })
        .expect("room on worker B for initial booking");
    assert_eq!(fill.decode_id(), Some(other_id));
    fill.sent(Side::Prefill);
    assert_eq!(
        fill.decode_again(&PlaceRequest {
            prompt: sized(105),
            ..sides.request(true)
        }),
        Ok(())
    );
    fill.sent(Side::Decode);
    engine.sweep(Instant::now());

    let room = engine
        .in_force()
        .spec
        .engine()
        .admitted()
        .expect("admitted")
        .load_limits(0, MODEL)
        .expect("load limits");
    assert_eq!(
        room.put_out(-5, None),
        None,
        "booking on unavailable worker A cannot reopen B"
    );

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let stop = AtomicBool::new(false);
    let evicted = AtomicBool::new(false);
    let checks = AtomicUsize::new(0);
    let started = std::sync::Barrier::new(2);
    let reject = |_: &dyn Worker| false;
    let failed = PlaceRequest {
        admits: Some(&reject),
        prompt: sized(20),
        ..sides.request(true)
    };
    thread::scope(|scope| {
        let _stop = Stop(&stop);
        scope.spawn(|| {
            started.wait();
            while !stop.load(Ordering::Acquire) {
                if room.put_out(-5, None).is_some() {
                    evicted.store(true, Ordering::Release);
                    break;
                }
                checks.fetch_add(1, Ordering::Release);
            }
        });
        started.wait();
        for round in 0..20_000 {
            if evicted.load(Ordering::Acquire) {
                break;
            }
            assert_eq!(listed.decode_again(&failed), Err(Unplaced::NoWorkers));
            if round == 0 || round == 10_000 {
                let seen = checks.load(Ordering::Acquire);
                let deadline = Instant::now() + Duration::from_secs(5);
                while checks.load(Ordering::Acquire) < seen + 2 && !evicted.load(Ordering::Acquire)
                {
                    assert!(
                        Instant::now() < deadline,
                        "reader must complete a check between writer iterations"
                    );
                    thread::yield_now();
                }
            }
        }
    });

    assert!(
        !evicted.load(Ordering::Acquire),
        "arrival must not evict moved 20-token decode on B using worker A's 90-token credit"
    );
    assert!(put_out(&wait).is_none());

    sides.published[1].workers()[first_idx].set_status(WorkerStatus::Ready);
    sides.published[1].workers()[other_idx].set_status(WorkerStatus::NotReady);
    engine.sweep(Instant::now());
    let fill_a = engine
        .place(&PlaceRequest {
            prompt: sized(10),
            ..sides.request(true)
        })
        .expect("remaining 10 tokens fill worker A");
    assert_eq!(fill_a.decode_id(), Some(first_id));
    assert_eq!(
        room.put_out(-5, None),
        Some(-100),
        "restored 90-token listing reopens worker A at the 50-token threshold"
    );
    assert!(put_out(&wait).is_some());
    drop((fill, fill_a, listed, wait));
}

#[test]
fn pd_booking_rollback_during_routine_wake_retries_in_flight_eviction_without_rearming_parked() {
    use crate::engine::{
        framework::admission::{
            at_the_put_out_look, between,
            booked::{Measure, DECODES},
            put_out::PutOut,
            BandEntries, LoadLimits, TicketEnd,
        },
        in_process::tickets::{Admitted, Asked, Room, Terms, Tickets},
    };

    struct RollbackRoom<'a> {
        limits: &'a Arc<LoadLimits>,
        calls: &'a AtomicUsize,
        first_turns_out: &'a AtomicBool,
        look_done_tx: &'a Mutex<Option<mpsc::Sender<()>>>,
    }

    impl Room for RollbackRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            Room::holds(self.limits, band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::arrives(self.limits, part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            Room::book(self.limits, part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::candidate(self.limits, part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            Room::measure(self.limits, band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            Room::unbook(self.limits, part, pools);
        }
        fn has_turns_out(&self) -> bool {
            Room::has_turns_out(self.limits)
        }
        fn take_released(&self) -> bool {
            Room::take_released(self.limits)
        }
        fn unstaffed(&self) -> bool {
            Room::unstaffed(self.limits)
        }
        fn unlisted(&self) -> bool {
            Room::unlisted(self.limits)
        }
        fn number(&self) -> u64 {
            Room::number(self.limits)
        }
        fn waits(&self, any: bool) {
            Room::waits(self.limits, any);
        }
        fn terms(&self) -> Terms {
            Room::terms(self.limits)
        }
        fn entries(&self) -> &BandEntries {
            Room::entries(self.limits)
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            Room::ended(self.limits, band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::put_out(self.limits, part, pools, band)
        }
        fn put_out_checked(&self, part: Part, pools: u8, band: i32, aged: bool) -> PutOut {
            self.put_out_for(part, pools, band, aged, true)
        }
        fn put_out_for(
            &self,
            part: Part,
            pools: u8,
            band: i32,
            aged: bool,
            scan_open: bool,
        ) -> PutOut {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let res = Room::put_out_for(self.limits, part, pools, band, aged, scan_open);
            if n == 1 {
                self.first_turns_out
                    .store(res == PutOut::TurnsOut, Ordering::SeqCst);
                if let Some(tx) = self.look_done_tx.lock().take() {
                    let _ = tx.send(());
                }
            }
            res
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            Room::sought(self.limits, band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            Room::took_turn(self.limits, part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            Room::owing(self.limits)
        }
    }

    struct RollbackRooms<'a> {
        limits: &'a Arc<LoadLimits>,
        calls: &'a AtomicUsize,
        first_turns_out: &'a AtomicBool,
        look_done_tx: &'a Mutex<Option<mpsc::Sender<()>>>,
    }

    impl Rooms for RollbackRooms<'_> {
        type Room<'a>
            = RollbackRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == "batch" && model == MODEL).then_some(RollbackRoom {
                limits: self.limits,
                calls: self.calls,
                first_turns_out: self.first_turns_out,
                look_done_tx: self.look_done_tx,
            })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    // Two free prefills (limit 2 each), one free decode + one full decode holding a listed victim,
    // and one pair turn out so only decode is closed.
    let engine = engine_of_pairs(2, 1);
    let sides = Sides::two();
    let (victim, wait) = engine.preemptible(|| pair_on(engine, &sides, 1, -100, None));
    let (victim, wait) = (victim.expect("victim pair"), wait.expect("listed"));
    let doc = engine.in_force();
    let limits = doc
        .spec
        .engine()
        .admitted()
        .expect("admitted")
        .load_limits(0, MODEL)
        .expect("limits");
    assert!(LoadLimits::book(&limits, Part::default(), FIRST | DECODES));

    let tickets = Arc::new(Tickets::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let first_turns_out = Arc::new(AtomicBool::new(false));
    let (start_tx, start_rx) = mpsc::channel();
    let (bumped_tx, bumped_rx) = mpsc::channel();
    let (look_done_tx, look_done_rx) = mpsc::channel();
    let look_done = Arc::new(Mutex::new(Some(look_done_tx)));
    let now = Instant::now();

    let (t_bg, l_bg, c_bg, f_bg, d_bg) = (
        Arc::clone(&tickets),
        Arc::clone(&limits),
        Arc::clone(&calls),
        Arc::clone(&first_turns_out),
        Arc::clone(&look_done),
    );
    let sweeper = thread::spawn(move || {
        start_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("start sweep");
        let step = AtomicUsize::new(0);
        let bumped_tx = Mutex::new(Some(bumped_tx));
        let look_done_rx = Mutex::new(Some(look_done_rx));
        between(move || {
            if step.fetch_add(1, Ordering::SeqCst) == 0 {
                if let Some(tx) = bumped_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = look_done_rx.lock().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
            }
        });
        let rooms = RollbackRooms {
            limits: &l_bg,
            calls: &c_bg,
            first_turns_out: &f_bg,
            look_done_tx: &d_bg,
        };
        t_bg.sweep(&rooms, now);
    });

    at_the_put_out_look(move || {
        start_tx.send(()).expect("signal sweep");
        bumped_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("prefill turns_out bumped");
    });
    let room = RollbackRoom {
        limits: &limits,
        calls: &calls,
        first_turns_out: &first_turns_out,
        look_done_tx: &look_done,
    };
    let rooms = RollbackRooms {
        limits: &limits,
        calls: &calls,
        first_turns_out: &first_turns_out,
        look_done_tx: &look_done,
    };
    let ask = Asked {
        admission: "batch",
        model: MODEL,
        band: -5,
        part: Part::default(),
        pools: FIRST | DECODES,
        seed: 1,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };
    let Admitted::Held { id, .. } = tickets.admit(&ask, &room, &rooms, now) else {
        panic!("PD head must queue while pair turn closes decode");
    };
    sweeper.join().expect("sweeper finished");

    assert!(
        first_turns_out.load(Ordering::SeqCst),
        "first holds recheck must observe transient prefill closure and return TurnsOut"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "in-flight Claimed head must retry immediately after routine sweep booking rollback"
    );
    assert!(
        put_out(&wait).is_some(),
        "retry after booking rollback must evict eligible decode victim"
    );
    assert!(tickets.give_up(id, &rooms, now));
    LoadLimits::unbook(&limits, FIRST | DECODES);
    drop((victim, wait));

    // Converse: an already-parked TurnsOut head must NOT be rearmed by a routine sweep rollback.
    let engine2 = engine_of_pairs(2, 2);
    let sides2 = Sides::two();
    sides2.published[1].workers()[0].set_status(WorkerStatus::NotReady);
    let (victim2, wait2) = engine2.preemptible(|| pair_on(engine2, &sides2, 1, -100, None));
    let (victim2, wait2) = (victim2.expect("victim2"), wait2.expect("listed2"));
    let doc2 = engine2.in_force();
    let limits2 = doc2
        .spec
        .engine()
        .admitted()
        .expect("admitted2")
        .load_limits(0, MODEL)
        .expect("limits2");
    assert!(LoadLimits::book(&limits2, Part::default(), FIRST | DECODES));
    let tickets2 = Tickets::default();
    let calls2 = AtomicUsize::new(0);
    let first_to2 = AtomicBool::new(false);
    let done2 = Mutex::new(None);
    let room2 = RollbackRoom {
        limits: &limits2,
        calls: &calls2,
        first_turns_out: &first_to2,
        look_done_tx: &done2,
    };
    let rooms2 = RollbackRooms {
        limits: &limits2,
        calls: &calls2,
        first_turns_out: &first_to2,
        look_done_tx: &done2,
    };
    let Admitted::Held { id: id2, .. } = tickets2.admit(&ask, &room2, &rooms2, now) else {
        panic!("parked head must queue");
    };
    assert!(first_to2.load(Ordering::SeqCst), "head parks in TurnsOut");
    assert_eq!(calls2.load(Ordering::SeqCst), 1);

    tickets2.sweep(&rooms2, now);
    assert_eq!(
        calls2.load(Ordering::SeqCst),
        1,
        "routine sweep booking rollback must not rearm already-parked TurnsOut head"
    );
    assert!(put_out(&wait2).is_none());
    assert!(tickets2.give_up(id2, &rooms2, now));
    LoadLimits::unbook(&limits2, FIRST | DECODES);
    drop((victim2, wait2));
}

struct CountingRoom {
    inner: Arc<LoadLimits>,
    looks: Arc<Mutex<Vec<(i32, PutOut)>>>,
}

impl tickets::Room for CountingRoom {
    fn holds(&self, band: i32) -> bool {
        tickets::Room::holds(&self.inner, band)
    }
    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        tickets::Room::book(&self.inner, part, pools, band)
    }
    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        tickets::Room::candidate(&self.inner, part, pools, band)
    }
    fn measure(&self, band: i32) -> Measure {
        tickets::Room::measure(&self.inner, band)
    }
    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        tickets::Room::arrives(&self.inner, part, pools, band)
    }
    fn unbook(&self, part: Part, pools: u8) {
        tickets::Room::unbook(&self.inner, part, pools);
    }
    fn begin_unbook_hold(&self) -> bool {
        tickets::Room::begin_unbook_hold(&self.inner)
    }
    fn end_unbook_hold(&self) {
        tickets::Room::end_unbook_hold(&self.inner);
    }
    fn mark_unobservable_stale(&self) {
        tickets::Room::mark_unobservable_stale(&self.inner);
    }
    fn unbooking_closed(&self) -> bool {
        tickets::Room::unbooking_closed(&self.inner)
    }
    fn has_turns_out(&self) -> bool {
        tickets::Room::has_turns_out(&self.inner)
    }
    fn take_released(&self) -> bool {
        tickets::Room::take_released(&self.inner)
    }
    fn unstaffed(&self) -> bool {
        tickets::Room::unstaffed(&self.inner)
    }
    fn unlisted(&self) -> bool {
        tickets::Room::unlisted(&self.inner)
    }
    fn number(&self) -> u64 {
        tickets::Room::number(&self.inner)
    }
    fn waits(&self, any: bool) {
        tickets::Room::waits(&self.inner, any);
    }
    fn terms(&self) -> Terms {
        tickets::Room::terms(&self.inner)
    }
    fn entries(&self) -> &BandEntries {
        tickets::Room::entries(&self.inner)
    }
    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        tickets::Room::ended(&self.inner, band, end, waited);
    }
    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
        tickets::Room::put_out(&self.inner, part, pools, band)
    }
    fn put_out_checked(&self, part: Part, pools: u8, band: i32, aged: bool) -> PutOut {
        self.put_out_for(part, pools, band, aged, true)
    }
    fn put_out_for(&self, part: Part, pools: u8, band: i32, aged: bool, scan_open: bool) -> PutOut {
        let res = tickets::Room::put_out_for(&self.inner, part, pools, band, aged, scan_open);
        self.looks.lock().push((band, res));
        res
    }
    fn sought(&self, band: i32) -> (bool, bool) {
        tickets::Room::sought(&self.inner, band)
    }
    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
        tickets::Room::took_turn(&self.inner, part, pools, band, carried);
    }
    fn owing(&self) -> Option<&LoadLimits> {
        tickets::Room::owing(&self.inner)
    }
}

struct CountingRooms<'a> {
    inner: &'a InForce,
    looks: Arc<Mutex<Vec<(i32, PutOut)>>>,
}

impl Rooms for CountingRooms<'_> {
    type Room<'a>
        = CountingRoom
    where
        Self: 'a;

    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>> {
        self.inner
            .room(admission, model, pools)
            .map(|inner| CountingRoom {
                inner,
                looks: Arc::clone(&self.looks),
            })
    }
    fn needs_unobservable_refresh(&self, room: &CountingRoom) -> bool {
        self.inner.needs_unobservable_refresh(&room.inner)
    }
    fn refresh_unobservable(&self, room: &CountingRoom) {
        self.inner.refresh_unobservable(&room.inner);
    }
    fn refresh_unobservable_limits(&self, room: &LoadLimits) {
        self.inner.refresh_unobservable_limits(room);
    }
    fn take_owed(&self) -> bool {
        self.inner.take_owed()
    }
    fn number(&self) -> u64 {
        self.inner.number()
    }
    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        self.inner.unheld(admission, band, end, waited);
    }
}

#[test]
fn sweep_expiring_booked_ticket_coalesces_release_into_single_preemption_check() {
    use crate::engine::in_process::tickets::tests::at_the_file;

    #[derive(Clone, Copy)]
    enum SweepPath {
        Counting,
        Production,
    }

    let load_limits = json!({
        "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 8);
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 5000 },
        { "priority": -5, "size": 8, "timeout_ms": 60_000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 5000, "preemptible": "before_first_byte" },
    ]);
    let spec = queued(document, queues);

    let run = |path: SweepPath| {
        let engine = hosted(&spec);
        let members = PublishedList::new(pool(2));
        members.workers()[1].set_status(WorkerStatus::NotReady);
        let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
        let (v0, w0) = (v0.expect("victim on w0"), w0.expect("listed"));
        let p0 = single_on(engine, &members, 0, -100, None).expect("fill w0");

        let Err(Unplaced::Held(_b)) = single_on(engine, &members, 0, -1, None) else {
            panic!("b must queue");
        };
        let Err(Unplaced::Held(h)) = single_on(engine, &members, 0, -5, None) else {
            panic!("h must queue behind b");
        };

        // Dropping p0 hands b a booked turn on w0 (1/2 open); h becomes head and parks on TurnsOut.
        drop(p0);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let room = doc.room("batch", MODEL, FIRST).expect("room");

        // Take a replacement turn using w1 without waking tickets, then close w1 again.
        members.workers()[1].set_status(WorkerStatus::Ready);
        let _ = engine.admitted_swept(Instant::now());
        assert!(room.book(Part::default(), FIRST));
        members.workers()[1].set_status(WorkerStatus::NotReady);
        let _ = engine.admitted_swept(Instant::now());
        let _ = admitted.takes_owed();

        // Sweep expires b's booked turn; the replacement turn makes h park on TurnsOut during
        // seek_all, and wake_owed must not replay the same release through woken.
        let woken_calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&woken_calls);
        let first_looks = Arc::new(Mutex::new(Vec::new()));
        let after = Instant::now() + DISPATCH_TTL + Duration::from_secs(1);
        thread::scope(|s| {
            let first_looks = &first_looks;
            s.spawn(move || {
                at_the_file(move || {
                    seen.fetch_add(1, Ordering::SeqCst);
                });
                match path {
                    SweepPath::Counting => {
                        let doc = engine.in_force();
                        let wrapped = CountingRooms {
                            inner: &doc,
                            looks: Arc::clone(first_looks),
                        };
                        let _ = engine.admitted_swept(after);
                        engine.tickets.sweep(&wrapped, after);
                        engine.wake_owed(&doc);
                    }
                    SweepPath::Production => {
                        engine.sweep(after);
                    }
                }
            });
        });
        if matches!(path, SweepPath::Counting) {
            assert_eq!(
                *first_looks.lock(),
                vec![(-5, PutOut::TurnsOut)],
                "live h must call put_out_checked once during sweep when b's booked turn expires"
            );
        }
        assert_eq!(
            woken_calls.load(Ordering::SeqCst),
            0,
            "expiring a booked ticket in sweep must not replay the release through wake_owed"
        );
        assert!(
            !admitted.takes_owed(),
            "sweep must not leave a stale owed wake after expiring a booked ticket"
        );

        // Pre-existing owed wake before sweep is also coalesced into sweep's single pass.
        room.owe();
        let pre_calls = Arc::new(AtomicUsize::new(0));
        let seen_pre = Arc::clone(&pre_calls);
        let second_looks = Arc::new(Mutex::new(Vec::new()));
        let second_after = after + Duration::from_millis(10);
        thread::scope(|s| {
            let second_looks = &second_looks;
            s.spawn(move || {
                at_the_file(move || {
                    seen_pre.fetch_add(1, Ordering::SeqCst);
                });
                match path {
                    SweepPath::Counting => {
                        let doc = engine.in_force();
                        let wrapped = CountingRooms {
                            inner: &doc,
                            looks: Arc::clone(second_looks),
                        };
                        let _ = engine.admitted_swept(second_after);
                        engine.tickets.sweep(&wrapped, second_after);
                        engine.wake_owed(&doc);
                    }
                    SweepPath::Production => {
                        engine.sweep(second_after);
                    }
                }
            });
        });
        if matches!(path, SweepPath::Counting) {
            assert_eq!(
                *second_looks.lock(),
                vec![(-5, PutOut::TurnsOut)],
                "coalesced pre-existing owed wake must forward released=true so parked h calls put_out_checked once"
            );
        }
        assert_eq!(
            pre_calls.load(Ordering::SeqCst),
            0,
            "pre-existing owed wake must be coalesced into sweep without a trailing wake_owed"
        );
        assert!(!admitted.takes_owed());

        room.unbook(FIRST);
        let _ = admitted.takes_owed();
        let _ = engine.tickets.give_up(h.id, &*doc, after);
        drop((v0, w0));
    };

    run(SweepPath::Counting);
    run(SweepPath::Production);
}

#[test]
fn sizing_only_guard_add_recheck_does_not_rearm_parked_turns_out_pd_head() {
    use std::cell::Cell;

    use crate::engine::framework::admission::{at_the_put_out_look, LoadLimits, DECODES};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" },
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "decode": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            },
            "adm_b": {
                "load_limits": {
                    "prefill": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] }
                    ],
                    "decode": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" },
            {
                "match": { "model": "model-b" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill", "decode": "decode" },
                "admission": "adm_b"
            }
        ]
    }))
    .expect("two-model single + pd-pair first-fit spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];

    let single_a = Arc::new(PublishedList::new(side(
        "single-a-recheck",
        WorkerType::Regular,
        3,
    )));
    let prefill_b = PublishedList::new(side("prefill-b-recheck", WorkerType::Prefill, 3));
    let decode_b = PublishedList::new(side("decode-b-recheck", WorkerType::Decode, 3));
    let classes_b = PartnerClasses::number(3, [&[0_u32, 1, 2][..]; 3]);

    let pair_lists_b = || PairLists {
        prefill: prefill_b.lent(),
        decode: decode_b.lent(),
        classes: &classes_b,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };
    let place_b = |at: Option<(usize, usize)>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let urls = at.map(|(p, d)| {
            (
                prefill_b.workers()[p].url().to_owned(),
                decode_b.workers()[d].url().to_owned(),
            )
        });
        let rule = |candidate: &dyn Worker| {
            urls.as_ref()
                .is_none_or(|(p, d)| candidate.url() == p || candidate.url() == d)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-b", WorkerLists::Pair(pair_lists_b()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    // Model B: first-fit PD order with 3 open prefills (80/100 each) and victim v_b (60 tokens
    // on p0, d0); park h_b (50 tokens) in TurnsOut before closing decode so a rearm evicts v_b.
    let (v_b, wait_b) = engine.preemptible(|| place_b(Some((0, 0)), -100, 60));
    let (v_b, wait_b) = (v_b.expect("victim on model-b"), wait_b.expect("listed"));
    let fill_b0 = place_b(Some((0, 0)), -2, 20).expect("fill p0 to 80 and d0 to 2/2");
    let fill_b1 = place_b(Some((1, 1)), -2, 80).expect("fill p1 to 80 and d1 to 1/2");
    let fill_b2 = place_b(Some((2, 2)), -2, 80).expect("fill p2 to 80 and d2 to 1/2");

    let doc = engine.in_force();
    let room_b = doc
        .room("adm_b", "model-b", FIRST | DECODES)
        .expect("room_b");
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    let Err(Unplaced::Held(t_block_b)) = place_b(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-b while decode is closed");
    };
    let Err(Unplaced::Held(h_b)) = place_b(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-b head must queue behind blocker");
    };
    room_b.unbook(FIRST | DECODES);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_b.id, &*doc, Instant::now()));
    assert!(
        put_out(&wait_b).is_none(),
        "h_b parks in TurnsOut without evicting v_b"
    );

    // Model A: single-pool first-fit order with 2 open workers (a0: 80/100, a1: 90/100) and
    // overloaded a2 (100/100) holding listed victim v_a (70 tokens). Park TurnsOut head h_a,
    // displace it with non-preempting hp_a, and poise stays_a0 to add an in_flight guard on a0.
    let mut stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    stays_a0.sent(Side::Single);
    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on model-a"), wait_a.expect("listed"));
    let fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-a");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-a head must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(hp_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("50-token non-preempting hp_a must displace h_a");
    };
    assert!(room_a.unbook_quiet(FIRST));

    // Now close model-b's decode pool (free_decode=1 <= turns_out=2) so any spurious rearm of h_b
    // runs put_out_at -> untaken() across all 3 prefills and evicts v_b.
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    decode_b.workers()[1].set_status(WorkerStatus::NotReady);
    let _ = engine.admitted_swept(Instant::now());

    // Step 1: guard-add restate on a0 overlaps a sized fits() check from a 15-token arrival on
    // model-a (sets rejudge without freeing capacity). The deferred 15-token arrival must wake
    // once restate finishes, while model-b's parked TurnsOut head must NOT rearm or scan prefills.
    let small_a = std::rc::Rc::new(Cell::new(None));
    let captured = std::rc::Rc::clone(&small_a);
    let b_holds_looks = Arc::new(AtomicUsize::new(0));
    let b_holds_looks_in = Arc::clone(&b_holds_looks);
    let single_a_hook = Arc::clone(&single_a);
    at_the_put_out_look(move || {
        let prompt = Prompt {
            tokens: Some(&ids[..15]),
            ..Prompt::NONE
        };
        let ask = PlaceRequest {
            priority: -2,
            prompt,
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a_hook.lent()))
        };
        let Err(Unplaced::Held(t_small)) = engine.place(&ask).map(|_| ()) else {
            panic!("15-token arrival must defer during odd restate turn");
        };
        captured.set(Some(t_small));
        at_the_put_out_look(move || {
            b_holds_looks_in.fetch_add(1, Ordering::SeqCst);
        });
    });
    let guard_a = stays_a0.guard(None);

    let t_small = small_a
        .get()
        .expect("look hook ran inside guard-add restate");
    assert!(
        engine.tickets.turned_for(t_small.id, "model-a", 1),
        "sizing recheck wake must still turn deferred 15-token ticket on model-a"
    );
    assert_eq!(
        b_holds_looks.load(Ordering::SeqCst),
        0,
        "sizing-only guard-add wake on model-a must not rearm model-b's parked TurnsOut PD head or run put_out_at inline"
    );
    assert!(
        put_out(&wait_b).is_none(),
        "sizing-only guard-add wake must not evict model-b's victim"
    );
    at_the_put_out_look(|| {});

    // Step 2: verify model-a's own release counter did NOT advance during the sizing-only wake.
    // t_small's booked turn closed model-a (free=2 <= turns_out=2, lacking=FIRST) with v_a
    // evictable on overloaded a2; dropping hp_a restores displaced h_a.
    assert!(engine.tickets.give_up(hp_a.id, &*doc, Instant::now()));
    assert!(
        put_out(&wait_a).is_none(),
        "sizing-only wake must not advance model-a's release counter or rearm displaced TurnsOut head h_a"
    );

    // Step 3: an actual release on model-a (with free=1 <= turns_out=1 after unbook so
    // has_turns_out() stays true and retry requires order-a's release counter to advance) MUST
    // retry h_a (evicting v_a) while leaving unrelated model-b's parked TurnsOut head untouched.
    single_a.workers()[1].set_status(WorkerStatus::NotReady);
    let _ = engine.admitted_swept(Instant::now());
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_some(),
        "real turn release on model-a must advance model-a's release counter and evict v_a"
    );
    assert!(
        put_out(&wait_b).is_none(),
        "real turn release on model-a must not advance unrelated model-b's release counter or rearm h_b"
    );

    // Step 4 (control): an actual release on model-b (with 1 turn still out so retry requires
    // order-b's release counter to advance) MUST retry h_b, run put_out_at -> untaken() + holds(),
    // and evict v_b.
    let b_ctrl_looks = Arc::new(AtomicUsize::new(0));
    let b_ctrl_looks_in = Arc::clone(&b_ctrl_looks);
    at_the_put_out_look(move || {
        b_ctrl_looks_in.fetch_add(1, Ordering::SeqCst);
    });
    room_b.unbook(FIRST | DECODES);
    engine.wake_owed(&doc);
    assert_eq!(
        b_ctrl_looks.load(Ordering::SeqCst),
        1,
        "real turn release on model-b must advance order-b's release counter and enter put_out_at holds()"
    );
    assert!(
        put_out(&wait_b).is_some(),
        "real turn release on model-b must evict v_b"
    );

    room_b.unbook(FIRST | DECODES);
    let _ = engine.tickets.give_up(t_small.id, &*doc, Instant::now());
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    let _ = engine.tickets.give_up(h_b.id, &*doc, Instant::now());
    drop((
        guard_a, fill_a2, fill_a1, stays_a0, v_a, wait_a, fill_b2, fill_b1, fill_b0, v_b, wait_b,
    ));
}

#[test]
fn listed_primary_guard_drop_rearms_parked_turns_out_head_without_prior_restate() {
    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit candidate.in_flight spec with 50% reopen");

    let engine = in_flight::counting_hosted(&spec);
    let single = PublishedList::new(side("single-listed-drop", WorkerType::Regular, 2));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    // Load w0 to 3/3 without any restate sampling the peak: one evictable victim v0, one listed
    // primary guard that commits first_byte (retaining its GuardHold), and one non-preemptible.
    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);

    let (p_drop, wait_drop) = engine.preemptible(|| place(Some(0), -100));
    let (mut p_drop, wait_drop) = (
        p_drop.expect("listed primary drop"),
        wait_drop.expect("p_drop listed"),
    );
    let g_drop = p_drop.guard(None);
    assert!(wait_drop.first_byte(), "p_drop commits first byte");

    let mut stay = place(Some(0), -2).expect("3rd guard on w0");
    let g_stay = stay.guard(None);
    assert_eq!(single.workers()[0].load(), 3);

    // Reserve open worker w1 (free=1 <= turns_out=1) so h cannot pass and parks in TurnsOut
    // while v0 (3 - 1 = 2 > 1.5) is not yet eligible to reopen w0.
    let doc = engine.in_force();
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(
        put_out(&wait_v0).is_none(),
        "v0 cannot reopen w0 while live in_flight is 3"
    );

    // Dropping the listed primary guard takes w0 from 3 -> 2: overload mark stays set (2 > 1.5),
    // but v0 (2 - 1 = 1 <= 1.5) is now eligible and must be evicted immediately.
    drop(g_drop);
    assert_eq!(single.workers()[0].load(), 2);
    assert!(
        put_out(&wait_v0).is_some(),
        "listed primary guard drop 3 -> 2 must propagate release to room and evict v0"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((g_stay, stay, p_drop, g_v0, v0, wait_v0));
}

#[test]
fn routine_sweep_does_not_replay_pre_park_in_flight_guard_drop() {
    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("first-fit sent.tokens + candidate.in_flight spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let single_a = PublishedList::new(side("single-a-pre-park-drop", WorkerType::Regular, 3));
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    // Add and drop an InFlightDrop guard on a0 BEFORE h_a exists (restated_of_added records peak
    // 1 on a0, then drop rejudges 1 -> 0 without restating).
    let mut stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    stays_a0.sent(Side::Single);
    drop(stays_a0.guard(None));

    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on model-a"), wait_a.expect("listed"));
    let fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

    let doc = engine.in_force();
    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-a");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-a head must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");

    // Close pool a (free=2 <= turns_out=2) so a spurious rearm evicts v_a; a routine sweep must
    // NOT replay the pre-park guard drop on a0.
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_a).is_none(),
        "routine sweep must not replay a pre-park guard drop or evict v_a without a new release"
    );

    // Control: a genuine post-park turn release (with free=1 <= turns_out=1 so has_turns_out stays
    // true) must advance order releases and evict v_a.
    single_a.workers()[1].set_status(WorkerStatus::NotReady);
    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_a).is_none(),
        "marking a1 NotReady frees nothing and must not evict v_a"
    );
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_some(),
        "genuine post-park turn release must rearm h_a and evict v_a"
    );

    room_a.unbook(FIRST);
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    drop((fill_a2, fill_a1, stays_a0, v_a, wait_a));
}

#[test]
fn clearing_report_only_load_queued_overload_does_not_rearm_parked_turns_out_pd_head() {
    use crate::engine::framework::admission::{LoadLimits, DECODES};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "decode": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_b": {
                "load_limits": {
                    "prefill": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] }
                    ],
                    "decode": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 5, "metrics": [{ "name": "load.queued" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            {
                "match": { "model": "model-b" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill", "decode": "decode" },
                "admission": "adm_b"
            }
        ]
    }))
    .expect("pd-pair first-fit spec with report-only load.queued rule on decode");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let prefill_b = PublishedList::new(side("prefill-b-report-only", WorkerType::Prefill, 3));
    let decode_b = PublishedList::new(side("decode-b-report-only", WorkerType::Decode, 3));
    let classes_b = PartnerClasses::number(3, [&[0_u32, 1, 2][..]; 3]);

    let pair_lists_b = || PairLists {
        prefill: prefill_b.lent(),
        decode: decode_b.lent(),
        classes: &classes_b,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let place_b = |at: Option<(usize, usize)>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let urls = at.map(|(p, d)| {
            (
                prefill_b.workers()[p].url().to_owned(),
                decode_b.workers()[d].url().to_owned(),
            )
        });
        let rule = |candidate: &dyn Worker| {
            urls.as_ref()
                .is_none_or(|(p, d)| candidate.url() == p || candidate.url() == d)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-b", WorkerLists::Pair(pair_lists_b()))
        };
        engine.place(&ask).map(Placement::kept)
    };
    let report_d2_queued = |queued: i32, sampled: Instant| {
        let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
        load.sampled_at = Some(sampled);
        let loads =
            LoadSnapshot::from_loads_for_test(vec![(decode_b.workers()[2].url().to_owned(), load)]);
        engine.admitted_loads(&loads, sampled);
    };

    let (v_b, wait_b) = engine.preemptible(|| place_b(Some((0, 0)), -100, 60));
    let (v_b, wait_b) = (v_b.expect("victim on model-b"), wait_b.expect("listed"));
    let fill_b0 = place_b(Some((0, 0)), -2, 20).expect("fill p0 to 80 and d0 to 2/2");
    let fill_b1 = place_b(Some((1, 1)), -2, 80).expect("fill p1 to 80 and d1 to 1/2");
    let fill_b2 = place_b(Some((2, 2)), -2, 80).expect("fill p2 to 80 and d2 to 1/2");

    // Set report-only load.queued overload on decode worker 2 before parking h_b (reporting d2
    // alone leaves d0's sent.requests at 2/2 and retires d2's send before h_b parks).
    let t0 = Instant::now();
    report_d2_queued(6, t0);

    let doc = engine.in_force();
    let room_b = doc
        .room("adm_b", "model-b", FIRST | DECODES)
        .expect("room_b");
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    let Err(Unplaced::Held(t_block_b)) = place_b(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-b");
    };
    let Err(Unplaced::Held(h_b)) = place_b(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-b head must queue behind blocker");
    };
    room_b.unbook(FIRST | DECODES);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_b.id, &*doc, Instant::now()));
    assert!(put_out(&wait_b).is_none(), "h_b parks in TurnsOut");

    // Close decode pool (free_decode=1 <= turns_out=2) so a spurious rearm evicts v_b.
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST | DECODES));
    decode_b.workers()[1].set_status(WorkerStatus::NotReady);
    let _ = engine.admitted_swept(t0 + Duration::from_millis(5));
    assert!(put_out(&wait_b).is_none(), "h_b stays parked after sweep");

    // Clearing the report-only load.queued mark on decode worker 2 releases zero queue capacity
    // and must NOT rearm h_b or evict v_b.
    report_d2_queued(0, t0 + Duration::from_millis(10));
    assert!(
        put_out(&wait_b).is_none(),
        "clearing report-only load.queued overload on d2 must not rearm h_b or evict v_b"
    );

    // Control: a genuine turn release (turns_out 2 -> 1 == free_decode) must rearm h_b and evict.
    room_b.unbook(FIRST | DECODES);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_b).is_some(),
        "genuine turn release on model-b must rearm h_b and evict v_b"
    );

    room_b.unbook(FIRST | DECODES);
    let _ = engine.tickets.give_up(h_b.id, &*doc, Instant::now());
    drop((fill_b2, fill_b1, fill_b0, v_b, wait_b));
}

#[test]
fn listed_guard_ahead_drop_restoring_unsent_unit_does_not_rearm_parked_turns_out_head() {
    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("first-fit sent.tokens + candidate.in_flight spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let single_a = PublishedList::new(side("single-a-guard-ahead-drop", WorkerType::Regular, 3));
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on model-a"), wait_a.expect("listed"));
    let fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

    let doc = engine.in_force();
    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-a");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-a head must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");

    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    drop(v_a.guard_ahead(None));
    assert!(
        put_out(&wait_a).is_none(),
        "dropping the last listed guard_ahead restores its unsent booking unit and must not rearm h_a or evict v_a"
    );
    drop(fill_a2.guard_ahead(None));
    assert!(
        put_out(&wait_a).is_none(),
        "dropping an unlisted guard_ahead restoring its unsent booking unit must not rearm h_a or evict v_a"
    );

    // Control: dropping one of two concurrent guard_ahead guards genuinely decreases effective load.
    let g1 = v_a.guard_ahead(None);
    let g2 = v_a.guard_ahead(None);
    drop(g1);
    assert!(
        put_out(&wait_a).is_some(),
        "dropping a non-last guard_ahead genuinely lowers effective load and must rearm h_a"
    );

    drop(g2);
    room_a.unbook(FIRST);
    room_a.unbook(FIRST);
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    drop((fill_a2, fill_a1, stays_a0, v_a, wait_a));
}

#[test]
fn listed_guard_drop_on_pinned_worker_does_not_signal_release_on_wide_worker_room() {
    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_wide": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            },
            "adm_pin": {
                "load_limits": {
                    "single": [
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-wide" }, "profile": "single", "admission": "adm_wide" },
            { "match": { "model": "model-pin" }, "profile": "single", "admission": "adm_pin" }
        ]
    }))
    .expect("wide + pinned counter isolation spec");

    let ranked_worker =
        |url: &str, dp_rank: Option<usize>, dp_size: Option<usize>| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url.to_owned());
            spec.worker_type = WorkerType::Regular;
            (spec.dp_rank, spec.dp_size) = (dp_rank, dp_size);
            let worker = <BasicWorkerBuilder>::from_spec(spec)
                .health_config(no_health_check())
                .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        };
    let shared_url = "grpc://shared-dp-counter-0:9000";
    let wide_workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ranked_worker(shared_url, None, Some(2)),
        ranked_worker("grpc://shared-dp-counter-1:9000", None, None),
        ranked_worker("grpc://shared-dp-counter-2:9000", None, None),
    ]);
    let pin_workers: Arc<[Arc<dyn Worker>]> = Arc::from([ranked_worker(shared_url, Some(1), None)]);
    let single_wide = PublishedList::new(wide_workers);
    let single_pin = PublishedList::new(pin_workers);

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let place_wide = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_wide.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-wide", WorkerLists::Single(single_wide.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };
    let place_pin = || {
        let ask = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-pin", WorkerLists::Single(single_pin.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_w0 = place_wide(Some(0), -2, 80).expect("fill w0 to 80");
    let fill_w1 = place_wide(Some(1), -2, 90).expect("fill w1 to 90");
    let (v_w, wait_w) = engine.preemptible(|| place_wide(Some(2), -100, 70));
    let (v_w, wait_w) = (v_w.expect("victim on model-wide"), wait_w.expect("listed"));
    let fill_w2 = place_wide(Some(2), -2, 30).expect("fill w2 to 100");
    let (p_pin, wait_pin) = engine.preemptible(place_pin);
    let (mut p_pin, _wait_pin) = (
        p_pin.expect("listed placement on pinned rank 1"),
        wait_pin.expect("pinned placement must be listed so its guard uses GuardHold"),
    );
    let mut u_pin = place_pin().expect("unlisted placement on pinned rank 1");

    let doc = engine.in_force();
    let room_wide = doc
        .room("adm_wide", "model-wide", FIRST)
        .expect("room_wide");
    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place_wide(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-wide");
    };
    let Err(Unplaced::Held(h_w)) = place_wide(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-wide head must queue behind blocker");
    };
    room_wide.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(put_out(&wait_w).is_none(), "h_w parks in TurnsOut");

    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));
    drop(p_pin.guard(None));
    assert!(
        put_out(&wait_w).is_none(),
        "dropping a listed guard on pinned (id, 1) must not signal a release on wide (id, 0)'s room"
    );
    drop(u_pin.guard(None));
    assert!(
        put_out(&wait_w).is_none(),
        "dropping an unlisted guard on pinned (id, 1) must not signal a release on wide (id, 0)'s room"
    );

    single_wide.workers()[1].set_status(WorkerStatus::NotReady);
    engine.upkeep(Instant::now());
    room_wide.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_w).is_some(),
        "genuine turn release on room_wide must rearm h_w and evict v_w"
    );

    room_wide.unbook(FIRST);
    let _ = engine.tickets.give_up(h_w.id, &*doc, Instant::now());
    drop((u_pin, p_pin, fill_w2, fill_w1, stays_w0, v_w, wait_w));
}

#[test]
fn deferred_in_flight_crossing_inside_restate_does_not_rearm_parked_turns_out_head() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::engine::framework::admission::{at_the_put_out_look, LoadLimits};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("first-fit sent.tokens + candidate.in_flight limit-2 spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let single_a = PublishedList::new(side("single-a-cross-in-restate", WorkerType::Regular, 3));
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on model-a"), wait_a.expect("listed"));
    let fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

    let t0 = Instant::now();
    let report_a0 = |sampled: Instant| {
        let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
        load.sampled_at = Some(sampled);
        let loads =
            LoadSnapshot::from_loads_for_test(vec![(single_a.workers()[0].url().to_owned(), load)]);
        engine.admitted_loads(&loads, sampled);
    };
    report_a0(t0);

    let doc = engine.in_force();
    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-a");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-a head must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));

    // Inject an in-flight increment on a0 (1 -> 2, crossing limit 2) inside a0's restate turn.
    let kept_cross: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
    let kept_cross_in = Arc::clone(&kept_cross);
    let a0 = Arc::clone(&single_a.workers()[0]);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_in = Arc::clone(&hook_ran);
    at_the_put_out_look(move || {
        hook_ran_in.store(true, Ordering::SeqCst);
        *kept_cross_in.lock() = Some(WorkerLoadGuard::with_key(a0, None));
    });
    report_a0(t0 + Duration::from_millis(5));
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "at_the_put_out_look hook must run inside a0's restate turn"
    );
    assert!(
        put_out(&wait_a).is_none(),
        "an in-flight increment crossing a mark inside a restate must not rearm h_a or evict v_a"
    );

    // Control: a genuine turn release (free=1 <= turns_out=1 after unbook) must rearm h_a.
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_some(),
        "genuine turn release must rearm h_a and evict v_a"
    );

    drop(kept_cross.lock().take());
    room_a.unbook(FIRST);
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    drop((fill_a2, fill_a1, stays_a0, v_a, wait_a));
}

#[test]
fn listed_guard_drop_after_worker_registry_replace_rearms_parked_turns_out_head() {
    use smg_worker::registry::{RoutingSnapshot, WorkerRegistry};

    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit candidate.in_flight spec with 50% reopen");

    let build_worker = |url: &str| -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(url.to_owned());
        spec.worker_type = WorkerType::Regular;
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let w0_url = "grpc://listed-replace-0:9000";
    let w1_url = "grpc://listed-replace-1:9000";
    let w0_old = build_worker(w0_url);
    let w0_old_weak = Arc::downgrade(&w0_old);
    let w1 = build_worker(w1_url);
    let w0_reg_id = registry.register(Arc::clone(&w0_old)).expect("register w0");
    registry.register(Arc::clone(&w1));

    let engine = in_flight::counting_hosted(&spec);
    let place_on = |list: &PublishedList, at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| list.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(list.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let single_before = PublishedList::new(Arc::from([Arc::clone(&w0_old), Arc::clone(&w1)]));
    let (p_drop, wait_drop) = engine.preemptible(|| place_on(&single_before, Some(0), -100));
    let (mut p_drop, wait_drop) = (
        p_drop.expect("listed primary drop on old worker"),
        wait_drop.expect("p_drop listed"),
    );
    let g_drop = p_drop.guard(None);
    assert!(wait_drop.first_byte(), "p_drop commits first byte");
    drop(p_drop);
    assert_eq!(w0_old.load(), 1);

    // Replace w0 through the registry while g_drop is held: w0_new inherits w0_old's WorkerRuntime.
    let w0_new = build_worker(w0_url);
    assert!(
        registry.replace(&w0_reg_id, Arc::clone(&w0_new)),
        "registry replacement must succeed"
    );
    assert!(!Arc::ptr_eq(&w0_old, &w0_new));
    assert!(Arc::ptr_eq(
        &w0_old.runtime_state().expect("old runtime"),
        &w0_new.runtime_state().expect("new runtime"),
    ));
    assert_eq!(w0_new.load(), 1);
    drop((single_before, w0_old));

    let single_after = PublishedList::new(Arc::from([Arc::clone(&w0_new), Arc::clone(&w1)]));
    let (v0, wait_v0) = engine.preemptible(|| place_on(&single_after, Some(0), -100));
    let (mut v0, wait_v0) = (
        v0.expect("victim v0 on rebound worker"),
        wait_v0.expect("v0 listed"),
    );
    let g_v0 = v0.guard(None);

    let mut stay = place_on(&single_after, Some(0), -2).expect("3rd guard on rebound worker");
    let g_stay = stay.guard(None);
    assert_eq!(w0_new.load(), 3);
    assert_eq!(
        w0_old_weak.strong_count(),
        1,
        "g_drop holds the sole remaining Arc to w0_old so drop-time Weak::upgrade would fail"
    );

    let doc = engine.in_force();
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place_on(&single_after, None, -5).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(
        put_out(&wait_v0).is_none(),
        "v0 cannot reopen w0 while live in_flight is 3"
    );

    // Dropping g_drop takes shared runtime load 3 -> 2: overload mark stays set (2 > 1.5),
    // while v0 (2 - 1 = 1 <= 1.5) is now eligible and must be evicted immediately.
    drop(g_drop);
    assert!(w0_old_weak.upgrade().is_none(), "old worker Arc is gone");
    assert_eq!(w0_new.load(), 2);
    assert!(
        put_out(&wait_v0).is_some(),
        "listed guard drop across WorkerRegistry::replace must match shared WorkerRuntime and evict v0"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((g_stay, stay, g_v0, v0, wait_v0, single_after, registry));
}

#[test]
fn abandoning_or_completing_pinned_placement_does_not_rearm_wide_turns_out_head() {
    use crate::{
        engine::framework::admission::{at_the_in_flight_read, at_the_put_out_look, LoadLimits},
        tracking::Placed,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_wide": {
                "load_limits": {
                    "single": [
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            },
            "adm_pin": {
                "load_limits": {
                    "single": [{ "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-wide" }, "profile": "single", "admission": "adm_wide" },
            { "match": { "model": "model-pin" }, "profile": "single", "admission": "adm_pin" }
        ]
    }))
    .expect("wide + pinned counter isolation spec");

    let ranked_worker =
        |url: &str, dp_rank: Option<usize>, dp_size: Option<usize>| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url.to_owned());
            spec.worker_type = WorkerType::Regular;
            (spec.dp_rank, spec.dp_size) = (dp_rank, dp_size);
            let worker = <BasicWorkerBuilder>::from_spec(spec)
                .health_config(no_health_check())
                .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        };
    let shared_url = "grpc://shared-dp-abandon-0:9000";
    let wide_workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ranked_worker(shared_url, None, Some(2)),
        ranked_worker("grpc://shared-dp-abandon-1:9000", None, None),
        ranked_worker("grpc://shared-dp-abandon-2:9000", None, None),
    ]);
    let pin_workers: Arc<[Arc<dyn Worker>]> = Arc::from([ranked_worker(shared_url, Some(1), None)]);
    let single_wide = PublishedList::new(wide_workers);
    let single_pin = PublishedList::new(pin_workers);

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let place_wide = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_wide.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-wide", WorkerLists::Single(single_wide.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };
    let place_pin = || {
        let ask = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-pin", WorkerLists::Single(single_pin.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_w0 = place_wide(Some(0), -2, 80).expect("fill w0 to 80");
    let fill_w1 = place_wide(Some(1), -2, 90).expect("fill w1 to 90");
    let (v_w, wait_w) = engine.preemptible(|| place_wide(Some(2), -100, 70));
    let (v_w, wait_w) = (v_w.expect("victim on model-wide"), wait_w.expect("listed"));
    let fill_w2 = place_wide(Some(2), -2, 30).expect("fill w2 to 100");

    let (p_pin_unsent, wait_unsent) = engine.preemptible(place_pin);
    let (p_pin_unsent, _wait_unsent) = (
        p_pin_unsent.expect("unsent listed pinned placement"),
        wait_unsent.expect("listed"),
    );
    let u_pin_unsent = place_pin().expect("unsent unlisted pinned placement");

    let doc = engine.in_force();
    let room_wide = doc
        .room("adm_wide", "model-wide", FIRST)
        .expect("room_wide");
    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place_wide(None, -2, 50).map(|_| ()) else {
        panic!("non-preempting blocker must queue on model-wide");
    };
    let Err(Unplaced::Held(h_w)) = place_wide(None, -5, 50).map(|_| ()) else {
        panic!("50-token model-wide head must queue behind blocker");
    };
    room_wide.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(put_out(&wait_w).is_none(), "h_w parks in TurnsOut");

    assert!(LoadLimits::book(&room_wide, Part::default(), FIRST));

    // 1. Abandoning unsent pinned placements (Said::Released) must not touch wide (id, 0).
    drop(p_pin_unsent);
    assert!(
        put_out(&wait_w).is_none(),
        "abandoning an unsent listed pinned placement on (id, 1) must not rearm wide (id, 0)'s parked head"
    );
    drop(u_pin_unsent);
    assert!(
        put_out(&wait_w).is_none(),
        "abandoning an unsent unlisted pinned placement on (id, 1) must not rearm wide (id, 0)'s parked head"
    );

    // Control: a genuine turn release on room_wide must rearm h_w and evict v_w.
    single_wide.workers()[1].set_status(WorkerStatus::NotReady);
    engine.upkeep(Instant::now());
    room_wide.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_w).is_some(),
        "genuine turn release on room_wide must rearm h_w and evict v_w"
    );

    room_wide.unbook(FIRST);
    let _ = engine.tickets.give_up(h_w.id, &*doc, Instant::now());
    drop((fill_w2, fill_w1, stays_w0, v_w, wait_w));

    // 2. On a candidate.in_flight-only wide room (takes_ends == false), neither Said::Released nor
    // Said::Completed from pinned (id, 1) (including Placed::guard) may signal a release on wide.
    let spec_if: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_wide": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            },
            "adm_pin": {
                "load_limits": {
                    "single": [{ "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-wide" }, "profile": "single", "admission": "adm_wide" },
            { "match": { "model": "model-pin" }, "profile": "single", "admission": "adm_pin" }
        ]
    }))
    .expect("wide + pinned candidate.in_flight-only spec");

    let shared_if_url = "grpc://shared-dp-complete-0:9000";
    let wide_if_workers: Arc<[Arc<dyn Worker>]> = Arc::from([
        ranked_worker(shared_if_url, None, Some(2)),
        ranked_worker("grpc://shared-dp-complete-1:9000", None, None),
        ranked_worker("grpc://shared-dp-complete-2:9000", None, None),
    ]);
    let pin_if_workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ranked_worker(shared_if_url, Some(1), None)]);
    let single_wide_if = PublishedList::new(wide_if_workers);
    let single_pin_if = PublishedList::new(pin_if_workers);
    let engine_if = in_flight::counting_hosted(&spec_if);

    let place_wide_if = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single_wide_if.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-wide", WorkerLists::Single(single_wide_if.lent()))
        };
        engine_if.place(&ask).map(Placement::kept)
    };
    let place_pin_if = || {
        let ask = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-pin", WorkerLists::Single(single_pin_if.lent()))
        };
        engine_if.place(&ask).map(Placement::kept)
    };

    // Load w0 (wide) to 3/3 (v_if ineligible at 3 - 1 = 2 > 1.5), leaving w1 open (free = 1).
    let (v_if, wait_if) = engine_if.preemptible(|| place_wide_if(Some(0), -100));
    let (mut v_if, wait_if) = (v_if.expect("v_if on w0"), wait_if.expect("v_if listed"));
    let g_v_if = v_if.guard(None);
    let mut w0_b = place_wide_if(Some(0), -2).expect("w0 2");
    let g_w0_b = w0_b.guard(None);
    let mut w0_c = place_wide_if(Some(0), -2).expect("w0 3");
    let g_w0_c = w0_c.guard(None);

    let mut w2_a = place_wide_if(Some(2), -2).expect("w2 1");
    let g_w2_a = w2_a.guard(None);
    let mut w2_b = place_wide_if(Some(2), -2).expect("w2 2");
    let g_w2_b = w2_b.guard(None);
    let mut w2_c = place_wide_if(Some(2), -2).expect("w2 3");
    let g_w2_c = w2_c.guard(None);

    let (p_if_sent, wait_p_if_sent) = engine_if.preemptible(place_pin_if);
    let (mut p_if_sent, _wait_p_if_sent) = (
        p_if_sent.expect("sent listed pinned"),
        wait_p_if_sent.expect("listed"),
    );
    let (p_if_placed, wait_p_if_placed) = engine_if.preemptible(place_pin_if);
    let (p_if_placed, _wait_p_if_placed) = (
        p_if_placed.expect("placed listed pinned"),
        wait_p_if_placed.expect("listed"),
    );
    let u_if_placed = place_pin_if().expect("placed unlisted pinned");

    let doc_if = engine_if.in_force();
    let room_if = doc_if
        .room("adm_wide", "model-wide", FIRST)
        .expect("room_if");
    assert!(LoadLimits::book(&room_if, Part::default(), FIRST));
    let Err(Unplaced::Held(h_if)) = place_wide_if(None, -5).map(|_| ()) else {
        panic!("preempting head h_if must queue and park in TurnsOut");
    };
    assert!(put_out(&wait_if).is_none(), "h_if parks in TurnsOut");

    // Completing a sent pinned placement (Said::Completed) must not broadcast rejudge_in_flight.
    drop(p_if_sent.guard(None));
    let reads = Arc::new(AtomicUsize::new(0));
    let reads_in = Arc::clone(&reads);
    at_the_in_flight_read(move || {
        reads_in.fetch_add(1, Ordering::SeqCst);
    });
    drop(p_if_sent);
    assert_eq!(
        reads.load(Ordering::SeqCst),
        0,
        "Said::Completed on pinned (id, 1) must not broadcast rejudge_in_flight to wide (id, 0)"
    );
    at_the_in_flight_read(|| {});
    assert!(!room_if.take_released(), "room_if must stay unreleased");
    assert!(put_out(&wait_if).is_none());

    // Dropping unlisted and listed Placed::guard on pinned (id, 1) must leave room_if unreleased.
    let placed_u = Placed::try_from(u_if_placed).expect("single");
    drop(placed_u.guard(None));
    assert!(!room_if.take_released(), "room_if must stay unreleased");
    assert!(put_out(&wait_if).is_none());

    let placed_pin = Placed::try_from(p_if_placed).expect("single");
    drop(placed_pin.guard(None));
    assert!(!room_if.take_released(), "room_if must stay unreleased");
    assert!(put_out(&wait_if).is_none());

    // Control: a genuine guard drop on wide (id, 0) (3 -> 2, mark stays set) rearms h_if, enters
    // put_out_at holds(), and evicts v_if on w0.
    let looks_ctrl = Arc::new(AtomicUsize::new(0));
    let looks_ctrl_in = Arc::clone(&looks_ctrl);
    at_the_put_out_look(move || {
        looks_ctrl_in.fetch_add(1, Ordering::SeqCst);
    });
    drop(g_w0_c);
    assert_eq!(
        looks_ctrl.load(Ordering::SeqCst),
        1,
        "genuine guard drop on wide (id, 0) must rearm h_if and enter put_out_at"
    );
    assert!(
        put_out(&wait_if).is_some(),
        "genuine guard drop on wide (id, 0) (3 -> 2) must evict v_if"
    );

    room_if.unbook(FIRST);
    let _ = engine_if.tickets.give_up(h_if.id, &*doc_if, Instant::now());
    drop((
        g_v_if, v_if, wait_if, g_w0_b, w0_b, w0_c, g_w2_a, w2_a, g_w2_b, w2_b, g_w2_c, w2_c,
    ));
}

#[test]
fn in_flight_guard_added_with_missing_counter_does_not_leak_live_guards() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::engine::in_process::GuardHold;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{ "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("preemptible candidate.in_flight limit-2 spec");

    let engine = in_flight::counting_hosted(&spec);
    let single = PublishedList::new(side("single-missing-counter", WorkerType::Regular, 1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let ask = PlaceRequest {
            priority,
            ticket,
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let (v0, wait_v0) = engine.preemptible(|| place(-100, None));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);
    let mut stay = place(-2, None).expect("2nd request fills limit 2");
    let g_stay = stay.guard(None);
    let lease = g_v0
        .kept_ref::<GuardHold>()
        .expect("listed guard holds GuardHold")
        .lease();

    assert!(
        InProcess::in_flight_guard_added(engine, v0.id(), 0, Some(lease), None).is_none(),
        "missing counter must return None"
    );

    let Err(Unplaced::Held(h)) = place(-5, None) else {
        panic!("preempting request must queue and evict v0");
    };
    assert!(put_out(&wait_v0).is_some(), "v0 must be evicted");
    // Give up h and hold an extra guard so dropping g_v0 leaves the worker overloaded
    // (reopened == false, so tickets.reported does not consume the owed room).
    let doc = engine.in_force();
    assert!(engine.tickets.give_up(h.id, &*doc, Instant::now()));
    let extra = WorkerLoadGuard::with_key(Arc::clone(&single.workers()[0]), None);
    assert_eq!(single.workers()[0].load(), 3);

    drop(g_v0);
    assert_eq!(single.workers()[0].load(), 2);
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(
        room.put_out_list().expect("put_out_list").take_owed(),
        "missing counter must not leak Listed::live_guards and prevent hand_evicted_room from owing"
    );
    drop((extra, g_stay, stay, v0, wait_v0));
}

#[test]
fn listed_primary_guard_drop_on_not_ready_worker_with_status_panic_does_not_evict() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::{
        test_support::{panicking_reads, PANIC_STATUS},
        worker::WorkerStatus,
    };

    use crate::engine::framework::admission::LoadLimits;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit candidate.in_flight spec with 50% reopen");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-listed-status-panic", WorkerType::Regular, 2);
    let mask = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(Arc::clone(&raw[0]), Arc::clone(&mask));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);

    let (p_drop, wait_drop) = engine.preemptible(|| place(Some(0), -100));
    let (mut p_drop, wait_drop) = (
        p_drop.expect("listed primary drop"),
        wait_drop.expect("p_drop listed"),
    );
    let g_drop = p_drop.guard(None);
    assert!(wait_drop.first_byte(), "p_drop commits first byte");

    let mut stay = place(Some(0), -2).expect("3rd guard on w0");
    let g_stay = stay.guard(None);
    assert_eq!(single.workers()[0].load(), 3);

    let doc = engine.in_force();
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(
        put_out(&wait_v0).is_none(),
        "v0 cannot reopen w0 while live in_flight is 3"
    );

    let before_faults = engine.upkeep_faults();
    single.workers()[0].set_status(WorkerStatus::NotReady);
    mask.store(PANIC_STATUS, Ordering::SeqCst);

    drop(g_drop);
    assert_eq!(single.workers()[0].load(), 2);
    assert_eq!(
        engine.upkeep_faults(),
        before_faults + 1,
        "status() panic during listed guard drop must count one upkeep fault"
    );
    assert!(
        put_out(&wait_v0).is_none(),
        "listed primary guard drop on NotReady worker with PANIC_STATUS must preserve NOT_READY and not evict v0"
    );

    // Dropping the third guard (2 -> 1 <= 1.5) while w0 remains NotReady must still not evict v0.
    drop(g_stay);
    assert_eq!(single.workers()[0].load(), 1);
    assert!(
        put_out(&wait_v0).is_none(),
        "subsequent guard drop on NotReady worker must not evict v0"
    );

    mask.store(0, Ordering::SeqCst);
    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((stay, p_drop, g_v0, v0, wait_v0));
}

fn first_fit_reopen_half_spec() -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit candidate.in_flight spec with 50% reopen")
}

#[test]
fn uncounted_member_restated_and_rejudged_never_owe_put_out_looks() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::{
        test_support::{panicking_reads, without_runtime_state, PANIC_STATUS},
        worker::WorkerStatus,
    };

    use crate::{
        engine::{records::worker_id, Target},
        tracking::Placed,
    };

    let spec = first_fit_reopen_half_spec();
    let run_case = |panic_status: bool| {
        let engine = in_flight::counting_hosted(&spec);
        let name = if panic_status {
            "single-gate-panic"
        } else {
            "single-gate-clean"
        };
        let raw = side(name, WorkerType::Regular, 2);
        let mask = Arc::new(AtomicU8::new(0));
        let w0 = panicking_reads(
            without_runtime_state(Arc::clone(&raw[0])),
            Arc::clone(&mask),
        );
        let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
        let place = |at: Option<usize>, priority: i32| {
            let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
            let rule = |candidate: &dyn Worker| {
                url_filter
                    .as_deref()
                    .is_none_or(|wanted| candidate.url() == wanted)
            };
            let ask = PlaceRequest {
                priority,
                admits: Some(&rule),
                ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
            };
            engine.place(&ask).map(Placement::kept)
        };

        let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
        let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
        let g_v0 = v0.guard(None);
        let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
        let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
        assert_eq!(single.workers()[0].load(), 3);

        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let target = Target {
            id: worker_id(single.workers()[0].as_ref()),
            dp_rank: 0,
            ..Target::default()
        };
        // Restate while Ready at load 3 so w0's overload bit is set before h parks.
        let _ = admitted.restated_of(&target, &engine.clock, Instant::now());
        let room = doc.room("adm", "model-a", FIRST).expect("room");
        assert!(LoadLimits::book(&room, Part::default(), FIRST));
        let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
            panic!("preempting head h must queue and park in TurnsOut");
        };
        assert!(put_out(&wait_v0).is_none());

        let looks = Arc::new(Mutex::new(Vec::new()));
        let wrapped = CountingRooms {
            inner: &doc,
            looks: Arc::clone(&looks),
        };
        // Baseline: without any new release, parked h does not look again.
        engine.tickets.reported(&wrapped, Instant::now());
        assert!(looks.lock().is_empty(), "baseline must record zero looks");
        assert!(room.has_waiters(), "h must remain waiting on TurnsOut");

        single.workers()[0].set_status(WorkerStatus::NotReady);
        if panic_status {
            mask.store(PANIC_STATUS, Ordering::SeqCst);
            drop(c1);
            assert_eq!(single.workers()[0].load(), 2);
            let (reopened, faults) = admitted.restated_of(&target, &engine.clock, Instant::now());
            assert!(!reopened);
            assert_eq!(faults, 1);
            admitted.rejudge_in_flight_after_restate((target.id, 0), None, None);
            assert!(!admitted.takes_owed());
            engine.tickets.reported(&wrapped, Instant::now());
            assert!(
                looks.lock().is_empty(),
                "rejudged_step must not owe a release or put_out look for a NotReady member"
            );
            assert!(room.has_waiters());

            drop(c2);
            assert_eq!(single.workers()[0].load(), 1);
            admitted.rejudge_in_flight((target.id, 0), None, None);
            assert!(!admitted.takes_owed());
            engine.tickets.reported(&wrapped, Instant::now());
            assert!(
                looks.lock().is_empty(),
                "stabilize must not owe a release or put_out look for a NotReady member"
            );
            assert!(room.has_waiters());
            mask.store(0, Ordering::SeqCst);
        } else {
            drop((c1, c2));
            assert_eq!(single.workers()[0].load(), 1);
            let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
            assert_eq!(faults, 0);
            assert!(
                !admitted.takes_owed(),
                "restated clearing an over bit on a NotReady member must not owe a wake"
            );
            engine.tickets.reported(&wrapped, Instant::now());
            assert!(
                looks.lock().is_empty(),
                "restated clearing an over bit on a NotReady member must not owe a put_out look"
            );
            assert!(room.has_waiters());
        }

        room.unbook(FIRST);
        let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
        drop((g_v0, v0, wait_v0));
    };

    run_case(true);
    run_case(false);
}

#[test]
fn uncounted_unobservable_member_recheck_never_owes_put_out_look() {
    use smg_worker::{test_support::without_runtime_state, worker::WorkerStatus};

    use crate::tracking::Placed;

    let spec = first_fit_reopen_half_spec();
    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-gate-unobs", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    assert!(w0.runtime_state().is_none());
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    assert_eq!(single.workers()[0].load(), 3);
    let _ = engine.admitted_swept(Instant::now());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(put_out(&wait_v0).is_none());

    single.workers()[0].set_status(WorkerStatus::NotReady);
    let _ = engine.admitted_swept(Instant::now());
    let _ = admitted.takes_owed();

    let looks = Arc::new(Mutex::new(Vec::new()));
    let wrapped = CountingRooms {
        inner: &doc,
        looks: Arc::clone(&looks),
    };
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(looks.lock().is_empty(), "baseline must record zero looks");

    // Load drops 3 -> 2 (still above 50% reopen = 1.5): recheck_unobservable takes `after < prev`.
    drop(c1);
    assert_eq!(single.workers()[0].load(), 2);
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        looks.lock().is_empty(),
        "recheck_unobservable after < prev must not owe a release or put_out look for a NotReady member"
    );
    assert!(!admitted.takes_owed());

    // Load drops 2 -> 1 (<= 1.5): stabilize clears the over bit, still NotReady.
    drop(c2);
    assert_eq!(single.workers()[0].load(), 1);
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        looks.lock().is_empty(),
        "recheck_unobservable clear on a NotReady member must not owe a put_out look"
    );
    assert!(!admitted.takes_owed());

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((g_v0, v0, wait_v0));
}

#[test]
fn fifo_waiter_wakes_when_idle_worker_joins_fresh_list_beside_not_ready_drop() {
    use smg_worker::{test_support::without_runtime_state, worker::WorkerStatus};

    use crate::{
        engine::{framework::admission::DeferredDrops, records::worker_id},
        tracking::Placed,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("FIFO candidate.in_flight limit 1 spec");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-fifo-join", WorkerType::Regular, 2);
    let w_a = without_runtime_state(Arc::clone(&raw[0]));
    let w_b = Arc::clone(&raw[1]);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let g_a = Placed::from(Arc::clone(&w_a)).guard(None);
    assert_eq!(w_a.load(), 1);

    let ask_a = PlaceRequest {
        priority: -5,
        ..PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()))
    };
    let Err(Unplaced::Held(h1)) = engine.place(&ask_a).map(|_| ()) else {
        panic!("FIFO waiter h1 must queue behind classic guard on unobservable A");
    };
    assert!(!engine.tickets.turned_for(h1.id, "model-a", FIRST));

    drop(g_a);
    assert_eq!(w_a.load(), 0);
    w_a.set_status(WorkerStatus::NotReady);

    let list_ab = PublishedList::new(Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]));
    let ask_ab = PlaceRequest {
        priority: -5,
        ..PlaceRequest::of("model-a", WorkerLists::Single(list_ab.lent()))
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask_ab).map(|_| ()) else {
        panic!("second equal-priority request must queue while h1 holds the new turn");
    };
    assert!(
        engine.tickets.turned_for(h1.id, "model-a", FIRST),
        "FIFO waiter h1 must wake when idle worker B joins a fresh list beside NotReady A"
    );

    let redeemed = engine
        .place(&PlaceRequest {
            ticket: Some(h1),
            ..ask_ab
        })
        .expect("woken FIFO waiter must place on idle B");
    assert_eq!(redeemed.worker.url(), w_b.url());

    let doc = engine.in_force();
    let _ = engine.tickets.give_up(h2.id, &*doc, Instant::now());
    drop(redeemed);

    // Preemption side: joining idle B beside NotReady A's load drop must signal an ordinary wake
    // without treating A's decrease as a preemption release for a parked TurnsOut head.
    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-fifo-join-no-rel", WorkerType::Regular, 3);
    let w_a = without_runtime_state(Arc::clone(&raw[0]));
    let w_v = without_runtime_state(Arc::clone(&raw[1]));
    let w_b = Arc::clone(&raw[2]);
    let list_av = PublishedList::new(Arc::from([Arc::clone(&w_a), Arc::clone(&w_v)]));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let v_url = w_v.url().to_owned();
    let only_v = |candidate: &dyn Worker| candidate.url() == v_url;
    let (v_a, wait_v) = engine.preemptible(|| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&only_v),
                ..PlaceRequest::of("model-a", WorkerLists::Single(list_av.lent()))
            })
            .map(Placement::kept)
    });
    let (mut v_a, wait_v) = (v_a.expect("victim on w_v"), wait_v.expect("v_a listed"));
    let g_v = v_a.guard(None);
    let g_v_extra = Placed::from(Arc::clone(&w_v)).guard(None);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);

    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let ask_a = PlaceRequest {
        priority: -5,
        ..PlaceRequest::of("model-a", WorkerLists::Single(list_av.lent()))
    };
    let Err(Unplaced::Held(h)) = engine.place(&ask_a).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(
        put_out(&wait_v).is_none(),
        "h must park in TurnsOut while w_v is at 2/1 and w_a is reserved"
    );

    // Drop extra guard so v_a (1 -> 0) becomes evictable on any future release, and saturate w_a.
    drop(g_v_extra);
    let g_a = Placed::from(Arc::clone(&w_a)).guard(None);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    let _ = admitted.takes_owed();
    let _ = room.take_released();

    let looks = Arc::new(Mutex::new(Vec::new()));
    let wrapped = CountingRooms {
        inner: &doc,
        looks: Arc::clone(&looks),
    };
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(looks.lock().is_empty(), "baseline must record zero looks");
    assert!(put_out(&wait_v).is_none());

    drop(g_a);
    w_a.set_status(WorkerStatus::NotReady);
    let workers_avb: Arc<[Arc<dyn Worker>]> =
        Arc::from([Arc::clone(&w_a), Arc::clone(&w_v), Arc::clone(&w_b)]);
    let ids_avb = [
        worker_id(w_a.as_ref()),
        worker_id(w_v.as_ref()),
        worker_id(w_b.as_ref()),
    ];
    let mut drops = DeferredDrops::default();
    let (woke, faults) = admitted.staffed_into(
        &room,
        0,
        (&workers_avb, &ids_avb, None),
        None,
        (&engine.clock, Instant::now()),
        &mut drops,
    );
    assert_eq!(faults, 0);
    assert!(
        woke,
        "idle B becoming counted and free must signal an ordinary wake"
    );
    assert!(
        !room.take_released(),
        "ordinary wake from idle B joining beside NotReady A must not set room.released"
    );
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        looks.lock().is_empty(),
        "ordinary wake from idle B joining beside NotReady A's load drop must not trigger an eviction retry"
    );
    assert!(put_out(&wait_v).is_none());
    assert!(room.has_waiters());

    room.owe();
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        !looks.lock().is_empty() && put_out(&wait_v).is_some(),
        "control: an explicit release must rearm parked TurnsOut head h and evict listed victim v_a"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((g_v, v_a, wait_v, drops));
}

#[test]
fn ready_member_uncounted_on_second_rule_freed_sized_room_never_owes_put_out_look() {
    use smg_worker::test_support::without_runtime_state;

    use crate::tracking::Placed;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 3,
                            "reopen_at_percent": 50,
                            "metrics": [{ "name": "candidate.in_flight" }]
                        },
                        {
                            "limit": 10,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "sent.requests" }
                            ]
                        }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit two-rule spec with required load.running signal");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-freed-uncounted", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    // Staff the list at unheld priority 0, then report only w1 so w0 stays Ready but uncounted
    // on rule 1 (missing load.running).
    drop(place(Some(1), 0).expect("initial unheld placement staffs the list"));
    let sampled = Instant::now();
    let mut w1_load = one_rank_load_reqs_only(0, 0.0, 0.0);
    w1_load.loads[0].num_running_reqs = 0;
    w1_load.sampled_at = Some(sampled);
    let loads =
        LoadSnapshot::from_loads_for_test(vec![(single.workers()[1].url().to_owned(), w1_load)]);
    engine.admitted_loads(&loads, sampled);

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (
        v0.expect("victim v0 on Ready w0"),
        wait_v0.expect("v0 listed"),
    );
    let g_v0 = v0.guard(None);
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    assert_eq!(single.workers()[0].load(), 3);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    let _ = admitted.takes_owed();

    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("preempting head h must queue and park in TurnsOut");
    };
    assert!(put_out(&wait_v0).is_none());

    let looks = Arc::new(Mutex::new(Vec::new()));
    let wrapped = CountingRooms {
        inner: &doc,
        looks: Arc::clone(&looks),
    };
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(looks.lock().is_empty(), "baseline must record zero looks");
    assert!(room.has_waiters());

    // Ready w0 drops 3 -> 2 (still > 50% reopen = 1.5), setting freed_sized_room in Held::restate.
    // Rule 1 is still missing load.running, so counts_for_release must reject the release.
    drop(c1);
    assert_eq!(single.workers()[0].load(), 2);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    assert!(
        !admitted.takes_owed(),
        "freed_sized_room on a Ready member uncounted on rule 1 must not owe a wake"
    );
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        looks.lock().is_empty(),
        "freed_sized_room on a Ready member uncounted on rule 1 must not trigger an eviction retry"
    );
    assert!(put_out(&wait_v0).is_none());
    assert!(room.has_waiters());

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((c2, g_v0, v0, wait_v0));
}

fn run_restate_deferral_with_request_metrics_case(crossing_in_flight: bool) {
    use smg_worker::identity::basic::WorkerLoadGuard;

    use crate::engine::framework::admission::at_the_put_out_look;

    {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "single": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "admissions": {
                "adm_a": {
                    "load_limits": {
                        "single": [
                            {
                                "limit": 100,
                                "metrics": [
                                    { "name": "sent.tokens" },
                                    { "name": "request.prompt_tokens" }
                                ]
                            },
                            {
                                "limit": 3,
                                "metrics": [
                                    { "name": "candidate.in_flight" },
                                    { "name": "request.max_output_tokens" }
                                ]
                            }
                        ]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [
                            {
                                "priority": -1,
                                "size": 8,
                                "timeout_ms": 10000,
                                "starvation_threshold_ms": 5000,
                                "order": "first-fit"
                            },
                            {
                                "priority": -4,
                                "size": 8,
                                "timeout_ms": 10000,
                                "starvation_threshold_ms": 5000,
                                "order": "first-fit",
                                "can_preempt": true
                            },
                            {
                                "priority": -11,
                                "size": 8,
                                "timeout_ms": 10000,
                                "preemptible": "before_first_byte"
                            }
                        ]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
            ]
        }))
        .expect("first-fit spec with request.prompt_tokens and request.max_output_tokens");

        let engine = in_flight::counting_hosted(&spec);
        let ids = [7_u32; 100];
        let label = if crossing_in_flight {
            "single-req-fit-recheck"
        } else {
            "single-req-pick-restate"
        };
        let single_a = PublishedList::new(side(label, WorkerType::Regular, 3));
        let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
            let rule = |candidate: &dyn Worker| {
                url_filter
                    .as_deref()
                    .is_none_or(|wanted| candidate.url() == wanted)
            };
            let ask = PlaceRequest {
                priority,
                prompt,
                admits: Some(&rule),
                ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
            };
            engine.place(&ask).map(Placement::kept)
        };

        let pick_pub = PublishedList::new(Arc::clone(single_a.workers()));
        if !crossing_in_flight {
            let a0_filter = single_a.workers()[0].url().to_owned();
            let rule = |c: &dyn Worker| c.url() == a0_filter;
            drop(
                engine
                    .place(&PlaceRequest {
                        priority: 0,
                        admits: Some(&rule),
                        ..PlaceRequest::of("model-a", WorkerLists::Single(pick_pub.lent()))
                    })
                    .expect("pre-staff pick_pub before queueing h_a"),
            );
        }
        let stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
        let extra_guard = crossing_in_flight
            .then(|| WorkerLoadGuard::with_key(Arc::clone(&single_a.workers()[0]), None));
        let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
        let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
        let (v_a, wait_a) = (v_a.expect("victim on model-a"), wait_a.expect("listed"));
        let fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

        let t0 = Instant::now();
        let report_a0 = |sampled: Instant| {
            let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
            load.sampled_at = Some(sampled);
            let loads = LoadSnapshot::from_loads_for_test(vec![(
                single_a.workers()[0].url().to_owned(),
                load,
            )]);
            engine.admitted_loads(&loads, sampled);
        };
        report_a0(t0);

        let doc = engine.in_force();
        let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
        let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
            panic!("blocker must queue");
        };
        let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
            panic!("head h_a must queue behind blocker");
        };
        room_a.unbook(FIRST);
        engine.wake_owed(&doc);
        assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
        assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));

        let kept_cross: Arc<Mutex<Option<WorkerLoadGuard>>> = Arc::new(Mutex::new(None));
        let kept_pick: Arc<Mutex<Option<Placement<'static>>>> = Arc::new(Mutex::new(None));
        let hook_ran = Arc::new(AtomicBool::new(false));
        if crossing_in_flight {
            let kept_cross_in = Arc::clone(&kept_cross);
            let a0 = Arc::clone(&single_a.workers()[0]);
            let hook_ran_in = Arc::clone(&hook_ran);
            at_the_put_out_look(move || {
                hook_ran_in.store(true, Ordering::SeqCst);
                *kept_cross_in.lock() = Some(WorkerLoadGuard::with_key(a0, None));
            });
        } else {
            let a0_filter = single_a.workers()[0].url().to_owned();
            let hook_ran_in = Arc::clone(&hook_ran);
            let kept_pick_in = Arc::clone(&kept_pick);
            at_the_put_out_look(move || {
                hook_ran_in.store(true, Ordering::SeqCst);
                let toks = [7_u32; 5];
                let rule = |c: &dyn Worker| c.url() == a0_filter;
                let mut picked = engine
                    .place(&PlaceRequest {
                        priority: 0,
                        prompt: Prompt {
                            tokens: Some(&toks),
                            ..Prompt::NONE
                        },
                        admits: Some(&rule),
                        ..PlaceRequest::of("model-a", WorkerLists::Single(pick_pub.lent()))
                    })
                    .expect("non-crossing pick during restate")
                    .kept();
                picked.sent(Side::Single);
                *kept_pick_in.lock() = Some(picked);
            });
        }

        report_a0(t0 + Duration::from_millis(5));
        assert!(hook_ran.load(Ordering::SeqCst), "restate hook must run");
        assert!(
            put_out(&wait_a).is_none(),
            "crossing_in_flight={crossing_in_flight}: restate deferral with request metrics must not rearm h_a or evict v_a"
        );

        let fill_a1_2 = (!crossing_in_flight).then(|| {
            let mut p = place_a(Some(1), 0, 10).expect("overload a1 to 100");
            p.sent(Side::Single);
            assert!(
                put_out(&wait_a).is_none(),
                "overloading a1 must not rearm h_a"
            );
            p
        });
        room_a.unbook(FIRST);
        engine.wake_owed(&doc);
        assert!(
            put_out(&wait_a).is_some(),
            "crossing_in_flight={crossing_in_flight}: genuine turn release must evict v_a"
        );

        drop((
            fill_a1_2,
            kept_cross.lock().take(),
            kept_pick.lock().take(),
            extra_guard,
        ));
        room_a.unbook(FIRST);
        let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
        drop((fill_a2, fill_a1, stays_a0, v_a, wait_a));
    }
}

#[test]
fn non_crossing_pick_during_restate_with_request_metrics_does_not_rearm_turns_out_head() {
    run_restate_deferral_with_request_metrics_case(false);
}

#[test]
fn sizing_restate_invalidation_recovery_with_request_metrics_does_not_rearm_turns_out_head() {
    run_restate_deferral_with_request_metrics_case(true);
}

#[test]
fn unchanged_equal_size_dispatch_with_request_metrics_does_not_rearm_turns_out_head() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("first-fit sent.tokens + request.max_output_tokens spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let single_a = PublishedList::new(side("single-eq-dispatch", WorkerType::Regular, 3));
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on a2"), wait_a.expect("v_a listed"));
    let mut fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

    let doc = engine.in_force();
    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("head h_a must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));

    // Dispatch fill_a2 at its booked 30 tokens on the still-full 100/100 worker.
    fill_a2.sent(Side::Single);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_none(),
        "unchanged equal-size dispatch on full worker must not rearm parked TurnsOut head"
    );

    let mut fill_a1_2 = place_a(Some(1), 0, 10).expect("overload a1 to 100");
    fill_a1_2.sent(Side::Single);
    assert!(put_out(&wait_a).is_none(), "overloading a1 frees nothing");
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_some(),
        "control: genuine turn release must rearm h_a and evict v_a"
    );

    room_a.unbook(FIRST);
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    drop((fill_a1_2, fill_a2, fill_a1, stays_a0, v_a, wait_a));
}

#[test]
fn request_room_publication_on_uncounted_member_never_owes_put_out_look() {
    use smg_worker::test_support::without_runtime_state;

    use crate::tracking::Placed;

    // Case A: rejudged_step room store (unobservable recheck 3 -> 2 on Ready member missing rule 1).
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 3,
                            "reopen_at_percent": 50,
                            "metrics": [
                                { "name": "candidate.in_flight" },
                                { "name": "request.max_output_tokens" }
                            ]
                        },
                        {
                            "limit": 10,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "sent.requests" }
                            ]
                        }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("two-rule spec with request.max_output_tokens");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-req-uncounted", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    drop(place(Some(1), 0).expect("staffs list"));
    let sampled = Instant::now();
    let mut w1_load = one_rank_load_reqs_only(0, 0.0, 0.0);
    w1_load.loads[0].num_running_reqs = 0;
    w1_load.sampled_at = Some(sampled);
    let loads =
        LoadSnapshot::from_loads_for_test(vec![(single.workers()[1].url().to_owned(), w1_load)]);
    engine.admitted_loads(&loads, sampled);

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    let _ = admitted.takes_owed();

    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("head h must park in TurnsOut");
    };
    let looks = Arc::new(Mutex::new(Vec::new()));
    let wrapped = CountingRooms {
        inner: &doc,
        looks: Arc::clone(&looks),
    };
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(looks.lock().is_empty(), "baseline must record zero looks");

    // Drop 3 -> 2 and call reported() BEFORE sweeping so recheck_unobservable -> rejudged_step runs.
    drop(c1);
    engine.tickets.reported(&wrapped, Instant::now());
    assert!(
        looks.lock().is_empty(),
        "rejudged_step room publication on an uncounted member must not trigger a put_out look"
    );
    assert!(put_out(&wait_v0).is_none());

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((c2, g_v0, v0, wait_v0));
}

#[test]
fn publish_request_room_on_uncounted_member_never_owes_put_out_look() {
    // Case B: publish_request_room on a non-overloaded Ready member missing load.running on rule 1.
    let spec_b: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 100,
                            "metrics": [
                                { "name": "sent.tokens" },
                                { "name": "request.max_output_tokens" }
                            ]
                        },
                        {
                            "limit": 10,
                            "metrics": [
                                { "name": "load.running" },
                                { "name": "sent.requests" }
                            ]
                        }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("two-rule sent.tokens + request.max_output_tokens spec");

    let engine_b = in_flight::counting_hosted(&spec_b);
    let ids = [7_u32; 100];
    let single_b = PublishedList::new(side("single-pub-uncounted", WorkerType::Regular, 4));
    let place_b = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_b.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_b.lent()))
        };
        engine_b.place(&ask).map(Placement::kept)
    };

    let mut s0 = place_b(Some(0), 0, 50).expect("non-overloaded send on uncounted w0");
    s0.sent(Side::Single);
    let sampled = Instant::now();
    let mut r1 = one_rank_load_reqs_only(0, 0.0, 0.0);
    r1.loads[0].num_running_reqs = 0;
    r1.sampled_at = Some(sampled);
    let loads_b = LoadSnapshot::from_loads_for_test(vec![
        (single_b.workers()[1].url().to_owned(), r1.clone()),
        (single_b.workers()[2].url().to_owned(), r1.clone()),
        (single_b.workers()[3].url().to_owned(), r1),
    ]);
    engine_b.admitted_loads(&loads_b, sampled);

    let (v2, wait_v2) = engine_b.preemptible(|| place_b(Some(2), -100, 70));
    let (v2, wait_v2) = (v2.expect("victim v2"), wait_v2.expect("v2 listed"));
    let f2 = place_b(Some(2), -2, 30).expect("fill w2 to 100");
    let f1 = place_b(Some(1), -2, 90).expect("fill w1 to 90");
    let f3 = place_b(Some(3), -2, 90).expect("fill w3 to 90");

    let doc_b = engine_b.in_force();
    let room_b = doc_b.room("adm", "model-a", FIRST).expect("room_b");
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place_b(None, -2, 50).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h_b)) = place_b(None, -5, 50).map(|_| ()) else {
        panic!("head h_b must queue behind blocker");
    };
    room_b.unbook(FIRST);
    engine_b.wake_owed(&doc_b);
    assert!(engine_b
        .tickets
        .give_up(t_block.id, &*doc_b, Instant::now()));
    assert!(put_out(&wait_v2).is_none(), "h_b must park in TurnsOut");
    assert!(LoadLimits::book(&room_b, Part::default(), FIRST));

    let looks_b = Arc::new(Mutex::new(Vec::new()));
    let wrapped_b = CountingRooms {
        inner: &doc_b,
        looks: Arc::clone(&looks_b),
    };
    engine_b.tickets.reported(&wrapped_b, Instant::now());
    assert!(looks_b.lock().is_empty());
    assert!(put_out(&wait_v2).is_none());

    // Ending s0 on non-overloaded uncounted w0 runs rejudge_ended -> publish_request_room(true).
    drop(s0);
    assert!(
        !room_b.take_released(),
        "publish_request_room on an uncounted member must not set room.released"
    );
    engine_b.tickets.reported(&wrapped_b, Instant::now());
    assert!(
        looks_b.lock().is_empty(),
        "publish_request_room on an uncounted member must not trigger a put_out look"
    );
    assert!(
        put_out(&wait_v2).is_none(),
        "publish_request_room on an uncounted member must not rearm h_b or evict v2"
    );

    room_b.owe();
    engine_b.tickets.reported(&wrapped_b, Instant::now());
    assert!(
        !looks_b.lock().is_empty() && put_out(&wait_v2).is_some(),
        "control: explicit release must rearm parked h_b and evict v2"
    );

    room_b.unbook(FIRST);
    room_b.unbook(FIRST);
    let _ = engine_b.tickets.give_up(h_b.id, &*doc_b, Instant::now());
    drop((f3, f1, f2, v2, wait_v2));
}

#[test]
fn aged_promoted_head_preserves_request_terms_at_whole_ceiling_and_skips_send_sizing() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": {
                "filter": [
                    "healthy",
                    { "has-capacity": { "refuse_when_all_overloaded": true } }
                ],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "reopen_at_percent": 80,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 10,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit 10-token 80%-reopen spec with request.max_output_tokens");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 16];
    let single = PublishedList::new(side("single-aged-req-terms", WorkerType::Regular, 1));
    let place = |priority: i32, tokens: usize, max_out: u32, ticket: Option<Ticket>| {
        engine.place(&PlaceRequest {
            priority,
            ticket,
            max_output_tokens: max_out,
            prompt: Prompt {
                tokens: (tokens > 0).then_some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        })
    };

    let (v1, wait_v1) = engine.preemptible(|| place(-100, 8, 0, None).map(Placement::kept));
    let (v1, wait_v1) = (
        v1.expect("8-token older victim"),
        wait_v1.expect("v1 listed"),
    );
    let (v2, wait_v2) = engine.preemptible(|| place(-100, 2, 0, None).map(Placement::kept));
    let (v2, wait_v2) = (
        v2.expect("2-token newer victim"),
        wait_v2.expect("v2 listed"),
    );

    let Err(Unplaced::Held(blocker)) = place(-2, 2, 0, None).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(head)) = place(-5, 9, 3, None).map(|_| ()) else {
        panic!("aged candidate head must queue behind blocker");
    };

    let now = Instant::now() + Duration::from_millis(20);
    let doc = engine.in_force();
    assert!(engine.tickets.give_up(blocker.id, &*doc, now));

    assert!(
        put_out(&wait_v2).is_none(),
        "aged head asking 3 output tokens must not evict 2-token victim leaving 8 + 3 > 10"
    );
    assert!(
        put_out(&wait_v1).is_some(),
        "aged head must evict 8-token victim (leaving 2 + 3 < 10) while skipping send sizing (2 + 9 > 10)"
    );

    drop((v1, wait_v1));
    engine.tickets.reported(&*doc, now);
    assert!(engine.tickets.turned_for(head.id, "model-a", FIRST));
    let redeemed = place(-5, 9, 3, Some(head))
        .expect("aged turn must redeem without has-capacity refusal after evicting v1");
    drop((redeemed, v2, wait_v2));
}

#[test]
fn partial_load_panic_on_joining_worker_does_not_wake_fifo_waiter() {
    use std::{panic::panic_any, sync::atomic::AtomicU32};

    use crate::{engine::framework::admission::on_worker_load, tracking::Placed};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy", "has-capacity"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [
                        { "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": "load.max_running", "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        { "priority": -1, "size": 8, "timeout_ms": 10000 }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("FIFO finite candidate.in_flight + unbounded load.max_running spec");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-partial-panic", WorkerType::Regular, 2);
    let w_a = Arc::clone(&raw[0]);
    let w_b = Arc::clone(&raw[1]);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let g_a = Placed::from(Arc::clone(&w_a)).guard(None);

    let Err(Unplaced::Held(h1)) = engine
        .place(&PlaceRequest {
            priority: -5,
            ..PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()))
        })
        .map(|_| ())
    else {
        panic!("FIFO waiter h1 must queue behind full A");
    };

    let armed = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicU32::new(0));
    let armed_cb = Arc::clone(&armed);
    let calls_cb = Arc::clone(&calls);
    let b_url = w_b.url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == b_url
            && armed_cb.load(Ordering::SeqCst)
            && calls_cb.fetch_add(1, Ordering::SeqCst) == 1
        {
            panic_any("second rule load read panics during join restate");
        }
    });

    let list_ab = PublishedList::new(Arc::from([Arc::clone(&w_a), Arc::clone(&w_b)]));
    let Err(Unplaced::Held(h2)) = engine
        .place(&PlaceRequest {
            priority: -5,
            ..PlaceRequest::of("model-a", WorkerLists::Single(list_ab.lent()))
        })
        .map(|_| ())
    else {
        panic!("h2 must queue while A is full and B's load read panicked");
    };
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(
        !engine.tickets.turned_for(h1.id, "model-a", FIRST),
        "partial load panic on joining B must close finite rule 0 and must not wake FIFO waiter h1"
    );

    armed.store(false, Ordering::SeqCst);
    engine.upkeep(Instant::now());
    assert!(
        engine.tickets.turned_for(h1.id, "model-a", FIRST),
        "FIFO waiter h1 must wake once B recovers cleanly on upkeep"
    );

    let redeemed = engine
        .place(&PlaceRequest {
            priority: -5,
            ticket: Some(h1),
            ..PlaceRequest::of("model-a", WorkerLists::Single(list_ab.lent()))
        })
        .expect("recovered B must accept h1");
    assert_eq!(redeemed.worker.url(), w_b.url());

    let doc = engine.in_force();
    let _ = engine.tickets.give_up(h2.id, &*doc, Instant::now());
    drop((redeemed, g_a));
}

#[test]
fn sweep_load_decrease_on_ready_unobservable_worker_evicts_victim_without_reopening() {
    use std::panic::panic_any;

    use smg_worker::test_support::without_runtime_state;

    use crate::{engine::framework::admission::on_worker_load, tracking::Placed};

    let spec = first_fit_reopen_half_spec();
    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-sweep-drop-ready", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    assert_eq!(single.workers()[0].load(), 3);
    let _ = engine.admitted_swept(Instant::now());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("head h must park in TurnsOut");
    };
    assert!(put_out(&wait_v0).is_none());

    // Panic recovery at unchanged load 3 must NOT signal a preemption release.
    let panic_w0 = Arc::new(AtomicBool::new(true));
    let panic_cb = Arc::clone(&panic_w0);
    let w0_url = single.workers()[0].url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == w0_url && panic_cb.load(Ordering::SeqCst) {
            panic_any("w0 load read fails");
        }
    });
    let _ = admitted.swept(&engine.clock, Instant::now());
    let _ = admitted.takes_owed();
    panic_w0.store(false, Ordering::SeqCst);
    let _ = admitted.swept(&engine.clock, Instant::now());
    assert!(
        !admitted.takes_owed(),
        "panic recovery onto a still-overloaded worker must not owe a preemption release"
    );
    assert!(put_out(&wait_v0).is_none());

    // Genuine counted drop 3 -> 2 (still > 50% reopen = 1.5, but v0 now leaves 1 <= 1.5).
    drop(c1);
    assert_eq!(single.workers()[0].load(), 2);
    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_v0).is_some(),
        "sweep observing genuine 3 -> 2 drop on Ready unobservable w0 must evict v0 while w1 stays reserved"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((c2, g_v0, v0, wait_v0));
}

#[test]
fn wake_deferred_orders_promotes_turns_out_head_after_unobservable_refresh_release() {
    use smg_worker::test_support::without_runtime_state;

    use crate::tracking::Placed;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 3,
                        "reopen_at_percent": 50,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -6,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5,
                            "order": "first-fit"
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm" }
        ]
    }))
    .expect("first-fit 50%-reopen spec with starving lower band");

    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-deferred-order-rel", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at: Option<usize>, priority: i32| {
        let url_filter = at.map(|idx| single.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let (v0, wait_v0) = engine.preemptible(|| place(Some(0), -100));
    let (mut v0, wait_v0) = (v0.expect("victim v0"), wait_v0.expect("v0 listed"));
    let g_v0 = v0.guard(None);
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let _ = engine.admitted_swept(Instant::now());

    let doc = engine.in_force();
    let room = doc.room("adm", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(h)) = place(None, -5).map(|_| ()) else {
        panic!("head h must park in TurnsOut");
    };
    let Err(Unplaced::Held(t_aged)) = place(None, -8).map(|_| ()) else {
        panic!("lower-priority t_aged must queue behind h");
    };
    assert!(put_out(&wait_v0).is_none());

    thread::sleep(Duration::from_millis(15));
    assert!(room.unbook_quiet(FIRST));
    let _ = room.take_released();
    let Err(Unplaced::Held(t_trigger)) = place(None, -5).map(|_| ()) else {
        panic!("t_trigger must queue after starved_ahead books w1 for t_aged and defers order");
    };
    assert!(
        engine.tickets.turned_for(t_aged.id, "model-a", FIRST),
        "starved t_aged must reserve open w1"
    );
    assert!(put_out(&wait_v0).is_none());

    // Drop c1 (3 -> 2) and run wake_tickets (wake_deferred_orders only, no trailing wake_owed).
    drop(c1);
    engine.wake_tickets(Instant::now());
    assert!(
        put_out(&wait_v0).is_some(),
        "wake_deferred_orders must consume the release discovered during its unobservable refresh and evict v0"
    );

    let now = Instant::now();
    let _ = engine.tickets.give_up(t_aged.id, &*doc, now);
    let _ = engine.tickets.give_up(t_trigger.id, &*doc, now);
    let _ = engine.tickets.give_up(h.id, &*doc, now);
    drop((c2, g_v0, v0, wait_v0));
}

#[test]
fn routine_sweep_does_not_replay_post_park_sent_end_on_overloaded_worker() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 100,
                            "reopen_at_percent": 50,
                            "metrics": [{ "name": "sent.tokens" }]
                        },
                        { "limit": 10, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("first-fit 50%-reopen sent.tokens spec");

    let engine = in_flight::counting_hosted(&spec);
    let ids = [7_u32; 100];
    let single_a = PublishedList::new(side("single-post-park-sent-end", WorkerType::Regular, 3));
    let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
        let rule = |candidate: &dyn Worker| {
            url_filter
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted)
        };
        let ask = PlaceRequest {
            priority,
            prompt,
            admits: Some(&rule),
            ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
        };
        engine.place(&ask).map(Placement::kept)
    };

    let stays_a0 = place_a(Some(0), -2, 80).expect("fill a0 to 80");
    let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
    let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
    let (v_a, wait_a) = (v_a.expect("victim on a2"), wait_a.expect("v_a listed"));
    let mut sent_e = place_a(Some(2), -2, 10).expect("10-token send e on a2");
    sent_e.sent(Side::Single);
    let fill_a2 = place_a(Some(2), -2, 20).expect("fill a2 to 100");
    engine.upkeep(Instant::now());

    let doc = engine.in_force();
    let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
        panic!("head h_a must queue behind blocker");
    };
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
    assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");

    // End sent_e: a2 stays over at 90 > 50, rejudge_ended signals live, h_a looks and parks again.
    drop(sent_e);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_none(),
        "h_a must park again when free=2 > turns_out=1 during live sent_e release"
    );

    // Book second turn (free=2 <= turns_out=2) and sweep: upkeep must not replay sent_e's end.
    assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_a).is_none(),
        "routine sweep must not replay already-handled sent_e end or evict v_a without a new release"
    );

    single_a.workers()[1].set_status(WorkerStatus::NotReady);
    engine.upkeep(Instant::now());
    assert!(put_out(&wait_a).is_none(), "NotReady frees nothing");
    room_a.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_a).is_some(),
        "control: genuine turn release must rearm h_a and evict v_a"
    );

    room_a.unbook(FIRST);
    let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
    drop((fill_a2, fill_a1, stays_a0, v_a, wait_a));
}

#[test]
fn routine_sweep_does_not_replay_pre_park_sent_end_from_prev_on() {
    for on_overloaded in [true, false] {
        let spec: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "single": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "admissions": {
                "adm_a": {
                    "load_limits": {
                        "single": [{
                            "limit": 100,
                            "reopen_at_percent": 50,
                            "metrics": [
                                { "name": "sent.tokens" },
                                { "name": "request.max_output_tokens" }
                            ]
                        }]
                    },
                    "scheduler": {
                        "mode": "enforce",
                        "retry_after_s": { "min": 1, "max": 2 },
                        "queues": [
                            {
                                "priority": -1,
                                "size": 8,
                                "timeout_ms": 10000,
                                "starvation_threshold_ms": 5000,
                                "order": "first-fit"
                            },
                            {
                                "priority": -4,
                                "size": 8,
                                "timeout_ms": 10000,
                                "starvation_threshold_ms": 5000,
                                "order": "first-fit",
                                "can_preempt": true
                            },
                            {
                                "priority": -11,
                                "size": 8,
                                "timeout_ms": 10000,
                                "preemptible": "before_first_byte"
                            }
                        ]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
            ]
        }))
        .expect("first-fit 50%-reopen sent.tokens + request.max_output_tokens spec");

        let engine = in_flight::counting_hosted(&spec);
        let ids = [7_u32; 100];
        let single_a = PublishedList::new(side(
            if on_overloaded {
                "single-pre-park-over-sent-end"
            } else {
                "single-pre-park-open-sent-end"
            },
            WorkerType::Regular,
            3,
        ));
        let place_a = |at: Option<usize>, priority: i32, tokens: usize| {
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let url_filter = at.map(|idx| single_a.workers()[idx].url().to_owned());
            let rule = |candidate: &dyn Worker| {
                url_filter
                    .as_deref()
                    .is_none_or(|wanted| candidate.url() == wanted)
            };
            let ask = PlaceRequest {
                priority,
                prompt,
                admits: Some(&rule),
                ..PlaceRequest::of("model-a", WorkerLists::Single(single_a.lent()))
            };
            engine.place(&ask).map(Placement::kept)
        };

        let stays_a0 = place_a(Some(0), -2, 70).expect("fill a0 to 70");
        let mut pre_a0 = (!on_overloaded).then(|| place_a(Some(0), -2, 10).expect("a0 to 80"));
        let fill_a1 = place_a(Some(1), -2, 90).expect("fill a1 to 90");
        let (v_a, wait_a) = engine.preemptible(|| place_a(Some(2), -100, 70));
        let (v_a, wait_a) = (v_a.expect("victim on a2"), wait_a.expect("v_a listed"));
        let mut fill_a2 = place_a(Some(2), -2, 30).expect("fill a2 to 100");

        let keep_a2 = if on_overloaded {
            // Dispatch and drop fill_a2 before filing waiters while a2 stays overloaded (70 > 50).
            fill_a2.sent(Side::Single);
            drop(fill_a2);
            None
        } else {
            let mut drop_a0 = pre_a0.take().expect("pre_a0");
            drop_a0.sent(Side::Single);
            drop(drop_a0);
            Some(fill_a2)
        };

        let doc = engine.in_force();
        let room_a = doc.room("adm_a", "model-a", FIRST).expect("room_a");
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));
        let Err(Unplaced::Held(t_block_a)) = place_a(None, -2, 50).map(|_| ()) else {
            panic!("blocker must queue");
        };
        let Err(Unplaced::Held(h_a)) = place_a(None, -5, 50).map(|_| ()) else {
            panic!("head h_a must queue behind blocker");
        };
        room_a.unbook(FIRST);
        engine.wake_owed(&doc);
        assert!(engine.tickets.give_up(t_block_a.id, &*doc, Instant::now()));
        assert!(put_out(&wait_a).is_none(), "h_a parks in TurnsOut");
        assert!(LoadLimits::book(&room_a, Part::default(), FIRST));

        engine.upkeep(Instant::now());
        assert!(
            put_out(&wait_a).is_none(),
            "on_overloaded={on_overloaded}: upkeep must not replay pre-park send completion from prev_on"
        );

        let mut fill_a1_2 = place_a(Some(1), 0, 10).expect("overload a1 to 100");
        fill_a1_2.sent(Side::Single);
        room_a.unbook(FIRST);
        engine.wake_owed(&doc);
        assert!(
            put_out(&wait_a).is_some(),
            "on_overloaded={on_overloaded}: control turn release must evict v_a"
        );

        room_a.unbook(FIRST);
        let _ = engine.tickets.give_up(h_a.id, &*doc, Instant::now());
        drop((keep_a2, fill_a1_2, fill_a1, stays_a0, v_a, wait_a));
    }
}

#[test]
fn aged_pd_cross_order_refile_defers_open_prefill_request_scan_off_request_path() {
    aged_pd_refile_defers_open_prefill_scan(false);
}

#[test]
fn inline_reported_behind_aged_pd_refile_defers_open_prefill_request_scan() {
    aged_pd_refile_defers_open_prefill_scan(true);
}

/// The wake that runs on a request's path behind the refile is `Tickets::reported` or
/// `Tickets::woken`.
fn aged_pd_refile_defers_open_prefill_scan(reported: bool) {
    use crate::engine::framework::admission::sizing::tests::count_member_scans;

    struct Roomless<'a>(&'a InForce);

    impl Rooms for Roomless<'_> {
        type Room<'a>
            = Arc<LoadLimits>
        where
            Self: 'a;

        fn room<'a>(&'a self, _: &str, _: &str, _: u8) -> Option<Self::Room<'a>> {
            None
        }
        fn number(&self) -> u64 {
            self.0.number()
        }
        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.0.unheld(admission, band, end, waited);
        }
    }

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "decode": { "filter": ["healthy"], "pick": "round-robin" },
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_pd": {
                "load_limits": {
                    "prefill": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.prompt_tokens" }
                        ]
                    }],
                    "decode": [{
                        "limit": 17,
                        "reopen_at_percent": 100,
                        "metrics": [{ "name": "sent.requests" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            },
            "adm_b": {
                "load_limits": {
                    "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 10000 }]
                }
            }
        },
        "bindings": [
            {
                "match": { "model": "model-a" },
                "plan": "pd-pair",
                "profile": { "prefill": "prefill", "decode": "decode" },
                "admission": "adm_pd"
            },
            {
                "match": { "model": "model-b" },
                "profile": "single",
                "admission": "adm_b"
            }
        ]
    }))
    .expect("PD first-fit spec with prefill request.prompt_tokens");

    let engine = in_flight::counting_hosted(&spec);
    let prefills = PublishedList::new(side("pd-aged-refile-p", WorkerType::Prefill, 16));
    let decodes = PublishedList::new(side("pd-aged-refile-d", WorkerType::Decode, 1));
    let single_b = PublishedList::new(side("pd-aged-refile-b", WorkerType::Regular, 1));
    let classes = PartnerClasses::number(1, [&[0_u32][..]; 16]);
    let ids = [7_u32; 64];

    let place_pd = |at_prefill: Option<usize>, priority: i32, tokens: usize| {
        let p_url = at_prefill.map(|idx| prefills.workers()[idx].url().to_owned());
        let d_url = decodes.workers()[0].url().to_owned();
        let rule = |candidate: &dyn Worker| {
            p_url
                .as_deref()
                .is_none_or(|wanted| candidate.url() == wanted || candidate.url() == d_url)
        };
        engine
            .place(&PlaceRequest {
                priority,
                prompt: Prompt {
                    tokens: Some(&ids[..tokens]),
                    ..Prompt::NONE
                },
                admits: Some(&rule),
                ..PlaceRequest::of(
                    "model-a",
                    WorkerLists::Pair(PairLists {
                        prefill: prefills.lent(),
                        decode: decodes.lent(),
                        classes: &classes,
                        admission: &Open,
                        prefill_places: None,
                        decode_places: None,
                        prefill_stalled: &[],
                        prefill_held: &[],
                        decode_stalled: &[],
                        decode_held: &[],
                    }),
                )
            })
            .map(Placement::kept)
    };

    // Place 50 tokens on each of the 16 prefill workers (all open with room 50, decode 16/17).
    let mut fills: Vec<_> = (0..16)
        .map(|i| place_pd(Some(i), -2, 50).expect("50-token prefill fill fits"))
        .collect();
    // Fill decode 17/17 with a listed victim whose prefill immediately completes.
    let (v_d, wait_v) = engine.preemptible(|| place_pd(Some(0), -100, 10));
    let (mut v_d, wait_v) = (v_d.expect("PD victim"), wait_v.expect("v_d listed"));
    v_d.sent(Side::Prefill);
    v_d.sent(Side::Decode);
    let end_p = ended_ok(Side::Prefill, v_d.id());
    v_d.ended(Side::Prefill, end_p);

    let Err(Unplaced::Held(t_block)) = place_pd(None, -2, 60).map(|_| ()) else {
        panic!("blocker must queue while decode is full");
    };
    let Err(Unplaced::Held(h_aged)) = place_pd(None, -5, 60).map(|_| ()) else {
        panic!("60-token head must queue behind blocker");
    };
    thread::sleep(Duration::from_millis(15));

    // Cross-order refile of t_block onto model-b promotes aged h_aged on model-a.
    let (b_placed, refile_scans) = count_member_scans(|| {
        engine
            .place(&PlaceRequest {
                priority: -2,
                ticket: Some(t_block),
                ..PlaceRequest::of("model-b", WorkerLists::Single(single_b.lent()))
            })
            .expect("model-b refile passes")
            .kept()
    });
    assert_eq!(
        refile_scans, 0,
        "cross-order refile must not scan open prefill sizing members synchronously on another request's path"
    );
    assert!(put_out(&wait_v).is_none());

    let doc = engine.in_force();
    let inline_scans = || {
        let wake = || {
            if reported {
                engine.tickets.reported(&*doc, Instant::now());
            } else {
                engine.tickets.woken(&*doc, Instant::now());
            }
        };
        count_member_scans(wake).1
    };
    assert_eq!(
        inline_scans(),
        0,
        "a wake on a request's path must leave the aged open-pool scan to the off-path wake"
    );
    assert!(put_out(&wait_v).is_none());

    // Off-path wake runs the scan and keeps v_d alive because no open prefill fits 60 tokens.
    let ((), off_path_scans) = count_member_scans(|| engine.wake_tickets(Instant::now()));
    assert!(
        off_path_scans >= 16,
        "off-path wake_tickets must inspect the 16 open prefill workers (got {off_path_scans})"
    );
    assert!(
        put_out(&wait_v).is_none(),
        "no open prefill worker satisfies 60 prompt tokens so v_d must not be evicted"
    );

    assert!(engine.tickets.give_up(h_aged.id, &*doc, Instant::now()));

    // Free p0 (room 100 > 60) while refilling decode 17/17 on p15: refile still skips scan, wake_tickets evicts v_d.
    let _ = fills.remove(0);
    let extra_d = place_pd(Some(15), -2, 1).expect("refill decode 17/17 on p15");
    let Err(Unplaced::Held(t_block2)) = place_pd(None, -2, 60).map(|_| ()) else {
        panic!("second blocker must queue");
    };
    let Err(Unplaced::Held(h_aged2)) = place_pd(None, -5, 60).map(|_| ()) else {
        panic!("second aged head must queue");
    };
    thread::sleep(Duration::from_millis(15));

    let (b_placed2, refile_scans2) = count_member_scans(|| {
        engine
            .place(&PlaceRequest {
                priority: -2,
                ticket: Some(t_block2),
                ..PlaceRequest::of("model-b", WorkerLists::Single(single_b.lent()))
            })
            .expect("second model-b refile passes")
            .kept()
    });
    assert_eq!(
        refile_scans2, 0,
        "cross-order refile must defer aged open-pool scan even when a prefill worker fits"
    );
    assert!(put_out(&wait_v).is_none());

    assert_eq!(
        inline_scans(),
        0,
        "a wake on a request's path must defer the aged open-pool scan even when a prefill fits"
    );
    assert!(put_out(&wait_v).is_none());
    // A wake on a request's path that seeks no head keeps the order owed to the off-path wake.
    engine.tickets.reported(&Roomless(&doc), Instant::now());

    engine.wake_tickets(Instant::now());
    assert!(
        put_out(&wait_v).is_some(),
        "off-path wake_tickets must scan open prefill and evict v_d once p0 satisfies request terms"
    );

    let _ = engine.tickets.give_up(h_aged2.id, &*doc, Instant::now());
    drop((b_placed2, b_placed, extra_d, fills, v_d, wait_v));
}

#[test]
fn unrelated_prefill_restate_does_not_consume_aged_decode_only_eviction() {
    use crate::engine::framework::admission::at_the_put_out_look;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "decode": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_pd": {
                "load_limits": {
                    "prefill": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
                    "decode": [{
                        "limit": 10,
                        "reopen_at_percent": 80,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.max_output_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 10,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [{
            "match": { "model": "model-a" },
            "plan": "pd-pair",
            "profile": { "prefill": "prefill", "decode": "decode" },
            "admission": "adm_pd"
        }]
    }))
    .expect("PD first-fit spec with request metrics on decode only");

    let engine = in_flight::counting_hosted(&spec);
    let prefills = PublishedList::new(side("pd-restate-p", WorkerType::Prefill, 1));
    let decodes = PublishedList::new(side("pd-restate-d", WorkerType::Decode, 1));
    let classes = PartnerClasses::number(1, [&[0_u32][..]; 1]);
    let ids = [7_u32; 16];
    let place_pd = |priority: i32, tokens: usize, max_out: u32| {
        engine.place(&PlaceRequest {
            priority,
            max_output_tokens: max_out,
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(
                "model-a",
                WorkerLists::Pair(PairLists {
                    prefill: prefills.lent(),
                    decode: decodes.lent(),
                    classes: &classes,
                    admission: &Open,
                    prefill_places: None,
                    decode_places: None,
                    prefill_stalled: &[],
                    prefill_held: &[],
                    decode_stalled: &[],
                    decode_held: &[],
                }),
            )
        })
    };

    let (v, wait_v) = engine.preemptible(|| place_pd(-100, 10, 0).map(Placement::kept));
    let (mut v, wait_v) = (v.expect("decode victim"), wait_v.expect("v listed"));
    v.sent(Side::Prefill);
    v.sent(Side::Decode);
    let end_p = ended_ok(Side::Prefill, v.id());
    v.ended(Side::Prefill, end_p);

    let t0 = Instant::now();
    let report_p0 = |sampled: Instant| {
        let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
        load.sampled_at = Some(sampled);
        let loads =
            LoadSnapshot::from_loads_for_test(vec![(prefills.workers()[0].url().to_owned(), load)]);
        engine.admitted_loads(&loads, sampled);
    };
    report_p0(t0);

    let Err(Unplaced::Held(t_block)) = place_pd(-2, 5, 0).map(|_| ()) else {
        panic!("blocker must queue while decode is full");
    };
    let Err(Unplaced::Held(h)) = place_pd(-5, 5, 3).map(|_| ()) else {
        panic!("aged head candidate must queue behind blocker");
    };

    let doc = engine.in_force();
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_cb = Arc::clone(&hook_ran);
    // Read behind `h`'s filing: a pause ahead of it cannot leave `h` under its threshold.
    let aged_at = Instant::now() + Duration::from_millis(20);
    at_the_put_out_look(move || {
        hook_ran_cb.store(true, Ordering::SeqCst);
        let doc_cb = engine.in_force();
        assert!(engine.tickets.give_up(t_block.id, &*doc_cb, aged_at));
    });
    report_p0(t0 + Duration::from_millis(5));

    assert!(hook_ran.load(Ordering::SeqCst), "p0 restate hook must run");
    assert!(
        put_out(&wait_v).is_some(),
        "unrelated prefill restate must not block or consume aged head's decode-only eviction"
    );

    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((v, wait_v));
}

/// A plain first-fit queue (-1), a preempting one (-4) and a preemptible one (-11) hold
/// `adm_a` under `single`'s load limits.
fn first_fit_put_out_spec(single: Value) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "single": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "adm_a": {
                "load_limits": { "single": single },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -4,
                            "size": 8,
                            "timeout_ms": 10000,
                            "starvation_threshold_ms": 5000,
                            "order": "first-fit",
                            "can_preempt": true
                        },
                        {
                            "priority": -11,
                            "size": 8,
                            "timeout_ms": 10000,
                            "preemptible": "before_first_byte"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "single", "admission": "adm_a" }
        ]
    }))
    .expect("a first-fit spec with a preempting queue")
}

/// Under [`first_fit_put_out_spec`]: on worker `at` of `list`, or on any worker.
fn place_first_fit(
    engine: &'static InProcess,
    list: &PublishedList,
    at: Option<usize>,
    (priority, tokens, max_output_tokens): (i32, usize, u32),
) -> Result<Placement<'static>, Unplaced> {
    let ids = [7_u32; 100];
    let wanted = at.map(|at| list.workers()[at].url().to_owned());
    let rule = |candidate: &dyn Worker| {
        wanted
            .as_deref()
            .is_none_or(|wanted| candidate.url() == wanted)
    };
    let ask = PlaceRequest {
        priority,
        max_output_tokens,
        prompt: Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        },
        admits: Some(&rule),
        ..PlaceRequest::of("model-a", WorkerLists::Single(list.lent()))
    };
    engine.place(&ask).map(Placement::kept)
}

#[test]
fn report_retiring_a_send_behind_a_handled_send_end_rearms_the_parked_head() {
    let spec = first_fit_put_out_spec(json!([{
        "limit": 100,
        "reopen_at_percent": 50,
        "metrics": [{ "name": "sent.tokens" }]
    }]));
    let engine = in_flight::counting_hosted(&spec);
    let single = PublishedList::new(side("single-later-send-retire", WorkerType::Regular, 2));
    let place = |at, priority, tokens| place_first_fit(engine, &single, at, (priority, tokens, 0));

    let stay = place(Some(0), -2, 30).expect("30 tokens booked on w0");
    let (v, wait_v) = engine.preemptible(|| place(Some(0), -100, 40));
    let (v, wait_v) = (v.expect("40-token victim on w0"), wait_v.expect("v listed"));
    let mut sent_10 = place(Some(0), -2, 10).expect("10-token send on w0");
    sent_10.sent(Side::Single);
    engine.upkeep(Instant::now());

    let doc = engine.in_force();
    let room = doc.room("adm_a", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place(None, -2, 50).map(|_| ()) else {
        panic!("blocker must queue while both turns are out");
    };

    // A live release tells the 10-token send's end; a 30-token send then fills w0.
    drop(sent_10);
    room.unbook(FIRST);
    let mut sent_30 = place(Some(0), 0, 30).expect("30-token send fills w0 to 100");
    sent_30.sent(Side::Single);

    let Err(Unplaced::Held(h)) = place(None, -5, 10).map(|_| ()) else {
        panic!("head h must queue behind the blocker");
    };
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(
        put_out(&wait_v).is_none(),
        "evicting 40 of 100 leaves 60 > 50: h parks with a turn out"
    );

    // A report retires the 30-token send: w0 falls to 70, and evicting 40 now leaves 30.
    thread::sleep(Duration::from_millis(2));
    let sampled = Instant::now();
    let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
    load.sampled_at = Some(sampled);
    let loads =
        LoadSnapshot::from_loads_for_test(vec![(single.workers()[0].url().to_owned(), load)]);
    engine.admitted_loads(&loads, sampled);
    assert!(
        put_out(&wait_v).is_some(),
        "no live release told the fall from 100 to 70: the restate must tell it and h evict v"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((sent_30, stay, v, wait_v));
}

#[test]
fn unchanged_sweep_behind_a_cancelled_weighted_booking_fabricates_no_release() {
    unchanged_weighted_sweep_fabricates_no_release(false);
}

#[test]
fn unchanged_sweep_behind_a_handled_weighted_send_end_fabricates_no_release() {
    unchanged_weighted_sweep_fabricates_no_release(true);
}

/// At the sweep, w0 holds one sent token and a two-token booking: 0.1 + 0.2 + 0.3 by its rule.
fn unchanged_weighted_sweep_fabricates_no_release(send_ends: bool) {
    let spec = first_fit_put_out_spec(json!([{
        "limit": 2.0,
        "reopen_at_percent": 80,
        "metrics": [
            { "name": "sent.tokens", "multiplier": 0.1 },
            { "name": "candidate.in_flight", "multiplier": 0.3 }
        ]
    }]));
    let engine = in_flight::counting_hosted(&spec);
    let name = if send_ends {
        "single-weighted-send-end"
    } else {
        "single-weighted-unpick"
    };
    let single = PublishedList::new(side(name, WorkerType::Regular, 3));
    let place = |at, priority, tokens| place_first_fit(engine, &single, at, (priority, tokens, 0));
    let sent = |tokens| {
        let mut sent = place(Some(0), -2, tokens).expect("a send on w0");
        sent.sent(Side::Single);
        sent
    };

    let sent_1 = sent(1);
    let ending = send_ends.then(|| sent(6));
    let fill_1 = place(Some(1), -2, 16).expect("w1 at 1.9");
    let (v, wait_v) = engine.preemptible(|| place(Some(2), -100, 17));
    let (v, wait_v) = (v.expect("victim fills w2"), wait_v.expect("v listed"));
    engine.upkeep(Instant::now());

    let pick_2 = place(Some(0), -2, 2).expect("2-token booking on w0");
    if let Some(ending) = ending {
        // A live release tells the six-token send's end.
        drop(ending);
    } else {
        // A further booking is cancelled: its release tells no send's end.
        drop(place(Some(0), -2, 1).expect("a further booking on w0"));
    }

    let doc = engine.in_force();
    let room = doc.room("adm_a", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place(None, -2, 15).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h)) = place(None, -5, 12).map(|_| ()) else {
        panic!("head h must queue behind the blocker");
    };
    room.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(put_out(&wait_v).is_none(), "h parks with a turn out");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));

    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_v).is_none(),
        "a sweep that finds w0 as the last look left it must tell no release"
    );

    let mut fill_1b = place(Some(1), 0, 1).expect("a send that fills w1");
    fill_1b.sent(Side::Single);
    room.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_v).is_some(),
        "control: a turn's release must evict v"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((fill_1b, fill_1, pick_2, sent_1, v, wait_v));
}

#[test]
fn failed_request_room_refresh_at_a_send_end_leaves_its_release_to_the_restate() {
    use std::panic::panic_any;

    use crate::engine::framework::admission::on_worker_load;

    let spec = first_fit_put_out_spec(json!([{
        "limit": 100,
        "reopen_at_percent": 50,
        "metrics": [
            { "name": "sent.tokens" },
            { "name": "candidate.in_flight" },
            { "name": "request.max_output_tokens" }
        ]
    }]));
    let engine = in_flight::counting_hosted(&spec);
    let single = PublishedList::new(side("single-room-panic-end", WorkerType::Regular, 2));
    let place = |at, priority, tokens, output| {
        place_first_fit(engine, &single, at, (priority, tokens, output))
    };

    let (v, wait_v) = engine.preemptible(|| place(Some(0), -100, 70, 0));
    let (v, wait_v) = (v.expect("70-token victim on w0"), wait_v.expect("v listed"));
    let mut sent_20 = place(Some(0), -2, 20, 0).expect("20-token send on w0");
    sent_20.sent(Side::Single);
    let stay_1 = place(Some(1), -2, 95, 0).expect("95 tokens booked on w1");
    engine.upkeep(Instant::now());

    let doc = engine.in_force();
    let room = doc.room("adm_a", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place(None, -2, 5, 50).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h)) = place(None, -5, 10, 10).map(|_| ()) else {
        panic!("head h must queue behind the blocker");
    };
    room.unbook(FIRST);
    engine.wake_owed(&doc);
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(put_out(&wait_v).is_none(), "h parks with a turn out");

    let armed = Arc::new(AtomicBool::new(true));
    let armed_cb = Arc::clone(&armed);
    let w0_url = single.workers()[0].url().to_owned();
    let _hook = on_worker_load(move |worker| {
        if worker.url() == w0_url && armed_cb.load(Ordering::SeqCst) {
            panic_any("w0's load read panics inside the request-room refresh");
        }
    });

    // The 20-token send ends: the refresh's read panics, which closes w0 and tells no release.
    drop(sent_20);
    assert!(
        put_out(&wait_v).is_none(),
        "the failed refresh tells the waiters nothing"
    );

    armed.store(false, Ordering::SeqCst);
    engine.upkeep(Instant::now());
    assert!(
        put_out(&wait_v).is_some(),
        "no live release told the 20-token end: the restate that reads w0 at 71 must tell it"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((stay_1, v, wait_v));
}

#[test]
fn send_end_whose_stabilize_sets_another_mark_still_tells_its_release() {
    use smg_worker::test_support::without_runtime_state;

    use crate::tracking::Placed;

    let spec = first_fit_put_out_spec(json!([
        {
            "limit": 100,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.tokens" }]
        },
        { "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }
    ]));
    let engine = in_flight::counting_hosted(&spec);
    let raw = side("single-stabilize-sets-mark", WorkerType::Regular, 2);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let single = PublishedList::new(Arc::from([w0, Arc::clone(&raw[1])]));
    let place = |at, priority, tokens| place_first_fit(engine, &single, at, (priority, tokens, 0));

    let mut stay = place(Some(0), -2, 30).expect("30-token send on w0");
    stay.sent(Side::Single);
    let (v, wait_v) = engine.preemptible(|| place(Some(0), -100, 40));
    let (v, wait_v) = (v.expect("40-token victim on w0"), wait_v.expect("v listed"));
    let c1 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    let mut sent_30 = place(Some(0), -2, 30).expect("30-token send fills w0 to 100");
    sent_30.sent(Side::Single);
    engine.upkeep(Instant::now());

    let doc = engine.in_force();
    let room = doc.room("adm_a", "model-a", FIRST).expect("room");
    assert!(LoadLimits::book(&room, Part::default(), FIRST));
    let Err(Unplaced::Held(t_block)) = place(None, -2, 50).map(|_| ()) else {
        panic!("blocker must queue");
    };
    let Err(Unplaced::Held(h)) = place(None, -5, 10).map(|_| ()) else {
        panic!("head h must queue behind the blocker");
    };
    assert!(engine.tickets.give_up(t_block.id, &*doc, Instant::now()));
    assert!(
        put_out(&wait_v).is_none(),
        "evicting 40 of 100 leaves 60 > 50: h parks with a turn out"
    );

    // A guard that no observer sees takes w0 from 2 to 3 in flight; the 30-token send then ends.
    let c2 = Placed::from(Arc::clone(&single.workers()[0])).guard(None);
    drop(sent_30);
    engine.wake_owed(&doc);
    assert!(
        put_out(&wait_v).is_some(),
        "the pass that sets the in-flight mark must still tell the send's end: evicting v leaves 30"
    );

    room.unbook(FIRST);
    let _ = engine.tickets.give_up(h.id, &*doc, Instant::now());
    drop((c2, c1, stay, v, wait_v));
}
