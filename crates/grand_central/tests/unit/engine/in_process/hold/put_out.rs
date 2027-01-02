use std::{
    fmt,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, OnceLock,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

use super::*;
use crate::{
    engine::{
        framework::{
            admission::{edges::tests::logged, put_out::Carried, Part},
            Filter,
        },
        in_process::{
            task::tests::reports,
            tickets::{until_taken, Back, PutBack, Rooms},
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
            .map(|(under, ..)| under),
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

#[tokio::test]
async fn burst_of_arrivals_preempts_each_victim_as_handed_room_promotes_next_head() {
    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(3));
    let mut victims = [0, 1, 2].map(|at| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        let mut placed = placed.expect("room");
        placed.sent(Side::Single);
        (Some(placed), wait.expect("listed"))
    });
    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected held ticket, got {other:?}"),
    };
    let h1 = waits(engine.place(&ask()));
    let h2 = waits(engine.place(&ask()));
    let h3 = waits(engine.place(&ask()));

    assert!(
        put_out(&victims[2].1).is_some(),
        "first arrival puts out newest victim"
    );
    assert!(
        put_out(&victims[1].1).is_none(),
        "second arrival waits behind first"
    );
    assert!(
        put_out(&victims[0].1).is_none(),
        "third arrival waits behind second"
    );
    assert_eq!(counted_out(engine), Some(1));

    victims[2].0.take();
    assert_eq!(
        engine.turn(h1).await,
        Turn::Now,
        "first arrival receives victim 2's room"
    );
    assert!(
        put_out(&victims[1].1).is_some(),
        "promoted second arrival puts out next victim once victim 2's room is handed"
    );
    assert!(
        put_out(&victims[0].1).is_none(),
        "third arrival still waits behind second"
    );
    assert_eq!(counted_out(engine), Some(2));
    let mut p1 = engine
        .place(&request(
            -5,
            0,
            Some(h1),
            WorkerLists::Single(members.lent()),
        ))
        .expect("first turn places");
    p1.sent(Side::Single);

    victims[1].0.take();
    assert_eq!(
        engine.turn(h2).await,
        Turn::Now,
        "second arrival receives victim 1's room"
    );
    assert!(
        put_out(&victims[0].1).is_some(),
        "promoted third arrival puts out final victim once victim 1's room is handed"
    );
    assert_eq!(counted_out(engine), Some(3));
    let mut p2 = engine
        .place(&request(
            -5,
            0,
            Some(h2),
            WorkerLists::Single(members.lent()),
        ))
        .expect("second turn places");
    p2.sent(Side::Single);

    victims[0].0.take();
    assert_eq!(
        engine.turn(h3).await,
        Turn::Now,
        "third arrival receives victim 0's room"
    );
    let p3 = engine
        .place(&request(
            -5,
            0,
            Some(h3),
            WorkerLists::Single(members.lent()),
        ))
        .expect("third turn places");
    drop((p1, p2, p3, victims));
}

#[tokio::test]
async fn owed_victim_room_handed_on_sweep_promotes_next_head_to_preempt() {
    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("first arrival must wait");
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask()) else {
        panic!("second arrival must wait");
    };
    assert!(put_out(&w1).is_some(), "first arrival puts out victim 1");
    assert!(put_out(&w0).is_none(), "second arrival waits behind first");

    members.workers()[1].set_status(WorkerStatus::NotReady);
    drop((v1, w1));
    assert!(
        room_is_owed(engine),
        "unready worker leaves victim 1's room owed"
    );
    assert!(
        put_out(&w0).is_none(),
        "second arrival cannot look before owed room is handed"
    );

    members.workers()[1].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());
    assert!(
        !room_is_owed(engine),
        "sweep hands the owed victim room to h1"
    );
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_some(),
        "handing the owed room in wake_all must promote h2 to put out victim 0"
    );
    assert_eq!(counted_out(engine), Some(2));
    drop((v0, w0));
    assert_eq!(engine.turn(h2).await, Turn::Now);
}

#[tokio::test]
async fn a_waiter_promoted_past_its_starvation_threshold_puts_out_the_next_victim() {
    let queues = json!([
        {
            "priority": -1, "size": 8, "timeout_ms": 5000, "can_preempt": true,
            "starvation_threshold_ms": 1,
        },
        { "priority": -11, "size": 8, "timeout_ms": 5000, "preemptible": "before_first_byte" },
    ]);
    let document = holding(stock("round_robin"), 1, one_per_worker(), 8);
    let engine = hosted(&queued(document, queues));
    let members = PublishedList::new(pool(2));
    let [(mut v0, w0), (mut v1, w1)] = two_listed(engine, &members);
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("h1 must wait");
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask()) else {
        panic!("h2 must wait");
    };
    assert!(put_out(&w1).is_some(), "h1 puts out victim 1");
    assert!(put_out(&w0).is_none(), "h2 waits behind h1");

    thread::sleep(Duration::from_millis(5));
    drop((v1, w1));
    assert_eq!(engine.turn(h1).await, Turn::Now, "h1 takes victim 1's room");
    assert!(
        put_out(&w0).is_some(),
        "h2 stands first past its threshold and puts out victim 0"
    );
    assert_eq!(counted_out(engine), Some(2));
    drop((v0, w0));
    assert_eq!(engine.turn(h2).await, Turn::Now, "h2 takes victim 0's room");
}

/// Both queues pass under half of each ceiling, and a starved ticket under the whole of it.
fn halved_queues() -> Value {
    json!([
        {
            "priority": -1, "size": 8, "timeout_ms": 5000, "can_preempt": true,
            "starvation_threshold_ms": 1000, "limit_percent": 50,
        },
        {
            "priority": -11, "size": 8, "timeout_ms": 5000, "limit_percent": 50,
            "preemptible": "before_first_byte",
        },
    ])
}

#[tokio::test(start_paused = true)]
async fn a_starved_head_that_the_other_worker_can_take_puts_nobody_out() {
    let limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, limits, 8);
    let engine = hosted(&queued(document, halved_queues()));
    let members = PublishedList::new(pool(2));
    let [(mut v0, w0), (mut v1, w1)] = two_listed(engine, &members);
    v0.sent(Side::Single);
    v1.sent(Side::Single);
    let [first, second] = [(); 2].map(|()| {
        let ask = request(-5, 0, None, WorkerLists::Single(members.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&ask) else {
            panic!("each worker stands at half its ceiling");
        };
        ticket
    });
    assert!(
        put_out(&w1).is_some(),
        "not starved, the first puts one out"
    );

    tokio::time::advance(Duration::from_secs(2)).await;
    drop((v1, w1));
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert!(put_out(&w0).is_none(), "worker 0 has room for the second");
    engine.sweep(Instant::now() + Duration::from_secs(2));
    assert_eq!(engine.turn(second).await, Turn::Now);
    assert_eq!(counted_out(engine), Some(1));
    drop((v0, w0));
}

/// One more request runs on the worker by the time the second ticket looks: at half its ceiling, the
/// worker is full for the queue and not for a starved ticket.
#[tokio::test(start_paused = true)]
async fn a_starved_head_that_its_only_worker_can_take_puts_nobody_out() {
    struct LoadAtWake(Arc<dyn Worker>, Mutex<Option<WorkerLoadGuard>>);
    impl Wake for LoadAtWake {
        fn wake(self: Arc<Self>) {
            *self.1.lock() = Some(WorkerLoadGuard::with_key(Arc::clone(&self.0), None));
        }
    }

    let metrics = json!([{ "name": "candidate.in_flight" }]);
    let limits = json!({ "single": [{ "limit": 4, "metrics": metrics }] });
    let document = holding(stock("round_robin"), 1, limits, 8);
    let engine = in_flight::counting_hosted(&queued(document, halved_queues()));
    let members = PublishedList::new(pool(1));
    let [(v0, w0), (v1, w1)] = [0, 0].map(|at| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, &members, at, -100, None));
        (placed.expect("room"), wait.expect("listed"))
    });
    let [first, _second] = [(); 2].map(|()| {
        let ask = request(-5, 0, None, WorkerLists::Single(members.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&ask) else {
            panic!("the worker stands at half its ceiling");
        };
        ticket
    });
    assert!(put_out(&w1).is_some(), "not starved, the first looks");
    let mut turn = pin!(engine.turn(first));
    let load = Arc::new(LoadAtWake(
        Arc::clone(&members.workers()[0]),
        Mutex::new(None),
    ));
    let waker = Waker::from(Arc::clone(&load));
    let polled = turn.as_mut().poll(&mut Context::from_waker(&waker));
    assert!(polled.is_pending());

    tokio::time::advance(Duration::from_secs(2)).await;
    drop((v1, w1));
    assert_eq!(members.workers()[0].load(), 1, "one more ahead of the look");
    assert!(put_out(&w0).is_none(), "two of four run");
    assert_eq!(counted_out(engine), Some(1));
    drop((v0, w0, load));
}

/// A starved turn is not sized, but its pick still reads the limit's `request.` terms.
#[tokio::test]
async fn a_starved_head_looks_unsized_unless_a_limit_reads_the_request() {
    let queues = json!([
        {
            "priority": -1, "size": 8, "timeout_ms": 5000, "order": "first-fit",
            "can_preempt": true, "starvation_threshold_ms": 1,
        },
        { "priority": -11, "size": 8, "timeout_ms": 5000, "preemptible": "before_first_byte" },
    ]);
    let sent = json!({ "limit": 100, "metrics": [{ "name": "sent.tokens" }] });
    let asks = json!({
        "limit": 140, "metrics": [{ "name": "sent.tokens" }, { "name": "request.prompt_tokens" }],
    });
    for (limits, puts_out) in [(json!([sent]), true), (json!([sent, asks]), false)] {
        let limits = json!({ "single": limits });
        let document = holding(stock("round_robin"), 1, limits, 8);
        let engine = hosted(&queued(document, queues.clone()));
        let members = PublishedList::new(pool(2));
        let ids = [7_u32; 100];
        let place = |at: usize, priority: i32, tokens: usize| {
            let worker = &members.workers()[at];
            let rule = |candidate: &dyn Worker| candidate.url() == worker.url();
            let prompt = Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            };
            let lists = WorkerLists::Single(members.lent());
            let ask = PlaceRequest {
                prompt,
                admits: Some(&rule),
                ..request(priority, 0, None, lists)
            };
            engine.place(&ask).map(Placement::kept)
        };
        let mut stays = place(0, -5, 60).expect("room");
        let [(mut v0, w0), (mut v1, w1)] = [(0, 40), (1, 80)].map(|(at, tokens)| {
            let (placed, wait) = engine.preemptible(|| place(at, -100, tokens));
            (placed.expect("room"), wait.expect("listed"))
        });
        for placed in [&mut stays, &mut v0, &mut v1] {
            placed.sent(Side::Single);
        }
        let mut next = place(1, -5, 20).expect("room for 20 more");
        next.sent(Side::Single);
        let [first, second] = [80, 90].map(|tokens| {
            let Err(Unplaced::Held(ticket)) = place(1, -5, tokens) else {
                panic!("{tokens} tokens must wait");
            };
            ticket
        });
        assert!(put_out(&w1).is_some(), "worker 1 takes 80 behind it");

        thread::sleep(Duration::from_millis(5));
        drop((v1, w1));
        assert_eq!(engine.turn(first).await, Turn::Now);
        assert_eq!(put_out(&w0).is_some(), puts_out, "60 of 100 stay beside 90");
        drop((v0, w0));
        if puts_out {
            assert_eq!(engine.turn(second).await, Turn::Now);
        }
        drop((stays, next));
    }
}

#[tokio::test]
async fn unobservable_refresh_hand_owed_promotes_next_head_to_preempt() {
    use crate::engine::{
        framework::admission::{LoadLimits, TicketEnd},
        in_process::document::AtEntry,
    };

    struct AlwaysRefresh(AtEntry);

    impl Rooms for AlwaysRefresh {
        type Room<'a>
            = Arc<LoadLimits>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>> {
            (*self.0).room(admission, model, pools)
        }
        fn needs_unobservable_refresh(&self, _: &Self::Room<'_>) -> bool {
            true
        }
        fn refresh_unobservable(&self, room: &Self::Room<'_>) {
            (*self.0).refresh_unobservable(room);
        }
        fn refresh_unobservable_limits(&self, room: &LoadLimits) {
            (*self.0).refresh_unobservable_limits(room);
        }
        fn number(&self) -> u64 {
            (*self.0).number()
        }
        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            (*self.0).unheld(admission, band, end, waited);
        }
    }

    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("first arrival must wait");
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask()) else {
        panic!("second arrival must wait");
    };
    assert!(put_out(&w1).is_some());

    members.workers()[1].set_status(WorkerStatus::NotReady);
    drop((v1, w1));
    assert!(room_is_owed(engine));

    members.workers()[1].set_status(WorkerStatus::Ready);
    let now = Instant::now();
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let _ = admitted.swept(&engine.clock, now);
    engine.tickets.reported(&AlwaysRefresh(doc), now);

    assert!(!room_is_owed(engine));
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_some(),
        "post-refresh hand_owed_of in wake_all must promote h2 to put out victim 0"
    );
    assert_eq!(counted_out(engine), Some(2));
    drop((v0, w0));
    assert_eq!(engine.turn(h2).await, Turn::Now);
}

#[tokio::test]
async fn filed_back_handing_owed_room_promotes_next_head_to_preempt() {
    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("first arrival must wait");
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask()) else {
        panic!("second arrival must wait");
    };
    assert!(put_out(&w1).is_some());

    members.workers()[1].set_status(WorkerStatus::NotReady);
    drop((v1, w1));
    assert!(room_is_owed(engine));

    members.workers()[1].set_status(WorkerStatus::Ready);
    let now = Instant::now();
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let _ = admitted.swept(&engine.clock, now);
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("load limits");
    let back = PutBack {
        room: &room,
        lent: Some(&room),
        model: MODEL,
        band: -100,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    let Back::Filed { id, .. } = engine.tickets.put_back(&back, &*doc, now) else {
        panic!("put_back must file");
    };

    assert!(!room_is_owed(engine));
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_some(),
        "filed_back handing an owed room must promote h2 to put out victim 0"
    );
    assert_eq!(counted_out(engine), Some(2));
    drop((v0, w0));
    assert_eq!(engine.turn(h2).await, Turn::Now);
    assert!(engine.tickets.give_up(id, &*doc, now));
}

#[tokio::test]
async fn higher_band_taking_handed_room_arms_unseen_lower_head_but_not_already_claimed() {
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        queues.clone(),
    ));
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let Err(Unplaced::Held(hi)) =
        engine.place(&request(-1, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("hi must wait");
    };
    let Err(Unplaced::Held(lo)) =
        engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("lo must wait");
    };
    assert!(put_out(&w1).is_some(), "higher band puts out victim 1");
    assert!(
        put_out(&w0).is_none(),
        "unseen lower band waits behind higher band"
    );

    drop((v1, w1));
    assert_eq!(engine.turn(hi).await, Turn::Now);
    assert!(
        put_out(&w0).is_some(),
        "unseen lower band promoted by handed room must put out victim 0"
    );
    drop((v0, w0));
    assert_eq!(engine.turn(lo).await, Turn::Now);

    // Already-claimed lower band jumped by a higher band must not look a second time.
    let engine2 = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        queues,
    ));
    let members2 = PublishedList::new(pool(3));
    let mut vs = [0, 1, 2].map(|at| {
        let (p, w) = engine2.preemptible(|| single_on(engine2, &members2, at, -100, None));
        let mut p = p.expect("room");
        p.sent(Side::Single);
        (Some(p), w.expect("listed"))
    });
    let Err(Unplaced::Held(lo2)) =
        engine2.place(&request(-5, 0, None, WorkerLists::Single(members2.lent())))
    else {
        panic!("lo2 must wait");
    };
    assert!(
        put_out(&vs[2].1).is_some(),
        "lo2 spends its one look on victim 2"
    );
    let Err(Unplaced::Held(hi2)) =
        engine2.place(&request(-1, 0, None, WorkerLists::Single(members2.lent())))
    else {
        panic!("hi2 must wait");
    };
    assert!(
        put_out(&vs[1].1).is_some(),
        "hi2 jumps ahead and puts out victim 1"
    );
    assert!(put_out(&vs[0].1).is_none());

    vs[2].0.take();
    assert_eq!(
        engine2.turn(hi2).await,
        Turn::Now,
        "hi2 takes victim 2's handed room"
    );
    assert!(
        put_out(&vs[0].1).is_none(),
        "restored lo2 already spent its one look and must not evict victim 0"
    );
    assert_eq!(counted_out(engine2), Some(2));
    vs[1].0.take();
    assert_eq!(
        engine2.turn(lo2).await,
        Turn::Now,
        "lo2 receives victim 1's room"
    );
    drop(vs);
}

#[tokio::test]
async fn head_taking_unrelated_room_leaves_promoted_waiter_unarmed_for_pending_victim() {
    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(3));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let mut other = single_on(engine, &members, 2, -5, None).expect("room on w2");
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);
    other.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("h1 must wait");
    };
    let Err(Unplaced::Held(h2)) = engine.place(&ask()) else {
        panic!("h2 must wait");
    };
    assert!(put_out(&w1).is_some(), "h1 puts out victim 1");
    assert!(put_out(&w0).is_none());

    drop(other);
    assert_eq!(engine.turn(h1).await, Turn::Now, "h1 takes unrelated w2");
    assert!(
        put_out(&w0).is_none(),
        "promoted h2 must not put out a second victim while victim 1's room is still on its way"
    );
    assert_eq!(counted_out(engine), Some(1));

    drop((v1, w1));
    assert_eq!(
        engine.turn(h2).await,
        Turn::Now,
        "h2 inherits victim 1's handed room"
    );
    assert!(put_out(&w0).is_none(), "victim 0 kept running");
    drop((v0, w0));
}

#[tokio::test]
async fn canceling_or_expiring_head_leaves_promoted_waiter_unarmed_for_pending_victim() {
    use crate::engine::in_process::tickets::Waited;

    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 100, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 10_000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 10_000, "preemptible": "before_first_byte" },
    ]);
    for timeout in [false, true] {
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, one_per_worker(), 8),
            queues.clone(),
        ));
        let members = PublishedList::new(pool(2));
        let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
        let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
        let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
        let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
        v0.sent(Side::Single);
        v1.sent(Side::Single);

        let Err(Unplaced::Held(h1)) =
            engine.place(&request(-1, 0, None, WorkerLists::Single(members.lent())))
        else {
            panic!("h1 must wait");
        };
        let Err(Unplaced::Held(h2)) =
            engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
        else {
            panic!("h2 must wait");
        };
        assert!(put_out(&w1).is_some(), "h1 puts out victim 1");
        assert!(put_out(&w0).is_none());

        let doc = engine.in_force();
        if timeout {
            let at = Instant::now() + Duration::from_millis(200);
            assert!(matches!(
                engine.tickets.waited(h1.id, &*doc, at),
                Waited::Hint(_)
            ));
            assert_eq!(ended_by(engine, "waited"), 1, "head must end by timeout");
        } else {
            assert!(engine.tickets.give_up(h1.id, &*doc, Instant::now()));
        }
        assert!(
            put_out(&w0).is_none(),
            "timeout={timeout}: promoted h2 must not put out a second victim while victim 1 is ending"
        );
        assert_eq!(counted_out(engine), Some(1));

        drop((v1, w1));
        assert_eq!(
            engine.turn(h2).await,
            Turn::Now,
            "h2 inherits victim 1's handed room"
        );
        assert!(put_out(&w0).is_none());
        drop((v0, w0));
    }
}

#[tokio::test]
async fn ineligible_promoted_tickets_are_never_armed_by_handed_room() {
    use crate::engine::in_process::tickets::{Admitted, Asked as TicketAsked};

    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 1000 },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);

    // (a) Band without can_preempt behind a preempting head.
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        queues,
    ));
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let Err(Unplaced::Held(h1)) =
        engine.place(&request(-1, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("h1 must wait");
    };
    let Err(Unplaced::Held(_no_right)) =
        engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("no_right must wait");
    };
    assert!(put_out(&w1).is_some());
    drop((v1, w1));
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_none(),
        "band without can_preempt must never preempt"
    );
    drop((v0, w0));

    // (b) Put-back ticket in a lower can_preempt band promoted behind h1 by handed room.
    let two_preempt = json!([
        { "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let engine_b = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        two_preempt.clone(),
    ));
    let members_b = PublishedList::new(pool(2));
    let (v0, w0) = engine_b.preemptible(|| single_on(engine_b, &members_b, 0, -100, None));
    let (v1, w1) = engine_b.preemptible(|| single_on(engine_b, &members_b, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let Err(Unplaced::Held(h1)) =
        engine_b.place(&request(-1, 0, None, WorkerLists::Single(members_b.lent())))
    else {
        panic!("h1 must wait");
    };
    let doc_b = engine_b.in_force();
    let room_b = Rooms::room(&*doc_b, "batch", MODEL, FIRST).expect("load limits");
    let back = PutBack {
        room: &room_b,
        lent: Some(&room_b),
        model: MODEL,
        band: -5,
        part: Part::default(),
        pools: FIRST,
        carried: Carried::default(),
    };
    assert!(matches!(
        engine_b.tickets.put_back(&back, &*doc_b, Instant::now()),
        Back::Filed { .. }
    ));
    assert!(put_out(&w1).is_some());
    drop((v1, w1));
    assert_eq!(engine_b.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_none(),
        "put-back ticket must never preempt when promoted"
    );
    drop((v0, w0));

    // (c) Retained stated ticket (asked.ticket.is_some()) promoted behind h1 by handed room.
    let engine_c = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        two_preempt,
    ));
    let members_c = PublishedList::new(pool(2));
    let (v0, w0) = engine_c.preemptible(|| single_on(engine_c, &members_c, 0, -100, None));
    let (v1, w1) = engine_c.preemptible(|| single_on(engine_c, &members_c, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let doc_c = engine_c.in_force();
    let room_c = Rooms::room(&*doc_c, "batch", MODEL, FIRST).expect("load limits");
    let old_term = 1_u64 << LeaseId::MINTED_UNDER;
    let new_term = 2_u64 << LeaseId::MINTED_UNDER;
    let now_c = Instant::now();
    assert!(engine_c.tickets.lead_taken(&*doc_c, new_term, now_c));
    let h1_ask = TicketAsked {
        admission: "batch",
        model: MODEL,
        band: -1,
        part: Part::default(),
        pools: FIRST,
        seed: 1,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: new_term,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    };
    let Admitted::Held { id: h1_id, .. } =
        engine_c.tickets.admit(&h1_ask, &*room_c, &*doc_c, now_c)
    else {
        panic!("h1 must wait");
    };
    let retained_ask = TicketAsked {
        band: -5,
        seed: 2,
        ticket: Some(old_term | 99),
        ..h1_ask
    };
    assert!(matches!(
        engine_c
            .tickets
            .admit(&retained_ask, &*room_c, &*doc_c, now_c),
        Admitted::Held { id, .. } if id == (old_term | 99)
    ));
    assert!(put_out(&w1).is_some(), "h1 puts out victim 1");
    drop((v1, w1));
    assert!(
        engine_c.tickets.turned_for(h1_id, MODEL, FIRST),
        "h1 takes victim 1's handed room"
    );
    assert!(
        put_out(&w0).is_none(),
        "re-asked stated ticket must never preempt when promoted by handed room"
    );
    drop((v0, w0));
}

#[tokio::test]
async fn expired_promoted_head_is_not_collected_or_evicted_on_handed_turn() {
    let engine = engine_of_two(8);
    let members = PublishedList::new(pool(2));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("h1 must wait");
    };
    let Err(Unplaced::Held(_h2)) = engine.place(&ask()) else {
        panic!("h2 must wait");
    };
    assert!(put_out(&w1).is_some());

    // Mark w1 NotReady so dropping v1 owes the room without running handed yet.
    members.workers()[1].set_status(WorkerStatus::NotReady);
    drop((v1, w1));
    assert!(room_is_owed(engine));

    members.workers()[1].set_status(WorkerStatus::Ready);
    let past_deadline = Instant::now() + Duration::from_secs(5);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let _ = admitted.swept(&engine.clock, past_deadline);
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("load limits");
    let (taken, deferred, wakes) =
        engine
            .tickets
            .handed(&room, (MODEL, FIRST), &*doc, past_deadline);
    drop(wakes);
    assert!(taken, "h1 takes the handed room");
    assert!(
        deferred.is_none(),
        "expired promoted head must not be collected by deferred_from_order"
    );
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_none(),
        "expired promoted head must not evict victim 0"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((v0, w0));
}

#[tokio::test]
async fn shared_worker_promoted_head_looks_once_while_the_turn_is_open() {
    let limit_two = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limit_two, 8)));
    let members = PublishedList::new(pool(1));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (mut v0, mut v1) = (v0.expect("room"), v1.expect("room"));
    let (w0, w1) = (w0.expect("listed"), w1.expect("listed"));
    v0.sent(Side::Single);
    v1.sent(Side::Single);

    let ask = || request(-5, 0, None, WorkerLists::Single(members.lent()));
    let Err(Unplaced::Held(h1)) = engine.place(&ask()) else {
        panic!("h1 must wait");
    };
    let Err(Unplaced::Held(_h2)) = engine.place(&ask()) else {
        panic!("h2 must wait");
    };
    assert!(put_out(&w1).is_some(), "h1 puts out victim 1");
    assert!(put_out(&w0).is_none());

    drop((v1, w1));
    assert_eq!(engine.turn(h1).await, Turn::Now);
    let mut p1 = engine
        .place(&request(
            -5,
            0,
            Some(h1),
            WorkerLists::Single(members.lent()),
        ))
        .expect("h1 places on shared worker");
    p1.sent(Side::Single);
    assert!(
        put_out(&w0).is_none(),
        "a promoted head that met an open turn on a shared worker does not look again"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((p1, v0, w0));
}

#[tokio::test]
async fn owed_handoff_arms_only_head_it_promoted_not_waiter_exposed_by_ordinary_wake() {
    use crate::engine::{
        framework::admission::{LoadLimits, TicketEnd},
        in_process::document::AtEntry,
    };

    struct AlwaysRefresh(AtEntry);

    impl Rooms for AlwaysRefresh {
        type Room<'a>
            = Arc<LoadLimits>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>> {
            (*self.0).room(admission, model, pools)
        }
        fn needs_unobservable_refresh(&self, _: &Self::Room<'_>) -> bool {
            true
        }
        fn refresh_unobservable(&self, room: &Self::Room<'_>) {
            (*self.0).refresh_unobservable(room);
        }
        fn refresh_unobservable_limits(&self, room: &LoadLimits) {
            (*self.0).refresh_unobservable_limits(room);
        }
        fn number(&self) -> u64 {
            (*self.0).number()
        }
        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            (*self.0).unheld(admission, band, end, waited);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Mode {
        WakeAll,
        WakeAllRefresh,
        FiledBack,
    }

    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 10_000, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 10_000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 10_000, "preemptible": "before_first_byte" },
    ]);

    for mode in [Mode::WakeAll, Mode::WakeAllRefresh, Mode::FiledBack] {
        let engine = hosted(&queued(
            holding(stock("round_robin"), 1, one_per_worker(), 8),
            queues.clone(),
        ));
        let members = PublishedList::new(pool(4));
        // Place v0 first, v_h1 second, v_h2 last so h2 (-5) puts out v_h2 and h1 (-1) puts out v_h1.
        let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
        let (v_h1, w_h1) = engine.preemptible(|| single_on(engine, &members, 2, -100, None));
        let (v_h2, w_h2) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
        let mut other = single_on(engine, &members, 3, -5, None).expect("room on w3");
        let (mut v0, mut v_h1, mut v_h2) =
            (v0.expect("room"), v_h1.expect("room"), v_h2.expect("room"));
        let (w0, w_h1, w_h2) = (
            w0.expect("listed"),
            w_h1.expect("listed"),
            w_h2.expect("listed"),
        );
        v0.sent(Side::Single);
        v_h1.sent(Side::Single);
        v_h2.sent(Side::Single);
        other.sent(Side::Single);

        // h2 arrives first and puts out v_h2; h1 jumps ahead and puts out v_h1; h3 waits behind h2.
        let Err(Unplaced::Held(h2)) =
            engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
        else {
            panic!("h2 must wait");
        };
        assert!(put_out(&w_h2).is_some(), "h2 puts out v_h2");
        let Err(Unplaced::Held(h1)) =
            engine.place(&request(-1, 0, None, WorkerLists::Single(members.lent())))
        else {
            panic!("h1 must wait");
        };
        assert!(put_out(&w_h1).is_some(), "h1 puts out v_h1");
        let Err(Unplaced::Held(h3)) =
            engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
        else {
            panic!("h3 must wait");
        };
        assert!(put_out(&w0).is_none());
        assert_eq!(counted_out(engine), Some(2));

        // Publish NOT_READY on w2 and w3 before dropping v_h1 and other while v_h2 stays ending.
        members.workers()[2].set_status(WorkerStatus::NotReady);
        members.workers()[3].set_status(WorkerStatus::NotReady);
        let setup_now = Instant::now();
        {
            let doc = engine.in_force();
            let admitted = doc.spec.engine().admitted().expect("admitted");
            let _ = admitted.swept(&engine.clock, setup_now);
        }
        drop((v_h1, w_h1));
        drop(other);
        assert!(room_is_owed(engine));

        members.workers()[2].set_status(WorkerStatus::Ready);
        members.workers()[3].set_status(WorkerStatus::Ready);
        let now = Instant::now();
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let _ = admitted.swept(&engine.clock, now);
        match mode {
            Mode::WakeAll => engine.tickets.reported(&*doc, now),
            Mode::WakeAllRefresh => engine.tickets.reported(&AlwaysRefresh(doc), now),
            Mode::FiledBack => {
                let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("load limits");
                let back = PutBack {
                    room: &room,
                    lent: Some(&room),
                    model: MODEL,
                    band: -100,
                    part: Part::default(),
                    pools: FIRST,
                    carried: Carried::default(),
                };
                assert!(matches!(
                    engine.tickets.put_back(&back, &*doc, now),
                    Back::Filed { .. }
                ));
            }
        }

        assert_eq!(
            engine.turn(h1).await,
            Turn::Now,
            "{mode:?}: h1 takes owed room"
        );
        assert_eq!(
            engine.turn(h2).await,
            Turn::Now,
            "{mode:?}: h2 takes unrelated w3"
        );
        assert_eq!(
            counted_out(engine),
            Some(2),
            "{mode:?}: h3 must not put out a redundant victim while h2's victim v_h2 is still ending"
        );
        assert!(
            put_out(&w0).is_none(),
            "{mode:?}: v0 must survive because v_h2's room is still on its way to h3"
        );

        // Only a poll before the drop shows a wait: a missing waiter also reads `Turn::Now`.
        let (woke, waker) = in_flight::recording_waker();
        let mut cx = Context::from_waker(&waker);
        let mut h3_turn = pin!(engine.turn(h3));
        assert!(
            h3_turn.as_mut().poll(&mut cx).is_pending(),
            "{mode:?}: h3 must still wait before v_h2 drops"
        );
        assert!(!woke.0.load(Ordering::SeqCst));

        drop((v_h2, w_h2));
        assert!(
            woke.0.load(Ordering::SeqCst),
            "{mode:?}: v_h2 ending must notify h3's parked turn future"
        );
        assert_eq!(
            h3_turn.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Now),
            "{mode:?}: h3 inherits h2's pending victim room"
        );
        assert!(put_out(&w0).is_none(), "{mode:?}: v0 still runs");
        assert_eq!(counted_out(engine), Some(2));
        drop((v0, w0));
    }
}

#[tokio::test]
async fn requeued_stale_turn_is_never_armed_when_promoted_by_handed_room() {
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 10_000, "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 10_000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 10_000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, one_per_worker(), 8),
        queues,
    ));
    let members = PublishedList::new(pool(3));
    let (v0, w0) = engine.preemptible(|| single_on(engine, &members, 0, -100, None));
    let (v1, w1) = engine.preemptible(|| single_on(engine, &members, 1, -100, None));
    let (v2, w2) = engine.preemptible(|| single_on(engine, &members, 2, -100, None));
    let (mut v0, mut v1, mut v2) = (v0.expect("room"), v1.expect("room"), v2.expect("room"));
    let (w0, w1, w2) = (
        w0.expect("listed"),
        w1.expect("listed"),
        w2.expect("listed"),
    );
    v0.sent(Side::Single);
    v1.sent(Side::Single);
    v2.sent(Side::Single);

    // t1 puts out v2 and wins a turn on w2; w2 then goes NotReady so returning t1 requeues.
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-5, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("t1 must wait");
    };
    assert!(put_out(&w2).is_some(), "t1 puts out v2");
    drop((v2, w2));
    assert_eq!(engine.turn(t1).await, Turn::Now);

    members.workers()[2].set_status(WorkerStatus::NotReady);
    {
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let _ = admitted.swept(&engine.clock, Instant::now());
    }
    let Err(Unplaced::Held(requeued)) = engine.place(&request(
        -5,
        0,
        Some(t1),
        WorkerLists::Single(members.lent()),
    )) else {
        panic!("stale turn t1 must requeue via waits_again");
    };
    assert_eq!(requeued.id, t1.id);

    // Higher-band h1 arrives ahead of requeued t1 and evicts v1.
    let Err(Unplaced::Held(h1)) =
        engine.place(&request(-1, 0, None, WorkerLists::Single(members.lent())))
    else {
        panic!("h1 must wait");
    };
    assert!(put_out(&w1).is_some(), "h1 puts out v1");
    drop((v1, w1));
    assert_eq!(engine.turn(h1).await, Turn::Now);
    assert!(
        put_out(&w0).is_none(),
        "requeued stale turn promoted by handed room must never be armed to evict v0"
    );
    drop((v0, w0));
}

#[tokio::test]
async fn handed_room_taking_behind_head_does_not_arm_unchanged_head() {
    let load_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 10_000, "order": "first-fit", "can_preempt": true },
        { "priority": -5, "size": 8, "timeout_ms": 10_000, "order": "first-fit", "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 10_000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 8),
        queues,
    ));
    let members = PublishedList::new(pool(3));
    let ids = [7_u32; 100];
    let place = |at: Option<usize>, priority: i32, tokens: usize, preemptible: bool| {
        let prompt = Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let run = || match at {
            Some(i) => {
                let worker = &members.workers()[i];
                let rule = |c: &dyn Worker| c.url() == worker.url();
                let req = PlaceRequest {
                    prompt,
                    admits: Some(&rule),
                    ..request(priority, 0, None, lists)
                };
                engine.place(&req).map(Placement::kept)
            }
            None => {
                let req = PlaceRequest {
                    prompt,
                    ..request(priority, 0, None, lists)
                };
                engine.place(&req).map(Placement::kept)
            }
        };
        if preemptible {
            engine.preemptible(run)
        } else {
            (run(), None)
        }
    };

    // w2: bystander (100 tok); w1: v_pending (100 tok for h_big); w0: stays0(60) + v0(40).
    let (v_bystander, w_bystander) = place(Some(2), -100, 100, true);
    let (mut v_bystander, w_bystander) = (v_bystander.expect("room"), w_bystander.expect("listed"));
    v_bystander.sent(Side::Single);
    let (v_pending, w_pending) = place(Some(1), -100, 100, true);
    let (mut v_pending, w_pending) = (v_pending.expect("room"), w_pending.expect("listed"));
    v_pending.sent(Side::Single);
    let (stays0, _) = place(Some(0), -100, 60, false);
    let mut stays0 = stays0.expect("room");
    stays0.sent(Side::Single);
    let (v0, w0) = place(Some(0), -100, 40, true);
    let (mut v0, w0) = (v0.expect("room"), w0.expect("listed"));
    v0.sent(Side::Single);

    // h0 (60 tok) evicts v_pending (100 tok on w1) and cancels so h_big (60 tok, Idle) stands first
    // with v_pending's room already on its way to it.
    let Err(Unplaced::Held(h0)) = place(None, -5, 60, false).0 else {
        panic!("h0 must wait");
    };
    let Err(Unplaced::Held(h_big)) = place(None, -5, 60, false).0 else {
        panic!("h_big must wait");
    };
    let Err(Unplaced::Held(h_small)) = place(None, -5, 30, false).0 else {
        panic!("h_small must wait");
    };
    assert!(put_out(&w_pending).is_some(), "h0 puts out v_pending");
    let doc = engine.in_force();
    assert!(engine.tickets.give_up(h0.id, &*doc, Instant::now()));

    // Higher-band h_hi (30 tok) evicts v0 (40 tok on w0) and cancels, leaving [h_big, h_small].
    let Err(Unplaced::Held(h_hi)) = place(None, -1, 30, false).0 else {
        panic!("h_hi must wait");
    };
    assert!(put_out(&w0).is_some(), "h_hi puts out v0");
    assert!(put_out(&w_bystander).is_none());
    assert_eq!(counted_out(engine), Some(2));
    assert!(engine.tickets.give_up(h_hi.id, &*doc, Instant::now()));

    // v0 ends freeing 40 tok on w0: first-fit skips h_big (60) and gives w0 to h_small (30),
    // leaving h_big unchanged at head while v_pending is still ending.
    drop((v0, w0));
    assert_eq!(engine.turn(h_small).await, Turn::Now);
    assert_eq!(
        counted_out(engine),
        Some(2),
        "unchanged head h_big must not put out a redundant victim while v_pending is still ending"
    );
    assert!(
        put_out(&w_bystander).is_none(),
        "v_bystander must survive while v_pending's room is on its way to h_big"
    );

    // Only a poll before the drop shows a wait: a missing waiter also reads `Turn::Now`.
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut h_big_turn = pin!(engine.turn(h_big));
    assert!(
        h_big_turn.as_mut().poll(&mut cx).is_pending(),
        "h_big must still wait before v_pending drops"
    );
    assert!(!woke.0.load(Ordering::SeqCst));

    drop((v_pending, w_pending));
    assert!(
        woke.0.load(Ordering::SeqCst),
        "v_pending ending must notify h_big's parked turn future"
    );
    assert_eq!(
        h_big_turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "h_big inherits v_pending's 100-token room"
    );
    assert!(put_out(&w_bystander).is_none());
    assert_eq!(counted_out(engine), Some(2));
    drop((stays0, v_bystander, w_bystander));
}

#[test]
fn replaced_worker_preemption_follows_dispatched_victim() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    // Subcase A: in-place replacement A -> B, victim dispatched after replacement.
    let engine = engine_of_two(4);
    let members_a = PublishedList::new(pool(1));
    let members_b = PublishedList::new(pool(1));
    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker A admits low-priority victim");
    let wait = wait.expect("low-priority victim is listed");

    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_b, -100)).is_err());
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());
    assert!(put_out(&wait).is_none());

    victim.sent(Side::Single);
    let arrival = engine.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "high-priority arrival must queue against full replacement worker B"
    );
    assert!(
        put_out(&wait).is_some(),
        "preemption must evict dispatched victim after replacement"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((victim, wait, members_b, members_a));

    // Subcase B: removal of A + later re-add of B, fallback dispatch counts on B and relinks.
    let engine_readd = engine_of_two(4);
    let (mut victim_r, wait_r) = {
        let readd_a = PublishedList::new(pool(1));
        let (v, w) = engine_readd.preemptible(|| {
            engine_readd
                .place(&ask(&readd_a, -100))
                .map(Placement::kept)
        });
        (v.expect("worker A admits victim"), w.expect("listed"))
    };
    engine_readd.upkeep(Instant::now());
    let readd_b = PublishedList::new(pool(1));
    readd_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine_readd.place(&ask(&readd_b, -100)).is_err());
    readd_b.workers()[0].set_status(WorkerStatus::Ready);
    engine_readd.sweep(Instant::now());

    victim_r.sent(Side::Single);
    let arrival_r = engine_readd.place(&ask(&readd_b, -5));
    assert!(
        matches!(arrival_r.map(|_| ()), Err(Unplaced::Held(_))),
        "fallback dispatch must fill re-added worker B's only slot"
    );
    assert!(
        put_out(&wait_r).is_some(),
        "fallback dispatch after removal and re-add must relink preemption listing to B"
    );
    assert_eq!(counted_out(engine_readd), Some(1));
    drop((victim_r, wait_r, readd_b));
}

#[test]
fn relinked_dispatch_respects_in_flight_guard_ownership_across_replacement() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    fn in_flight_engine() -> &'static InProcess {
        let document = holding(
            stock("round_robin"),
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        );
        in_flight::counting_hosted(&putting_out(document))
    }

    let engine = in_flight_engine();
    let members_a = PublishedList::new(pool(1));
    let members_b = PublishedList::new(pool(1));
    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker A admits low-priority victim");
    let wait = wait.expect("low-priority victim is listed");

    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_b, -100)).is_err());
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    let unrelated_b = WorkerLoadGuard::with_key(Arc::clone(&members_b.workers()[0]), None);
    let victim_guard = victim.guard(None);
    victim.sent(Side::Single);
    let arrival = engine.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "high-priority arrival must queue while unrelated guard fills replacement B"
    );
    assert!(
        put_out(&wait).is_none(),
        "relinked listing must not credit worker A's in-flight guard against distinct runtime B"
    );
    assert_eq!(counted_out(engine), None);
    drop((
        victim_guard,
        victim,
        wait,
        unrelated_b,
        members_b,
        members_a,
    ));

    let shared_engine = in_flight_engine();
    let shared_a = PublishedList::new(pool(1));
    let shared_b = PublishedList::new(pool(1));
    let (shared_victim, shared_wait) = shared_engine.preemptible(|| {
        shared_engine
            .place(&ask(&shared_a, -100))
            .map(Placement::kept)
    });
    let mut shared_victim = shared_victim.expect("worker A admits low-priority victim");
    let shared_wait = shared_wait.expect("low-priority victim is listed");

    assert!(shared_b.workers()[0].inherit_shared_state_from(&*shared_a.workers()[0]));
    shared_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(shared_engine.place(&ask(&shared_b, -100)).is_err());
    shared_b.workers()[0].set_status(WorkerStatus::Ready);
    shared_engine.sweep(Instant::now());

    let shared_guard = shared_victim.guard(None);
    shared_victim.sent(Side::Single);
    let shared_arrival = shared_engine.place(&ask(&shared_b, -5));
    assert!(
        matches!(shared_arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "high-priority arrival must queue against full shared-runtime replacement B"
    );
    assert!(
        put_out(&shared_wait).is_some(),
        "replacement sharing A's runtime must evict victim whose guard frees it"
    );
    assert_eq!(counted_out(shared_engine), Some(1));
    drop((shared_guard, shared_victim, shared_wait, shared_b, shared_a));
}

#[test]
fn relinked_preemption_does_not_drop_departed_worker_or_call_runtime_state_under_shard_lock() {
    use std::sync::{atomic::Ordering::SeqCst, Weak};

    use smg_worker::{
        identity::basic::{RequestCompletionSink, WorkerLoadGuard},
        test_support::on_runtime_state,
    };

    use crate::engine::framework::admission::LoadLimits;

    #[derive(Debug)]
    struct DropOrderSink {
        room: Arc<OnceLock<Weak<LoadLimits>>>,
        dropped_under_listed_lock: Arc<AtomicBool>,
        dropped_unlocked: Arc<AtomicBool>,
    }

    impl RequestCompletionSink for DropOrderSink {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for DropOrderSink {
        fn drop(&mut self) {
            if self
                .room
                .get()
                .and_then(Weak::upgrade)
                .is_some_and(|r| r.listed_locked())
            {
                self.dropped_under_listed_lock.store(true, SeqCst);
            } else {
                self.dropped_unlocked.store(true, SeqCst);
            }
        }
    }

    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    fn in_flight_engine() -> &'static InProcess {
        let document = holding(
            stock("round_robin"),
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        );
        in_flight::counting_hosted(&putting_out(document))
    }

    // Subcase A: departed Worker A must never drop under shard.listed.lock() during put_out_held.
    let engine = in_flight_engine();
    let url = "http://shard-lock-drop:8000";
    let raw_a = ready_worker(url, MODEL);
    let worker_b = ready_worker(url, MODEL);
    assert!(worker_b.inherit_shared_state_from(&*raw_a));

    let room_slot: Arc<OnceLock<Weak<LoadLimits>>> = Arc::new(OnceLock::new());
    let dropped_under_listed_lock = Arc::new(AtomicBool::new(false));
    let dropped_unlocked = Arc::new(AtomicBool::new(false));
    raw_a.set_completion_sink(Some(Arc::new(DropOrderSink {
        room: Arc::clone(&room_slot),
        dropped_under_listed_lock: Arc::clone(&dropped_under_listed_lock),
        dropped_unlocked: Arc::clone(&dropped_unlocked),
    })));

    let holders: Arc<Mutex<Option<(Placement<'static>, WorkerLoadGuard)>>> =
        Arc::new(Mutex::new(None));
    let runtime_state_under_lock = Arc::new(AtomicBool::new(false));
    let hook_room = Arc::clone(&room_slot);
    let hook_holders = Arc::clone(&holders);
    let hook_rt_locked = Arc::clone(&runtime_state_under_lock);
    let worker_a = on_runtime_state(
        raw_a,
        Arc::new(move || {
            if hook_room
                .get()
                .and_then(Weak::upgrade)
                .is_some_and(|r| r.listed_locked())
            {
                hook_rt_locked.store(true, SeqCst);
                drop(hook_holders.lock().take());
            }
        }),
    );

    let (mut victim, wait) = {
        let members_a = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
        let (v, w) =
            engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
        (v.expect("worker A admits victim"), w.expect("listed"))
    };
    drop(worker_a);
    let room = Rooms::room(&*engine.in_force(), "batch", MODEL, FIRST).expect("room");
    let _ = room_slot.set(Arc::downgrade(&room));

    let members_b = PublishedList::new(Arc::from([worker_b]));
    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_b, -100)).is_err());
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    let victim_guard = victim.guard(None);
    victim.sent(Side::Single);
    *holders.lock() = Some((victim, victim_guard));

    let evicted = room.put_out(-5, None);
    let held_after = holders.lock().take();
    assert!(
        !dropped_under_listed_lock.load(SeqCst),
        "put_out_held must not drop departed Worker A while holding shard.listed.lock() \
         (runtime_state_under_lock={})",
        runtime_state_under_lock.load(SeqCst),
    );
    assert!(
        !runtime_state_under_lock.load(SeqCst),
        "put_out_held must not call Worker::runtime_state() while holding shard.listed.lock()"
    );
    assert_eq!(
        evicted,
        Some(-100),
        "shared-runtime replacement must still evict victim"
    );
    assert!(put_out(&wait).is_some());
    assert!(
        !dropped_unlocked.load(SeqCst),
        "departed Worker A must still be alive until its external handles drop after put_out_held"
    );
    assert!(!room.listed_locked());
    drop(held_after);
    assert!(
        dropped_unlocked.load(SeqCst),
        "departed Worker A must drop strictly after shard.listed.lock() is released"
    );
    assert!(!dropped_under_listed_lock.load(SeqCst));
    drop((wait, members_b));

    // Subcase B: a runtime_state() that panics after join must not unwind out of put_out_held.
    let engine_p = in_flight_engine();
    let url_p = "http://shard-lock-panic:8000";
    let raw_pa = ready_worker(url_p, MODEL);
    let raw_pb = ready_worker(url_p, MODEL);
    assert!(raw_pb.inherit_shared_state_from(&*raw_pa));
    let panic_armed = Arc::new(AtomicBool::new(false));
    let arm_a = Arc::clone(&panic_armed);
    let arm_b = Arc::clone(&panic_armed);
    let pa = on_runtime_state(
        raw_pa,
        Arc::new(move || {
            assert!(
                !arm_a.load(SeqCst),
                "A.runtime_state() must not be called after join"
            );
        }),
    );
    let pb = on_runtime_state(
        raw_pb,
        Arc::new(move || {
            assert!(
                !arm_b.load(SeqCst),
                "B.runtime_state() must not be called after join"
            );
        }),
    );
    let members_pa = PublishedList::new(Arc::from([pa]));
    let (victim_p, wait_p) =
        engine_p.preemptible(|| engine_p.place(&ask(&members_pa, -100)).map(Placement::kept));
    let mut victim_p = victim_p.expect("A admits victim");
    let wait_p = wait_p.expect("victim listed");

    let members_pb = PublishedList::new(Arc::from([pb]));
    members_pb.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine_p.place(&ask(&members_pb, -100)).is_err());
    members_pb.workers()[0].set_status(WorkerStatus::Ready);
    engine_p.sweep(Instant::now());

    panic_armed.store(true, SeqCst);
    let guard_p = victim_p.guard(None);
    victim_p.sent(Side::Single);
    let arrival_p = engine_p.place(&ask(&members_pb, -5));
    assert!(matches!(arrival_p.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(put_out(&wait_p).is_some());
    assert_eq!(counted_out(engine_p), Some(1));
    drop((guard_p, victim_p, wait_p, members_pb, members_pa));
}

#[test]
fn dispatched_victim_relinks_on_evaluation_after_gap() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let engine = engine_of_two(4);
    let (mut victim, wait) = {
        let members_a = PublishedList::new(pool(1));
        let (v, w) =
            engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
        (v.expect("worker A admits victim"), w.expect("listed"))
    };
    engine.upkeep(Instant::now());
    victim.sent(Side::Single);

    let members_b = PublishedList::new(pool(1));
    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_b, -100)).is_err());
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    let arrival = engine.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "re-added B must count the dispatch credit that landed in the gap"
    );
    assert!(
        put_out(&wait).is_some(),
        "preemption evaluation must retry relinking a dispatch that landed before B joined"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((victim, wait, members_b));
}

#[test]
fn dispatched_victim_relinks_back_to_restored_worker_after_subsequent_rebind() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let document = holding(
        stock("round_robin"),
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
        4,
    );
    let eng_if = in_flight::counting_hosted(&putting_out(document));
    let url = "http://rebind-aba:8000";
    let members_a = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let (victim_a, wait_a) =
        eng_if.preemptible(|| eng_if.place(&ask(&members_a, -100)).map(Placement::kept));
    let mut victim_a = victim_a.expect("worker A admits victim");
    let wait_a = wait_a.expect("listed");

    let (victim_guard, members_b) = {
        let members_b = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
        members_b.workers()[0].set_status(WorkerStatus::NotReady);
        assert!(eng_if.place(&ask(&members_b, -100)).is_err());
        members_b.workers()[0].set_status(WorkerStatus::Ready);
        eng_if.sweep(Instant::now());

        let unrelated_b = WorkerLoadGuard::with_key(Arc::clone(&members_b.workers()[0]), None);
        let victim_guard = victim_a.guard(None);
        victim_a.sent(Side::Single);
        let Err(Unplaced::Held(t_b)) = eng_if.place(&ask(&members_b, -5)) else {
            panic!(
                "distinct-runtime B must hold high-priority arrival while unrelated guard fills it"
            );
        };
        assert!(
            put_out(&wait_a).is_none(),
            "distinct-runtime B must not evict victim whose guard is on A"
        );
        eng_if.give_up(t_b, ReleaseReason::ClientGone);
        drop(unrelated_b);
        (victim_guard, members_b)
    };
    drop(members_b);
    eng_if.upkeep(Instant::now());

    let arrival_a = eng_if.place(&ask(&members_a, -5));
    assert!(
        matches!(arrival_a.map(|_| ()), Err(Unplaced::Held(_))),
        "restored A must stay full while victim's guard is still held"
    );
    assert!(
        put_out(&wait_a).is_some(),
        "preemption evaluation must relink stale dispatched listing back to restored A"
    );
    assert_eq!(counted_out(eng_if), Some(1));
    drop((victim_guard, victim_a, wait_a, members_a));
}

#[test]
fn guard_ownership_stays_with_placed_worker_when_rebound_before_listing() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    fn in_flight_engine() -> &'static InProcess {
        let document = holding(
            stock("round_robin"),
            1,
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
            4,
        );
        in_flight::counting_hosted(&putting_out(document))
    }

    // Subcase A: distinct B replaces A between place() and listed(), then C shares B's runtime.
    let engine = in_flight_engine();
    let url = "http://rebind-before-list:8000";
    let members_a = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let members_b = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let (victim, wait) = engine.preemptible(|| {
        let placed = engine.place(&ask(&members_a, -100)).map(Placement::kept);
        members_b.workers()[0].set_status(WorkerStatus::NotReady);
        assert!(engine.place(&ask(&members_b, -100)).is_err());
        members_b.workers()[0].set_status(WorkerStatus::Ready);
        engine.sweep(Instant::now());
        placed
    });
    let mut victim = victim.expect("worker A admits victim");
    let wait = wait.expect("listed");

    let unrelated_b = WorkerLoadGuard::with_key(Arc::clone(&members_b.workers()[0]), None);
    let Err(Unplaced::Held(t_unsent)) = engine.place(&ask(&members_b, -5)) else {
        panic!("unrelated guard must fill B before victim sends");
    };
    assert!(
        put_out(&wait).is_none(),
        "unsent victim placed on A must not be credited against unrelated load on B"
    );
    engine.give_up(t_unsent, ReleaseReason::ClientGone);

    let victim_guard = victim.guard(None);
    victim.sent(Side::Single);
    let Err(Unplaced::Held(t_b)) = engine.place(&ask(&members_b, -5)) else {
        panic!("unrelated guard must keep B full after victim sends");
    };
    assert!(
        put_out(&wait).is_none(),
        "victim guard on A must not be credited against distinct runtime B after pre-listing rebind"
    );
    engine.give_up(t_b, ReleaseReason::ClientGone);

    let worker_c = ready_worker(url, MODEL);
    assert!(worker_c.inherit_shared_state_from(&*members_b.workers()[0]));
    let members_c = PublishedList::new(Arc::from([worker_c]));
    members_c.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_c, -100)).is_err());
    members_c.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    let Err(Unplaced::Held(t_c)) = engine.place(&ask(&members_c, -5)) else {
        panic!("unrelated guard on B's runtime must keep C full");
    };
    assert!(
        put_out(&wait).is_none(),
        "victim guard on A must not be credited against C sharing B's runtime"
    );
    engine.give_up(t_c, ReleaseReason::ClientGone);
    assert_eq!(counted_out(engine), None);
    drop((
        victim_guard,
        victim,
        wait,
        unrelated_b,
        members_c,
        members_b,
        members_a,
    ));

    // Subcase B: B sharing A's runtime replaces A between place() and listed().
    let shared_engine = in_flight_engine();
    let shared_url = "http://rebind-before-list-shared:8000";
    let shared_a = PublishedList::new(Arc::from([ready_worker(shared_url, MODEL)]));
    let shared_b_worker = ready_worker(shared_url, MODEL);
    assert!(shared_b_worker.inherit_shared_state_from(&*shared_a.workers()[0]));
    let shared_b = PublishedList::new(Arc::from([shared_b_worker]));
    let (shared_victim, shared_wait) = shared_engine.preemptible(|| {
        let placed = shared_engine
            .place(&ask(&shared_a, -100))
            .map(Placement::kept);
        shared_b.workers()[0].set_status(WorkerStatus::NotReady);
        assert!(shared_engine.place(&ask(&shared_b, -100)).is_err());
        shared_b.workers()[0].set_status(WorkerStatus::Ready);
        shared_engine.sweep(Instant::now());
        placed
    });
    let mut shared_victim = shared_victim.expect("worker A admits victim");
    let shared_wait = shared_wait.expect("listed");

    let shared_guard = shared_victim.guard(None);
    shared_victim.sent(Side::Single);
    let shared_arrival = shared_engine.place(&ask(&shared_b, -5));
    assert!(matches!(shared_arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&shared_wait).is_some(),
        "shared-runtime replacement after pre-listing rebind must still evict victim"
    );
    assert_eq!(counted_out(shared_engine), Some(1));
    drop((shared_guard, shared_victim, shared_wait, shared_b, shared_a));
}

#[test]
fn relinked_dispatch_after_forget_and_joined_is_not_evicted_when_end_cannot_free_slot() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let engine = engine_of_two(4);
    let members_a = PublishedList::new(pool(1));
    let url = members_a.workers()[0].url().to_owned();
    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker A admits low-priority victim");
    let wait = wait.expect("low-priority victim is listed");

    let issued_at = Instant::now();
    while Instant::now().saturating_duration_since(issued_at) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    engine.forget(&url);
    engine.joined(&url);

    let members_b = PublishedList::new(pool(1));
    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    assert!(engine.place(&ask(&members_b, -100)).is_err());
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    victim.sent(Side::Single);
    let arrival = engine.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "dispatch after forget+joined fills replacement B"
    );
    assert!(
        put_out(&wait).is_none(),
        "relinked dispatch whose pre-join end cannot free B's slot must not be evicted"
    );
    assert_eq!(counted_out(engine), None);
    drop((victim, wait, members_b, members_a));
}

#[test]
fn reported_victim_beside_live_send_still_preempts() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }]
    });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));
    let url = members.workers()[0].url().to_owned();

    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker admits victim");
    let wait = wait.expect("victim listed");
    victim.sent(Side::Single);

    let issued_at = Instant::now();
    while Instant::now().saturating_duration_since(issued_at) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    let snapshot = LoadSnapshot::from_loads_for_test(
        [(url, one_rank_load_reqs_only(1, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    engine.reported(&snapshot, Instant::now());

    let mut live_send = engine
        .place(&ask(&members, -100))
        .expect("worker admits second request")
        .kept();
    live_send.sent(Side::Single);

    let arrival = engine.place(&ask(&members, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "1 reported + 1 live send fills limit 2"
    );
    assert!(
        put_out(&wait).is_some(),
        "reported victim beside an unrelated live send must still preempt"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((victim, wait, live_send, members));
}

#[test]
fn stale_dispatch_before_forget_does_not_evict_against_unsent_booking() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    // Subcase A: sent.requests=1 filled by an unlisted unsent booking on B.
    let engine = engine_of_two(4);
    let members_a = PublishedList::new(pool(1));
    let url = members_a.workers()[0].url().to_owned();
    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members_a, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker A admits victim");
    let wait = wait.expect("victim listed");
    victim.sent(Side::Single);

    let sent_at = Instant::now();
    while Instant::now().saturating_duration_since(sent_at) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    engine.forget(&url);
    engine.joined(&url);

    let members_b = PublishedList::new(pool(1));
    members_b.workers()[0].set_status(WorkerStatus::NotReady);
    if let Err(Unplaced::Held(t)) = engine.place(&ask(&members_b, -100)) {
        engine.give_up(t, ReleaseReason::ClientGone);
    }
    members_b.workers()[0].set_status(WorkerStatus::Ready);
    engine.sweep(Instant::now());

    let unsent_b = engine
        .place(&ask(&members_b, -100))
        .expect("B admits unrelated unsent booking")
        .kept();
    let arrival = engine.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "unrelated unsent booking fills replacement B"
    );
    assert!(
        put_out(&wait).is_none(),
        "stale pre-forget dispatch must not evict against unrelated unsent booking on B"
    );
    assert_eq!(counted_out(engine), None);
    drop((unsent_b, victim, wait, members_b, members_a));

    // Subcase B: mixed load.queued + sent.requests=1 filled by B's own reported load.
    let mixed = json!({
        "single": [{
            "limit": 1,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }]
    });
    let eng_rep = hosted(&putting_out(holding(stock("round_robin"), 1, mixed, 4)));
    let rep_a = PublishedList::new(pool(1));
    let rep_url = rep_a.workers()[0].url().to_owned();
    let (rep_v, rep_w) =
        eng_rep.preemptible(|| eng_rep.place(&ask(&rep_a, -100)).map(Placement::kept));
    let mut rep_v = rep_v.expect("worker A admits victim");
    let rep_w = rep_w.expect("victim listed");
    rep_v.sent(Side::Single);

    let rep_at = Instant::now();
    while Instant::now().saturating_duration_since(rep_at) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    eng_rep.forget(&rep_url);
    eng_rep.joined(&rep_url);

    let rep_b = PublishedList::new(pool(1));
    rep_b.workers()[0].set_status(WorkerStatus::NotReady);
    if let Err(Unplaced::Held(t)) = eng_rep.place(&ask(&rep_b, -100)) {
        eng_rep.give_up(t, ReleaseReason::ClientGone);
    }
    rep_b.workers()[0].set_status(WorkerStatus::Ready);
    eng_rep.sweep(Instant::now());

    let snapshot = LoadSnapshot::from_loads_for_test(
        [(rep_url, one_rank_load_reqs_only(1, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    eng_rep.reported(&snapshot, Instant::now());
    let arrival_rep = eng_rep.place(&ask(&rep_b, -5));
    assert!(matches!(arrival_rep.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&rep_w).is_none(),
        "stale pre-forget dispatch must not claim report credit on replacement B"
    );
    assert_eq!(counted_out(eng_rep), None);
    drop((rep_v, rep_w, rep_b, rep_a));
}

#[test]
fn unsent_guard_ahead_victim_preempts_after_shared_runtime_rebind_before_listing() {
    use smg_worker::identity::basic::WorkerLoadGuard;

    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    fn in_flight_engine(limits: Value) -> &'static InProcess {
        in_flight::counting_hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)))
    }

    fn rebind(engine: &'static InProcess, next: &PublishedList) {
        next.workers()[0].set_status(WorkerStatus::NotReady);
        if let Err(Unplaced::Held(t)) = engine.place(&ask(next, -100)) {
            engine.give_up(t, ReleaseReason::ClientGone);
        }
        next.workers()[0].set_status(WorkerStatus::Ready);
        engine.sweep(Instant::now());
    }

    // Subcase A: shared-runtime replacement before listing; unsent guard_ahead fills B.
    let eng_shared = in_flight_engine(
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let url = "http://guard-ahead-shared:8000";
    let members_a = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let worker_b = ready_worker(url, MODEL);
    assert!(worker_b.inherit_shared_state_from(&*members_a.workers()[0]));
    let members_b = PublishedList::new(Arc::from([worker_b]));
    let (victim, wait) = eng_shared.preemptible(|| {
        let placed = eng_shared
            .place(&ask(&members_a, -100))
            .map(Placement::kept);
        rebind(eng_shared, &members_b);
        placed
    });
    let victim = victim.expect("worker A admits victim");
    let wait = wait.expect("victim listed");
    let guard = victim.guard_ahead(None);

    let arrival = eng_shared.place(&ask(&members_b, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "shared-runtime B sees unsent guard_ahead load"
    );
    assert!(
        put_out(&wait).is_some(),
        "unsent guard_ahead victim sharing B's runtime must preempt"
    );
    assert_eq!(counted_out(eng_shared), Some(1));
    drop((guard, victim, wait, members_b, members_a));

    // Subcase B: shared-runtime guard_ahead must not credit A's retired booking against B's booking.
    let eng_sep = in_flight_engine(json!({
        "single": [
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] },
        ]
    }));
    let sep_url = "http://guard-ahead-sep:8000";
    let sep_a = PublishedList::new(Arc::from([ready_worker(sep_url, MODEL)]));
    let sep_b_worker = ready_worker(sep_url, MODEL);
    assert!(sep_b_worker.inherit_shared_state_from(&*sep_a.workers()[0]));
    let sep_b = PublishedList::new(Arc::from([sep_b_worker]));
    let (sep_v, sep_w) = eng_sep.preemptible(|| {
        let placed = eng_sep.place(&ask(&sep_a, -100)).map(Placement::kept);
        rebind(eng_sep, &sep_b);
        placed
    });
    let sep_v = sep_v.expect("worker A admits victim");
    let sep_w = sep_w.expect("victim listed");
    let sep_g = sep_v.guard_ahead(None);
    let unsent_b = eng_sep
        .place(&ask(&sep_b, -100))
        .expect("B admits unrelated unsent booking")
        .kept();
    let sep_arrival = eng_sep.place(&ask(&sep_b, -5));
    assert!(matches!(sep_arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&sep_w).is_none(),
        "unsent guard_ahead victim must not credit retired A booking against B's booking"
    );
    assert_eq!(counted_out(eng_sep), None);
    drop((unsent_b, sep_g, sep_v, sep_w, sep_b, sep_a));

    // Subcase C: distinct-runtime replacement before listing; guard_ahead must not preempt B.
    let eng_dist = in_flight_engine(
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] }),
    );
    let dist_url = "http://guard-ahead-dist:8000";
    let dist_a = PublishedList::new(Arc::from([ready_worker(dist_url, MODEL)]));
    let dist_b = PublishedList::new(Arc::from([ready_worker(dist_url, MODEL)]));
    let (dist_v, dist_w) = eng_dist.preemptible(|| {
        let placed = eng_dist.place(&ask(&dist_a, -100)).map(Placement::kept);
        rebind(eng_dist, &dist_b);
        placed
    });
    let dist_v = dist_v.expect("worker A admits victim");
    let dist_w = dist_w.expect("victim listed");
    let dist_g = dist_v.guard_ahead(None);
    let unrelated_b = WorkerLoadGuard::with_key(Arc::clone(&dist_b.workers()[0]), None);
    let dist_arrival = eng_dist.place(&ask(&dist_b, -5));
    assert!(matches!(dist_arrival.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&dist_w).is_none(),
        "unsent guard_ahead victim on A must not preempt distinct-runtime B"
    );
    assert_eq!(counted_out(eng_dist), None);
    drop((unrelated_b, dist_g, dist_v, dist_w, dist_b, dist_a));
}

#[tokio::test]
async fn untold_victim_preempts_after_report_advances_profile_counter() {
    let limits = json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = putting_out(holding(stock("round_robin"), 1, limits, 4));
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#).expect("sessions rule");
    document.set_rule(0, Some(rule));
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let url = members.workers()[0].url().to_owned();
    let ask = |priority: i32, headers: &'static [(&'static str, &'static str); 1]| PlaceRequest {
        headers,
        ..request(priority, 0, None, WorkerLists::Single(members.lent()))
    };

    let mut pin_setter = engine
        .place(&ask(-100, &[("x-talk", "talk-1")]))
        .expect("pin-setter places")
        .kept();
    pin_setter.sent(Side::Single);

    let (victim, wait) = engine.preemptible(|| {
        engine
            .place(&ask(-100, &[("x-talk", "talk-1")]))
            .map(Placement::kept)
    });
    let mut victim = victim.expect("pinned untold victim places");
    let wait = wait.expect("untold victim listed");

    let issued_at = Instant::now();
    while Instant::now().saturating_duration_since(issued_at) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    let snapshot = LoadSnapshot::from_loads_for_test(
        [(url, one_rank_load_reqs_only(0, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    engine.reported(&snapshot, Instant::now());

    victim.sent(Side::Single);
    let mut filler = engine
        .place(&ask(-100, &[("x-talk", "talk-2")]))
        .expect("filler places")
        .kept();
    filler.sent(Side::Single);

    let Err(Unplaced::Held(ticket)) = engine.place(&ask(-5, &[("x-talk", "talk-3")])) else {
        panic!("1 untold + 1 profile send fills limit 2");
    };
    assert!(
        put_out(&wait).is_some(),
        "untold victim must preempt when only the profile counter advanced past its issue"
    );
    assert_eq!(counted_out(engine), Some(1));
    let end = ended_ok(Side::Single, victim.id());
    victim.ended(Side::Single, end);
    assert_eq!(
        engine.turn(ticket).await,
        Turn::Now,
        "ending the untold victim frees the untold slot immediately"
    );
    drop((pin_setter, filler, victim, wait, members));
}

#[test]
fn panicking_runtime_state_during_guard_resolution_counts_fault_and_contains_payload_drop() {
    use std::panic::panic_any;

    use smg_worker::test_support::on_runtime_state;

    struct Bomb;
    impl Drop for Bomb {
        fn drop(&mut self) {
            panic!("panicking payload destructor must be contained");
        }
    }

    let limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine =
        in_flight::counting_hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let url = "http://guard-panic:8000";
    let armed = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&armed);
    let worker_a = on_runtime_state(
        ready_worker(url, MODEL),
        Arc::new(move || {
            if flag.load(Ordering::SeqCst) {
                panic_any(Bomb);
            }
        }),
    );
    let members_a = PublishedList::new(Arc::from([worker_a]));
    let members_b = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    fn ask(members: &PublishedList) -> PlaceRequest<'_> {
        request(-100, 0, None, WorkerLists::Single(members.lent()))
    }

    let faults_before = engine.unheard();
    let (placed, wait) = engine.preemptible(|| {
        let mut placed = engine.place(&ask(&members_a)).map(Placement::kept);
        members_b.workers()[0].set_status(WorkerStatus::NotReady);
        assert!(engine.place(&ask(&members_b)).is_err());
        members_b.workers()[0].set_status(WorkerStatus::Ready);
        engine.sweep(Instant::now());
        if let Ok(p) = &mut placed {
            p.sent(Side::Single);
        }
        armed.store(true, Ordering::SeqCst);
        placed
    });
    assert!(placed.is_ok(), "placement must survive runtime_state panic");
    assert!(
        wait.is_none(),
        "panicking runtime_state during guard resolution must not install a degraded listing"
    );
    assert_eq!(
        engine.unheard(),
        faults_before + 1,
        "runtime_state panic must count a fault via word_caught"
    );
    drop((placed, members_b, members_a));
}

#[tokio::test]
async fn dispatched_inside_preemptible_still_preempts() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let limits = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));

    let (victim, wait) = engine.preemptible(|| {
        let mut placed = engine.place(&ask(&members, -100)).map(Placement::kept);
        if let Ok(placed) = &mut placed {
            placed.sent(Side::Single);
        }
        placed
    });
    let mut victim = victim.expect("worker admits victim");
    let wait = wait.expect("victim listed");

    let Err(Unplaced::Held(ticket)) = engine.place(&ask(&members, -5)) else {
        panic!("dispatched victim fills limit 1");
    };
    assert!(
        put_out(&wait).is_some(),
        "victim dispatched inside preemptible must still preempt"
    );
    assert_eq!(counted_out(engine), Some(1));
    let end = ended_ok(Side::Single, victim.id());
    victim.ended(Side::Single, end);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    drop((victim, wait, members));

    // Subcase B: sized sent.tokens victim dispatched inside preemptible carries its credited size.
    let token_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let eng_tok = hosted(&putting_out(holding(
        stock("round_robin"),
        1,
        token_limits,
        4,
    )));
    let tok_members = PublishedList::new(pool(1));
    let ids = [1_u32; 100];
    let sized = |priority: i32| PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        ..request(priority, 0, None, WorkerLists::Single(tok_members.lent()))
    };
    let (tok_v, tok_w) = eng_tok.preemptible(|| {
        let mut placed = eng_tok.place(&sized(-100)).map(Placement::kept);
        if let Ok(placed) = &mut placed {
            placed.sent(Side::Single);
        }
        placed
    });
    let mut tok_v = tok_v.expect("worker admits sized victim");
    let tok_w = tok_w.expect("sized victim listed");
    let Err(Unplaced::Held(tok_ticket)) = eng_tok.place(&sized(-5)) else {
        panic!("100-token dispatched victim fills limit 100");
    };
    assert!(
        put_out(&tok_w).is_some(),
        "sized victim dispatched inside preemptible must carry credited tokens and preempt"
    );
    assert_eq!(counted_out(eng_tok), Some(1));
    let end = ended_ok(Side::Single, tok_v.id());
    tok_v.ended(Side::Single, end);
    assert_eq!(eng_tok.turn(tok_ticket).await, Turn::Now);
    drop((tok_v, tok_w, tok_members));
}

#[test]
fn report_sampled_before_dispatch_does_not_evict_against_unrelated_reported_load() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }]
    });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));
    let url = members.workers()[0].url().to_owned();

    let mut older = engine
        .place(&ask(&members, -100))
        .expect("worker admits older send")
        .kept();
    older.sent(Side::Single);

    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker admits victim");
    let wait = wait.expect("victim listed");

    let t0 = Instant::now();
    while Instant::now().saturating_duration_since(t0) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    let snapshot = LoadSnapshot::from_loads_for_test(
        [(url.clone(), one_rank_load_reqs_only(1, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    engine.reported(&snapshot, Instant::now());

    let t1 = Instant::now();
    while Instant::now().saturating_duration_since(t1) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    victim.sent(Side::Single);

    let Err(Unplaced::Held(first_ticket)) = engine.place(&ask(&members, -5)) else {
        panic!("1 unrelated reported + 1 live victim fills limit 2");
    };
    assert!(
        put_out(&wait).is_none(),
        "report sampled before dispatch must not grant report credit while victim end is rejected"
    );
    assert_eq!(counted_out(engine), None);
    engine.give_up(first_ticket, ReleaseReason::ClientGone);

    let t2 = Instant::now();
    while Instant::now().saturating_duration_since(t2) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    let later = LoadSnapshot::from_loads_for_test(
        [(url, one_rank_load_reqs_only(2, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    engine.reported(&later, Instant::now());

    let arrival2 = engine.place(&ask(&members, -5));
    assert!(matches!(arrival2.map(|_| ()), Err(Unplaced::Held(_))));
    assert!(
        put_out(&wait).is_some(),
        "once a later report reaches dispatch time, victim must become eligible for report credit"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((older, victim, wait, members));
}

#[test]
fn unrelated_worker_churn_keeps_reported_victim_preemptible() {
    fn ask(members: &PublishedList, priority: i32) -> PlaceRequest<'_> {
        request(priority, 0, None, WorkerLists::Single(members.lent()))
    }

    let limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }]
    });
    let engine = hosted(&putting_out(holding(stock("round_robin"), 1, limits, 4)));
    let members = PublishedList::new(pool(1));
    let url = members.workers()[0].url().to_owned();

    let (victim, wait) =
        engine.preemptible(|| engine.place(&ask(&members, -100)).map(Placement::kept));
    let mut victim = victim.expect("worker A admits victim");
    let wait = wait.expect("victim listed");
    victim.sent(Side::Single);

    let t0 = Instant::now();
    while Instant::now().saturating_duration_since(t0) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    let snapshot = LoadSnapshot::from_loads_for_test(
        [(url, one_rank_load_reqs_only(1, 0.0, 0.0))]
            .into_iter()
            .collect(),
    );
    engine.reported(&snapshot, Instant::now());

    let t1 = Instant::now();
    while Instant::now().saturating_duration_since(t1) < Duration::from_micros(5) {
        std::hint::spin_loop();
    }
    for i in 0..1_025 {
        engine.joined(&format!("http://churn-{i}:8000"));
    }

    let mut live_send = engine
        .place(&ask(&members, -100))
        .expect("worker A admits live send")
        .kept();
    live_send.sent(Side::Single);

    let arrival = engine.place(&ask(&members, -5));
    assert!(
        matches!(arrival.map(|_| ()), Err(Unplaced::Held(_))),
        "1 reported + 1 live send fills limit 2"
    );
    assert!(
        put_out(&wait).is_some(),
        "unrelated worker churn past DROPPED_KEPT must not suppress report credit for A's existing row"
    );
    assert_eq!(counted_out(engine), Some(1));
    drop((victim, wait, live_send, members));
}
