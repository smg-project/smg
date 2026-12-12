//! A band that may put a placed request out, in a host's own process, from
//! the document to the put-back: a queue of an admission's scheduler says
//! `can_preempt`, an arrival of its bands that takes a ticket puts one
//! placed request of a lower queue out, as far as that queue's own word
//! reaches (`preemptible`), and the end of that request's placement hands
//! its room to the ticket. A request that sent no byte is put back: it
//! waits again, first among the waiting requests of its queue.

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
        framework::admission::{edges::tests::logged, put_out::Carried, Part},
        in_process::{
            task::tests::reports,
            tickets::{until_taken, Back, PutBack, Rooms},
        },
        Preemptible, Refusal, WorkerId,
    },
    tracking::{lease::DISPATCH_TTL, Placement},
};

mod reports;

/// `document`, whose admission `batch` holds its bands in two queues: the
/// bands from -10 to -1, which may put a placed request of a lower band
/// out, and every band under them, whose requests may be put out ahead of
/// their first byte. Each keeps the size of the document's one queue,
/// which is the cap of both.
pub(super) fn putting_out(document: PolicySpec) -> PolicySpec {
    reaching(document, "before_first_byte")
}

/// [`putting_out`], where the lower queue says `reach` of its own requests
/// (its `preemptible`).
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

/// The engine of an admission whose load limit counts two requests, over
/// two workers of one send each, under entries that may put a request out
/// ([`putting_out`]): it holds `queue_size` tickets at the most.
fn engine_of_two(queue_size: u16) -> &'static InProcess {
    let document = holding(stock("round_robin"), 1, one_per_worker(), queue_size);
    hosted(&putting_out(document))
}

/// Places one request of the band `priority` over `members` on the worker
/// at `at`: the route's own rule admits that worker alone. A profile's pick
/// may land on a worker that has no room while another has, so a case that
/// reads one worker's load names the worker.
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

/// Two requests of the band -100, through the call that takes a host's
/// wait: one on each worker of `members`, the first worker's first, each
/// with its wait.
fn two_listed(
    engine: &'static InProcess,
    members: &PublishedList,
) -> [(Placement<'static>, Preemptible); 2] {
    [0, 1].map(|at| {
        let (placed, wait) = engine.preemptible(|| single_on(engine, members, at, -100, None));
        (placed.expect("room"), wait.expect("listed"))
    })
}

/// What the wait `wait` ends with, where its request was put out: `None`
/// while it was not. One poll, with a waker that wakes nobody.
pub(super) fn put_out(wait: &Preemptible) -> Option<Unplaced> {
    let mut ended = pin!(wait.preempted());
    let mut cx = Context::from_waker(Waker::noop());
    match ended.as_mut().poll(&mut cx) {
        Poll::Ready(refusal) => Some(refusal),
        Poll::Pending => None,
    }
}

/// How many tickets wait on the file of `engine`, over every admission.
fn waiting(engine: &InProcess) -> u32 {
    let waiting = engine.tickets.waiting();
    waiting.iter().map(|(_, tickets)| tickets).sum()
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

/// Whether the room of a request put out stands owed to the order of
/// `engine`'s admission and model. The list answers by taking the room, so
/// one that was taken is owed again here. The cases put one request out:
/// no second room is owed.
fn room_is_owed(engine: &InProcess) -> bool {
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

    // The host ends the request it was told to give up: its worker has
    // room again, and the ticket's turn comes there, ahead of the wait's
    // drop.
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
    // One arrival, one request put out: the first stands to its first byte.
    assert!(put_out(&first_wait).is_none());
    assert!(first_wait.first_byte());
    drop((first, placed, first_wait));
}

/// One request off a worker at 3 brings it to 2, under the mark of 2.16 that its 2.4 leaves.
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

/// No side of the test subtracts: the sum less the freed part reads a step over 0.1.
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

/// The one-token request's end would leave 0.3, at the ceiling, so that request stands.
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
    // The worker's report, sampled now, of `waiting` requests in its queue.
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
    // The first ask enters the worker in the load limits, given up unsent.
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

/// A request that an arrival puts out ahead of its first byte is put back:
/// its wait ends with a ticket, and with no refusal. Its host takes the
/// ticket's turn and ends the placement, whose end hands the room to the
/// arrival. The request then waits first among the requests of its own
/// priority: the arrival's end gives it its turn, ahead of a request of
/// its band that took its ticket before it was put back.
#[tokio::test]
async fn a_request_put_out_ahead_of_its_first_byte_is_put_back_first_in_its_queue() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.preemptible(|| engine.place(&request))
    };
    let [(first, first_wait), (second, second_wait)] = two_listed(engine, &members);
    // A request of the lower queue that finds no room waits there first.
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

    // Its host takes the ticket's turn, then ends the request and lets the
    // old wait go: the room goes to the arrival.
    let turn = engine.turn(back);
    drop(second);
    drop(second_wait);
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = single_on(engine, &members, 1, -5, Some(ticket));
    let placed = placed.expect("its turn came");

    // The arrival ends: the request that was put back goes ahead of the
    // ticket that its queue held before it.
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

/// The engine of [`engine_of_two`], whose lower queue is `under`: the
/// queue with the right holds four tickets, which is the cap of both.
fn engine_over(under: &Value) -> &'static InProcess {
    let document = holding(stock("round_robin"), 1, one_per_worker(), 4);
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        under,
    ]);
    hosted(&queued(document, queues))
}

/// How many tickets of the admission `batch` the page of `engine` counts
/// as ended by `end`, over every band.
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

/// A request that is put back waits what its first ticket left it, and no
/// longer. A pass forty milliseconds on gives one request's ticket its
/// turn. The request takes it up and is put out: the put-back's ticket
/// states its queue's longest wait less that time. The queue's entry
/// states the whole wait: the put-back's ticket does not read it again.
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

    // The request placed first ends, and the upkeep's pass forty
    // milliseconds on wakes the order: the ticket takes its room, and its
    // request is listed where it takes the turn up.
    drop((first, first_wait));
    engine.sweep(Instant::now() + Duration::from_millis(40));
    assert_eq!(engine.turn(waited).await, Turn::Now);
    let (third, third_wait) =
        engine.preemptible(|| single_on(engine, &members, 0, -100, Some(waited)));
    let third = third.expect("its turn came");
    let third_wait = third_wait.expect("a request that took its turn up is listed");

    // An arrival with the right puts it out: it was placed last.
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

/// A request that is put back is filed where its queue holds its `size` of
/// tickets: the request was placed, and a refusal here would end one that
/// the document only meant to delay. The lower queue holds one ticket
/// here. One request of it waits, and the next one is refused. The ticket
/// of a put-back is filed all the same, and stands ahead of the one that
/// waited.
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

/// The ticket of a put-back is its wait's until its host takes the
/// ticket's turn. A host that lets the wait go ahead of that call gives the
/// ticket up: the engine counts no end for it, since no client gave a held
/// request up. The turn of the number that such a host kept comes at once,
/// as that of any number that names no ticket, and the request then asks
/// as a new arrival: it waits behind the tickets of its band.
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

    // Its host ends the request and lets the wait go, and only then asks
    // for the turn.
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

    // Room opens: the ticket that its band held before it goes first.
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

    // Its host ends the request and keeps the wait: the room goes to the
    // arrival, and the put-back's ticket waits, ahead of a later one.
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

/// A wait let go across a push asks once more. The give-up that is lent an
/// earlier document than the file last heard put in force takes nothing
/// off, and says so: the ticket of the put-back would else stand ahead of
/// every ticket of its queue, with nobody to take its turn. Under the
/// document in force the same give-up takes the ticket off.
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

    // The same document under the next number is put in force.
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

/// A give-up that a push meets is asked until an ask is taken. Two pushes
/// meet two asks here, and the third ask is taken: an ask that stopped at
/// the second left the ticket of a put-back on file, ahead of every ticket
/// of its queue.
#[test]
fn a_give_up_that_pushes_meet_is_asked_until_it_is_taken() {
    let asks = AtomicUsize::new(0);
    until_taken(|| asks.fetch_add(1, Ordering::Relaxed) == 2);
    assert_eq!(asks.load(Ordering::Relaxed), 3, "asked a third time");
}

/// A put-back's filing that pushes meet asks again under the document in
/// force until one ask is taken. Two pushes land between the filing's read
/// of the document and the file's lock: the third ask files the ticket, and
/// the wait ends with it, not with the refusal.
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

    // The arrival's client leaves, and the host of the request put out
    // ends the placement first: nobody waits there, and the room is owed.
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

/// The ticket of a put-back whose band the document in force holds no more
/// takes its turn with nothing booked, though a pass on another thread met
/// it first. The filing and that turn take the file's lock one after the
/// other, and a pass between the two books the ticket's turn on the room in
/// force. The pass is played here by a filing under load limits that hold
/// the band: its own wake books the turn, where room stands open. The
/// second hold then runs as under a document that holds the band no more.
/// The booking ends there, and the turn stands with nothing booked. Its
/// end is counted there as a turn: the upkeep, which ends the turn behind
/// the dispatch deadline, counts none for it.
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

/// The second hold of a put-back's filing leaves a ticket that a later
/// document decided. A push between the filing's two holds puts a document
/// in force that holds the band again, and its apply keeps the ticket
/// waiting where no room stands open. That state is made here by a filing
/// under the later document, whose load limit two requests fill. The
/// second hold is then run as under the earlier document, which lends no
/// load limits for the band. It gives no turn: a turn with nothing booked
/// passed the request by the later document's load limit at its take-up.
#[test]
fn a_filings_second_hold_under_an_earlier_document_gives_the_ticket_no_turn() {
    let engine = engine_of_two(4);
    let earlier = engine.in_force();
    // The same document under the next number is put in force.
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

    // Its host takes the turn, ends the request and lets the wait go: the
    // arrival takes its room.
    let turn = engine.turn(back);
    drop(victim);
    drop(victim_wait);
    assert_eq!(engine.turn(arrival).await, Turn::Now);
    let mut placed = place(1, -5, 60, Some(arrival)).expect("its turn came");
    placed.sent(Side::Single);
    assert_eq!(stood(engine), (vec![vec![100.0, 100.0]], 0));

    // The same pass reopens both workers. Each can fit 60 tokens.
    drop((ends, placed));
    engine.sweep(Instant::now());
    assert_eq!(stood(engine), (vec![vec![40.0, 40.0]], 2));
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, FIRST);
    assert_eq!([back, large, small].map(turned), [true, false, true]);
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(engine.turn(small).await, Turn::Now);
    drop(stays);
}

/// The ticket of a put-back states the document whose limits charged its
/// request, as the request's first ticket did: its turn's word gives back
/// under that document alone. A request that passed with no ticket was
/// charged by the document that lent the load limits that listed it, so
/// its put-back states the document in force. One that waited on a ticket
/// of an earlier document states that one.
#[test]
fn a_put_backs_ticket_states_the_document_that_charged_its_request() {
    let engine = engine_of_two(4);
    // Ask the model's list so that both workers can give a turn.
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
    // Room stands open: the wake behind each filing gives its ticket's
    // turn, with no report and no pass of the upkeep.
    let (own, earlier) = (file(None), file(Some(in_force.wrapping_sub(1))));
    let under = |id| engine.tickets.turned_under(id, MODEL, FIRST);
    assert_eq!(under(own), Some(in_force), "the document that listed it");
    assert_eq!(
        under(earlier),
        Some(in_force.wrapping_sub(1)),
        "the document that issued its first ticket"
    );
}

/// A queue that says `never`, or says nothing, has none of its requests
/// put out: its request is handed no wait, and an arrival with the right
/// waits on its ticket beside it. The queue under it says
/// `before_first_byte`, so the document's check takes the right.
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

/// A queue's `preemptible` is a leave, and no act: a spec may write it
/// where no queue over it writes `can_preempt`. Such a document loads, and
/// its start says one warning, which names the word by its path. Nothing
/// reaches the queue: its request is handed no wait. With the right written
/// over the queue the start says no such warning, and neither does the
/// start of a document whose bindings do not name the admission.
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

/// The latest stream still watching is evicted even if a newer one committed and kept its wait.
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

/// Under a queue that says `always` a request that sent nothing goes
/// ahead of one that sent a byte, whichever was placed last: it is put
/// back, and the other streams on.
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
            // The wait goes first: the request's part still stands on its
            // worker, and no ticket takes a turn.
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
        // One part left its worker, and a turn puts none on it: the first
        // ticket's turn came in that call, and the ticket behind it waits
        // on.
        assert_eq!(stood(engine), (vec![vec![1.0, 0.0]], 1), "{wait_first}");
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let (waits, _) = place(-5, Some(behind));
        assert!(
            matches!(waits.map(|_| ()), Err(Unplaced::Held(_))),
            "one room, handed on once: {wait_first}"
        );
        // The first ticket's request lands on the worker that the request
        // put out left: both workers are full again. Its host gives it up,
        // and the ticket behind takes its turn there.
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

/// A pair of the contract's bands is told at zero where the arrival's queue
/// may put a request of the other band out, and no other pair is told
/// while nobody was put out.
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
        // The third listed request passes by the first worker's room, and
        // its route's rule places it on the second.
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
            // Its host gives the request up: one part of the host's is left
            // on the worker, which has room for the host again.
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

/// The engine of an admission over a pair's two pools, under entries that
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

/// Places one pair of the band `priority` over `sides` on the prefill and
/// the decode at `at`: the route's own rule admits those two alone, as
/// [`single_on`] names one worker.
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

#[test]
fn a_request_whose_placement_ended_is_put_out_by_nobody() {
    let engine = engine_of_two(4);
    let members = PublishedList::new(pool(2));
    let plain = |at, priority| single_on(engine, &members, at, priority, None);
    let first = plain(0, -100).expect("room");
    let (gone, wait) = engine.preemptible(|| plain(1, -100));
    let wait = wait.expect("a band under the queue is listed");
    // Its host gives the request up, and keeps the wait.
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
    // Two prefills of one send each, and two decodes of four.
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
        // Its host ends its call to the worker, and ends the placement.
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
    // Its host takes no ticket here: the drop of its wait gives the ticket
    // of the put-back up, so no turn books the room that the upkeep frees.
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
    // Its host says the end of the request it gave up, and the picker's
    // upkeep runs inside that word.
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
    // Its host says the end of the request it gave up, and the picker
    // tells the engine the snapshot inside that word.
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
    // Three arrivals with the right take tickets, and the first of them
    // puts the request placed last out.
    let one = held_back(place(-5, None).0);
    let two = held_back(place(-5, None).0);
    let three = held_back(place(-5, None).0);
    assert!(
        put_out(&second_wait).is_some(),
        "the request placed last is put out"
    );
    // One report a worker, sampled behind both sends: each worker states
    // its send itself from here, and the engine's count lets both go.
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
    // Its host says the end of the request it gave up. No part of that
    // request stands on its worker, so its end frees no worker.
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
/// on the thread that runs them. Two requests are placed, one on each
/// worker by name ([`single_on`]), and sent. An arrival with the right
/// finds no worker with room, takes a ticket and puts the request placed
/// last out. That request's host ends it, and the arrival is placed on its
/// ticket.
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
/// a request of it. Each such word wakes the two loops, each for one turn
/// at the most.
fn a_victim_ends(
    engine: &'static InProcess,
    members: &PublishedList,
    exact: bool,
    round: usize,
    stood: &Stood,
) {
    // One request of the band `priority`: on the worker at `at` where it
    // names one, and where its profile picks else.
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
    // A request of the band `priority` enters, on `ticket` where it holds
    // one: where it is held, it asks again until its turn has come.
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
    // The round's own pass: what the round before ended leaves the sums.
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
            enters(-5, None, Some(ticket)).0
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
/// Each loop takes one turn at the most for each step of the rounds, and
/// parks where none came ([`Stood::stepped`]): the steps that come while
/// it runs share its next turn. A lock of the engine goes to the thread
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
                    // One telling at the most for each step: no step, no turn.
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
                    // One pass at the most for each step, as the reports' loop
                    // tells.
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

#[tokio::test]
async fn a_room_that_no_ticket_takes_at_the_end_is_owed_to_the_upkeep() {
    let load_limits = json!({
        "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }], "reopen_at_percent": 90 }],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    // Three queues: -4 to -1, -10 to -5 (which may put out), and the rest.
    let queues = json!([
        { "priority": -1, "size": 4, "timeout_ms": 5000, "order": "first-fit", "starvation_threshold_ms": 4999 },
        { "priority": -5, "size": 4, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 4, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let engine = hosted(&queued(document, queues));
    let members = PublishedList::new(pool(1));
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
    // A larger request of the queue over that one stands first from here
    // on. Its queue states no right, so it puts nobody out.
    let large = held_back(place(-1, 60, None, false).0);
    assert_eq!(counted_out(engine), Some(1));

    // The request put out ends. The room it leaves does not hold the first
    // ticket's part, and no ticket passes that one: the room is owed.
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
/// runs short: each of its two workers holds two sends, and each of the
/// other pool's two holds eight. Each load limit lets a worker in again at
/// half its mark. So a worker of the short pool has no room from its second
/// pair on, and the end of one of the two gives it room again.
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

/// What the cases of a dispatched pair that is put out share. Four pairs of
/// the band -100 fill the short pool of `engine`
/// ([`engine_of_pairs_short_on`]), two on each worker of a side, each with
/// its prefill sent, and the pair placed last alone took its host's wait:
/// its end gives the second worker of the short pool room. Two arrivals of
/// the band -5 take a ticket each, and the first puts that pair out. It
/// answers the three pairs that run on, the pair put out with its wait, and
/// the two tickets, the first ahead.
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

/// The first ticket's turn came at a word of the pair put out. One worker
/// of the short pool has room and that one turn is out, so the ticket
/// behind waits on. The first ticket's pair is placed here, on the workers
/// that the pair put out left, ahead of any pass of the upkeep.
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

/// What stands behind the words of a dispatched pair that was put out: one
/// room went on, and no second. The first ticket's pair stands placed, and
/// the short pool is full again. Nothing is owed, and the ticket behind
/// waits on across a pass of the upkeep: a second room, handed on at a word
/// of the pair put out, would stand owed here. Then a pair whose host took
/// no wait ends. Its end restates no worker, so the ticket waits on until
/// the upkeep's pass. That pass reads one pair on the worker of the short
/// pool that the pair left: the worker has room, and the ticket behind
/// takes its turn by the order's own rule.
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

    // A pair whose host took no wait ends, whole, and the upkeep passes.
    drop(plain.pop());
    waits_on("an end that nobody put out restates no worker");
    engine.sweep(Instant::now());
    assert_eq!(
        engine.turn(behind).await,
        Turn::Now,
        "the pass reads one pair on that pair's worker: it has room"
    );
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
        waits_on("the release found no listing");
        engine.sweep(Instant::now());
        let placed = take_first_pair(engine, &sides, tickets);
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

    // The worker stands ready again: the pool counts two, and the pass
    // hands the owed room on.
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
