//! Owed wakes behind pair first decisions, decode calls, and unleased sends.

use std::{
    cell::Cell,
    future::Future,
    pin::Pin,
    rc::Rc,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    task::{Context, Poll, Wake, Waker},
};

use super::*;
use crate::{
    engine::{
        framework::admission::booked::{
            tests::{at_the_crossing, at_the_rejudge, released},
            DECODES,
        },
        records::worker_id,
    },
    tracking::{Placed, Placement},
};

fn two_decodes() -> (&'static InProcess, &'static Sides) {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    (hosted(&document), sides)
}

fn late_mark(
    engine: &'static InProcess,
    pool: usize,
    arrives: impl FnOnce() -> Option<Ticket> + 'static,
) -> Rc<Cell<Option<Ticket>>> {
    let release = move || {
        let document = engine.in_force();
        released(
            document.spec.engine().admitted().expect("an admission"),
            pool,
        );
    };
    at_the_crossing(move || at_the_crossing(release));
    let ticket = Rc::new(Cell::new(None));
    let filed = Rc::clone(&ticket);
    at_the_rejudge(move || filed.set(arrives()));
    ticket
}

#[test]
fn a_ticket_filed_under_an_unheld_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let unheld = request(0, 0, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&unheld).expect("unheld pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the unheld pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_step_go_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    // Held priority with attempt 1 enters `decided_holding` and takes `Step::Go`.
    let retry = request(-100, 1, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&retry).expect("retry pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the Step::Go pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_booked_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let pair = engine.place(&sides.request(false)).expect("booked pair");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the booked pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_decode_calls_issue_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let unheld = PlaceRequest {
        decode_again: true,
        ..request(0, 0, None, WorkerLists::Pair(sides.lists()))
    };
    let mut pair = engine.place(&unheld).expect("unheld pair passes");
    pair.sent(Side::Prefill);
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    pair.decode_again(&unheld).expect("decode call succeeds");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the decode call alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_waiting_on_decodes_has_its_turn_when_a_decode_call_unbooks_its_chosen_decode() {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes booked");
    let waits = engine.place(&sides.request(true)).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("both decodes full: {waits:?}");
    };
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "ticket waits for a decode"
    );
    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let pick_other = PlaceRequest {
        tried: &tried,
        ..sides.request(true)
    };
    second
        .decode_again(&pick_other)
        .expect("decode call picks the other decode");
    let expected = if first_is_zero {
        vec![2.0, 0.0]
    } else {
        vec![0.0, 2.0]
    };
    assert_eq!(
        stood(engine).0[1],
        expected,
        "chosen decode unbooked to zero"
    );
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "chosen decode reopened: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((first, second, third));
}

struct WakeProbe {
    engine: &'static InProcess,
    ticket: u64,
    wakes: AtomicUsize,
    unlocked: AtomicBool,
}

impl Wake for WakeProbe {
    fn wake(self: Arc<Self>) {
        self.wakes.fetch_add(1, SeqCst);
        let document = self.engine.in_force();
        let kept_locked = document
            .spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.kept_locked());
        if self.engine.tickets.file_locked() || kept_locked {
            self.unlocked.store(false, SeqCst);
            return;
        }
        let turned = self.engine.tickets.turned_for(self.ticket, MODEL, FIRST);
        let mut saw_limit = false;
        self.engine.admission_load_limits(|_| saw_limit = true);
        self.unlocked.store(turned && saw_limit, SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        Arc::clone(self).wake();
    }
}

struct PanicWaker;

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        panic!("waker fault");
    }

    fn wake_by_ref(self: &Arc<Self>) {
        panic!("waker fault");
    }
}

type TurnFut = Pin<Box<dyn Future<Output = Turn>>>;
type ParkedTurn = (Ticket, TurnFut, Arc<WakeProbe>);

fn beside_plain(load_limits: Value) -> (&'static InProcess, &'static PublishedList) {
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let mut plain = document.bindings[0].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    (hosted(&document), members)
}

fn plain_request<'a>(members: &'a PublishedList, tokens: Option<&'a [u32]>) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    }
}

fn admitted_request<'a>(
    members: &'a PublishedList,
    ticket: Option<Ticket>,
    tokens: Option<&'a [u32]>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
    }
}

fn park_with_probe(engine: &'static InProcess, ticket: Ticket) -> ParkedTurn {
    let probe = Arc::new(WakeProbe {
        engine,
        ticket: ticket.id,
        wakes: AtomicUsize::new(0),
        unlocked: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    let mut turn: TurnFut = Box::pin(engine.turn(ticket));
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    (ticket, turn, probe)
}

fn drop_on_second_crossing(first: Placement<'static>) {
    let mut first = Some(first);
    at_the_crossing(move || {
        let mut drop_it = first.take();
        at_the_crossing(move || {
            drop(drop_it.take());
        });
    });
}

#[tokio::test]
async fn an_unleased_send_drains_owed_wake_under_sent_requests() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    assert!(!engine.reads_in_flight());
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("first admitted booking");
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");
    assert!(plain.owes_events());

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    plain.sent(Side::Single);

    assert!(!engine.reads_in_flight());
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(SeqCst),
        1,
        "unleased send must wake the queued ticket once without a sweep"
    );
    assert!(
        probe.unlocked.load(SeqCst),
        "waker must run outside Tickets::file and Admitted::kept"
    );
    assert_eq!(stood(engine).1, 1, "one turn granted before sweep");
    engine.sweep(Instant::now());
    assert_eq!(probe.wakes.load(SeqCst), 1, "no double wake");
    assert_eq!(
        stood(engine).1,
        1,
        "sweep before redemption must not grant a duplicate turn"
    );

    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let resumed = engine
        .place(&admitted_request(members, Some(ticket), None))
        .expect("ticket takes its turn");
    assert_eq!(stood(engine).1, 0, "redemption clears the granted turn");
    drop((plain, resumed));
}

#[tokio::test]
async fn an_unleased_placed_guard_and_end_drain_owed_wakes_under_sent_uncached_tokens() {
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.uncached_tokens" }] },
            { "limit": 100, "metrics": [{ "name": "sent.requests" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    assert!(!engine.reads_in_flight());
    const TOKENS_600: [u32; 600] = [7_u32; 600];
    let tokens_500 = [5_u32; 500];
    let tokens_300 = [3_u32; 300];
    let first = engine
        .place(&admitted_request(members, None, Some(&TOKENS_600)))
        .expect("first admitted booking");
    let plain = engine
        .place(&plain_request(members, Some(&TOKENS_600)))
        .expect("plain unleased placement");
    let plain_placed = Placed::try_from(plain).expect("unleased single placed");

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let tokens_500 = [5_u32; 500];
        let Err(Unplaced::Held(ticket)) =
            engine.place(&admitted_request(members, None, Some(&tokens_500)))
        else {
            panic!("late uncached-token overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    let plain_guard = plain_placed.guard(None);

    assert!(!engine.reads_in_flight());
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(SeqCst),
        1,
        "unleased Placed::guard must wake the queued ticket once without a sweep"
    );
    assert!(
        probe.unlocked.load(SeqCst),
        "waker must run outside Tickets::file and Admitted::kept"
    );
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let mut admitted = engine
        .place(&admitted_request(members, Some(ticket), Some(&tokens_500)))
        .expect("woken ticket places");
    admitted.sent(Side::Single);

    let Err(Unplaced::Held(end_ticket)) =
        engine.place(&admitted_request(members, None, Some(&tokens_300)))
    else {
        panic!("600 plain + 500 admitted fills the 1000-token limit");
    };
    let (end_ticket, mut end_turn, end_probe) = park_with_probe(engine, end_ticket);
    assert_eq!(end_probe.wakes.load(SeqCst), 0);

    drop(plain_guard);

    assert_eq!(
        end_probe.wakes.load(SeqCst),
        1,
        "unleased send end must wake the queued ticket once without a sweep"
    );
    assert!(
        end_probe.unlocked.load(SeqCst),
        "send-end waker must run outside Tickets::file and Admitted::kept"
    );
    let end_waker = Waker::from(Arc::clone(&end_probe));
    let mut end_cx = Context::from_waker(&end_waker);
    assert_eq!(end_turn.as_mut().poll(&mut end_cx), Poll::Ready(Turn::Now));
    let after_end = engine
        .place(&admitted_request(
            members,
            Some(end_ticket),
            Some(&tokens_300),
        ))
        .expect("ticket places after unleased end");
    drop((admitted, after_end));
}

#[tokio::test]
async fn an_unleased_send_and_end_catch_panicking_wakers() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("first admitted booking");
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<(Ticket, TurnFut)>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        let waker = Waker::from(Arc::new(PanicWaker));
        let mut cx = Context::from_waker(&waker);
        let mut turn: TurnFut = Box::pin(engine.turn(ticket));
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        slot.set(Some((ticket, turn)));
    });

    plain.sent(Side::Single);
    assert_eq!(engine.unheard(), 1, "panicking waker in sent is caught");
    let (ticket, mut turn) = parked.take().expect("ticket was filed");
    let mut noop = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));

    let mut second = engine
        .place(&admitted_request(members, Some(ticket), None))
        .expect("second admitted placement");
    second.sent(Side::Single);
    let Err(Unplaced::Held(end_ticket)) = engine.place(&admitted_request(members, None, None))
    else {
        panic!("two flying sends must hold the third arrival");
    };
    let waker = Waker::from(Arc::new(PanicWaker));
    let mut cx = Context::from_waker(&waker);
    let mut end_turn = Box::pin(engine.turn(end_ticket));
    assert!(matches!(end_turn.as_mut().poll(&mut cx), Poll::Pending));

    drop(plain);
    assert_eq!(
        engine.unheard(),
        2,
        "panicking waker in sent_ended drop is caught without unwinding"
    );
    assert_eq!(end_turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));
    drop(second);
}

#[tokio::test]
async fn an_unleased_send_still_drains_owed_wake_after_a_later_admission_panics() {
    let batch_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let mut document = holding(stock("round_robin"), 1, batch_limits, 8);
    let other_admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("other admission");
    document
        .admissions
        .insert("other".to_owned(), other_admission);
    let mut other_binding = document.bindings[0].clone();
    "other".clone_into(&mut other_binding.matcher.model);
    other_binding.admission = Some("other".to_owned());
    document.bindings.insert(0, other_binding);
    let mut plain = document.bindings[1].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);

    let engine = hosted(&document);
    let workers = pool(1);
    let members: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::clone(&workers))));
    let other_members = PublishedList::new(workers);
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("join shared worker into batch");
    let other_seed = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("other", WorkerLists::Single(other_members.lent()))
    };
    drop(
        engine
            .place(&other_seed)
            .expect("join shared worker into other"),
    );
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");

    let mut first = Some(first);
    at_the_crossing(move || {
        let mut drop_it = first.take();
        at_the_crossing(move || {
            drop(drop_it.take());
            at_the_crossing(|| panic!("second admission fault"));
        });
    });
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    plain.sent(Side::Single);

    assert_eq!(engine.unheard(), 1, "second admission panic is caught");
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(SeqCst),
        1,
        "owed wake from earlier admission still drains after panic"
    );
    assert!(probe.unlocked.load(SeqCst));
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&admitted_request(members, Some(ticket), None))
            .expect("places"),
    );
    drop((plain, other_members));
}

#[test]
fn reentrant_admission_waker_does_not_deadlock_first_unleased_guard() {
    use std::{sync::mpsc, thread, time::Duration};

    use crate::tracking::RequestEnd;

    struct ReentrantWaker {
        placed: Arc<Placed>,
        woke: AtomicUsize,
        end_non_empty: AtomicBool,
    }

    impl Wake for ReentrantWaker {
        fn wake(self: Arc<Self>) {
            self.woke.fetch_add(1, SeqCst);
            let extra = self.placed.guard(None);
            let end = self.placed.end_of(|| RequestEnd::of(&extra));
            self.end_non_empty.store(!end.is_empty(), SeqCst);
            drop((end, extra));
        }

        fn wake_by_ref(self: &Arc<Self>) {
            Arc::clone(self).wake();
        }
    }

    for keeping_end in [false, true] {
        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("runtime");
            rt.block_on(async move {
                let load_limits = json!({
                    "single": [
                        { "limit": 1000, "metrics": [{ "name": "sent.uncached_tokens" }] },
                        { "limit": 100, "metrics": [{ "name": "sent.requests" }] },
                    ],
                });
                let mut document = holding(stock("power_of_two"), 1, load_limits, 8);
                let mut plain = document.bindings[0].clone();
                plain.admission = None;
                "plain".clone_into(&mut plain.matcher.model);
                document.bindings.insert(0, plain);
                let members: &'static PublishedList =
                    Box::leak(Box::new(PublishedList::new(pool(1))));
                let engine = hosted(&document);
                assert!(!engine.reads_in_flight());
                assert!(engine.counts_ended());

                const TOKENS_600: [u32; 600] = [7_u32; 600];
                let tokens_500 = [5_u32; 500];
                let first = engine
                    .place(&admitted_request(members, None, Some(&TOKENS_600)))
                    .expect("first admitted booking");
                let plain = engine
                    .place(&plain_request(members, Some(&TOKENS_600)))
                    .expect("plain unleased placement");
                let plain_placed = Arc::new(Placed::try_from(plain).expect("unleased single"));

                let reentrant = Arc::new(ReentrantWaker {
                    placed: Arc::clone(&plain_placed),
                    woke: AtomicUsize::new(0),
                    end_non_empty: AtomicBool::new(false),
                });
                let parked: Rc<Cell<Option<(Ticket, TurnFut)>>> = Rc::new(Cell::new(None));
                let slot = Rc::clone(&parked);
                let waker_for_rejudge = Arc::clone(&reentrant);
                drop_on_second_crossing(first);
                at_the_rejudge(move || {
                    let Err(Unplaced::Held(ticket)) =
                        engine.place(&admitted_request(members, None, Some(&tokens_500)))
                    else {
                        panic!("late uncached-token overload mark must hold the arrival");
                    };
                    let waker = Waker::from(waker_for_rejudge);
                    let mut cx = Context::from_waker(&waker);
                    let mut turn: TurnFut = Box::pin(engine.turn(ticket));
                    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
                    slot.set(Some((ticket, turn)));
                });

                let primary = if keeping_end {
                    plain_placed.guard_keeping_end(None)
                } else {
                    plain_placed.guard(None)
                };

                assert_eq!(
                    reentrant.woke.load(SeqCst),
                    1,
                    "keeping_end={keeping_end}: reentrant waker must run synchronously"
                );
                assert!(
                    reentrant.end_non_empty.load(SeqCst),
                    "keeping_end={keeping_end}: reentrant end_of must observe published SENT"
                );
                assert_eq!(
                    plain_placed.worker().load(),
                    1,
                    "keeping_end={keeping_end}: extra guard dropped cleanly inside waker"
                );
                if keeping_end {
                    assert!(
                        !RequestEnd::of(&primary).is_empty(),
                        "primary guard_keeping_end must retain its shared credit handle"
                    );
                }
                drop((primary, parked.take(), plain_placed));
                let _ = tx.send(());
            });
        });
        rx.recv_timeout(Duration::from_secs(2))
            .unwrap_or_else(|_| {
                panic!(
                    "keeping_end={keeping_end}: first unleased guard deadlocked on reentrant admission waker"
                )
            });
        handle.join().expect("reentrant waker thread finished");
    }
}
