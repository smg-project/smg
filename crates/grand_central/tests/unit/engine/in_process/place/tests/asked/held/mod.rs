use serde_json::json;

use super::*;
use crate::{
    document::spec::{Admission, Bounds, TenantSpec},
    engine::{
        decision::{LimitAmount, ADMISSION, ADMISSION_CLOSED},
        framework::admission::edges::tests::logged,
        in_process::sheds::tests::rows as shed_rows,
        Refusal, RequestHold,
    },
    service::proto::controller_frame,
    tracking::lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
};

mod asked_again;
mod given_up;
mod kept_asks;
mod no_answer;
mod own_bands;
mod own_counts;
mod own_ticket;
mod pauses;
mod refusal_block;
mod resized;
mod room;
mod turn_wakes;
mod waits;
mod would_refuse;

/// Controller ticket from term 3.
const TICKET: u64 = (3 << 32) | 1;
const LEFT: Duration = Duration::from_secs(30);
/// The local scheduler's fixed retry hint in seconds.
const HINT: u16 = 7;
const TICK: Duration = Duration::from_millis(5);
const TOP: i32 = 9;

fn holding(own: bool) -> InProcess {
    if own {
        return holds(admitting());
    }
    holds(PolicySpec::preset("round_robin").expect("a built-in preset"))
}

/// The tenant cap allows one priority above the last queue to pass unchanged.
fn admitting() -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.tenants.insert(
        "*".to_owned(),
        TenantSpec {
            max_priority: Some(TOP + 1),
            ..TenantSpec::default()
        },
    );
    let written = json!({
        "load_limits": { "single": [{ "limit": 64, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": HINT, "max": HINT },
            "queues": [{ "priority": TOP, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn holds(mut document: PolicySpec) -> InProcess {
    document.generation = 1;
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

fn queued_for(ticket: u64, left: Duration) -> Answer {
    Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue {
            ticket,
            max_wait_micros: u32::try_from(left.as_micros()).expect("a wait in range"),
        })),
        ..proto::Decision::default()
    })
}

fn queued(ticket: u64) -> Answer {
    queued_for(ticket, LEFT)
}

fn shed_at_the_cap() -> Answer {
    let shed = proto::Shed {
        reason: proto::ShedReason::FlowLimit.into(),
        emptied_by: ADMISSION.to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    })
}

pub(super) fn given_up(ticket: u64, reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::Ticket(ticket)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    })
}

async fn turned(host: &Host, peer: &Peer, tickets: &[u64]) {
    let term = host.link.term_floor() + 1;
    let turns = proto::Turns {
        tickets: tickets.to_vec(),
    };
    peer.controller(term, Some(controller_frame::Frame::Turns(turns)));
    let read = async {
        while host.link.term_floor() < term {
            tokio::task::yield_now().await;
        }
    };
    timeout(PATIENCE, read).await.expect("the reader took it");
}

/// Pass a term above the link's floor: one it already reached confirms nothing.
async fn read_to(host: &Host, term: u64) {
    let read = async {
        while host.link.term_floor() < term {
            tokio::task::yield_now().await;
        }
    };
    timeout(PATIENCE, read).await.expect("the reader took it");
}

async fn held(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>, told: Answer) -> Ticket {
    let (_, asked) = host.asked(peer, request, told).await;
    assert!(asked.refused(), "a queue is the request's answer");
    let answered = asked.place(request).map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host holds requests: {answered:?}");
    };
    ticket
}

fn kept_by(answered: Result<Placement<'_>, Unplaced>) -> Ticket {
    let answered = answered.map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the request keeps its ticket: {answered:?}");
    };
    ticket
}

/// Release even after a pick. The controller may have answered without reading the ticket.
#[tokio::test(start_paused = true)]
async fn a_host_that_holds_waits_on_its_controllers_ticket_and_asks_again_with_it() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (first, asked) = host
        .asked_beside(&mut peer, &request, queued(TICKET), None)
        .await;
    assert_eq!(first.ticket, None, "a new arrival states no ticket");
    let answered = asked.place(&request).map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host holds requests: {answered:?}");
    };
    assert_eq!((ticket.id, ticket.max_wait_micros), (TICKET, 30_000_000));

    let mut turn = pin!(host.engine.turn(ticket));
    assert!(poll(turn.as_mut()).is_pending(), "no turn was told");
    turned(&host, &peer, &[TICKET + 1]).await;
    assert!(poll(turn.as_mut()).is_pending(), "another ticket's turn");
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(turn.await, Turn::Now);

    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (second, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(second.ticket, Some(TICKET), "the ask is the ticket's");
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert!(silent(&mut peer), "the ticket is given up once");
    assert!(
        host.engine.asked_waiter(TICKET).is_none(),
        "on file no more"
    );
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);
}

/// Turns and answers use separate streams. Unused turns expire at the controller's `DISPATCH_TTL`.
#[tokio::test(start_paused = true)]
async fn a_turn_told_ahead_of_its_answer_is_kept_for_the_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    turned(&host, &peer, &[TICKET]).await;
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn was told first");

    let (stale, fresh) = (TICKET + 1, TICKET + 2);
    turned(&host, &peer, &[stale]).await;
    tokio::time::advance(DISPATCH_TTL).await;
    turned(&host, &peer, &[fresh]).await;
    let ticket = held(&host, &mut peer, &request, queued(stale)).await;
    assert!(
        poll(pin!(host.engine.turn(ticket))).is_pending(),
        "a turn past the deadline is kept no more"
    );
    let ticket = held(&host, &mut peer, &request, queued(fresh)).await;
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now));
}

#[tokio::test(start_paused = true)]
async fn a_host_that_holds_no_request_gives_its_controllers_ticket_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let request = host.request();
    let told = queued(TICKET);
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    assert!(
        !sent.holds_requests,
        "the ask says that its host holds none"
    );
    assert_eq!(asked.place(&request).err(), Some(Unplaced::Queued));
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));

    let (_, asked) = host.asked(&mut peer, &request, queued(0)).await;
    assert_eq!(asked.place(&request).err(), Some(Unplaced::Queued));
    assert!(silent(&mut peer), "no ticket bears the number 0");
}

/// Only client departure gets `ClientGone`. Dropping even an unpolled wait abandons the ticket.
#[tokio::test(start_paused = true)]
async fn a_ticket_given_up_is_said_to_its_controller_once() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET, Reason::ClientGone)
    );
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    assert!(silent(&mut peer), "a second call gives nothing up");

    let other = TICKET + 1;
    let ticket = held(&host, &mut peer, &request, queued(other)).await;
    host.engine.give_up(ticket, ReleaseReason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_up(other, Reason::Abandoned));

    let dropped = TICKET + 2;
    let ticket = held(&host, &mut peer, &request, queued(dropped)).await;
    {
        let mut turn = pin!(host.engine.turn(ticket));
        assert!(poll(turn.as_mut()).is_pending(), "it waits");
    }
    assert_eq!(
        report(&mut peer).await,
        given_up(dropped, Reason::Abandoned)
    );

    let unpolled = TICKET + 3;
    let ticket = held(&host, &mut peer, &request, queued(unpolled)).await;
    drop(host.engine.turn(ticket));
    assert_eq!(
        report(&mut peer).await,
        given_up(unpolled, Reason::Abandoned)
    );
}

/// On host timeout use the bound admission's retry range, or one second without an admission.
/// The word to the controller is `Expired`: only this reason tells it that the wait ran out.
#[tokio::test(start_paused = true)]
async fn a_ticket_past_its_longest_wait_is_refused_and_given_up() {
    for (own, hint) in [(true, HINT), (false, 1)] {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(own), 2, &peer);
        let request = host.request();
        let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
        let waited = Turn::Waited {
            retry_after_secs: hint,
        };
        assert_eq!(host.engine.turn(ticket).await, waited);
        assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Expired));
    }
}

#[tokio::test(start_paused = true)]
async fn a_queue_under_another_number_waits_no_longer_than_the_first() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let first = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let longer = queued_for(TICKET + 1, 4 * LEFT);
    let second = held(&host, &mut peer, &again, longer).await;
    assert_eq!(second.id, TICKET + 1);
    assert!(silent(&mut peer), "its controller's answer ended the first");

    let began = tokio::time::Instant::now();
    let ended = host.engine.turn(second).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < 2 * LEFT, "the first ticket's wait");
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET + 1, Reason::Expired)
    );
    assert_eq!(host.engine.turn(first).await, Turn::Now, "on file no more");
}

/// The controller may shed before checking the hold, leaving the turn's reserved room occupied.
#[tokio::test(start_paused = true)]
async fn a_shed_answered_to_a_stated_ticket_gives_it_up_by_name() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let told = shed_at_the_cap();
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    let answer = Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: 3,
        side: None,
    };
    assert_eq!(asked.place(&again).err(), Some(answer));
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert!(
        host.engine.asked_waiter(TICKET).is_none(),
        "on file no more"
    );
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);
}

#[tokio::test(start_paused = true)]
async fn a_queue_the_hosts_engine_declines_is_given_up_with_the_stated_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let pair = PairHost::of(holds(presets.expect("presets")), 2, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let open = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let stating = |three, ticket| PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let turned = EncodeLists {
        facts: &[HANDS; 3],
        ..open
    };
    let own = host.engine.place(&stating(turned, None)).err();
    assert!(own.is_some(), "the engine declines the column");
    for (first, answered) in [(TICKET, TICKET), (TICKET + 1, TICKET + 2)] {
        let ticket = held(host, &mut peer, &stating(open, None), queued(first)).await;
        let again = stating(open, Some(ticket));
        let told = queued(answered);
        let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
        assert_eq!(sent.ticket, Some(first), "the ask is the ticket's");
        let declined = stating(turned, Some(ticket));
        assert_eq!(asked.place(&declined).err(), own, "queue {answered}");
        assert_eq!(
            report(&mut peer).await,
            given_up(answered, Reason::Abandoned)
        );
        assert!(silent(&mut peer), "one word: the queue's");
        assert!(host.engine.asked_waiter(first).is_none(), "on file no more");
    }
    // Set both the host ID bit and the local ticket bit.
    let own_kind = queued(LeaseId::OWN | (1 << 62) | 7);
    let fits = stating(open, None);
    let (_, asked) = host.asked_beside(&mut peer, &fits, own_kind, None).await;
    assert_eq!(asked.place(&stating(turned, None)).err(), own);
    assert!(silent(&mut peer), "no controller minted that number");
}

/// The link remembers recent releases so a crossing turn cannot wake a later reuse of that ID.
#[tokio::test(start_paused = true)]
async fn a_turn_of_a_ticket_the_host_let_go_is_kept_for_nobody() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET, Reason::ClientGone)
    );
    turned(&host, &peer, &[TICKET]).await;
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    assert!(
        poll(pin!(host.engine.turn(ticket))).is_pending(),
        "the late turn was kept for nobody"
    );
}

#[tokio::test(start_paused = true)]
async fn a_turn_of_a_ticket_given_up_unfiled_takes_no_place() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let request = host.request();
    let (crossed, early) = (TICKET, TICKET + 1);
    turned(&host, &peer, &[early]).await;
    for ticket in [crossed, early] {
        let (_, asked) = host.asked(&mut peer, &request, queued(ticket)).await;
        assert_eq!(asked.place(&request).err(), Some(Unplaced::Queued));
        assert_eq!(report(&mut peer).await, given_up(ticket, Reason::Abandoned));
    }
    turned(&host, &peer, &[crossed]).await;
    let others: Vec<u64> = (TICKET + 2..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    assert!(host.link.stands(), "neither turn took a place");
}

/// Overflow ends the session so turns still outstanding can be announced again on the next one.
#[tokio::test(start_paused = true)]
async fn a_turn_the_link_has_no_room_to_keep_ends_its_session() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let kept: Vec<u64> = (TICKET..).take(1_024).collect();
    turned(&host, &peer, &kept).await;
    assert!(host.link.stands(), "the link keeps that many");
    turned(&host, &peer, &[TICKET + 1_024]).await;
    assert!(!host.link.stands(), "one more ends the session");
    let why = host.link.ended();
    assert!(
        matches!(why.as_deref(), Some(Error::FrameQueueFull)),
        "{why:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_queue_of_no_controllers_number_leaves_the_stated_ticket_to_the_upkeep() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    for number in [0, LeaseId::OWN | 1] {
        let told = queued(number);
        let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
        assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
        assert_eq!(asked.place(&again).err(), Some(Unplaced::Queued));
        assert!(
            host.engine.asked_waiter(TICKET).is_some(),
            "the stated ticket stays on file"
        );
        assert!(silent(&mut peer), "no word is said of it");
    }
    let behind = Instant::now() + LEFT + DISPATCH_TTL + Duration::from_secs(1);
    host.engine.asked_swept(behind);
    assert_eq!(host.engine.turn(ticket).await, Turn::Now, "on file no more");
    assert!(silent(&mut peer), "the upkeep says no word");
}

#[tokio::test(start_paused = true)]
async fn the_close_ends_a_controllers_ticket_and_gives_it_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let waits = held(&host, &mut peer, &request, queued(TICKET)).await;
    let left = held(&host, &mut peer, &request, queued(TICKET + 3)).await;
    let at_turn = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
    turned(&host, &peer, &[TICKET + 1]).await;
    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=2"), "a controller's tickets: {line}");
    let said = [report(&mut peer).await, report(&mut peer).await];
    for ended in [TICKET, TICKET + 3] {
        let gone = given_up(ended, Reason::Abandoned);
        assert!(said.contains(&gone), "{ended}: {said:?}");
    }
    let closed = Turn::Closed {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(waits).await, closed);
    host.engine.give_up(left, ReleaseReason::ClientGone);
    assert_eq!(host.engine.turn(at_turn).await, Turn::Now);
    assert!(silent(&mut peer), "a ticket at its turn stands");
    assert!(shed_rows(host.engine).is_empty(), "an ended ticket");

    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET + 2)).await;
    let declined = Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: ADMISSION_CLOSED,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&request).err(), Some(declined));
    let shed = r#"smg_policy_sheds_total{reason="policy-declined",name="admission-closed"} 1"#;
    assert_eq!(shed_rows(host.engine), [shed]);
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET + 2, Reason::Abandoned)
    );
}

#[tokio::test(start_paused = true)]
async fn a_panicking_follower_waker_in_asked_closed_does_not_strand_releases_wakes_or_minted_accounting(
) {
    use std::{
        future::Future,
        panic::{catch_unwind, AssertUnwindSafe},
        pin::pin,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        task::{Context, Poll, Wake, Waker},
    };

    struct CountedPanicWaker(Arc<AtomicUsize>);

    impl Wake for CountedPanicWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            match self.0.fetch_add(1, Ordering::SeqCst) {
                0 => panic!("first follower waker"),
                1 => panic!("second follower waker"),
                _ => {}
            }
        }
    }

    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
    let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
    let t3 = held(&host, &mut peer, &request, queued(TICKET + 2)).await;
    let own = own_ticket(&host, &mut peer, &request).await;

    let calls = Arc::new(AtomicUsize::new(0));
    let waker = Waker::from(Arc::new(CountedPanicWaker(Arc::clone(&calls))));
    let mut cx = Context::from_waker(&waker);
    let mut f1 = pin!(host.engine.turn(t1));
    let mut f2 = pin!(host.engine.turn(t2));
    let mut f3 = pin!(host.engine.turn(t3));
    let mut f4 = pin!(host.engine.turn(own));
    assert!(f1.as_mut().poll(&mut cx).is_pending());
    assert!(f2.as_mut().poll(&mut cx).is_pending());
    assert!(f3.as_mut().poll(&mut cx).is_pending());
    assert!(f4.as_mut().poll(&mut cx).is_pending());

    let err = catch_unwind(AssertUnwindSafe(|| host.engine.close_admission()))
        .expect_err("first waker panic must resume");
    assert_eq!(err.downcast_ref::<&str>(), Some(&"first follower waker"));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        4,
        "every closed waiter must be notified without stranding or aborting"
    );

    let said = [
        report(&mut peer).await,
        report(&mut peer).await,
        report(&mut peer).await,
    ];
    for id in [TICKET, TICKET + 1, TICKET + 2] {
        let gone = given_up(id, Reason::Abandoned);
        assert!(
            said.contains(&gone),
            "ticket {id} must be released: {said:?}"
        );
    }

    let mut page = String::new();
    host.engine.render_series(&mut page);
    assert!(
        page.contains(
            r#"smg_policy_admission_tickets_total{admission="batch",band="0",end="closed"} 1"#
        ),
        "minted ticket accounting must complete before notifying waiters: {page}"
    );
    for fut in [
        f1.as_mut().poll(&mut cx),
        f2.as_mut().poll(&mut cx),
        f3.as_mut().poll(&mut cx),
        f4.as_mut().poll(&mut cx),
    ] {
        assert!(matches!(fut, Poll::Ready(Turn::Closed { .. })));
    }
}

#[tokio::test]
async fn asked_closed_synchronous_waker_reenters_asked_file_without_deadlocking() {
    use std::{
        future::Future,
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc, Arc,
        },
        task::{Context, Poll, Wake, Waker},
        thread,
    };

    use tokio::runtime::Handle;

    struct ReenterAsked {
        engine: &'static InProcess,
        other: Ticket,
        woke: AtomicBool,
    }

    impl Wake for ReenterAsked {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            self.engine.give_up(self.other, ReleaseReason::ClientGone);
        }
    }

    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
    let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;

    let engine = host.engine;
    let rt = Handle::current();
    let (tx, rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        let _enter = rt.enter();
        let reenter = Arc::new(ReenterAsked {
            engine,
            other: t2,
            woke: AtomicBool::new(false),
        });
        let waker = Waker::from(Arc::clone(&reenter));
        let mut cx = Context::from_waker(&waker);
        let mut f1 = pin!(engine.turn(t1));
        assert!(f1.as_mut().poll(&mut cx).is_pending());

        engine.close_admission();
        assert!(
            reenter.woke.load(Ordering::SeqCst),
            "asked_closed waker ran"
        );
        assert!(matches!(
            f1.as_mut().poll(&mut cx),
            Poll::Ready(Turn::Closed { .. })
        ));
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(60)).expect(
        "asked_closed must not deadlock when a synchronous waker re-enters AskedTickets::file",
    );
    worker.join().expect("worker thread exits cleanly");

    let said = [report(&mut peer).await, report(&mut peer).await];
    for id in [TICKET, TICKET + 1] {
        let gone = given_up(id, Reason::Abandoned);
        assert!(said.contains(&gone), "{id}: {said:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_close_is_said_where_it_ends_a_controllers_ticket_alone() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let _waits = held(&host, &mut peer, &request, queued(TICKET)).await;
    let line = logged(|| host.engine.close_admission());
    for word in ["the admission step closed", "refused=1"] {
        assert!(line.contains(word), "{word}: {line}");
    }
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert_eq!(logged(|| host.engine.close_admission()), "");
    assert!(silent(&mut peer), "a later close says no word");
}

/// Brings the paused clock up to the real one, which the engine's deadlines are on: a wait read on a
/// clock that is behind is longer by what a busy machine took.
async fn catch_up() {
    let paused = tokio::time::Instant::now().into_std();
    tokio::time::advance(Instant::now().saturating_duration_since(paused)).await;
}

/// Where the paused clock stands at the turn.
async fn turned_at(host: &Host, ticket: Ticket) -> Instant {
    assert_eq!(host.engine.turn(ticket).await, Turn::Now, "it asks again");
    tokio::time::Instant::now().into_std()
}

async fn asks_again_a_second_on(host: &Host, kept: Ticket) {
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now);
    let (waited, second) = (began.elapsed(), Duration::from_secs(1));
    let hint = Duration::from_secs(HINT.into());
    assert!(WAIT < second && second < hint, "the three are told apart");
    assert!((second..hint).contains(&waited), "a second on: {waited:?}");
}

#[tokio::test(start_paused = true)]
async fn a_ticket_no_later_ask_would_mend_is_given_up_and_the_host_decides() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    {
        let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
        let again = PlaceRequest {
            ticket: Some(ticket),
            ..host.request()
        };
        let unasked = host
            .engine
            .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
        let asked = unasked.await;
        assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
        let placement = asked.place(&again).expect("the host's engine decides");
        assert!(host.decided_itself(&placement));
        assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    }
    assert!(silent(&mut peer), "a placement let go tells nothing");

    let unasked = TICKET + 2;
    {
        let ticket = held(&host, &mut peer, &host.request(), queued(unasked)).await;
        let again = PlaceRequest {
            ticket: Some(ticket),
            ..host.request()
        };
        peer.end_session().await;
        let asked = host
            .engine
            .place_asked(&host.link, &host.objects, &again, Duration::ZERO)
            .await;
        assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
        let placement = asked.place(&again).expect("the host's engine decides");
        assert!(host.decided_itself(&placement));
        assert!(
            host.engine.asked_waiter(unasked).is_none(),
            "on file no more"
        );
    }
    drop(peer.redial_speaking(8, 3));
    peer.read_hello().await;
    assert_eq!(
        report(&mut peer).await,
        given_up(unasked, Reason::Abandoned)
    );

    let other = TICKET + 1;
    let ticket = held(&host, &mut peer, &host.request(), queued(other)).await;
    turned(&host, &peer, &[other]).await;
    host.engine.close_admission();
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    let placement = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, given_up(other, Reason::Abandoned));
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_a_controllers_ticket_over_a_session_that_takes_one() {
    let stated = |protocol: u32, id: u64| async move {
        let mut peer = Peer::speaking(8, protocol);
        peer.read_hello().await;
        let host = Host::new(2, &peer);
        let ticket = Ticket {
            id,
            max_wait_micros: 1,
        };
        let request = PlaceRequest {
            ticket: Some(ticket),
            ..host.request()
        };
        host.frame(&mut peer, &request).ticket
    };
    assert_eq!(stated(3, TICKET).await, Some(TICKET));
    assert_eq!(stated(2, TICKET).await, None, "an older session");
    assert_eq!(stated(3, LeaseId::OWN | 1).await, None, "the host's own");
}

#[tokio::test(start_paused = true)]
async fn each_ask_says_whether_its_host_holds_requests() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let holds = Host::of(holding(false), 2, &peer);
    assert!(holds.frame(&mut peer, &holds.request()).holds_requests);

    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let none = Host::new(2, &peer);
    assert!(!none.frame(&mut peer, &none.request()).holds_requests);
}

#[tokio::test(start_paused = true)]
async fn a_controllers_shed_at_an_admissions_cap_reads_its_name() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let told = shed_at_the_cap();
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let answer = Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: 3,
        side: None,
    };
    assert_eq!(asked.place(&host.request()).err(), Some(answer));
    assert!(shed_rows(host.engine).is_empty(), "the controller's shed");
}

/// Upkeep sends no release. Both sides use the same cutoff, one `DISPATCH_TTL` past the wait.
#[tokio::test(start_paused = true)]
async fn the_upkeep_drops_a_ticket_nobody_waited_on() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let waited = Instant::now() + LEFT;
    host.engine.asked_swept(waited);
    assert!(
        host.engine.asked_waiter(TICKET).is_some(),
        "it stands until the deadline behind its wait"
    );
    host.engine
        .asked_swept(waited + DISPATCH_TTL + Duration::from_secs(1));
    assert_eq!(host.engine.turn(ticket).await, Turn::Now, "on file no more");
    assert!(silent(&mut peer), "no word is said of it");
}

async fn unanswered<'a>(
    host: &Host,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    let busy = Answer::Busy(proto::Busy::default());
    let (sent, asked) = host.asked_beside(peer, request, busy, None).await;
    assert_eq!(
        sent.ticket, None,
        "a ticket of the host's own crosses no wire"
    );
    asked.place(request)
}

async fn own_ticket(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let answered = unanswered(host, peer, request).await.map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host's own document holds the band: {answered:?}");
    };
    assert_ne!(ticket.id & LeaseId::OWN, 0, "a number of the host's own");
    ticket
}
