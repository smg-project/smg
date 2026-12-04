//! The cases of a request its controller holds. They cover the queue
//! ticket a host that holds requests is answered, and the turn its session
//! tells. They cover the ask that states the ticket, and each way the
//! ticket ends at the host. They cover the ask made again with no turn
//! told: at a session that stands, and behind an ask with no answer. They
//! cover the pause of an ask that named no time, and a turn told between
//! two waits. They cover the wait of an ask that states a ticket, and the
//! ticket of a queue that nobody places. They cover the hold a host lends
//! its asks, which keeps a ticket that an ask's answer bears again. They
//! cover the host's own ticket too, which a request of a held band waits
//! on where its first ask gets no answer.

use serde_json::json;

use super::*;
use crate::{
    document::spec::{Admission, BindingAdmission},
    engine::{
        decision::{ADMISSION, ADMISSION_CLOSED},
        framework::admission::edges::tests::logged,
        RequestHold,
    },
    service::proto::controller_frame,
    tracking::lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
};

/// The number a case's controller queues its request under: one of the
/// term 3, as a controller mints them.
const TICKET: u64 = (3 << 32) | 1;
/// The wait a queue states is left.
const LEFT: Duration = Duration::from_secs(30);
/// The one second the host's own admission draws a refusal's hint from.
const HINT: u16 = 7;
/// The highest band the host's own admission holds.
const TOP: i32 = 9;

/// An engine whose host said that it holds requests, which decides by
/// turns where it decides itself. With `own` its document names an
/// admission for the model, whose retry range is the one second [`HINT`].
fn holding(own: bool) -> InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    if own {
        let written = json!({
            "enabled": true,
            "mode": "enforce",
            "priority": { "max": TOP },
            "lines": [{ "used": { "sent.requests": 1 }, "capacity": 64 }],
            "queue_timeout_ms": 1000,
            "queue_size": 8,
            "retry_after_s": { "min": HINT, "max": HINT },
        });
        let admission: Admission = serde_json::from_value(written).expect("an admission");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    }
    holds(document)
}

/// An engine of `document` whose host said that it holds requests.
fn holds(mut document: PolicySpec) -> InProcess {
    document.generation = 1;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

/// A controller's queue under the ticket `ticket`, with `left` to wait.
fn queued_for(ticket: u64, left: Duration) -> Answer {
    Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue {
            ticket,
            max_wait_micros: u32::try_from(left.as_micros()).expect("a wait in range"),
        })),
        ..proto::Decision::default()
    })
}

/// A controller's queue under the ticket `ticket`, with [`LEFT`] to wait.
fn queued(ticket: u64) -> Answer {
    queued_for(ticket, LEFT)
}

/// A controller's shed at an admission's cap, with a retry hint of three
/// seconds.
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

/// The word that gives the ticket `ticket` up, under `reason`.
pub(super) fn given_up(ticket: u64, reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::Ticket(ticket)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    })
}

/// Tells the turn of `tickets` on the host's session, and returns once
/// the link's reader took the frame. The frame states a term above the
/// link's floor, which the reader raises.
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

/// Returns once the link's reader took a frame that states `term`, a term
/// above the link's floor.
async fn read_to(host: &Host, term: u64) {
    let read = async {
        while host.link.term_floor() < term {
            tokio::task::yield_now().await;
        }
    };
    timeout(PATIENCE, read).await.expect("the reader took it");
}

/// The ticket the host is answered for `request`, which its controller
/// queues under `told`.
async fn held(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>, told: Answer) -> Ticket {
    let (_, asked) = host.asked(peer, request, told).await;
    assert!(asked.refused(), "a queue is the request's answer");
    let answered = asked.place(request).map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host holds requests: {answered:?}");
    };
    ticket
}

/// The ticket a request keeps, where `answered` is the second half of an
/// ask that stated it and had no answer.
fn kept_by(answered: Result<Placement<'_>, Unplaced>) -> Ticket {
    let answered = answered.map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the request keeps its ticket: {answered:?}");
    };
    ticket
}

/// A host that holds requests is answered its controller's ticket, with
/// the wait the queue states. The wait for its turn ends at the word of
/// the controller. The ask that follows states the ticket, and its pick
/// is placed. That answer ended the ticket: the host keeps it on file no
/// more and gives it up by name, once. Its controller may have answered
/// on a road that reads no ticket, and the word ends the ticket there.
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

/// A turn can reach the host ahead of the answer that queues its request:
/// the two cross on streams of their own. The link keeps such a turn for
/// the ticket that files behind it. It keeps it for a lease's dispatch
/// deadline and no longer: its controller ends a turn nobody takes up by
/// then.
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

/// A host that holds no request says so at its ask. Where its controller
/// answers it a ticket all the same, it gives the ticket up by name and
/// reads the queue as it did. So the controller's order waits on no
/// ticket that nobody holds. A queue that names no ticket gives nothing
/// up.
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

/// A host gives its controller's ticket up by name, once: under the
/// reason of a client that left, and as abandoned under any other. A wait
/// dropped ahead of its end gives the ticket up too, polled or not.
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

/// The longest wait runs on the host's clock. Past it the host refuses
/// the request with a retry hint and gives the ticket up by name. The
/// hint is drawn from the range of the host's own document: that of the
/// admission its bindings name for the model, and one second with none.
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
        assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    }
}

/// A request's wait runs from its first answer. A queue under another
/// number, answered to an ask that stated a ticket, waits no longer than
/// that ticket had left. The ticket it replaced is on file no more.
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
        given_up(TICKET + 1, Reason::Abandoned)
    );
    assert_eq!(host.engine.turn(first).await, Turn::Now, "on file no more");
}

/// A shed answered to an ask that states a ticket is the request's
/// answer, and it ended the ticket. A controller can refuse ahead of its
/// hold, which then still holds the ticket and the room its turn booked.
/// So the host reads the shed, keeps the ticket on file no more and gives
/// it up by name: the word frees at once what the ticket held.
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

/// An encode request's columns can turn across its wait: the host's own
/// engine then declines the request, whatever the answer says. A queue
/// given up so is given up by name, since no request of the host waits on
/// its ticket. The ticket the ask stated leaves the file with it. The one
/// word names the queue's ticket, whether that is the stated one again or
/// another number in its place. A queue under a number of the host's own
/// kind names no controller's ticket, and no word is said of it.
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
    // The facts of three encoders beside a list of two.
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
    // A number that bears the bit of a host's own ids and the bit of a
    // ticket this file mints.
    let own_kind = queued(LeaseId::OWN | (1 << 62) | 7);
    let fits = stating(open, None);
    let (_, asked) = host.asked_beside(&mut peer, &fits, own_kind, None).await;
    assert_eq!(asked.place(&stating(turned, None)).err(), own);
    assert!(silent(&mut peer), "no controller minted that number");
}

/// A turn can cross the word that gives its ticket up. The link remembers
/// the tickets it let go last, and keeps no turn told of one: a ticket
/// filed under such a number later is told no turn that came before it.
/// So the turns the link keeps are those of answers still on their way.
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

/// A ticket given up before it was filed is let go at the link too: a
/// host that holds no request gives its controller's ticket up at the
/// answer. A turn that crosses that word takes no place among the turns
/// the link keeps, and a turn kept ahead of the answer goes with its
/// ticket. So the link keeps 1,024 other turns behind both.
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

/// The link keeps 1,024 turns told ahead of their answers, and no more.
/// Where its controller tells one more, the link ends the session, as it
/// does where its report queue is full. The next session is told every
/// turn that stands again: no turn is dropped with no word.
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

/// A queue whose number is no controller's names no ticket: the host
/// reads a queue it waits on nowhere, as a host that holds none does. The
/// ticket its ask stated stays on file. The upkeep drops it, a lease's
/// dispatch deadline behind its longest wait, and no word is said of it.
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

/// The host's close ends a ticket its controller issued, with the retry
/// hint, and gives it up by name. It does so once: a host that then gives
/// it up says no second word. A ticket whose turn came stands. Behind the
/// close a queue is given up at once, and its request reads the close's
/// shed. The line the close writes counts the tickets it ended.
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

    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET + 2)).await;
    let declined = Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: ADMISSION_CLOSED,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&request).err(), Some(declined));
    assert_eq!(
        report(&mut peer).await,
        given_up(TICKET + 2, Reason::Abandoned)
    );
}

/// A host whose own document turns no admission on writes its close too,
/// where the close ended a ticket its controller issued. A later close
/// ends none and is silent.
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

/// An ask that states a ticket and gets no answer keeps the ticket: its
/// controller may hold it still, so the host says no word of it. The host
/// reads the ticket again, with the wait it has left. Behind a refusal
/// that names a retry time the wait ends at that time, as a turn does.
/// The ask that follows states the ticket, and its pick ends it.
#[tokio::test(start_paused = true)]
async fn a_stated_ticket_with_no_answer_is_kept_and_asked_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let retry = Duration::from_secs(2);
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET));
    let kept = kept_by(asked.place(&again));
    assert_eq!(kept.id, TICKET);
    assert!(kept.max_wait_micros <= 30_000_000, "the wait it has left");
    assert!(silent(&mut peer), "its controller may hold it still");

    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now);
    assert!((retry..LEFT).contains(&began.elapsed()), "the retry time");

    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    asked.place(&again).expect("the pick is placed");
    assert!(
        host.engine.asked_waiter(TICKET).is_none(),
        "on file no more"
    );
}

/// A session that stands tells every ticket's waiter, as at a turn: a
/// controller that took the lead holds no ticket of the one before, and
/// would tell no turn of it. Each host asks again with its ticket, once
/// a session.
#[tokio::test(start_paused = true)]
async fn a_session_that_stands_asks_each_held_request_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let first = held(&host, &mut peer, &request, queued(TICKET)).await;
    let second = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
    let mut waits = [
        Box::pin(host.engine.turn(first)),
        Box::pin(host.engine.turn(second)),
    ];
    for wait in &mut waits {
        assert!(poll(wait.as_mut()).is_pending(), "no turn was told");
    }
    drop(peer.redial_speaking(8, 3));
    for wait in waits {
        assert_eq!(wait.await, Turn::Now, "the session that stands");
    }
    let again = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, Some(TICKET), "the ask states the ticket");
}

/// What a host does behind an ask it lent `hold` to, for a request placed
/// nowhere: the hold keeps the ticket the ask left
/// ([`RequestHold::keep`]), and the host waits on it
/// ([`RequestHold::turn`]).
fn waits_on(
    host: &Host,
    hold: RequestHold,
    answered: Result<Placement<'_>, Unplaced>,
) -> std::pin::Pin<Box<impl Future<Output = Result<RequestHold, Turn>>>> {
    let miss = answered.map(|_| ()).expect_err("the request is held");
    RequestHold::keep(Some(&hold), host.engine, &miss);
    Box::pin(hold.turn().expect("the request waits"))
}

/// The hold a host lends its asks keeps the ticket an ask states, where
/// the answer bears that ticket's own number again: the ask had no
/// answer, and its controller queued the request again at a session that
/// stands. A hold gives up no ticket whose number it keeps. Its
/// controller reads no word of the ticket, the ticket stays on file, and
/// the host's wait on it is pending. The wait let go gives it up, once.
#[tokio::test(start_paused = true)]
async fn a_hold_keeps_the_ticket_that_its_asks_answer_bears_again() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET)).await;
    let mut wait = waits_on(&host, RequestHold::default(), asked.place(&request));
    assert!(poll(wait.as_mut()).is_pending(), "no turn was told");
    turned(&host, &peer, &[TICKET]).await;
    let hold = wait.await.expect("its turn came");

    // No answer: the request keeps the ticket, under its own number.
    let again = PlaceRequest {
        ticket: hold.stated(),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    let mut wait = waits_on(&host, hold, asked.place(&again));
    assert!(poll(wait.as_mut()).is_pending(), "it waits on its ticket");
    assert!(silent(&mut peer), "no word of a ticket the hold keeps");
    assert!(host.engine.asked_waiter(TICKET).is_some(), "on file");

    // A session that stands ends the wait as a turn does, and its
    // controller queues the request again under the ticket's number.
    drop(peer.redial_speaking(8, 3));
    peer.read_hello().await;
    let hold = wait.await.expect("the session that stands");
    let again = PlaceRequest {
        ticket: hold.stated(),
        ..host.request()
    };
    let told = queued(TICKET);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    let mut wait = waits_on(&host, hold, asked.place(&again));
    assert!(poll(wait.as_mut()).is_pending(), "it waits again");
    assert!(silent(&mut peer), "no word of a ticket the hold keeps");
    assert!(host.engine.asked_waiter(TICKET).is_some(), "on file");

    drop(wait);
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert!(silent(&mut peer), "one word of the ticket");
}

/// A ticket answered again waits again: its host is handed a new waiter,
/// so the turn that ended the first wait is told no second time. The
/// ticket keeps the deadline it had, whatever wait the queue states: a
/// request's wait runs from its first answer.
#[tokio::test(start_paused = true)]
async fn a_ticket_answered_again_waits_again_to_the_deadline_it_had() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let first = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(host.engine.turn(first).await, Turn::Now);

    let again = PlaceRequest {
        ticket: Some(first),
        ..host.request()
    };
    let longer = queued_for(TICKET, 4 * LEFT);
    let second = held(&host, &mut peer, &again, longer).await;
    assert_eq!(second.id, TICKET);
    assert!(silent(&mut peer), "the ticket stands at its controller");
    let began = tokio::time::Instant::now();
    let mut turn = pin!(host.engine.turn(second));
    assert!(poll(turn.as_mut()).is_pending(), "it waits again");
    let ended = turn.await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < 2 * LEFT, "the deadline it had");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
}

/// An ask that finds no session keeps its ticket for the next one. The
/// wait ends where a session stands, and at once where one stood between
/// the ask and its second half.
#[tokio::test(start_paused = true)]
async fn a_ticket_asked_with_no_session_waits_for_the_next_one() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    peer.end_session().await;
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    let kept = kept_by(asked.place(&again));
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "no session stands");
    drop(peer.redial_speaking(8, 3));
    assert_eq!(turn.await, Turn::Now, "the session that stands");

    peer.end_session().await;
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    drop(peer.redial_speaking(8, 3));
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "a session stood by then");
}

/// A session that stands between a refusal and its second half is lost to
/// no request. The wait before that ask had ended, so the link keeps the
/// session's word with the ticket, and the wait behind the refusal ends
/// at once. The host asks the new session with its ticket, whatever retry
/// time the refusal named: one past the ticket's own wait here.
#[tokio::test(start_paused = true)]
async fn a_session_that_stood_behind_a_refusal_ends_the_next_wait_at_once() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    assert_eq!(host.engine.turn(ticket).await, Turn::Now);

    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 60_000_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    assert_eq!(sent.ticket, Some(TICKET), "the ask is the ticket's");
    drop(peer.redial_speaking(8, 3));
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "a session stood behind the refusal");

    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, Some(TICKET), "the ask states the ticket");
}

/// An ask that states a ticket waits for its answer as long as the ticket
/// has left, whatever shorter wait its host states, and its frame states
/// that wait. So an answer that comes behind the host's own wait is
/// taken: a turn's pick is not lost to it. A first ask waits its host's
/// wait and no longer.
#[tokio::test(start_paused = true)]
async fn an_ask_that_states_a_ticket_waits_as_long_as_the_ticket_has_left() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let budget = |sent: &proto::DecideRequest| {
        let facts = sent.facts.as_ref().expect("the request's facts");
        Duration::from_micros(facts.budget_micros.into())
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    let stated = budget(&sent);
    assert!(stated > WAIT && stated <= LEFT, "the ticket's: {stated:?}");
    tokio::time::advance(10 * WAIT).await;
    assert!(poll(ask.as_mut()).is_pending(), "behind its host's wait");
    let told = pick_of(&[host.rows[1]]);
    peer.answer(1, host.link.term_floor(), told);
    let asked = timeout(PATIENCE, ask).await.expect("the answer is taken");
    asked.place(&again).expect("the pick is placed");

    let first = host.frame(&mut peer, &host.request());
    assert_eq!(budget(&first), WAIT, "a first ask waits its host's wait");
}

/// A queue that comes behind its ask's wait is not taken. The link gives
/// its ticket up by name, as it gives a late pick's lease back: the
/// ticket would keep its place at the controller with no request on it.
/// A ticket that a request of the host holds is said no word of: that
/// request asks again with it.
#[tokio::test(start_paused = true)]
async fn a_late_queue_is_given_up_but_for_a_ticket_its_request_holds() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    peer.requests.next().await.expect("the ask went out");
    let placement = asked.place(&request).expect("the host's engine decides");
    peer.answer(1, host.link.term_floor(), queued(TICKET));
    let gone = given_up(TICKET, Reason::LateDecision);
    assert_eq!(report(&mut peer).await, gone);
    drop(placement);

    // The asker of a held ticket left ahead of the ticket's queue again.
    let held_one = TICKET + 1;
    let ticket = held(&host, &mut peer, &request, queued(held_one)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &again).ticket, Some(held_one));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, queued(held_one));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the ticket is its request's still");
}

/// An answer that is read and let go unplaced gives its queue's ticket up
/// by name: a queue bears no lease, and the ticket would keep its place
/// at the controller with no request on it. The ticket's own queue again,
/// let go by a request that holds the ticket, says no word: that
/// request's hold ends the ticket.
#[tokio::test(start_paused = true)]
async fn a_queue_let_go_unplaced_gives_its_ticket_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (_, asked) = host.asked(&mut peer, &request, queued(TICKET)).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));

    let held_one = TICKET + 1;
    let ticket = held(&host, &mut peer, &request, queued(held_one)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(held_one)).await;
    drop(asked);
    assert!(silent(&mut peer), "the request's own hold ends it");
    host.engine.give_up(ticket, ReleaseReason::ClientGone);
    let gone = given_up(held_one, Reason::ClientGone);
    assert_eq!(report(&mut peer).await, gone);
}

/// A queue's ticket given up before it was filed is let go at the link
/// too: one that came behind its ask's wait, and one read and let go
/// unplaced. A turn that crosses either word takes no place among the
/// turns the link keeps. So the link keeps 1,024 other turns behind both.
#[tokio::test(start_paused = true)]
async fn a_turn_of_a_queue_given_up_late_or_unplaced_takes_no_place() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let (late, unplaced) = (TICKET, TICKET + 1);

    // A queue behind its ask's wait: the link gives its ticket up.
    let asked = host.ask(&request).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    peer.requests.next().await.expect("the ask went out");
    let placement = asked.place(&request).expect("the host's engine decides");
    peer.answer(1, host.link.term_floor(), queued(late));
    let gone = given_up(late, Reason::LateDecision);
    assert_eq!(report(&mut peer).await, gone);
    drop(placement);

    // A queue read and let go unplaced: its guard gives the ticket up.
    let (_, asked) = host.asked(&mut peer, &request, queued(unplaced)).await;
    drop(asked);
    let gone = given_up(unplaced, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, gone);

    turned(&host, &peer, &[late, unplaced]).await;
    let others: Vec<u64> = (TICKET + 2..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    assert!(host.link.stands(), "neither turn took a place");
}

/// A kept ticket's longest wait runs on, from the request's first
/// answer. Past it the host refuses the request and gives the ticket up
/// by name, whatever time its last ask named.
#[tokio::test(start_paused = true)]
async fn a_kept_ticket_ends_at_its_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: u32::MAX,
        ..proto::Busy::default()
    });
    let (_, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    let kept = kept_by(asked.place(&again));
    let began = tokio::time::Instant::now();
    let ended = host.engine.turn(kept).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < 2 * LEFT, "the wait of its first answer");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
}

/// The wait on `kept` ends as a turn does one second on: the pause of an
/// ask that had no answer and named no time. That is neither the wait its
/// host gave the ask nor the ticket's retry hint. A case reads it once,
/// as its first wait by the clock.
async fn asks_again_a_second_on(host: &Host, kept: Ticket) {
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now);
    let (waited, second) = (began.elapsed(), Duration::from_secs(1));
    let hint = Duration::from_secs(HINT.into());
    assert!(WAIT < second && second < hint, "the three are told apart");
    assert!((second..hint).contains(&waited), "a second on: {waited:?}");
}

/// A refusal that names no retry time is asked again one second on. The
/// wait a host gives an ask is the budget of that ask's answer, and no
/// pace: a controller that decides nothing for a time refuses every ask
/// so, and each request it holds asks it once a second.
#[tokio::test(start_paused = true)]
async fn a_refusal_that_names_no_time_is_asked_again_a_second_on() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked_beside(&mut peer, &again, busy, None).await;
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// An ask that its stream has no credit for is not sent. Its request
/// keeps the ticket, and asks again one second on.
#[tokio::test(start_paused = true)]
async fn an_ask_with_no_credit_is_made_again_a_second_on() {
    let mut peer = Peer::speaking(1, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// An ask under an id whose answer is still due is not sent. Its request
/// keeps the ticket, and asks again one second on.
#[tokio::test(start_paused = true)]
async fn an_ask_under_an_id_in_flight_is_made_again_a_second_on() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let ticket = held(&host, &mut peer, &host.request(), queued(TICKET)).await;
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    // The asker of this ask leaves: its id stays taken for the answer.
    assert_eq!(host.frame(&mut peer, &again).ticket, Some(TICKET));
    let asked = host.ask(&again).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
    let kept = kept_by(asked.place(&again));
    assert!(silent(&mut peer), "its controller may hold it still");
    asks_again_a_second_on(&host, kept).await;
}

/// A turn told between two waits is the next one's. A wait that ends with
/// no turn told leaves its waiter with the link until the answer of the
/// ask that follows files the next. The link keeps a turn that reaches it
/// in between for that one: the waiter that ended takes none. A turn kept
/// for a ticket goes with the ticket, and is told to no later one.
#[tokio::test(start_paused = true)]
async fn a_turn_told_between_two_waits_is_kept_for_the_next() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    drop(peer.redial_speaking(8, 3));
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now), "the session that stands");

    // Its controller queues the ask again, and tells the turn ahead of
    // the host's second half.
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    turned(&host, &peer, &[TICKET]).await;
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn told between the two");

    // A second word of that turn finds a waiter that ended, and is kept.
    // The pick ends the ticket, and the kept turn with it.
    turned(&host, &peer, &[TICKET]).await;
    let again = PlaceRequest {
        ticket: Some(kept),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    let placement = asked.place(&again).expect("the pick is placed");
    let later = held(&host, &mut peer, &request, queued(TICKET)).await;
    assert!(
        poll(pin!(host.engine.turn(later))).is_pending(),
        "a kept turn went with its ticket"
    );
    drop(placement);
}

/// A turn told between two waits stays with its ticket, whatever the link
/// keeps of tickets nobody waits on yet. The link's store of those turns
/// is full here: one more of them would end the session. The held
/// ticket's turn takes no room of that store. The session stands, and the
/// next wait reads the turn.
#[tokio::test(start_paused = true)]
async fn a_turn_told_between_two_waits_takes_no_room_of_the_early_turns() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(false), 2, &peer);
    let request = host.request();
    let ticket = held(&host, &mut peer, &request, queued(TICKET)).await;
    drop(peer.redial_speaking(8, 3));
    let turn = timeout(PATIENCE, host.engine.turn(ticket)).await;
    assert_eq!(turn, Ok(Turn::Now), "the session that stands");

    // The turns of 1,024 tickets nobody waits on fill the link's store.
    let early: Vec<u64> = (TICKET + 1..).take(1_024).collect();
    turned(&host, &peer, &early).await;
    assert!(host.link.stands(), "the link keeps that many");
    // The held ticket's waiter ended at the session's start: its turn is
    // kept with the ticket.
    turned(&host, &peer, &[TICKET]).await;
    assert!(host.link.stands(), "its turn takes no room there");
    let again = PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let kept = kept_by(asked.place(&again));
    let turn = timeout(PATIENCE, host.engine.turn(kept)).await;
    assert_eq!(turn, Ok(Turn::Now), "the turn told between the two");
}

/// A ticket that no later ask would mend is given up by name, and the
/// host's engine decides its request, as it does any request with no
/// answer. Under a wait of zero nothing is sent, with a session and with
/// none: a host whose wait is zero asks at no later session either, so
/// its ticket does not wait for one. Behind the close no ticket is kept:
/// one at its turn stood there.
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

    // No session stands, and the link says so ahead of the wait's own
    // test. The word of the ticket waits for the next session.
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

/// A frame states a ticket its controller issued, over a session that
/// takes tickets. A ticket of the host's own engine crosses no wire, and
/// a session of an older protocol is stated none.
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

/// Each ask says whether its host holds requests: a host whose catalog
/// says so states the word, and no other host does. A controller issues
/// a ticket to an ask that states it alone.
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

/// A controller's shed at an admission's cap reads its name at the host,
/// with the reason and the retry hint the controller stated.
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
}

/// The upkeep drops a ticket nobody waited on, a lease's dispatch
/// deadline behind its longest wait. Its controller's own pass ended it
/// by the same bound, so the host says no word of it.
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

/// What the host reads of `request` where its ask gets no answer: its
/// controller says that it is busy. The frame states no ticket of the
/// host's own.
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

/// The host's own ticket for `request`, whose ask gets no answer.
async fn own_ticket(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let answered = unanswered(host, peer, request).await.map(|_| ());
    let Err(Unplaced::Held(ticket)) = answered else {
        panic!("the host's own document holds the band: {answered:?}");
    };
    assert_ne!(ticket.id & LeaseId::OWN, 0, "a number of the host's own");
    ticket
}

/// A request of a band the host's own document holds is not placed by the
/// host where its first ask gets no answer: only its controller places
/// it. It waits on a ticket of the host's own, whatever the admission's
/// lines read. No controller tells that ticket's turn. Behind a refusal
/// that names no time it would ask again a second on, which is the
/// admission's longest wait here: it ends there, with the admission's
/// retry hint, and no word of it crosses the wire.
#[tokio::test(start_paused = true)]
async fn a_first_ask_with_no_answer_waits_on_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let ticket = own_ticket(&host, &mut peer, &request).await;
    assert!(ticket.max_wait_micros <= 1_000_000, "the admission's wait");
    let began = tokio::time::Instant::now();
    let waited = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(ticket).await, waited);
    assert!(began.elapsed() < LEFT, "the admission's longest wait");
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(ticket).await, Turn::Now, "on file no more");
}

/// The admission's cap bounds the host's own tickets, and the host's
/// close ends them. A request over the cap is shed under the admission's
/// name, until a ticket given up frees its place. One behind the close
/// is shed under the close's name. The close's line counts the tickets
/// it ended, and the controller is told of none.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_tickets_keep_the_admissions_cap_and_end_at_its_close() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let mut waits = Vec::new();
    for _ in 0..8 {
        waits.push(own_ticket(&host, &mut peer, &request).await);
    }
    let shed = |reason, emptied_by| Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs: HINT,
        side: None,
    };
    let full = shed(ShedReason::FlowLimit, ADMISSION);
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(full));
    // A ticket given up frees its place under the cap.
    host.engine.give_up(waits[7], ReleaseReason::ClientGone);
    waits[7] = own_ticket(&host, &mut peer, &request).await;

    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=8"), "the host's own tickets: {line}");
    assert!(silent(&mut peer), "no word of the host's own tickets");
    let closed = Turn::Closed {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(waits[0]).await, closed);
    let declined = shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED);
    let refused = unanswered(&host, &mut peer, &request).await;
    assert_eq!(refused.err(), Some(declined));
}

/// The host decides by itself a request its own document does not hold:
/// one of a band outside the admission's, one asked again behind a send
/// that failed, and one its host states as asked again at one attempt.
#[tokio::test(start_paused = true)]
async fn a_request_the_hosts_document_does_not_hold_is_decided_by_the_host() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let outside = PlaceRequest {
        priority: TOP + 1,
        ..host.request()
    };
    let again = PlaceRequest {
        attempt: 1,
        ..host.request()
    };
    let stated = PlaceRequest {
        asked_again: true,
        ..host.request()
    };
    for request in [outside, again, stated] {
        let placed = unanswered(&host, &mut peer, &request).await;
        let placement = placed.expect("the host's engine decides");
        assert!(host.decided_itself(&placement));
    }
}

/// A controller's answer to an ask that states the host's own ticket
/// takes that ticket's place. Its queue waits no longer than the host's
/// own ticket had left, and its pick is placed. The host's own ticket is
/// on file no more in both. A host that gives its own ticket up says no
/// word to its controller.
#[tokio::test(start_paused = true)]
async fn a_controllers_answer_takes_the_place_of_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = queued(TICKET);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let answered = asked.place(&again).map(|_| ());
    let Err(Unplaced::Held(second)) = answered else {
        panic!("the controller's ticket: {answered:?}");
    };
    assert_eq!(second.id, TICKET);
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
    let began = tokio::time::Instant::now();
    let ended = host.engine.turn(second).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    assert!(began.elapsed() < LEFT, "the wait of the host's own ticket");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));

    let own = own_ticket(&host, &mut peer, &request).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(silent(&mut peer), "no word of the host's own ticket");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
}

/// The host's own ticket asks again as a ticket its request kept. Behind
/// a refusal that names a retry time its wait ends at that time, as a
/// turn does. The ask that follows states no ticket, and waits for its
/// answer as long as the ticket has left, whatever shorter wait its host
/// states. So a pick that comes behind the host's own wait is taken and
/// placed, and the ticket is on file no more.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_asks_again_and_takes_a_late_answer() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 500_000,
        ..proto::Busy::default()
    });
    let (sent, asked) = host.asked_beside(&mut peer, &request, busy, None).await;
    assert_eq!(sent.ticket, None);
    let own = kept_by(asked.place(&request));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(own).await, Turn::Now, "it asks again");
    let (waited, longest) = (began.elapsed(), Duration::from_secs(1));
    assert!(
        (WAIT..longest).contains(&waited),
        "the retry time: {waited:?}"
    );

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let budget = |sent: &proto::DecideRequest| {
        let facts = sent.facts.as_ref().expect("the request's facts");
        Duration::from_micros(facts.budget_micros.into())
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let stated = budget(&sent);
    assert!(
        stated > WAIT && stated <= longest,
        "the ticket's: {stated:?}"
    );
    tokio::time::advance(2 * WAIT).await;
    assert!(poll(ask.as_mut()).is_pending(), "behind its host's wait");
    let told = pick_of(&[host.rows[1]]);
    peer.answer(1, host.link.term_floor(), told);
    let asked = timeout(PATIENCE, ask).await.expect("the answer is taken");
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    assert!(silent(&mut peer), "no word of the host's own ticket");
}
