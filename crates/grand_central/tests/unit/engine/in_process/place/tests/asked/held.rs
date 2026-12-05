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
//! on where its first ask gets no answer, and what the host's own engine
//! counts of that ticket. They cover the first ask that ticket keeps,
//! and each way that ask ends. They cover the tickets a link remembers
//! as let go, which no ticket of the host's own enters, and the word a
//! host reads ahead of that ticket.

use serde_json::json;

use super::*;
use crate::{
    document::spec::{Admission, BindingAdmission, Bounds},
    engine::{
        decision::{LimitAmount, ADMISSION, ADMISSION_CLOSED},
        framework::admission::edges::tests::logged,
        Refusal, RequestHold,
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
    if own {
        return holds(admitting("enforce"));
    }
    holds(PolicySpec::preset("round_robin").expect("a built-in preset"))
}

/// The document whose one binding names an admission of the bands up to
/// [`TOP`], which runs under `mode`.
fn admitting(mode: &str) -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let written = json!({
        "enabled": true,
        "mode": mode,
        "priority": { "max": TOP },
        "lines": [{ "used": { "sent.requests": 1 }, "capacity": 64 }],
        "queue_timeout_ms": 1000,
        "queue_size": 8,
        "retry_after_s": { "min": HINT, "max": HINT },
    });
    let admission: Admission = serde_json::from_value(written).expect("an admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    document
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

/// An admission under `log-only` holds no request. The host decides by
/// itself a first ask of its band that got no answer.
#[tokio::test(start_paused = true)]
async fn a_first_ask_under_a_log_only_admission_is_decided_by_the_host() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(admitting("log-only")), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
}

/// A model whose bindings do not all name the admission is the host's to
/// decide. A second binding of the model, for the bands above the
/// admission's, names none.
#[tokio::test(start_paused = true)]
async fn a_first_ask_of_a_model_whose_bindings_differ_is_decided_by_the_host() {
    let mut document = admitting("enforce");
    let mut above = document.bindings[0].clone();
    above.admission = None;
    above.matcher.priority = Some(Bounds {
        min: Some(TOP + 1),
        max: None,
    });
    document.bindings.insert(0, above);
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holds(document), 2, &peer);
    let request = host.request();
    let placed = unanswered(&host, &mut peer, &request).await;
    let placement = placed.expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
}

/// The word the call reads ahead of the host's own ticket: set where
/// the host holds requests and an admission of its document holds under
/// `enforce`, and under no other document. It turns where a document is
/// put in force.
#[test]
fn the_word_on_the_hosts_own_ticket_follows_the_document_in_force() {
    let engine = holding(true);
    assert!(engine.holds_own(), "an admission under enforce");
    assert!(!holding(false).holds_own(), "no admission");
    assert!(!holds(admitting("log-only")).holds_own(), "log-only");
    // A host that holds no request takes no admission under `enforce`:
    // the validator refuses one. Its document reads the word unset.
    let mut stock = admitting("log-only");
    stock.generation = 1;
    let catalog = StageRegistry::builtin().stating_priorities();
    let stock = AppliedSpec::validate_in(&stock, &catalog, &[]);
    let stock = InProcess::new(stock.expect("the document validates"));
    assert!(!stock.holds_own(), "a host that holds no request");
    let mut next = admitting("log-only");
    next.generation = 2;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    assert!(!engine.holds_own(), "behind a document under log-only");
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

/// The ids of a case that states several requests: one byte each, as the
/// peer answers them.
const IDS: [&str; 9] = [
    "\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}", "\u{7}", "\u{8}", "\u{9}",
];

/// The budget the frame of an ask states.
fn budget_of(sent: &proto::DecideRequest) -> Duration {
    let facts = sent.facts.as_ref().expect("the request's facts");
    Duration::from_micros(facts.budget_micros.into())
}

/// An engine whose own admission holds a request `wait_ms` at the most
/// ([`holding`]).
fn holding_for(wait_ms: u32) -> InProcess {
    let mut document = admitting("enforce");
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").queue_timeout_ms = Some(wait_ms);
    holds(document)
}

/// The host's own ticket for `request`, whose first ask got no answer
/// inside the host's wait, beside the frame of that ask: the ask is out
/// still.
async fn own_keeping(
    host: &Host,
    peer: &mut Peer,
    request: &PlaceRequest<'_>,
) -> (proto::DecideRequest, Ticket) {
    let mut ask = pin!(host.ask(request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(sent.ticket, None, "a first ask states no ticket");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let own = kept_by(asked.place(request));
    assert_ne!(own.id & LeaseId::OWN, 0, "a number of the host's own");
    (sent, own)
}

/// A request of a band the host's own document holds is charged once by
/// its controller. With no answer inside the host's wait the request
/// takes the ticket of the host's own, and the ticket keeps the first
/// ask. The ask that states the ticket sends no frame, which the
/// controller's limits would charge as a new arrival. It takes the first
/// frame's answer, which came behind the host's wait, and the pick is
/// placed. Nothing is given back.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_keeps_its_first_ask_and_sends_no_second_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    // The answer comes behind the host's wait.
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now, "it asks again");
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    let asked = poll(ask.as_mut());
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "a second frame is a second charge");
    let Poll::Ready(asked) = asked else {
        panic!("the first frame's answer is the request's");
    };
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(placement.profile, "controller");
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    assert!(silent(&mut peer), "nothing was given back");
}

/// The first frame of a band the host's own document holds states the
/// admission's longest wait as its budget, and the request's whole wait
/// is one wait: the ticket that keeps the ask counts it from the instant
/// that frame left. Its turn comes at once. The ask that states it waits
/// for the first frame's answer to the end of that one wait, whatever
/// shorter wait its host states, and sends no frame. The ticket's own
/// wait ends it there, and an answer behind it is given back as late.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_counts_its_wait_from_its_first_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let longest = Duration::from_secs(1);
    let mut ask = pin!(host.ask(&request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), longest, "the admission's longest wait");
    // The engine reads the machine's clock, which no paused runtime
    // moves: a part of the wait is spent on that clock.
    let spent = Duration::from_millis(25);
    thread::sleep(spent);
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let own = kept_by(asked.place(&request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= longest - spent, "one wait: {left:?}");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    assert!(began.elapsed() < WAIT, "at once: {:?}", began.elapsed());

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited > WAIT && waited <= longest, "one wait: {waited:?}");
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
    let kept = kept_by(asked.place(&again));
    let ended = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(kept).await, ended, "its own wait ends it");
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// The link's credit bounds the asks that are out, kept or not: it is
/// its controller's decide window. An ask with no credit sends nothing.
/// Its request takes the ticket of the host's own all the same, which
/// keeps no ask and asks again a second on.
#[tokio::test(start_paused = true)]
async fn the_links_credit_bounds_the_asks_that_tickets_keep() {
    // A window of two: two first asks are out, and no third leaves.
    let mut peer = Peer::speaking(2, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two, three) = (of(IDS[0]), of(IDS[1]), of(IDS[2]));
    let mut first = pin!(host.ask(&one));
    let mut second = pin!(host.ask(&two));
    assert!(poll(first.as_mut()).is_pending(), "the first ask waits");
    assert!(poll(second.as_mut()).is_pending(), "the second ask waits");
    for _ in 0..2 {
        let sent = peer.requests.next().await.expect("an ask went out");
        assert_eq!(budget_of(&sent), Duration::from_secs(3));
    }
    let asked = host.ask(&three).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let own = kept_by(asked.place(&three));
    let third = poll(pin!(peer.requests.next()));
    assert!(third.is_pending(), "an ask with no credit sends nothing");
    asks_again_a_second_on(&host, own).await;
}

/// The admission's cap bounds the tickets that keep an ask. A request
/// over it is shed, and lets its first ask go: the answer that comes
/// behind it is given back as late.
#[tokio::test(start_paused = true)]
async fn a_request_over_the_admissions_cap_lets_its_first_ask_go() {
    // A window for each ask of the case.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    for id in &IDS[..8] {
        own_keeping(&host, &mut peer, &of(id)).await;
    }
    let over = of(IDS[8]);
    let mut ask = pin!(host.ask(&over));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    peer.requests.next().await.expect("the ask went out");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let full = Unplaced::Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&over).err(), Some(full), "over the cap");
    peer.answer(9, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// A client that leaves gives its ticket up, and the ticket lets the
/// first ask go: the answer that comes behind it is given back as late.
/// Its controller charged the request, and that charge is kept. So it is
/// where the client leaves under the ask that waits on the first frame.
#[tokio::test(start_paused = true)]
async fn a_client_that_leaves_lets_its_tickets_first_ask_go() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two) = (of(IDS[0]), of(IDS[1]));
    let pick = || pick_of(&[host.rows[1]]);
    let (_, own) = own_keeping(&host, &mut peer, &one).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert!(silent(&mut peer), "no word of the host's own ticket");
    peer.answer(1, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));

    let (_, own) = own_keeping(&host, &mut peer, &two).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..of(IDS[1])
    };
    {
        let mut ask = pin!(host.ask(&again));
        assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    }
    host.engine.give_up(own, ReleaseReason::ClientGone);
    peer.answer(2, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
}

/// A kept ask that its controller refuses asks again by a new frame, as
/// a request that kept its ticket does: at the retry time the refusal
/// names. The new frame states what the ticket has left.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_that_is_refused_asks_again_by_a_new_frame() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 2_000_000,
        ..proto::Busy::default()
    });
    peer.answer(1, host.link.term_floor(), busy);
    let asked = timeout(PATIENCE, ask).await.expect("the refusal is read");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Busy(_))));
    let kept = kept_by(asked.place(&again));
    assert_eq!(kept.id, own.id, "the request keeps its ticket");
    let began = tokio::time::Instant::now();
    assert_eq!(host.engine.turn(kept).await, Turn::Now, "it asks again");
    // The case's clock stands the host's wait ahead of the machine's, so
    // the wait reads that much shorter: over the second of an ask that
    // names no time, and under the ticket's own.
    let (waited, longest) = (began.elapsed(), Duration::from_secs(3));
    let (second, retry) = (Duration::from_secs(1), Duration::from_secs(2));
    assert!(
        waited > second && waited <= retry,
        "the retry time: {waited:?}"
    );
    let told = pick_of(&[host.rows[1]]);
    let (sent, asked) = host.asked_beside(&mut peer, &again, told, None).await;
    assert_eq!(sent.ticket, None, "the host's own ticket crosses no wire");
    let stated = budget_of(&sent);
    assert!(
        stated > WAIT && stated <= longest,
        "the ticket's: {stated:?}"
    );
    asked.place(&again).expect("the pick is placed");
}

/// A session that ends under a kept ask ends that ask, and the ticket
/// waits for the next session, as a ticket asked with no session does.
/// The ask that follows goes by a new frame.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_whose_session_ends_asks_again_at_the_next_session() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let mut ask = pin!(host.ask(&again));
    assert!(poll(ask.as_mut()).is_pending(), "on the first frame");
    peer.end_session().await;
    let asked = timeout(PATIENCE, ask).await.expect("the end ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    let kept = kept_by(asked.place(&again));
    let mut turn = pin!(host.engine.turn(kept));
    assert!(poll(turn.as_mut()).is_pending(), "no session stands");
    drop(peer.redial_speaking(8, 3));
    assert_eq!(turn.await, Turn::Now, "the session that stands");
    let sent = host.frame(&mut peer, &again);
    assert_eq!(sent.ticket, None, "a new frame, of no ticket");
}

/// The host's close ends a ticket that keeps its ask, and lets the ask
/// go: the answer that comes behind it is given back. A first ask behind
/// the close is shed under the close's name, and lets its ask go alike.
#[tokio::test(start_paused = true)]
async fn the_hosts_close_lets_a_tickets_first_ask_go() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let of = |id: &'static str| PlaceRequest {
        request_id: Some(id),
        ..host.request()
    };
    let (one, two) = (of(IDS[0]), of(IDS[1]));
    let pick = || pick_of(&[host.rows[1]]);
    let (_, own) = own_keeping(&host, &mut peer, &one).await;
    let line = logged(|| host.engine.close_admission());
    assert!(line.contains("refused=1"), "the host's own ticket: {line}");
    peer.answer(1, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let closed = Turn::Closed {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(own).await, closed);

    let mut ask = pin!(host.ask(&two));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    peer.requests.next().await.expect("the ask went out");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let declined = Unplaced::Shed {
        reason: ShedReason::PolicyDeclined,
        emptied_by: ADMISSION_CLOSED,
        retry_after_secs: HINT,
        side: None,
    };
    assert_eq!(asked.place(&two).err(), Some(declined));
    peer.answer(2, host.link.term_floor(), pick());
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// A queue that answers a kept ask takes the place of the host's own
/// ticket, as a queue answered to an ask that states that ticket does.
/// It waits no longer than the host's own ticket had left.
#[tokio::test(start_paused = true)]
async fn a_queue_that_answers_a_kept_ask_takes_the_place_of_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, queued(TICKET));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the queue is its request's still");
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the queue is read");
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
}

/// A kept ask's answer is read by the instant its frame left, as any
/// answer is: a pick's lease counts its dispatch deadline from there. A
/// pick that comes behind that deadline is not placed. Its lease is given
/// up as abandoned, and its controller keeps that charge. The ticket of
/// the host's own is counted as a turn, and the host's own engine decides
/// the request: no second frame leaves.
#[tokio::test(start_paused = true)]
async fn a_kept_asks_pick_behind_its_dispatch_deadline_is_given_up() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(3_000), 2, &peer);
    let request = host.request();
    let (_, own) = own_keeping(&host, &mut peer, &request).await;
    // The engine reads the machine's clock, which no paused runtime
    // moves: the pick's span ends on that clock, behind its frame.
    let span_ms = 10;
    thread::sleep(Duration::from_millis(2 * u64::from(span_ms)));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, spanning(pick_of(&[host.rows[1]]), span_ms));
    read_to(&host, term).await;
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the kept answer is read");
    assert!(asked.unavailable().is_none(), "a late answer is an answer");
    let (placed, gave_up) = asked.place_saying(&again);
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let placement = placed.expect("the host's own engine decides");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert!(
        host.engine.asked_waiter(own.id).is_none(),
        "on file no more"
    );
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
}

/// The one second the later spec of [`own_shortened`] holds a request.
const SHORT: Duration = Duration::from_secs(1);

/// The answer of a first ask whose frame stated thirty seconds and that
/// got none inside its host's wait, behind a spec that holds a request
/// `hold_ms`: the spec in force at the ticket's mint gives the ticket
/// that wait. The ask is out still.
async fn kept_then_spec<'h>(
    host: &'h Host,
    peer: &mut Peer,
    request: &PlaceRequest<'_>,
    hold_ms: u32,
) -> Asked<'h, Members> {
    let mut ask = pin!(host.ask(request));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = peer.requests.next().await.expect("the ask went out");
    assert_eq!(budget_of(&sent), Duration::from_secs(30), "the longer wait");
    let asked = timeout(PATIENCE, ask).await.expect("its host's wait ends");
    let mut next = admitting("enforce");
    next.generation = 2;
    let batch = next.admissions.get_mut("batch");
    batch.expect("the admission").queue_timeout_ms = Some(hold_ms);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");
    asked
}

/// The host's own ticket of such a request behind a spec that holds a
/// request [`SHORT`]: the ticket has the shorter wait and keeps the ask,
/// and its turn has come.
async fn own_shortened(host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>) -> Ticket {
    let asked = kept_then_spec(host, peer, request, 1_000).await;
    let own = kept_by(asked.place(request));
    let left = Duration::from_micros(own.max_wait_micros.into());
    assert!(left <= SHORT, "the later spec's wait: {left:?}");
    assert_eq!(host.engine.turn(own).await, Turn::Now);
    own
}

/// The ask that states the host's own ticket waits on the kept ask as
/// long as the ticket has left, and no longer. A spec that shortens the
/// admission's longest wait behind the first frame gives the ticket the
/// shorter wait, where the frame stated the longer one. The ticket's
/// wait ends the ask there, and the ticket with it. An answer behind it
/// is given back as late.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_is_waited_for_no_longer_than_its_ticket_has_left() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let began = tokio::time::Instant::now();
    let asked = timeout(PATIENCE, host.ask(&again)).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited <= SHORT, "no longer than the ticket: {waited:?}");
    let second = poll(pin!(peer.requests.next()));
    assert!(second.is_pending(), "no second frame");
    let kept = kept_by(asked.place(&again));
    let ended = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(kept).await, ended, "its own wait ends it");
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
}

/// The ticket's wait ends the ask on a kept one whatever longer wait its
/// host states, and whenever its host first polls it. The ask makes no
/// frame, which a host's wait is given to, and the ticket's time is read
/// where the call is made.
#[tokio::test(start_paused = true)]
async fn a_kept_ask_ends_with_its_ticket_whatever_its_host_waits() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let began = tokio::time::Instant::now();
    let asking = host
        .engine
        .place_asked(&host.link, &host.objects, &again, 2 * SHORT);
    tokio::time::advance(WAIT).await;
    let asked = timeout(PATIENCE, asking).await;
    let asked = asked.expect("the ticket's wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let waited = began.elapsed();
    assert!(waited <= SHORT, "no longer than the ticket: {waited:?}");
}

/// The link takes no answer for a kept ask behind its ticket's wait,
/// whenever the ask's host polls it. An answer that comes behind that
/// wait, inside the time the first frame stated, is given back as late,
/// and the ask ends with none.
#[tokio::test(start_paused = true)]
async fn an_answer_behind_the_tickets_wait_is_given_back_ahead_of_a_late_poll() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let own = own_shortened(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let asking = host.ask(&again);
    tokio::time::advance(SHORT + WAIT).await;
    peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[1]]));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let asked = timeout(PATIENCE, asking).await.expect("the ask ends");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
}

/// A ticket with nothing left at its mint keeps no ask. A later spec
/// holds a request a millisecond, and the answer came behind that wait
/// and ahead of the mint: the mint gives it back as late, and the
/// ticket's own wait ends it.
#[tokio::test(start_paused = true)]
async fn a_ticket_with_nothing_left_at_its_mint_keeps_no_ask() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding_for(30_000), 2, &peer);
    let request = host.request();
    let asked = kept_then_spec(&host, &mut peer, &request, 1).await;
    // The engine reads the machine's clock, which no paused runtime
    // moves: the later spec's millisecond ends on that clock.
    thread::sleep(Duration::from_millis(5));
    let term = host.link.term_floor() + 1;
    peer.answer(1, term, pick_of(&[host.rows[1]]));
    read_to(&host, term).await;
    assert!(silent(&mut peer), "the kept ask's answer so far");
    let own = kept_by(asked.place(&request));
    assert_eq!(report(&mut peer).await, released(Reason::LateDecision));
    let ended = host.engine.turn(own).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
}

/// The four ways a ticket of the host's own ends.
#[derive(Clone, Copy, Debug)]
enum OwnEnd {
    /// Its host gives it up.
    GivenUp,
    /// A ticket of its controller takes its place.
    Replaced,
    /// The upkeep drops it behind its longest wait.
    Swept,
    /// The host's close ends it.
    Closed,
}

/// Whether the link still remembers the controller's ticket [`TICKET`]
/// as let go, behind a ticket of the host's own that ends as `end`. The
/// link remembers 1,024 tickets it let go, and [`TICKET`] is the oldest:
/// one more would push it out. A turn that crosses its word would then
/// take a place among the 1,024 turns the link keeps, and one turn more
/// would end the session.
async fn remembered_behind(end: OwnEnd) -> bool {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    for number in (TICKET..).take(1_024) {
        host.link.lets_go(number);
    }
    let own = own_ticket(&host, &mut peer, &request).await;
    match end {
        OwnEnd::GivenUp => host.engine.give_up(own, ReleaseReason::ClientGone),
        OwnEnd::Replaced => {
            let again = PlaceRequest {
                ticket: Some(own),
                ..host.request()
            };
            held(&host, &mut peer, &again, queued(TICKET + 4_096)).await;
        }
        OwnEnd::Swept => {
            let behind = Instant::now() + LEFT + DISPATCH_TTL;
            host.engine.asked_swept(behind);
        }
        OwnEnd::Closed => {
            host.engine.close_admission();
        }
    }
    turned(&host, &peer, &[TICKET]).await;
    let others: Vec<u64> = (TICKET + 2_048..).take(1_024).collect();
    turned(&host, &peer, &others).await;
    host.link.stands()
}

/// A ticket of the host's own takes no place among the tickets its link
/// remembers as let go, however it ends. No controller tells its turn,
/// so no turn crosses its end, and the link keeps that memory for its
/// controller's tickets: a turn that crosses the word of the oldest one
/// is kept for nobody still.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_takes_no_place_among_the_tickets_let_go() {
    let ends = [
        OwnEnd::GivenUp,
        OwnEnd::Replaced,
        OwnEnd::Swept,
        OwnEnd::Closed,
    ];
    let mut pushed_out = Vec::new();
    for end in ends {
        if !remembered_behind(end).await {
            pushed_out.push(end);
        }
    }
    assert!(
        pushed_out.is_empty(),
        "the controller's ticket is remembered no more behind: {pushed_out:?}"
    );
}

/// The page the host's own engine appends for its admission's series.
fn page(host: &Host) -> String {
    let mut page = String::new();
    host.engine.render_series(&mut page);
    page
}

/// What `page` reads in the row `row`: the text behind the row's name and
/// labels.
fn read<'p>(page: &'p str, row: &str) -> &'p str {
    let reads = |line: &'p str| line.strip_prefix(row)?.strip_prefix(' ');
    let found = page.lines().find_map(reads);
    found.unwrap_or_else(|| panic!("no row {row}: {page}"))
}

/// What the host's own engine counted for the admission `batch` in the
/// band 0, as its page shows it: the requests it passed, the requests it
/// held and the requests it shed at the cap and behind the close, the
/// tickets by their five ends, the tickets that wait now, and the waits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counted {
    passed: u64,
    held: u64,
    full: u64,
    closed: u64,
    /// `turn`, `waited`, `closed`, `client` and `abandoned`.
    ends: [u64; 5],
    waiting: u64,
    waits: u64,
}

/// [`Counted`] as the host's page reads now.
fn counted(host: &Host) -> Counted {
    let told = page(host);
    let count = |row: String| read(&told, &row).parse::<u64>().expect("a count");
    let band = r#"{admission="batch",band="0","#;
    let requests = |result: &str| {
        count(format!(
            r#"smg_policy_admission_requests_total{band}result="{result}"}}"#
        ))
    };
    let tickets = |end: &str| {
        count(format!(
            r#"smg_policy_admission_tickets_total{band}end="{end}"}}"#
        ))
    };
    let of = r#"{admission="batch"}"#;
    Counted {
        passed: requests("passed"),
        held: requests("held"),
        full: requests("full"),
        closed: requests("closed"),
        ends: ["turn", "waited", "closed", "client", "abandoned"].map(tickets),
        waiting: count(format!("smg_policy_admission_held{of}")),
        waits: count(format!("smg_policy_admission_wait_seconds_count{of}")),
    }
}

/// The host's own engine counts the ticket it mints itself, by the calls
/// that count its own file's tickets. The request counts as `held` at the
/// mint, and the gauge reads the ticket while it waits. An ask made again
/// that keeps the ticket counts nothing more. A request over the
/// admission's cap counts as `full`.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_counts_as_held_at_its_mint_and_as_full_at_the_cap() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    assert_eq!(counted(&host), Counted::default(), "ahead of any request");
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let minted = Counted {
        held: 1,
        waiting: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), minted);
    // The gauge sums an admission's two files by its name: the tickets
    // of the engine's own file, and the ones the host minted itself.
    let name = |admission: &str| Arc::<str>::from(admission);
    let own_file = vec![(name("batch"), 3), (name("other"), 2)];
    let summed = [(name("batch"), 4), (name("other"), 2)];
    assert_eq!(host.engine.asked_waiting(own_file), summed);
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let kept = kept_by(unanswered(&host, &mut peer, &again).await);
    assert_eq!(kept.id, own.id, "the ask made again keeps the ticket");
    assert_eq!(counted(&host), minted, "one `held` a ticket");

    for _ in 1..8 {
        own_ticket(&host, &mut peer, &request).await;
    }
    let refused = unanswered(&host, &mut peer, &request).await;
    assert!(refused.is_err(), "over the cap");
    let full = Counted {
        held: 8,
        full: 1,
        waiting: 8,
        ..Counted::default()
    };
    assert_eq!(counted(&host), full);
}

/// A controller's answer to the ask that states the host's own ticket
/// ends that ticket as a `turn`: its ticket, its pick and its shed alike.
/// The host's own hold is over there, so the gauge lets the request go,
/// and the wait from the mint is told once. The host counts nothing of
/// its controller's ticket, and no shed of its controller's.
#[tokio::test(start_paused = true)]
async fn a_controllers_answer_ends_the_hosts_own_ticket_as_a_turn() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let turns = |ended: u64| Counted {
        held: ended,
        ends: [ended, 0, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let second = kept_by(asked.place(&again));
    assert_eq!(second.id, TICKET, "its controller's ticket");
    assert_eq!(counted(&host), turns(1), "a ticket takes its place");
    host.engine.give_up(second, ReleaseReason::ClientGone);
    assert_eq!(
        counted(&host),
        turns(1),
        "a controller's ticket counts none"
    );

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let placement = asked.place(&again).expect("the pick is placed");
    assert_eq!(counted(&host), turns(2), "a pick takes its place");
    drop(placement);

    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::FlowLimit.into(),
        emptied_by: ADMISSION.to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    assert!(asked.place(&again).is_err(), "its controller's shed");
    assert_eq!(counted(&host), turns(3), "a shed takes its place");
    assert_eq!(host.engine.turn(own).await, Turn::Now, "on file no more");
}

/// The host's own ticket ends as `waited` at its longest wait, and its
/// request is refused: no ask is made for it. Its wait is the admission's
/// longest, one second here, whatever its waiter's own deadline. The
/// upkeep's pass ends one that nobody waited on by the same word and the
/// same wait.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_ends_as_waited_at_its_longest_wait() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let waits = |ended: u64| Counted {
        held: ended,
        ends: [0, ended, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };
    let own = own_ticket(&host, &mut peer, &request).await;
    let late = Turn::Waited {
        retry_after_secs: HINT,
    };
    assert_eq!(host.engine.turn(own).await, late);
    assert_eq!(counted(&host), waits(1));
    let told = page(&host);
    let wait = |row: &str| {
        let name = "smg_policy_admission_wait_seconds";
        read(&told, &format!("{name}{row}")).to_owned()
    };
    assert_eq!(wait(r#"_bucket{admission="batch",le="0.5"}"#), "0");
    assert_eq!(wait(r#"_bucket{admission="batch",le="1"}"#), "1");
    assert_eq!(wait(r#"_sum{admission="batch"}"#), "1", "the whole wait");

    let unread = own_ticket(&host, &mut peer, &request).await;
    let behind = Instant::now() + Duration::from_secs(1) + DISPATCH_TTL;
    host.engine.asked_swept(behind + Duration::from_secs(1));
    assert_eq!(counted(&host), waits(2), "nobody gave it up");
    let told = page(&host);
    let sum = read(
        &told,
        r#"smg_policy_admission_wait_seconds_sum{admission="batch"}"#,
    );
    assert_eq!(sum, "2", "its longest wait, and no more");
    assert_eq!(host.engine.turn(unread).await, Turn::Now, "on file no more");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's own ticket ends as `client` where its host gives it up, and
/// where the wait on it is dropped: its client left. No word of it goes
/// to the controller.
#[tokio::test(start_paused = true)]
async fn the_hosts_own_ticket_given_up_ends_as_its_clients() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let left = |ended: u64| Counted {
        held: ended,
        ends: [0, 0, 0, ended, 0],
        waits: ended,
        ..Counted::default()
    };
    let own = own_ticket(&host, &mut peer, &request).await;
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), left(1));
    host.engine.give_up(own, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), left(1), "a second word counts none");

    let own = own_ticket(&host, &mut peer, &request).await;
    let mut wait = Box::pin(host.engine.turn(own));
    assert!(poll(wait.as_mut()).is_pending(), "it waits");
    drop(wait);
    assert_eq!(counted(&host), left(2), "a wait let go");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's close is the one end of every ticket the host minted
/// itself: one that waits, and one between two waits, whose host is to
/// ask again. Each counts as `closed` there, once, and the gauge lets it
/// go. What ends it on the file later counts nothing more. A request
/// behind the close is shed there, and counts as `closed` among the
/// requests.
#[tokio::test(start_paused = true)]
async fn the_close_ends_every_own_ticket_as_closed_once() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let waiting = own_ticket(&host, &mut peer, &request).await;
    let busy = Answer::Busy(proto::Busy {
        retry_after_micros: 500_000,
        ..proto::Busy::default()
    });
    let (_, asked) = host.asked_beside(&mut peer, &request, busy, None).await;
    let between = kept_by(asked.place(&request));
    assert_eq!(host.engine.turn(between).await, Turn::Now, "it asks again");
    let held = Counted {
        held: 2,
        waiting: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), held, "between two waits it is held still");

    host.engine.close_admission();
    let closed = Counted {
        held: 2,
        ends: [0, 0, 2, 0, 0],
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), closed, "each own ticket on file, once");
    let ended = host.engine.turn(waiting).await;
    assert!(matches!(ended, Turn::Closed { .. }), "{ended:?}");
    host.engine.give_up(between, ReleaseReason::ClientGone);
    assert_eq!(counted(&host), closed, "its later end counts none");

    let refused = unanswered(&host, &mut peer, &request).await;
    assert!(refused.is_err(), "behind the close");
    let behind = Counted {
        closed: 1,
        ..closed
    };
    assert_eq!(counted(&host), behind);
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// Two ends stand apart. An ask that no later one mends ends the host's
/// own ticket as a `turn`: under a wait of zero nothing is asked, the
/// hold is over and the host's own engine decides the request at once.
/// No client left, so it is no `client`. The engine's pass counts nothing
/// more among the requests: the mint counted the request `held`. A ticket
/// whose own longest wait ran out ends as `waited`, and nothing decides
/// its request.
#[tokio::test(start_paused = true)]
async fn an_ask_no_later_one_mends_ends_the_hosts_own_ticket_as_a_turn() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let placement = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
    let turned = Counted {
        held: 1,
        ends: [1, 0, 0, 0, 0],
        waits: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), turned, "its request goes on, uncounted");
    drop(placement);

    let own = own_ticket(&host, &mut peer, &request).await;
    let ended = host.engine.turn(own).await;
    assert!(matches!(ended, Turn::Waited { .. }), "{ended:?}");
    let both = Counted {
        held: 2,
        ends: [1, 1, 0, 0, 0],
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), both, "its longest wait is no turn");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// The host's own engine counts no second answer of a request the host
/// held on a ticket of its own: the mint counted that request `held`. A
/// controller's answer that is given up leaves the request to the engine,
/// whose pass counts nothing more. Where the engine's own line holds the
/// request, the ticket it takes counts as a ticket alone, with no second
/// `held`. Behind the close the engine's refusal counts no `closed` among
/// the requests. A request that states no ticket counts by the engine's
/// answer.
#[tokio::test(start_paused = true)]
async fn the_hosts_engine_counts_no_second_answer_of_a_request_on_the_hosts_own_ticket() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // Two workers of one send each: the line's limit is two.
    let mut tight = admitting("enforce");
    let line = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
    let batch = tight.admissions.get_mut("batch").expect("the admission");
    batch.lines = serde_json::from_value(line).expect("a line");
    let host = Host::of(holds(tight), 2, &peer);
    let request = host.request();
    let stating = |own: Ticket| PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };

    // A pick of a row the watch never told is given up, and the engine
    // has room for the request.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let first = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&first));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    let turned = Counted {
        held: 1,
        ends: [1, 0, 0, 0, 0],
        waits: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), turned, "a pass behind an answer given up");

    // A request that states no ticket takes the line's last room.
    let second = host.engine.place(&request).expect("room");
    let filled = Counted {
        passed: 1,
        ..turned
    };
    assert_eq!(counted(&host), filled, "a new arrival's pass");

    // The engine's own line holds the next request the host held.
    let own = own_ticket(&host, &mut peer, &request).await;
    let again = stating(own);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let waits = asked.place(&again).map(|_| ());
    let Err(Unplaced::Held(engines)) = waits else {
        panic!("the engine's line is full: {waits:?}");
    };
    assert_ne!(engines.id, own.id, "a ticket of the engine's own");
    let held_on = Counted {
        passed: 1,
        held: 2,
        ends: [2, 0, 0, 0, 0],
        waiting: 1,
        waits: 2,
        ..Counted::default()
    };
    assert_eq!(counted(&host), held_on, "a ticket alone");

    // The close ends the last own ticket and the engine's, and the engine
    // refuses the request that asks again.
    let last = stating(own_ticket(&host, &mut peer, &request).await);
    host.engine.close_admission();
    let refused = unanswered(&host, &mut peer, &last).await;
    assert!(refused.is_err(), "behind the close");
    let closed = Counted {
        passed: 1,
        held: 3,
        ends: [2, 0, 2, 0, 0],
        waits: 4,
        ..Counted::default()
    };
    assert_eq!(counted(&host), closed, "no `closed` among the requests");
    assert!(silent(&mut peer), "no word of the host's own tickets");
    drop((first, second));
}

/// A spec that turns the admission to `log-only` while the host's own
/// ticket waits counts its request by its own mode, where the host's own
/// engine decides it: the requests' rows are the later mode's, as they
/// are for a request on a ticket of the engine's own file. The ticket
/// ends as a `turn` under the admission's name.
#[tokio::test(start_paused = true)]
async fn a_push_to_log_only_counts_the_request_on_the_hosts_own_ticket_by_its_mode() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let own = own_ticket(&host, &mut peer, &request).await;

    let mut next = admitting("log-only");
    next.generation = 2;
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let next = AppliedSpec::validate_in(&next, &catalog, &[]);
    let applied = host.engine.apply(next.expect("the document validates"));
    applied.expect("a number above the standing one");

    let again = PlaceRequest {
        ticket: Some(own),
        ..host.request()
    };
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let placement = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&placement));
    let told = page(&host);
    let band = r#"{admission="batch",band="0","#;
    let passed = format!(r#"smg_policy_admission_requests_total{band}result="passed"}}"#);
    assert_eq!(read(&told, &passed), "1", "the later mode's row");
    assert!(!told.contains(r#"result="held""#), "{told}");
    let turn = format!(r#"smg_policy_admission_tickets_total{band}end="turn"}}"#);
    assert_eq!(read(&told, &turn), "1", "the own ticket's one end");
    assert!(silent(&mut peer), "no word of the host's own tickets");
}

/// One request's rounds on its host's page. Its first ask gets no answer:
/// the mint counts it `held`, and the gauge reads its ticket. Its
/// controller then queues it: that ticket takes the own ticket's place,
/// which ends as a `turn` and leaves the gauge. An ask that no later one
/// mends gives the controller's ticket up, and the host's own engine
/// decides the request: it counts no second answer of it. Neither does it
/// behind a second queue that took the first one's place, nor behind a
/// pick the host gives up. A request its controller queued at its first
/// ask counts by the engine's answer: no mint counted it.
#[tokio::test(start_paused = true)]
async fn a_controllers_ticket_in_the_own_tickets_place_keeps_the_request_counted() {
    // A window for each ask of the case: an ask with no credit sends none.
    let mut peer = Peer::speaking(16, 3);
    peer.read_hello().await;
    let host = Host::of(holding(true), 2, &peer);
    let request = host.request();
    let stating = |ticket: Ticket| PlaceRequest {
        ticket: Some(ticket),
        ..host.request()
    };
    let turned = |ended: u64| Counted {
        held: ended,
        ends: [ended, 0, 0, 0, 0],
        waits: ended,
        ..Counted::default()
    };

    // The mint counts the request, and the gauge reads its ticket.
    let own = own_ticket(&host, &mut peer, &request).await;
    let minted = Counted {
        held: 1,
        waiting: 1,
        ..Counted::default()
    };
    assert_eq!(counted(&host), minted, "the mint");
    // Its controller's queue takes the own ticket's place.
    let again = stating(own);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let queue = kept_by(asked.place(&again));
    assert_eq!(queue.id, TICKET, "its controller's ticket");
    assert_eq!(counted(&host), turned(1), "the own ticket's one end");
    // Under a wait of zero nothing is asked, and no later ask mends it.
    let again = stating(queue);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let first = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&first));
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    assert_eq!(counted(&host), turned(1), "no second answer of it");

    // A second queue takes the first one's place, and keeps the word.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 1)).await;
    let again = stating(kept_by(asked.place(&again)));
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 2)).await;
    let later = kept_by(asked.place(&again));
    assert_eq!(later.id, TICKET + 2, "the queue's other number");
    let again = stating(later);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let second = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&second));
    let word = given_up(TICKET + 2, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    assert_eq!(counted(&host), turned(2), "behind a second queue");

    // A pick of a row the watch never told is given up.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET + 3)).await;
    let again = stating(kept_by(asked.place(&again)));
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &again, told).await;
    let third = asked.place(&again).expect("the host's engine decides");
    assert!(host.decided_itself(&third));
    let word = given_up(TICKET + 3, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert_eq!(counted(&host), turned(3), "behind a pick given up");

    // No mint counted a request its controller queued at its first ask.
    let queue = held(&host, &mut peer, &request, queued(TICKET + 4)).await;
    let again = stating(queue);
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let fourth = asked.place(&again).expect("the host's engine decides");
    let word = given_up(TICKET + 4, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, word);
    let arrived = Counted {
        passed: 1,
        ..turned(3)
    };
    assert_eq!(counted(&host), arrived, "a new arrival's pass");
    drop((first, second, third, fourth));
    assert!(silent(&mut peer), "a placement let go tells nothing");
}

/// A limit's refusal names its amount in the cell the host lent, where
/// the host's own engine decides a request under a number of the mint.
/// The engine is handed a request made for that number, which lends the
/// host's cell as the host's own does: the host reads the amount beside
/// the typed refusal, as it does for any request it placed itself.
#[tokio::test(start_paused = true)]
async fn a_limits_refusal_under_a_number_of_the_mint_names_its_amount_in_the_hosts_cell() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    // One request a minute, enforced: the first arrival takes it.
    let mut limited = admitting("enforce");
    let limit = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
    let batch = limited.admissions.get_mut("batch").expect("the admission");
    batch.limits = serde_json::from_value(limit).expect("a limit");
    let host = Host::of(holds(limited), 2, &peer);
    // One cell of the host's, lent on every request it makes.
    let kept = Cell::new(None);
    let lending = || PlaceRequest {
        refusal_amount_kept: Some(&kept),
        ..host.request()
    };
    let request = lending();
    let stating = |ticket: Ticket| PlaceRequest {
        ticket: Some(ticket),
        ..lending()
    };
    let first = host
        .engine
        .place(&request)
        .expect("the limit's one request");
    assert_eq!(request.refusal_amount(), None, "no limit refused it");

    // The host's own ticket, then its controller's queue in that place.
    let again = stating(own_ticket(&host, &mut peer, &request).await);
    let (_, asked) = host.asked(&mut peer, &again, queued(TICKET)).await;
    let again = stating(kept_by(asked.place(&again)));
    // Under a wait of zero nothing is asked: the host's own engine decides
    // the request under a number of the mint, and its limit has no room.
    let unasked = host
        .engine
        .place_asked(&host.link, &host.objects, &again, Duration::ZERO);
    let asked = unasked.await;
    let refused = asked.place(&again).map(drop).expect_err("no room");
    assert_eq!(report(&mut peer).await, given_up(TICKET, Reason::Abandoned));
    let refusal = refused.refusal();
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    assert_eq!(again.refusal_amount(), Some(LimitAmount::Requests));
    drop(first);
    assert!(silent(&mut peer), "a refusal tells its controller nothing");
}
