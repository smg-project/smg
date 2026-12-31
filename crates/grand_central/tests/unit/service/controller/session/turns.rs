use std::future::Future as _;

use super::*;
use crate::{service::controller::session::session as run_session, store::GatewayId};

fn turns_of(frame: proto::ControllerFrame) -> (u64, Vec<u64>) {
    match frame.frame {
        Some(controller_frame::Frame::Turns(turns)) => (frame.term, turns.tickets),
        other => panic!("a Turns frame: {other:?}"),
    }
}

#[tokio::test]
async fn a_session_tells_the_turns_listed_for_its_gateway() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell(7);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let ahead = turns_of(session.frame().await);
    assert_eq!(ahead, (1, vec![7]), "listed ahead of the session");

    turns.tell(8);
    turns.tell(9);
    assert_eq!(turns_of(session.frame().await), (1, vec![8, 9]));

    for id in 100..1_130 {
        turns.tell(id);
    }
    let (_, first) = turns_of(session.frame().await);
    let (_, rest) = turns_of(session.frame().await);
    assert_eq!((first.len(), rest.len()), (1_024, 6));
    assert_eq!(
        (first[0], first[1_023], rest[0], rest[5]),
        (100, 1_123, 1_124, 1_129)
    );
}

#[tokio::test]
async fn a_replaced_session_leaves_its_gateways_turns_to_the_one_in_its_place() {
    let turns = Turned::default();
    let wake = turns.current_wake();
    turns.tell(7);
    turns.told().await;
    assert!(handed_on(Some((&turns, &wake)), true));
    let said = timeout(Duration::from_secs(5), turns.told()).await;
    said.expect("the word is said again for the newer session");
    assert_eq!(turns.take(), [7], "the list stands");

    assert!(
        !handed_on(Some((&turns, &wake)), false),
        "a session that stands"
    );
    let silent = timeout(Duration::from_millis(50), turns.told()).await;
    assert!(silent.is_err(), "no word where the session tells the list");
}

#[tokio::test]
async fn a_session_replaced_behind_its_wake_takes_no_turn_off_the_list() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let now = Instant::now();
    let welcome = || bed.shared.gateways.welcome(gateway, GATEWAY, 1, now);
    let seat = welcome().expect("a seat");
    let turns = bed.shared.turned_of(gateway);
    let wake = turns.current_wake();
    turns.tell(7);
    turns.told().await;
    assert!(
        !handed_on(Some((&turns, &wake)), seat.replaced()),
        "its seat stands"
    );

    let newer = welcome().expect("a seat");
    let theirs = bed.shared.turned_of(gateway);
    let their_wake = theirs.current_wake();
    let (sender, mut written) = mpsc::channel(OUT_QUEUE);
    let mut answers = Answers::over(sender, &bed.shared.gateways);
    let stands = tell_turns(Some((&turns, &wake)), || seat.replaced(), 1, &mut answers).await;
    assert!(!stands, "the seat is asked again where the list is taken");
    assert!(written.try_recv().is_err(), "no frame on its stream");

    let said = timeout(Duration::from_secs(5), theirs.told()).await;
    said.expect("the word is said again for the newer session");
    let stands = tell_turns(
        Some((&theirs, &their_wake)),
        || newer.replaced(),
        1,
        &mut answers,
    )
    .await;
    assert!(stands, "the newer session's seat");
    let frame = written.try_recv().expect("a frame").expect("no status");
    assert_eq!(turns_of(frame), (1, vec![7]), "the turn, told once");
}

#[tokio::test]
async fn a_session_of_an_older_version_is_told_no_turn() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell(7);
    let mut session = open(bed.addr).await;
    let mut offered = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = offered.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (2, 2);
    }
    session.send(offered).await;
    assert_eq!(session.status().await.0, Code::FailedPrecondition);
    assert_eq!(turns.take(), [7], "it stays listed");
}

#[tokio::test]
async fn a_turn_listed_under_a_closed_fence_is_not_told() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    assert!(bed.elector.release().expect("the release"));
    turns.tell(7);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert_eq!(turns.take(), [7], "it stays listed");
}

#[tokio::test]
async fn a_hand_given_back_hands_on_for_its_gateway() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let gateway = told(GATEWAY).gateway();
    let store = Arc::clone(&bed.store);
    store.set_term(1);
    store
        .issue(lease(gateway, 1, Instant::now()))
        .expect("a lease");
    let mut hand = bed.shared.hand(gateway);
    hand.back();
    hand.released(&a_released(1)).expect("the frame reads");
    assert_eq!(
        MemoryStore::get(&store, gateway, LeaseId(1)).map(|record| record.state),
        None,
        "the release reached the gateway's lease"
    );
}

fn has_turned(bed: &Bed, gateway: GatewayId) -> bool {
    bed.store
        .with_snapshot(|world| world.front().has_turned(gateway))
}

fn inbound_with(
    frame: &proto::GatewayFrame,
) -> (
    mpsc::Sender<Result<http_body::Frame<Bytes>, Status>>,
    Streaming<proto::GatewayFrame>,
) {
    let (sender, sent) = mpsc::channel(1);
    let size = u32::try_from(frame.encoded_len()).expect("a small frame");
    let mut bytes = vec![0];
    bytes.extend_from_slice(&size.to_be_bytes());
    frame.encode(&mut bytes).expect("a vector takes it");
    sender
        .try_send(Ok(http_body::Frame::data(Bytes::from(bytes))))
        .expect("the stream takes the frame");
    let inbound = Streaming::new_request(
        ProstCodec::<proto::ControllerFrame, proto::GatewayFrame>::default().decoder(),
        StreamBody::new(ReceiverStream::new(sent)),
        None,
        None,
    );
    (sender, inbound)
}

#[tokio::test]
async fn a_superseded_session_paused_past_the_sweep_does_not_recreate_a_turned_entry() {
    let grace = Duration::from_millis(20);
    let mut bed = bed_with(PATIENT, Some((grace, PRESENT_MAX)), None).await;
    bed.leads(1);
    applied(&bed, &spec(false));
    let principal = told(GATEWAY);
    let gateway = principal.gateway();
    assert!(!has_turned(&bed, gateway));

    // A 1-slot outbound channel fills on Welcome so `push(...).await` pauses right between
    // `seat.send_welcome` and `turned_for_session_unless`.
    let (_old_in, inbound) = inbound_with(&hello(GATEWAY));
    let (old_tx, mut old_out) = mpsc::channel(1);
    let mut old_answers = Answers::over(old_tx, &bed.shared.gateways);
    let mut old_fut = Box::pin(run_session(
        &bed.shared,
        &principal,
        inbound,
        &mut old_answers,
    ));
    assert!(
        old_fut
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending(),
        "old session paused after Welcome while push waits for outbound room"
    );
    assert!(
        !has_turned(&bed, gateway),
        "old session has not attached its Turned list yet"
    );

    // A replacement session supersedes the paused one, gets its entry and wake, then drops.
    let mut newer = Driven::over(&bed.shared);
    newer.hand(&hello(GATEWAY));
    match newer.poll() {
        Poll::Ready(Some(Ok(frame)))
            if matches!(frame.frame, Some(controller_frame::Frame::Welcome(_))) => {}
        other => panic!("replacement Welcome: {other:?}"),
    }
    match newer.poll() {
        Poll::Ready(Some(Ok(frame)))
            if matches!(frame.frame, Some(controller_frame::Frame::Spec(_))) => {}
        other => panic!("replacement Spec push: {other:?}"),
    }
    assert!(newer.poll().is_pending(), "replacement attached and parked");
    assert!(
        has_turned(&bed, gateway),
        "non-replaced session gets its entry"
    );
    bed.shared.turned_of(gateway).tell(7);
    match newer.poll() {
        Poll::Ready(Some(Ok(frame))) => assert_eq!(turns_of(frame), (1, vec![7])),
        other => panic!("non-replaced session gets its wake and turn: {other:?}"),
    }
    drop(newer);

    // Two grace periods sweep the gateway and remove its `Turned` entry even while `old_fut` lives.
    assert_eq!(
        bed.shared
            .gateways
            .sweep(Instant::now() + grace.saturating_mul(2) + Duration::from_millis(5)),
        1,
        "sweep lets the gateway go after two grace periods"
    );
    assert!(
        !has_turned(&bed, gateway),
        "let_go removed the Turned entry"
    );

    // Unblock `old_fut`'s `push(...).await`: it reaches attach while already replaced.
    let welcome = old_out.try_recv().expect("Welcome buffered").expect("ok");
    assert!(matches!(
        welcome.frame,
        Some(controller_frame::Frame::Welcome(_))
    ));
    let ended = old_fut
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()));
    match ended {
        Poll::Ready(Some(status)) => assert_eq!(status.code(), Code::Aborted),
        other => panic!("superseded session must end replaced on attach: {other:?}"),
    }
    assert!(
        !has_turned(&bed, gateway),
        "superseded session must not recreate a Turned entry after let_go"
    );
    drop(old_fut);
    assert!(!has_turned(&bed, gateway));

    // A fresh non-replaced session after the sweep still gets its entry and wake.
    let mut fresh = Driven::over(&bed.shared);
    fresh.hand(&hello(GATEWAY));
    match fresh.poll() {
        Poll::Ready(Some(Ok(frame)))
            if matches!(frame.frame, Some(controller_frame::Frame::Welcome(_))) => {}
        other => panic!("fresh Welcome: {other:?}"),
    }
    match fresh.poll() {
        Poll::Ready(Some(Ok(frame)))
            if matches!(frame.frame, Some(controller_frame::Frame::Spec(_))) => {}
        other => panic!("fresh Spec push: {other:?}"),
    }
    assert!(fresh.poll().is_pending(), "fresh session parked");
    assert!(has_turned(&bed, gateway));
    bed.shared.turned_of(gateway).tell(9);
    match fresh.poll() {
        Poll::Ready(Some(Ok(frame))) => assert_eq!(turns_of(frame), (1, vec![9])),
        other => panic!("fresh session gets its turn: {other:?}"),
    }

    // Direct boundary checks: session 0 or `replaced == true` never creates an entry.
    let absent = GatewayId(9_999);
    assert!(bed
        .shared
        .turned_for_session_unless(absent, 0, || false)
        .is_none());
    assert!(!has_turned(&bed, absent));
    assert!(bed
        .shared
        .turned_for_session_unless(absent, 1, || true)
        .is_none());
    assert!(!has_turned(&bed, absent));
    let (list, wake) = bed
        .shared
        .turned_for_session_unless(absent, 1, || false)
        .expect("unreplaced positive session creates entry");
    assert!(has_turned(&bed, absent));
    list.tell(11);
    timeout(Duration::from_secs(5), wake.notified())
        .await
        .expect("wake fires for non-replaced attach");
    assert_eq!(list.take(), [11]);
}
