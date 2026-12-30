use super::*;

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
    let welcome = session.frame().await;
    let welcomed = matches!(welcome.frame, Some(controller_frame::Frame::Welcome(_)));
    assert!(welcomed, "{welcome:?}");
    let silent = timeout(Duration::from_millis(100), session.answers.message()).await;
    assert!(silent.is_err(), "no frame behind the Welcome: {silent:?}");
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
