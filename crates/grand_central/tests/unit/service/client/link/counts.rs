//! The count of gateways that a controller's frames state, as the link
//! keeps it for the reader of the controller's pushes.

use super::*;

/// The controller's ends of a session's two streams.
type Ends = (
    mpsc::UnboundedSender<Result<ControllerFrame, Status>>,
    mpsc::UnboundedSender<Result<DecideAnswer, Status>>,
);

/// The count the link keeps, once it differs from the one `counts` read
/// last.
async fn next(counts: &mut watch::Receiver<u32>) -> u32 {
    within(counts.changed()).await.expect("the link stands");
    *counts.borrow_and_update()
}

/// The count the link keeps now.
fn kept(link: &Link) -> u32 {
    *link.gateways().borrow()
}

/// The link keeps the count that a frame's envelope states, in a frame
/// with no member and beside a member. A frame that states 0 leaves the
/// count standing, and one that states it again wakes no reader: the term
/// of each is read all the same. A frame under a term below the floor ends
/// the session, and its count is not kept. The count stands across the
/// session's end, and the next session's frames replace it. The peer's
/// welcome states a count of 0, as a controller that holds none yet does:
/// the link holds none until a frame states one.
#[tokio::test]
async fn the_link_keeps_the_count_of_gateways_that_a_frame_stated_last() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "no frame stated a count");

    peer.counting(WELCOME_TERM, 3, None);
    assert_eq!(next(&mut counts).await, 3, "a frame with no member");
    let push = controller_frame::Frame::Spec(SpecPush::default());
    peer.counting(WELCOME_TERM, 4, Some(push));
    assert_eq!(next(&mut counts).await, 4, "beside a member");

    peer.counting(WELCOME_TERM + 1, 0, None);
    peer.at_term(WELCOME_TERM + 1).await;
    peer.counting(WELCOME_TERM + 2, 4, None);
    peer.at_term(WELCOME_TERM + 2).await;
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
    assert_eq!(kept(&peer.link), 4, "the count before stands");

    // A reader that comes late has seen the count that stands.
    let late = peer.link.gateways();
    assert_eq!((*late.borrow(), late.has_changed().ok()), (4, Some(false)));

    let link = peer.link.clone();
    closes(&link, || peer.counting(WELCOME_TERM, 9, None)).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::BelowFloor { term: 4, floor: 6 })
    ));
    assert_eq!(kept(&link), 4, "a frame below the floor states nothing");

    // The link's next session: the count stands until a frame states one.
    drop(peer.redial(1));
    assert_eq!(kept(&link), 4);
    peer.counting(WELCOME_TERM + 2, 2, None);
    assert_eq!(next(&mut counts).await, 2);
}

/// A session of `link` whose welcome came under `term` and stated
/// `gateways` on its envelope: no count at all, as the welcome of a
/// controller before the field does, or a count that can be 0. The
/// streams of the session stay open while the answer is held.
fn welcomed_under(link: &Link, term: u64, gateways: Option<u32>) -> Ends {
    let seat = seated(link);
    let (controller, session) = mpsc::unbounded_channel();
    let (decide, decisions) = mpsc::unbounded_channel();
    link.shared.welcomed(seat.session(), term, gateways);
    link.shared
        .start(
            seat.session(),
            welcome(1, GRACE),
            term,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(decisions),
        )
        .expect("the seated session starts");
    drop(seat);
    (controller, decide)
}

/// The count that a welcome's envelope states is kept as a later frame's
/// is. A welcome that states 0 leaves the count before standing, and so
/// does one under a term below the floor: a replica that leads no more
/// states nothing.
#[tokio::test]
async fn the_link_keeps_the_count_that_a_welcome_states() {
    let link = Link::idle();
    assert_eq!(kept(&link), 0, "no session yet");

    let first = welcomed_under(&link, WELCOME_TERM, Some(3));
    assert_eq!((kept(&link), link.term_floor()), (3, WELCOME_TERM));
    let unstated = welcomed_under(&link, WELCOME_TERM + 1, Some(0));
    assert_eq!((kept(&link), link.term_floor()), (3, WELCOME_TERM + 1));

    let stale = welcomed_under(&link, WELCOME_TERM, Some(9));
    assert_eq!((kept(&link), link.term_floor()), (3, WELCOME_TERM + 1));
    let later = welcomed_under(&link, WELCOME_TERM + 1, Some(5));
    assert_eq!(kept(&link), 5);
    drop((first, unstated, stale, later));
}

/// A controller of a build before the field states no count on any frame,
/// its welcome's among them. The link reads that off the welcome: it holds
/// one host from there, with no wait, and its gateway takes the whole. A
/// count that a later frame states takes that one's place. The next
/// welcome that states none makes the link one host once more, whatever
/// count it held: under a controller that states none that count would
/// stand for good.
#[tokio::test]
async fn a_link_holds_one_host_at_the_welcome_of_a_controller_that_states_no_count() {
    let link = Link::idle();
    let mut counts = link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "no session yet");

    let (controller, decide) = welcomed_under(&link, WELCOME_TERM, None);
    assert_eq!(counts.has_changed().ok(), Some(true), "at the welcome");
    assert_eq!(*counts.borrow_and_update(), 1, "one host alone");

    let counted = ControllerFrame {
        term: WELCOME_TERM,
        gateways: Some(3),
        ..ControllerFrame::default()
    };
    controller.send(Ok(counted)).expect("the session reads");
    assert_eq!(next(&mut counts).await, 3, "the later count stands");

    let older = welcomed_under(&link, WELCOME_TERM, None);
    assert_eq!(next(&mut counts).await, 1, "whatever count it held");
    drop((controller, decide, older));
}

/// A welcome under a term below the floor says nothing of its controller:
/// one that states no count leaves the link as it was, with none.
#[tokio::test]
async fn a_welcome_below_the_floor_says_nothing_of_its_controllers_count() {
    let link = Link::idle();
    let leader = welcomed_under(&link, WELCOME_TERM + 1, Some(0));
    let stale = welcomed_under(&link, WELCOME_TERM, None);
    assert_eq!((kept(&link), link.term_floor()), (0, WELCOME_TERM + 1));
    drop((leader, stale));
}

/// The welcome of a session that never starts raises the floor all the
/// same: its count is kept under its term, and a later welcome under a
/// term below it states nothing. Nor does the welcome of a session whose
/// seat a later dial took.
#[tokio::test]
async fn a_welcome_that_starts_no_session_holds_the_floor_of_its_count() {
    let link = Link::idle();
    let seat = seated(&link);
    let shared = &link.shared;
    shared.welcomed(seat.session(), WELCOME_TERM + 1, Some(4));
    drop(seat);
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));

    let stale = welcomed_under(&link, WELCOME_TERM, Some(9));
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));

    // A dial that lost its seat to a later one reads its welcome late.
    let first = seated(&link);
    let (lost, second) = (first.session(), seated(&link));
    shared.welcomed(lost, WELCOME_TERM + 2, Some(7));
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));
    drop((stale, first, second));
}

/// A controller that states its count writes 0 while it holds none, for a
/// grace period behind its take. The link awaits the count while that
/// session stands, however long: no time makes it one host. The count
/// that comes is kept, late as it is.
#[tokio::test(start_paused = true)]
async fn a_link_awaits_the_count_while_its_session_stands() {
    let peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "the welcome stated 0");

    tokio::time::sleep(GRACE * 100).await;
    assert_eq!(kept(&peer.link), 0, "the count is awaited");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
    peer.counting(WELCOME_TERM, 4, None);
    assert_eq!(next(&mut counts).await, 4);
}

/// A session of a controller that states its count ended while the link
/// held none: the controller left ahead of its first count. The link
/// awaits the next welcome for one grace period, the one that the ended
/// session's welcome stated, and holds none meanwhile. With no welcome by
/// then no controller is in reach, and the link holds one host. A count
/// that a later session's frame states takes that one's place.
#[tokio::test(start_paused = true)]
async fn a_link_with_no_session_for_a_grace_period_holds_one_host() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "the welcome stated 0");

    peer.end_session().await;
    tokio::time::sleep(GRACE - Duration::from_millis(1)).await;
    assert_eq!(kept(&peer.link), 0, "inside the grace period");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
    assert_eq!(next(&mut counts).await, 1, "one host alone");

    drop(peer.redial(1));
    assert_eq!(kept(&peer.link), 1, "the next welcome stated 0");
    peer.counting(WELCOME_TERM, 3, None);
    assert_eq!(next(&mut counts).await, 3, "the later count stands");
}

/// A welcome inside that grace period voids the wait: the link awaits the
/// new session's count, and holds none past the period's end. Each
/// session's end starts a period of its own: where the second session
/// ends too, the link holds one host a grace period behind that end.
#[tokio::test(start_paused = true)]
async fn a_welcome_inside_the_grace_period_keeps_the_link_awaiting() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "the welcome stated 0");

    peer.end_session().await;
    tokio::time::sleep(GRACE / 2).await;
    drop(peer.redial(1));
    tokio::time::sleep(GRACE).await;
    assert_eq!(kept(&peer.link), 0, "the new session's count is awaited");

    peer.end_session().await;
    tokio::time::sleep(GRACE - Duration::from_millis(1)).await;
    assert_eq!(kept(&peer.link), 0, "inside the second end's period");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
    assert_eq!(next(&mut counts).await, 1, "one host alone");
}

/// A link that holds a count keeps it with no session, however long: the
/// count stated last is its best word of the gateways.
#[tokio::test(start_paused = true)]
async fn a_link_that_holds_a_count_keeps_it_with_no_session() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    peer.counting(WELCOME_TERM, 4, None);
    assert_eq!(next(&mut counts).await, 4);

    peer.end_session().await;
    tokio::time::sleep(GRACE * 3).await;
    assert_eq!(kept(&peer.link), 4, "the count stands with no session");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
}

/// A controller can welcome a session and then refuse its decide stream:
/// that session never starts. Its welcome stated the controller's count
/// all the same, and the link keeps it. So the session before, which
/// ended with no count, makes the link no host alone a grace period
/// later: a controller in reach stated its count since.
#[tokio::test(start_paused = true)]
async fn the_count_of_a_welcome_stands_though_its_session_never_starts() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.gateways();
    assert_eq!(*counts.borrow_and_update(), 0, "the welcome stated 0");

    peer.end_session().await;
    tokio::time::sleep(GRACE / 2).await;
    let seat = seated(&peer.link);
    let shared = &peer.link.shared;
    shared.welcomed(seat.session(), WELCOME_TERM, Some(4));
    // The decide stream's open failed: the dial lets its session go.
    drop(seat);
    assert_eq!(next(&mut counts).await, 4, "kept at the welcome");

    tokio::time::sleep(GRACE).await;
    assert_eq!(kept(&peer.link), 4, "the ended session's period passed");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
}

/// The reader that stays a grace period for the next welcome holds its
/// session's stream no more: the call of a session that ended is let go
/// at that end, and not a grace period later.
#[tokio::test(start_paused = true)]
async fn the_reader_that_awaits_a_welcome_lets_its_sessions_stream_go() {
    let link = Link::idle();
    let (controller, decide) = welcomed_under(&link, WELCOME_TERM, Some(0));
    assert!(!controller.is_closed(), "the reader holds its stream");

    let left = Err(Status::unavailable("the controller left"));
    closes(&link, || controller.send(left).expect("a reader")).await;
    assert!(controller.is_closed(), "ahead of the grace period's end");
    assert_eq!(kept(&link), 0, "the reader stays for a welcome");
    drop(decide);
}

/// Each hello of a link says that it reads its counts
/// (`Hello.reads_counts`): the link's reader reads every frame of its
/// session. So its controller tells it each count that moves, whether or
/// not a document is ever pushed to it. A link that holds nothing and took
/// no document says so too.
#[test]
fn every_hello_of_a_link_says_that_it_reads_its_counts() {
    let link = Link::idle();
    let mut frames = link.shared.hello(GATEWAY, LEADER_TERM, 0).into_iter();
    let first = frames.next().expect("the hello");
    let Some(gateway_frame::Frame::Hello(hello)) = first.frame else {
        panic!("the first frame is the hello: {first:?}");
    };
    assert!(hello.reads_counts, "{hello:?}");
    assert_eq!(hello.generation, 0, "it took no document");
}
