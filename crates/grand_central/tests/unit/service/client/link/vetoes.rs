//! The link's vetoes: on a session and in a hello, their bound, their kinds,
//! the breaker's window and which workers bear one.

use super::*;

const LIVENESS: gateway_veto::Kind = gateway_veto::Kind::Liveness;

/// A veto frame as the link says it: a length of zero is a lift.
fn veto_frame(worker: u64, kind: gateway_veto::Kind, for_micros: u32) -> gateway_frame::Frame {
    gateway_frame::Frame::Veto(GatewayVeto {
        worker_id: worker,
        kind: kind.into(),
        for_micros,
        clear: for_micros == 0,
    })
}

/// A veto rides the session that stands, as one frame with its length. A
/// length of zero lifts it, kept or not. A length past the frame's field
/// is said as the field's most, and one under a microsecond as one. The
/// kind that is none is refused, and nothing is sent.
#[tokio::test]
async fn a_veto_rides_the_session_that_stands_and_a_zero_length_lifts_it() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();

    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    let frame = veto_frame(7, BREAKER, 30_000_000);
    assert_eq!((said.seq, said.frame), (2, Some(frame)));

    let two_hours = Duration::from_secs(7_200);
    link.veto(WorkerId(7), LIVENESS, two_hours).expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, LIVENESS, u32::MAX)));

    // A length under a microsecond is no lift: zero alone lifts.
    link.veto(WorkerId(7), BREAKER, Duration::from_nanos(1))
        .expect("a veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 1)));

    link.veto(WorkerId(7), BREAKER, Duration::ZERO)
        .expect("a lift");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 0)));
    link.veto(WorkerId(9), BREAKER, Duration::ZERO)
        .expect("a lift of a veto the link does not hold");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(9, BREAKER, 0)));

    let none = gateway_veto::Kind::Unspecified;
    let refused = link.veto(WorkerId(7), none, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::NoKind));
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// Every hello of the link lists the vetoes that stand, whole, each with
/// the time it has left. A lifted veto and one whose end passed are in no
/// list. A veto said again stands until the later call's end. No veto
/// waits in the line.
#[tokio::test(start_paused = true)]
async fn every_hello_lists_the_vetoes_that_stand_with_the_time_each_has_left() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let ten_seconds = Duration::from_secs(10);
    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto");
    link.veto(WorkerId(7), LIVENESS, ten_seconds)
        .expect("a veto");
    link.veto(WorkerId(8), BREAKER, HALF_MINUTE)
        .expect("a veto");
    link.veto(WorkerId(9), BREAKER, Duration::from_secs(5))
        .expect("a veto");
    link.veto(WorkerId(8), BREAKER, Duration::ZERO)
        .expect("a lift");
    advance(Duration::from_secs(6)).await;
    link.veto(WorkerId(7), LIVENESS, ten_seconds)
        .expect("a veto said again");

    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    let stand = [(7, BREAKER, 24_000_000), (7, LIVENESS, 10_000_000)];
    assert_eq!(listed(first), stand);
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

/// A veto writes the link's table first and finds a queue second. Said
/// with no session, it is sent nowhere and the next hello lists it. Said
/// between a hello's build and its welcome, it follows that hello as a
/// frame. Where that open then fails, the next hello lists it.
#[tokio::test(start_paused = true)]
async fn a_veto_said_ahead_of_a_welcome_follows_the_hello_and_the_next_hello_lists_it() {
    let link = Link::idle();
    link.veto(WorkerId(5), BREAKER, HALF_MINUTE)
        .expect("a veto with no session");

    let (seat, mut frames) = opening(&link);
    link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
        .expect("a veto ahead of the welcome");
    let first = within(frames.next()).await;
    assert_eq!(listed(first), [(5, BREAKER, 30_000_000)]);
    let said = within(frames.next()).await.expect("a frame");
    let frame = veto_frame(7, BREAKER, 30_000_000);
    assert_eq!((said.seq, said.frame), (2, Some(frame)));
    assert!(poll(pin!(frames.next())).is_pending());

    // The open fails: the session is let go with what it queued.
    drop(seat);
    advance(Duration::from_secs(10)).await;
    let (_seat, mut frames) = opening(&link);
    let first = within(frames.next()).await;
    let stand = [(5, BREAKER, 20_000_000), (7, BREAKER, 20_000_000)];
    assert_eq!(listed(first), stand);
}

/// The link holds as many vetoes that stand as a controller keeps for one
/// gateway, and refuses one more: no hello of the link lists more than
/// the controller takes. A veto of a kind that stands and a lift are never
/// refused so. A lift makes room, and so does an end that passed.
#[tokio::test(start_paused = true)]
async fn the_link_holds_no_more_vetoes_than_a_controller_keeps_for_one_gateway() {
    let link = Link::idle();
    let most = u64::try_from(VETOES_MAX).expect("a bound in range");
    for worker in 0..most {
        link.veto(WorkerId(worker), BREAKER, HALF_MINUTE)
            .expect("a veto inside the bound");
    }
    let refused = link.veto(WorkerId(most), BREAKER, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::Full));
    link.veto(WorkerId(3), BREAKER, Duration::from_secs(60))
        .expect("a veto of a kind that stands");
    link.veto(WorkerId(most), BREAKER, Duration::ZERO)
        .expect("a lift");
    let (seat, mut frames) = opening(&link);
    assert_eq!(listed(within(frames.next()).await).len(), VETOES_MAX);
    drop(seat);

    link.veto(WorkerId(4), BREAKER, Duration::ZERO)
        .expect("a lift");
    link.veto(WorkerId(most), BREAKER, HALF_MINUTE)
        .expect("the lift made room");
    let refused = link.veto(WorkerId(most + 1), BREAKER, HALF_MINUTE);
    assert_eq!(refused, Err(VetoRefused::Full));

    advance(Duration::from_secs(31)).await;
    link.veto(WorkerId(most + 1), BREAKER, HALF_MINUTE)
        .expect("the vetoes whose end passed made room");
    let (_seat, mut frames) = opening(&link);
    let stand = [(3, BREAKER, 29_000_000), (most + 1, BREAKER, 30_000_000)];
    assert_eq!(listed(within(frames.next()).await), stand);
}

/// A veto that meets a full queue ends the session, as a report does, and
/// the next hello lists it.
#[tokio::test]
async fn a_veto_that_meets_a_full_queue_ends_the_session_and_the_next_hello_lists_it() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    let said = || {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the link keeps");
    };
    closes(&link, said).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    drop(peer.redial(1));
    let stand: Vec<_> = listed(within(peer.reports.next()).await)
        .into_iter()
        .map(|(worker, kind, _)| (worker, kind))
        .collect();
    assert_eq!(stand, [(7, BREAKER)]);
}

/// A session whose welcome has not come takes vetoes while its queue keeps
/// the line's room. So every report that waited leaves at its start,
/// behind the most vetoes it took. One veto more lets the session go: its
/// dial fails by the full queue's name, and the next hello lists the veto.
#[tokio::test]
async fn vetoes_ahead_of_a_welcome_leave_the_room_the_line_starts_with() {
    let link = Link::idle();
    for lease in 0..LINE {
        link.queue_frame(gone(u64::try_from(lease).expect("a lease in range")));
    }
    let (seat, _frames) = opening(&link);
    for _ in 0..FRAME_QUEUE - LINE {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the seated session takes");
    }
    let (_controller, session) = mpsc::unbounded_channel();
    let (_decide, decisions) = mpsc::unbounded_channel();
    let started = link.shared.start(
        seat.session(),
        welcome(1, Duration::ZERO),
        WELCOME_TERM,
        UnboundedReceiverStream::new(session),
        UnboundedReceiverStream::new(decisions),
    );
    assert!(started.is_some());
    assert!(link.shared.state().line.is_empty());
    drop(seat);

    let link = Link::idle();
    let (seat, _frames) = opening(&link);
    for _ in 0..=FRAME_QUEUE - LINE {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("a veto the link keeps");
    }
    assert!(!link.shared.state().is_current(seat.session()));
    let why = link.shared.unstarted(seat.session());
    assert!(matches!(why, Error::FrameQueueFull), "{why:?}");
    drop(seat);
    let (_seat, mut frames) = opening(&link);
    let stand: Vec<_> = listed(within(frames.next()).await)
        .into_iter()
        .map(|(worker, kind, _)| (worker, kind))
        .collect();
    assert_eq!(stand, [(7, BREAKER)]);
}

/// A breaker's open window is said once. The crate's own saying of it
/// sends one frame, and a second reading of that window's end sends none:
/// the same end, one inside the grain of the breaker's clock, or an
/// earlier one. Another worker's window is its own. A later end is another
/// window's and is said. A veto the link holds to a later end stands as it
/// is. The word that turns the saying on reaches every clone. The link's
/// next session is seated with no veto of the breaker's kind: its hello
/// lists none, and a window still open is said again there.
#[tokio::test(start_paused = true)]
async fn a_breakers_window_is_said_once_and_a_later_window_again() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    assert!(!link.says_breaker_vetoes(), "a link that was not told");
    peer.link.say_breaker_vetoes();
    assert!(link.says_breaker_vetoes(), "a clone hears the word");
    let (session, _) = link.standing_session().expect("a session stands");

    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
    link.veto_window(WorkerId(7), HALF_MINUTE + WINDOW_GRAIN, &[], session);
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    link.veto_window(WorkerId(7), Duration::from_secs(29), &[], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "one frame");

    link.veto_window(WorkerId(8), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(8, BREAKER, 30_000_000)));

    link.veto(WorkerId(9), BREAKER, Duration::from_secs(60))
        .expect("a host's own veto");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(9, BREAKER, 60_000_000)));
    link.veto_window(WorkerId(9), HALF_MINUTE, &[], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "a later end");

    // The window passed, and the breaker opened again.
    advance(Duration::from_secs(31)).await;
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));

    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    assert!(listed(first).is_empty(), "none of the breaker's kind");
    let (next, _) = link.standing_session().expect("a session stands");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], next);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
}

/// On a link that says its breaker's vetoes itself, a veto of the
/// breaker's kind stands for one session: that session's welcome counted
/// it, and the next welcome can name another gateway. The next session is
/// seated with none, the crate's own or one the host said itself. Its
/// hello lists the host's veto of the other kind alone, and the link
/// bears no other. A link that was not told keeps every veto of its host
/// through a redial.
#[tokio::test(start_paused = true)]
async fn a_veto_of_the_breakers_kind_ends_with_its_session_where_the_crate_says_them() {
    use crate::{document::spec::AppliedSpec, engine::InProcess};

    let settings = |frame: Option<&GatewayFrame>| match frame.and_then(|frame| frame.frame.as_ref())
    {
        Some(gateway_frame::Frame::Hello(hello)) => hello.settings_digest.clone(),
        _ => panic!("the first frame is a Hello"),
    };
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.read_spec_from(InProcess::new(AppliedSpec::unbound()).digest_in_force());
    link.state_breaker_settings(Default::default());
    link.veto(WorkerId(8), BREAKER, HALF_MINUTE)
        .expect("a host's veto");
    link.veto(WorkerId(9), LIVENESS, HALF_MINUTE)
        .expect("a host's veto");
    drop(peer.redial(1));
    let first = within(peer.reports.next()).await;
    let before = settings(first.as_ref());
    assert_eq!(before.len(), 32);
    let both = [(8, BREAKER, 30_000_000), (9, LIVENESS, 30_000_000)];
    assert_eq!(listed(first), both, "a link that was not told");

    link.say_breaker_vetoes();
    let (session, _) = link.standing_session().expect("a session stands");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    assert!(link.vetoed(WorkerId(7)), "the crate's own saying");
    drop(peer.redial_as(1, Some("gateway-b")));
    let first = within(peer.reports.next()).await;
    assert_eq!(
        settings(first.as_ref()),
        before,
        "only the veto list changed"
    );
    assert_eq!(listed(first), [(9, LIVENESS, 30_000_000)]);
    assert!(!link.vetoed(WorkerId(7)), "the crate's own saying");
    assert!(!link.vetoed(WorkerId(8)), "the host's veto of that kind");
    assert!(
        link.vetoed(WorkerId(9)),
        "the host's veto of the other kind"
    );
}

/// The crate's saying is counted and said under one session. A window's
/// veto counted under a session that was let go since is said nowhere and
/// kept nowhere. Ahead of the next session's welcome its queue takes no
/// frame behind the hello: that welcome can name a gateway the count did
/// not read. Behind the welcome the old count is not said either. No
/// session stands in between, so none is there to count under. A count
/// under the session that stands is said.
#[tokio::test(start_paused = true)]
async fn a_window_counted_under_one_session_is_not_said_under_the_next() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let own = gateway_id(GATEWAY);
    let (counted, gateway) = link.standing_session().expect("a session stands");
    assert_eq!(gateway, Some(own));

    // The link is dialed again: its next session is seated, and that
    // session's welcome has not come.
    let (seat, mut frames) = opening(&link);
    assert_eq!(link.standing_session(), None, "no session stands");
    assert_eq!(link.gateway(), Some(own), "the last welcome is kept");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], counted);
    assert!(!link.vetoed(WorkerId(7)), "nothing is kept");
    let first = within(frames.next()).await;
    assert!(listed(first).is_empty(), "the hello lists none");
    assert!(poll(pin!(frames.next())).is_pending(), "the hello alone");
    drop(seat);

    // The next session is welcomed under another subject.
    drop(peer.redial_as(1, Some("gateway-b")));
    peer.read_hello().await;
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], counted);
    assert!(!link.vetoed(WorkerId(7)), "nothing is kept");
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");

    let (stands, gateway) = link.standing_session().expect("a session stands");
    assert_eq!(gateway, Some(gateway_id("gateway-b")));
    assert_ne!(stands, counted, "another session");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], stands);
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(7, BREAKER, 30_000_000)));
}

/// The link's list of a veto's kinds is the contract's: every kind the
/// contract names but the unspecified one, in the contract's order. A kind
/// the contract gains fails here until the list holds it, so every read
/// of whether a worker is vetoed asks it too.
#[test]
fn the_links_kinds_of_a_veto_are_the_contracts() {
    let named: Vec<gateway_veto::Kind> = (0..=i32::from(u8::MAX))
        .filter_map(|number| gateway_veto::Kind::try_from(number).ok())
        .filter(|kind| *kind != gateway_veto::Kind::Unspecified)
        .collect();
    assert_eq!(named, VETO_KINDS);
}

/// The link reads which workers bear a veto of its own, of any kind: one
/// whose window the crate said and one the host vetoed itself, of either
/// kind, each until its end. A veto its host lifted and one whose end
/// passed are none. A window's veto is said beside workers that bear
/// none, and not beside one that bears a veto of either kind: the write
/// tests them itself.
#[tokio::test(start_paused = true)]
async fn the_link_reads_which_workers_bear_a_veto_of_any_kind() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let (session, _) = link.standing_session().expect("a session stands");
    assert!(!link.vetoed(WorkerId(7)), "no veto was said");
    link.veto_window(WorkerId(7), HALF_MINUTE, &[], session);
    let minute = Duration::from_secs(60);
    link.veto(WorkerId(8), BREAKER, minute)
        .expect("a host's veto");
    link.veto(WorkerId(9), LIVENESS, minute)
        .expect("a host's veto");
    assert!(link.vetoed(WorkerId(7)), "the crate's own saying");
    assert!(link.vetoed(WorkerId(8)), "the host's own veto");
    assert!(
        link.vetoed(WorkerId(9)),
        "the host's veto of the other kind"
    );
    link.veto(WorkerId(8), BREAKER, Duration::ZERO)
        .expect("a lift");
    assert!(!link.vetoed(WorkerId(8)), "a lifted veto");
    // Beside a worker that bears a veto nothing is said, of either kind,
    // and beside ones that bear none it is.
    for _ in 0..4 {
        within(peer.reports.next())
            .await
            .expect("a frame said above");
    }
    let shorter = Duration::from_secs(20);
    let beside = [WorkerId(8), WorkerId(7)];
    link.veto_window(WorkerId(10), shorter, &beside, session);
    assert!(!link.vetoed(WorkerId(10)), "beside a vetoed worker");
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");
    let beside = [WorkerId(8), WorkerId(9)];
    link.veto_window(WorkerId(10), shorter, &beside, session);
    assert!(
        !link.vetoed(WorkerId(10)),
        "beside a worker of the other kind"
    );
    assert!(poll(pin!(peer.reports.next())).is_pending(), "no frame");
    let beside = [WorkerId(8), WorkerId(11)];
    link.veto_window(WorkerId(10), HALF_MINUTE, &beside, session);
    assert!(link.vetoed(WorkerId(10)), "beside free workers");
    let said = within(peer.reports.next()).await.expect("a frame");
    assert_eq!(said.frame, Some(veto_frame(10, BREAKER, 30_000_000)));
    advance(Duration::from_secs(31)).await;
    assert!(!link.vetoed(WorkerId(7)), "the window passed");
}
