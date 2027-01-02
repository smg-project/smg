//! The link checks the term before reading the gateway count on a welcome or later frame.
//! Below the floor the count is ignored. Zero preserves the last count, even in a new term.

use super::*;
use crate::service::proto::{HashingPush, ModelHashing};

type Ends = (
    mpsc::UnboundedSender<Result<ControllerFrame, Status>>,
    mpsc::UnboundedSender<Result<DecideAnswer, Status>>,
);

async fn next(counts: &mut watch::Receiver<(u32, Option<u64>)>) -> u32 {
    within(counts.changed()).await.expect("the link stands");
    counts.borrow_and_update().0
}

fn kept(link: &Link) -> u32 {
    link.serving_bounds().borrow().0
}

#[tokio::test]
async fn the_link_keeps_the_count_of_gateways_that_a_frame_stated_last() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "no frame stated a count");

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

    let late = peer.link.serving_bounds();
    assert_eq!((late.borrow().0, late.has_changed().ok()), (4, Some(false)));

    let link = peer.link.clone();
    closes(&link, || peer.counting(WELCOME_TERM, 9, None)).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::BelowFloor { term: 4, floor: 6 })
    ));
    assert_eq!(kept(&link), 4, "a frame below the floor states nothing");

    drop(peer.redial(1));
    assert_eq!(kept(&link), 4);
    peer.counting(WELCOME_TERM + 2, 2, None);
    assert_eq!(next(&mut counts).await, 2);
}

/// A `HashingPush` updates both the frame envelope and the link's told block sizes.
#[tokio::test]
async fn a_frame_that_tells_block_sizes_is_read_by_its_term_and_its_count_alone() {
    let peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    let models = vec![ModelHashing {
        model: "model-a".to_owned(),
        block_size: 256,
        ..Default::default()
    }];
    let push = controller_frame::Frame::Hashing(HashingPush { models });
    peer.counting(WELCOME_TERM + 1, 3, Some(push));
    assert_eq!(next(&mut counts).await, 3);
    assert_eq!(peer.link.term_floor(), WELCOME_TERM + 1);
    assert_eq!(peer.link.hashing_block_size("model-a"), Some(256));
    assert!(peer.link.ended().is_none(), "the session stands");
}

/// Hold both senders to keep the session streams open.
/// `None` models a controller that never sends counts. `Some(0)` means it has no count yet.
fn welcomed_under(link: &Link, term: u64, gateways: Option<u32>) -> Ends {
    welcomed_with_bounds(link, term, (gateways, None))
}

fn welcome_with(hashing: Vec<ModelHashing>) -> Arc<Welcome> {
    Arc::new(Welcome {
        hashing,
        ..welcome(1, GRACE)
    })
}

fn welcomed_with_bounds(link: &Link, term: u64, bounds: (Option<u32>, Option<u64>)) -> Ends {
    let seat = seated(link);
    let (controller, session) = mpsc::unbounded_channel();
    let (decide, decisions) = mpsc::unbounded_channel();
    let w = welcome_with(Vec::new());
    link.shared.welcomed(seat.session(), term, bounds, &w);
    link.shared
        .start(
            seat.session(),
            w,
            term,
            UnboundedReceiverStream::new(session),
            UnboundedReceiverStream::new(decisions),
        )
        .expect("the seated session starts");
    drop(seat);
    (controller, decide)
}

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

#[tokio::test]
async fn a_link_holds_one_host_at_the_welcome_of_a_controller_that_states_no_count() {
    let link = Link::idle();
    let mut counts = link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "no session yet");

    let (controller, decide) = welcomed_under(&link, WELCOME_TERM, None);
    assert_eq!(counts.has_changed().ok(), Some(true), "at the welcome");
    assert_eq!(counts.borrow_and_update().0, 1, "one host alone");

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

#[tokio::test]
async fn a_welcome_below_the_floor_says_nothing_of_its_controllers_count() {
    let link = Link::idle();
    let leader = welcomed_under(&link, WELCOME_TERM + 1, Some(0));
    let stale = welcomed_under(&link, WELCOME_TERM, None);
    assert_eq!((kept(&link), link.term_floor()), (0, WELCOME_TERM + 1));
    drop((leader, stale));
}

#[tokio::test]
async fn a_welcome_that_starts_no_session_holds_the_floor_of_its_count() {
    let link = Link::idle();
    let seat = seated(&link);
    let shared = &link.shared;
    shared.welcomed(
        seat.session(),
        WELCOME_TERM + 1,
        (Some(4), None),
        &welcome_with(Vec::new()),
    );
    drop(seat);
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));

    let stale = welcomed_under(&link, WELCOME_TERM, Some(9));
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));

    let first = seated(&link);
    let (lost, second) = (first.session(), seated(&link));
    shared.welcomed(
        lost,
        WELCOME_TERM + 2,
        (Some(7), None),
        &welcome_with(Vec::new()),
    );
    assert_eq!((kept(&link), link.term_floor()), (4, WELCOME_TERM + 1));
    drop((stale, first, second));
}

#[tokio::test]
async fn a_welcome_below_the_floor_or_from_a_stale_session_leaves_told_block_sizes_alone() {
    let sized = |block_size| {
        vec![ModelHashing {
            model: "model-a".to_owned(),
            block_size,
            ..ModelHashing::default()
        }]
    };
    let link = Link::idle();
    let shared = &link.shared;
    let seat = seated(&link);
    shared.welcomed(
        seat.session(),
        WELCOME_TERM + 1,
        (Some(2), None),
        &welcome_with(sized(256)),
    );
    drop(seat);
    assert_eq!(link.hashing_block_size("model-a"), Some(256));

    // Below-floor welcome must leave told sizes intact.
    let stale_term = seated(&link);
    shared.welcomed(
        stale_term.session(),
        WELCOME_TERM,
        (Some(2), None),
        &welcome_with(sized(64)),
    );
    drop(stale_term);
    assert_eq!(link.hashing_block_size("model-a"), Some(256));

    // Stale-session welcome must leave told sizes intact.
    let first = seated(&link);
    let (lost, second) = (first.session(), seated(&link));
    shared.welcomed(
        lost,
        WELCOME_TERM + 2,
        (Some(2), None),
        &welcome_with(sized(32)),
    );
    assert_eq!(link.hashing_block_size("model-a"), Some(256));

    // Accepted empty welcome clears told sizes even when the session never starts.
    shared.welcomed(
        second.session(),
        WELCOME_TERM + 2,
        (Some(2), None),
        &welcome_with(Vec::new()),
    );
    assert_eq!(link.hashing_block_size("model-a"), None);
    drop((first, second));
}

#[tokio::test(start_paused = true)]
async fn a_link_awaits_the_count_while_its_session_stands() {
    let peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "the welcome stated 0");

    tokio::time::sleep(GRACE * 100).await;
    assert_eq!(kept(&peer.link), 0, "the count is awaited");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
    peer.counting(WELCOME_TERM, 4, None);
    assert_eq!(next(&mut counts).await, 4);
}

#[tokio::test(start_paused = true)]
async fn a_link_with_no_session_for_a_grace_period_holds_one_host() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "the welcome stated 0");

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

#[tokio::test(start_paused = true)]
async fn a_welcome_inside_the_grace_period_keeps_the_link_awaiting() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "the welcome stated 0");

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

#[tokio::test(start_paused = true)]
async fn a_link_that_holds_a_count_keeps_it_with_no_session() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    peer.counting(WELCOME_TERM, 4, None);
    assert_eq!(next(&mut counts).await, 4);

    peer.end_session().await;
    tokio::time::sleep(GRACE * 3).await;
    assert_eq!(kept(&peer.link), 4, "the count stands with no session");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
}

#[tokio::test(start_paused = true)]
async fn the_count_of_a_welcome_stands_though_its_session_never_starts() {
    let mut peer = Peer::patient(1);
    let mut counts = peer.link.serving_bounds();
    assert_eq!(counts.borrow_and_update().0, 0, "the welcome stated 0");

    peer.end_session().await;
    tokio::time::sleep(GRACE / 2).await;
    let seat = seated(&peer.link);
    let shared = &peer.link.shared;
    shared.welcomed(
        seat.session(),
        WELCOME_TERM,
        (Some(4), None),
        &welcome_with(Vec::new()),
    );
    drop(seat);
    assert_eq!(next(&mut counts).await, 4, "kept at the welcome");

    tokio::time::sleep(GRACE).await;
    assert_eq!(kept(&peer.link), 4, "the ended session's period passed");
    assert_eq!(counts.has_changed().ok(), Some(false), "no reader wakes");
}

#[tokio::test]
async fn serving_bounds_track_welcome_updates_not_leader_and_older_controllers() {
    use crate::service::proto::NotLeader;

    let link = Link::idle();
    let mut bounds = link.serving_bounds();
    assert_eq!(*bounds.borrow_and_update(), (0, None));

    let (controller, decide) = welcomed_with_bounds(&link, WELCOME_TERM + 1, (Some(2), Some(200)));
    within(bounds.changed())
        .await
        .expect("welcome updates bounds");
    assert_eq!(*bounds.borrow_and_update(), (2, Some(200)));

    // Post-welcome frame updates both count and serving_window atomically.
    controller
        .send(Ok(ControllerFrame {
            term: WELCOME_TERM + 1,
            gateways: Some(3),
            serving_window: Some(360),
            ..ControllerFrame::default()
        }))
        .expect("session reads");
    within(bounds.changed()).await.expect("update arrives");
    assert_eq!(*bounds.borrow_and_update(), (3, Some(360)));

    // Below-floor frame updates neither gateways nor serving_window and ends the session.
    closes(&link, || {
        controller
            .send(Ok(ControllerFrame {
                term: WELCOME_TERM,
                gateways: Some(9),
                serving_window: Some(999),
                ..ControllerFrame::default()
            }))
            .expect("session reads");
    })
    .await;
    assert_eq!(*bounds.borrow(), (3, Some(360)));
    drop((controller, decide));

    // NotLeader omits serving_window (or even states Some(0)) and keeps prior serving_window.
    let (controller, decide) = welcomed_with_bounds(&link, WELCOME_TERM + 2, (Some(0), Some(360)));
    assert_eq!(*bounds.borrow_and_update(), (3, Some(360)));
    closes(&link, || {
        controller
            .send(Ok(ControllerFrame {
                term: WELCOME_TERM + 2,
                gateways: Some(0),
                serving_window: Some(0),
                frame: Some(controller_frame::Frame::NotLeader(NotLeader::default())),
                ..ControllerFrame::default()
            }))
            .expect("session reads");
    })
    .await;
    assert_eq!(*bounds.borrow(), (3, Some(360)));
    drop((controller, decide));

    // Explicit serving_window = Some(0) clears back to None (fallback).
    let (controller, decide) = welcomed_with_bounds(&link, WELCOME_TERM + 3, (Some(3), Some(360)));
    controller
        .send(Ok(ControllerFrame {
            term: WELCOME_TERM + 3,
            gateways: Some(3),
            serving_window: Some(0),
            ..ControllerFrame::default()
        }))
        .expect("session reads");
    within(bounds.changed()).await.expect("zero clears window");
    assert_eq!(*bounds.borrow_and_update(), (3, None));
    drop((controller, decide));

    // Rollback to an older controller (omitting both fields on Welcome) resets to (1, None).
    let (c1, d1) = welcomed_with_bounds(&link, WELCOME_TERM + 4, (Some(4), Some(400)));
    within(bounds.changed()).await.expect("new bound");
    assert_eq!(*bounds.borrow_and_update(), (4, Some(400)));
    let (c2, d2) = welcomed_with_bounds(&link, WELCOME_TERM + 4, (None, None));
    within(bounds.changed())
        .await
        .expect("older welcome resets");
    assert_eq!(*bounds.borrow_and_update(), (1, None));
    drop((c1, d1, c2, d2));
}

#[tokio::test(start_paused = true)]
async fn alone_clears_pre_count_serving_window_while_established_count_keeps_bounds() {
    use crate::service::proto::NotLeader;

    // Pre-count outage: Welcome gave (0, Some(200)), session drops before first count -> alone() clears window.
    let link = Link::idle();
    let mut bounds = link.serving_bounds();
    let (controller, decide) = welcomed_with_bounds(&link, WELCOME_TERM, (Some(0), Some(200)));
    within(bounds.changed()).await.expect("welcome updates");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(200)));
    drop((controller, decide));
    tokio::time::sleep(GRACE - Duration::from_millis(1)).await;
    assert_eq!(*bounds.borrow(), (0, Some(200)));
    within(bounds.changed())
        .await
        .expect("alone fires at grace");
    assert_eq!(*bounds.borrow_and_update(), (1, None));

    // Established count N=2: NotLeader + outage preserves (2, Some(200)) and never triggers alone().
    let link2 = Link::idle();
    let mut bounds2 = link2.serving_bounds();
    let (c2, d2) = welcomed_with_bounds(&link2, WELCOME_TERM, (Some(2), Some(200)));
    within(bounds2.changed()).await.expect("welcome updates");
    assert_eq!(*bounds2.borrow_and_update(), (2, Some(200)));
    closes(&link2, || {
        c2.send(Ok(ControllerFrame {
            term: WELCOME_TERM,
            gateways: Some(0),
            serving_window: None,
            frame: Some(controller_frame::Frame::NotLeader(NotLeader::default())),
            ..ControllerFrame::default()
        }))
        .expect("session reads");
    })
    .await;
    drop((c2, d2));
    tokio::time::sleep(GRACE * 3).await;
    assert_eq!(*bounds2.borrow(), (2, Some(200)));
    assert_eq!(bounds2.has_changed().ok(), Some(false));
}

#[tokio::test(start_paused = true)]
async fn new_welcome_invalidates_prior_grace_timer_before_start() {
    let link = Link::idle();
    let mut bounds = link.serving_bounds();
    let (c1, d1) = welcomed_with_bounds(&link, WELCOME_TERM, (Some(0), Some(100)));
    within(bounds.changed()).await.expect("first welcome");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(100)));
    drop((c1, d1));

    tokio::time::sleep(GRACE - Duration::from_millis(1)).await;
    assert_eq!(*bounds.borrow(), (0, Some(100)));

    let seat2 = seated(&link);
    let w2 = welcome_with(Vec::new());
    link.shared
        .welcomed(seat2.session(), WELCOME_TERM + 1, (Some(0), Some(200)), &w2);
    within(bounds.changed()).await.expect("second welcome");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(200)));

    tokio::time::sleep(GRACE).await;
    assert_eq!(
        *bounds.borrow(),
        (0, Some(200)),
        "old grace timer must not erase a newer Welcome's serving window before start()"
    );

    // Succeeding start() keeps (0, Some(200)) active.
    let (c2, s2) = mpsc::unbounded_channel();
    let (d2, dec2) = mpsc::unbounded_channel();
    link.shared
        .start(
            seat2.session(),
            w2,
            WELCOME_TERM + 1,
            UnboundedReceiverStream::new(s2),
            UnboundedReceiverStream::new(dec2),
        )
        .expect("session 2 starts");
    drop(seat2);
    assert_eq!(*bounds.borrow(), (0, Some(200)));
    drop((c2, d2));

    // Failed Decide open after welcomed() arms its own grace timer on seat drop.
    tokio::time::sleep(GRACE / 2).await;
    let seat3 = seated(&link);
    let w3 = welcome_with(Vec::new());
    link.shared
        .welcomed(seat3.session(), WELCOME_TERM + 2, (Some(0), Some(300)), &w3);
    within(bounds.changed()).await.expect("third welcome");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(300)));
    drop(seat3);

    tokio::time::sleep(GRACE - Duration::from_millis(1)).await;
    assert_eq!(*bounds.borrow(), (0, Some(300)));
    within(bounds.changed())
        .await
        .expect("failed-open grace timer fires");
    assert_eq!(*bounds.borrow_and_update(), (1, None));
}

#[tokio::test(start_paused = true)]
async fn veto_overflow_before_start_still_schedules_grace_alone() {
    use crate::service::proto::gateway_veto;

    let link = Link::idle();
    let mut bounds = link.serving_bounds();
    let (c1, d1) = welcomed_with_bounds(&link, WELCOME_TERM, (Some(0), Some(100)));
    within(bounds.changed()).await.expect("first welcome");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(100)));
    drop((c1, d1));

    tokio::time::sleep(GRACE / 2).await;
    let (report, _reports) = mpsc::channel(FRAME_QUEUE);
    let (request, _requests) = mpsc::unbounded_channel();
    let (seat2, _) = link.shared.seat(
        stub(Endpoint::from_static(NOWHERE)),
        LEADER_TERM,
        report,
        request,
    );
    let w2 = welcome_with(Vec::new());
    link.shared
        .welcomed(seat2.session(), WELCOME_TERM + 1, (Some(0), Some(200)), &w2);
    within(bounds.changed()).await.expect("second welcome");
    assert_eq!(*bounds.borrow_and_update(), (0, Some(200)));

    for _ in 0..=(FRAME_QUEUE + 4) {
        link.veto(
            WorkerId(1),
            gateway_veto::Kind::Liveness,
            Duration::from_secs(10),
        )
        .expect("veto accepted");
        if link.shared.state().seated.is_none() {
            break;
        }
    }
    assert!(
        link.shared.state().seated.is_none(),
        "overflow takes seated"
    );

    let (_, s2) = mpsc::unbounded_channel();
    let (_, dec2) = mpsc::unbounded_channel();
    assert!(link
        .shared
        .start(
            seat2.session(),
            w2,
            WELCOME_TERM + 1,
            UnboundedReceiverStream::new(s2),
            UnboundedReceiverStream::new(dec2),
        )
        .is_none());
    drop(seat2);

    tokio::time::sleep(GRACE * 2).await;
    assert_eq!(
        *bounds.borrow(),
        (1, None),
        "veto overflow before start must still schedule grace recovery"
    );
}

#[test]
fn dropping_welcomed_seat_outside_runtime_schedules_grace_without_panic() {
    use tokio::runtime::{Builder, Handle};

    let rt = Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("runtime");
    let link = Link::idle();
    let bounds = link.serving_bounds();
    let seat = rt.block_on(async {
        let seat = seated(&link);
        link.shared.welcomed(
            seat.session(),
            WELCOME_TERM,
            (Some(0), Some(200)),
            &welcome_with(Vec::new()),
        );
        seat
    });
    assert!(Handle::try_current().is_err());
    drop(seat);
    rt.block_on(async {
        tokio::time::sleep(GRACE * 2).await;
        assert_eq!(*bounds.borrow(), (1, None));
    });
}

#[test]
fn dropping_welcomed_seat_on_another_runtime_after_origin_shutdown_schedules_grace() {
    use tokio::runtime::Builder;

    let origin = Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("origin runtime");
    let link = Link::idle();
    let bounds = link.serving_bounds();
    let seat = origin.block_on(async {
        let seat = seated(&link);
        link.shared.welcomed(
            seat.session(),
            WELCOME_TERM,
            (Some(0), Some(200)),
            &welcome_with(Vec::new()),
        );
        seat
    });
    drop(origin);

    let live = Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("live runtime");
    live.block_on(async {
        drop(seat);
        tokio::time::sleep(GRACE * 2).await;
        assert_eq!(
            *bounds.borrow(),
            (1, None),
            "dropping seat on a live runtime must schedule grace recovery on it"
        );
    });
}

#[test]
fn dropping_welcomed_seat_on_short_lived_runtime_still_schedules_grace_on_origin() {
    use tokio::runtime::Builder;

    let origin = Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("origin runtime");
    let link = Link::idle();
    let bounds = link.serving_bounds();
    let seat = origin.block_on(async {
        let seat = seated(&link);
        link.shared.welcomed(
            seat.session(),
            WELCOME_TERM,
            (Some(0), Some(200)),
            &welcome_with(Vec::new()),
        );
        seat
    });

    let short = Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .expect("short-lived runtime");
    short.block_on(async {
        drop(seat);
    });
    drop(short);

    origin.block_on(async {
        tokio::time::sleep(GRACE * 2).await;
        assert_eq!(
            *bounds.borrow(),
            (1, None),
            "dropping seat on a short-lived runtime must still schedule grace recovery on origin"
        );
    });
}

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
