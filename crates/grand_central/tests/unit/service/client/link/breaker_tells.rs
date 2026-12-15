//! What the link tells its controller of a breaker's open window: one veto, said only beside a
//! worker that bears none.

use super::*;

/// The next frame the link says.
async fn said(peer: &mut Peer) -> Option<gateway_frame::Frame> {
    within(peer.reports.next()).await.expect("a frame").frame
}

/// Two windows each said beside the other's worker send one veto: the second finds its
/// substitute shut out. A window beside a worker free of vetoes is said.
#[tokio::test(start_paused = true)]
async fn two_windows_each_beside_the_others_worker_say_one_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let (session, _) = link.standing_session().expect("a session stands");

    link.veto_window(WorkerId(7), HALF_MINUTE, &[WorkerId(8)], session);
    assert_eq!(
        said(&mut peer).await,
        Some(veto_frame(7, BREAKER, 30_000_000))
    );
    link.veto_window(WorkerId(8), HALF_MINUTE, &[WorkerId(7)], session);
    link.veto_window(WorkerId(9), HALF_MINUTE, &[WorkerId(7)], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "one frame");

    link.veto_window(WorkerId(9), HALF_MINUTE, &[WorkerId(10)], session);
    assert_eq!(
        said(&mut peer).await,
        Some(veto_frame(9, BREAKER, 30_000_000))
    );
}

/// A substitute the host vetoes of another kind stops the window's veto, and its lift lets the
/// window be said. A substitute whose breaker veto ended stands again.
#[tokio::test(start_paused = true)]
async fn a_window_is_said_only_beside_a_worker_no_veto_of_any_kind_holds() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let (session, _) = link.standing_session().expect("a session stands");

    link.veto(WorkerId(10), LIVENESS, Duration::from_secs(60))
        .expect("a host's own veto");
    assert_eq!(
        said(&mut peer).await,
        Some(veto_frame(10, LIVENESS, 60_000_000))
    );
    link.veto_window(WorkerId(11), HALF_MINUTE, &[WorkerId(10)], session);
    assert!(
        poll(pin!(peer.reports.next())).is_pending(),
        "no substitute"
    );

    link.veto(WorkerId(10), LIVENESS, Duration::ZERO)
        .expect("a lift");
    assert_eq!(said(&mut peer).await, Some(veto_frame(10, LIVENESS, 0)));
    link.veto_window(WorkerId(11), HALF_MINUTE, &[WorkerId(10)], session);
    assert_eq!(
        said(&mut peer).await,
        Some(veto_frame(11, BREAKER, 30_000_000))
    );

    link.veto_window(WorkerId(12), HALF_MINUTE, &[WorkerId(11)], session);
    assert!(
        poll(pin!(peer.reports.next())).is_pending(),
        "11 is shut out"
    );
    // Worker 11's window passed: it stands beside worker 12.
    advance(Duration::from_secs(31)).await;
    link.veto_window(WorkerId(12), HALF_MINUTE, &[WorkerId(11)], session);
    assert_eq!(
        said(&mut peer).await,
        Some(veto_frame(12, BREAKER, 30_000_000))
    );
}
