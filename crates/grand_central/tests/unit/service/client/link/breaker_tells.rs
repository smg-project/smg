use super::*;

const LIVENESS: gateway_veto::Kind = gateway_veto::Kind::Liveness;

fn vetoed(frame: Option<GatewayFrame>) -> Option<(u64, u32)> {
    match frame?.frame? {
        gateway_frame::Frame::Veto(veto) => Some((veto.worker_id, veto.for_micros)),
        _ => None,
    }
}

#[tokio::test(start_paused = true)]
async fn two_windows_each_beside_the_others_worker_say_one_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    link.say_breaker_vetoes();
    let (session, _) = link.standing_session().expect("a session stands");

    link.veto_window(WorkerId(7), HALF_MINUTE, &[WorkerId(8)], session);
    let said = within(peer.reports.next()).await;
    assert_eq!(vetoed(said), Some((7, 30_000_000)));
    link.veto_window(WorkerId(8), HALF_MINUTE, &[WorkerId(7)], session);
    link.veto_window(WorkerId(9), HALF_MINUTE, &[WorkerId(7)], session);
    assert!(poll(pin!(peer.reports.next())).is_pending(), "one frame");

    link.veto_window(WorkerId(9), HALF_MINUTE, &[WorkerId(10)], session);
    let said = within(peer.reports.next()).await;
    assert_eq!(vetoed(said), Some((9, 30_000_000)));
}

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
        vetoed(within(peer.reports.next()).await),
        Some((10, 60_000_000))
    );
    link.veto_window(WorkerId(11), HALF_MINUTE, &[WorkerId(10)], session);
    assert!(
        poll(pin!(peer.reports.next())).is_pending(),
        "no substitute"
    );

    link.veto(WorkerId(10), LIVENESS, Duration::ZERO)
        .expect("a lift");
    assert_eq!(vetoed(within(peer.reports.next()).await), Some((10, 0)));
    link.veto_window(WorkerId(11), HALF_MINUTE, &[WorkerId(10)], session);
    assert_eq!(
        vetoed(within(peer.reports.next()).await),
        Some((11, 30_000_000))
    );

    link.veto_window(WorkerId(12), HALF_MINUTE, &[WorkerId(11)], session);
    assert!(
        poll(pin!(peer.reports.next())).is_pending(),
        "11 is shut out"
    );
    advance(Duration::from_secs(31)).await;
    link.veto_window(WorkerId(12), HALF_MINUTE, &[WorkerId(11)], session);
    assert_eq!(
        vetoed(within(peer.reports.next()).await),
        Some((12, 30_000_000))
    );
}
