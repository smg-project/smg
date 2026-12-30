use super::*;

#[tokio::test]
async fn a_tell_with_no_session_is_dropped() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.tell(told(1));
    link.queue_frame(gone(7));

    drop(peer.redial(1));
    peer.read_hello().await;
    assert_eq!(sent(&mut peer, 1).await, [Some(gone(7))]);
    assert!(poll(pin!(peer.reports.next())).is_pending());
    assert_eq!(
        link.frames_dropped(),
        0,
        "a dropped tell is counted nowhere"
    );
}

#[tokio::test]
async fn a_tell_gives_way_where_the_queue_holds_half_its_bound() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    let under = FRAME_QUEUE / 2 - 1;
    for _ in 0..under {
        link.queue_frame(gone(7));
    }
    link.tell(told(1));
    link.tell(told(2));
    link.queue_frame(gone(9));

    let reports = sent(&mut peer, under).await;
    assert!(reports.iter().all(|report| *report == Some(gone(7))));
    assert_eq!(sent(&mut peer, 2).await, [Some(told(1)), Some(gone(9))]);
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

#[tokio::test]
async fn a_tell_that_meets_a_full_queue_ends_no_session() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    link.tell(told(1));
    assert!(link.stands() && link.ended().is_none());

    let reports = sent(&mut peer, FRAME_QUEUE).await;
    assert!(reports.iter().all(|report| *report == Some(gone(7))));
    assert!(poll(pin!(peer.reports.next())).is_pending());
}

#[tokio::test]
async fn a_tell_that_meets_a_closed_queue_is_dropped() {
    let peer = Peer::new(1);
    let link = peer.link.clone();
    drop(peer.reports);
    link.tell(told(1));
    link.queue_frame(gone(7));
    assert!(link.stands(), "the reader has seen no end");

    let patient = welcome(1, GRACE);
    let mut next = Peer::session(link.clone(), Endpoint::from_static(NOWHERE), patient);
    next.read_hello().await;
    assert_eq!(sent(&mut next, 1).await, [Some(gone(7))]);
    assert!(poll(pin!(next.reports.next())).is_pending());
}
