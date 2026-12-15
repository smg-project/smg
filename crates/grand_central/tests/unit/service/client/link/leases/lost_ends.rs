//! An end that a session's queue took and the session lost, while the
//! link holds a ticket and no session pin.

use super::*;

/// An unkeyed lease's end that a session's queue took is lost when the session
/// ends unread. Beside a ticket and no other lease, the next hello lists
/// nothing and does not say that it states all: its controller frees
/// nothing, and counts the ended request on its worker.
#[tokio::test]
#[ignore = "finding: an end lost with a session's queue beside a ticket stays counted at the controller"]
async fn an_end_lost_with_a_queue_beside_a_ticket_still_reaches_the_controller() {
    let mut peer = Peer::speaking(4, PAGED);
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, keyed(7, 0, &[70])).await;
    let _ = taken(&mut peer, 2, queued(9, Duration::from_secs(30))).await;
    link.queue_frame(sent(7, 0));
    link.queue_frame(completed(7));
    peer.end_session().await;

    let ((sides, pins), _, _) = paged(&link, PAGED);
    let says_all = states_all(&link, PAGED);
    assert!(
        sides + pins > 0 || says_all,
        "the next hello lists {sides} sides and {pins} pins, says all: {says_all}"
    );
}
