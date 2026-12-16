//! An end that a session's queue took and the session lost, while the
//! link holds a ticket and no session pin.

use super::*;

/// An unkeyed lease's end lost with an unread session queue still reaches
/// the next session's controller while a standing ticket withholds `resume`.
#[tokio::test(start_paused = true)]
#[ignore = "finding: an end lost with a session's queue beside a ticket stays counted at the controller"]
async fn an_end_lost_with_a_queue_beside_a_ticket_still_reaches_the_controller() {
    let mut peer = Peer::speaking(4, PAGED);
    peer.read_hello().await;
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, keyed(7, 0, &[70])).await;
    let _ = taken(&mut peer, 2, queued(9, Duration::from_secs(30))).await;
    link.queue_frame(sent(7, 0));
    let dispatch = within(peer.reports.next()).await.expect("the dispatch");
    assert_eq!(dispatch.frame, Some(sent(7, 0)));
    link.queue_frame(completed(7));
    assert_eq!(
        said(&link, PAGED),
        (0, Vec::new()),
        "the queue took the end"
    );
    peer.end_session().await;

    assert!(!states_all(&link, PAGED), "ticket 9 stands");
    let mut next = paged_session(&link);
    let _ = opened_with(&mut next).await;
    let ends_lease = async {
        while let Some(report) = next.reports.next().await {
            if matches!(report.frame.as_ref().and_then(ended), Some((7, _))) {
                return;
            }
        }
        panic!("the session ended with no end of lease 7");
    };
    within(ends_lease).await;
}
