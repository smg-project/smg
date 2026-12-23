use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Wake, Waker},
};

use super::*;

#[tokio::test]
async fn a_singles_end_unread_by_a_dropped_stream_rides_the_next_session_in_order() {
    let mut peer = paged_session(&Link::idle());
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, picked(7, &[70])).await;
    let _ = taken(&mut peer, 2, picked(8, &[70])).await;
    link.queue_frame(completed(7));
    drop(peer);
    link.queue_frame(completed(8));

    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (1, 1));
    for (seq, report) in [(3, completed(7)), (4, completed(8))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
}

#[tokio::test]
async fn a_singles_end_unread_at_its_sessions_end_rides_ahead_of_one_reported_after() {
    let mut peer = paged_session(&Link::idle());
    let link = peer.link.clone();
    let _ = taken(&mut peer, 1, picked(7, &[70])).await;
    let _ = taken(&mut peer, 2, picked(8, &[70])).await;
    link.queue_frame(completed(7));
    peer.end_session().await;
    link.queue_frame(completed(8));

    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (1, 1));
    drop(peer);
    for (seq, report) in [(3, completed(7)), (4, completed(8))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
}

#[derive(Default)]
struct Woken(AtomicBool);

impl Wake for Woken {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn a_report_stream_waiting_on_an_empty_queue_is_woken_by_its_sessions_end() {
    let mut peer = paged_session(&Link::idle());
    assert_eq!(opened_with(&mut peer).await, (0, 0));
    let woken = Arc::new(Woken::default());
    let waker = Waker::from(Arc::clone(&woken));
    let waiting = peer
        .reports
        .as_mut()
        .poll_next(&mut Context::from_waker(&waker));
    assert!(waiting.is_pending());
    peer.end_session().await;
    assert!(woken.0.load(Ordering::SeqCst), "the stream is woken");
    assert_eq!(within(peer.reports.next()).await, None);
}

#[tokio::test]
async fn a_late_singles_release_unread_at_redial_rides_the_next_session() {
    let mut peer = paged_session(&Link::idle());
    let link = peer.link.clone();
    assert!(matches!(
        link.ask(request(1), Duration::ZERO).await,
        Err(DecisionUnavailable::Late)
    ));
    assert_eq!(within(peer.requests.next()).await, Some(request(1)));
    peer.answer(1, WELCOME_TERM, picked(7, &[70]));
    let _ = taken(&mut peer, 2, picked(8, &[70])).await;

    let mut next = paged_session(&link);
    assert_eq!(opened_with(&mut next).await, (1, 1));
    drop(peer);
    link.queue_frame(completed(8));
    let late = release(7, Side::Single, released::Reason::LateDecision);
    for (seq, report) in [(3, late), (4, completed(8))] {
        let said = within(next.reports.next()).await.expect("a report");
        assert_eq!((said.seq, said.frame), (seq, Some(report)));
    }
}
