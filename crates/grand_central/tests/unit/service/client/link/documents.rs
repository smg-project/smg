//! A pushed document and its answer on the link,
//! and the generation a hello states.

use super::*;

fn pushed(generation: u64, document: &str) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: document.as_bytes().to_vec(),
        format: "yaml".to_owned(),
        ..SpecPush::default()
    })
}

/// The holder's answer to the push of `generation`: taken where
/// `refusal` is empty.
fn acked(generation: u64, refusal: &str) -> gateway_frame::Frame {
    gateway_frame::Frame::SpecAck(SpecAck {
        generation,
        accepted: refusal.is_empty(),
        error: refusal.to_owned(),
    })
}

/// A controller pushes its document over the session. The holder reads
/// the last push, and its answer rides the session that stands.
#[tokio::test]
async fn a_pushed_document_reaches_the_holder_and_its_answer_rides_the_session() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let mut pushes = peer.link.spec_pushes();
    assert!(poll(pin!(pushes.next())).is_pending());

    peer.controller(WELCOME_TERM, Some(pushed(7, "first")));
    let push = within(pushes.next()).await.expect("a push");
    assert_eq!(
        (push.generation, push.document.as_slice()),
        (7, &b"first"[..])
    );
    peer.link.spec_ack(7, Ok(()));
    let said = within(peer.reports.next()).await.expect("the answer");
    assert_eq!(said.frame, Some(acked(7, "")));

    // Two pushes between two reads: the holder reads the later one.
    peer.controller(WELCOME_TERM, Some(pushed(8, "second")));
    peer.controller(WELCOME_TERM + 1, Some(pushed(9, "third")));
    peer.at_term(WELCOME_TERM + 1).await;
    let push = within(pushes.next()).await.expect("a push");
    assert_eq!(push.generation, 9);
    assert!(poll(pin!(pushes.next())).is_pending());
    peer.link.spec_ack(9, Err("no such stage".to_owned()));
    let said = within(peer.reports.next()).await.expect("the answer");
    assert_eq!(said.frame, Some(acked(9, "no such stage")));

    // A reader that comes late reads the last push first.
    let mut late = peer.link.spec_pushes();
    let push = within(late.next()).await.expect("the last push");
    assert_eq!(push.generation, 9);
}

/// Every hello of the link states the generation its holder took last.
/// A refused push moves nothing.
#[tokio::test]
async fn a_hello_states_the_generation_the_holder_took_last() {
    let mut peer = Peer::patient(1);
    assert_eq!(stated(&mut peer).await, 0);
    peer.link.spec_ack(7, Ok(()));
    peer.link.spec_ack(8, Err("no such stage".to_owned()));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
}

/// An answer made with no session standing is not sent and does not
/// wait: the next hello states what the holder runs.
#[tokio::test]
async fn an_answer_with_no_session_does_not_wait_for_the_next_one() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    peer.end_session().await;
    link.spec_ack(7, Ok(()));
    link.queue_frame(gone(3));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
    let said = within(peer.reports.next()).await.expect("a report");
    assert_eq!(said.frame, Some(gone(3)));
    assert_eq!(link.frames_dropped(), 0);
}

/// An answer that meets a full queue ends the session, as a report
/// does. The next hello states the generation.
#[tokio::test]
async fn an_answer_that_meets_a_full_queue_ends_the_session() {
    let mut peer = Peer::patient(1);
    peer.read_hello().await;
    let link = peer.link.clone();
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
    closes(&link, || link.spec_ack(7, Ok(()))).await;
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));

    drop(peer.redial(1));
    assert_eq!(stated(&mut peer).await, 7);
}
