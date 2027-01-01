use futures::StreamExt;
use tonic::Code;

use super::*;

fn sample_payload() -> server_frame::Payload {
    server_frame::Payload::Cleared(Default::default())
}

#[tokio::test]
async fn pair_clamps_zero_capacity_without_panicking() {
    let (mut queue, mut stream, _disconnect_rx) = OutboundQueue::pair(0, 1, 1);
    assert_eq!(queue.tx_capacity(), 1);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert_eq!(queue.tx_capacity(), 0);
    let first = stream
        .next()
        .await
        .expect("frame delivered")
        .expect("ok frame");
    assert_eq!(first.seq, 1);
    drop(queue);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn seq_overflow_in_try_flush_pending_emits_only_one_terminal_error() {
    let (mut queue, mut stream, mut disconnect_rx) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue.next_seq = None;
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));

    let first = stream
        .next()
        .await
        .expect("first frame")
        .expect("first frame ok");
    assert_eq!(first.seq, 1);

    assert!(matches!(
        queue.try_flush_pending(),
        PushOutcome::SeqOverflow
    ));
    assert!(!queue.has_pending());
    queue.queue_terminal_status(Status::resource_exhausted("follow-up must be ignored"));
    queue
        .flush_terminal(&mut disconnect_rx, None, Duration::from_millis(50))
        .await;
    drop(queue);

    let err = stream
        .next()
        .await
        .expect("terminal error")
        .expect_err("must be OutOfRange");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(
        stream.next().await.is_none(),
        "stream must end after a single terminal error"
    );
}

#[tokio::test]
async fn seq_overflow_in_flush_one_owned_emits_only_one_terminal_error() {
    let (mut queue, mut stream, mut disconnect_rx) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue.next_seq = None;
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));

    let ((), first) = tokio::join!(
        queue.flush_terminal(&mut disconnect_rx, None, Duration::from_secs(2)),
        async {
            tokio::task::yield_now().await;
            stream.next().await
        }
    );
    assert_eq!(first.expect("first frame").expect("ok").seq, 1);
    assert!(!queue.has_pending());
    drop(queue);

    let err = stream
        .next()
        .await
        .expect("terminal error")
        .expect_err("must be OutOfRange");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(
        stream.next().await.is_none(),
        "flush_terminal must not emit a duplicate error into terminal_tail"
    );
}

#[tokio::test]
async fn seq_overflow_on_direct_push_latches_against_followup_pushes_and_statuses() {
    let (mut queue, mut stream, mut disconnect_rx) = OutboundQueue::pair(4, 2, 2);
    queue.next_seq = Some(u64::MAX);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    queue.queue_terminal_payloads(&[sample_payload()], true);
    queue.queue_terminal_status(Status::resource_exhausted("follow-up must be ignored"));
    queue
        .flush_terminal(&mut disconnect_rx, None, Duration::from_millis(50))
        .await;
    drop(queue);

    let max_frame = stream
        .next()
        .await
        .expect("u64::MAX frame")
        .expect("u64::MAX frame ok");
    assert_eq!(max_frame.seq, u64::MAX);
    let err = stream
        .next()
        .await
        .expect("terminal error")
        .expect_err("must be OutOfRange");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(
        stream.next().await.is_none(),
        "subsequent pushes and terminal status must not emit extra items"
    );
}

#[tokio::test]
async fn seq_overflow_in_queue_terminal_payloads_and_move_pending_to_tail_emits_once() {
    let (mut queue, mut stream, _disconnect_rx) = OutboundQueue::pair(4, 2, 2);
    queue.next_seq = None;
    queue.queue_terminal_payloads(&[sample_payload(), sample_payload()], false);
    assert!(!queue.has_pending());
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    drop(queue);

    let err = stream
        .next()
        .await
        .expect("terminal error")
        .expect_err("must be OutOfRange");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(stream.next().await.is_none());

    let (mut queue2, mut stream2, mut disconnect_rx2) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue2.next_seq = None;
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue2
        .flush_terminal(&mut disconnect_rx2, None, Duration::ZERO)
        .await;
    queue2.queue_terminal_status(Status::resource_exhausted("ignored after tail error"));
    drop(queue2);

    assert_eq!(stream2.next().await.unwrap().unwrap().seq, 1);
    let err2 = stream2
        .next()
        .await
        .expect("tail terminal error")
        .expect_err("must be OutOfRange");
    assert_eq!(err2.code(), Code::OutOfRange);
    assert!(stream2.next().await.is_none());
}

#[tokio::test]
async fn terminal_status_latches_against_followup_pushes_and_pending_tail() {
    let (mut queue, mut stream, _disconnect_rx) = OutboundQueue::pair(4, 2, 2);
    queue.queue_terminal_status(Status::resource_exhausted("stalled"));
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::SeqOverflow | PushOutcome::PeerClosed
    ));
    assert!(matches!(
        queue.push_terminal_slack(sample_payload()),
        PushOutcome::Overflow | PushOutcome::PeerClosed
    ));
    drop(queue);

    let err = stream
        .next()
        .await
        .expect("terminal status")
        .expect_err("must be ResourceExhausted");
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert!(stream.next().await.is_none());

    // Buffered QueuedItem::Status flushed via try_flush_pending must also latch terminal state.
    let (mut queue2, mut stream2, _disconnect_rx2) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue2.queue_terminal_status(Status::unavailable("shutting down"));
    assert!(queue2.has_pending());
    assert_eq!(stream2.next().await.unwrap().unwrap().seq, 1);
    assert!(matches!(queue2.try_flush_pending(), PushOutcome::Ok));
    assert!(!queue2.has_pending());
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    drop(queue2);

    let err2 = stream2
        .next()
        .await
        .expect("flushed terminal status")
        .expect_err("must be Unavailable");
    assert_eq!(err2.code(), Code::Unavailable);
    assert!(stream2.next().await.is_none());
}

#[tokio::test]
async fn direct_push_while_terminal_status_buffered_emits_no_trailing_items() {
    // Case 1: capacity == 1, 1 slot drained before direct push_control / push_data.
    let (mut queue, mut stream, _disconnect_rx) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue.queue_terminal_status(Status::unavailable("shutting down"));
    assert_eq!(stream.next().await.unwrap().unwrap().seq, 1);
    assert!(matches!(
        queue.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    assert!(matches!(
        queue.push_data(sample_payload(), 1),
        PushOutcome::SeqOverflow
    ));
    drop(queue);
    let err = stream.next().await.expect("terminal status").unwrap_err();
    assert_eq!(err.code(), Code::Unavailable);
    assert!(stream.next().await.is_none());

    // Case 2: capacity == 2, 2 slots drained before direct push_control (no trailing Ok frame).
    let (mut queue2, mut stream2, _disconnect_rx2) = OutboundQueue::pair(2, 2, 2);
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue2.queue_terminal_status(Status::unavailable("shutting down"));
    assert_eq!(stream2.next().await.unwrap().unwrap().seq, 1);
    assert_eq!(stream2.next().await.unwrap().unwrap().seq, 2);
    assert!(matches!(
        queue2.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    drop(queue2);
    let err2 = stream2.next().await.expect("terminal status").unwrap_err();
    assert_eq!(err2.code(), Code::Unavailable);
    assert!(stream2.next().await.is_none());

    // Case 3: capacity == 2 with next_seq = None (no duplicate Err(OutOfRange) behind Status).
    let (mut queue3, mut stream3, _disconnect_rx3) = OutboundQueue::pair(2, 2, 2);
    assert!(matches!(
        queue3.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    assert!(matches!(
        queue3.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue3.queue_terminal_status(Status::unavailable("shutting down"));
    queue3.next_seq = None;
    assert_eq!(stream3.next().await.unwrap().unwrap().seq, 1);
    assert_eq!(stream3.next().await.unwrap().unwrap().seq, 2);
    assert!(matches!(
        queue3.push_data(sample_payload(), 1),
        PushOutcome::SeqOverflow
    ));
    drop(queue3);
    let err3 = stream3.next().await.expect("terminal status").unwrap_err();
    assert_eq!(err3.code(), Code::Unavailable);
    assert!(stream3.next().await.is_none());

    // Case 4: capacity == 1 still full when push_control is called (nothing queued behind Status).
    let (mut queue4, mut stream4, _disconnect_rx4) = OutboundQueue::pair(1, 2, 2);
    assert!(matches!(
        queue4.push_control(sample_payload()),
        PushOutcome::Ok
    ));
    queue4.queue_terminal_status(Status::unavailable("shutting down"));
    assert!(matches!(
        queue4.push_control(sample_payload()),
        PushOutcome::SeqOverflow
    ));
    drop(queue4);
    assert_eq!(stream4.next().await.unwrap().unwrap().seq, 1);
    let err4 = stream4.next().await.expect("terminal status").unwrap_err();
    assert_eq!(err4.code(), Code::Unavailable);
    assert!(stream4.next().await.is_none());
}
