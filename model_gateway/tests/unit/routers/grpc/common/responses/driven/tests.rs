use std::{
    future::poll_fn,
    panic::AssertUnwindSafe,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use futures::StreamExt;
use tokio::sync::{oneshot, Notify};

use super::*;
use crate::middleware::edge_body::BodyDuties;

fn frame(text: &str) -> Bytes {
    Bytes::copy_from_slice(text.as_bytes())
}

async fn texts(body: DrivenBody) -> Vec<String> {
    body.map(|frame| String::from_utf8(frame.expect("a frame").to_vec()).expect("text"))
        .collect()
        .await
}

#[tokio::test]
async fn a_reading_that_ends_failed_tells_the_bodys_failure() {
    for (end, told, mirror_failed) in [
        (ReadingEnd::Failed, true, true),
        (ReadingEnd::Aborted, false, true),
        (ReadingEnd::Complete, false, false),
    ] {
        let (tx, rx) = driven_channel();
        let reading = async move {
            tx.send(Ok(frame("data: {\"error\":{}}\n\n")))
                .await
                .expect("the body reads");
            tx.send(Ok(frame("data: [DONE]\n\n")))
                .await
                .expect("the body reads");
            end
        };
        let body = DrivenBody::new(Box::pin(reading), rx);
        let failure = body.failure().clone();
        assert!(!failure.told(), "nothing told before the reading ran");
        assert_eq!(texts(body).await.len(), 2, "{end:?}");
        assert_eq!(failure.told(), told, "{end:?}");
        assert_eq!(failure.mirror_failed(), mirror_failed, "{end:?}");
    }
}

#[tokio::test]
async fn the_driven_response_hands_the_failure_to_the_edge() {
    let (tx, rx) = driven_channel();
    let reading = async move {
        let _ = tx.send(Ok(frame("data: [DONE]\n\n"))).await;
        ReadingEnd::Failed
    };
    let mut response = build_sse_response_driven(Box::pin(reading), rx, ());
    let mut duties = BodyDuties::take(&mut response);
    let failure = duties.take_failure().expect("the failure handed over");
    assert!(!failure.told(), "nothing told before the body is read");
    let body = axum::body::to_bytes(response.into_body(), 1024)
        .await
        .expect("the body");
    assert_eq!(body.as_ref(), b"data: [DONE]\n\n");
    assert!(failure.told(), "told as the reading ended");
}

#[tokio::test]
async fn the_frames_leave_in_order_and_the_body_ends_with_the_reading() {
    let (tx, rx) = driven_channel();
    let reading = async move {
        for text in ["one", "two", "three"] {
            tx.send(Ok(frame(text))).await.expect("the body reads");
        }
        ReadingEnd::Complete
    };
    let body = DrivenBody::new(Box::pin(reading), rx);
    assert_eq!(texts(body).await, ["one", "two", "three"]);
}

#[tokio::test]
async fn a_reading_parked_on_the_channel_runs_on_as_the_body_drains() {
    let (tx, rx) = driven_channel();
    let count = 97;
    let reading = async move {
        for i in 0..count {
            tx.send(Ok(frame(&i.to_string())))
                .await
                .expect("the body reads");
        }
        ReadingEnd::Complete
    };
    let body = DrivenBody::new(Box::pin(reading), rx);
    let expected: Vec<String> = (0..count).map(|i| i.to_string()).collect();
    assert_eq!(texts(body).await, expected);
}

#[tokio::test]
async fn the_first_frame_is_handed_out_at_once_and_followed_by_one_yield() {
    let (tx, rx) = driven_channel();
    let written = Arc::new(AtomicUsize::new(0));
    let reading = {
        let written = written.clone();
        async move {
            for text in ["first", "second", "third"] {
                tx.send(Ok(frame(text))).await.expect("the body reads");
                written.fetch_add(1, Ordering::SeqCst);
            }
            ReadingEnd::Complete
        }
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let wakes = Arc::new(AtomicUsize::new(0));
    let waker = {
        let wakes = wakes.clone();
        futures::task::waker(Arc::new(CountingWake(wakes)))
    };
    let mut cx = Context::from_waker(&waker);
    let first = Pin::new(&mut body).poll_next(&mut cx);
    assert!(
        matches!(&first, Poll::Ready(Some(Ok(bytes))) if bytes == &frame("first")),
        "{first:?}"
    );
    assert!(
        written.load(Ordering::SeqCst) <= 2,
        "the reading wrote {} frames before the first was handed out: it parks on the second send",
        written.load(Ordering::SeqCst)
    );
    // The channel already woke the task once when the first frame left it (its parked sender has
    // room again): the yield's wake is the one more.
    let woken_before_the_yield = wakes.load(Ordering::SeqCst);
    assert!(Pin::new(&mut body).poll_next(&mut cx).is_pending());
    assert_eq!(
        wakes.load(Ordering::SeqCst),
        woken_before_the_yield + 1,
        "the yield wakes the task once"
    );
    let second = Pin::new(&mut body).poll_next(&mut cx);
    assert!(
        matches!(&second, Poll::Ready(Some(Ok(bytes))) if bytes == &frame("second")),
        "{second:?}"
    );
    let third = Pin::new(&mut body).poll_next(&mut cx);
    assert!(
        matches!(&third, Poll::Ready(Some(Ok(bytes))) if bytes == &frame("third")),
        "no yield after the first frame: {third:?}"
    );
    assert!(poll_fn(|cx| Pin::new(&mut body).poll_next(cx))
        .await
        .is_none());
}

struct CountingWake(Arc<AtomicUsize>);

impl futures::task::ArcWake for CountingWake {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn a_frame_written_after_a_park_reaches_the_body() {
    let (tx, rx) = driven_channel();
    let gate = Arc::new(Notify::new());
    let reading = {
        let gate = gate.clone();
        async move {
            tx.send(Ok(frame("first"))).await.expect("the body reads");
            gate.notified().await;
            tx.send(Ok(frame("second"))).await.expect("the body reads");
            ReadingEnd::Complete
        }
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body.next().await.expect("a frame").expect("a frame");
    assert_eq!(first, frame("first"));
    let opener = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        gate.notify_one();
    };
    let (second, ()) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(5), body.next()),
        opener
    );
    let second = second
        .expect("the frame comes after the gate")
        .expect("a frame")
        .expect("a frame");
    assert_eq!(second, frame("second"));
    assert!(
        body.next().await.is_none(),
        "the body ends with the reading"
    );
}

#[tokio::test]
async fn a_body_dropped_before_the_readings_end_detaches_it_to_run_to_its_end() {
    let (tx, rx) = driven_channel();
    let gate = Arc::new(Notify::new());
    let (ended_tx, ended_rx) = oneshot::channel();
    let reading = {
        let gate = gate.clone();
        async move {
            tx.send(Ok(frame("first"))).await.expect("the body reads");
            gate.notified().await;
            let closed = tx.is_closed();
            let late_send_failed = tx.send(Ok(frame("late"))).await.is_err();
            let _ = ended_tx.send((closed, late_send_failed));
            ReadingEnd::Complete
        }
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let first = body.next().await.expect("a frame").expect("a frame");
    assert_eq!(first, frame("first"));
    drop(body);
    gate.notify_one();
    let (closed, late_send_failed) = tokio::time::timeout(Duration::from_secs(5), ended_rx)
        .await
        .expect("the reading ends in time")
        .expect("the reading reports its end");
    assert!(closed, "the channel is closed before the reading runs on");
    assert!(late_send_failed, "a send after the body's drop fails");
}

#[tokio::test]
async fn a_reading_that_panics_under_the_poll_leaves_the_slot_empty_and_nothing_to_spawn() {
    struct SetOnDrop(Arc<AtomicBool>);
    impl Drop for SetOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let (tx, rx) = driven_channel();
    let dropped = Arc::new(AtomicBool::new(false));
    let reading = {
        let flag = SetOnDrop(dropped.clone());
        async move {
            let _flag = flag;
            let _tx = tx;
            panic!("the stage panicked under the poll");
        }
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    let unwound =
        std::panic::catch_unwind(AssertUnwindSafe(|| Pin::new(&mut body).poll_next(&mut cx)))
            .is_err();
    assert!(unwound, "the panic unwinds through the poll");
    assert!(body.reading.is_none(), "the slot is empty after the unwind");
    assert!(
        dropped.load(Ordering::SeqCst),
        "the unwind dropped the reading"
    );
    assert!(
        poll_fn(|cx| Pin::new(&mut body).poll_next(cx))
            .await
            .is_none(),
        "the body ends on the channel the dropped reading closed"
    );
    drop(body);
}

#[test]
fn an_unwatched_driven_body_keeps_the_original_boxed_reading() {
    let (tx, rx) = driven_channel();
    let reading: Reading = Box::pin(async move {
        let _keep = tx;
        ReadingEnd::Complete
    });
    let before = std::ptr::from_ref(&*reading).cast::<()>();
    let body = DrivenBody::new(reading, rx);
    let stored = body.reading.as_deref().expect("reading stored");
    let after = std::ptr::from_ref(stored).cast::<()>();
    assert_eq!(
        after, before,
        "unwatched DrivenBody must not re-box Reading"
    );
}

#[tokio::test]
async fn a_requeued_driven_body_drops_its_reading_without_spawning_even_after_first_frame_out() {
    struct SetOnDrop(Arc<AtomicBool>);
    impl Drop for SetOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    for payload in [Bytes::new(), frame("first")] {
        let (tx, rx) = driven_channel();
        let dropped = Arc::new(AtomicBool::new(false));
        let ran_after_drop = Arc::new(AtomicBool::new(false));
        let gate = Arc::new(Notify::new());
        let reading = {
            let flag = SetOnDrop(Arc::clone(&dropped));
            let ran = Arc::clone(&ran_after_drop);
            let gate = Arc::clone(&gate);
            let payload = payload.clone();
            async move {
                let _flag = flag;
                let _ = tx.send(Ok(payload)).await;
                gate.notified().await;
                ran.store(true, Ordering::SeqCst);
                ReadingEnd::Complete
            }
        };
        let mut body = DrivenBody::new(Box::pin(reading), rx);
        let first = body.next().await.expect("a frame").expect("a frame");
        assert_eq!(first, payload);
        assert!(body.first_frame_out, "hand_out marked first_frame_out");
        body.relay_slot = Some(placement::tests::requeued_relay_slot());

        drop(body);
        assert!(
            dropped.load(Ordering::SeqCst),
            "requeued DrivenBody must drop reading inline instead of spawning it"
        );
        gate.notify_one();
        tokio::task::yield_now().await;
        assert!(
            !ran_after_drop.load(Ordering::SeqCst),
            "requeued DrivenBody must never resume reading on a detached task"
        );
    }
}
