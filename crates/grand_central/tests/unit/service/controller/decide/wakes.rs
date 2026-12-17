//! After a send, skip a pending side if it registered a waker and has not woken the stream.
//! A budget refusal can prevent registration. Retry on the next poll even before the wake.

use super::*;

fn slept_under_two<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    }
    let [_, (second, _)] = wakers;
    second
}

#[tokio::test]
async fn an_end_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(second.wakes(), 1);
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    bed.stop.send_replace(true);
    assert_eq!(second.wakes(), 1);
}

/// Use a separate no-op waker to exhaust the task budget before polling the stream.
fn refused_by_the_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    let mut spent = pin!(async {
        for _ in 0..1_024 {
            consume_budget().await;
        }
    });
    let mut idle = Context::from_waker(Waker::noop());
    assert!(spent.as_mut().poll(&mut idle).is_pending());
    assert!(!has_budget_remaining());
    let mut cx = Context::from_waker(waker);
    assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
}

/// Yield as the runtime would after the task exhausts its budget.
async fn polled_with_no_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    poll_fn(|_| {
        refused_by_the_budget(&mut *stream, waker);
        Poll::Ready(())
    })
    .await;
    yield_now().await;
}

/// Poll again outside the budget in the same task poll, before the deferred wake.
async fn next_ahead_of_the_runtimes_wake<S: Stream + Unpin>(
    stream: &mut S,
    waker: &Waker,
) -> Poll<Option<S::Item>> {
    poll_fn(|_| {
        refused_by_the_budget(&mut *stream, waker);
        let mut cx = Context::from_waker(waker);
        let mut next = pin!(unconstrained(poll_fn(|cx| {
            Pin::new(&mut *stream).poll_next(cx)
        })));
        Poll::Ready(next.as_mut().poll(&mut cx))
    })
    .await
}

/// Reuse the waker across the yield so the next poll can register it.
async fn slept_with_no_budget<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let (woken, waker) = Woken::waker();
    polled_with_no_budget(stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    woken
}

/// Both end waits run outside the task budget so they can register their wakers.
#[tokio::test]
async fn an_end_wakes_a_stream_that_slept_with_its_tasks_budget_spent() {
    let bed = bed().await;
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(woken.wakes(), before + 1);
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    bed.stop.send_replace(true);
    assert_eq!(woken.wakes(), before + 1);
}

/// The stream answers a zero-budget request in the poll that reads it.
fn no_budget(id: u8) -> proto::DecideRequest {
    let mut none = frame(id, u64::from(id));
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    none
}

#[tokio::test]
async fn a_frame_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    let [(first, _), (second, _)] = &wakers;
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert_eq!((first.wakes(), second.wakes()), (0, 1));
    told_at_once(&mut stream, 1);
}

#[tokio::test]
async fn an_answer_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    // Hold the decider at its first read until the stream has slept under both wakers.
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    let [(first, _), (second, waker)] = &wakers;
    held(at_read).await;
    assert_eq!((first.wakes(), second.wakes()), (0, 0));
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while second.wakes() == 0 {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    assert_eq!((first.wakes(), second.wakes()), (0, 1));
    let mut cx = Context::from_waker(waker);
    match Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(answer))) => {
            assert_eq!(answer.request_id, [1]);
            assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
        }
        other => panic!("the decision at this poll: {other:?}"),
    }
}

#[tokio::test]
async fn a_frame_wakes_a_stream_that_slept_with_its_tasks_budget_spent() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert_eq!(woken.wakes(), before + 1);
    told_at_once(&mut stream, 1);
}

#[tokio::test]
async fn an_answer_wakes_a_stream_whose_request_a_spent_budget_held_back() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    // The spent budget defers submission until the second poll.
    let woken = slept_with_no_budget(&mut stream).await;
    held(at_read).await;
    let before = woken.wakes();
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while woken.wakes() == before {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    assert_eq!(woken.wakes(), before + 1);
    let mut cx = Context::from_waker(Waker::noop());
    match Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [1]),
        other => panic!("the decision at this poll: {other:?}"),
    }
}

struct Counted<S>(S, Arc<AtomicU32>);

impl<S: Stream + Unpin> Stream for Counted<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        Pin::new(&mut self.0).poll_next(cx)
    }
}

/// A local reply can leave another frame ready without an intervening wake.
#[tokio::test]
async fn a_stream_polled_again_asks_no_side_that_woke_nothing() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, inbound) = mpsc::channel::<Result<proto::DecideRequest, Status>>(4);
    let asked = Arc::new(AtomicU32::new(0));
    let inbound = Counted(ReceiverStream::new(inbound), Arc::clone(&asked));
    let mut stream = match serve(Arc::clone(&bed.shared), &told(NAME), inbound) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    let asked = || asked.load(Ordering::Relaxed);
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    for _ in 0..4 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!((asked(), woken.wakes()), (1, 0));
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert!(frames.try_send(Ok(no_budget(2))).is_ok());
    assert_eq!(woken.wakes(), 1);
    told_at_once(&mut stream, 1);
    assert_eq!(asked(), 2);
    told_at_once(&mut stream, 2);
    assert_eq!((asked(), woken.wakes()), (3, 1));
    for _ in 0..2 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!(asked(), 4);
}

/// A read of either side with the budget spent would trigger a runtime wake.
#[tokio::test]
async fn a_sleeping_stream_polled_with_its_tasks_budget_spent_asks_neither_side() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let (woken, waker) = Woken::waker();
    // Both reads first hit the budget limit. The next poll registers their wakers.
    polled_with_no_budget(&mut stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    let before = woken.wakes();
    assert!(before > 0, "the runtime's refusal wakes the stream");
    polled_with_no_budget(&mut stream, &waker).await;
    assert_eq!(woken.wakes(), before);
}

#[tokio::test]
async fn a_frame_a_spent_budget_hid_is_read_at_the_next_poll_ahead_of_the_runtimes_wake() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    let (_woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    match next_ahead_of_the_runtimes_wake(&mut stream, &waker).await {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(
            (busy(&answer), answer.request_id.as_slice()),
            (Reason::BudgetGoneOnArrival, &[1][..])
        ),
        other => panic!("the stream's own answer at this poll: {other:?}"),
    }
}

#[tokio::test]
async fn a_decision_a_spent_budget_hid_leaves_at_the_next_poll_ahead_of_the_runtimes_wake() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    let answered = async {
        while woken.wakes() == 0 {
            sleep(MS).await;
        }
    };
    assert!(
        timeout(PATIENCE, answered).await.is_ok(),
        "the answer's wake"
    );
    match next_ahead_of_the_runtimes_wake(&mut stream, &waker).await {
        Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [1]),
        other => panic!("the decision at this poll: {other:?}"),
    }
}

/// The first answer takes the queue's waker, so a second queued answer cannot rely on another wake.
#[tokio::test]
async fn a_second_answer_in_the_queue_leaves_at_the_next_poll_with_no_wake_between() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, inbound) = mpsc::channel(2);
    let mut stream = match serve(
        Arc::clone(&bed.shared),
        &told(NAME),
        ReceiverStream::new(inbound),
    ) {
        Ok(stream) => stream,
        Err(status) => panic!("a present gateway's stream opens: {status:?}"),
    };
    // Hold the decider at its first read until one poll has submitted both requests.
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    assert!(frames.try_send(Ok(frame(2, 2))).is_ok());
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    held(at_read).await;
    release.send(()).expect("the decider waits for the case");
    let both = async {
        while stream.decided.len() < 2 {
            sleep(MS).await;
        }
    };
    assert!(timeout(PATIENCE, both).await.is_ok(), "the two answers");
    assert_eq!(woken.wakes(), 1);
    for id in [1, 2] {
        match Pin::new(&mut stream).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(answer))) => assert_eq!(answer.request_id, [id]),
            other => panic!("the decision at this poll: {other:?}"),
        }
    }
    assert_eq!(woken.wakes(), 1);
}
