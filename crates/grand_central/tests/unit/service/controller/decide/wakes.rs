//! A sleeping stream's wakes: what wakes it, under which waker, and which side its next poll asks.

use super::*;

/// Polls `stream`, which sleeps, under one waker and then under
/// another: how often the second was woken is read at `Woken`.
fn slept_under_two<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let wakers = [Woken::waker(), Woken::waker()];
    for (_, waker) in &wakers {
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    }
    let [_, (second, _)] = wakers;
    second
}

/// Either end wakes a sleeping stream under the waker it was last
/// polled under: a stream polled under another one holds that one.
#[tokio::test]
async fn an_end_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let bed = bed().await;
    // The sweep lets the gateway go.
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(second.wakes(), 1);
    // The listeners close, under a new presence.
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let second = slept_under_two(&mut stream);
    bed.stop.send_replace(true);
    assert_eq!(second.wakes(), 1);
}

/// Polls `stream`, which sleeps, under `waker`, behind what spends the
/// budget of the task's poll it is called in.
fn refused_by_the_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    // More units than a task's budget holds.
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

/// Polls `stream`, which sleeps, under `waker` in a poll of the case's
/// task that spent its budget first. The task then yields, as the runtime
/// makes one that spent its budget.
async fn polled_with_no_budget<S: Stream + Unpin>(stream: &mut S, waker: &Waker) {
    poll_fn(|_| {
        refused_by_the_budget(&mut *stream, waker);
        Poll::Ready(())
    })
    .await;
    yield_now().await;
}

/// What `stream` answers at its next poll behind one that spent its
/// task's budget, in the same poll of the case's task. That next poll
/// runs outside the budget, ahead of the wake the runtime owes a side it
/// refused.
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

/// Polls `stream`, which sleeps, in a poll of the case's task that spent
/// its budget first, then in the task's next poll under the same
/// waker, as the runtime polls a task it made yield.
async fn slept_with_no_budget<S: Stream + Unpin>(stream: &mut S) -> Arc<Woken> {
    let (woken, waker) = Woken::waker();
    polled_with_no_budget(stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut *stream).poll_next(&mut cx).is_pending());
    woken
}

/// Either end wakes a stream that slept with its task's budget spent:
/// the runtime refuses a budgeted wait before it registers a waker, and
/// a stream's two waits run outside the budget.
#[tokio::test]
async fn an_end_wakes_a_stream_that_slept_with_its_tasks_budget_spent() {
    let bed = bed().await;
    // The sweep lets the gateway go. The budget's own wakes came first.
    let seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    seat.end(bed.now());
    bed.at(GRACE_PERIOD);
    assert_eq!(bed.shared.gateways.sweep(bed.now()), 1);
    assert_eq!(woken.wakes(), before + 1);
    // The listeners close, under a new presence.
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let woken = slept_with_no_budget(&mut stream).await;
    let before = woken.wakes();
    bed.stop.send_replace(true);
    assert_eq!(woken.wakes(), before + 1);
}

/// A request that brings no budget: the stream answers it itself, in the
/// poll that reads it.
fn no_budget(id: u8) -> proto::DecideRequest {
    let mut none = frame(id, u64::from(id));
    none.facts
        .as_mut()
        .expect("the case's frame has facts")
        .budget_micros = 0;
    none
}

/// A frame wakes a sleeping stream under the waker it was last polled
/// under, once, and the stream reads the frame at its next poll.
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

/// A decider's answer wakes a sleeping stream under the waker it was last
/// polled under, once, and the answer leaves at the stream's next poll.
#[tokio::test]
async fn an_answer_wakes_a_stream_under_the_waker_it_was_last_polled_under() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    // The first poll hands the request to its decider, which the case
    // holds at its first read: the stream sleeps under both wakers.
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

/// A frame wakes a stream that slept with its task's budget spent. The
/// runtime refused the read of the gateway's side before it registered a
/// waker, and woke the stream for it. So the stream's next poll asks that
/// side again.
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

/// An answer wakes a stream whose request the runtime's budget held back
/// a poll. The poll that spent the budget was refused the read of the
/// gateway's side. The next poll reads the request and hands it on, and
/// its decider's answer wakes the stream.
#[tokio::test]
async fn an_answer_wakes_a_stream_whose_request_a_spent_budget_held_back() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    // The second of the two polls hands the request to its decider, which
    // the case holds at its first read.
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

/// The gateway's side, counting how often the stream asks it.
struct Counted<S>(S, Arc<AtomicU32>);

impl<S: Stream + Unpin> Stream for Counted<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        self.1.fetch_add(1, Ordering::Relaxed);
        Pin::new(&mut self.0).poll_next(cx)
    }
}

/// A sleeping stream polled again asks its gateway's side nothing: the
/// side holds the stream's waker and woke nothing. The transport polls a
/// stream again behind every answer and every frame it sends. A frame's
/// wake has the side asked once more, and a frame the stream answered
/// itself leaves the side to ask at the next poll, with no wake between.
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
    // The stream sleeps: its first poll asked the side once, and three
    // more polls ask it nothing.
    for _ in 0..4 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!((asked(), woken.wakes()), (1, 0));
    // Two frames at once wake it once. The first is the stream's own to
    // answer: the side is asked for it alone, and left with the second.
    assert!(frames.try_send(Ok(no_budget(1))).is_ok());
    assert!(frames.try_send(Ok(no_budget(2))).is_ok());
    assert_eq!(woken.wakes(), 1);
    told_at_once(&mut stream, 1);
    assert_eq!(asked(), 2);
    // No wake came since: the next poll asks the side all the same.
    told_at_once(&mut stream, 2);
    assert_eq!((asked(), woken.wakes()), (3, 1));
    // The side is empty: one poll leaves it pending, and one more asks it
    // nothing.
    for _ in 0..2 {
        assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    }
    assert_eq!(asked(), 4);
}

/// A sleeping stream polled again with its task's budget spent asks
/// neither side. The runtime refuses a side asked there and wakes the
/// stream for it, and no wake comes. The queue of answers holds the
/// stream's waker as the gateway's side does.
#[tokio::test]
async fn a_sleeping_stream_polled_with_its_tasks_budget_spent_asks_neither_side() {
    let bed = bed().await;
    let _seat = bed.welcomed(NAME, 1);
    let (_frames, mut stream) = by_hand(&bed);
    let (woken, waker) = Woken::waker();
    // Both sides are refused at the first poll and wake the stream. The
    // second poll leaves each pending under its waker.
    polled_with_no_budget(&mut stream, &waker).await;
    let mut cx = Context::from_waker(&waker);
    assert!(Pin::new(&mut stream).poll_next(&mut cx).is_pending());
    let before = woken.wakes();
    assert!(before > 0, "the runtime's refusal wakes the stream");
    polled_with_no_budget(&mut stream, &waker).await;
    assert_eq!(woken.wakes(), before);
}

/// A frame the runtime's budget hid is read at the stream's next poll,
/// ahead of the wake the runtime owes for it. The poll that spent its
/// task's budget was refused the gateway's side, and a side refused holds
/// no waker. So it stays to ask, as it does at every poll on main.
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

/// A decision the runtime's budget hid leaves at the stream's next poll,
/// ahead of the wake the runtime owes for it. The queue of answers stays
/// to ask there, as the gateway's side does.
#[tokio::test]
async fn a_decision_a_spent_budget_hid_leaves_at_the_next_poll_ahead_of_the_runtimes_wake() {
    let (step, at_read, release) = hold();
    let bed = bed_with((1, 8), None, [step]).await;
    let _seat = bed.welcomed(NAME, 1);
    let (frames, mut stream) = by_hand(&bed);
    assert!(frames.try_send(Ok(frame(1, 1))).is_ok());
    let (woken, waker) = Woken::waker();
    let mut cx = Context::from_waker(&waker);
    // The request is with its decider, which the case holds at its first
    // read, and the stream sleeps until the answer wakes it.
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

/// A second answer that waits in a stream's queue leaves at the stream's
/// next poll. It woke nothing: the first answer took the queue's waker.
/// So the queue behind an answer is asked again, with no wake between.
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
    // One poll hands both requests to their decider, which the case holds
    // at its first read: the stream sleeps.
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
