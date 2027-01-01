use std::sync::atomic;

use super::*;

#[tokio::test(start_paused = true)]
async fn test_token_bucket_basic() {
    let bucket = TokenBucket::new(10, 5);

    assert!(bucket.try_acquire(5.0).is_ok());
    assert!(bucket.try_acquire(5.0).is_ok());

    assert!(bucket.try_acquire(1.0).is_err());

    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_err());

    tokio::time::advance(Duration::from_millis(300)).await;
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());
}

#[tokio::test(start_paused = true)]
async fn refill_cannot_push_inflight_above_capacity() {
    let bucket = TokenBucket::new(2, 1000);
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_ok());

    tokio::time::advance(Duration::from_millis(100)).await;
    assert_eq!(
        bucket.available_tokens(),
        2.0,
        "the budget refills to capacity while the slots are held"
    );
    assert!(bucket.try_acquire(1.0).is_err(), "no slot is free");

    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());
}

#[tokio::test(start_paused = true)]
async fn completions_do_not_replenish_the_rate_budget() {
    let bucket = TokenBucket::new(4, 2);
    for _ in 0..4 {
        assert!(bucket.try_acquire(1.0).is_ok());
    }
    for _ in 0..4 {
        bucket.return_tokens(1.0);
    }
    assert!(
        bucket.try_acquire(1.0).is_err(),
        "budget spent; completions hand none back"
    );

    tokio::time::advance(Duration::from_millis(600)).await;
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());
}

#[tokio::test(start_paused = true)]
async fn try_take_spends_budget_without_a_slot() {
    let bucket = TokenBucket::new(2, 2);
    assert!(bucket.try_take(1.0).is_ok());
    assert!(bucket.try_take(1.0).is_ok());
    assert!(bucket.try_take(1.0).is_err(), "budget spent");

    tokio::time::advance(Duration::from_millis(600)).await;
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(
        bucket.try_acquire(1.0).is_err(),
        "1.2 tokens: one admission"
    );
}

#[tokio::test(start_paused = true)]
async fn test_token_bucket_refill() {
    let bucket = TokenBucket::new(10, 10);

    assert!(bucket.try_acquire(10.0).is_ok());

    tokio::time::advance(Duration::from_millis(500)).await;

    assert_eq!(
        bucket.available_tokens(),
        5.0,
        "half a second at ten tokens per second"
    );
}

#[tokio::test(start_paused = true)]
async fn test_token_bucket_zero_refill_rate() {
    let bucket = TokenBucket::new(2, 0);

    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_ok());

    assert!(bucket.try_acquire(1.0).is_err());

    tokio::time::advance(Duration::from_millis(500)).await;
    assert!(bucket.try_acquire(1.0).is_err());

    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_ok());

    assert!(bucket.try_acquire(1.0).is_err());
}

#[tokio::test(start_paused = true)]
async fn test_token_bucket_zero_refill_with_notify() {
    let bucket = Arc::new(TokenBucket::new(1, 0));

    assert!(bucket.try_acquire(1.0).is_ok());

    let bucket_clone = bucket.clone();

    #[expect(
        clippy::disallowed_methods,
        reason = "Test helper: short-lived task that completes before test ends"
    )]
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        bucket_clone.return_tokens(1.0);
    });

    let result = bucket.acquire_timeout(1.0, Duration::from_secs(1)).await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn test_return_tokens_sync() {
    let bucket = TokenBucket::new(2, 0);

    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());

    bucket.return_tokens_sync(1.0);
    assert!(bucket.try_acquire(1.0).is_ok());
}

async fn registered_waiter(
    bucket: &Arc<TokenBucket>,
    expected_waiters: usize,
) -> tokio::task::JoinHandle<Result<(), Elapsed>> {
    let waiter_bucket = bucket.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "Test helper: waiter tasks are joined or aborted before the test ends"
    )]
    let handle = tokio::spawn(async move {
        waiter_bucket
            .acquire_timeout(1.0, Duration::from_secs(5))
            .await
    });
    while bucket.waiter_count() < expected_waiters {
        tokio::task::yield_now().await;
    }
    handle
}

#[tokio::test(start_paused = true)]
async fn test_fifo_waiters_served_in_arrival_order() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    assert!(bucket.try_acquire(1.0).is_ok());

    let first = registered_waiter(&bucket, 1).await;
    let second = registered_waiter(&bucket, 2).await;
    let third = registered_waiter(&bucket, 3).await;

    bucket.return_tokens(1.0);
    first.await.expect("first waiter").expect("first grant");
    assert!(!second.is_finished());
    assert!(!third.is_finished());

    bucket.return_tokens(1.0);
    second.await.expect("second waiter").expect("second grant");
    assert!(!third.is_finished());

    bucket.return_tokens(1.0);
    third.await.expect("third waiter").expect("third grant");
    assert_eq!(bucket.available_tokens(), 0.0);
}

#[tokio::test(start_paused = true)]
async fn test_try_acquire_cannot_barge_past_waiters() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    assert!(bucket.try_acquire(1.0).is_ok());

    let waiter = registered_waiter(&bucket, 1).await;

    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_err());
    waiter.await.expect("waiter").expect("grant");
}

#[tokio::test(start_paused = true)]
async fn test_cancelled_waiter_leaves_queue_and_returns_grant() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    assert!(bucket.try_acquire(1.0).is_ok());

    let cancelled = registered_waiter(&bucket, 1).await;
    let survivor = registered_waiter(&bucket, 2).await;

    cancelled.abort();
    let _ = cancelled.await;
    assert_eq!(bucket.waiter_count(), 1);

    bucket.return_tokens(1.0);
    survivor.await.expect("survivor").expect("grant");
}

#[tokio::test(start_paused = true)]
async fn set_capacity_shrinks_without_overadmitting_and_widening_wakes_waiters() {
    let bucket = Arc::new(TokenBucket::new(5, 0));
    assert!(bucket.try_acquire(4.0).is_ok());

    bucket.set_capacity(2);
    assert_eq!(bucket.available_tokens(), 0.0);
    assert!(bucket.try_acquire(1.0).is_err());

    bucket.set_capacity(3);
    assert_eq!(bucket.available_tokens(), 0.0);
    assert!(bucket.try_acquire(1.0).is_err());

    bucket.return_tokens(1.0);
    assert_eq!(bucket.available_tokens(), 0.0);
    assert!(bucket.try_acquire(1.0).is_err());

    let first = registered_waiter(&bucket, 1).await;
    let second = registered_waiter(&bucket, 2).await;

    bucket.set_capacity(4);
    first.await.expect("first task").expect("granted on widen");
    assert!(!second.is_finished());

    bucket.return_tokens(1.0);
    second
        .await
        .expect("second task")
        .expect("granted on return");
    assert_eq!(bucket.available_tokens(), 0.0);
}

#[tokio::test(start_paused = true)]
async fn set_capacity_cancelled_grant_after_shrink_and_refill_widen() {
    let bucket = Arc::new(TokenBucket::new(3, 0));
    assert!(bucket.try_acquire(3.0).is_ok());
    let granted_then_cancelled = registered_waiter(&bucket, 1).await;

    bucket.set_capacity(4);
    bucket.set_capacity(2);
    granted_then_cancelled.abort();
    let _ = granted_then_cancelled.await;
    assert_eq!(bucket.available_tokens(), 0.0);
    assert!(bucket.try_acquire(1.0).is_err());

    let refilling = Arc::new(TokenBucket::new(4, 10));
    assert!(refilling.try_acquire(4.0).is_ok());
    let stalled = registered_waiter(&refilling, 1).await;

    refilling.set_capacity(2);
    assert_eq!(refilling.available_tokens(), 0.0);
    refilling.set_capacity(5);
    tokio::time::advance(Duration::from_millis(100)).await;
    stalled
        .await
        .expect("stalled task")
        .expect("granted after refill timer armed by widen");
}

#[tokio::test(start_paused = true)]
async fn waiters_that_leave_keep_the_order_of_those_that_stay() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    assert!(bucket.try_acquire(1.0).is_ok());

    let first = registered_waiter(&bucket, 1).await;
    let second = registered_waiter(&bucket, 2).await;
    let third = registered_waiter(&bucket, 3).await;
    let fourth = registered_waiter(&bucket, 4).await;
    let fifth = registered_waiter(&bucket, 5).await;

    second.abort();
    let _ = second.await;
    fifth.abort();
    let _ = fifth.await;
    assert_eq!(bucket.waiter_count(), 3);

    bucket.return_tokens(1.0);
    first.await.expect("first waiter").expect("first grant");
    assert!(!third.is_finished());
    assert!(!fourth.is_finished());

    bucket.return_tokens(1.0);
    third.await.expect("third waiter").expect("third grant");
    assert!(!fourth.is_finished());

    bucket.return_tokens(1.0);
    fourth.await.expect("fourth waiter").expect("fourth grant");
    assert_eq!(bucket.waiter_count(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_waiter_that_leaves_a_long_queue_reads_a_bounded_count_of_ids() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    const QUEUED: usize = 4_000;
    // After the initial scan, 16 more reads allow for binary search over 4,000 IDs with slack.
    const BOUND: usize = WALKED_PLACES + 16;

    let bucket = TokenBucket::new(1, 0);
    assert!(bucket.try_acquire(1.0).is_ok());
    let mut context = Context::from_waker(Waker::noop());
    let mut queued = Vec::with_capacity(QUEUED);
    for _ in 0..QUEUED {
        let mut waiter = Box::pin(bucket.acquire(1.0));
        assert!(waiter.as_mut().poll(&mut context).is_pending());
        queued.push(waiter);
    }
    assert_eq!(bucket.waiter_count(), QUEUED);

    let mut ids_read_as_it_leaves = |place: usize| {
        let before = WAITER_ID_READS.get();
        drop(queued.remove(place));
        WAITER_ID_READS.get() - before
    };
    let back = ids_read_as_it_leaves(QUEUED - 1);
    let middle = ids_read_as_it_leaves(QUEUED / 2);
    let front = ids_read_as_it_leaves(0);

    assert_eq!(bucket.waiter_count(), QUEUED - 3);
    assert!(back <= BOUND, "the last waiter read {back} ids");
    assert!(middle <= BOUND, "the middle waiter read {middle} ids");
    assert_eq!(front, 1, "the front waiter read {front} ids");
}

#[tokio::test(start_paused = true)]
async fn waiters_that_leave_from_the_middle_move_a_bounded_count_of_places() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use crate::middleware::fifo::SETTLED_PLACES;

    let mut context = Context::from_waker(Waker::noop());
    for queued in [512_usize, 4_096, 32_768] {
        let bucket = TokenBucket::new(1, 0);
        assert!(bucket.try_acquire(1.0).is_ok());
        let mut waiters = Vec::with_capacity(queued);
        for _ in 0..queued {
            let mut waiter = Box::pin(bucket.acquire(1.0));
            assert!(waiter.as_mut().poll(&mut context).is_pending());
            waiters.push(Some(waiter));
        }
        assert_eq!(bucket.waiter_count(), queued);

        let before = SETTLED_PLACES.get();
        let (mut below, mut above) = (queued / 2, queued / 2);
        while below > 0 || above < queued {
            if above < queued {
                waiters[above] = None;
                above += 1;
            }
            if below > 0 {
                below -= 1;
                waiters[below] = None;
            }
        }
        let settled = SETTLED_PLACES.get() - before;

        assert_eq!(bucket.waiter_count(), 0);
        assert!(
            settled <= 2 * queued,
            "{queued} waiters left from the middle: {settled} places passed over"
        );
    }
}

#[test]
fn the_place_of_a_waiter_is_the_one_a_walk_finds() {
    let mut queue = VecDeque::with_capacity(4 * WALKED_PLACES);
    let mut next_id = 0;
    let mut join = |queue: &mut VecDeque<(u64, Option<Waiter>)>| {
        queue.push_back((
            next_id,
            Some(Waiter {
                tokens: 1.0,
                notify: Arc::new(Notify::new()),
            }),
        ));
        next_id += 1;
    };
    while queue.len() < queue.capacity() {
        join(&mut queue);
    }
    for _ in 0..queue.len() / 2 {
        queue.pop_front();
    }
    while queue.len() < queue.capacity() {
        join(&mut queue);
    }
    assert!(!queue.as_slices().1.is_empty(), "the queue does not wrap");
    for place in [
        3 * WALKED_PLACES,
        2 * WALKED_PLACES + 1,
        WALKED_PLACES,
        5,
        2,
    ] {
        queue.remove(place);
    }

    for id in 0..=next_id {
        assert_eq!(
            waiter_position(&queue, id),
            queue.iter().position(|(place, _)| *place == id),
            "waiter {id}"
        );
    }
    assert_eq!(waiter_position(&VecDeque::new(), 0), None);
}

#[tokio::test(start_paused = true)]
async fn test_timed_out_waiter_does_not_leak_tokens() {
    let bucket = Arc::new(TokenBucket::new(1, 0));
    assert!(bucket.try_acquire(1.0).is_ok());

    let result = bucket.acquire_timeout(1.0, Duration::from_millis(20)).await;
    assert!(result.is_err());
    assert_eq!(bucket.waiter_count(), 0);

    bucket.return_tokens(1.0);
    assert_eq!(bucket.available_tokens(), 1.0);
}

#[tokio::test(start_paused = true)]
async fn test_refill_serves_fifo_waiters_without_other_traffic() {
    let bucket = Arc::new(TokenBucket::new(2, 50));
    bucket.try_take(2.0).unwrap();

    let first = registered_waiter(&bucket, 1).await;
    let second = registered_waiter(&bucket, 2).await;

    first.await.expect("first waiter").expect("first grant");
    second.await.expect("second waiter").expect("second grant");
}

#[tokio::test(start_paused = true)]
async fn test_return_wakes_slot_blocked_front_to_arm_refill_timer() {
    let bucket = Arc::new(TokenBucket::new(1, 1));
    bucket.try_acquire(1.0).unwrap();

    let waiter_bucket = Arc::clone(&bucket);
    #[expect(
        clippy::disallowed_methods,
        reason = "Test helper: the waiter task is joined before the test ends"
    )]
    let waiter = tokio::spawn(async move {
        waiter_bucket
            .acquire_timeout(1.0, Duration::from_millis(2500))
            .await
    });
    while bucket.waiter_count() < 1 {
        tokio::task::yield_now().await;
    }

    // At 1 token/s, the budget covers the waiter at 1 s, between the 200 ms return and timeout.
    tokio::time::advance(Duration::from_millis(200)).await;
    bucket.return_tokens(1.0);
    waiter
        .await
        .expect("waiter")
        .expect("grant via the refill timer armed on return");
}

#[tokio::test(start_paused = true)]
async fn test_cancelled_front_waiter_hands_refill_timer_to_next() {
    let bucket = Arc::new(TokenBucket::new(1, 20));
    bucket.try_take(1.0).unwrap();

    let front = registered_waiter(&bucket, 1).await;
    let survivor = registered_waiter(&bucket, 2).await;

    front.abort();
    let _ = front.await;
    assert_eq!(bucket.waiter_count(), 1);

    survivor.await.expect("survivor").expect("grant via refill");
}

#[tokio::test(start_paused = true)]
async fn test_no_lost_wakeup_under_tight_release_acquire_loop() {
    let bucket = Arc::new(TokenBucket::new(1, 0));

    for _ in 0..200 {
        assert!(bucket.try_acquire(1.0).is_ok());
        let waiter = registered_waiter(&bucket, 1).await;
        bucket.return_tokens(1.0);
        waiter
            .await
            .expect("waiter task")
            .expect("waiter must be granted, not time out");
        bucket.return_tokens(1.0);
    }
    assert_eq!(bucket.available_tokens(), 1.0);
}

#[tokio::test(start_paused = true)]
async fn the_log_lines_of_an_admission_and_a_release_are_written_unlocked() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::observability::logging::test_support::test_subscriber;

    struct Message<'a>(&'a mut String);
    impl tracing::field::Visit for Message<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                *self.0 = format!("{value:?}");
            }
        }
    }

    struct LockProbe {
        bucket: Arc<TokenBucket>,
        lines: Arc<Mutex<Vec<String>>>,
        locked: Arc<AtomicUsize>,
    }
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for LockProbe {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if self.bucket.inner.try_lock().is_none() {
                self.locked.fetch_add(1, Ordering::Relaxed);
            }
            let mut text = String::new();
            event.record(&mut Message(&mut text));
            self.lines.lock().push(text);
        }
    }

    let bucket = Arc::new(TokenBucket::new(1, 0));
    let lines = Arc::new(Mutex::new(Vec::new()));
    let locked = Arc::new(AtomicUsize::new(0));
    let probe = LockProbe {
        bucket: Arc::clone(&bucket),
        lines: Arc::clone(&lines),
        locked: Arc::clone(&locked),
    };
    let _subscriber = test_subscriber(probe);

    assert!(bucket.try_acquire(1.0).is_ok());
    bucket.return_tokens_sync(1.0);

    assert_eq!(
        *lines.lock(),
        [
            "Token bucket: 1 tokens available, requesting 1",
            "Token bucket: acquired 1 tokens, 0 remaining",
            "Token bucket: returned 1 tokens, 1 available",
        ]
    );
    assert_eq!(
        locked.load(Ordering::Relaxed),
        0,
        "log lines written with the bucket locked"
    );
}

struct LockProbe {
    bucket: Arc<TokenBucket>,
    wakes: atomic::AtomicUsize,
    locked: atomic::AtomicUsize,
}

impl LockProbe {
    fn new(bucket: &Arc<TokenBucket>) -> Arc<Self> {
        Arc::new(Self {
            bucket: Arc::clone(bucket),
            wakes: Default::default(),
            locked: Default::default(),
        })
    }

    fn counts(&self) -> (usize, usize) {
        let relaxed = atomic::Ordering::Relaxed;
        (self.wakes.load(relaxed), self.locked.load(relaxed))
    }
}

impl std::task::Wake for LockProbe {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        if self.bucket.inner.try_lock().is_none() {
            self.locked.fetch_add(1, atomic::Ordering::Relaxed);
        }
        self.wakes.fetch_add(1, atomic::Ordering::Relaxed);
    }
}

#[tokio::test(start_paused = true)]
async fn a_granted_waiter_is_woken_with_the_bucket_unlocked() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let bucket = Arc::new(TokenBucket::new(1, 0));
    let probe = LockProbe::new(&bucket);
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);

    assert!(bucket.try_acquire(1.0).is_ok());
    let mut first = Box::pin(bucket.acquire(1.0));
    let mut second = Box::pin(bucket.acquire(1.0));
    assert!(first.as_mut().poll(&mut cx).is_pending());
    assert!(second.as_mut().poll(&mut cx).is_pending());

    bucket.return_tokens_sync(1.0);
    drop(first);

    let (wakes, locked) = probe.counts();
    assert_eq!(wakes, 2);
    assert_eq!(locked, 0, "a waiter woken with the bucket locked");
    assert!(second.as_mut().poll(&mut cx).is_ready());
}

/// With refill, the grant and return both request a wake so the new front can arm its timer.
#[tokio::test(start_paused = true)]
async fn with_refill_the_front_behind_a_grant_is_woken_once_unlocked() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };

    let bucket = Arc::new(TokenBucket::new(1, 1));
    let first_probe = LockProbe::new(&bucket);
    let front_probe = LockProbe::new(&bucket);
    let first_waker = Waker::from(Arc::clone(&first_probe));
    let front_waker = Waker::from(Arc::clone(&front_probe));
    let mut first_cx = Context::from_waker(&first_waker);
    let mut front_cx = Context::from_waker(&front_waker);

    assert!(bucket.try_acquire(1.0).is_ok());
    let mut first = Box::pin(bucket.acquire(1.0));
    let mut front = Box::pin(bucket.acquire(1.0));
    assert!(first.as_mut().poll(&mut first_cx).is_pending());
    assert!(front.as_mut().poll(&mut front_cx).is_pending());

    tokio::time::advance(Duration::from_secs(1)).await;
    assert_eq!(bucket.available_tokens(), 1.0);
    bucket.return_tokens_sync(1.0);

    assert_eq!(first_probe.counts().0, 1);
    let (wakes, locked) = front_probe.counts();
    assert_eq!(wakes, 1);
    assert_eq!(locked, 0, "the front was woken with the bucket locked");
    let front_notify = bucket
        .inner
        .lock()
        .waiters
        .front()
        .map(|(_, waiter)| Arc::clone(&waiter.notify))
        .expect("the second waiter is the front");
    assert!(
        pin!(front_notify.notified())
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending(),
        "the front was woken twice"
    );

    assert!(first.as_mut().poll(&mut first_cx).is_ready());
    assert!(front.as_mut().poll(&mut front_cx).is_pending());
}

#[tokio::test(start_paused = true)]
async fn set_bound_bypasses_concurrency_wakes_waiters_and_preserves_rate_limit() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let bucket = Arc::new(TokenBucket::new(1, 0));
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    assert!(bucket.try_acquire(1.0).is_ok());
    let mut w1 = Box::pin(bucket.acquire(1.0));
    let mut w2 = Box::pin(bucket.acquire(1.0));
    assert!(w1.as_mut().poll(&mut cx).is_pending());
    assert!(w2.as_mut().poll(&mut cx).is_pending());
    assert_eq!(bucket.waiter_count(), 2);

    assert!(bucket.set_bound(1, Some(true)));
    assert!(bucket.is_bypassed());
    assert!(bucket.is_fully_bypassed());
    assert!(!bucket.set_bound(1, Some(true)));
    assert!(w1.as_mut().poll(&mut cx).is_ready());
    assert!(w2.as_mut().poll(&mut cx).is_ready());
    assert_eq!(bucket.waiter_count(), 0);

    bucket.return_tokens_sync(1.0);
    bucket.return_tokens_sync(1.0);
    bucket.return_tokens_sync(1.0);
    assert!(bucket.set_bound(1, Some(false)));
    assert!(!bucket.is_bypassed());
    assert_eq!(bucket.available_tokens(), 1.0);

    let refilling = Arc::new(TokenBucket::new(1, 10));
    assert!(refilling.try_acquire(1.0).is_ok());
    let mut queued = Box::pin(refilling.acquire(1.0));
    assert!(queued.as_mut().poll(&mut cx).is_pending());
    assert!(refilling.set_bound(1, Some(true)));
    assert!(refilling.is_bypassed());
    assert!(!refilling.is_fully_bypassed());
    tokio::time::advance(Duration::from_millis(100)).await;
    assert!(
        queued.as_mut().poll(&mut cx).is_ready(),
        "rate-limited bucket must still admit on refill while concurrency is bypassed"
    );
    assert!(
        refilling.try_acquire(1.0).is_err(),
        "explicit rate budget must still bind before the next refill"
    );
    assert!(refilling.set_bound(1, Some(false)));
    tokio::time::advance(Duration::from_millis(100)).await;
    assert!(
        refilling.try_acquire(1.0).is_err(),
        "with the bypass off, the in-flight bound binds again despite refill budget"
    );
    refilling.return_tokens_sync(1.0);
    refilling.return_tokens_sync(1.0);
}
