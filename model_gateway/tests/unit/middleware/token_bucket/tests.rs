use std::sync::atomic;

use super::*;

/// With refill, admission spends rate budget and a completion frees a
/// concurrency slot only: after the burst a request needs both a free
/// slot and refilled budget.
#[tokio::test(start_paused = true)]
async fn test_token_bucket_basic() {
    let bucket = TokenBucket::new(10, 5);

    assert!(bucket.try_acquire(5.0).is_ok());
    assert!(bucket.try_acquire(5.0).is_ok());

    // Burst spent and every slot taken.
    assert!(bucket.try_acquire(1.0).is_err());

    // A completion frees a slot but hands no budget back.
    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_err());

    // 1.5 tokens refilled: the free slot can be taken, once.
    tokio::time::advance(Duration::from_millis(300)).await;
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());
}

/// Refill replaces spent budget but never mints concurrency: with every
/// slot taken, waiting adds budget and still admits nothing until a
/// request completes.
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

/// A burst of `capacity` admissions followed by their completions leaves
/// the budget empty: the sustained rate is the refill, not the turnover.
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

    // 1.2 tokens at 2/s: exactly one more admission.
    tokio::time::advance(Duration::from_millis(600)).await;
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());
}

/// `try_take` spends budget without holding a slot: the per-second check
/// of a caller that bounds concurrency itself.
#[tokio::test(start_paused = true)]
async fn try_take_spends_budget_without_a_slot() {
    let bucket = TokenBucket::new(2, 2);
    assert!(bucket.try_take(1.0).is_ok());
    assert!(bucket.try_take(1.0).is_ok());
    assert!(bucket.try_take(1.0).is_err(), "budget spent");

    // No slot was taken: once 1.2 tokens refill, one admission fits.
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
    // With refill_rate=0, tokens should only come back via return_tokens()
    let bucket = TokenBucket::new(2, 0);

    // Acquire both tokens
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_ok());

    // No more tokens available
    assert!(bucket.try_acquire(1.0).is_err());

    // refill_rate=0 should NOT refill automatically even after waiting
    tokio::time::advance(Duration::from_millis(500)).await;
    assert!(bucket.try_acquire(1.0).is_err());

    bucket.return_tokens(1.0);
    assert!(bucket.try_acquire(1.0).is_ok());

    // No more tokens again
    assert!(bucket.try_acquire(1.0).is_err());
}

#[tokio::test(start_paused = true)]
async fn test_token_bucket_zero_refill_with_notify() {
    // Test that acquire wakes up when tokens are returned
    let bucket = Arc::new(TokenBucket::new(1, 0));

    // Acquire the only token
    assert!(bucket.try_acquire(1.0).is_ok());

    let bucket_clone = bucket.clone();

    // Spawn a task that will return the token after a delay
    #[expect(
        clippy::disallowed_methods,
        reason = "Test helper: short-lived task that completes before test ends"
    )]
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        bucket_clone.return_tokens(1.0);
    });

    // This should wait and then succeed when token is returned
    let result = bucket.acquire_timeout(1.0, Duration::from_secs(1)).await;
    assert!(result.is_ok());
}

#[tokio::test]
async fn test_return_tokens_sync() {
    // Test that sync return works correctly
    let bucket = TokenBucket::new(2, 0);

    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_ok());
    assert!(bucket.try_acquire(1.0).is_err());

    // Use sync return
    bucket.return_tokens_sync(1.0);
    assert!(bucket.try_acquire(1.0).is_ok());
}

/// A waiter task for one token, joined once it is in the queue. Its
/// timeout is a guard: on the paused clock it fires only when every task
/// is idle, never because the test thread was descheduled on a loaded host.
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
    // The returned token is already granted to the waiter.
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

    // The survivor is now first in line.
    bucket.return_tokens(1.0);
    survivor.await.expect("survivor").expect("grant");
}

/// Waiters that leave from the middle and from the back of the queue take
/// no other waiter's place: those that stay are served in arrival order.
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

/// A waiter that leaves a long queue reads a bounded count of ids: of 4,000
/// queued waiters the last and the middle one each read the walked places
/// and a handful of ids more on their way out, not one id for every waiter
/// ahead of them, and the front one reads its own alone.
#[tokio::test(start_paused = true)]
async fn a_waiter_that_leaves_a_long_queue_reads_a_bounded_count_of_ids() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    const QUEUED: usize = 4_000;
    // The walked places, then the halvings of 4,000 entries with room to
    // spare.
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

/// Waiters that leave a long queue from its middle empty their places where
/// they stand: the places the queue passes over to drop the empty ones grow
/// with the waiters, not with their square.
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

        // Every waiter leaves from the middle of those that still wait: the
        // places beside the middle, one above, one below, outward.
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

/// The place found is the place a walk of the whole queue finds: within the
/// walked places and past them, behind waiters that left and in a queue
/// that wraps around the end of its buffer; and no place for an id the
/// queue does not hold.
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
    // Fill the buffer, serve half of it and fill it again: the queue now
    // wraps around the end of its buffer.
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
    // Waiters leave from past the walked places and from within them.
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

/// With refill enabled and no other bucket traffic, the front waiter's
/// refill timer must drive grants for the whole queue, in FIFO order.
#[tokio::test(start_paused = true)]
async fn test_refill_serves_fifo_waiters_without_other_traffic() {
    let bucket = Arc::new(TokenBucket::new(2, 50));
    // Spend the burst without holding slots, so only the budget gates.
    bucket.try_take(2.0).unwrap();

    let first = registered_waiter(&bucket, 1).await;
    let second = registered_waiter(&bucket, 2).await;

    first.await.expect("first waiter").expect("first grant");
    second.await.expect("second waiter").expect("second grant");
}

/// A front waiter held back by the concurrency bound parks without a
/// timer; the return that frees the slot must wake it to arm the refill
/// timer, instead of leaving it parked until its own timeout.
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

    // The slot frees after 200 ms; the budget (1/s) covers the waiter
    // a second after its arrival, well inside its timeout.
    tokio::time::advance(Duration::from_millis(200)).await;
    bucket.return_tokens(1.0);
    waiter
        .await
        .expect("waiter")
        .expect("grant via the refill timer armed on return");
}

/// When the front waiter times out, the next waiter takes over the
/// refill timer instead of waiting forever for a grant.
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
        // Release the grant the waiter still holds.
        bucket.return_tokens(1.0);
    }
    assert_eq!(bucket.available_tokens(), 1.0);
}

/// An admission and a release write their log lines with the bucket
/// unlocked, each line carrying the values read under the lock: a
/// subscriber that tries the lock at every event finds it free.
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

    // Keeps the text of every event and counts those that found the
    // bucket locked.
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

/// A waker that counts its wakes and those that found the bucket locked.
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

    /// The wakes so far, and how many of them found the bucket locked.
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

/// A grant wakes its waiter with the bucket unlocked, on the path of a
/// return and on the path of a granted waiter that leaves: a waker that
/// tries the lock at every wake finds it free.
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

    // The return grants the first waiter; the first leaves with its grant
    // uncollected, which grants the second.
    bucket.return_tokens_sync(1.0);
    drop(first);

    let (wakes, locked) = probe.counts();
    assert_eq!(wakes, 2);
    assert_eq!(locked, 0, "a waiter woken with the bucket locked");
    assert!(second.as_mut().poll(&mut cx).is_ready());
}

/// With refill, the return that grants the first waiter also wakes the
/// second, now the front, so it arms its refill timer. The grant pass and
/// the return both ask for that wake: the front is woken once, with the
/// bucket unlocked.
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

    // A second refills the budget; the slot stays taken until the return.
    tokio::time::advance(Duration::from_secs(1)).await;
    assert_eq!(bucket.available_tokens(), 1.0);
    bucket.return_tokens_sync(1.0);

    assert_eq!(first_probe.counts().0, 1);
    let (wakes, locked) = front_probe.counts();
    assert_eq!(wakes, 1);
    assert_eq!(locked, 0, "the front was woken with the bucket locked");
    // No second wake is left stored for the front to spin on.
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
