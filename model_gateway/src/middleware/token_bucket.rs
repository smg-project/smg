#[cfg(not(test))]
use std::time::Instant;
use std::{
    collections::{HashSet, VecDeque},
    sync::Arc,
    time::Duration,
};

use parking_lot::Mutex;
#[cfg(test)]
use tokio::time::Instant;
use tokio::{sync::Notify, time::error::Elapsed};
use tracing::{debug, trace};

use super::fifo::Fifo;

/// FIFO grants go directly to the oldest waiters so arrivals cannot jump the queue.
/// Each waiter has its own `Notify`. Waking or polling thousands of waiters at once
/// can starve Tokio through contention on the bucket lock.
///
/// `capacity` bounds outstanding permits. Use [`Self::try_take`] for rate limiting alone.
/// - At zero `refill_rate`, [`Self::return_tokens`] restores spent tokens immediately.
/// - With refill, completion frees only the slot. Rate budget refills at `refill_rate`
///   tokens per second up to a burst of `capacity`. See [`Self::acquire`] for cancellation.
#[derive(Clone)]
pub struct TokenBucket {
    inner: Arc<Mutex<TokenBucketInner>>,
    capacity: f64,
    refill_rate: f64, // tokens per second
}

struct TokenBucketInner {
    tokens: f64,
    inflight: f64,
    /// Unit tests can advance Tokio's paused clock. Other builds use the system clock
    /// because Tokio's `test-util` check on each `now()` would skew admission benchmarks.
    last_refill: Instant,
    waiters: Fifo<Waiter>,
    /// Uncollected grants already count against both budget and concurrency.
    granted: HashSet<u64>,
}

struct Waiter {
    tokens: f64,
    notify: Arc<Notify>,
}

/// Call `notify` after unlocking so the last wake neither prolongs the lock hold
/// nor makes the waiter contend for it. Earlier distinct waiters wake under the lock.
/// `notify_one` saves a permit even between a waiter's check and its await.
/// Without refill, the admission queue requests one token per waiter, so returning
/// one token grants at most one waiter, woken unlocked. With refill and waiters
/// left after a grant, the new front wakes last to check its timer, so grantees
/// wake under the lock.
#[derive(Default)]
struct Wakes(Option<Arc<Notify>>);

impl Wakes {
    fn push(&mut self, notify: Arc<Notify>) {
        // A grant pass and its caller both push the front: it is woken once.
        if matches!(&self.0, Some(held) if Arc::ptr_eq(held, &notify)) {
            return;
        }
        if let Some(earlier) = self.0.replace(notify) {
            earlier.notify_one();
        }
    }

    fn notify(self) {
        if let Some(notify) = self.0 {
            notify.notify_one();
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Waiter ids `waiter_position` read on this thread, for the tests that
    /// count them.
    static WAITER_ID_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn waiter_id(place: &(u64, Option<Waiter>)) -> u64 {
    #[cfg(test)]
    WAITER_ID_READS.set(WAITER_ID_READS.get() + 1);
    place.0
}

/// A short scan is cheaper and covers the default queue unless empty places
/// left by departed waiters push it past this limit.
const WALKED_PLACES: usize = 128;

/// Binary search bounds ID reads on cancellation in long queues. It relies on
/// `Fifo` appending increasing IDs and preserving their order when waiters leave.
#[inline]
fn waiter_position(places: &VecDeque<(u64, Option<Waiter>)>, id: u64) -> Option<usize> {
    if places.len() <= WALKED_PLACES {
        return places.iter().position(|place| waiter_id(place) == id);
    }
    places
        .iter()
        .take(WALKED_PLACES)
        .position(|place| waiter_id(place) == id)
        .or_else(|| places.binary_search_by_key(&id, waiter_id).ok())
}

struct FifoWaiterGuard<'a> {
    bucket: &'a TokenBucket,
    id: u64,
    tokens: f64,
    armed: bool,
}

impl Drop for FifoWaiterGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut wakes = Wakes::default();
        let mut inner = self.bucket.inner.lock();
        if inner.granted.remove(&self.id) {
            // Cancelling an uncollected grant restores both the slot and the budget.
            inner.inflight = (inner.inflight - self.tokens).max(0.0);
            inner.tokens = (inner.tokens + self.tokens).min(self.bucket.capacity);
            self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
            // A partial refund may bring the front's refill deadline forward.
            self.bucket.wake_front_locked(&inner, &mut wakes);
        } else if let Some(pos) = waiter_position(inner.waiters.places(), self.id) {
            inner.waiters.leave_at(pos);
            // The next waiter may fit immediately or, with refill, need its own timer.
            self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
            self.bucket.wake_front_locked(&inner, &mut wakes);
        }
        drop(inner);
        wakes.notify();
    }
}

impl TokenBucket {
    /// Starts full. See [`TokenBucket`] for the two refill modes.
    pub fn new(capacity: usize, refill_rate: usize) -> Self {
        let capacity = capacity as f64;
        let refill_rate = refill_rate as f64;

        Self {
            inner: Arc::new(Mutex::new(TokenBucketInner {
                tokens: capacity,
                inflight: 0.0,
                last_refill: Instant::now(),
                waiters: Fifo::with_capacity(0),
                granted: HashSet::new(),
            })),
            capacity,
            refill_rate,
        }
    }

    fn refill_locked(&self, inner: &mut TokenBucketInner) {
        if self.refill_rate <= 0.0 {
            return;
        }
        let now = Instant::now();
        let elapsed = now.duration_since(inner.last_refill).as_secs_f64();
        inner.tokens = (inner.tokens + elapsed * self.refill_rate).min(self.capacity);
        inner.last_refill = now;
    }

    /// With refill, budget alone cannot enforce the concurrency bound.
    fn admits_locked(&self, inner: &TokenBucketInner, tokens: f64) -> bool {
        inner.tokens >= tokens && inner.inflight + tokens <= self.capacity
    }

    fn grant_waiters_locked(&self, inner: &mut TokenBucketInner, wakes: &mut Wakes) {
        let mut granted_any = false;
        loop {
            match inner.waiters.front() {
                Some((_, front)) if self.admits_locked(inner, front.tokens) => {}
                _ => break,
            }
            let Some((id, waiter)) = inner.waiters.pop() else {
                break;
            };
            inner.tokens -= waiter.tokens;
            inner.inflight += waiter.tokens;
            inner.granted.insert(id);
            wakes.push(waiter.notify);
            granted_any = true;
        }
        if granted_any {
            self.wake_front_locked(inner, wakes);
        }
    }

    /// With refill, the front may need to arm or reset its timer even without a grant.
    fn wake_front_locked(&self, inner: &TokenBucketInner, wakes: &mut Wakes) {
        if self.refill_rate > 0.0 {
            if let Some((_, front)) = inner.waiters.front() {
                wakes.push(Arc::clone(&front.notify));
            }
        }
    }

    /// Fails immediately if waiters remain ahead, the budget is short or too few slots are free.
    #[expect(
        clippy::result_unit_err,
        reason = "Try-acquire pattern: callers only need success/failure, a custom error type adds no information"
    )]
    pub fn try_acquire(&self, tokens: f64) -> Result<(), ()> {
        self.try_acquire_sync(tokens)
    }

    fn try_acquire_sync(&self, tokens: f64) -> Result<(), ()> {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        // Log admissions and returns unlocked so formatting and subscribers cannot delay
        // other admissions under the lock.
        let mut wakes = Wakes::default();
        let (available, remaining) = {
            let mut inner = self.inner.lock();

            self.refill_locked(&mut inner);
            self.grant_waiters_locked(&mut inner, &mut wakes);

            let available = inner.tokens;
            let remaining = if inner.waiters.is_empty() && self.admits_locked(&inner, tokens) {
                inner.tokens -= tokens;
                inner.inflight += tokens;
                Some(inner.tokens)
            } else {
                None
            };
            (available, remaining)
        };
        wakes.notify();

        trace!(
            "Token bucket: {} tokens available, requesting {}",
            available,
            tokens
        );

        if let Some(remaining) = remaining {
            debug!(
                "Token bucket: acquired {} tokens, {} remaining",
                tokens, remaining
            );
            Ok(())
        } else {
            Err(())
        }
    }

    /// Spend rate budget without a slot when the caller limits concurrency elsewhere.
    /// Never return these tokens. Only refill replaces them. Fails if the budget is short
    /// or FIFO waiters remain ahead.
    #[expect(
        clippy::result_unit_err,
        reason = "Try-acquire pattern: callers only need success/failure, a custom error type adds no information"
    )]
    pub fn try_take(&self, tokens: f64) -> Result<(), ()> {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        let mut wakes = Wakes::default();
        let mut inner = self.inner.lock();
        self.refill_locked(&mut inner);
        self.grant_waiters_locked(&mut inner, &mut wakes);
        let taken = inner.waiters.is_empty() && inner.tokens >= tokens;
        if taken {
            inner.tokens -= tokens;
        }
        drop(inner);
        wakes.notify();
        if taken {
            Ok(())
        } else {
            Err(())
        }
    }

    /// Wait indefinitely for a FIFO grant. Use [`Self::acquire_timeout`] to bound the wait.
    /// Cancellation or timeout removes the waiter and refunds any uncollected grant.
    pub async fn acquire(&self, tokens: f64) -> Result<(), Elapsed> {
        let (id, notify) = {
            let mut inner = self.inner.lock();
            self.refill_locked(&mut inner);
            if inner.waiters.is_empty() && self.admits_locked(&inner, tokens) {
                inner.tokens -= tokens;
                inner.inflight += tokens;
                return Ok(());
            }
            let notify = Arc::new(Notify::new());
            let id = inner.waiters.push(Waiter {
                tokens,
                notify: Arc::clone(&notify),
            });
            (id, notify)
        };

        debug!("Token bucket: waiting in FIFO queue for {} tokens", tokens);

        let mut guard = FifoWaiterGuard {
            bucket: self,
            id,
            tokens,
            armed: true,
        };
        loop {
            let mut wakes = Wakes::default();
            let refill_wait = {
                let mut inner = self.inner.lock();
                if self.refill_rate > 0.0 {
                    self.refill_locked(&mut inner);
                    self.grant_waiters_locked(&mut inner, &mut wakes);
                }
                if inner.granted.remove(&id) {
                    drop(inner);
                    wakes.notify();
                    guard.armed = false;
                    return Ok(());
                }
                // With refill, only the front sets a timer for its deficit. Its wake can
                // grant tokens to others. If concurrency blocks it, freeing a slot wakes
                // it to check again. Others wait for a grant or promotion to the front.
                match inner.waiters.front() {
                    Some((front_id, front))
                        if self.refill_rate > 0.0
                            && front_id == id
                            && inner.inflight + front.tokens <= self.capacity =>
                    {
                        let deficit = (front.tokens - inner.tokens).max(0.0);
                        Some(Duration::from_secs_f64(deficit / self.refill_rate))
                    }
                    _ => None,
                }
            };
            wakes.notify();
            match refill_wait {
                // Rounding may leave a deficit that needs another timer.
                Some(wait) => {
                    let _ = tokio::time::timeout(wait, notify.notified()).await;
                }
                None => notify.notified().await,
            }
        }
    }

    pub async fn acquire_timeout(&self, tokens: f64, timeout: Duration) -> Result<(), Elapsed> {
        tokio::time::timeout(timeout, self.acquire(tokens)).await?
    }

    /// Release completed permits as described on [`TokenBucket`]. The synchronous
    /// `parking_lot` lock allows calls from `Drop`.
    pub fn return_tokens_sync(&self, tokens: f64) {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        let mut wakes = Wakes::default();
        let available = {
            let mut inner = self.inner.lock();
            inner.inflight = (inner.inflight - tokens).max(0.0);
            if self.refill_rate == 0.0 {
                inner.tokens = (inner.tokens + tokens).min(self.capacity);
            }
            self.grant_waiters_locked(&mut inner, &mut wakes);
            // Freeing a slot may let the front arm its refill timer.
            self.wake_front_locked(&inner, &mut wakes);
            inner.tokens
        };
        wakes.notify();
        debug!(
            "Token bucket: returned {} tokens, {} available",
            tokens, available
        );
    }

    pub fn return_tokens(&self, tokens: f64) {
        self.return_tokens_sync(tokens);
    }

    /// Get current available tokens (for monitoring).
    pub fn available_tokens(&self) -> f64 {
        let mut inner = self.inner.lock();
        self.refill_locked(&mut inner);
        inner.tokens
    }

    #[cfg(test)]
    pub(crate) fn waiter_count(&self) -> usize {
        self.inner.lock().waiters.waiting()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/token_bucket/tests.rs"]
mod tests;
