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

/// Token bucket for admission control.
///
/// With `refill_rate == 0` it is a concurrency semaphore: a request takes a
/// token at admission and `return_tokens` hands it back on completion, so at
/// most `capacity` requests are in flight.
///
/// With `refill_rate > 0` it is a request-rate limiter with the same
/// concurrency bound: admission spends a token that only the refill replaces
/// (`refill_rate` per second, bursting up to `capacity`), while
/// `return_tokens` frees the concurrency slot alone. A completed request can
/// therefore not raise the admission rate, and the refill can not push the
/// outstanding count above `capacity`. `try_take` spends rate budget without
/// a slot, for callers that bound concurrency elsewhere.
///
/// This implementation provides:
/// - Smooth rate limiting with configurable refill rate
/// - Burst capacity handling
/// - FIFO waiter handoff: returned (and refilled) tokens are granted directly
///   to the oldest waiter, so waiters are served in arrival order, wakeups
///   cannot be lost, and new arrivals cannot barge past the queue
/// - Sync token return for Drop handlers (via `return_tokens_sync`)
///
/// Every waiter parks on its own `Notify` and is woken exactly when granted.
/// The last wake of a pass under the bucket lock is sent once the lock is
/// released, so that waiter does not meet the lock still held (see `Wakes`).
/// With `refill_rate>0` only the front waiter additionally arms a timer for
/// the instant the refill covers its request; it cascades grants to the rest.
/// There is deliberately no wake-all or periodic polling: with thousands of
/// queued waiters those turn every token return into a thundering herd on the
/// bucket mutex, starving the tokio runtime (observed as multi-second stalls
/// of unrelated endpoints like `GET /workers` under generation bursts).
///
/// Uses `parking_lot::Mutex` for sync-compatible locking (no async required).
#[derive(Clone)]
pub struct TokenBucket {
    inner: Arc<Mutex<TokenBucketInner>>,
    capacity: f64,
    refill_rate: f64, // tokens per second
}

struct TokenBucketInner {
    /// Admission budget: free slots without refill, rate budget with it.
    tokens: f64,
    /// Tokens taken and not yet returned (the outstanding permits).
    inflight: f64,
    /// When the budget was last refilled: the system clock in the gateway, and
    /// under test tokio's clock, the paused clock the tests advance, so the
    /// refill arithmetic is tested by advancing time, not by sleeping on it.
    /// tokio's `Instant` stays out of non-test builds: wherever tokio's
    /// `test-util` is on (the bench binary, the integration tests), its `now()`
    /// checks a flag on every call, which would skew the admission benches.
    last_refill: Instant,
    /// FIFO waiters, each under the id of its place.
    waiters: Fifo<Waiter>,
    /// Granted-but-uncollected waiter ids; their tokens are already
    /// deducted from the pool.
    granted: HashSet<u64>,
}

struct Waiter {
    tokens: f64,
    notify: Arc<Notify>,
}

/// The waiter a pass under the bucket lock must wake last, notified once the
/// lock is released, so a wake does not lengthen the hold and the woken
/// waiter does not meet the lock still held. `notify_one` keeps a permit: a
/// wake that lands after the waiter looked again is not lost. A waiter
/// pushed again is kept once, so it is woken once; a push of another waiter
/// wakes the earlier one under the lock, as before. Without refill the
/// admission queue asks one token a waiter, so a returned token grants one
/// waiter at most and its grantee is the wake sent unlocked. With refill a
/// grant that leaves waiters queued also wakes the new front to arm its
/// timer; that wake comes last, so the grantees are woken under the lock.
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

    /// Called unlocked.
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

/// The id of a place in the queue, as `waiter_position` reads it.
fn waiter_id(place: &(u64, Option<Waiter>)) -> u64 {
    #[cfg(test)]
    WAITER_ID_READS.set(WAITER_ID_READS.get() + 1);
    place.0
}

/// Places from the front that `waiter_position` walks: over so few entries
/// a walk is the cheaper search. A queue of the default size is walked
/// whole, as before, unless the empty places of waiters that left carry it
/// past this count.
const WALKED_PLACES: usize = 128;

/// The place of waiter `id` in the queue. A queue of up to `WALKED_PLACES`
/// places is walked from the front. A longer one is walked that far and
/// then halved, as it stands in id order (a waiter joins at the back with
/// the next id and a waiter that leaves keeps the order): a waiter that
/// leaves a long queue reads a bounded count of ids, not one for every
/// waiter ahead of it. Inlined into the drop of the waiter guard, where the
/// walk stood.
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

/// Removes a cancelled waiter; returns an uncollected grant to the pool.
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
            // Un-admission, not completion: the slot and the budget both
            // come back.
            inner.inflight = (inner.inflight - self.tokens).max(0.0);
            inner.tokens = (inner.tokens + self.tokens).min(self.bucket.capacity);
            self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
            // A partial return shrinks the front's deficit without granting
            // it; re-arm its refill timer at the new, earlier instant.
            self.bucket.wake_front_locked(&inner, &mut wakes);
        } else if let Some(pos) = waiter_position(inner.waiters.places(), self.id) {
            // The place is emptied where it stands: the waiters behind it
            // do not move up for it.
            inner.waiters.leave_at(pos);
            // The removal may have made the next waiter affordable, or (with
            // refill) promoted a new front that must arm its refill timer.
            self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
            self.bucket.wake_front_locked(&inner, &mut wakes);
        }
        drop(inner);
        wakes.notify();
    }
}

impl TokenBucket {
    /// Create a new token bucket
    ///
    /// # Arguments
    /// * `capacity` - Maximum number of tokens (burst capacity)
    /// * `refill_rate` - Tokens added per second (0 for pure concurrency limiting)
    pub fn new(capacity: usize, refill_rate: usize) -> Self {
        let capacity = capacity as f64;
        // Allow refill_rate=0 for pure concurrency limiting (semaphore behavior)
        // When refill_rate=0, tokens are only returned via return_tokens()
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
        // Without refill the budget moves with the returns alone: nothing to
        // add, and no clock to read for it.
        if self.refill_rate <= 0.0 {
            return;
        }
        let now = Instant::now();
        let elapsed = now.duration_since(inner.last_refill).as_secs_f64();
        inner.tokens = (inner.tokens + elapsed * self.refill_rate).min(self.capacity);
        inner.last_refill = now;
    }

    /// True when `tokens` more can be admitted: enough budget and room under
    /// the concurrency bound. Without refill the budget is the free slots, so
    /// the bound is implied; with refill it is what keeps the refill from
    /// minting permits above `capacity`.
    fn admits_locked(&self, inner: &TokenBucketInner, tokens: f64) -> bool {
        inner.tokens >= tokens && inner.inflight + tokens <= self.capacity
    }

    /// Hand tokens to FIFO waiters, oldest first. When grants promote a new
    /// front and the bucket refills over time, the new front is woken so it
    /// can arm its refill timer. The grantees join `wakes`.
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

    /// With refill enabled, wake the front waiter so it (re)arms the timer
    /// for the instant the refill covers its request. No-op without refill:
    /// grants only happen on token return, whose grantees join `wakes`.
    fn wake_front_locked(&self, inner: &TokenBucketInner, wakes: &mut Wakes) {
        if self.refill_rate > 0.0 {
            if let Some((_, front)) = inner.waiters.front() {
                wakes.push(Arc::clone(&front.notify));
            }
        }
    }

    /// Try to acquire tokens immediately.
    ///
    /// Returns `Ok(())` if tokens were acquired, `Err(())` if insufficient tokens
    /// or FIFO waiters are queued ahead.
    #[expect(
        clippy::result_unit_err,
        reason = "Try-acquire pattern: callers only need success/failure, a custom error type adds no information"
    )]
    pub fn try_acquire(&self, tokens: f64) -> Result<(), ()> {
        self.try_acquire_sync(tokens)
    }

    /// Sync version of try_acquire (for internal use).
    fn try_acquire_sync(&self, tokens: f64) -> Result<(), ()> {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        // The log lines are written with the lock released: formatting a
        // line and handing it to the subscriber must not lengthen the
        // stretch every other admission waits on.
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

    /// Spend `tokens` of rate budget without taking a concurrency slot, for
    /// a caller whose concurrency is bounded elsewhere (the priority
    /// scheduler's per-second check). Nothing is returned later: only the
    /// refill replaces what was spent. Fails when the budget is short or
    /// FIFO waiters are queued ahead.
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

    /// Acquire tokens, waiting in FIFO order (indefinitely) for tokens to be
    /// returned via `return_tokens()` or, with `refill_rate>0`, refilled over
    /// time. Use `acquire_timeout()` to set an appropriate timeout; a
    /// timed-out or cancelled waiter leaves the queue and returns any
    /// uncollected grant.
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
                // Only the front waiter sleeps until the refill covers its
                // request; everyone else waits for a direct grant, and so
                // does a front held back by the concurrency bound (the
                // return that frees a slot wakes it to arm the timer).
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
                // Wake at the computed deadline; if float rounding leaves a
                // hair of deficit, the next iteration re-arms for the residue.
                Some(wait) => {
                    let _ = tokio::time::timeout(wait, notify.notified()).await;
                }
                // notify_one on grant stores a permit, so a grant between the
                // check above and this await still wakes us.
                None => notify.notified().await,
            }
        }
    }

    /// Acquire tokens with custom timeout.
    pub async fn acquire_timeout(&self, tokens: f64, timeout: Duration) -> Result<(), Elapsed> {
        tokio::time::timeout(timeout, self.acquire(tokens)).await?
    }

    /// Return tokens to the bucket (sync version): the request completed and
    /// its concurrency slot is free again. Without refill the slot is the
    /// budget, so it is reusable at once; with refill the budget only comes
    /// back over time, so a completion cannot raise the admission rate.
    ///
    /// This is safe to call from sync contexts (e.g., Drop handlers).
    /// Uses `parking_lot::Mutex` which never blocks indefinitely.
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
            // A partial return shrinks the front's deficit without granting it;
            // re-arm its refill timer at the new, earlier instant.
            self.wake_front_locked(&inner, &mut wakes);
            inner.tokens
        };
        wakes.notify();
        // Written with the lock released, as at the admission.
        debug!(
            "Token bucket: returned {} tokens, {} available",
            tokens, available
        );
    }

    /// Return tokens to the bucket.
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
