#[cfg(not(test))]
use std::time::Instant;
use std::{collections::VecDeque, sync::Arc, time::Duration};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
#[cfg(test)]
use tokio::time::Instant;
use tokio::{sync::Notify, time::error::Elapsed};
use tracing::{debug, trace};

use super::fifo::Fifo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fail {
    Busy,
    Retired,
}

/// Each waiter has its own `Notify`: waking or polling thousands of waiters at once can starve
/// Tokio through contention on the bucket lock.
#[derive(Clone)]
pub struct TokenBucket {
    inner: Arc<Mutex<TokenBucketInner>>,
    refill_rate: f64, // tokens per second
}

struct TokenBucketInner {
    capacity: f64,
    tokens: f64,
    inflight: f64,
    carried: f64,
    epoch: u64,
    epoch_inflight: f64,
    retired: bool,
    carries: Vec<(u64, Arc<TokenBucket>, f64)>,
    /// Unit tests can advance Tokio's paused clock. Other builds use the system clock
    /// because Tokio's `test-util` check on each `now()` would skew admission benchmarks.
    last_refill: Instant,
    waiters: Fifo<Waiter>,
    /// Uncollected grants already count against both budget and concurrency.
    granted: FxHashMap<u64, u64>,
}

impl TokenBucketInner {
    fn used(&self) -> f64 {
        (self.inflight + self.carried).max(0.0)
    }
}

struct Waiter {
    tokens: f64,
    notify: Arc<Notify>,
}

/// Call `notify` after unlocking so the last wake neither prolongs the lock hold nor makes the
/// waiter contend for it; earlier distinct waiters wake under the lock. `notify_one` stores a
/// permit, so a wake between a waiter's check and its await is not lost.
#[derive(Default)]
struct Wakes(Option<Arc<Notify>>);

impl Wakes {
    fn push(&mut self, notify: Arc<Notify>) {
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
    static WAITER_ID_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn waiter_id(place: &(u64, Option<Waiter>)) -> u64 {
    #[cfg(test)]
    WAITER_ID_READS.set(WAITER_ID_READS.get() + 1);
    place.0
}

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
        let carry = {
            let mut inner = self.bucket.inner.lock();
            if let Some(ep) = inner.granted.remove(&self.id) {
                self.bucket
                    .return_locked(&mut inner, self.tokens, Some(ep), true, &mut wakes)
            } else {
                if let Some(pos) = waiter_position(inner.waiters.places(), self.id) {
                    inner.waiters.leave_at(pos);
                    self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
                    self.bucket.wake_front_locked(&inner, &mut wakes);
                }
                None
            }
        };
        wakes.notify();
        if let Some((dst, amt)) = carry {
            dst.adjust_carried(-amt);
        }
    }
}

impl TokenBucket {
    /// A full bucket of `capacity` tokens, refilled at `refill_rate` tokens per second (0: never).
    pub fn new(capacity: usize, refill_rate: usize) -> Self {
        let capacity = capacity as f64;
        let refill_rate = refill_rate as f64;

        Self {
            inner: Arc::new(Mutex::new(TokenBucketInner {
                capacity,
                tokens: capacity,
                inflight: 0.0,
                carried: 0.0,
                epoch: 0,
                epoch_inflight: 0.0,
                retired: false,
                carries: Vec::new(),
                last_refill: Instant::now(),
                waiters: Fifo::with_capacity(0),
                granted: FxHashMap::default(),
            })),
            refill_rate,
        }
    }

    fn refill_locked(&self, inner: &mut TokenBucketInner) {
        if self.refill_rate <= 0.0 {
            return;
        }
        let now = Instant::now();
        let elapsed = now.duration_since(inner.last_refill).as_secs_f64();
        inner.tokens = (inner.tokens + elapsed * self.refill_rate).min(inner.capacity);
        inner.last_refill = now;
    }

    /// With refill, budget alone cannot enforce the concurrency bound.
    fn admits_locked(inner: &TokenBucketInner, tokens: f64) -> bool {
        !inner.retired && inner.tokens >= tokens && inner.used() + tokens <= inner.capacity
    }

    fn grant_waiters_locked(&self, inner: &mut TokenBucketInner, wakes: &mut Wakes) {
        let mut granted_any = false;
        loop {
            match inner.waiters.front() {
                Some((_, front)) if Self::admits_locked(inner, front.tokens) => {}
                _ => break,
            }
            let Some((id, waiter)) = inner.waiters.pop() else {
                break;
            };
            inner.tokens -= waiter.tokens;
            inner.inflight += waiter.tokens;
            inner.epoch_inflight += waiter.tokens;
            inner.granted.insert(id, inner.epoch);
            wakes.push(waiter.notify);
            granted_any = true;
        }
        if granted_any {
            self.wake_front_locked(inner, wakes);
        }
    }

    /// Even without a grant, a freed slot or refund may let the front arm its refill timer.
    fn wake_front_locked(&self, inner: &TokenBucketInner, wakes: &mut Wakes) {
        if self.refill_rate > 0.0 {
            if let Some((_, front)) = inner.waiters.front() {
                wakes.push(Arc::clone(&front.notify));
            }
        }
    }

    /// Take `tokens` now, or fail at once if waiters remain ahead, the budget is short or too few
    /// slots are free.
    #[expect(
        clippy::result_unit_err,
        reason = "Try-acquire pattern: callers only need success/failure, a custom error type adds no information"
    )]
    pub fn try_acquire(&self, tokens: f64) -> Result<(), ()> {
        self.try_acquire_epoch(tokens).map(|_| ()).map_err(|_| ())
    }

    pub(super) fn try_acquire_epoch(&self, tokens: f64) -> Result<u64, Fail> {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        // Log admissions and returns unlocked so formatting and subscribers cannot delay
        // other admissions under the lock.
        let mut wakes = Wakes::default();
        let (available, outcome) = {
            let mut inner = self.inner.lock();
            if inner.retired {
                return Err(Fail::Retired);
            }

            self.refill_locked(&mut inner);
            self.grant_waiters_locked(&mut inner, &mut wakes);

            let available = inner.tokens;
            let outcome = if inner.waiters.is_empty() && Self::admits_locked(&inner, tokens) {
                inner.tokens -= tokens;
                inner.inflight += tokens;
                inner.epoch_inflight += tokens;
                Ok((inner.epoch, inner.tokens))
            } else {
                Err(Fail::Busy)
            };
            (available, outcome)
        };
        wakes.notify();

        trace!(
            "Token bucket: {} tokens available, requesting {}",
            available,
            tokens
        );

        outcome.map(|(epoch, remaining)| {
            debug!(
                "Token bucket: acquired {} tokens, {} remaining",
                tokens, remaining
            );
            epoch
        })
    }

    /// Never return these tokens; only refill replaces them.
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

    /// Wait indefinitely for a FIFO grant.
    pub async fn acquire(&self, tokens: f64) -> Result<(), Elapsed> {
        let _ = self.acquire_epoch(tokens).await;
        Ok(())
    }

    pub(super) async fn acquire_epoch(&self, tokens: f64) -> Option<u64> {
        let (id, notify) = {
            let mut inner = self.inner.lock();
            if inner.retired {
                return None;
            }
            self.refill_locked(&mut inner);
            if inner.waiters.is_empty() && Self::admits_locked(&inner, tokens) {
                inner.tokens -= tokens;
                inner.inflight += tokens;
                inner.epoch_inflight += tokens;
                return Some(inner.epoch);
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
                if self.refill_rate > 0.0 && !inner.retired {
                    self.refill_locked(&mut inner);
                    self.grant_waiters_locked(&mut inner, &mut wakes);
                }
                if let Some(epoch) = inner.granted.remove(&id) {
                    drop(inner);
                    wakes.notify();
                    guard.armed = false;
                    return Some(epoch);
                }
                if inner.retired {
                    drop(inner);
                    wakes.notify();
                    guard.armed = false;
                    return None;
                }
                // With refill, only the front sets a timer for its deficit; others wait for a grant
                // or promotion to the front.
                match inner.waiters.front() {
                    Some((front_id, front))
                        if self.refill_rate > 0.0
                            && front_id == id
                            && inner.used() + front.tokens <= inner.capacity =>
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

    pub(super) async fn acquire_epoch_timeout(
        &self,
        tokens: f64,
        timeout: Duration,
    ) -> Result<u64, Fail> {
        match tokio::time::timeout(timeout, self.acquire_epoch(tokens)).await {
            Ok(Some(epoch)) => Ok(epoch),
            Ok(None) => Err(Fail::Retired),
            Err(_) => Err(Fail::Busy),
        }
    }

    /// Move the standing-concurrency bound without losing in-flight tracking; widening wakes waiters.
    pub fn set_capacity(&self, new_capacity: usize) {
        let next = new_capacity as f64;
        let mut wakes = Wakes::default();
        {
            let mut inner = self.inner.lock();
            self.refill_locked(&mut inner);
            let prev = inner.capacity;
            if next == prev {
                return;
            }
            inner.capacity = next;
            inner.tokens = if self.refill_rate == 0.0 {
                (inner.tokens + (next - prev)).clamp(0.0, (next - inner.used()).max(0.0))
            } else {
                inner.tokens.min(next)
            };
            self.grant_waiters_locked(&mut inner, &mut wakes);
            self.wake_front_locked(&inner, &mut wakes);
        }
        wakes.notify();
    }

    pub(super) fn reactivate(&self, cap: usize) {
        self.inner.lock().retired = false;
        self.set_capacity(cap);
    }

    pub(super) fn capacity(&self) -> usize {
        self.inner.lock().capacity as usize
    }

    pub(super) fn retire_wakes(&self) -> Vec<Arc<Notify>> {
        let mut inner = self.inner.lock();
        inner.retired = true;
        std::iter::from_fn(|| inner.waiters.pop().map(|(_, w)| w.notify)).collect()
    }

    pub(super) fn advance_epoch(&self) {
        let mut inner = self.inner.lock();
        (inner.epoch, inner.epoch_inflight) = (inner.epoch.wrapping_add(1), 0.0);
    }

    pub(super) fn carry_epoch_to(&self, target: &Arc<TokenBucket>) {
        let n = {
            let mut inner = self.inner.lock();
            let (ep, n) = (inner.epoch, inner.epoch_inflight);
            (inner.epoch, inner.epoch_inflight) = (ep.wrapping_add(1), 0.0);
            if n > 0.0 {
                inner.carries.push((ep, Arc::clone(target), n));
            }
            n
        };
        if n > 0.0 {
            target.adjust_carried(n);
        }
    }

    fn adjust_carried(&self, delta: f64) {
        let mut wakes = Wakes::default();
        {
            let mut inner = self.inner.lock();
            inner.carried += delta;
            if self.refill_rate == 0.0 {
                inner.tokens = (inner.capacity - inner.used()).max(0.0);
            }
            if delta < 0.0 {
                self.grant_waiters_locked(&mut inner, &mut wakes);
                self.wake_front_locked(&inner, &mut wakes);
            }
        }
        wakes.notify();
    }

    fn return_locked(
        &self,
        inner: &mut TokenBucketInner,
        tokens: f64,
        epoch: Option<u64>,
        refund: bool,
        wakes: &mut Wakes,
    ) -> Option<(Arc<TokenBucket>, f64)> {
        inner.inflight = (inner.inflight - tokens).max(0.0);
        let mut carry = None;
        match epoch {
            Some(ep) if ep == inner.epoch => {
                inner.epoch_inflight = (inner.epoch_inflight - tokens).max(0.0);
            }
            Some(ep) => {
                if let Some(i) = inner.carries.iter().position(|(e, _, _)| *e == ep) {
                    let amt = tokens.min(inner.carries[i].2);
                    inner.carries[i].2 -= amt;
                    let dst = Arc::clone(&inner.carries[i].1);
                    if inner.carries[i].2 <= 0.0 {
                        inner.carries.swap_remove(i);
                    }
                    carry = Some((dst, amt));
                }
            }
            None if inner.carries.is_empty() => {
                inner.epoch_inflight = (inner.epoch_inflight - tokens).max(0.0);
            }
            None => {}
        }
        if self.refill_rate == 0.0 {
            inner.tokens = (inner.tokens + tokens).min((inner.capacity - inner.used()).max(0.0));
        } else if refund {
            inner.tokens = (inner.tokens + tokens).min(inner.capacity);
        }
        self.grant_waiters_locked(inner, wakes);
        self.wake_front_locked(inner, wakes);
        carry
    }

    /// The synchronous `parking_lot` lock allows calls from `Drop`.
    pub fn return_tokens_sync(&self, tokens: f64) {
        self.return_tokens_inner(tokens, None);
    }

    pub(super) fn return_tokens_epoch(&self, tokens: f64, epoch: u64) {
        self.return_tokens_inner(tokens, Some(epoch));
    }

    fn return_tokens_inner(&self, tokens: f64, epoch: Option<u64>) {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        let mut wakes = Wakes::default();
        let (available, carry) = {
            let mut inner = self.inner.lock();
            let carry = self.return_locked(&mut inner, tokens, epoch, false, &mut wakes);
            (inner.tokens, carry)
        };
        wakes.notify();
        if let Some((dst, amt)) = carry {
            dst.adjust_carried(-amt);
        }
        debug!(
            "Token bucket: returned {} tokens, {} available",
            tokens, available
        );
    }

    pub fn return_tokens(&self, tokens: f64) {
        self.return_tokens_sync(tokens);
    }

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
