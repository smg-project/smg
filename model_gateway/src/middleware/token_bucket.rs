#[cfg(not(test))]
use std::time::Instant;
use std::{
    collections::VecDeque,
    sync::{atomic, Arc},
    time::Duration,
};

use parking_lot::Mutex;
use rustc_hash::FxHashSet;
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
    bypassed: Arc<atomic::AtomicBool>,
}

struct TokenBucketInner {
    capacity: f64,
    tokens: f64,
    inflight: f64,
    carried: f64,
    retired: bool,
    retire_gen: u64,
    carried_out: Option<(Arc<TokenBucket>, f64)>,
    /// Unit tests can advance Tokio's paused clock. Other builds use the system clock
    /// because Tokio's `test-util` check on each `now()` would skew admission benchmarks.
    last_refill: Instant,
    waiters: Fifo<Waiter>,
    paid_waiters: Fifo<Waiter>,
    /// Uncollected grants already count against concurrency (and rate budget when `charge_rate`).
    granted: FxHashSet<(bool, u64)>,
}

impl TokenBucketInner {
    fn used(&self) -> f64 {
        (self.inflight + self.carried).max(0.0)
    }

    fn fifo_mut(&mut self, charge_rate: bool) -> &mut Fifo<Waiter> {
        if charge_rate {
            &mut self.waiters
        } else {
            &mut self.paid_waiters
        }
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
pub(super) struct Wakes(Option<Arc<Notify>>);

impl Wakes {
    fn push(&mut self, notify: Arc<Notify>) {
        if matches!(&self.0, Some(held) if Arc::ptr_eq(held, &notify)) {
            return;
        }
        if let Some(earlier) = self.0.replace(notify) {
            earlier.notify_one();
        }
    }

    pub(super) fn notify(self) {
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
    charge_rate: bool,
    armed: bool,
}

impl Drop for FifoWaiterGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut wakes = Wakes::default();
        {
            let mut inner = self.bucket.inner.lock();
            if inner.granted.remove(&(self.charge_rate, self.id)) {
                self.bucket
                    .return_locked(&mut inner, self.tokens, self.charge_rate, &mut wakes);
            } else {
                let fifo = inner.fifo_mut(self.charge_rate);
                if let Some(pos) = waiter_position(fifo.places(), self.id) {
                    fifo.leave_at(pos);
                    self.bucket.grant_waiters_locked(&mut inner, &mut wakes);
                    self.bucket.wake_front_locked(&inner, &mut wakes);
                }
            }
        }
        wakes.notify();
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
                retired: false,
                retire_gen: 0,
                carried_out: None,
                last_refill: Instant::now(),
                waiters: Fifo::with_capacity(0),
                paid_waiters: Fifo::with_capacity(0),
                granted: FxHashSet::default(),
            })),
            refill_rate,
            bypassed: Arc::new(atomic::AtomicBool::new(false)),
        }
    }

    pub(crate) fn is_bypassed(&self) -> bool {
        self.bypassed.load(atomic::Ordering::Acquire)
    }

    pub(crate) fn is_fully_bypassed(&self) -> bool {
        self.refill_rate == 0.0 && self.is_bypassed()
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
    fn admits_locked(&self, inner: &TokenBucketInner, tokens: f64, charge_rate: bool) -> bool {
        let bypassed = self.bypassed.load(atomic::Ordering::Relaxed);
        !inner.retired
            && (bypassed || inner.used() + tokens <= inner.capacity)
            && ((self.refill_rate > 0.0 && !charge_rate)
                || inner.tokens >= tokens
                || (bypassed && self.refill_rate == 0.0))
    }

    fn take_immediate_locked(
        &self,
        inner: &mut TokenBucketInner,
        tokens: f64,
        charge_rate: bool,
    ) -> bool {
        let ahead = !inner.paid_waiters.is_empty() || (charge_rate && !inner.waiters.is_empty());
        if ahead || !self.admits_locked(inner, tokens, charge_rate) {
            return false;
        }
        if self.refill_rate == 0.0 || charge_rate {
            inner.tokens = (inner.tokens - tokens).max(0.0);
        }
        inner.inflight += tokens;
        true
    }

    fn grant_waiters_locked(&self, inner: &mut TokenBucketInner, wakes: &mut Wakes) {
        let mut granted_any = false;
        for charge_rate in [false, true] {
            if charge_rate && !inner.paid_waiters.is_empty() {
                break;
            }
            while let Some((_, front)) = inner.fifo_mut(charge_rate).front() {
                let tokens = front.tokens;
                if !self.admits_locked(inner, tokens, charge_rate) {
                    break;
                }
                let Some((id, waiter)) = inner.fifo_mut(charge_rate).pop() else {
                    break;
                };
                if self.refill_rate == 0.0 || charge_rate {
                    inner.tokens = (inner.tokens - tokens).max(0.0);
                }
                inner.inflight += tokens;
                inner.granted.insert((charge_rate, id));
                wakes.push(waiter.notify);
                granted_any = true;
            }
        }
        if granted_any {
            self.wake_front_locked(inner, wakes);
        }
    }

    /// Even without a grant, a freed slot or refund may let the front arm its refill timer.
    fn wake_front_locked(&self, inner: &TokenBucketInner, wakes: &mut Wakes) {
        if self.refill_rate > 0.0 && inner.paid_waiters.is_empty() {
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
        self.try_acquire_with_rate(tokens, true).map_err(|_| ())
    }

    pub(super) fn try_acquire_with_rate(&self, tokens: f64, charge_rate: bool) -> Result<(), Fail> {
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
            let outcome = if self.take_immediate_locked(&mut inner, tokens, charge_rate) {
                Ok(inner.tokens)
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

        outcome.map(|remaining| {
            debug!(
                "Token bucket: acquired {} tokens, {} remaining",
                tokens, remaining
            );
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
        let _ = self.acquire_with_rate(tokens, true).await;
        Ok(())
    }

    pub(super) async fn acquire_with_rate(&self, tokens: f64, charge_rate: bool) -> bool {
        let (id, retire_gen, notify) = {
            let mut inner = self.inner.lock();
            if inner.retired {
                return false;
            }
            self.refill_locked(&mut inner);
            if self.take_immediate_locked(&mut inner, tokens, charge_rate) {
                return true;
            }
            let notify = Arc::new(Notify::new());
            let retire_gen = inner.retire_gen;
            let id = inner.fifo_mut(charge_rate).push(Waiter {
                tokens,
                notify: Arc::clone(&notify),
            });
            (id, retire_gen, notify)
        };

        debug!("Token bucket: waiting in FIFO queue for {} tokens", tokens);

        let mut guard = FifoWaiterGuard {
            bucket: self,
            id,
            tokens,
            charge_rate,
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
                if inner.granted.remove(&(charge_rate, id)) {
                    drop(inner);
                    wakes.notify();
                    guard.armed = false;
                    return true;
                }
                if inner.retired || inner.retire_gen != retire_gen {
                    drop(inner);
                    wakes.notify();
                    guard.armed = false;
                    return false;
                }
                // With refill, only the front sets a timer for its deficit; others wait for a grant
                // or promotion to the front.
                match inner.waiters.front() {
                    Some((front_id, front))
                        if charge_rate
                            && self.refill_rate > 0.0
                            && inner.paid_waiters.is_empty()
                            && front_id == id
                            && (self.is_bypassed()
                                || inner.used() + front.tokens <= inner.capacity) =>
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

    pub(super) async fn acquire_timeout_with_rate(
        &self,
        tokens: f64,
        timeout: Duration,
        charge_rate: bool,
    ) -> Result<(), Fail> {
        match tokio::time::timeout(timeout, self.acquire_with_rate(tokens, charge_rate)).await {
            Ok(true) => Ok(()),
            Ok(false) => Err(Fail::Retired),
            Err(_) => Err(Fail::Busy),
        }
    }

    /// Move the standing-concurrency bound without losing in-flight tracking; widening wakes waiters.
    pub fn set_capacity(&self, new_capacity: usize) {
        let _ = self.set_bound(new_capacity, None);
    }

    /// Move the bound and optionally toggle concurrency bypass. `Through` requests skip permits to
    /// avoid a hot-path atomic, so bypass streams drain outside `inflight` after re-enable.
    pub(crate) fn set_bound(&self, new_capacity: usize, unbounded: Option<bool>) -> bool {
        let next = new_capacity as f64;
        let mut wakes = Wakes::default();
        {
            let mut inner = self.inner.lock();
            self.refill_locked(&mut inner);
            let prev = inner.capacity;
            let was_bypassed = self.bypassed.load(atomic::Ordering::Relaxed);
            let now_bypassed = unbounded.unwrap_or(was_bypassed);
            if next == prev && now_bypassed == was_bypassed {
                return false;
            }
            self.bypassed.store(now_bypassed, atomic::Ordering::Release);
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
        true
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
        inner.retire_gen = inner.retire_gen.wrapping_add(1);
        std::iter::from_fn(|| {
            inner
                .paid_waiters
                .pop()
                .or_else(|| inner.waiters.pop())
                .map(|(_, w)| w.notify)
        })
        .collect()
    }

    pub(super) fn carry_inflight_to(&self, target: &Arc<TokenBucket>) {
        let mut wakes = Wakes::default();
        {
            let mut inner = self.inner.lock();
            if inner.carried_out.is_some() || inner.inflight <= 0.0 {
                return;
            }
            let n = inner.inflight;
            inner.carried_out = Some((Arc::clone(target), n));
            target.adjust_carried_into(n, &mut wakes);
        }
        wakes.notify();
    }

    pub(super) fn uncarry_inflight(&self) {
        let mut wakes = Wakes::default();
        {
            let mut inner = self.inner.lock();
            if let Some((dst, n)) = inner.carried_out.take() {
                if n > 0.0 {
                    dst.adjust_carried_into(-n, &mut wakes);
                }
            }
        }
        wakes.notify();
    }

    pub(super) fn adjust_carried(&self, delta: f64) {
        let mut wakes = Wakes::default();
        self.adjust_carried_into(delta, &mut wakes);
        wakes.notify();
    }

    pub(super) fn adjust_carried_into(&self, delta: f64, wakes: &mut Wakes) {
        let mut inner = self.inner.lock();
        inner.carried += delta;
        if self.refill_rate == 0.0 {
            inner.tokens = (inner.capacity - inner.used()).max(0.0);
        }
        if delta < 0.0 {
            self.grant_waiters_locked(&mut inner, wakes);
            self.wake_front_locked(&inner, wakes);
        }
    }

    fn return_locked(
        &self,
        inner: &mut TokenBucketInner,
        tokens: f64,
        refund: bool,
        wakes: &mut Wakes,
    ) {
        inner.inflight = (inner.inflight - tokens).max(0.0);
        if let Some((dst, rem)) = &mut inner.carried_out {
            let amt = tokens.min(*rem);
            *rem -= amt;
            if amt > 0.0 {
                dst.adjust_carried_into(-amt, wakes);
            }
            if *rem <= 0.0 {
                inner.carried_out = None;
            }
        }
        if self.refill_rate == 0.0 {
            inner.tokens = (inner.tokens + tokens).min((inner.capacity - inner.used()).max(0.0));
        } else if refund {
            inner.tokens = (inner.tokens + tokens).min(inner.capacity);
        }
        self.grant_waiters_locked(inner, wakes);
        self.wake_front_locked(inner, wakes);
    }

    /// The synchronous `parking_lot` lock allows calls from `Drop`.
    pub fn return_tokens_sync(&self, tokens: f64) {
        debug_assert!(
            tokens.is_finite() && tokens >= 0.0,
            "token amount must be non-negative and finite, got {tokens}"
        );
        let mut wakes = Wakes::default();
        let available = {
            let mut inner = self.inner.lock();
            self.return_locked(&mut inner, tokens, false, &mut wakes);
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

    pub fn available_tokens(&self) -> f64 {
        let mut inner = self.inner.lock();
        self.refill_locked(&mut inner);
        inner.tokens
    }

    #[cfg(test)]
    pub(crate) fn waiter_count(&self) -> usize {
        let inner = self.inner.lock();
        inner.waiters.waiting() + inner.paid_waiters.waiting()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/token_bucket/tests.rs"]
mod tests;
