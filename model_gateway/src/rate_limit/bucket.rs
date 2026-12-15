//! Each scope refills token and request counters independently using the continuous refill
//! formula from `middleware::token_bucket::TokenBucket`. Excess completion tokens can cause debt.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use parking_lot::{Mutex, MutexGuard};

use super::policy::ScopeLimits;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopeDryRun {
    pub allowed: bool,
    /// Wait in seconds. Zero if allowed, `u64::MAX` if even a full bucket cannot admit the request.
    pub retry_after_secs: u64,
}

pub(crate) struct BucketState {
    available_tokens: f64,
    available_requests: f64,
    last_refill: Instant,
}

pub(crate) struct ScopeBucket {
    state: Mutex<BucketState>,
    limits: ScopeLimits,
    token_capacity: f64,
    token_refill_per_sec: f64,
    request_capacity: f64,
    request_refill_per_sec: f64,
    created_at: Instant,
    /// Nanoseconds since `created_at` at last touch. The sweep reads it without locking `state`.
    last_touched_ns: AtomicU64,
    /// The first replacement wins. See [`Self::settle_live`] for in-flight settlements.
    successor: OnceLock<Arc<ScopeBucket>>,
}

impl ScopeBucket {
    pub fn new(limits: ScopeLimits) -> Self {
        let token_capacity = f64::from(limits.tokens_per_minute);
        let request_capacity = f64::from(limits.requests_per_minute);
        Self {
            state: Mutex::new(BucketState {
                available_tokens: token_capacity,
                available_requests: request_capacity,
                last_refill: Instant::now(),
            }),
            limits,
            token_capacity,
            token_refill_per_sec: token_capacity / 60.0,
            request_capacity,
            request_refill_per_sec: request_capacity / 60.0,
            created_at: Instant::now(),
            last_touched_ns: AtomicU64::new(0),
            successor: OnceLock::new(),
        }
    }

    pub fn limits(&self) -> ScopeLimits {
        self.limits
    }

    fn succeeded_by(&self, successor: Arc<ScopeBucket>) {
        let _first_name_stands = self.successor.set(successor);
    }

    /// Apply the signed token delta to the live bucket. Read each successor under the same
    /// lock [`Self::with_limits`] holds when setting it, so a waiting settlement follows the
    /// replacement once spending has been copied. Refill first or a later refill can erase
    /// the adjustment at capacity.
    pub fn settle_live(self: &Arc<Self>, delta: f64) {
        let mut bucket = Arc::clone(self);
        loop {
            let mut state = bucket.lock_and_refill();
            let Some(next) = bucket.successor.get().map(Arc::clone) else {
                bucket.settle_tokens(&mut state, delta);
                return;
            };
            drop(state);
            bucket = next;
        }
    }

    /// The replacement starts untouched, with the old bucket's final refill time. Deduct the
    /// spending left after that refill from each new capacity. Higher limits add headroom at once.
    /// A lower limit preserves any settlement debt but creates none, so a debt-free counter
    /// can refill within one window.
    pub fn with_limits(self: &Arc<Self>, limits: ScopeLimits) -> Arc<Self> {
        let replacement = Arc::new(Self::new(limits));
        let state = self.lock_and_refill();
        let used_tokens = self.token_capacity - state.available_tokens;
        let used_requests = self.request_capacity - state.available_requests;
        let token_debt = state.available_tokens.min(0.0);
        let request_debt = state.available_requests.min(0.0);
        {
            let mut new_state = replacement.state.lock();
            new_state.available_tokens = (replacement.token_capacity - used_tokens).max(token_debt);
            new_state.available_requests =
                (replacement.request_capacity - used_requests).max(request_debt);
            new_state.last_refill = state.last_refill;
        }
        self.succeeded_by(Arc::clone(&replacement));
        drop(state);
        replacement
    }

    /// Touches the bucket but leaves refill to the caller.
    #[cfg(test)]
    pub fn lock(&self) -> MutexGuard<'_, BucketState> {
        self.touch_at(Instant::now());
        self.state.lock()
    }

    /// Read the clock once under lock for both touch and refill so a waiter cannot backdate either.
    /// Keep the guard through `dry_run` and `debit`, or through `settle_tokens`.
    pub fn lock_and_refill(&self) -> MutexGuard<'_, BucketState> {
        let mut state = self.state.lock();
        let now = Instant::now();
        self.touch_at(now);
        self.refill_at(&mut state, now);
        state
    }

    fn touch_at(&self, now: Instant) {
        let now_ns = u64::try_from(now.saturating_duration_since(self.created_at).as_nanos())
            .unwrap_or(u64::MAX);
        self.last_touched_ns.store(now_ns, Ordering::Relaxed);
    }

    pub fn last_touched_ns(&self) -> u64 {
        self.last_touched_ns.load(Ordering::Relaxed)
    }

    /// Time since last touch or creation, clamped to zero for a touch after `now`.
    pub fn idle_at(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.created_at)
            .saturating_sub(Duration::from_nanos(self.last_touched_ns()))
    }

    /// Refill without recording a touch. Both counters must reach capacity, so a bucket
    /// still paying off settlement debt cannot pass this check.
    pub fn is_full(&self) -> bool {
        let mut state = self.state.lock();
        self.refill(&mut state);
        state.available_tokens >= self.token_capacity
            && state.available_requests >= self.request_capacity
    }

    /// Refill under lock before `dry_run` or `debit` (see [`Self::lock_and_refill`]).
    pub fn refill(&self, state: &mut BucketState) {
        self.refill_at(state, Instant::now());
    }

    /// An earlier `now` earns no credit. Moving the stamp back would count that time twice.
    fn refill_at(&self, state: &mut BucketState, now: Instant) {
        let Some(elapsed) = now.checked_duration_since(state.last_refill) else {
            return;
        };
        let elapsed = elapsed.as_secs_f64();
        state.available_tokens =
            (state.available_tokens + elapsed * self.token_refill_per_sec).min(self.token_capacity);
        state.available_requests = (state.available_requests
            + elapsed * self.request_refill_per_sec)
            .min(self.request_capacity);
        state.last_refill = now;
    }

    pub fn dry_run(&self, state: &BucketState, tokens: f64, requests: f64) -> ScopeDryRun {
        let allowed = state.available_tokens >= tokens && state.available_requests >= requests;
        if allowed {
            return ScopeDryRun {
                allowed: true,
                retry_after_secs: 0,
            };
        }
        if tokens > self.token_capacity || requests > self.request_capacity {
            return ScopeDryRun {
                allowed: false,
                retry_after_secs: u64::MAX,
            };
        }
        let token_wait = Self::wait_secs(state.available_tokens, tokens, self.token_refill_per_sec);
        let request_wait = Self::wait_secs(
            state.available_requests,
            requests,
            self.request_refill_per_sec,
        );
        ScopeDryRun {
            allowed: false,
            retry_after_secs: token_wait.max(request_wait),
        }
    }

    fn wait_secs(available: f64, needed: f64, refill_per_sec: f64) -> u64 {
        if available >= needed {
            return 0;
        }
        if refill_per_sec <= 0.0 {
            return u64::MAX;
        }
        (((needed - available) / refill_per_sec).ceil() as u64).max(1)
    }

    /// `dry_run` must have allowed this debit under the same lock acquisition.
    #[expect(
        clippy::unused_self,
        reason = "API symmetry with refill/dry_run/settle_tokens, which do need self"
    )]
    pub fn debit(&self, state: &mut BucketState, tokens: f64, requests: f64) {
        state.available_tokens -= tokens;
        state.available_requests -= requests;
    }

    /// Signed delta to the token counter only — requests aren't trued up.
    /// Can push tokens negative (debt) but never above capacity.
    pub fn settle_tokens(&self, state: &mut BucketState, delta: f64) {
        state.available_tokens = (state.available_tokens - delta).min(self.token_capacity);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/bucket/tests.rs"]
mod tests;
