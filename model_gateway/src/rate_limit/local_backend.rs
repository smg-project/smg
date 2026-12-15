//! Across N independent SMG instances a tenant can use roughly N times its configured limit.
//! With IP-based tenant keys, each new client IP can add a bucket on its first request.
//! Without `sweep_idle_buckets`, these buckets can accumulate for the life of the process.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use dashmap::{mapref::entry::Entry, DashMap};
use tokio::time::MissedTickBehavior;
use tracing::{debug, warn};
use uuid::Uuid;

use super::{
    backend::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement},
    bucket::ScopeBucket,
    policy::{CompiledPolicySet, ScopeLimits},
};
use crate::tenant::TenantKey;

/// Allow at least one refill window (60 s). The longer TTL lets tenants returning
/// every few minutes reuse their buckets.
const IDLE_BUCKET_TTL: Duration = Duration::from_secs(5 * 60);

const IDLE_SWEEP_INTERVAL: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
enum ScopeKey {
    TenantGlobal(TenantKey),
    /// Share the compiled rule ID to avoid copying it per reservation.
    ModelRule(TenantKey, Arc<str>),
}

/// Holding the debited buckets prevents idle eviction until settlement, close or abandon.
struct ActiveReservation {
    global: Arc<ScopeBucket>,
    rule: Option<Arc<ScopeBucket>>,
    reserved_tokens: u32,
}

impl ActiveReservation {
    /// The buckets debited, in lock order.
    fn buckets(&self) -> impl Iterator<Item = &Arc<ScopeBucket>> {
        std::iter::once(&self.global).chain(self.rule.iter())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PolicyReplacement {
    /// Buckets whose scope kept its limits, kept with their fill.
    pub kept: usize,
    /// Buckets replaced at new limits, their spending carried.
    pub replaced: usize,
    /// Buckets of a scope the policy no longer names, dropped.
    pub dropped: usize,
}

pub struct LocalRateLimitBackend {
    policy: arc_swap::ArcSwap<CompiledPolicySet>,
    buckets: DashMap<ScopeKey, Arc<ScopeBucket>>,
    active: DashMap<Uuid, ActiveReservation>,
    /// One replacement at a time: two interleaved would leave a bucket at
    /// the limits of the policy that lost. The reserve path never takes it.
    replacement: parking_lot::Mutex<()>,
}

impl LocalRateLimitBackend {
    pub fn new(policy: CompiledPolicySet) -> Self {
        Self {
            policy: arc_swap::ArcSwap::from(Arc::new(policy)),
            buckets: DashMap::new(),
            active: DashMap::new(),
            replacement: parking_lot::Mutex::new(()),
        }
    }

    /// Sweep every `IDLE_SWEEP_INTERVAL` on the current Tokio runtime. Return `Err` outside one.
    pub fn start(policy: CompiledPolicySet) -> Result<Arc<Self>, String> {
        Self::start_with_sweep(policy, IDLE_SWEEP_INTERVAL, IDLE_BUCKET_TTL)
    }

    fn start_with_sweep(
        policy: CompiledPolicySet,
        interval: Duration,
        idle_ttl: Duration,
    ) -> Result<Arc<Self>, String> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            format!("tenant rate limiting needs a Tokio runtime for its idle-bucket sweep: {error}")
        })?;
        let backend = Arc::new(Self::new(policy));
        let weak = Arc::downgrade(&backend);
        // Between sweeps the task holds only a weak reference, so it exits on the next tick
        // after backend drop. Shutdown skips joining it, but a sweep on the blocking pool
        // can delay runtime drop until that sweep finishes.
        runtime.spawn(async move {
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
            tick.tick().await; // the first tick completes immediately
            loop {
                tick.tick().await;
                let Some(backend) = weak.upgrade() else {
                    break;
                };
                // Keep the synchronous scan of all buckets off request workers.
                let swept = tokio::task::spawn_blocking(move || {
                    let evicted = backend.sweep_idle_buckets(idle_ttl);
                    (evicted, backend.buckets.len())
                })
                .await;
                match swept {
                    Ok((0, _)) => {}
                    Ok((evicted, remaining)) => {
                        debug!(
                            evicted,
                            remaining, "tenant rate limiter dropped idle buckets"
                        );
                    }
                    Err(error) => warn!(%error, "tenant rate limiter's idle-bucket sweep failed"),
                }
            }
        });
        Ok(backend)
    }

    /// Subsequent reservations use `policy`. Removed tenants fall back to the default policy.
    /// Drop rule buckets whose IDs are absent from the effective policy. See [`PolicyReplacement`]
    /// for limit changes. In-flight settlements follow replacements via `ScopeBucket::settle_live`.
    /// A reserve that already cloned the old bucket may debit it after `ScopeBucket::with_limits`
    /// copies its spending. The replacement misses that debit. We accept this race to keep
    /// reserves off the replacement lock. `bucket_for` prevents stale insertions.
    pub fn replace_policy(&self, policy: CompiledPolicySet) -> PolicyReplacement {
        let _turn = self.replacement.lock();
        let policy = Arc::new(policy);
        self.policy.store(Arc::clone(&policy));
        let mut report = PolicyReplacement::default();
        let keys: Vec<ScopeKey> = self
            .buckets
            .iter()
            .map(|entry| entry.key().clone())
            .collect();
        for key in keys {
            let limits = match &key {
                ScopeKey::TenantGlobal(tenant) => Some(policy.policy_for(tenant).limits),
                ScopeKey::ModelRule(tenant, rule_id) => policy
                    .policy_for(tenant)
                    .rule_by_id(rule_id)
                    .map(|rule| rule.limits),
            };
            let Some(limits) = limits else {
                if self.buckets.remove(&key).is_some() {
                    report.dropped += 1;
                }
                continue;
            };
            // As with eviction, the shard write lock excludes lookups in this shard.
            if let Entry::Occupied(mut entry) = self.buckets.entry(key) {
                if entry.get().limits() == limits {
                    report.kept += 1;
                } else {
                    let replacement = entry.get().with_limits(limits);
                    entry.insert(replacement);
                    report.replaced += 1;
                }
            }
        }
        report
    }

    /// Pass `limits` from `read`. On a vacant entry, a policy mismatch under the shard write
    /// lock returns `None` without inserting. Reread the policy and retry in that case.
    /// Replacement publishes the policy before taking the shard read lock to collect keys.
    /// It visits keys present then, and later insertions must pass the new policy check.
    fn bucket_for(
        &self,
        key: ScopeKey,
        read: &Arc<CompiledPolicySet>,
        limits: ScopeLimits,
    ) -> Option<Arc<ScopeBucket>> {
        // Try a read lock first so hits can run alongside the sweep's scan.
        if let Some(bucket) = self.buckets.get(&key) {
            return Some(Arc::clone(&bucket));
        }
        match self.buckets.entry(key) {
            Entry::Occupied(entry) => Some(Arc::clone(entry.get())),
            Entry::Vacant(entry) => {
                let live = self.policy.load();
                if !Arc::ptr_eq(&live, read) {
                    return None;
                }
                Some(Arc::clone(
                    &entry.insert(Arc::new(ScopeBucket::new(limits))),
                ))
            }
        }
    }

    /// Evict and count full buckets held only by the map and untouched for at least `idle_ttl`.
    /// Recreating them full on the next request then forgives no usage.
    /// Scan under shard read locks with at most two atomic reads per bucket. Lookups can proceed
    /// and inserts wait for at most their own shard's scan. Take the shard write lock separately
    /// for each candidate to recheck ownership and idle time and test fullness.
    fn sweep_idle_buckets(&self, idle_ttl: Duration) -> usize {
        let candidates = self.idle_bucket_candidates(idle_ttl);
        self.evict_idle_candidates(&candidates, idle_ttl)
    }

    fn idle_bucket_candidates(&self, idle_ttl: Duration) -> Vec<ScopeKey> {
        let now = Instant::now();
        self.buckets
            .iter()
            .filter(|entry| {
                Arc::strong_count(entry.value()) == 1 && entry.value().idle_at(now) >= idle_ttl
            })
            .map(|entry| entry.key().clone())
            .collect()
    }

    fn evict_idle_candidates(&self, candidates: &[ScopeKey], idle_ttl: Duration) -> usize {
        candidates
            .iter()
            .filter(|key| {
                self.buckets
                    .remove_if(*key, |_, bucket| {
                        // The shard lock blocks new clones in `bucket_for` until `remove_if`
                        // finishes. At count one the bucket lock is free for `is_full`.
                        Arc::strong_count(bucket) == 1
                            && bucket.idle_at(Instant::now()) >= idle_ttl
                            && bucket.is_full()
                    })
                    .is_some()
            })
            .count()
    }
}

impl LocalRateLimitBackend {
    pub(crate) fn reserve_now(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        // Claim the charge ID before touching buckets. Even concurrent retries must reuse
        // an active reservation. Nothing awaits while we hold the entry lock.
        let active_entry = match self.active.entry(request.request_charge_id) {
            Entry::Occupied(_) => return ReserveOutcome::Admitted,
            Entry::Vacant(entry) => entry,
        };

        // Both scopes share one policy snapshot. Call `matching_rule` at most once per attempt.
        // Retry only if `bucket_for` detects a replacement during creation.
        let (global, rule) = loop {
            let policy = self.policy.load();
            let tenant_policy = policy.policy_for(&request.tenant_key);
            let global_key = ScopeKey::TenantGlobal(request.tenant_key.clone());
            let Some(global) = self.bucket_for(global_key, &policy, tenant_policy.limits) else {
                continue;
            };
            let Some(rule) = request
                .model_id
                .and_then(|model_id| tenant_policy.matching_rule(model_id))
            else {
                break (global, None);
            };
            let rule_key =
                ScopeKey::ModelRule(request.tenant_key.clone(), Arc::clone(&rule.rule_id));
            match self.bucket_for(rule_key, &policy, rule.limits) {
                Some(bucket) => break (global, Some(bucket)),
                None => continue,
            }
        };

        // Lock tenant-global before model-rule to avoid deadlock. Tenants share no buckets.
        let mut global_guard = global.lock_and_refill();
        let mut rule_guard = rule.as_ref().map(|bucket| bucket.lock_and_refill());

        let tokens_needed = f64::from(request.estimated_input_tokens);
        let mut denied_retry_after: Option<u64> = None;
        let locked = std::iter::once((&global, &global_guard)).chain(rule.iter().zip(&rule_guard));
        for (bucket, guard) in locked {
            let dry = bucket.dry_run(guard, tokens_needed, 1.0);
            if !dry.allowed {
                denied_retry_after =
                    Some(denied_retry_after.unwrap_or(0).max(dry.retry_after_secs));
            }
        }

        if let Some(retry_after_secs) = denied_retry_after {
            return ReserveOutcome::Denied { retry_after_secs };
        }

        global.debit(&mut global_guard, tokens_needed, 1.0);
        if let (Some(bucket), Some(guard)) = (&rule, rule_guard.as_mut()) {
            bucket.debit(guard, tokens_needed, 1.0);
        }
        drop(global_guard);
        drop(rule_guard);

        active_entry.insert(ActiveReservation {
            global,
            rule,
            reserved_tokens: request.estimated_input_tokens,
        });

        ReserveOutcome::Admitted
    }

    pub(crate) fn settle_success_now(&self, request_charge_id: Uuid, usage: UsageSettlement) {
        let Some((_, reservation)) = self.active.remove(&request_charge_id) else {
            return;
        };
        let actual_total =
            i64::from(usage.actual_input_tokens) + i64::from(usage.completion_tokens);
        let delta = (actual_total - i64::from(reservation.reserved_tokens)) as f64;
        for bucket in reservation.buckets() {
            bucket.settle_live(delta);
        }
    }

    pub(crate) fn close_reserved_only_now(&self, request_charge_id: Uuid) {
        self.active.remove(&request_charge_id);
    }

    pub(crate) fn abandon_now(&self, request_charge_id: Uuid) {
        self.active.remove(&request_charge_id);
    }
}

#[async_trait]
impl RateLimitBackend for LocalRateLimitBackend {
    async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        self.reserve_now(request)
    }

    async fn settle_success(&self, request_charge_id: Uuid, usage: UsageSettlement) {
        self.settle_success_now(request_charge_id, usage);
    }

    async fn close_reserved_only(&self, request_charge_id: Uuid) {
        self.close_reserved_only_now(request_charge_id);
    }

    async fn abandon(&self, request_charge_id: Uuid) {
        self.abandon_now(request_charge_id);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/local_backend/tests.rs"]
mod tests;
