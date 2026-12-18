//! Every replica watches, compiles and serves Gateway API routes. Only the leader writes
//! `.status`. [`LeaseElector`] uses a namespaced `coordination.k8s.io/v1` Lease and optimistic
//! concurrency (`create` or `replace` with `resourceVersion`).
//!
//! [`LeaseLeadership`] bounds local leadership even if [`LeaseElector::run`] stalls.
//! [`LeaseObserver`] times takeover independently of wall clock skew between replicas.

use std::{
    future::Future,
    mem::Discriminant,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use k8s_openapi::{
    api::coordination::v1::{Lease, LeaseSpec},
    apimachinery::pkg::apis::meta::v1::MicroTime,
    jiff::Timestamp,
};
use kube::{
    api::{Api, PostParams},
    Client,
};
use thiserror::Error;
use tokio::time::{self, Instant};
use tracing::{debug, info, warn};

use crate::snapshot::Leadership;

/// Default lease TTL (matches Kubernetes `client-go` leader election).
pub const DEFAULT_LEASE_DURATION: Duration = Duration::from_secs(15);
pub const DEFAULT_RENEW_INTERVAL: Duration = Duration::from_secs(5);
pub const DEFAULT_RETRY_PERIOD: Duration = Duration::from_secs(2);
/// Upper bound on best-effort lease release during graceful shutdown.
const RELEASE_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeaseElectorConfig {
    pub namespace: String,
    pub lease_name: String,
    /// Unique identifier for this replica (typically pod name + UID).
    pub holder_identity: String,
    /// Standbys use the whole seconds advertised in `leaseDurationSeconds` (`1..=i32::MAX`).
    pub lease_duration: Duration,
    /// Leaders must renew at a positive interval below the advertised whole-second duration.
    pub renew_interval: Duration,
    /// Interval between acquisition attempts while standby (`> 0`).
    pub retry_period: Duration,
}

impl LeaseElectorConfig {
    /// Defaults to a 15s lease, 5s renewal interval and 2s standby retry period.
    pub fn new(
        namespace: impl Into<String>,
        lease_name: impl Into<String>,
        holder_identity: impl Into<String>,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            lease_name: lease_name.into(),
            holder_identity: holder_identity.into(),
            lease_duration: DEFAULT_LEASE_DURATION,
            renew_interval: DEFAULT_RENEW_INTERVAL,
            retry_period: DEFAULT_RETRY_PERIOD,
        }
    }

    pub fn validate(&self) -> Result<(), LeaseConfigError> {
        if self.namespace.trim().is_empty() {
            return Err(LeaseConfigError::EmptyField("namespace"));
        }
        if self.lease_name.trim().is_empty() {
            return Err(LeaseConfigError::EmptyField("lease_name"));
        }
        if self.holder_identity.trim().is_empty() {
            return Err(LeaseConfigError::EmptyField("holder_identity"));
        }
        let secs = self.lease_duration.as_secs();
        if secs < 1 || i32::try_from(secs).is_err() {
            return Err(LeaseConfigError::InvalidLeaseDuration(self.lease_duration));
        }
        let advertised = Duration::from_secs(secs);
        if self.renew_interval.is_zero() || self.renew_interval >= advertised {
            return Err(LeaseConfigError::InvalidRenewInterval {
                renew_interval: self.renew_interval,
                lease_duration: advertised,
            });
        }
        if self.retry_period.is_zero() {
            return Err(LeaseConfigError::InvalidRetryPeriod);
        }
        Ok(())
    }

    fn lease_duration_seconds(&self) -> i32 {
        i32::try_from(self.lease_duration.as_secs()).unwrap_or(i32::MAX)
    }

    fn effective_lease_duration(&self) -> Duration {
        Duration::from_secs(self.lease_duration.as_secs())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LeaseConfigError {
    #[error("lease elector `{0}` must not be empty")]
    EmptyField(&'static str),
    #[error("lease_duration ({0:?}) must be between 1s and i32::MAX seconds")]
    InvalidLeaseDuration(Duration),
    #[error(
        "renew_interval ({renew_interval:?}) must be > 0 and < lease_duration ({lease_duration:?})"
    )]
    InvalidRenewInterval {
        renew_interval: Duration,
        lease_duration: Duration,
    },
    #[error("retry_period must be > 0")]
    InvalidRetryPeriod,
}

#[derive(Debug)]
struct LeadershipState {
    origin: Instant,
    /// Nanoseconds since the monotonic `origin`. Zero means no leadership.
    deadline_nanos: AtomicU64,
}

/// Clones share a local monotonic deadline. [`Leadership::is_leader`] starts false and can
/// return true only while `now < deadline`, even if the election task stops being polled.
#[derive(Clone, Debug)]
pub struct LeaseLeadership {
    state: Arc<LeadershipState>,
}

impl Default for LeaseLeadership {
    fn default() -> Self {
        Self::new()
    }
}

impl LeaseLeadership {
    pub fn new() -> Self {
        Self {
            state: Arc::new(LeadershipState {
                origin: Instant::now(),
                deadline_nanos: AtomicU64::new(0),
            }),
        }
    }

    fn set_deadline(&self, deadline: Instant) {
        let nanos = deadline
            .saturating_duration_since(self.state.origin)
            .as_nanos();
        let nanos = u64::try_from(nanos).unwrap_or(u64::MAX);
        self.state.deadline_nanos.store(nanos, Ordering::Release);
    }

    fn clear(&self) {
        self.state.deadline_nanos.store(0, Ordering::Release);
    }

    fn is_leader_at(&self, now: Instant) -> bool {
        let deadline = self.state.deadline_nanos.load(Ordering::Acquire);
        let elapsed = now.saturating_duration_since(self.state.origin).as_nanos();
        u128::from(deadline) > elapsed
    }
}

impl Leadership for LeaseLeadership {
    fn is_leader(&self) -> bool {
        self.is_leader_at(Instant::now())
    }
}

/// Clear leadership even if `LeaseElector::run` is cancelled or panics.
struct ClearOnDrop(LeaseLeadership);

impl Drop for ClearOnDrop {
    fn drop(&mut self) {
        self.0.clear();
    }
}

/// Checks for a matching nonempty holder identity without testing expiry.
pub fn is_held_by(lease: &Lease, holder_identity: &str) -> bool {
    !holder_identity.is_empty()
        && lease
            .spec
            .as_ref()
            .and_then(|s| s.holder_identity.as_deref())
            == Some(holder_identity)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LeaseRecord {
    holder_identity: Option<String>,
    renew_time: Option<Timestamp>,
    lease_duration_seconds: Option<i32>,
    lease_transitions: Option<i32>,
    resource_version: Option<String>,
}

impl LeaseRecord {
    fn of(lease: &Lease) -> Self {
        let spec = lease.spec.as_ref();
        Self {
            holder_identity: spec.and_then(|s| s.holder_identity.clone()),
            renew_time: spec.and_then(|s| s.renew_time.as_ref()).map(|t| t.0),
            lease_duration_seconds: spec.and_then(|s| s.lease_duration_seconds),
            lease_transitions: spec.and_then(|s| s.lease_transitions),
            resource_version: lease.metadata.resource_version.clone(),
        }
    }

    fn is_acquirable(&self, observed_at: Instant, now: Instant) -> bool {
        if self.holder_identity.as_deref().is_none_or(str::is_empty) {
            return true;
        }
        let Some(secs) = self.lease_duration_seconds.filter(|secs| *secs > 0) else {
            return true;
        };
        let ttl = Duration::from_secs(u64::from(secs.unsigned_abs()));
        now.saturating_duration_since(observed_at) > ttl
    }
}

/// Like client-go, time a foreign Lease from the first local monotonic observation of the
/// unchanged record. Never compare `renewTime` to the local wall clock. Changes to the holder,
/// renewal time, duration, transition count or `resourceVersion` restart the timer.
/// A missing or empty holder or a missing or nonpositive duration allows immediate acquisition.
/// Otherwise takeover requires the record to stay unchanged for longer than `leaseDurationSeconds`,
/// even without `renewTime`.
#[derive(Debug, Clone, Default)]
pub struct LeaseObserver {
    last: Option<(LeaseRecord, Instant)>,
}

impl LeaseObserver {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the Lease at monotonic `now` and report whether it can be acquired.
    pub fn observe(&mut self, lease: &Lease, now: Instant) -> bool {
        let record = LeaseRecord::of(lease);
        let observed_at = match &self.last {
            Some((previous, first_seen)) if *previous == record => *first_seen,
            _ => now,
        };
        let acquirable = record.is_acquirable(observed_at, now);
        self.last = Some((record, observed_at));
        acquirable
    }

    /// Forget the last observed record (for example when the lease is gone).
    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// Anchor expiry to the start of the attempt, before `create` or `replace`, so network delay
/// cannot extend leadership past possible takeover. Refuse leadership on overflow or if the
/// write finishes at or after expiry.
fn leadership_deadline(
    attempt_started: Instant,
    finished: Instant,
    lease_ttl: Duration,
) -> Option<Instant> {
    attempt_started
        .checked_add(lease_ttl)
        .filter(|deadline| finished < *deadline)
}

fn time_left(deadline: Instant, now: Instant) -> Option<Duration> {
    let left = deadline.saturating_duration_since(now);
    (!left.is_zero()).then_some(left)
}

/// Group acquisition failures to rate-limit warnings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiFailure {
    /// Lost an optimistic-concurrency race (`409 Conflict` / `AlreadyExists`).
    Contention,
    /// Any other API status (`403` RBAC, `404` namespace, `422` invalid, ...).
    Status(u16),
    /// Transport, TLS, auth, or decoding failure.
    Client(Discriminant<kube::Error>),
    /// The attempt did not finish within the lease duration.
    Timeout,
}

impl ApiFailure {
    fn of(err: &kube::Error) -> Self {
        match err {
            kube::Error::Api(status) if status.is_conflict() || status.is_already_exists() => {
                Self::Contention
            }
            kube::Error::Api(status) => Self::Status(status.code),
            other => Self::Client(std::mem::discriminant(other)),
        }
    }
}

/// Warn once per failure class until it changes or a clean round trip resets it.
/// Expected contention neither warns nor changes the remembered class.
#[derive(Debug, Default)]
struct WarnOnChange {
    last: Option<ApiFailure>,
}

impl WarnOnChange {
    fn should_warn(&mut self, failure: ApiFailure) -> bool {
        if failure == ApiFailure::Contention {
            return false;
        }
        self.last.replace(failure) != Some(failure)
    }

    fn reset(&mut self) {
        self.last = None;
    }
}

#[derive(Debug, Default)]
struct AcquireState {
    observer: LeaseObserver,
    warnings: WarnOnChange,
}

/// Pass `None` for creation. Preserve `resourceVersion` on replacement for optimistic concurrency.
/// Taking over an expired or released Lease increments `leaseTransitions` up to `i32::MAX`.
/// Reacquiring as the same holder keeps any `acquireTime` without incrementing the count.
pub fn build_acquire_lease(
    existing: Option<&Lease>,
    config: &LeaseElectorConfig,
    now: Timestamp,
) -> Lease {
    let duration_secs = config.lease_duration_seconds();
    let now_micro = MicroTime(now);
    let existing_spec = existing.and_then(|l| l.spec.as_ref());
    let prev_holder = existing_spec
        .and_then(|s| s.holder_identity.as_deref())
        .filter(|h| !h.is_empty());
    let prev_transitions = existing_spec
        .and_then(|s| s.lease_transitions)
        .unwrap_or(0)
        .max(0);

    let same_holder = prev_holder == Some(config.holder_identity.as_str());
    let lease_transitions = match existing {
        None => 0,
        Some(_) if same_holder => prev_transitions,
        Some(_) => prev_transitions.saturating_add(1),
    };
    let acquire_time = if same_holder {
        existing_spec
            .and_then(|s| s.acquire_time.clone())
            .unwrap_or_else(|| now_micro.clone())
    } else {
        now_micro.clone()
    };

    let mut metadata = existing.map(|l| l.metadata.clone()).unwrap_or_default();
    metadata.name = Some(config.lease_name.clone());
    metadata.namespace = Some(config.namespace.clone());

    Lease {
        metadata,
        spec: Some(LeaseSpec {
            acquire_time: Some(acquire_time),
            holder_identity: Some(config.holder_identity.clone()),
            lease_duration_seconds: Some(duration_secs),
            lease_transitions: Some(lease_transitions),
            renew_time: Some(now_micro),
            preferred_holder: existing_spec.and_then(|s| s.preferred_holder.clone()),
            strategy: existing_spec.and_then(|s| s.strategy.clone()),
        }),
    }
}

/// Build a renewal for our Lease. Keep `resourceVersion`, `leaseTransitions` and any `acquireTime`.
pub fn build_renew_lease(current: &Lease, config: &LeaseElectorConfig, now: Timestamp) -> Lease {
    let mut next = current.clone();
    next.metadata.name = Some(config.lease_name.clone());
    next.metadata.namespace = Some(config.namespace.clone());
    let now_micro = MicroTime(now);
    let spec = next.spec.get_or_insert_with(LeaseSpec::default);
    spec.holder_identity = Some(config.holder_identity.clone());
    spec.lease_duration_seconds = Some(config.lease_duration_seconds());
    if spec.acquire_time.is_none() {
        spec.acquire_time = Some(now_micro.clone());
    }
    spec.renew_time = Some(now_micro);
    next
}

/// Return `None` unless `holder_identity` holds `current`. Clearing the holder permits immediate
/// takeover. Like client-go, set `leaseDurationSeconds` to 1 because Kubernetes rejects
/// nonpositive values (HTTP 422).
pub fn build_release_lease(
    current: &Lease,
    holder_identity: &str,
    now: Timestamp,
) -> Option<Lease> {
    if !is_held_by(current, holder_identity) {
        return None;
    }
    let mut next = current.clone();
    let spec = next.spec.get_or_insert_with(LeaseSpec::default);
    spec.holder_identity = None;
    spec.lease_duration_seconds = Some(1);
    spec.renew_time = Some(MicroTime(now));
    Some(next)
}

#[derive(Debug)]
pub struct LeaseElector {
    config: LeaseElectorConfig,
    leadership: LeaseLeadership,
}

impl LeaseElector {
    pub fn new(config: LeaseElectorConfig) -> Result<(Self, LeaseLeadership), LeaseConfigError> {
        config.validate()?;
        let leadership = LeaseLeadership::new();
        Ok((
            Self {
                config,
                leadership: leadership.clone(),
            },
            leadership,
        ))
    }

    pub fn config(&self) -> &LeaseElectorConfig {
        &self.config
    }

    pub fn leadership(&self) -> LeaseLeadership {
        self.leadership.clone()
    }

    /// Run until `shutdown` completes. Clear leadership on conflicts (409), API errors, timeouts,
    /// missed renewal deadlines and exit, including drop, abort or panic. On graceful shutdown,
    /// clear leadership before trying to release the held Lease for prompt takeover.
    /// See [`LeaseLeadership`] for expiry if polling stops.
    pub async fn run(self, client: Client, shutdown: impl Future<Output = ()>) {
        let _clear_on_exit = ClearOnDrop(self.leadership.clone());
        let api: Api<Lease> = Api::namespaced(client, &self.config.namespace);
        let lease_ttl = self.config.effective_lease_duration();
        let mut held: Option<(Lease, Instant)> = None;
        let mut acquire = AcquireState::default();
        tokio::pin!(shutdown);

        loop {
            let Some((current, deadline)) = held.take() else {
                self.leadership.clear();
                // The shared client may lack a read timeout. Bound the whole attempt for failover.
                let acquired = tokio::select! {
                    biased;
                    () = &mut shutdown => return,
                    res = time::timeout(lease_ttl, self.try_acquire(&api, &mut acquire)) => res,
                };
                let acquired = match acquired {
                    Ok(acquired) => acquired,
                    Err(_) => {
                        if acquire.warnings.should_warn(ApiFailure::Timeout) {
                            warn!(
                                lease = %self.config.lease_name,
                                holder = %self.config.holder_identity,
                                "leadership lease acquisition timed out"
                            );
                        }
                        None
                    }
                };
                if let Some((lease, deadline)) = acquired {
                    info!(
                        namespace = %self.config.namespace,
                        lease = %self.config.lease_name,
                        holder = %self.config.holder_identity,
                        "acquired gateway-api leadership lease"
                    );
                    self.leadership.set_deadline(deadline);
                    held = Some((lease, deadline));
                    continue;
                }
                tokio::select! {
                    biased;
                    () = &mut shutdown => return,
                    () = time::sleep(self.config.retry_period) => {}
                }
                continue;
            };

            let Some(remaining) = time_left(deadline, Instant::now()) else {
                warn!(
                    lease = %self.config.lease_name,
                    holder = %self.config.holder_identity,
                    "lease renewal deadline elapsed; stepping down"
                );
                self.leadership.clear();
                continue;
            };

            let wait = self.config.renew_interval.min(remaining);
            tokio::select! {
                biased;
                () = &mut shutdown => {
                    self.leadership.clear();
                    self.release_best_effort(&api, &current).await;
                    return;
                }
                () = time::sleep(wait) => {}
            }

            let Some(remaining) = time_left(deadline, Instant::now()) else {
                warn!(
                    lease = %self.config.lease_name,
                    holder = %self.config.holder_identity,
                    "lease expired before renewal started; stepping down"
                );
                self.leadership.clear();
                continue;
            };

            let attempt_started = Instant::now();
            let payload = build_renew_lease(&current, &self.config, Timestamp::now());
            let pp = PostParams::default();
            let renew = api.replace(&self.config.lease_name, &pp, &payload);
            let outcome = tokio::select! {
                biased;
                () = &mut shutdown => {
                    self.leadership.clear();
                    self.release_best_effort(&api, &current).await;
                    return;
                }
                res = time::timeout(remaining, renew) => res,
            };
            match outcome {
                Ok(Ok(updated)) => {
                    match leadership_deadline(attempt_started, Instant::now(), lease_ttl) {
                        Some(next) => {
                            debug!(lease = %self.config.lease_name, "renewed leadership lease");
                            self.leadership.set_deadline(next);
                            held = Some((updated, next));
                        }
                        None => {
                            warn!(
                                lease = %self.config.lease_name,
                                "lease renewal finished after deadline; stepping down"
                            );
                            self.leadership.clear();
                        }
                    }
                }
                Ok(Err(err)) => {
                    warn!(
                        lease = %self.config.lease_name,
                        "failed to renew leadership lease; stepping down: {err}"
                    );
                    self.leadership.clear();
                }
                Err(_) => {
                    warn!(
                        lease = %self.config.lease_name,
                        "timed out renewing leadership lease; stepping down"
                    );
                    self.leadership.clear();
                }
            }
        }
    }

    /// On success the instant is the local monotonic leadership deadline.
    async fn try_acquire(
        &self,
        api: &Api<Lease>,
        state: &mut AcquireState,
    ) -> Option<(Lease, Instant)> {
        let attempt_started = Instant::now();
        let existing = match api.get_opt(&self.config.lease_name).await {
            Ok(existing) => existing,
            Err(err) => {
                self.report_acquire_error(&mut state.warnings, "reading lease", &err);
                return None;
            }
        };
        let observed_at = Instant::now();

        let now = Timestamp::now();
        let result = match existing {
            None => {
                state.observer.reset();
                let payload = build_acquire_lease(None, &self.config, now);
                api.create(&PostParams::default(), &payload).await
            }
            Some(ref current) => {
                let acquirable = state.observer.observe(current, observed_at);
                if !acquirable && !is_held_by(current, &self.config.holder_identity) {
                    state.warnings.reset();
                    return None;
                }
                let payload = build_acquire_lease(Some(current), &self.config, now);
                api.replace(&self.config.lease_name, &PostParams::default(), &payload)
                    .await
            }
        };

        let lease_ttl = self.config.effective_lease_duration();
        match result {
            Ok(updated) => match leadership_deadline(attempt_started, Instant::now(), lease_ttl) {
                Some(deadline) => {
                    state.warnings.reset();
                    Some((updated, deadline))
                }
                None => {
                    warn!(
                        lease = %self.config.lease_name,
                        "lease acquire completed past lease_duration; refusing leadership"
                    );
                    None
                }
            },
            Err(err) => {
                self.report_acquire_error(&mut state.warnings, "writing lease", &err);
                None
            }
        }
    }

    fn report_acquire_error(&self, warnings: &mut WarnOnChange, op: &str, err: &kube::Error) {
        if warnings.should_warn(ApiFailure::of(err)) {
            warn!(
                lease = %self.config.lease_name,
                holder = %self.config.holder_identity,
                "leadership lease acquisition failed {op}: {err}"
            );
        } else {
            debug!(
                lease = %self.config.lease_name,
                "leadership lease acquisition failed {op} (lost race or repeated failure): {err}"
            );
        }
    }

    async fn release_best_effort(&self, api: &Api<Lease>, current: &Lease) {
        match time::timeout(RELEASE_TIMEOUT, self.release(api, current)).await {
            Ok(Ok(true)) => info!(
                lease = %self.config.lease_name,
                holder = %self.config.holder_identity,
                "released gateway-api leadership lease"
            ),
            Ok(Ok(false)) => debug!(
                lease = %self.config.lease_name,
                "leadership lease no longer held; nothing to release"
            ),
            Ok(Err(err)) => warn!(
                lease = %self.config.lease_name,
                "best-effort lease release failed: {err}"
            ),
            Err(_) => warn!(
                lease = %self.config.lease_name,
                "best-effort lease release timed out"
            ),
        }
    }

    /// Report whether release was written. A renewal racing shutdown may have advanced
    /// `resourceVersion` on the server. On a 409 conflict, reread and retry once against
    /// the fresh Lease only if we still hold it.
    async fn release(&self, api: &Api<Lease>, current: &Lease) -> Result<bool, kube::Error> {
        let holder = self.config.holder_identity.as_str();
        let pp = PostParams::default();
        let Some(payload) = build_release_lease(current, holder, Timestamp::now()) else {
            return Ok(false);
        };
        match api.replace(&self.config.lease_name, &pp, &payload).await {
            Ok(_) => return Ok(true),
            Err(err) if ApiFailure::of(&err) == ApiFailure::Contention => {
                debug!(
                    lease = %self.config.lease_name,
                    "lease release conflicted; retrying against fresh lease: {err}"
                );
            }
            Err(err) => return Err(err),
        }
        let Some(fresh) = api.get_opt(&self.config.lease_name).await? else {
            return Ok(false);
        };
        let Some(payload) = build_release_lease(&fresh, holder, Timestamp::now()) else {
            return Ok(false);
        };
        api.replace(&self.config.lease_name, &pp, &payload)
            .await
            .map(|_| true)
    }
}

#[cfg(test)]
mod tests {
    use kube::core::Status;

    use super::*;

    fn ts(secs: i64) -> Timestamp {
        Timestamp::from_second(secs).unwrap()
    }

    fn cfg() -> LeaseElectorConfig {
        LeaseElectorConfig::new("smg-system", "smg-gateway-api", "smg-pod-a")
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    fn api_error(code: u16, reason: &str) -> kube::Error {
        kube::Error::Api(Status::failure("test", reason).with_code(code).boxed())
    }

    #[test]
    fn config_validation_fails_closed_on_invalid_fields() {
        assert!(cfg().validate().is_ok());
        assert_eq!(
            LeaseElectorConfig::new("", "l", "h").validate(),
            Err(LeaseConfigError::EmptyField("namespace"))
        );
        assert_eq!(
            LeaseElectorConfig::new("ns", "  ", "h").validate(),
            Err(LeaseConfigError::EmptyField("lease_name"))
        );
        assert_eq!(
            LeaseElectorConfig::new("ns", "l", "").validate(),
            Err(LeaseConfigError::EmptyField("holder_identity"))
        );

        let mut c = cfg();
        c.lease_duration = Duration::from_millis(500);
        assert!(matches!(
            c.validate(),
            Err(LeaseConfigError::InvalidLeaseDuration(_))
        ));

        let mut c = cfg();
        c.renew_interval = c.lease_duration;
        assert!(matches!(
            c.validate(),
            Err(LeaseConfigError::InvalidRenewInterval { .. })
        ));

        let mut c = cfg();
        c.renew_interval = Duration::ZERO;
        assert!(matches!(
            c.validate(),
            Err(LeaseConfigError::InvalidRenewInterval { .. })
        ));

        let mut c = cfg();
        c.lease_duration = Duration::from_millis(1500);
        c.renew_interval = Duration::from_millis(1200);
        assert_eq!(
            c.validate(),
            Err(LeaseConfigError::InvalidRenewInterval {
                renew_interval: Duration::from_millis(1200),
                lease_duration: secs(1),
            })
        );

        let mut c = cfg();
        c.retry_period = Duration::ZERO;
        assert_eq!(c.validate(), Err(LeaseConfigError::InvalidRetryPeriod));
    }

    #[test]
    fn leadership_handle_defaults_false_and_shares_state_across_clones() {
        let (elector, handle) = LeaseElector::new(cfg()).unwrap();
        let clone = elector.leadership();
        assert!(!handle.is_leader());
        assert!(!clone.is_leader());

        handle.set_deadline(Instant::now() + secs(60));
        assert!(handle.is_leader());
        assert!(clone.is_leader());

        clone.clear();
        assert!(!handle.is_leader());
    }

    #[test]
    fn leadership_handle_lapses_at_deadline_without_the_election_loop() {
        let handle = LeaseLeadership::new();
        let start = Instant::now();
        let deadline = start + secs(15);
        handle.set_deadline(deadline);
        assert!(handle.is_leader_at(start));
        assert!(handle.is_leader_at(deadline - Duration::from_millis(1)));
        assert!(!handle.is_leader_at(deadline));
        assert!(!handle.is_leader_at(deadline + secs(60)));

        handle.set_deadline(start - secs(1));
        assert!(!handle.is_leader_at(start));
    }

    #[test]
    fn drop_guard_clears_leadership() {
        let handle = LeaseLeadership::new();
        let guard = ClearOnDrop(handle.clone());
        handle.set_deadline(Instant::now() + secs(60));
        assert!(handle.is_leader());
        drop(guard);
        assert!(!handle.is_leader());
    }

    #[tokio::test]
    async fn cancelling_a_future_holding_the_drop_guard_clears_leadership() {
        let handle = LeaseLeadership::new();
        let guarded = handle.clone();
        let mut leading = Box::pin(async move {
            let _guard = ClearOnDrop(guarded.clone());
            guarded.set_deadline(Instant::now() + secs(60));
            std::future::pending::<()>().await;
        });
        assert!(futures::poll!(leading.as_mut()).is_pending());
        assert!(handle.is_leader());

        drop(leading);
        assert!(!handle.is_leader());
    }

    #[test]
    fn observer_times_takeover_from_local_observation_not_holder_clock() {
        let start = Instant::now();

        // Simulate a holder clock an hour behind, then an hour ahead.
        let behind = build_acquire_lease(None, &cfg(), ts(1_000));
        let mut observer = LeaseObserver::new();
        assert!(!observer.observe(&behind, start));
        assert!(!observer.observe(&behind, start + secs(15)));
        assert!(observer.observe(&behind, start + secs(16)));

        let ahead = build_acquire_lease(None, &cfg(), ts(1_000 + 7_200));
        let mut observer = LeaseObserver::new();
        assert!(!observer.observe(&ahead, start));
        assert!(observer.observe(&ahead, start + secs(16)));
    }

    #[test]
    fn observer_restarts_the_clock_whenever_the_record_changes() {
        let start = Instant::now();
        let mut lease = build_acquire_lease(None, &cfg(), ts(1_000));
        lease.metadata.resource_version = Some("1".to_string());
        let mut observer = LeaseObserver::new();
        assert!(!observer.observe(&lease, start));

        let mut renewed = build_renew_lease(&lease, &cfg(), ts(1_010));
        renewed.metadata.resource_version = Some("2".to_string());
        assert!(!observer.observe(&renewed, start + secs(10)));
        assert!(!observer.observe(&renewed, start + secs(25)));
        assert!(observer.observe(&renewed, start + secs(26)));

        let mut touched = renewed.clone();
        touched.metadata.resource_version = Some("3".to_string());
        assert!(!observer.observe(&touched, start + secs(27)));

        observer.reset();
        assert!(!observer.observe(&touched, start + secs(100)));
    }

    #[test]
    fn observer_treats_unclaimed_and_durationless_leases_as_acquirable() {
        let now = Instant::now();
        let mut observer = LeaseObserver::new();
        assert!(observer.observe(&Lease::default(), now));

        let held = build_acquire_lease(None, &cfg(), ts(1_000));
        let mut empty_holder = held.clone();
        empty_holder.spec.as_mut().unwrap().holder_identity = Some(String::new());
        assert!(observer.observe(&empty_holder, now));

        let mut negative = held.clone();
        negative.spec.as_mut().unwrap().lease_duration_seconds = Some(-5);
        assert!(observer.observe(&negative, now));

        let mut missing = held.clone();
        missing.spec.as_mut().unwrap().lease_duration_seconds = None;
        assert!(observer.observe(&missing, now));

        let mut no_renew = held;
        no_renew.spec.as_mut().unwrap().renew_time = None;
        let mut observer = LeaseObserver::new();
        assert!(!observer.observe(&no_renew, now));
        assert!(observer.observe(&no_renew, now + secs(16)));
    }

    #[test]
    fn step_decisions_refuse_late_writes_and_step_down_at_deadline() {
        let start = Instant::now();
        let ttl = secs(15);

        assert_eq!(
            leadership_deadline(start, start + secs(3), ttl),
            Some(start + ttl)
        );
        assert_eq!(leadership_deadline(start, start + ttl, ttl), None);
        assert_eq!(leadership_deadline(start, start + secs(20), ttl), None);

        let deadline = start + ttl;
        assert_eq!(time_left(deadline, start + secs(10)), Some(secs(5)));
        assert_eq!(time_left(deadline, deadline), None);
        assert_eq!(time_left(deadline, deadline + secs(1)), None);
    }

    #[test]
    fn acquisition_errors_warn_once_per_new_failure_and_never_on_contention() {
        assert_eq!(
            ApiFailure::of(&api_error(409, "Conflict")),
            ApiFailure::Contention
        );
        assert_eq!(
            ApiFailure::of(&api_error(409, "AlreadyExists")),
            ApiFailure::Contention
        );
        assert_eq!(
            ApiFailure::of(&api_error(403, "Forbidden")),
            ApiFailure::Status(403)
        );
        assert!(matches!(
            ApiFailure::of(&kube::Error::TlsRequired),
            ApiFailure::Client(_)
        ));

        let forbidden = ApiFailure::of(&api_error(403, "Forbidden"));
        let invalid = ApiFailure::of(&api_error(422, "Invalid"));
        let mut warnings = WarnOnChange::default();
        assert!(!warnings.should_warn(ApiFailure::Contention));
        assert!(warnings.should_warn(forbidden));
        assert!(!warnings.should_warn(forbidden));
        assert!(!warnings.should_warn(ApiFailure::Contention));
        assert!(!warnings.should_warn(forbidden));
        assert!(warnings.should_warn(invalid));
        assert!(warnings.should_warn(ApiFailure::Timeout));
        assert!(!warnings.should_warn(ApiFailure::Timeout));
        assert!(warnings.should_warn(forbidden));
        warnings.reset();
        assert!(warnings.should_warn(forbidden));
    }

    #[test]
    fn acquire_takeover_increments_transitions_and_preserves_resource_version() {
        let cfg_a = cfg();
        let mut lease_a = build_acquire_lease(None, &cfg_a, ts(1_000));
        lease_a.metadata.resource_version = Some("42".to_string());
        let spec_a = lease_a.spec.as_ref().unwrap();
        assert_eq!(spec_a.holder_identity.as_deref(), Some("smg-pod-a"));
        assert_eq!(spec_a.lease_duration_seconds, Some(15));
        assert_eq!(spec_a.lease_transitions, Some(0));
        assert_eq!(spec_a.acquire_time, Some(MicroTime(ts(1_000))));
        assert_eq!(spec_a.renew_time, Some(MicroTime(ts(1_000))));

        let cfg_b = LeaseElectorConfig::new("smg-system", "smg-gateway-api", "smg-pod-b");
        let lease_b = build_acquire_lease(Some(&lease_a), &cfg_b, ts(1_020));
        assert_eq!(lease_b.metadata.resource_version.as_deref(), Some("42"));
        let spec_b = lease_b.spec.as_ref().unwrap();
        assert_eq!(spec_b.holder_identity.as_deref(), Some("smg-pod-b"));
        assert_eq!(spec_b.lease_transitions, Some(1));
        assert_eq!(spec_b.acquire_time, Some(MicroTime(ts(1_020))));
        assert_eq!(spec_b.renew_time, Some(MicroTime(ts(1_020))));

        let reacquired_b = build_acquire_lease(Some(&lease_b), &cfg_b, ts(1_025));
        let spec_b2 = reacquired_b.spec.as_ref().unwrap();
        assert_eq!(spec_b2.lease_transitions, Some(1));
        assert_eq!(spec_b2.acquire_time, Some(MicroTime(ts(1_020))));
        assert_eq!(spec_b2.renew_time, Some(MicroTime(ts(1_025))));
    }

    #[test]
    fn renew_preserves_acquire_time_transitions_and_resource_version() {
        let mut initial = build_acquire_lease(None, &cfg(), ts(1_000));
        initial.metadata.resource_version = Some("7".to_string());
        initial.spec.as_mut().unwrap().lease_transitions = Some(3);

        let renewed = build_renew_lease(&initial, &cfg(), ts(1_005));
        assert_eq!(renewed.metadata.resource_version.as_deref(), Some("7"));
        let spec = renewed.spec.as_ref().unwrap();
        assert_eq!(spec.holder_identity.as_deref(), Some("smg-pod-a"));
        assert_eq!(spec.acquire_time, Some(MicroTime(ts(1_000))));
        assert_eq!(spec.renew_time, Some(MicroTime(ts(1_005))));
        assert_eq!(spec.lease_transitions, Some(3));
        assert_eq!(spec.lease_duration_seconds, Some(15));
    }

    #[test]
    fn release_clears_holder_and_makes_lease_immediately_acquirable() {
        let mut held = build_acquire_lease(None, &cfg(), ts(1_000));
        held.metadata.resource_version = Some("99".to_string());

        assert!(build_release_lease(&held, "smg-pod-b", ts(1_005)).is_none());

        let released = build_release_lease(&held, "smg-pod-a", ts(1_005)).unwrap();
        assert_eq!(released.metadata.resource_version.as_deref(), Some("99"));
        let spec = released.spec.as_ref().unwrap();
        assert_eq!(spec.holder_identity, None);
        assert_eq!(spec.lease_duration_seconds, Some(1));
        assert!(LeaseObserver::new().observe(&released, Instant::now()));

        let cfg_b = LeaseElectorConfig::new("smg-system", "smg-gateway-api", "smg-pod-b");
        let taken = build_acquire_lease(Some(&released), &cfg_b, ts(1_006));
        assert_eq!(taken.spec.as_ref().unwrap().lease_transitions, Some(1));
        assert_eq!(
            taken.spec.as_ref().unwrap().holder_identity.as_deref(),
            Some("smg-pod-b")
        );
    }
}
