//! Kubernetes `coordination.k8s.io/v1` `Lease`-based leader election.
//!
//! Every SMG replica watches, compiles, and serves Gateway API routes, while
//! only the elected leader writes `.status` updates. [`LeaseElector`] acquires
//! and renews a namespaced `Lease` via optimistic concurrency (`create` /
//! `replace` with `resourceVersion`) and publishes its leadership bit through
//! [`LeaseLeadership`], which implements [`Leadership`].
//!
//! Safety invariants:
//! - [`LeaseLeadership`] is time-bounded: it holds a local monotonic deadline
//!   and reports leadership only while `now < deadline`, so it starts `false`
//!   (fail-closed) and lapses on its own even if the election task is
//!   starved, dropped, aborted, or panics. The task also clears it eagerly on
//!   any conflict (`409`), API error, timeout, missed renewal deadline, or
//!   shutdown, and a drop guard clears it when [`LeaseElector::run`] exits.
//! - The local deadline is anchored to the monotonic instant *before* each
//!   `create`/`replace` request starts (`attempt_started + lease_duration`),
//!   so network latency can never extend local leadership past the moment a
//!   contender may take over.
//! - Takeover never compares wall clocks across replicas. A contender times a
//!   foreign lease from the local monotonic instant it first observed the
//!   record unchanged (see [`LeaseObserver`]), like client-go, so clock skew
//!   between nodes cannot cause early takeover or delay failover.
//! - On graceful shutdown, leadership is cleared first and the held `Lease` is
//!   released best-effort (clearing `holderIdentity` and setting
//!   `leaseDurationSeconds = 1`, the smallest value the API server accepts) so
//!   standby replicas fail over promptly.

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
/// Default renewal cadence while leading.
pub const DEFAULT_RENEW_INTERVAL: Duration = Duration::from_secs(5);
/// Default retry delay while waiting to acquire leadership.
pub const DEFAULT_RETRY_PERIOD: Duration = Duration::from_secs(2);
/// Upper bound on best-effort lease release during graceful shutdown.
const RELEASE_TIMEOUT: Duration = Duration::from_secs(2);

/// Configuration for [`LeaseElector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeaseElectorConfig {
    /// Namespace holding the `Lease` object.
    pub namespace: String,
    /// Name of the `Lease` object.
    pub lease_name: String,
    /// Unique identifier for this replica (typically pod name + UID).
    pub holder_identity: String,
    /// Duration other replicas wait before considering a non-renewed lease
    /// expired (whole seconds, `>= 1s`).
    pub lease_duration: Duration,
    /// Interval between renewal writes while leading (`0 < renew_interval < lease_duration`).
    pub renew_interval: Duration,
    /// Interval between acquisition attempts while standby (`> 0`).
    pub retry_period: Duration,
}

impl LeaseElectorConfig {
    /// Create a configuration with standard Kubernetes defaults (`15s` lease,
    /// `5s` renew, `2s` retry).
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

    /// Validate configuration invariants fail-closed.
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
        // Kubernetes Lease.spec.leaseDurationSeconds has whole-second precision;
        // enforce renew_interval < advertised whole-second duration.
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

/// Validation failure for [`LeaseElectorConfig`].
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

/// Shared state behind [`LeaseLeadership`].
#[derive(Debug)]
struct LeadershipState {
    /// Monotonic origin that `deadline_nanos` is measured from.
    origin: Instant,
    /// Leadership deadline as nanoseconds since `origin`; `0` means not
    /// leading.
    deadline_nanos: AtomicU64,
}

/// Cheaply cloneable leadership handle driven by [`LeaseElector`].
///
/// The handle stores a local monotonic deadline rather than a flag and
/// reports leadership only while `now < deadline`. It defaults to `false`
/// (fail-closed) and lapses on its own once the deadline passes, even when
/// the election task is starved, dropped, aborted, or panics.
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
    /// Create a handle initialized to `false` (not leading).
    pub fn new() -> Self {
        Self {
            state: Arc::new(LeadershipState {
                origin: Instant::now(),
                deadline_nanos: AtomicU64::new(0),
            }),
        }
    }

    /// Lead until the local monotonic `deadline`.
    fn set_deadline(&self, deadline: Instant) {
        let nanos = deadline
            .saturating_duration_since(self.state.origin)
            .as_nanos();
        let nanos = u64::try_from(nanos).unwrap_or(u64::MAX);
        self.state.deadline_nanos.store(nanos, Ordering::Release);
    }

    /// Stop leading immediately.
    fn clear(&self) {
        self.state.deadline_nanos.store(0, Ordering::Release);
    }

    /// Whether this handle reports leadership at the monotonic instant `now`.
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

/// Clears a [`LeaseLeadership`] handle when dropped, so cancelling or
/// panicking out of [`LeaseElector::run`] never leaves leadership set.
struct ClearOnDrop(LeaseLeadership);

impl Drop for ClearOnDrop {
    fn drop(&mut self) {
        self.0.clear();
    }
}

/// Whether `lease` is currently held by `holder_identity`.
pub fn is_held_by(lease: &Lease, holder_identity: &str) -> bool {
    !holder_identity.is_empty()
        && lease
            .spec
            .as_ref()
            .and_then(|s| s.holder_identity.as_deref())
            == Some(holder_identity)
}

/// The parts of a `Lease` whose change proves the holder is still alive.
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

    /// Whether the record, first seen unchanged at `observed_at`, may be
    /// acquired at `now`.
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

/// Local monotonic view of a remote `Lease`, deciding when a foreign lease
/// may be taken over without comparing wall clocks across replicas.
///
/// Like client-go, the holder-written `renewTime` is never compared with the
/// local wall clock. The observer remembers the last record it saw (holder,
/// `renewTime`, `leaseDurationSeconds`, `leaseTransitions`, and
/// `resourceVersion`) together with the local monotonic instant it first saw
/// that record, and treats a held lease as expired only once the record has
/// stayed unchanged for longer than its `leaseDurationSeconds`.
///
/// A missing or empty `holderIdentity` (such as a gracefully released lease)
/// and a missing or non-positive `leaseDurationSeconds` are acquirable
/// immediately.
#[derive(Debug, Clone, Default)]
pub struct LeaseObserver {
    last: Option<(LeaseRecord, Instant)>,
}

impl LeaseObserver {
    /// Create an observer that has not seen any lease yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `lease` as observed at the monotonic instant `now` and report
    /// whether it is expired or unclaimed and therefore eligible for
    /// acquisition.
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

/// Local monotonic leadership deadline for a write that started at
/// `attempt_started` and finished at `finished`, or `None` when the write
/// finished on or after that deadline (or it overflows) and leadership must
/// be refused.
fn leadership_deadline(
    attempt_started: Instant,
    finished: Instant,
    lease_ttl: Duration,
) -> Option<Instant> {
    attempt_started
        .checked_add(lease_ttl)
        .filter(|deadline| finished < *deadline)
}

/// Time left before `deadline` at `now`, or `None` once it has passed and the
/// leader must step down.
fn time_left(deadline: Instant, now: Instant) -> Option<Duration> {
    let left = deadline.saturating_duration_since(now);
    (!left.is_zero()).then_some(left)
}

/// Coarse class of a Kubernetes API failure, used to pick a log level and to
/// rate-limit repeated warnings.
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

/// Rate limiter for acquisition warnings: warns only when the failure class
/// changes, so a standby retrying every `retry_period` does not flood logs.
#[derive(Debug, Default)]
struct WarnOnChange {
    last: Option<ApiFailure>,
}

impl WarnOnChange {
    /// Whether `failure` should be logged at `warn!` (otherwise `debug!`).
    /// Expected contention never warns.
    fn should_warn(&mut self, failure: ApiFailure) -> bool {
        if failure == ApiFailure::Contention {
            return false;
        }
        self.last.replace(failure) != Some(failure)
    }

    /// Forget the last failure after a clean round trip.
    fn reset(&mut self) {
        self.last = None;
    }
}

/// State carried across acquisition attempts while standby.
#[derive(Debug, Default)]
struct AcquireState {
    observer: LeaseObserver,
    warnings: WarnOnChange,
}

/// Build a `Lease` payload to acquire leadership — either creating a fresh
/// `Lease` (`existing = None`) or taking over an expired/released one
/// (`existing = Some(...)`), preserving `resourceVersion` for optimistic
/// concurrency and incrementing `leaseTransitions` on takeover.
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

/// Build a `Lease` payload renewing our existing leadership, extending
/// `renewTime` while preserving `acquireTime`, `leaseTransitions`, and
/// `resourceVersion`.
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

/// Build a graceful-shutdown release payload clearing `holderIdentity` and
/// setting `leaseDurationSeconds = 1` so standby replicas can take over
/// immediately. Kubernetes rejects `leaseDurationSeconds <= 0` (`422`), so
/// like client-go this writes the smallest valid value; the cleared holder
/// alone makes the lease acquirable. Returns `None` if `current` is not held
/// by `holder_identity`.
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

/// Kubernetes `Lease` leader election loop.
#[derive(Debug)]
pub struct LeaseElector {
    config: LeaseElectorConfig,
    leadership: LeaseLeadership,
}

impl LeaseElector {
    /// Validate `config` and construct an elector paired with its fail-closed
    /// [`LeaseLeadership`] handle.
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

    /// Run leader election until `shutdown` completes.
    ///
    /// Always clears [`LeaseLeadership`] when it stops, including when the
    /// future is dropped, aborted, or panics, and attempts a best-effort
    /// lease release when stepping down on `shutdown`. Independently, the
    /// handle lapses on its own at the local lease deadline if this future
    /// stops being polled.
    pub async fn run(self, client: Client, shutdown: impl Future<Output = ()>) {
        let _clear_on_exit = ClearOnDrop(self.leadership.clone());
        let api: Api<Lease> = Api::namespaced(client, &self.config.namespace);
        let lease_ttl = self.config.effective_lease_duration();
        // The held lease and the local monotonic deadline it is valid until.
        let mut held: Option<(Lease, Instant)> = None;
        let mut acquire = AcquireState::default();
        tokio::pin!(shutdown);

        loop {
            let Some((current, deadline)) = held.take() else {
                self.leadership.clear();
                // Bound the whole attempt: the shared client may have no read
                // timeout, and a hung connection must not delay failover.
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

    /// One acquisition attempt. Returns the acquired lease and the local
    /// monotonic deadline its leadership is valid until.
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
                    // Healthy foreign leader: the API round trip succeeded.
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

    /// Log an acquisition failure: expected contention and repeats of the
    /// previous failure at `debug!`, anything new at `warn!`.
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

    /// Release `current` if we still hold it. Returns whether a release was
    /// written.
    ///
    /// A renewal racing shutdown may already have bumped `resourceVersion`
    /// server-side, so on `409 Conflict` the lease is re-read and, if still
    /// held by us, released once more against the fresh object.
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

        // The error reports the whole-second duration actually compared.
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

        // A deadline at or before the handle's origin never reports leadership.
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

        // Dropping the pending future (as `select!` or `JoinHandle::abort`
        // would) runs the guard and clears leadership.
        drop(leading);
        assert!(!handle.is_leader());
    }

    #[test]
    fn observer_times_takeover_from_local_observation_not_holder_clock() {
        let start = Instant::now();

        // Holder's clock is an hour behind: its renewTime looks long expired
        // to a wall-clock comparison, but the record was only just observed.
        let behind = build_acquire_lease(None, &cfg(), ts(1_000));
        let mut observer = LeaseObserver::new();
        assert!(!observer.observe(&behind, start));
        assert!(!observer.observe(&behind, start + secs(15)));
        assert!(observer.observe(&behind, start + secs(16)));

        // Holder's clock is an hour ahead: its renewTime looks far in the
        // future, but failover still happens one lease duration after the
        // record stops changing.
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

        // A renewal (new renewTime + resourceVersion) restarts the clock.
        let mut renewed = build_renew_lease(&lease, &cfg(), ts(1_010));
        renewed.metadata.resource_version = Some("2".to_string());
        assert!(!observer.observe(&renewed, start + secs(10)));
        assert!(!observer.observe(&renewed, start + secs(25)));
        assert!(observer.observe(&renewed, start + secs(26)));

        // A write that only bumps resourceVersion also counts as a change.
        let mut touched = renewed.clone();
        touched.metadata.resource_version = Some("3".to_string());
        assert!(!observer.observe(&touched, start + secs(27)));

        // Reset forgets the observation entirely.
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

        // A held lease without renewTime is still timed by observation.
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

        // A write finishing before attempt_started + ttl leads until then.
        assert_eq!(
            leadership_deadline(start, start + secs(3), ttl),
            Some(start + ttl)
        );
        // A write finishing at or after that deadline is refused.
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

        // Takeover by pod-b increments lease_transitions and keeps resourceVersion.
        let cfg_b = LeaseElectorConfig::new("smg-system", "smg-gateway-api", "smg-pod-b");
        let lease_b = build_acquire_lease(Some(&lease_a), &cfg_b, ts(1_020));
        assert_eq!(lease_b.metadata.resource_version.as_deref(), Some("42"));
        let spec_b = lease_b.spec.as_ref().unwrap();
        assert_eq!(spec_b.holder_identity.as_deref(), Some("smg-pod-b"));
        assert_eq!(spec_b.lease_transitions, Some(1));
        assert_eq!(spec_b.acquire_time, Some(MicroTime(ts(1_020))));
        assert_eq!(spec_b.renew_time, Some(MicroTime(ts(1_020))));

        // Re-acquiring by the same holder keeps lease_transitions and acquire_time.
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

        // Another replica cannot build a release payload for pod-a's lease.
        assert!(build_release_lease(&held, "smg-pod-b", ts(1_005)).is_none());

        let released = build_release_lease(&held, "smg-pod-a", ts(1_005)).unwrap();
        assert_eq!(released.metadata.resource_version.as_deref(), Some("99"));
        let spec = released.spec.as_ref().unwrap();
        assert_eq!(spec.holder_identity, None);
        // Kubernetes rejects leaseDurationSeconds <= 0; release with 1 like client-go.
        assert_eq!(spec.lease_duration_seconds, Some(1));
        assert!(LeaseObserver::new().observe(&released, Instant::now()));

        // Standby replica taking over the released lease increments transitions.
        let cfg_b = LeaseElectorConfig::new("smg-system", "smg-gateway-api", "smg-pod-b");
        let taken = build_acquire_lease(Some(&released), &cfg_b, ts(1_006));
        assert_eq!(taken.spec.as_ref().unwrap().lease_transitions, Some(1));
        assert_eq!(
            taken.spec.as_ref().unwrap().holder_identity.as_deref(),
            Some("smg-pod-b")
        );
    }
}
