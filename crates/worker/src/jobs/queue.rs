use std::{
    collections::{HashMap, VecDeque},
    hash::Hash,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, SystemTime},
};

use async_trait::async_trait;
use dashmap::{mapref::entry::Entry, DashMap, DashSet};
use tokio::{
    runtime::Handle,
    sync::{mpsc, oneshot, Semaphore},
};
use tracing::{debug, error, field, warn};

use self::slots::{Kept, Outcomes, Waiter, WaiterSlot};
use super::{WorkerJobAsker, WorkerRegistrationMode};
use crate::{
    registry::{Reservation, WorkerId},
    worker::JobStatus,
};

#[cfg(feature = "test-util")]
pub mod testing;
#[cfg(test)]
mod tests;

/// What the queue reads of a job.
pub trait QueueJob: Clone + Send + Sync + 'static {
    /// The type name that marks a registration in the status records.
    const REGISTRATION_TYPE: &'static str;

    /// The kind's name in a status record and a log line.
    fn job_type(&self) -> &'static str;
    /// The address or name the job is recorded under.
    fn key(&self) -> &str;
    /// The key as a log line may show it.
    fn shown_key(job_type: &str, key: &str) -> String;
    /// Whether the job is a removal, which the kept slot takes first.
    fn is_removal(&self) -> bool;
    /// Merges two kept removals that can run together into one job, else returns both in `Err`.
    fn merge_removals(held: Self, newer: Self) -> Result<Self, (Self, Self)>;
    /// The asker shown in logs and used to identify a kept removal.
    fn asker(&self) -> Option<&WorkerJobAsker> {
        None
    }
    /// Registration mode when the job is a registration, if distinguished by the job type.
    fn registration_mode(&self) -> Option<&WorkerRegistrationMode> {
        None
    }
}

#[async_trait]
pub trait JobHost: Send + Sync + 'static {
    /// The jobs this host runs.
    type Job: QueueJob;
    /// The host's name in errors when it has shut down.
    const NAME: &'static str;

    /// Runs the job to its end.
    async fn execute(self: &Arc<Self>, job: &Self::Job, run: &JobRun<'_>)
        -> Result<String, String>;
    /// Runs the job to its end, with generation-scoped cancel marks for its captured reservation.
    async fn execute_with_reservation(
        self: &Arc<Self>,
        job: &Self::Job,
        run: &JobRun<'_>,
        _reservation_run: &ReservationRun<'_>,
    ) -> Result<String, String> {
        self.execute(job, run).await
    }
    /// The id whose cancel mark the job owns, if any.
    fn mark_id(&self, _job: &Self::Job) -> Option<WorkerId> {
        None
    }
    /// The reservation (id and claim generation) the job owns, if any.
    fn mark_reservation(&self, _job: &Self::Job) -> Option<Reservation> {
        None
    }
    /// Called after a dispatcher slot is held, just before the job is sent.
    fn accepted(&self, _job: &Self::Job) {}
    /// Called on failure before the job's status turns terminal.
    fn failed(&self, _job: &Self::Job) {}
    /// Called on failure before the job's status turns terminal, with [`Self::mark_id`]'s id.
    fn failed_with_id(&self, job: &Self::Job, _own_id: Option<&WorkerId>) {
        self.failed(job);
    }
    /// Called on failure with [`Self::mark_reservation`]'s reservation; returns `false` when a
    /// newer claim superseded the same id so legacy id-only mark retirement leaves it untouched.
    fn failed_with_reservation(
        &self,
        job: &Self::Job,
        reservation: &Reservation,
        keep_failure: &mut dyn FnMut(FailureRecordMode),
    ) -> bool {
        keep_failure(FailureRecordMode::ReplaceOlderForUrl);
        self.failed_with_id(job, Some(reservation.id()));
        true
    }
    /// Called when a claimed submission is dropped, refused, or displaced before entering the
    /// queue, running `before_release` immediately before unbinding its unused reservation.
    /// Returns `true` when the host released `reservation`.
    fn release_unsubmitted(
        &self,
        _job: &Self::Job,
        _reservation: &Reservation,
        _before_release: &mut dyn FnMut(),
    ) -> bool {
        false
    }
}

/// Opaque token identifying one queue claim on a job key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClaimToken(u64);

/// Shared immutable snapshot of revision-independent removal pins (`worker_id -> None`) for
/// workers published by a registration attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemovalPinSnapshot(Option<Arc<HashMap<String, Option<u64>>>>);

impl RemovalPinSnapshot {
    /// Returns `true` when the snapshot contains no published worker IDs.
    pub fn is_empty(&self) -> bool {
        self.0.as_deref().is_none_or(HashMap::is_empty)
    }

    /// Returns the number of pinned worker IDs in the snapshot.
    pub fn len(&self) -> usize {
        self.0.as_deref().map_or(0, HashMap::len)
    }

    /// Returns `true` when `worker_id` is pinned in the snapshot.
    pub fn contains_id(&self, worker_id: &str) -> bool {
        self.0
            .as_ref()
            .is_some_and(|pins| pins.contains_key(worker_id))
    }

    /// Borrows the underlying pin map if non-empty.
    pub fn as_map(&self) -> Option<&HashMap<String, Option<u64>>> {
        self.0.as_deref()
    }

    /// Materializes an owned copy of the pin map for workflow execution or removal merging.
    pub fn to_map(&self) -> HashMap<String, Option<u64>> {
        self.0.as_deref().cloned().unwrap_or_default()
    }

    /// Returns `true` when both snapshots share the same underlying allocation (or are both empty).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        }
    }
}

/// How a failed job records its id-keyed failure status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureRecordMode {
    /// Writes `status_map[id]` and prunes older id-keyed failures recorded for the same URL.
    ReplaceOlderForUrl,
    /// Writes `status_map[id]` only, leaving every other id-keyed failure for the URL in place.
    KeepOtherIdsForUrl,
}

/// Claim- and generation-scoped cancel marks available to a running job.
pub struct ReservationRun<'a> {
    claim_token: ClaimToken,
    reservation: Option<&'a Reservation>,
    attempts: &'a AttemptState,
}

impl ReservationRun<'_> {
    pub fn claim_token(&self) -> ClaimToken {
        self.claim_token
    }

    pub fn record_published_workers(&self, ids: impl IntoIterator<Item = WorkerId>) {
        self.attempts
            .record_published_workers(self.claim_token, ids);
    }

    pub fn take_cancel_mark(&self) -> bool {
        let claim_marked = AttemptState::retire_mark(
            &self.attempts.claim_cancel_marks,
            &self.attempts.claim_mark_holders,
            &self.claim_token,
        );
        let reservation_marked = self.reservation.is_some_and(|res| {
            AttemptState::retire_mark(
                &self.attempts.reservation_cancel_marks,
                &self.attempts.reservation_mark_holders,
                res,
            )
        });
        claim_marked || reservation_marked
    }
}

/// The cancel marks available to a running job.
pub struct JobRun<'a> {
    pub cancelled_before_start: &'a DashSet<WorkerId>,
    pub own_id: Option<&'a WorkerId>,
    pub ended_by_delete: &'a AtomicBool,
}

#[derive(Default)]
struct ClaimRecord {
    reservation: Option<Reservation>,
    registration_mode: Option<WorkerRegistrationMode>,
    published_pins: Option<Arc<HashMap<String, Option<u64>>>>,
    completed_at: Option<u64>,
}

struct AttemptState {
    claim_tokens: DashMap<String, u64>,
    next_claim_token: AtomicU64,
    claim_records: DashMap<ClaimToken, ClaimRecord>,
    reservation_claims: DashMap<Reservation, ClaimToken>,
    provisional_failures: DashMap<String, (u64, JobStatus)>,
    failure_generations: DashMap<String, u64>,
    active_reservations: DashMap<String, Vec<u64>>,
    claim_cancel_marks: DashSet<ClaimToken>,
    claim_mark_holders: DashMap<ClaimToken, usize>,
    reservation_cancel_marks: DashSet<Reservation>,
    reservation_mark_holders: DashMap<Reservation, usize>,
}

impl Default for AttemptState {
    fn default() -> Self {
        Self {
            claim_tokens: DashMap::new(),
            next_claim_token: AtomicU64::new(1),
            claim_records: DashMap::new(),
            reservation_claims: DashMap::new(),
            provisional_failures: DashMap::new(),
            failure_generations: DashMap::new(),
            active_reservations: DashMap::new(),
            claim_cancel_marks: DashSet::new(),
            claim_mark_holders: DashMap::new(),
            reservation_cancel_marks: DashSet::new(),
            reservation_mark_holders: DashMap::new(),
        }
    }
}

impl AttemptState {
    fn now_unix_secs() -> u64 {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    fn next_token(&self) -> ClaimToken {
        ClaimToken(self.next_claim_token.fetch_add(1, Ordering::Relaxed))
    }

    fn claim(
        &self,
        url: &str,
        existing_token: Option<ClaimToken>,
        registration_mode: Option<&WorkerRegistrationMode>,
        reservation: Option<&Reservation>,
    ) -> ClaimToken {
        let token = existing_token.unwrap_or_else(|| self.next_token());
        if registration_mode.is_some() || reservation.is_some() {
            let mut record = self.claim_records.entry(token).or_default();
            if let Some(mode) = registration_mode {
                record.registration_mode = Some(mode.clone());
            }
            if let Some(res) = reservation {
                record.reservation = Some(res.clone());
            }
        }
        if let Some(res) = reservation {
            self.reservation_claims.entry(res.clone()).or_insert(token);
        }
        self.claim_tokens.insert(url.to_string(), token.0);
        token
    }

    fn mint_deferred_claim(
        &self,
        registration_mode: Option<&WorkerRegistrationMode>,
    ) -> ClaimToken {
        let token = self.next_token();
        if let Some(mode) = registration_mode {
            self.claim_records
                .entry(token)
                .or_default()
                .registration_mode = Some(mode.clone());
        }
        token
    }

    fn retire_abandoned_claim(&self, token: ClaimToken) {
        Self::retire_mark(&self.claim_cancel_marks, &self.claim_mark_holders, &token);
        self.finish_claim(token);
    }

    fn bind_registration_mode(
        &self,
        token: ClaimToken,
        registration_mode: Option<&WorkerRegistrationMode>,
    ) {
        if let Some(mode) = registration_mode {
            self.claim_records
                .entry(token)
                .or_default()
                .registration_mode
                .get_or_insert_with(|| mode.clone());
        }
    }

    fn bind_reservation(&self, token: ClaimToken, reservation: &Reservation) {
        self.claim_records.entry(token).or_default().reservation = Some(reservation.clone());
        self.reservation_claims
            .entry(reservation.clone())
            .or_insert(token);
    }

    fn record_published_workers(&self, token: ClaimToken, ids: impl IntoIterator<Item = WorkerId>) {
        let mut record = self.claim_records.entry(token).or_default();
        for id in ids {
            if record
                .published_pins
                .as_ref()
                .is_some_and(|pins| pins.contains_key(id.as_str()))
            {
                continue;
            }
            let pins = Arc::make_mut(
                record
                    .published_pins
                    .get_or_insert_with(|| Arc::new(HashMap::new())),
            );
            pins.insert(id.as_str().to_string(), None);
        }
    }

    fn finish_claim(&self, token: ClaimToken) {
        if let Some(mut record) = self.claim_records.get_mut(&token) {
            record.completed_at = Some(Self::now_unix_secs());
        }
    }

    fn prune_expired_claims(&self, now: u64, ttl: u64) {
        self.claim_records.retain(|token, record| {
            let keep = record
                .completed_at
                .is_none_or(|ended| now.saturating_sub(ended) < ttl);
            if !keep {
                if let Some(res) = record.reservation.as_ref() {
                    self.reservation_claims
                        .remove_if(res, |_, current| current == token);
                }
            }
            keep
        });
    }

    fn prune_expired_provisional_failures(&self, now: u64, ttl: u64) {
        self.provisional_failures
            .retain(|_, (_, status)| now.saturating_sub(status.timestamp) < ttl);
    }

    fn record_provisional_failure(&self, id: &str, generation: u64, status: JobStatus) -> bool {
        let entry = self.provisional_failures.entry(id.to_string());
        let has_newer_active = self
            .active_reservations
            .get(id)
            .is_some_and(|active| active.iter().any(|&g| g > generation));
        let superseded_recorded = self
            .failure_generations
            .get(id)
            .is_some_and(|recorded| *recorded >= generation);
        if has_newer_active || superseded_recorded {
            return false;
        }
        match entry {
            Entry::Occupied(mut occupied) => {
                if occupied.get().0 < generation {
                    occupied.insert((generation, status));
                    true
                } else {
                    false
                }
            }
            Entry::Vacant(vacant) => {
                vacant.insert((generation, status));
                true
            }
        }
    }

    fn clear_provisional_failures_below(&self, id: &str, generation: u64) {
        self.provisional_failures
            .remove_if(id, |_, (prov_gen, _)| *prov_gen < generation);
    }

    fn restore_provisional_failure(
        &self,
        status_map: &DashMap<String, JobStatus>,
        id: &str,
        rolled_back_generation: u64,
    ) {
        let status_entry = status_map.entry(id.to_string());
        let Entry::Occupied(prov) = self.provisional_failures.entry(id.to_string()) else {
            return;
        };
        let prov_gen = prov.get().0;
        if prov_gen >= rolled_back_generation {
            return;
        }
        let (_, status) = prov.remove();
        let has_newer_active = self
            .active_reservations
            .get(id)
            .is_some_and(|active| active.iter().any(|&g| g > prov_gen));
        let superseded_recorded = self
            .failure_generations
            .get(id)
            .is_some_and(|recorded| *recorded >= prov_gen);
        if has_newer_active || superseded_recorded {
            return;
        }
        self.failure_generations.insert(id.to_string(), prov_gen);
        status_entry.insert(status);
    }

    fn retire_mark<K: Eq + Hash + Clone>(
        marks: &DashSet<K>,
        holders: &DashMap<K, usize>,
        key: &K,
    ) -> bool {
        if let Entry::Occupied(count) = holders.entry(key.clone()) {
            let removed = marks.remove(key).is_some();
            count.remove();
            removed
        } else {
            marks.remove(key).is_some()
        }
    }

    fn has_older_active(&self, id: &str, generation: u64) -> bool {
        self.active_reservations
            .get(id)
            .is_some_and(|active| active.iter().any(|&g| g < generation))
    }

    fn prune_failure_generation_if_unneeded(&self, key: &str) {
        let min_active = self
            .active_reservations
            .get(key)
            .and_then(|active| active.iter().copied().min());
        self.failure_generations.remove_if(key, |_, &recorded| {
            min_active.is_none_or(|min| min >= recorded)
        });
    }

    fn suppress_older_failures(
        status_map: &DashMap<String, JobStatus>,
        provisional_failures: &DashMap<String, (u64, JobStatus)>,
        failure_generations: &DashMap<String, u64>,
        id: &str,
        generation: u64,
    ) {
        let entry = status_map.entry(id.to_string());
        provisional_failures.remove_if(id, |_, (prov_gen, _)| *prov_gen <= generation);
        let mut recorded = failure_generations
            .entry(id.to_string())
            .or_insert(generation);
        if *recorded <= generation {
            *recorded = generation;
            if let Entry::Occupied(occupied) = entry {
                occupied.remove();
            }
        }
    }
}

/// Tracks one queued or running attempt for a reserved id so cancelled/completed generation floors
/// stay in `failure_generations` until no older attempt can still publish a late failure.
struct ActiveReservation {
    id: String,
    generation: u64,
    status_map: Arc<DashMap<String, JobStatus>>,
    attempts: Arc<AttemptState>,
}

impl ActiveReservation {
    fn acquire(
        reservation: &Reservation,
        status_map: Arc<DashMap<String, JobStatus>>,
        attempts: Arc<AttemptState>,
    ) -> Self {
        let id = reservation.id().as_str().to_string();
        attempts
            .active_reservations
            .entry(id.clone())
            .or_default()
            .push(reservation.generation());
        Self {
            id,
            generation: reservation.generation(),
            status_map,
            attempts,
        }
    }
}

impl Drop for ActiveReservation {
    fn drop(&mut self) {
        let status_entry = self.status_map.entry(self.id.clone());
        let min_active = match self.attempts.active_reservations.entry(self.id.clone()) {
            Entry::Occupied(mut active) => {
                if let Some(pos) = active.get().iter().position(|&g| g == self.generation) {
                    active.get_mut().swap_remove(pos);
                }
                let min = active.get().iter().copied().min();
                if active.get().is_empty() {
                    active.remove();
                }
                min
            }
            Entry::Vacant(_) => None,
        };
        if matches!(status_entry, Entry::Vacant(_)) {
            self.attempts
                .failure_generations
                .remove_if(&self.id, |_, &recorded| {
                    min_active.is_none_or(|min| min >= recorded)
                });
        }
    }
}

#[derive(Clone, Copy)]
enum OnDisplaced {
    Reject,
    Defer,
    SkipIfInFlight,
    SkipIfRegistering,
}

struct ClaimedSubmission {
    token: ClaimToken,
    reservation: Option<Reservation>,
    owns_reservation: bool,
    on_displaced: OnDisplaced,
}

/// The queue capacity and the number of dispatcher permits.
#[derive(Clone, Debug)]
pub struct JobQueueConfig {
    pub queue_capacity: usize,
    pub max_concurrent_jobs: usize,
}

impl Default for JobQueueConfig {
    fn default() -> Self {
        Self {
            queue_capacity: 1000,
            max_concurrent_jobs: 200,
        }
    }
}

/// Queues jobs for a host and tracks their status and outcomes.
pub struct JobQueue<H: JobHost> {
    tx: mpsc::Sender<Queued<H::Job>>,
    host: Weak<H>,
    status_map: Arc<DashMap<String, JobStatus>>,
    concurrency_limit: Arc<Semaphore>,
    outcomes: Outcomes,
    next_waiter_id: AtomicU64,
    kept: Arc<DashMap<String, Kept<H::Job>>>,
    cancelled_before_start: Arc<DashSet<WorkerId>>,
    mark_holders: DashMap<WorkerId, usize>,
    attempts: Arc<AttemptState>,
}

struct Queued<J> {
    job: J,
    waiter: Option<u64>,
    reservation: Option<Reservation>,
    active_reservation: Option<ActiveReservation>,
    claim_token: ClaimToken,
}

/// Why [`JobQueue::submit_and_wait`] returned no success message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobOutcomeError {
    NotQueued(String),
    Failed(String),
    /// The job did not end within the wait; it keeps running.
    TimedOut(Duration),
    InFlight(String),
}

impl std::fmt::Display for JobOutcomeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotQueued(reason) => write!(f, "Failed to submit job: {reason}"),
            Self::Failed(reason) => f.write_str(reason),
            Self::TimedOut(wait) => write!(f, "Job timeout after {}s", wait.as_secs()),
            Self::InFlight(key) => write!(f, "A job for {key} is in flight; wait for its outcome"),
        }
    }
}

impl std::error::Error for JobOutcomeError {}

impl<H: JobHost> std::fmt::Debug for JobQueue<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobQueue")
            .field("status_count", &self.status_map.len())
            .finish()
    }
}

mod slots {
    use super::*;

    /// The caller waiting on a job's outcome under the job's key, one per key at a time; `id` is
    /// the caller's own, so a caller leaving takes its own entry alone.
    pub struct Waiter {
        pub id: u64,
        pub sender: oneshot::Sender<Result<String, String>>,
    }

    /// The waiters for a job's outcome, by job key.
    pub type Outcomes = Arc<DashMap<String, Waiter>>;

    /// Removes the caller's own waiter when the caller leaves [`JobQueue::submit_and_wait`] by any
    /// path.
    pub struct WaiterSlot {
        pub outcomes: Outcomes,
        pub key: String,
        pub id: u64,
    }

    impl Drop for WaiterSlot {
        fn drop(&mut self) {
            self.outcomes
                .remove_if(&self.key, |_, waiter| waiter.id == self.id);
        }
    }

    /// The jobs kept for one key: its removals, taken in order before the latest job of any other
    /// kind.
    pub struct Kept<J> {
        pub removals: VecDeque<J>,
        pub other: Option<J>,
        pub(super) other_claim: Option<ClaimToken>,
    }

    impl<J> Default for Kept<J> {
        fn default() -> Self {
            Self {
                removals: VecDeque::new(),
                other: None,
                other_claim: None,
            }
        }
    }

    impl<J: QueueJob> Kept<J> {
        pub(super) fn is_empty(&self) -> bool {
            self.removals.is_empty() && self.other.is_none()
        }

        pub(super) fn take_next_with_claim(&mut self) -> Option<(J, Option<ClaimToken>)> {
            self.removals
                .pop_front()
                .map(|job| (job, None))
                .or_else(|| self.other.take().map(|job| (job, self.other_claim.take())))
        }

        #[cfg(any(test, feature = "test-util"))]
        pub(super) fn place(&mut self, job: J, newer_wins: bool) {
            let _ = self.place_with_claim(job, None, newer_wins);
        }

        pub(super) fn place_with_claim(
            &mut self,
            mut job: J,
            claim: Option<ClaimToken>,
            newer_wins: bool,
        ) -> Option<ClaimToken> {
            if job.is_removal() {
                for checked in 0..self.removals.len() {
                    let Some(held) = self.removals.pop_front() else {
                        break;
                    };
                    match J::merge_removals(held, job) {
                        Ok(merged) => {
                            self.removals.push_back(merged);
                            self.removals.rotate_right(checked + 1);
                            return claim;
                        }
                        Err((held, newer)) => {
                            self.removals.push_back(held);
                            job = newer;
                        }
                    }
                }
                if newer_wins {
                    self.removals.push_back(job);
                } else {
                    self.removals.push_front(job);
                }
                claim
            } else if newer_wins || self.other.is_none() {
                self.other = Some(job);
                std::mem::replace(&mut self.other_claim, claim)
            } else {
                claim
            }
        }
    }
}

/// Dropped before its slot is held, the claim releases any unused reservation, retires its cancel
/// marks and status entry, and starts the turn of kept jobs unless the submission was refused.
struct Claim<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    job: &'a H::Job,
    url: &'a str,
    job_type: &'static str,
    token: ClaimToken,
    reservation: Option<Reservation>,
    owns_reservation: bool,
    held: bool,
    refused: bool,
}

impl<H: JobHost> Drop for Claim<'_, H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        self.queue.rollback_unsubmitted_claim(
            self.job,
            self.url,
            self.job_type,
            self.token,
            self.reservation.as_ref(),
            self.owns_reservation,
            !self.refused,
        );
    }
}

/// Dropped while its caller waits for a slot, the kept job goes back to the front of the kept jobs.
struct Taken<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    url: &'a str,
    job: Option<H::Job>,
    claim: Option<ClaimToken>,
}

impl<H: JobHost> Drop for Taken<'_, H> {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            let url = self.url.to_string();
            let evicted = self.queue.kept.entry(url).or_default().place_with_claim(
                job,
                self.claim.take(),
                false,
            );
            if let Some(token) = evicted {
                self.queue.attempts.retire_abandoned_claim(token);
            }
        }
    }
}

impl<H: JobHost> JobQueue<H> {
    /// Requires a running Tokio runtime.
    pub fn new(config: JobQueueConfig, host: Weak<H>) -> Arc<Self> {
        let (tx, mut rx) = mpsc::channel(config.queue_capacity);

        debug!(
            "Initializing job queue: capacity={}, max_concurrent={}",
            config.queue_capacity, config.max_concurrent_jobs
        );

        let status_map = Arc::new(DashMap::new());
        let concurrency_limit = Arc::new(Semaphore::new(config.max_concurrent_jobs));
        let outcomes: Outcomes = Arc::new(DashMap::new());
        let kept: Arc<DashMap<String, Kept<H::Job>>> = Arc::new(DashMap::new());
        let cancelled_before_start = Arc::new(DashSet::new());
        let attempts = Arc::new(AttemptState::default());

        let queue = Arc::new(Self {
            tx,
            host: host.clone(),
            status_map: status_map.clone(),
            concurrency_limit: concurrency_limit.clone(),
            outcomes: outcomes.clone(),
            next_waiter_id: AtomicU64::new(1),
            kept: kept.clone(),
            cancelled_before_start: cancelled_before_start.clone(),
            mark_holders: DashMap::new(),
            attempts: attempts.clone(),
        });

        let host = host.clone();
        let status = status_map.clone();
        let sem = concurrency_limit.clone();
        let waiters = outcomes.clone();
        let marks = cancelled_before_start.clone();
        let dispatch_attempts = attempts.clone();

        #[expect(
            clippy::disallowed_methods,
            reason = "The dispatcher drains until the channel sender is dropped"
        )]
        tokio::spawn(async move {
            while let Some(queued) = rx.recv().await {
                let Ok(permit) = sem.clone().acquire_owned().await else {
                    error!("Semaphore closed, stopping dispatcher");
                    break;
                };

                let host_clone = host.clone();
                let status_clone = status.clone();
                let waiters_clone = waiters.clone();
                let kept_clone = kept.clone();
                let marks_clone = marks.clone();
                let attempts_clone = dispatch_attempts.clone();

                #[expect(
                    clippy::disallowed_methods,
                    reason = "The dispatcher hands a permit to each task and the task releases it before running the job"
                )]
                tokio::spawn(async move {
                    Self::process_job(
                        queued,
                        host_clone,
                        status_clone,
                        waiters_clone,
                        kept_clone,
                        marks_clone,
                        attempts_clone,
                        permit,
                    )
                    .await;
                });
            }

            debug!("Job dispatcher stopped");
        });

        let cleanup_status_map = Arc::downgrade(&status_map);
        let cleanup_attempts = Arc::downgrade(&attempts);
        #[expect(
            clippy::disallowed_methods,
            reason = "Status cleanup expires terminal records at regular intervals"
        )]
        tokio::spawn(async move {
            Self::cleanup_old_statuses(cleanup_status_map, cleanup_attempts).await;
        });

        queue
    }

    /// Returns the number of queued jobs and the number of free dispatcher permits.
    pub fn get_load_info(&self) -> (usize, usize) {
        let queue_depth = self.tx.max_capacity() - self.tx.capacity();
        let available_permits = self.concurrency_limit.available_permits();
        (queue_depth, available_permits)
    }

    /// Claims the job's key if idle and returns the claim token to pass to
    /// [`Self::submit_claimed_with_token`].
    pub fn claim_token_if_idle(&self, job: &H::Job) -> Option<ClaimToken> {
        Self::claim_entry(
            &self.status_map,
            Some(&self.attempts),
            job.key(),
            job.job_type(),
            job.registration_mode(),
        )
    }

    /// Returns `true` while `token` still owns an in-flight `pending` claim of `job_type` at `url`.
    pub fn owns_active_claim(&self, url: &str, job_type: &str, token: ClaimToken) -> bool {
        let Some(status) = self.status_map.get(url) else {
            return false;
        };
        status.job_type == job_type
            && status.status == "pending"
            && self
                .attempts
                .claim_tokens
                .get(url)
                .is_some_and(|current| *current == token.0)
    }

    /// Retires an unsubmitted claim that lost ownership before acquiring a reservation.
    pub fn abandon_unsubmitted_claim(&self, url: &str, job_type: &'static str, token: ClaimToken) {
        Self::record_claimed_status(
            &self.status_map,
            &self.attempts.claim_tokens,
            url,
            job_type,
            token,
            None,
            true,
        );
        self.attempts.retire_abandoned_claim(token);
        self.start_kept_turn(job_type, url);
    }

    /// Only the caller that holds the claim can prepare the job and pass it to
    /// [`Self::submit_claimed`].
    pub fn claim_if_idle(&self, job: &H::Job) -> bool {
        self.claim_token_if_idle(job).is_some()
    }

    /// Submit a job whose key the caller claimed with [`Self::claim_token_if_idle`].
    pub async fn submit_claimed_with_token(
        &self,
        job: H::Job,
        token: ClaimToken,
    ) -> Result<(), String> {
        self.submit_inner(
            job,
            Some(ClaimedSubmission {
                token,
                reservation: None,
                owns_reservation: true,
                on_displaced: OnDisplaced::Defer,
            }),
            None,
        )
        .await
        .map(|_| ())
    }

    /// Submit a claimed registration job along with the reservation acquired under that claim.
    pub async fn submit_claimed_with_reservation(
        &self,
        job: H::Job,
        token: ClaimToken,
        reservation: Reservation,
    ) -> Result<(), String> {
        self.attempts.bind_reservation(token, &reservation);
        self.submit_inner(
            job,
            Some(ClaimedSubmission {
                token,
                reservation: Some(reservation),
                owns_reservation: true,
                on_displaced: OnDisplaced::Reject,
            }),
            None,
        )
        .await
        .map(|_| ())
    }

    /// Submit a job whose URL the caller claimed with [`Self::claim_if_idle`].
    /// A submission refused or dropped before it holds a slot owns no job, so
    /// its claim goes with it (`submit_inner`'s hold on the entry).
    pub async fn submit_claimed(&self, job: H::Job) -> Result<(), String> {
        let token = match self.status_map.get(job.key()) {
            Some(e) if e.job_type == job.job_type() && e.status == "pending" => self
                .attempts
                .claim_tokens
                .get(job.key())
                .map_or_else(|| self.attempts.next_token(), |t| ClaimToken(*t)),
            _ => self.attempts.next_token(),
        };
        self.attempts
            .bind_registration_mode(token, job.registration_mode());
        self.submit_inner(
            job,
            Some(ClaimedSubmission {
                token,
                reservation: None,
                owns_reservation: true,
                on_displaced: OnDisplaced::Defer,
            }),
            None,
        )
        .await
        .map(|_| ())
    }

    #[cfg(feature = "test-util")]
    fn claim(status_map: &DashMap<String, JobStatus>, url: &str, job_type: &'static str) -> bool {
        Self::claim_entry(status_map, None, url, job_type, None).is_some()
    }

    fn claim_entry(
        status_map: &DashMap<String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
        registration_mode: Option<&WorkerRegistrationMode>,
    ) -> Option<ClaimToken> {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e)
                if e.get().job_type == job_type
                    && matches!(e.get().status.as_str(), "pending" | "processing") =>
            {
                None
            }
            entry => Some(Self::insert_claim(
                entry,
                attempts,
                url,
                job_type,
                None,
                registration_mode,
                None,
            )),
        }
    }

    fn insert_claim(
        entry: Entry<'_, String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
        existing_token: Option<ClaimToken>,
        registration_mode: Option<&WorkerRegistrationMode>,
        reservation: Option<&Reservation>,
    ) -> ClaimToken {
        let token = attempts.map_or(ClaimToken(0), |a| {
            a.claim(url, existing_token, registration_mode, reservation)
        });
        entry.insert(JobStatus::pending(job_type, url));
        token
    }

    /// `Ok(false)` when a job of any type is in flight; the caller's next occasion submits again.
    pub async fn submit_unless_in_flight(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        let Some(token) = Self::claim_unless_in_flight_entry(
            &self.status_map,
            Some(&self.attempts),
            &worker_url,
            job.job_type(),
            None,
            job.registration_mode(),
            None,
        ) else {
            return Ok(false);
        };
        self.submit_inner(
            job,
            Some(ClaimedSubmission {
                token,
                reservation: None,
                owns_reservation: false,
                on_displaced: OnDisplaced::SkipIfInFlight,
            }),
            None,
        )
        .await
    }

    /// `Ok(false)` when a registration holds the URL; any other entry (another type's, or an ended
    /// job's) is taken.
    pub async fn submit_unless_registering(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        let job_type = job.job_type();
        let token = match self.status_map.entry(worker_url.clone()) {
            Entry::Occupied(e)
                if e.get().job_type == H::Job::REGISTRATION_TYPE
                    && matches!(e.get().status.as_str(), "pending" | "processing") =>
            {
                return Ok(false);
            }
            entry => Self::insert_claim(
                entry,
                Some(&self.attempts),
                &worker_url,
                job_type,
                None,
                job.registration_mode(),
                None,
            ),
        };
        self.submit_inner(
            job,
            Some(ClaimedSubmission {
                token,
                reservation: None,
                owns_reservation: false,
                on_displaced: OnDisplaced::SkipIfRegistering,
            }),
            None,
        )
        .await
    }

    /// Returns `Ok(true)` when it submits from the same group it kept; non-removals share a group
    /// and removals are grouped by asker.
    pub async fn submit_or_defer(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        if let Some(token) = Self::claim_unless_in_flight_entry(
            &self.status_map,
            Some(&self.attempts),
            &worker_url,
            job.job_type(),
            None,
            job.registration_mode(),
            None,
        ) {
            return self
                .submit_inner(
                    job,
                    Some(ClaimedSubmission {
                        token,
                        reservation: None,
                        owns_reservation: false,
                        on_displaced: OnDisplaced::Defer,
                    }),
                    None,
                )
                .await;
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        let deferred_claim = (!job.is_removal()
            && job.job_type() == H::Job::REGISTRATION_TYPE
            && job
                .registration_mode()
                .is_none_or(|mode| matches!(mode, WorkerRegistrationMode::CreateOnly)))
        .then(|| self.attempts.mint_deferred_claim(job.registration_mode()));
        Self::keep_with_claim(&self.kept, &self.attempts, &worker_url, job, deferred_claim);
        let Some((next, token)) = Self::take_next_with(&self.kept, &worker_url, |next, claim| {
            Self::claim_unless_in_flight_entry(
                &self.status_map,
                Some(&self.attempts),
                &worker_url,
                next.job_type(),
                claim,
                next.registration_mode(),
                None,
            )
        }) else {
            return Ok(false);
        };
        let own = if next.is_removal() {
            removal_asker
                .as_ref()
                .is_some_and(|asker| asker.as_ref() == next.asker())
        } else {
            removal_asker.is_none()
        };
        // Declared before the guard, so dropped after it: the job is put back first, then the
        // submission's claim goes and starts the kept jobs' turn.
        let submission = pin!(self.submit_inner(
            next.clone(),
            Some(ClaimedSubmission {
                token,
                reservation: None,
                owns_reservation: false,
                on_displaced: OnDisplaced::Defer,
            }),
            None,
        ));
        let taken_claim = (!next.is_removal()).then_some(token);
        let mut taken = Taken {
            queue: self,
            url: &worker_url,
            job: Some(next),
            claim: taken_claim,
        };
        let submitted = submission.await;
        taken.job = None;
        taken.claim = None;
        submitted.map(|dispatched| dispatched && own)
    }

    fn start_kept_turn(&self, job_type: &'static str, url: &str) {
        if !self.kept.contains_key(url) {
            return;
        }
        let Ok(runtime) = Handle::try_current() else {
            debug!(
                "No runtime is entered: the jobs kept behind the {} job for worker={} wait for the next job under their key",
                job_type,
                H::Job::shown_key(job_type, url)
            );
            return;
        };
        let url = url.to_string();
        let host = self.host.clone();
        let status_map = self.status_map.clone();
        let kept = self.kept.clone();
        let marks = self.cancelled_before_start.clone();
        let attempts = self.attempts.clone();
        // Like a job's task, this one is not waited for at shutdown.
        runtime.spawn(async move {
            if let Some(host) = host.upgrade() {
                Self::run_kept(&url, &host, &status_map, &kept, &marks, &attempts).await;
            }
        });
    }

    #[cfg(feature = "test-util")]
    fn keep(kept: &DashMap<String, Kept<H::Job>>, url: &str, job: H::Job) {
        kept.entry(url.to_string()).or_default().place(job, true);
    }

    fn keep_with_claim(
        kept: &DashMap<String, Kept<H::Job>>,
        attempts: &AttemptState,
        url: &str,
        job: H::Job,
        claim: Option<ClaimToken>,
    ) {
        let evicted = kept
            .entry(url.to_string())
            .or_default()
            .place_with_claim(job, claim, true);
        if let Some(token) = evicted {
            attempts.retire_abandoned_claim(token);
        }
    }

    /// Takes the next kept job and claims the URL under the same lock, so two runners cannot take
    /// jobs out of order.
    #[cfg(feature = "test-util")]
    fn take_next(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        claim: impl FnOnce(&H::Job) -> bool,
    ) -> Option<H::Job> {
        Self::take_next_with(kept, url, |job, _| claim(job).then_some(())).map(|(job, ())| job)
    }

    fn take_next_with<T>(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        claim: impl FnOnce(&H::Job, Option<ClaimToken>) -> Option<T>,
    ) -> Option<(H::Job, T)> {
        let mut entry = kept.get_mut(url)?;
        let (job, kept_claim) = entry.take_next_with_claim()?;
        let Some(token) = claim(&job, kept_claim) else {
            let _ = entry.place_with_claim(job, kept_claim, false);
            return None;
        };
        let emptied = entry.is_empty();
        drop(entry);
        if emptied {
            kept.remove_if(url, |_, slots| slots.is_empty());
        }
        Some((job, token))
    }

    async fn run_kept(
        worker_url: &str,
        host: &Arc<H>,
        status_map: &Arc<DashMap<String, JobStatus>>,
        kept: &DashMap<String, Kept<H::Job>>,
        cancelled_before_start: &DashSet<WorkerId>,
        attempts: &Arc<AttemptState>,
    ) {
        while let Some((job, (claim_token, reservation))) =
            Self::take_next_with(kept, worker_url, |next, kept_claim| {
                let res = host.mark_reservation(next);
                let token = Self::claim_unless_in_flight_entry(
                    status_map,
                    Some(attempts),
                    worker_url,
                    next.job_type(),
                    kept_claim,
                    next.registration_mode(),
                    res.as_ref(),
                )?;
                Some((token, res))
            })
        {
            let job_type = job.job_type();
            debug!(
                asker = job.asker().map(field::debug),
                "Running the {} job kept for worker={} while another job held the URL",
                job_type,
                H::Job::shown_key(job_type, worker_url)
            );
            Self::record_claimed_status(
                status_map,
                &attempts.claim_tokens,
                worker_url,
                job_type,
                claim_token,
                Some(JobStatus::processing(job_type, worker_url)),
                false,
            );
            let _ = Self::run_job(
                host,
                &job,
                reservation,
                None,
                claim_token,
                status_map,
                cancelled_before_start,
                attempts,
            )
            .await;
        }
    }

    #[cfg(feature = "test-util")]
    fn claim_unless_in_flight(
        status_map: &DashMap<String, JobStatus>,
        url: &str,
        job_type: &'static str,
    ) -> bool {
        Self::claim_unless_in_flight_entry(status_map, None, url, job_type, None, None, None)
            .is_some()
    }

    fn claim_unless_in_flight_entry(
        status_map: &DashMap<String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
        existing_token: Option<ClaimToken>,
        registration_mode: Option<&WorkerRegistrationMode>,
        reservation: Option<&Reservation>,
    ) -> Option<ClaimToken> {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e) if matches!(e.get().status.as_str(), "pending" | "processing") => {
                None
            }
            entry => Some(Self::insert_claim(
                entry,
                attempts,
                url,
                job_type,
                existing_token,
                registration_mode,
                reservation,
            )),
        }
    }

    /// Submits a job without first claiming its key.
    pub async fn submit(&self, job: H::Job) -> Result<(), String> {
        self.submit_inner(job, None, None).await.map(|_| ())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Rollback orders suppression, reservation release, status cleanup, and mark retirement"
    )]
    fn rollback_unsubmitted_claim(
        &self,
        job: &H::Job,
        url: &str,
        job_type: &'static str,
        token: ClaimToken,
        reservation: Option<&Reservation>,
        owns_reservation: bool,
        start_kept: bool,
    ) {
        // Establish cancelled-generation suppression before unbinding the reservation so an older
        // attempt cannot take NotReserved in between and resurrect the deleted ID.
        let mut suppression_guard = None;
        let pre_marked = self.attempts.claim_cancel_marks.contains(&token)
            || reservation.is_some_and(|res| self.attempts.reservation_cancel_marks.contains(res));
        if pre_marked {
            if let Some(res) = reservation {
                suppression_guard = Some(ActiveReservation::acquire(
                    res,
                    Arc::clone(&self.status_map),
                    Arc::clone(&self.attempts),
                ));
                AttemptState::suppress_older_failures(
                    &self.status_map,
                    &self.attempts.provisional_failures,
                    &self.attempts.failure_generations,
                    res.id().as_str(),
                    res.generation(),
                );
            }
        }
        let mut released = false;
        if owns_reservation {
            if let (Some(res), Some(host)) = (reservation, self.host()) {
                let mut before_release = || {
                    if !pre_marked {
                        self.attempts.restore_provisional_failure(
                            &self.status_map,
                            res.id().as_str(),
                            res.generation(),
                        );
                    }
                };
                released = host.release_unsubmitted(job, res, &mut before_release);
            }
        }
        Self::record_claimed_status(
            &self.status_map,
            &self.attempts.claim_tokens,
            url,
            job_type,
            token,
            None,
            true,
        );
        let claim_marked = AttemptState::retire_mark(
            &self.attempts.claim_cancel_marks,
            &self.attempts.claim_mark_holders,
            &token,
        );
        let res_marked = reservation.is_some_and(|res| {
            AttemptState::retire_mark(
                &self.attempts.reservation_cancel_marks,
                &self.attempts.reservation_mark_holders,
                res,
            )
        });
        let cancelled = pre_marked || claim_marked || res_marked;
        if let Some(res) = reservation {
            if cancelled {
                if suppression_guard.is_none() {
                    suppression_guard = Some(ActiveReservation::acquire(
                        res,
                        Arc::clone(&self.status_map),
                        Arc::clone(&self.attempts),
                    ));
                }
                AttemptState::suppress_older_failures(
                    &self.status_map,
                    &self.attempts.provisional_failures,
                    &self.attempts.failure_generations,
                    res.id().as_str(),
                    res.generation(),
                );
            } else if released {
                self.attempts.restore_provisional_failure(
                    &self.status_map,
                    res.id().as_str(),
                    res.generation(),
                );
            }
        }
        drop(suppression_guard);
        self.attempts.finish_claim(token);
        if start_kept {
            self.start_kept_turn(job_type, url);
        }
    }

    fn reclaim_or_check_dispatch(
        &self,
        worker_url: &str,
        job_type: &'static str,
        token: ClaimToken,
        on_displaced: OnDisplaced,
    ) -> Option<ClaimToken> {
        match self.status_map.entry(worker_url.to_string()) {
            Entry::Occupied(mut e)
                if e.get().job_type == job_type
                    && self
                        .attempts
                        .claim_tokens
                        .get(worker_url)
                        .is_some_and(|t| *t == token.0) =>
            {
                e.insert(JobStatus::pending(job_type, worker_url));
                Some(token)
            }
            _ if matches!(on_displaced, OnDisplaced::Reject) => None,
            Entry::Vacant(e) => {
                self.attempts
                    .claim_tokens
                    .insert(worker_url.to_string(), token.0);
                e.insert(JobStatus::pending(job_type, worker_url));
                Some(token)
            }
            Entry::Occupied(mut e)
                if !matches!(e.get().status.as_str(), "pending" | "processing") =>
            {
                self.attempts
                    .claim_tokens
                    .insert(worker_url.to_string(), token.0);
                e.insert(JobStatus::pending(job_type, worker_url));
                Some(token)
            }
            Entry::Occupied(mut e) => match on_displaced {
                OnDisplaced::SkipIfRegistering if e.get().job_type != H::Job::REGISTRATION_TYPE => {
                    self.attempts
                        .claim_tokens
                        .insert(worker_url.to_string(), token.0);
                    e.insert(JobStatus::pending(job_type, worker_url));
                    Some(token)
                }
                OnDisplaced::Reject
                | OnDisplaced::Defer
                | OnDisplaced::SkipIfInFlight
                | OnDisplaced::SkipIfRegistering => None,
            },
        }
    }

    async fn submit_inner(
        &self,
        job: H::Job,
        claimed: Option<ClaimedSubmission>,
        waiter: Option<u64>,
    ) -> Result<bool, String> {
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        let (host, reservation, permit) = {
            // A plain submission builds no guard: built eagerly, it would drop at once and take
            // another job's same-type entry with it.
            let mut claim = claimed.as_ref().map(|c| Claim {
                queue: self,
                job: &job,
                url: &worker_url,
                job_type,
                token: c.token,
                reservation: c.reservation.clone(),
                owns_reservation: c.owns_reservation,
                held: false,
                refused: false,
            });
            let Some(host) = self.host() else {
                if let Some(claim) = claim.as_mut() {
                    claim.refused = true;
                }
                return Err(format!("Job queue shutting down: {} dropped", H::NAME));
            };
            let reservation = claimed
                .as_ref()
                .and_then(|c| c.reservation.clone())
                .or_else(|| {
                    let can_read = claimed.as_ref().is_none_or(|c| {
                        !c.owns_reservation
                            || self.owns_active_claim(&worker_url, job_type, c.token)
                    });
                    can_read.then(|| host.mark_reservation(&job)).flatten()
                });
            if let Some(claim) = claim.as_mut() {
                claim.reservation.clone_from(&reservation);
                if let Some(res) = reservation.as_ref() {
                    self.attempts.bind_reservation(claim.token, res);
                }
            }

            // Nothing is recorded before a slot is held: the wait for one can be cancelled with the
            // caller; from the slot on, the hand-over is synchronous and cannot fail.
            let Ok(permit) = self.tx.reserve().await else {
                // The channel refuses a slot only once its receiver is gone.
                if let Some(claim) = claim.as_mut() {
                    claim.refused = true;
                }
                return Err("Job queue closed: its dispatcher stopped".to_string());
            };

            if let Some(claim) = claim.as_mut() {
                claim.held = true;
            }
            (host, reservation, permit)
        };
        let claim_token = match claimed {
            Some(c) => {
                let effective_on_displaced = if c.owns_reservation && reservation.is_some() {
                    OnDisplaced::Reject
                } else {
                    c.on_displaced
                };
                let Some(token) = self.reclaim_or_check_dispatch(
                    &worker_url,
                    job_type,
                    c.token,
                    effective_on_displaced,
                ) else {
                    drop(permit);
                    if matches!(effective_on_displaced, OnDisplaced::Reject) {
                        self.rollback_unsubmitted_claim(
                            &job,
                            &worker_url,
                            job_type,
                            c.token,
                            reservation.as_ref(),
                            c.owns_reservation,
                            true,
                        );
                        return Err(format!(
                            "Job claim for {} was displaced while waiting for queue capacity",
                            H::Job::shown_key(job_type, &worker_url)
                        ));
                    }
                    if matches!(effective_on_displaced, OnDisplaced::Defer) {
                        if job.is_removal() {
                            let claim_marked = AttemptState::retire_mark(
                                &self.attempts.claim_cancel_marks,
                                &self.attempts.claim_mark_holders,
                                &c.token,
                            );
                            if claim_marked {
                                if let Some(res) = reservation.as_ref() {
                                    self.set_reservation_cancel_mark(res);
                                }
                            }
                            Self::keep_with_claim(
                                &self.kept,
                                &self.attempts,
                                &worker_url,
                                job,
                                None,
                            );
                            self.attempts.finish_claim(c.token);
                        } else {
                            // Preserve explicit attempt identity across genuine deferred reclaims.
                            Self::keep_with_claim(
                                &self.kept,
                                &self.attempts,
                                &worker_url,
                                job,
                                Some(c.token),
                            );
                        }
                        self.start_kept_turn(job_type, &worker_url);
                        return Ok(false);
                    }
                    AttemptState::retire_mark(
                        &self.attempts.claim_cancel_marks,
                        &self.attempts.claim_mark_holders,
                        &c.token,
                    );
                    self.attempts.finish_claim(c.token);
                    return Ok(false);
                };
                token
            }
            None => Self::insert_claim(
                self.status_map.entry(worker_url.clone()),
                Some(&self.attempts),
                &worker_url,
                job_type,
                None,
                job.registration_mode(),
                reservation.as_ref(),
            ),
        };
        if let Some(res) = reservation.as_ref() {
            self.attempts.bind_reservation(claim_token, res);
        }
        let active_reservation = reservation.as_ref().map(|res| {
            let guard = ActiveReservation::acquire(
                res,
                Arc::clone(&self.status_map),
                Arc::clone(&self.attempts),
            );
            self.attempts
                .clear_provisional_failures_below(res.id().as_str(), res.generation());
            guard
        });
        host.accepted(&job);
        permit.send(Queued {
            job,
            waiter,
            reservation,
            active_reservation,
            claim_token,
        });

        let (queue_depth, available_permits) = self.get_load_info();
        debug!(
            "Job submitted: type={}, worker={}, queue_depth={}, available_slots={}",
            job_type,
            H::Job::shown_key(job_type, &worker_url),
            queue_depth,
            available_permits
        );
        Ok(true)
    }

    /// A job that outlives `timeout` keeps running and its outcome is dropped.
    pub async fn submit_and_wait(
        &self,
        job: H::Job,
        timeout: Duration,
    ) -> Result<String, JobOutcomeError> {
        let key = job.key().to_string();
        let (tx, rx) = oneshot::channel();
        let id = self.next_waiter_id.fetch_add(1, Ordering::Relaxed);
        // One waiter per key: a second caller for a job in flight is refused,
        // not handed the first caller's outcome (and the first its loss).
        match self.outcomes.entry(key.clone()) {
            Entry::Occupied(_) => {
                let shown = H::Job::shown_key(job.job_type(), &key);
                return Err(JobOutcomeError::InFlight(shown));
            }
            Entry::Vacant(entry) => {
                entry.insert(Waiter { id, sender: tx });
            }
        }
        let _slot = WaiterSlot {
            outcomes: Arc::clone(&self.outcomes),
            key,
            id,
        };
        if let Err(reason) = self.submit_inner(job, None, Some(id)).await {
            return Err(JobOutcomeError::NotQueued(reason));
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok(message))) => Ok(message),
            Ok(Ok(Err(reason))) => Err(JobOutcomeError::Failed(reason)),
            Ok(Err(_)) => Err(JobOutcomeError::Failed(
                "the job ended without an outcome".to_string(),
            )),
            Err(_) => Err(JobOutcomeError::TimedOut(timeout)),
        }
    }

    fn deliver_outcome(
        outcomes: &Outcomes,
        key: &str,
        waiter: Option<u64>,
        outcome: Result<String, String>,
    ) {
        let Some(id) = waiter else { return };
        if let Some((_, waiter)) = outcomes.remove_if(key, |_, waiter| waiter.id == id) {
            let _ = waiter.sender.send(outcome);
        }
    }

    /// Reads the status of the job recorded under the key.
    pub fn get_status(&self, worker_url: &str) -> Option<JobStatus> {
        self.status_map.get(worker_url).map(|entry| entry.clone())
    }

    /// Gets the host if it is still alive.
    pub fn host(&self) -> Option<Arc<H>> {
        self.host.upgrade()
    }

    /// Returns the claim token of an in-flight or deferred `CreateOnly` registration for `url`
    /// (or any in-flight registration when the job type reports no mode).
    pub fn active_registration_claim(&self, url: &str) -> Option<ClaimToken> {
        let active_token = self.status_map.get(url).and_then(|status| {
            (status.job_type == H::Job::REGISTRATION_TYPE
                && matches!(status.status.as_str(), "pending" | "processing"))
            .then(|| self.attempts.claim_tokens.get(url).map(|t| ClaimToken(*t)))
            .flatten()
        });
        if let Some(token) = active_token {
            let is_create_only = self
                .attempts
                .claim_records
                .get(&token)
                .is_none_or(|record| {
                    record
                        .registration_mode
                        .as_ref()
                        .is_none_or(|mode| matches!(mode, WorkerRegistrationMode::CreateOnly))
                });
            if is_create_only {
                return Some(token);
            }
        }
        self.kept.get(url).and_then(|slots| {
            let other = slots.other.as_ref()?;
            let is_create_only = other.job_type() == H::Job::REGISTRATION_TYPE
                && other
                    .registration_mode()
                    .is_none_or(|mode| matches!(mode, WorkerRegistrationMode::CreateOnly));
            is_create_only.then_some(slots.other_claim).flatten()
        })
    }

    /// Suppresses any terminal or provisional failure at or below `reservation.generation()`,
    /// keeping the floor in `failure_generations` only while an older attempt remains active.
    pub fn suppress_failures_for_reservation(&self, reservation: &Reservation) {
        let id = reservation.id().as_str();
        let generation = reservation.generation();
        let status_entry = self.status_map.entry(id.to_string());
        self.attempts
            .provisional_failures
            .remove_if(id, |_, (prov_gen, _)| *prov_gen <= generation);
        let min_active = self
            .attempts
            .active_reservations
            .get(id)
            .and_then(|active| active.iter().copied().min());
        if let Entry::Occupied(occupied) = status_entry {
            let remove_status = self
                .attempts
                .failure_generations
                .get(id)
                .is_none_or(|recorded| *recorded <= generation);
            if remove_status {
                occupied.remove();
            }
        }
        if min_active.is_some_and(|min| min < generation) {
            let mut recorded = self
                .attempts
                .failure_generations
                .entry(id.to_string())
                .or_insert(generation);
            if *recorded < generation {
                *recorded = generation;
            }
        } else {
            self.attempts
                .failure_generations
                .remove_if(id, |_, &recorded| {
                    recorded <= generation && min_active.is_none_or(|min| min >= recorded)
                });
        }
    }

    #[cfg(test)]
    fn claim_registration_mode(&self, token: ClaimToken) -> Option<WorkerRegistrationMode> {
        self.attempts
            .claim_records
            .get(&token)
            .and_then(|record| record.registration_mode.clone())
    }

    /// Returns the reservation bound to `token`, retained past completion until status TTL expiry.
    pub fn reservation_for_claim(&self, token: ClaimToken) -> Option<Reservation> {
        self.attempts
            .claim_records
            .get(&token)
            .and_then(|record| record.reservation.clone())
    }

    /// Records worker IDs published into the registry by the registration attempt owning `token`.
    pub fn record_published_workers(
        &self,
        token: ClaimToken,
        ids: impl IntoIterator<Item = WorkerId>,
    ) {
        self.attempts.record_published_workers(token, ids);
    }

    /// Returns a shared immutable removal-pin snapshot for workers published by `token` (O(1)).
    pub fn published_pins_for_claim(&self, token: ClaimToken) -> RemovalPinSnapshot {
        self.attempts
            .claim_records
            .get(&token)
            .map(|record| RemovalPinSnapshot(record.published_pins.clone()))
            .unwrap_or_default()
    }

    /// Returns a shared immutable removal-pin snapshot for workers published under `reservation`.
    pub fn published_pins_for_reservation(&self, reservation: &Reservation) -> RemovalPinSnapshot {
        let Some(token) = self
            .attempts
            .reservation_claims
            .get(reservation)
            .map(|t| *t)
        else {
            return RemovalPinSnapshot::default();
        };
        self.published_pins_for_claim(token)
    }

    /// Sets the cancel mark a job of this id reads when it starts.
    pub fn set_cancel_mark(&self, id: &WorkerId) {
        Self::set_mark_in(&self.cancelled_before_start, &self.mark_holders, id);
    }

    /// Takes back the mark one `DELETE` set for this id.
    pub fn clear_cancel_mark(&self, id: &WorkerId) {
        Self::clear_mark_in(&self.cancelled_before_start, &self.mark_holders, id);
    }

    /// Sets a claim-scoped cancel mark for an in-flight queue claim.
    pub fn set_claim_cancel_mark(&self, token: ClaimToken) {
        Self::set_mark_in(
            &self.attempts.claim_cancel_marks,
            &self.attempts.claim_mark_holders,
            &token,
        );
    }

    /// Takes back one claim-scoped cancel mark for an in-flight queue claim.
    pub fn clear_claim_cancel_mark(&self, token: ClaimToken) {
        Self::clear_mark_in(
            &self.attempts.claim_cancel_marks,
            &self.attempts.claim_mark_holders,
            &token,
        );
    }

    /// Sets a generation-scoped cancel mark for this reservation.
    pub fn set_reservation_cancel_mark(&self, reservation: &Reservation) {
        Self::set_mark_in(
            &self.attempts.reservation_cancel_marks,
            &self.attempts.reservation_mark_holders,
            reservation,
        );
    }

    /// Takes back one generation-scoped cancel mark for this reservation.
    pub fn clear_reservation_cancel_mark(&self, reservation: &Reservation) {
        Self::clear_mark_in(
            &self.attempts.reservation_cancel_marks,
            &self.attempts.reservation_mark_holders,
            reservation,
        );
    }

    fn set_mark_in<K: Eq + Hash + Clone>(marks: &DashSet<K>, holders: &DashMap<K, usize>, key: &K) {
        // A mark its job or the job's end took leaves its count behind.
        holders.retain(|held, _| marks.contains(held));
        // The set changes under the count's lock, here and in a take-back.
        let mut count = holders.entry(key.clone()).or_insert(0);
        *count = if marks.insert(key.clone()) {
            1
        } else {
            *count + 1
        };
    }

    fn clear_mark_in<K: Eq + Hash + Clone>(
        marks: &DashSet<K>,
        holders: &DashMap<K, usize>,
        key: &K,
    ) {
        if let Entry::Occupied(mut count) = holders.entry(key.clone()) {
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                marks.remove(key);
                count.remove();
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatcher hands owned queue handles to each spawned job task"
    )]
    async fn process_job(
        queued: Queued<H::Job>,
        host: Weak<H>,
        status_map: Arc<DashMap<String, JobStatus>>,
        outcomes: Outcomes,
        kept: Arc<DashMap<String, Kept<H::Job>>>,
        cancelled_before_start: Arc<DashSet<WorkerId>>,
        attempts: Arc<AttemptState>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let Queued {
            job,
            waiter,
            reservation,
            active_reservation,
            claim_token,
        } = queued;
        let job_type = job.job_type();
        let worker_url = job.key().to_string();

        Self::record_claimed_status(
            &status_map,
            &attempts.claim_tokens,
            &worker_url,
            job_type,
            claim_token,
            Some(JobStatus::processing(job_type, &worker_url)),
            false,
        );

        debug!(
            asker = job.asker().map(field::debug),
            "Processing job: type={}, worker={}",
            job_type,
            H::Job::shown_key(job_type, &worker_url)
        );

        // Release the slot immediately: long waits (e.g. 30-min worker health checks) must not hold
        // one or they starve the queue for all other job types.
        drop(permit);

        match host.upgrade() {
            Some(host) => {
                let result = Self::run_job(
                    &host,
                    &job,
                    reservation,
                    active_reservation,
                    claim_token,
                    &status_map,
                    &cancelled_before_start,
                    &attempts,
                )
                .await;
                Self::deliver_outcome(&outcomes, &worker_url, waiter, result);
                Self::run_kept(
                    &worker_url,
                    &host,
                    &status_map,
                    &kept,
                    &cancelled_before_start,
                    &attempts,
                )
                .await;
            }
            None => {
                drop(active_reservation);
                let error_msg = format!("{} dropped", H::NAME);
                Self::record_claimed_status(
                    &status_map,
                    &attempts.claim_tokens,
                    &worker_url,
                    job_type,
                    claim_token,
                    Some(JobStatus::failed(job_type, &worker_url, error_msg.clone())),
                    true,
                );
                attempts.finish_claim(claim_token);
                Self::deliver_outcome(&outcomes, &worker_url, waiter, Err(error_msg));
                error!(
                    "{} dropped, cannot process job: type={}, worker={}",
                    H::NAME,
                    job_type,
                    H::Job::shown_key(job_type, &worker_url)
                );
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared runner executes both queued and kept jobs with their attempt guards"
    )]
    async fn run_job(
        host: &Arc<H>,
        job: &H::Job,
        queued_reservation: Option<Reservation>,
        queued_active_reservation: Option<ActiveReservation>,
        claim_token: ClaimToken,
        status_map: &Arc<DashMap<String, JobStatus>>,
        cancelled_before_start: &DashSet<WorkerId>,
        attempts: &Arc<AttemptState>,
    ) -> Result<String, String> {
        let start = std::time::Instant::now();
        // Read the id first. The host can release it when the job fails.
        let (own_reservation, own_id) = Self::own_mark(host, job, queued_reservation);
        if let Some(res) = own_reservation.as_ref() {
            attempts.bind_reservation(claim_token, res);
        }
        let _active_reservation = queued_active_reservation.or_else(|| {
            own_reservation.as_ref().map(|res| {
                let guard =
                    ActiveReservation::acquire(res, Arc::clone(status_map), Arc::clone(attempts));
                attempts.clear_provisional_failures_below(res.id().as_str(), res.generation());
                guard
            })
        });
        let ended_by_delete = AtomicBool::new(false);
        let run = JobRun {
            cancelled_before_start,
            own_id: own_id.as_ref(),
            ended_by_delete: &ended_by_delete,
        };
        let reservation_run = ReservationRun {
            claim_token,
            reservation: own_reservation.as_ref(),
            attempts,
        };
        let result = host
            .execute_with_reservation(job, &run, &reservation_run)
            .await;
        let duration = start.elapsed();
        let same_id_superseded = !Self::handle_failure(
            host,
            job,
            own_reservation.as_ref(),
            claim_token,
            &run,
            &result,
            status_map,
            attempts,
        );
        if result.is_ok() {
            if let Some(res) = own_reservation.as_ref() {
                if status_map.contains_key(res.id().as_str())
                    || attempts.has_older_active(res.id().as_str(), res.generation())
                {
                    AttemptState::suppress_older_failures(
                        status_map,
                        &attempts.provisional_failures,
                        &attempts.failure_generations,
                        res.id().as_str(),
                        res.generation(),
                    );
                }
            }
        }
        Self::record_job_completion(
            job.job_type(),
            job.key(),
            duration,
            &result,
            status_map,
            Some((&attempts.claim_tokens, claim_token)),
        );
        attempts.finish_claim(claim_token);
        let claim_mark_removed = AttemptState::retire_mark(
            &attempts.claim_cancel_marks,
            &attempts.claim_mark_holders,
            &claim_token,
        );
        let res_mark_removed = own_reservation.as_ref().is_some_and(|res| {
            AttemptState::retire_mark(
                &attempts.reservation_cancel_marks,
                &attempts.reservation_mark_holders,
                res,
            )
        });
        if let Some(res) = own_reservation.as_ref() {
            Self::end_mark(
                status_map,
                &attempts.provisional_failures,
                &attempts.failure_generations,
                res.id(),
                claim_mark_removed || res_mark_removed,
                Some(res.generation()),
            );
        } else if claim_mark_removed {
            if let Some(id) = own_id.as_ref() {
                Self::end_mark(
                    status_map,
                    &attempts.provisional_failures,
                    &attempts.failure_generations,
                    id,
                    true,
                    None,
                );
            }
        }
        if !same_id_superseded {
            if let Some(id) = own_id {
                Self::end_mark(
                    status_map,
                    &attempts.provisional_failures,
                    &attempts.failure_generations,
                    &id,
                    cancelled_before_start.remove(&id).is_some(),
                    own_reservation.as_ref().map(Reservation::generation),
                );
            }
        }
        result
    }

    fn own_mark(
        host: &H,
        job: &H::Job,
        queued: Option<Reservation>,
    ) -> (Option<Reservation>, Option<WorkerId>) {
        let reservation = queued.or_else(|| host.mark_reservation(job));
        let id = reservation
            .as_ref()
            .map(|r| r.id().clone())
            .or_else(|| host.mark_id(job));
        (reservation, id)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Failure hook carries both attempt claim and reservation identity"
    )]
    fn handle_failure(
        host: &H,
        job: &H::Job,
        own_reservation: Option<&Reservation>,
        claim_token: ClaimToken,
        run: &JobRun<'_>,
        result: &Result<String, String>,
        status_map: &DashMap<String, JobStatus>,
        attempts: &AttemptState,
    ) -> bool {
        let Err(error) = result else {
            return true;
        };
        let mut kept_once = false;
        let mut keep_failure = |mode: FailureRecordMode| {
            if !kept_once {
                kept_once = true;
                Self::keep_own_failure(
                    status_map,
                    attempts,
                    run,
                    own_reservation,
                    claim_token,
                    mode,
                    job,
                    error,
                );
            }
        };
        let Some(reservation) = own_reservation else {
            keep_failure(FailureRecordMode::ReplaceOlderForUrl);
            host.failed_with_id(job, run.own_id);
            return true;
        };
        let not_superseded = host.failed_with_reservation(job, reservation, &mut keep_failure);
        if !not_superseded && !kept_once {
            Self::record_superseded_failure(
                host,
                job,
                reservation,
                claim_token,
                run,
                error,
                status_map,
                attempts,
            );
        }
        not_superseded
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Preserves a superseded failure provisionally until the successor is admitted or rolls back"
    )]
    fn record_superseded_failure(
        host: &H,
        job: &H::Job,
        reservation: &Reservation,
        claim_token: ClaimToken,
        run: &JobRun<'_>,
        error: &str,
        status_map: &DashMap<String, JobStatus>,
        attempts: &AttemptState,
    ) {
        let id = reservation.id();
        let generation = reservation.generation();
        let marked = run.cancelled_before_start.contains(id)
            || attempts.claim_cancel_marks.contains(&claim_token)
            || attempts.reservation_cancel_marks.contains(reservation);
        if run.ended_by_delete.load(Ordering::Relaxed) || marked {
            AttemptState::suppress_older_failures(
                status_map,
                &attempts.provisional_failures,
                &attempts.failure_generations,
                id.as_str(),
                generation,
            );
            return;
        }
        let status = JobStatus::failed(job.job_type(), job.key(), error.to_string());
        if !attempts.record_provisional_failure(id.as_str(), generation, status) {
            return;
        }
        // Re-check outside AttemptState locks in case an unsubmitted successor rolled back first.
        let current = host.mark_reservation(job);
        let still_superseded = current
            .as_ref()
            .is_some_and(|cur| cur.id() == id && cur.generation() > generation);
        if !still_superseded {
            let removed = attempts
                .provisional_failures
                .remove_if(id.as_str(), |_, (prov_gen, _)| *prov_gen == generation);
            if removed.is_some() {
                let mode = if current.is_some() {
                    FailureRecordMode::KeepOtherIdsForUrl
                } else {
                    FailureRecordMode::ReplaceOlderForUrl
                };
                Self::keep_own_failure(
                    status_map,
                    attempts,
                    run,
                    Some(reservation),
                    claim_token,
                    mode,
                    job,
                    error,
                );
            }
        }
    }

    /// Keeps the failure under the id before the host releases it, so a reader of the id meets no
    /// gap between pending and failed; a job a `DELETE` ended keeps none.
    #[expect(
        clippy::too_many_arguments,
        reason = "Records generation-guarded failure status with claim and reservation context"
    )]
    fn keep_own_failure(
        status_map: &DashMap<String, JobStatus>,
        attempts: &AttemptState,
        run: &JobRun<'_>,
        own_reservation: Option<&Reservation>,
        claim_token: ClaimToken,
        mode: FailureRecordMode,
        job: &H::Job,
        error: &str,
    ) {
        let Some(id) = run.own_id else { return };
        let own_generation = own_reservation.map(Reservation::generation);
        let marked = run.cancelled_before_start.contains(id)
            || attempts.claim_cancel_marks.contains(&claim_token)
            || own_reservation.is_some_and(|res| attempts.reservation_cancel_marks.contains(res));
        if run.ended_by_delete.load(Ordering::Relaxed) || marked {
            if let Some(generation) = own_generation {
                AttemptState::suppress_older_failures(
                    status_map,
                    &attempts.provisional_failures,
                    &attempts.failure_generations,
                    id.as_str(),
                    generation,
                );
            }
            return;
        }
        if let Some(generation) = own_generation {
            if attempts
                .failure_generations
                .get(id.as_str())
                .is_some_and(|recorded| *recorded >= generation)
            {
                return;
            }
        }
        let (job_type, worker_url) = (job.job_type(), job.key());
        if mode == FailureRecordMode::ReplaceOlderForUrl {
            status_map.retain(|key, kept| {
                let keep = key == worker_url
                    || key == id.as_str()
                    || kept.worker_url != worker_url
                    || own_generation.is_some_and(|generation| {
                        attempts
                            .failure_generations
                            .get(key)
                            .is_some_and(|recorded| *recorded >= generation)
                    });
                if !keep {
                    attempts.prune_failure_generation_if_unneeded(key);
                }
                keep
            });
        }
        let entry = status_map.entry(id.as_str().to_string());
        if let Some(generation) = own_generation {
            attempts
                .provisional_failures
                .remove_if(id.as_str(), |_, (prov_gen, _)| *prov_gen <= generation);
            if attempts
                .failure_generations
                .get(id.as_str())
                .is_some_and(|recorded| *recorded >= generation)
            {
                return;
            }
            attempts
                .failure_generations
                .insert(id.as_str().to_string(), generation);
        }
        entry.insert(JobStatus::failed(job_type, worker_url, error.to_string()));
    }

    /// A mark still set was set after the job's reads by a `DELETE` told it ended the registration,
    /// so the failure kept under the id goes with it when owned by this attempt.
    fn end_mark(
        status_map: &DashMap<String, JobStatus>,
        provisional_failures: &DashMap<String, (u64, JobStatus)>,
        failure_generations: &DashMap<String, u64>,
        id: &WorkerId,
        removed: bool,
        own_generation: Option<u64>,
    ) {
        if !removed {
            return;
        }
        match own_generation {
            Some(g) => AttemptState::suppress_older_failures(
                status_map,
                provisional_failures,
                failure_generations,
                id.as_str(),
                g,
            ),
            None => {
                status_map.remove(id.as_str());
            }
        }
    }

    fn record_job_completion(
        job_type: &'static str,
        worker_url: &str,
        _duration: Duration,
        result: &Result<String, String>,
        status_map: &DashMap<String, JobStatus>,
        claim: Option<(&DashMap<String, u64>, ClaimToken)>,
    ) {
        let status = match result {
            Ok(message) => {
                debug!(
                    "Completed job: type={}, worker={}, result={}",
                    job_type,
                    H::Job::shown_key(job_type, worker_url),
                    message
                );
                None
            }
            Err(error) => {
                warn!(
                    "Failed job: type={}, worker={}, error={}",
                    job_type,
                    H::Job::shown_key(job_type, worker_url),
                    error
                );
                Some(JobStatus::failed(job_type, worker_url, error.clone()))
            }
        };
        match claim {
            Some((tokens, token)) => {
                Self::record_claimed_status(
                    status_map, tokens, worker_url, job_type, token, status, true,
                );
            }
            None => Self::record_own_status(status_map, worker_url, job_type, status),
        }
    }

    #[cfg(feature = "test-util")]
    fn write_pending(
        status_map: &DashMap<String, JobStatus>,
        url: &str,
        job_type: &'static str,
        own_only: bool,
    ) {
        if own_only {
            Self::record_own_status(
                status_map,
                url,
                job_type,
                Some(JobStatus::pending(job_type, url)),
            );
        } else {
            status_map.insert(url.to_string(), JobStatus::pending(job_type, url));
        }
    }

    /// Updates or removes `status_map[url]` only while `token` still owns the queue claim.
    fn record_claimed_status(
        status_map: &DashMap<String, JobStatus>,
        claim_tokens: &DashMap<String, u64>,
        url: &str,
        job_type: &'static str,
        token: ClaimToken,
        status: Option<JobStatus>,
        release: bool,
    ) {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(mut e)
                if e.get().job_type == job_type
                    && claim_tokens.get(url).is_some_and(|t| *t == token.0) =>
            {
                if release {
                    claim_tokens.remove(url);
                }
                if let Some(s) = status {
                    e.insert(s);
                } else {
                    e.remove();
                }
            }
            _ if release => {
                claim_tokens.remove_if(url, |_, t| *t == token.0);
            }
            _ => {}
        }
    }

    /// Leaves the entry alone when it belongs to a job of another type, since the in-flight guards
    /// read that entry; `None` removes it.
    fn record_own_status(
        status_map: &DashMap<String, JobStatus>,
        url: &str,
        job_type: &'static str,
        status: Option<JobStatus>,
    ) {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(entry) if entry.get().job_type != job_type => {
                debug!(
                    "Job status of type={} for worker={} left to the {} job under the key",
                    job_type,
                    H::Job::shown_key(job_type, url),
                    entry.get().job_type
                );
            }
            Entry::Occupied(mut entry) => match status {
                Some(status) => {
                    entry.insert(status);
                }
                None => {
                    entry.remove();
                }
            },
            Entry::Vacant(entry) => {
                if let Some(status) = status {
                    entry.insert(status);
                }
            }
        }
    }

    /// Pending/processing entries are the reconciler's in-flight guard and must not expire, or
    /// every discovery pass resubmits duplicate jobs for workers mid-registration.
    fn status_expired(status: &JobStatus, now: u64, ttl: u64) -> bool {
        !matches!(status.status.as_str(), "pending" | "processing")
            && now.saturating_sub(status.timestamp) >= ttl
    }

    async fn cleanup_old_statuses(
        status_map: Weak<DashMap<String, JobStatus>>,
        attempts: Weak<AttemptState>,
    ) {
        const CLEANUP_INTERVAL: Duration = Duration::from_secs(60); // Run every minute
        const STATUS_TTL: u64 = 300; // 5 minutes in seconds

        loop {
            tokio::time::sleep(CLEANUP_INTERVAL).await;
            let (Some(status_map), Some(attempts)) = (status_map.upgrade(), attempts.upgrade())
            else {
                debug!("Job status cleanup stopped");
                return;
            };

            let now = AttemptState::now_unix_secs();

            status_map.retain(|key, value| {
                let keep = !Self::status_expired(value, now, STATUS_TTL);
                if !keep {
                    attempts.prune_failure_generation_if_unneeded(key);
                }
                keep
            });
            attempts.prune_expired_claims(now, STATUS_TTL);
            attempts.prune_expired_provisional_failures(now, STATUS_TTL);

            debug!(
                "Cleaned up old job statuses, remaining: {}",
                status_map.len()
            );
        }
    }
}
