use std::{
    collections::VecDeque,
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
use super::WorkerJobAsker;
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
}

/// Opaque token identifying one queue claim on a job key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClaimToken(u64);

/// How a failed job records its id-keyed failure status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureRecordMode {
    ReplaceOlderForUrl,
    InsertOnly,
}

/// Generation-scoped cancel marks available to a running job with a captured [`Reservation`].
pub struct ReservationRun<'a> {
    reservation: Option<&'a Reservation>,
    cancelled_before_start: &'a DashSet<Reservation>,
}

impl ReservationRun<'_> {
    pub fn take_cancel_mark(&self) -> bool {
        self.reservation
            .is_some_and(|res| self.cancelled_before_start.remove(res).is_some())
    }
}

/// The cancel marks available to a running job.
pub struct JobRun<'a> {
    pub cancelled_before_start: &'a DashSet<WorkerId>,
    pub own_id: Option<&'a WorkerId>,
    pub ended_by_delete: &'a AtomicBool,
}

struct AttemptState {
    claim_tokens: DashMap<String, u64>,
    next_claim_token: AtomicU64,
    failure_generations: DashMap<String, u64>,
    reservation_cancel_marks: DashSet<Reservation>,
}

impl Default for AttemptState {
    fn default() -> Self {
        Self {
            claim_tokens: DashMap::new(),
            next_claim_token: AtomicU64::new(1),
            failure_generations: DashMap::new(),
            reservation_cancel_marks: DashSet::new(),
        }
    }
}

impl AttemptState {
    fn claim(&self, url: &str) -> ClaimToken {
        let token = ClaimToken(self.next_claim_token.fetch_add(1, Ordering::Relaxed));
        self.claim_tokens.insert(url.to_string(), token.0);
        token
    }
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
    reservation_mark_holders: DashMap<Reservation, usize>,
}

struct Queued<J> {
    job: J,
    waiter: Option<u64>,
    reservation: Option<Reservation>,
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
    }

    impl<J> Default for Kept<J> {
        fn default() -> Self {
            Self {
                removals: VecDeque::new(),
                other: None,
            }
        }
    }

    impl<J: QueueJob> Kept<J> {
        pub(super) fn is_empty(&self) -> bool {
            self.removals.is_empty() && self.other.is_none()
        }

        pub(super) fn take_next(&mut self) -> Option<J> {
            self.removals.pop_front().or_else(|| self.other.take())
        }

        pub(super) fn place(&mut self, mut job: J, newer_wins: bool) {
            if job.is_removal() {
                for checked in 0..self.removals.len() {
                    let Some(held) = self.removals.pop_front() else {
                        break;
                    };
                    match J::merge_removals(held, job) {
                        Ok(merged) => {
                            self.removals.push_back(merged);
                            self.removals.rotate_right(checked + 1);
                            return;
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
            } else if newer_wins || self.other.is_none() {
                self.other = Some(job);
            }
        }
    }
}

/// Dropped before its slot is held, the claim takes its status entry back out and starts the turn
/// of jobs kept behind it, unless the submission was refused.
struct Claim<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    url: &'a str,
    job_type: &'static str,
    token: ClaimToken,
    held: bool,
    refused: bool,
}

impl<H: JobHost> Drop for Claim<'_, H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        JobQueue::<H>::record_claimed_status(
            &self.queue.status_map,
            &self.queue.attempts.claim_tokens,
            self.url,
            self.job_type,
            self.token,
            None,
            true,
        );
        if !self.refused {
            self.queue.start_kept_turn(self.job_type, self.url);
        }
    }
}

/// Dropped while its caller waits for a slot, the kept job goes back to the front of the kept jobs.
struct Taken<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    url: &'a str,
    job: Option<H::Job>,
}

impl<H: JobHost> Drop for Taken<'_, H> {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            let url = self.url.to_string();
            self.queue.kept.entry(url).or_default().place(job, false);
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
            reservation_mark_holders: DashMap::new(),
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
        )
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
        self.submit_inner(job, Some(token), None).await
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
                .map_or(ClaimToken(0), |t| ClaimToken(*t)),
            _ => ClaimToken(0),
        };
        self.submit_inner(job, Some(token), None).await
    }

    #[cfg(feature = "test-util")]
    fn claim(status_map: &DashMap<String, JobStatus>, url: &str, job_type: &'static str) -> bool {
        Self::claim_entry(status_map, None, url, job_type).is_some()
    }

    fn claim_entry(
        status_map: &DashMap<String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
    ) -> Option<ClaimToken> {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e)
                if e.get().job_type == job_type
                    && matches!(e.get().status.as_str(), "pending" | "processing") =>
            {
                None
            }
            entry => Some(Self::insert_claim(entry, attempts, url, job_type)),
        }
    }

    fn insert_claim(
        entry: Entry<'_, String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
    ) -> ClaimToken {
        let token = attempts.map_or(ClaimToken(0), |a| a.claim(url));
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
        ) else {
            return Ok(false);
        };
        self.submit_inner(job, Some(token), None)
            .await
            .map(|()| true)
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
            entry => Self::insert_claim(entry, Some(&self.attempts), &worker_url, job_type),
        };
        self.submit_inner(job, Some(token), None)
            .await
            .map(|()| true)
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
        ) {
            return self
                .submit_inner(job, Some(token), None)
                .await
                .map(|()| true);
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        Self::keep(&self.kept, &worker_url, job);
        let Some((next, token)) = Self::take_next_with(&self.kept, &worker_url, |next| {
            Self::claim_unless_in_flight_entry(
                &self.status_map,
                Some(&self.attempts),
                &worker_url,
                next.job_type(),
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
        let submission = pin!(self.submit_inner(next.clone(), Some(token), None));
        let mut taken = Taken {
            queue: self,
            url: &worker_url,
            job: Some(next),
        };
        let submitted = submission.await;
        taken.job = None;
        submitted.map(|()| own)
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

    fn keep(kept: &DashMap<String, Kept<H::Job>>, url: &str, job: H::Job) {
        kept.entry(url.to_string()).or_default().place(job, true);
    }

    /// Takes the next kept job and claims the URL under the same lock, so two runners cannot take
    /// jobs out of order.
    #[cfg(feature = "test-util")]
    fn take_next(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        claim: impl FnOnce(&H::Job) -> bool,
    ) -> Option<H::Job> {
        Self::take_next_with(kept, url, |job| claim(job).then_some(())).map(|(job, ())| job)
    }

    fn take_next_with<T>(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        claim: impl FnOnce(&H::Job) -> Option<T>,
    ) -> Option<(H::Job, T)> {
        let mut entry = kept.get_mut(url)?;
        let job = entry.take_next()?;
        let Some(token) = claim(&job) else {
            entry.place(job, false);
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
        attempts: &AttemptState,
    ) {
        while let Some((job, claim_token)) = Self::take_next_with(kept, worker_url, |next| {
            Self::claim_unless_in_flight_entry(
                status_map,
                Some(attempts),
                worker_url,
                next.job_type(),
            )
        }) {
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
        Self::claim_unless_in_flight_entry(status_map, None, url, job_type).is_some()
    }

    fn claim_unless_in_flight_entry(
        status_map: &DashMap<String, JobStatus>,
        attempts: Option<&AttemptState>,
        url: &str,
        job_type: &'static str,
    ) -> Option<ClaimToken> {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e) if matches!(e.get().status.as_str(), "pending" | "processing") => {
                None
            }
            entry => Some(Self::insert_claim(entry, attempts, url, job_type)),
        }
    }

    /// Submits a job without first claiming its key.
    pub async fn submit(&self, job: H::Job) -> Result<(), String> {
        self.submit_inner(job, None, None).await
    }

    async fn submit_inner(
        &self,
        job: H::Job,
        claimed: Option<ClaimToken>,
        waiter: Option<u64>,
    ) -> Result<(), String> {
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        // A plain submission builds no guard: built eagerly, it would drop at once and take another
        // job's same-type entry with it.
        let mut claim = claimed.map(|token| Claim {
            queue: self,
            url: &worker_url,
            job_type,
            token,
            held: false,
            refused: false,
        });
        let Some(host) = self.host() else {
            if let Some(claim) = claim.as_mut() {
                claim.refused = true;
            }
            return Err(format!("Job queue shutting down: {} dropped", H::NAME));
        };
        let reservation = host.mark_reservation(&job);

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
        let claim_token = match claimed {
            Some(token) => {
                Self::record_claimed_status(
                    &self.status_map,
                    &self.attempts.claim_tokens,
                    &worker_url,
                    job_type,
                    token,
                    Some(JobStatus::pending(job_type, &worker_url)),
                    false,
                );
                token
            }
            None => Self::insert_claim(
                self.status_map.entry(worker_url.clone()),
                Some(&self.attempts),
                &worker_url,
                job_type,
            ),
        };
        host.accepted(&job);
        permit.send(Queued {
            job,
            waiter,
            reservation,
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
        Ok(())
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

    /// Sets the cancel mark a job of this id reads when it starts.
    pub fn set_cancel_mark(&self, id: &WorkerId) {
        Self::set_mark_in(&self.cancelled_before_start, &self.mark_holders, id);
    }

    /// Takes back the mark one `DELETE` set for this id.
    pub fn clear_cancel_mark(&self, id: &WorkerId) {
        Self::clear_mark_in(&self.cancelled_before_start, &self.mark_holders, id);
    }

    /// Sets a generation-scoped cancel mark for this reservation.
    pub fn set_reservation_cancel_mark(&self, reservation: &Reservation) {
        Self::set_mark_in(
            &self.attempts.reservation_cancel_marks,
            &self.reservation_mark_holders,
            reservation,
        );
    }

    /// Takes back one generation-scoped cancel mark for this reservation.
    pub fn clear_reservation_cancel_mark(&self, reservation: &Reservation) {
        Self::clear_mark_in(
            &self.attempts.reservation_cancel_marks,
            &self.reservation_mark_holders,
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

    async fn run_job(
        host: &Arc<H>,
        job: &H::Job,
        queued_reservation: Option<Reservation>,
        claim_token: ClaimToken,
        status_map: &DashMap<String, JobStatus>,
        cancelled_before_start: &DashSet<WorkerId>,
        attempts: &AttemptState,
    ) -> Result<String, String> {
        let start = std::time::Instant::now();
        // Read the id first. The host can release it when the job fails.
        let (own_reservation, own_id) = Self::own_mark(host, job, queued_reservation);
        let ended_by_delete = AtomicBool::new(false);
        let run = JobRun {
            cancelled_before_start,
            own_id: own_id.as_ref(),
            ended_by_delete: &ended_by_delete,
        };
        let reservation_run = ReservationRun {
            reservation: own_reservation.as_ref(),
            cancelled_before_start: &attempts.reservation_cancel_marks,
        };
        let result = host
            .execute_with_reservation(job, &run, &reservation_run)
            .await;
        let duration = start.elapsed();
        let same_id_superseded = !Self::handle_failure(
            host,
            job,
            own_reservation.as_ref(),
            &run,
            &result,
            status_map,
            attempts,
        );
        Self::record_job_completion(
            job.job_type(),
            job.key(),
            duration,
            &result,
            status_map,
            Some((&attempts.claim_tokens, claim_token)),
        );
        if let Some(res) = own_reservation.as_ref() {
            Self::end_mark(
                status_map,
                &attempts.failure_generations,
                res.id(),
                attempts.reservation_cancel_marks.remove(res).is_some(),
                Some(res.generation()),
            );
        }
        if !same_id_superseded {
            if let Some(id) = own_id {
                Self::end_mark(
                    status_map,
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

    fn handle_failure(
        host: &H,
        job: &H::Job,
        own_reservation: Option<&Reservation>,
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
        host.failed_with_reservation(job, reservation, &mut keep_failure)
    }

    /// Keeps the failure under the id before the host releases it, so a reader of the id meets no
    /// gap between pending and failed; a job a `DELETE` ended keeps none.
    fn keep_own_failure(
        status_map: &DashMap<String, JobStatus>,
        attempts: &AttemptState,
        run: &JobRun<'_>,
        own_reservation: Option<&Reservation>,
        mode: FailureRecordMode,
        job: &H::Job,
        error: &str,
    ) {
        let Some(id) = run.own_id else { return };
        let marked = run.cancelled_before_start.contains(id)
            || own_reservation.is_some_and(|res| attempts.reservation_cancel_marks.contains(res));
        if run.ended_by_delete.load(Ordering::Relaxed) || marked {
            return;
        }
        let own_generation = own_reservation.map(Reservation::generation);
        if let Some(generation) = own_generation {
            if attempts
                .failure_generations
                .get(id.as_str())
                .is_some_and(|recorded| *recorded > generation)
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
                    attempts.failure_generations.remove(key);
                }
                keep
            });
        }
        let entry = status_map.entry(id.as_str().to_string());
        if let Some(generation) = own_generation {
            if attempts
                .failure_generations
                .get(id.as_str())
                .is_some_and(|recorded| *recorded > generation)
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
        failure_generations: &DashMap<String, u64>,
        id: &WorkerId,
        removed: bool,
        own_generation: Option<u64>,
    ) {
        if !removed {
            return;
        }
        let key = id.as_str();
        if let Entry::Occupied(entry) = status_map.entry(key.to_string()) {
            let owned = own_generation
                .is_none_or(|g| failure_generations.get(key).is_some_and(|r| *r == g));
            if owned {
                failure_generations.remove(key);
                entry.remove();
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

            let now = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            status_map.retain(|key, value| {
                let keep = !Self::status_expired(value, now, STATUS_TTL);
                if !keep {
                    attempts.failure_generations.remove(key);
                }
                keep
            });

            debug!(
                "Cleaned up old job statuses, remaining: {}",
                status_map.len()
            );
        }
    }
}
