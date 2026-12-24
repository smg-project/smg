use std::{
    collections::VecDeque,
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
use crate::{registry::WorkerId, worker::JobStatus};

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
    /// The id whose cancel mark the job owns, if any.
    fn mark_id(&self, _job: &Self::Job) -> Option<WorkerId> {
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
}

/// The cancel marks available to a running job.
pub struct JobRun<'a> {
    pub cancelled_before_start: &'a DashSet<WorkerId>,
    pub own_id: Option<&'a WorkerId>,
    pub ended_by_delete: &'a AtomicBool,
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
    active_registrations: Arc<DashMap<String, usize>>,
    concurrency_limit: Arc<Semaphore>,
    outcomes: Outcomes,
    next_waiter_id: AtomicU64,
    kept: Arc<DashMap<String, Kept<H::Job>>>,
    cancelled_before_start: Arc<DashSet<WorkerId>>,
    mark_holders: DashMap<WorkerId, usize>,
}

/// Counts one registration in flight for its URL until the guard drops: with the claim that was
/// never queued, or with the job at its end.
struct ActiveRegGuard {
    active_registrations: Arc<DashMap<String, usize>>,
    key: String,
}

impl ActiveRegGuard {
    fn acquire(active_registrations: &Arc<DashMap<String, usize>>, key: &str) -> Self {
        *active_registrations.entry(key.to_string()).or_insert(0) += 1;
        Self {
            active_registrations: Arc::clone(active_registrations),
            key: key.to_string(),
        }
    }
}

impl Drop for ActiveRegGuard {
    fn drop(&mut self) {
        let key = std::mem::take(&mut self.key);
        if let Entry::Occupied(mut count) = self.active_registrations.entry(key) {
            if *count.get() <= 1 {
                count.remove();
            } else {
                *count.get_mut() -= 1;
            }
        }
    }
}

struct Queued<J> {
    job: J,
    waiter: Option<u64>,
    reg_guard: Option<ActiveRegGuard>,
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

/// Holds a URL claim from [`JobQueue::claim_guard_if_idle`] until handed to
/// [`JobQueue::submit_guarded`]; dropped unused or before a slot is held, it releases the claim
/// and starts any jobs kept behind it unless submission was refused.
pub struct ClaimGuard<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    url: String,
    job_type: &'static str,
    reg_guard: Option<ActiveRegGuard>,
    held: bool,
    refused: bool,
}

impl<H: JobHost> Drop for ClaimGuard<'_, H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        drop(self.reg_guard.take());
        JobQueue::<H>::record_own_status(&self.queue.status_map, &self.url, self.job_type, None);
        if !self.refused {
            self.queue.start_kept_turn(self.job_type, &self.url);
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
        let active_registrations = Arc::new(DashMap::new());
        let concurrency_limit = Arc::new(Semaphore::new(config.max_concurrent_jobs));
        let outcomes: Outcomes = Arc::new(DashMap::new());
        let kept: Arc<DashMap<String, Kept<H::Job>>> = Arc::new(DashMap::new());
        let cancelled_before_start = Arc::new(DashSet::new());

        let queue = Arc::new(Self {
            tx,
            host: host.clone(),
            status_map: status_map.clone(),
            active_registrations: active_registrations.clone(),
            concurrency_limit: concurrency_limit.clone(),
            outcomes: outcomes.clone(),
            next_waiter_id: AtomicU64::new(1),
            kept: kept.clone(),
            cancelled_before_start: cancelled_before_start.clone(),
            mark_holders: DashMap::new(),
        });

        let host = host.clone();
        let status = status_map.clone();
        let active_regs = active_registrations.clone();
        let sem = concurrency_limit.clone();
        let waiters = outcomes.clone();
        let marks = cancelled_before_start.clone();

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
                let active_regs_clone = active_regs.clone();
                let waiters_clone = waiters.clone();
                let kept_clone = kept.clone();
                let marks_clone = marks.clone();

                #[expect(
                    clippy::disallowed_methods,
                    reason = "The dispatcher hands a permit to each task and the task releases it before running the job"
                )]
                tokio::spawn(async move {
                    Self::process_job(
                        queued,
                        host_clone,
                        status_clone,
                        active_regs_clone,
                        waiters_clone,
                        kept_clone,
                        marks_clone,
                        permit,
                    )
                    .await;
                });
            }

            debug!("Job dispatcher stopped");
        });

        let cleanup_status_map = Arc::downgrade(&status_map);
        #[expect(
            clippy::disallowed_methods,
            reason = "Status cleanup expires terminal records at regular intervals"
        )]
        tokio::spawn(async move {
            Self::cleanup_old_statuses(cleanup_status_map).await;
        });

        queue
    }

    /// Returns the number of queued jobs and the number of free dispatcher permits.
    pub fn get_load_info(&self) -> (usize, usize) {
        let queue_depth = self.tx.max_capacity() - self.tx.capacity();
        let available_permits = self.concurrency_limit.available_permits();
        (queue_depth, available_permits)
    }

    fn claim_guard(
        &self,
        url: &str,
        guard_type: Option<&'static str>,
        job_type: &'static str,
    ) -> Option<ClaimGuard<'_, H>> {
        let reg_guard = Self::claim_entry(
            &self.status_map,
            &self.active_registrations,
            url,
            guard_type,
            job_type,
        )?;
        Some(ClaimGuard {
            queue: self,
            url: url.to_string(),
            job_type,
            reg_guard,
            held: false,
            refused: false,
        })
    }

    /// Only the caller that holds the claim can prepare the job and pass it to
    /// [`Self::submit_claimed`]. A registration claimed here counts as in flight once it is
    /// queued; [`Self::claim_guard_if_idle`] counts it from the claim.
    pub fn claim_if_idle(&self, job: &H::Job) -> bool {
        let Some(mut claim) = self.claim_guard_if_idle(job) else {
            return false;
        };
        claim.held = true;
        true
    }

    /// Claims the job's URL when idle for its type and returns an RAII [`ClaimGuard`] to pass to
    /// [`Self::submit_guarded`].
    pub fn claim_guard_if_idle(&self, job: &H::Job) -> Option<ClaimGuard<'_, H>> {
        self.claim_guard(job.key(), Some(job.job_type()), job.job_type())
    }

    /// Submit a job whose URL the caller claimed with [`Self::claim_if_idle`].
    /// A submission refused or dropped before it holds a slot owns no job, so
    /// its claim goes with it (`submit_inner`'s hold on the entry).
    pub async fn submit_claimed(&self, job: H::Job) -> Result<(), String> {
        let claim = ClaimGuard {
            queue: self,
            url: job.key().to_string(),
            job_type: job.job_type(),
            reg_guard: None,
            held: false,
            refused: false,
        };
        self.submit_inner(job, Some(claim), None).await
    }

    /// Submits a job claimed with [`Self::claim_guard_if_idle`]. The returned future owns the
    /// guard from the call on, so dropping it, polled or not, releases the claim.
    pub async fn submit_guarded(
        &self,
        job: H::Job,
        claim: ClaimGuard<'_, H>,
    ) -> Result<(), String> {
        debug_assert!(
            std::ptr::eq(claim.queue, self)
                && claim.url == job.key()
                && claim.job_type == job.job_type(),
            "a claim is submitted to its own queue with the job it was taken for"
        );
        self.submit_inner(job, Some(claim), None).await
    }

    /// Whether a registration job is claimed, queued, or running for `key`.
    pub fn has_registration_in_flight(&self, key: &str) -> bool {
        self.active_registrations.contains_key(key)
    }

    /// Claims the URL's entry for a job of `job_type` unless a job of `guard_type` (of any type
    /// for `None`) is in flight there. A registration's entry can be overwritten by a plain
    /// submission and go with that job's end, so a claim guarded on registrations or on any job
    /// also yields to a counted registration. The claim of a registration comes back with its
    /// count.
    fn claim_entry(
        status_map: &DashMap<String, JobStatus>,
        active_registrations: &Arc<DashMap<String, usize>>,
        url: &str,
        guard_type: Option<&'static str>,
        job_type: &'static str,
    ) -> Option<Option<ActiveRegGuard>> {
        let entry = match status_map.entry(url.to_string()) {
            Entry::Occupied(e)
                if matches!(e.get().status.as_str(), "pending" | "processing")
                    && guard_type.is_none_or(|guarded| e.get().job_type == guarded) =>
            {
                return None;
            }
            entry => entry,
        };
        if guard_type.is_none_or(|guarded| guarded == H::Job::REGISTRATION_TYPE)
            && active_registrations.contains_key(url)
        {
            return None;
        }
        let reg_guard = (job_type == H::Job::REGISTRATION_TYPE)
            .then(|| ActiveRegGuard::acquire(active_registrations, url));
        entry.insert(JobStatus::pending(job_type, url));
        Some(reg_guard)
    }

    /// `Ok(false)` when a job of any type is in flight; the caller's next occasion submits again.
    pub async fn submit_unless_in_flight(&self, job: H::Job) -> Result<bool, String> {
        let Some(claim) = self.claim_guard(job.key(), None, job.job_type()) else {
            return Ok(false);
        };
        self.submit_inner(job, Some(claim), None)
            .await
            .map(|()| true)
    }

    /// `Ok(false)` when a registration holds the URL; any other entry (another type's, or an ended
    /// job's) is taken.
    pub async fn submit_unless_registering(&self, job: H::Job) -> Result<bool, String> {
        let Some(claim) =
            self.claim_guard(job.key(), Some(H::Job::REGISTRATION_TYPE), job.job_type())
        else {
            return Ok(false);
        };
        self.submit_inner(job, Some(claim), None)
            .await
            .map(|()| true)
    }

    /// Returns `Ok(true)` when it submits from the same group it kept; non-removals share a group
    /// and removals are grouped by asker.
    pub async fn submit_or_defer(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        if let Some(claim) = self.claim_guard(&worker_url, None, job.job_type()) {
            return self
                .submit_inner(job, Some(claim), None)
                .await
                .map(|()| true);
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        Self::keep(&self.kept, &worker_url, job);
        let mut taken_claim = None;
        let Some(next) = Self::take_next(&self.kept, &worker_url, |next| {
            taken_claim = self.claim_guard(&worker_url, None, next.job_type());
            taken_claim.is_some()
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
        let submission = pin!(self.submit_inner(next.clone(), taken_claim, None));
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
        let active_registrations = self.active_registrations.clone();
        let kept = self.kept.clone();
        let marks = self.cancelled_before_start.clone();
        // Like a job's task, this one is not waited for at shutdown.
        runtime.spawn(async move {
            if let Some(host) = host.upgrade() {
                Self::run_kept(
                    &url,
                    &host,
                    &status_map,
                    &active_registrations,
                    &kept,
                    &marks,
                )
                .await;
            }
        });
    }

    fn keep(kept: &DashMap<String, Kept<H::Job>>, url: &str, job: H::Job) {
        kept.entry(url.to_string()).or_default().place(job, true);
    }

    /// Takes the next kept job and claims the URL under the same lock, so two runners cannot take
    /// jobs out of order.
    fn take_next(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        claim: impl FnOnce(&H::Job) -> bool,
    ) -> Option<H::Job> {
        let mut entry = kept.get_mut(url)?;
        let job = entry.take_next()?;
        if !claim(&job) {
            entry.place(job, false);
            return None;
        }
        let emptied = entry.is_empty();
        drop(entry);
        if emptied {
            kept.remove_if(url, |_, slots| slots.is_empty());
        }
        Some(job)
    }

    async fn run_kept(
        worker_url: &str,
        host: &Arc<H>,
        status_map: &Arc<DashMap<String, JobStatus>>,
        active_registrations: &Arc<DashMap<String, usize>>,
        kept: &DashMap<String, Kept<H::Job>>,
        cancelled_before_start: &DashSet<WorkerId>,
    ) {
        let mut reg_guard = None;
        while let Some(job) = Self::take_next(kept, worker_url, |next| {
            let claimed = Self::claim_entry(
                status_map,
                active_registrations,
                worker_url,
                None,
                next.job_type(),
            );
            let admitted = claimed.is_some();
            reg_guard = claimed.flatten();
            admitted
        }) {
            let job_type = job.job_type();
            debug!(
                asker = job.asker().map(field::debug),
                "Running the {} job kept for worker={} while another job held the URL",
                job_type,
                H::Job::shown_key(job_type, worker_url)
            );
            Self::record_own_status(
                status_map,
                worker_url,
                job_type,
                Some(JobStatus::processing(job_type, worker_url)),
            );
            let start = std::time::Instant::now();
            let own_id = host.mark_id(&job);
            let ended_by_delete = AtomicBool::new(false);
            let run = JobRun {
                cancelled_before_start,
                own_id: own_id.as_ref(),
                ended_by_delete: &ended_by_delete,
            };
            let result = host.execute(&job, &run).await;
            if let (Some(id), Err(error)) = (&own_id, &result) {
                Self::keep_own_failure(
                    status_map,
                    cancelled_before_start,
                    id,
                    ended_by_delete.load(Ordering::Relaxed),
                    job_type,
                    worker_url,
                    error,
                );
            }
            if result.is_err() {
                host.failed_with_id(&job, own_id.as_ref());
            }
            // As in `process_job`: after the failure hook, before completion clears the status.
            drop(reg_guard.take());
            Self::record_job_completion(job_type, worker_url, start.elapsed(), &result, status_map);
            if let Some(id) = own_id {
                Self::end_mark(status_map, cancelled_before_start, &id);
            }
        }
    }

    /// Submits a job without first claiming its key.
    pub async fn submit(&self, job: H::Job) -> Result<(), String> {
        self.submit_inner(job, None, None).await
    }

    async fn submit_inner(
        &self,
        job: H::Job,
        mut claim: Option<ClaimGuard<'_, H>>,
        waiter: Option<u64>,
    ) -> Result<(), String> {
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        let claimed = claim.is_some();
        let Some(host) = self.host() else {
            if let Some(claim) = claim.as_mut() {
                claim.refused = true;
            }
            return Err(format!("Job queue shutting down: {} dropped", H::NAME));
        };

        // Nothing is recorded before a slot is held: the wait for one can be cancelled with the
        // caller; from the slot on, the hand-over is synchronous and cannot fail.
        let Ok(permit) = self.tx.reserve().await else {
            // The channel refuses a slot only once its receiver is gone.
            if let Some(claim) = claim.as_mut() {
                claim.refused = true;
            }
            return Err("Job queue closed: its dispatcher stopped".to_string());
        };

        let mut reg_guard = None;
        if let Some(claim) = claim.as_mut() {
            claim.held = true;
            reg_guard = claim.reg_guard.take();
        }
        // A registration that came without a counted claim counts from its slot on.
        if reg_guard.is_none() && job_type == H::Job::REGISTRATION_TYPE {
            reg_guard = Some(ActiveRegGuard::acquire(
                &self.active_registrations,
                &worker_url,
            ));
        }
        Self::write_pending(&self.status_map, &worker_url, job_type, claimed);
        host.accepted(&job);
        permit.send(Queued {
            job,
            waiter,
            reg_guard,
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
        let marks = &self.cancelled_before_start;
        // A mark its job or the job's end took leaves its count behind.
        self.mark_holders.retain(|held, _| marks.contains(held));
        // The set changes under the count's lock, here and in a take-back.
        let mut count = self.mark_holders.entry(id.clone()).or_insert(0);
        *count = if marks.insert(id.clone()) {
            1
        } else {
            *count + 1
        };
    }

    /// Takes back the mark one `DELETE` set for this id.
    pub fn clear_cancel_mark(&self, id: &WorkerId) {
        self.take_back_cancel_mark(id);
    }

    /// As [`Self::clear_cancel_mark`]; `false` when the job, or the job's end, had taken the mark.
    pub fn take_back_cancel_mark(&self, id: &WorkerId) -> bool {
        let Entry::Occupied(mut count) = self.mark_holders.entry(id.clone()) else {
            return false;
        };
        *count.get_mut() -= 1;
        if *count.get() > 0 {
            return self.cancelled_before_start.contains(id);
        }
        let stood = self.cancelled_before_start.remove(id).is_some();
        count.remove();
        stood
    }

    /// Drops the cancel mark and every holder's count for an id whose job was never queued; a
    /// queued job reads its mark when it starts.
    pub fn retire_cancel_mark(&self, id: &WorkerId) {
        let holders = self.mark_holders.entry(id.clone());
        self.cancelled_before_start.remove(id);
        if let Entry::Occupied(count) = holders {
            count.remove();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs one dispatched job with the queue's shared state handles"
    )]
    async fn process_job(
        queued: Queued<H::Job>,
        host: Weak<H>,
        status_map: Arc<DashMap<String, JobStatus>>,
        active_registrations: Arc<DashMap<String, usize>>,
        outcomes: Outcomes,
        kept: Arc<DashMap<String, Kept<H::Job>>>,
        cancelled_before_start: Arc<DashSet<WorkerId>>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let Queued {
            job,
            waiter,
            reg_guard,
        } = queued;
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        let start = std::time::Instant::now();

        Self::record_own_status(
            &status_map,
            &worker_url,
            job_type,
            Some(JobStatus::processing(job_type, &worker_url)),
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
                // Read the id first. The host can release it when the job fails.
                let own_id = host.mark_id(&job);
                let ended_by_delete = AtomicBool::new(false);
                let run = JobRun {
                    cancelled_before_start: &cancelled_before_start,
                    own_id: own_id.as_ref(),
                    ended_by_delete: &ended_by_delete,
                };
                let result = host.execute(&job, &run).await;
                let duration = start.elapsed();
                if let (Some(id), Err(error)) = (&own_id, &result) {
                    Self::keep_own_failure(
                        &status_map,
                        &cancelled_before_start,
                        id,
                        ended_by_delete.load(Ordering::Relaxed),
                        job_type,
                        &worker_url,
                        error,
                    );
                }
                if result.is_err() {
                    host.failed_with_id(&job, own_id.as_ref());
                }
                // After the host's failure hook, which releases the id a retry would be handed;
                // before completion clears the status and ends the mark, so no `DELETE` sees the
                // count once `GET` shows completion and any mark set before is taken by `end_mark`.
                drop(reg_guard);
                Self::record_job_completion(job_type, &worker_url, duration, &result, &status_map);
                if let Some(id) = own_id {
                    Self::end_mark(&status_map, &cancelled_before_start, &id);
                }
                Self::deliver_outcome(&outcomes, &worker_url, waiter, result);
                Self::run_kept(
                    &worker_url,
                    &host,
                    &status_map,
                    &active_registrations,
                    &kept,
                    &cancelled_before_start,
                )
                .await;
            }
            None => {
                let error_msg = format!("{} dropped", H::NAME);
                drop(reg_guard);
                status_map.insert(
                    worker_url.clone(),
                    JobStatus::failed(job_type, &worker_url, error_msg.clone()),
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

    /// Keeps the failure under the id before the host releases it, so a reader of the id meets no
    /// gap between pending and failed; a job a `DELETE` ended keeps none.
    fn keep_own_failure(
        status_map: &DashMap<String, JobStatus>,
        marks: &DashSet<WorkerId>,
        id: &WorkerId,
        ended_by_delete: bool,
        job_type: &'static str,
        worker_url: &str,
        error: &str,
    ) {
        if !ended_by_delete && !marks.contains(id) {
            status_map.retain(|key, kept| key == worker_url || kept.worker_url != worker_url);
            status_map.insert(
                id.as_str().to_string(),
                JobStatus::failed(job_type, worker_url, error.to_string()),
            );
        }
    }

    /// A mark still set was set after the job's reads by a `DELETE` told it ended the registration,
    /// so the failure kept under the id goes with it.
    fn end_mark(status_map: &DashMap<String, JobStatus>, marks: &DashSet<WorkerId>, id: &WorkerId) {
        if marks.remove(id).is_some() {
            status_map.remove(id.as_str());
        }
    }

    fn record_job_completion(
        job_type: &'static str,
        worker_url: &str,
        _duration: Duration,
        result: &Result<String, String>,
        status_map: &Arc<DashMap<String, JobStatus>>,
    ) {
        match result {
            Ok(message) => {
                Self::record_own_status(status_map, worker_url, job_type, None);
                debug!(
                    "Completed job: type={}, worker={}, result={}",
                    job_type,
                    H::Job::shown_key(job_type, worker_url),
                    message
                );
            }
            Err(error) => {
                Self::record_own_status(
                    status_map,
                    worker_url,
                    job_type,
                    Some(JobStatus::failed(job_type, worker_url, error.clone())),
                );
                warn!(
                    "Failed job: type={}, worker={}, error={}",
                    job_type,
                    H::Job::shown_key(job_type, worker_url),
                    error
                );
            }
        }
    }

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

    async fn cleanup_old_statuses(status_map: Weak<DashMap<String, JobStatus>>) {
        const CLEANUP_INTERVAL: Duration = Duration::from_secs(60); // Run every minute
        const STATUS_TTL: u64 = 300; // 5 minutes in seconds

        loop {
            tokio::time::sleep(CLEANUP_INTERVAL).await;
            let Some(status_map) = status_map.upgrade() else {
                debug!("Job status cleanup stopped");
                return;
            };

            let now = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            status_map.retain(|_key, value| !Self::status_expired(value, now, STATUS_TTL));

            debug!(
                "Cleaned up old job statuses, remaining: {}",
                status_map.len()
            );
        }
    }
}
