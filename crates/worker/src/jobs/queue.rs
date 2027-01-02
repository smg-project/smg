use std::{
    collections::{HashSet, VecDeque},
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
use crate::{registry::WorkerId, sync_barrier::SyncWeak, worker::JobStatus};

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
    /// Runs the job to its end with its registration admission id when the job is a registration.
    async fn execute_with_admission(
        self: &Arc<Self>,
        job: &Self::Job,
        run: &JobRun<'_>,
        _admission_id: Option<u64>,
    ) -> Result<String, String> {
        self.execute(job, run).await
    }
    /// The id whose cancel mark the job owns, if any.
    fn mark_id(&self, _job: &Self::Job) -> Option<WorkerId> {
        None
    }
    /// Called after a dispatcher slot is held, just before the job is sent.
    fn accepted(&self, _job: &Self::Job) {}
    /// Called on failure before the job's status turns terminal.
    fn failed(&self, _job: &Self::Job) {}
    /// Called on failure before the job's status turns terminal, with [`Self::mark_id`]'s id. Also
    /// for a job of [`JobQueue::submit_claimed`] that ends before its slot, if it has such an id.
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

static NEXT_REGISTRATION_ADMISSION: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct ActiveKey {
    admissions: HashSet<u64>,
    unclaimed: Option<u64>,
}

type ActiveRegistrations = DashMap<String, ActiveKey>;

fn admit_registration(
    active_registrations: &ActiveRegistrations,
    key: &str,
    store_unclaimed: bool,
) -> u64 {
    let id = NEXT_REGISTRATION_ADMISSION.fetch_add(1, Ordering::Relaxed);
    let mut active = active_registrations.entry(key.to_string()).or_default();
    active.admissions.insert(id);
    if store_unclaimed {
        debug_assert!(
            active.unclaimed.is_none(),
            "a claimed registration must not overwrite an unclaimed admission"
        );
        active.unclaimed = Some(id);
    }
    id
}

/// Queues jobs for a host and tracks their status and outcomes.
pub struct JobQueue<H: JobHost> {
    this: SyncWeak<Self>,
    tx: mpsc::Sender<Queued<H>>,
    host: SyncWeak<H>,
    status_map: Arc<DashMap<String, JobStatus>>,
    active_registrations: Arc<ActiveRegistrations>,
    concurrency_limit: Arc<Semaphore>,
    outcomes: Outcomes,
    next_waiter_id: AtomicU64,
    kept: Arc<DashMap<String, Kept<H::Job>>>,
    cancelled_before_start: Arc<DashSet<WorkerId>>,
    /// How many `DELETE`s hold each mark, and whether one that took it back was accepted.
    mark_holders: DashMap<WorkerId, (usize, bool)>,
}

/// Counts one registration in flight for its URL until dropped with its unused claim or the job's
/// last status update.
struct ActiveRegGuard {
    active_registrations: Arc<ActiveRegistrations>,
    key: String,
    id: u64,
}

impl ActiveRegGuard {
    fn acquire(active_registrations: &Arc<ActiveRegistrations>, key: &str) -> Self {
        let id = admit_registration(active_registrations, key, false);
        Self {
            active_registrations: Arc::clone(active_registrations),
            key: key.to_string(),
            id,
        }
    }

    /// Takes over the admission that [`JobQueue::place_claim`] placed. [`JobQueue::holds`] refuses
    /// a registration's claim while another registration is counted, so the one left unclaimed is
    /// this claim's; `None` would leave it counted for good.
    fn of_claim(active_registrations: &Arc<ActiveRegistrations>, key: &str) -> Option<Self> {
        let id = active_registrations
            .get_mut(key)
            .and_then(|mut active| active.unclaimed.take());
        debug_assert!(
            id.is_some(),
            "a claimed registration finds its admission unclaimed"
        );
        let id = id?;
        Some(Self {
            active_registrations: Arc::clone(active_registrations),
            key: key.to_string(),
            id,
        })
    }
}

impl Drop for ActiveRegGuard {
    fn drop(&mut self) {
        let key = std::mem::take(&mut self.key);
        if let Entry::Occupied(mut active) = self.active_registrations.entry(key) {
            let entry = active.get_mut();
            entry.admissions.remove(&self.id);
            if entry.admissions.is_empty() {
                active.remove();
            }
        }
    }
}

#[derive(Clone)]
struct StatusMaps {
    status_map: Arc<DashMap<String, JobStatus>>,
    active_registrations: Arc<ActiveRegistrations>,
}

struct Queued<H: JobHost> {
    job: H::Job,
    held: HeldCount<H>,
    waiter: Option<WaiterSlot>,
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

    /// Removes a waiter when its caller leaves [`JobQueue::submit_and_wait`] or its queued job
    /// ends without delivering an outcome.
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
    count: Option<ActiveRegGuard>,
    held: bool,
    refused: bool,
}

impl<H: JobHost> Drop for Claim<'_, H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        JobQueue::<H>::record_own_status(
            &self.queue.status_map,
            self.url,
            self.job_type,
            None,
            self.count.take(),
        );
        if !self.refused {
            self.queue.start_kept_turn(self.job_type, self.url, None);
        }
    }
}

/// Dropped before its slot is held, a claimed job ends as a failed one does: the host takes back the
/// id that the job had when it was submitted, and the id's cancel marks go.
struct Unsent<'a, H: JobHost> {
    queue: &'a JobQueue<H>,
    own: Option<(H::Job, WorkerId)>,
}

impl<H: JobHost> Drop for Unsent<'_, H> {
    fn drop(&mut self) {
        let queue = self.queue;
        if let (Some((job, id)), Some(host)) = (self.own.take(), queue.host()) {
            host.failed_with_id(&job, Some(&id));
            JobQueue::<H>::end_mark(&queue.status_map, &queue.cancelled_before_start, &id);
        }
    }
}

/// The count of a running registration. A panic leaves the registration's id reserved, and a
/// removal pinned to it would take out the worker of the next one. So the count passes to a turn: a
/// removal that it kept back, answered before a registration came, runs before that one gets the
/// URL. If another job holds the URL, the count goes, and the kept jobs run after that job.
struct HeldCount<H: JobHost> {
    queue: SyncWeak<JobQueue<H>>,
    count: Option<ActiveRegGuard>,
}

impl<H: JobHost> Drop for HeldCount<H> {
    fn drop(&mut self) {
        let count = self.count.take().filter(|_| std::thread::panicking());
        if let (Some(count), Some(queue)) = (count, self.queue.upgrade()) {
            let url = count.key.clone();
            queue.start_kept_turn(H::Job::REGISTRATION_TYPE, &url, Some(count));
        }
    }
}

/// Dropped while its caller waits for a slot, the kept job goes back to the front of the kept jobs.
struct Taken<'a, H: JobHost, F: FnOnce()> {
    queue: &'a JobQueue<H>,
    url: &'a str,
    restore: Option<(H::Job, F)>,
}

impl<H: JobHost, F: FnOnce()> Drop for Taken<'_, H, F> {
    fn drop(&mut self) {
        if let Some((job, on_requeue)) = self.restore.take() {
            let url = self.url.to_string();
            self.queue.kept.entry(url).or_default().place(job, false);
            on_requeue();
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

        let queue = Arc::new_cyclic(|this| Self {
            this: SyncWeak::from_weak(this.clone()),
            tx,
            host: SyncWeak::from_weak(host.clone()),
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
        let maps = StatusMaps {
            status_map: status_map.clone(),
            active_registrations,
        };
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
                let maps_clone = maps.clone();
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
                        maps_clone,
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

    /// Only the caller that holds the claim can prepare the job and pass it to
    /// [`Self::submit_claimed`]. A registration counts as in flight from here on, and a claim that
    /// is never submitted holds the URL for good. A cancel mark already set for the job's
    /// [`JobHost::mark_id`] is dropped: it was set for another job, which never took it.
    pub fn claim_if_idle(&self, job: &H::Job) -> bool {
        let job_type = job.job_type();
        let own_id = self.host().and_then(|host| host.mark_id(job));
        let entry = self.status_map.entry(job.key().to_string());
        if Self::holds(&entry, &self.active_registrations, 0, Some(job_type)) {
            return false;
        }
        // Under the entry's lock: a `DELETE` that sees the claim can mark this job.
        if let Some(id) = own_id {
            self.cancelled_before_start.remove(&id);
        }
        Self::place_claim(entry, &self.active_registrations, job_type);
        true
    }

    /// Submit a job whose URL the caller claimed with [`Self::claim_if_idle`].
    /// A submission refused or dropped before it holds a slot owns no job, so
    /// its claim goes with it (`submit_inner`'s hold on the entry).
    pub async fn submit_claimed(&self, job: H::Job) -> Result<(), String> {
        let own_id = self.host().and_then(|host| host.mark_id(&job));
        let own = own_id.map(|id| (job.clone(), id));
        // Declared before the guard, so in a dropped wait the claim frees the URL after the id that
        // the job held is given back. A refusal frees it first: the queue takes no retry.
        let submission = pin!(self.submit_inner(job, true, None));
        let mut unsent = Unsent { queue: self, own };
        submission.await?;
        unsent.own = None;
        Ok(())
    }

    /// Whether a registration is in flight for `key`: from its claim, or from its queue slot when
    /// it was submitted without one, to its end.
    pub fn has_registration_in_flight(&self, key: &str) -> bool {
        self.active_registrations.contains_key(key)
    }

    /// Admission ids of the registrations currently in flight for `key`.
    pub fn active_registration_ids(&self, key: &str) -> Vec<u64> {
        self.active_registrations
            .get(key)
            .map(|active| active.admissions.iter().copied().collect())
            .unwrap_or_default()
    }

    fn claim(&self, url: &str, guard_type: Option<&'static str>, job_type: &'static str) -> bool {
        let counts = &self.active_registrations;
        Self::claim_entry(&self.status_map, counts, 0, url, guard_type, job_type)
    }

    /// Whether a job of any type is in flight for `url`. [`DashMap::entry`] locks an absent entry
    /// too: read apart, the two maps can both miss a registration that takes its slot meanwhile.
    pub(super) fn any_in_flight(&self, url: &str) -> bool {
        let entry = self.status_map.entry(url.to_string());
        Self::holds(&entry, &self.active_registrations, 0, None)
    }

    /// Whether a job of `guard_type` (of any type for `None`) is in flight at the locked `entry`; a
    /// registration counted beside the caller's `own` is, whatever the entry says.
    fn holds(
        entry: &Entry<'_, String, JobStatus>,
        active_registrations: &ActiveRegistrations,
        own: usize,
        guard_type: Option<&'static str>,
    ) -> bool {
        let by_entry = matches!(entry, Entry::Occupied(e)
            if matches!(e.get().status.as_str(), "pending" | "processing")
                && guard_type.is_none_or(|guarded| e.get().job_type == guarded));
        by_entry
            || (guard_type.is_none_or(|guarded| guarded == H::Job::REGISTRATION_TYPE)
                && active_registrations
                    .get(entry.key())
                    .is_some_and(|active| active.admissions.len() > own))
    }

    /// Claims the URL's entry for a job of `job_type` unless [`Self::holds`] finds one of
    /// `guard_type` there.
    fn claim_entry(
        status_map: &DashMap<String, JobStatus>,
        active_registrations: &ActiveRegistrations,
        own: usize,
        url: &str,
        guard_type: Option<&'static str>,
        job_type: &'static str,
    ) -> bool {
        let entry = status_map.entry(url.to_string());
        if Self::holds(&entry, active_registrations, own, guard_type) {
            return false;
        }
        Self::place_claim(entry, active_registrations, job_type);
        true
    }

    /// A registration counts from here on; its submission takes the count over.
    fn place_claim(
        entry: Entry<'_, String, JobStatus>,
        active_registrations: &ActiveRegistrations,
        job_type: &'static str,
    ) {
        let url = entry.key().clone();
        if job_type == H::Job::REGISTRATION_TYPE {
            admit_registration(active_registrations, &url, true);
        }
        entry.insert(JobStatus::pending(job_type, &url));
    }

    /// `Ok(false)` when a job of any type is in flight; the caller's next occasion submits again.
    pub async fn submit_unless_in_flight(&self, job: H::Job) -> Result<bool, String> {
        if !self.claim(job.key(), None, job.job_type()) {
            return Ok(false);
        }
        self.submit_inner(job, true, None).await.map(|()| true)
    }

    /// `Ok(false)` when a registration holds the URL; any other entry (another type's, or an ended
    /// job's) is taken.
    pub async fn submit_unless_registering(&self, job: H::Job) -> Result<bool, String> {
        let guard_type = Some(H::Job::REGISTRATION_TYPE);
        if !self.claim(job.key(), guard_type, job.job_type()) {
            return Ok(false);
        }
        self.submit_inner(job, true, None).await.map(|()| true)
    }

    /// Returns `Ok(true)` when it submits from the same group it kept; non-removals share a group
    /// and removals are grouped by asker.
    pub async fn submit_or_defer(&self, job: H::Job) -> Result<bool, String> {
        self.submit_or_defer_with_requeue(job, || {}).await
    }

    /// Like [`Self::submit_or_defer`], but notify the caller if it abandons
    /// the channel wait after reclaiming a kept job. The queue retains the
    /// submission: `on_requeue` runs synchronously after restoring the front
    /// job and before releasing its claim, never on direct waits or errors.
    pub async fn submit_or_defer_with_requeue(
        &self,
        job: H::Job,
        on_requeue: impl FnOnce() + Send,
    ) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        if self.claim(&worker_url, None, job.job_type()) {
            return self.submit_inner(job, true, None).await.map(|()| true);
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        #[cfg(feature = "test-util")]
        testing::failed_claim();
        Self::keep(&self.kept, &worker_url, job);
        let Some(next) = Self::take_next(&self.kept, &worker_url, &mut None, |next| {
            self.claim(&worker_url, None, next.job_type())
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
        let submission = pin!(self.submit_inner(next.clone(), true, None));
        let mut taken = Taken {
            queue: self,
            url: &worker_url,
            restore: Some((next, on_requeue)),
        };
        let submitted = submission.await;
        taken.restore = None;
        submitted.map(|()| own)
    }

    fn start_kept_turn(&self, job_type: &'static str, url: &str, count: Option<ActiveRegGuard>) {
        if count.is_none() && !self.kept.contains_key(url) {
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
        let counts = self.active_registrations.clone();
        let kept = self.kept.clone();
        let marks = self.cancelled_before_start.clone();
        let queue = self.this.clone();
        // Like a job's task, this one is not waited for at shutdown.
        runtime.spawn(async move {
            if let Some(host) = host.upgrade() {
                // Not made before the task runs: a runtime that a panic takes down drops a new
                // task at once, and with this in it that drop would start the next one.
                let mut held = HeldCount { queue, count };
                Self::run_kept(&url, &host, &status_map, &counts, &kept, &marks, &mut held).await;
            }
        });
    }

    fn keep(kept: &DashMap<String, Kept<H::Job>>, url: &str, job: H::Job) {
        kept.entry(url.to_string()).or_default().place(job, true);
    }

    /// Takes the next kept job and claims the URL under the same lock, so two runners cannot take
    /// jobs out of order.
    /// With none to take, `count` ends under that lock, so a job kept later meets no count.
    fn take_next(
        kept: &DashMap<String, Kept<H::Job>>,
        url: &str,
        count: &mut Option<ActiveRegGuard>,
        claim: impl FnOnce(&H::Job) -> bool,
    ) -> Option<H::Job> {
        let mut entry = kept.entry(url.to_string());
        let mut next = None;
        if let Entry::Occupied(slots) = &mut entry {
            next = slots.get_mut().take_next();
            if let Some(job) = next.take_if(|job| !claim(job)) {
                slots.get_mut().place(job, false);
            }
        }
        *count = count.take().filter(|_| next.is_some());
        drop(entry);
        if next.is_some() {
            kept.remove_if(url, |_, slots| slots.is_empty());
        }
        next
    }

    async fn run_kept(
        worker_url: &str,
        host: &Arc<H>,
        status_map: &Arc<DashMap<String, JobStatus>>,
        counts: &Arc<ActiveRegistrations>,
        kept: &DashMap<String, Kept<H::Job>>,
        cancelled_before_start: &DashSet<WorkerId>,
        turn: &mut HeldCount<H>,
    ) {
        let own = usize::from(turn.count.is_some());
        while let Some(job) = Self::take_next(kept, worker_url, &mut turn.count, |next| {
            Self::claim_entry(status_map, counts, own, worker_url, None, next.job_type())
        }) {
            let job_type = job.job_type();
            let mut held = HeldCount {
                queue: turn.queue.clone(),
                count: (job_type == H::Job::REGISTRATION_TYPE)
                    .then(|| ActiveRegGuard::of_claim(counts, worker_url))
                    .flatten(),
            };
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
                None,
            );
            let start = std::time::Instant::now();
            let own_id = host.mark_id(&job);
            let ended_by_delete = AtomicBool::new(false);
            let run = JobRun {
                cancelled_before_start,
                own_id: own_id.as_ref(),
                ended_by_delete: &ended_by_delete,
            };
            let admission_id = held.count.as_ref().map(|guard| guard.id);
            let result = host.execute_with_admission(&job, &run, admission_id).await;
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
            Self::record_job_completion(
                job_type,
                worker_url,
                start.elapsed(),
                &result,
                status_map,
                held.count.take(),
            );
            if let Some(id) = own_id {
                Self::end_mark(status_map, cancelled_before_start, &id);
            }
        }
    }

    /// Submits a job without first claiming its key.
    pub async fn submit(&self, job: H::Job) -> Result<(), String> {
        self.submit_inner(job, false, None).await
    }

    async fn submit_inner(
        &self,
        job: H::Job,
        claimed: bool,
        waiter: Option<u64>,
    ) -> Result<(), String> {
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        let registers = job_type == H::Job::REGISTRATION_TYPE;
        let counts = &self.active_registrations;
        // A plain submission builds no guard: built eagerly, it would drop at once and take another
        // job's same-type entry with it.
        let mut claim = claimed.then(|| Claim {
            queue: self,
            url: &worker_url,
            job_type,
            count: registers
                .then(|| ActiveRegGuard::of_claim(counts, &worker_url))
                .flatten(),
            held: false,
            refused: false,
        });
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

        let count = if let Some(claim) = claim.as_mut() {
            claim.held = true;
            claim.count.take()
        } else {
            registers.then(|| ActiveRegGuard::acquire(counts, &worker_url))
        };
        let held = HeldCount {
            queue: self.this.clone(),
            count,
        };
        Self::write_pending(&self.status_map, &worker_url, job_type, claimed);
        host.accepted(&job);
        let waiter = waiter.map(|id| WaiterSlot {
            outcomes: Arc::clone(&self.outcomes),
            key: worker_url.clone(),
            id,
        });
        permit.send(Queued { job, held, waiter });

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
        if let Err(reason) = self.submit_inner(job, false, Some(id)).await {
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
        let mut holders = self.mark_holders.entry(id.clone()).or_default();
        *holders = if marks.insert(id.clone()) {
            (1, false)
        } else {
            (holders.0 + 1, holders.1)
        };
    }

    /// Takes back the mark one `DELETE` set for this id.
    pub fn clear_cancel_mark(&self, id: &WorkerId) {
        self.take_back_cancel_mark(id, false);
    }

    /// As [`Self::clear_cancel_mark`]; `false` when the job, or the job's end, had taken the mark.
    /// If one holder was `accepted`, the last takes the failure kept under the id with the mark.
    pub fn take_back_cancel_mark(&self, id: &WorkerId, accepted: bool) -> bool {
        let Entry::Occupied(mut holders) = self.mark_holders.entry(id.clone()) else {
            return false;
        };
        let (count, one_accepted) = holders.get_mut();
        *count -= 1;
        *one_accepted |= accepted;
        if *count > 0 {
            return self.cancelled_before_start.contains(id);
        }
        let stood = if *one_accepted {
            Self::end_mark(&self.status_map, &self.cancelled_before_start, id)
        } else {
            self.cancelled_before_start.remove(id).is_some()
        };
        holders.remove();
        stood
    }

    async fn process_job(
        queued: Queued<H>,
        host: Weak<H>,
        maps: StatusMaps,
        outcomes: Outcomes,
        kept: Arc<DashMap<String, Kept<H::Job>>>,
        cancelled_before_start: Arc<DashSet<WorkerId>>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let StatusMaps {
            status_map,
            active_registrations,
        } = maps;
        // Bind `waiter` first so unwind drops `held` before waking `submit_and_wait`.
        let waiter = queued.waiter;
        let (job, mut held) = (queued.job, queued.held);
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
        let start = std::time::Instant::now();

        Self::record_own_status(
            &status_map,
            &worker_url,
            job_type,
            Some(JobStatus::processing(job_type, &worker_url)),
            None,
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
                let admission_id = held.count.as_ref().map(|guard| guard.id);
                let result = host.execute_with_admission(&job, &run, admission_id).await;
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
                Self::record_job_completion(
                    job_type,
                    &worker_url,
                    duration,
                    &result,
                    &status_map,
                    held.count.take(),
                );
                if let Some(id) = own_id {
                    Self::end_mark(&status_map, &cancelled_before_start, &id);
                }
                Self::deliver_outcome(
                    &outcomes,
                    &worker_url,
                    waiter.as_ref().map(|slot| slot.id),
                    result,
                );
                drop(waiter);
                Self::run_kept(
                    &worker_url,
                    &host,
                    &status_map,
                    &active_registrations,
                    &kept,
                    &cancelled_before_start,
                    &mut held,
                )
                .await;
            }
            None => {
                let error_msg = format!("{} dropped", H::NAME);
                let entry = status_map.entry(worker_url.clone());
                held.count = None;
                entry.insert(JobStatus::failed(job_type, &worker_url, error_msg.clone()));
                Self::deliver_outcome(
                    &outcomes,
                    &worker_url,
                    waiter.as_ref().map(|slot| slot.id),
                    Err(error_msg),
                );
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
    fn end_mark(
        status_map: &DashMap<String, JobStatus>,
        marks: &DashSet<WorkerId>,
        id: &WorkerId,
    ) -> bool {
        let stood = marks.remove(id).is_some();
        if stood {
            status_map.remove(id.as_str());
        }
        stood
    }

    fn record_job_completion(
        job_type: &'static str,
        worker_url: &str,
        _duration: Duration,
        result: &Result<String, String>,
        status_map: &Arc<DashMap<String, JobStatus>>,
        reg_guard: Option<ActiveRegGuard>,
    ) {
        match result {
            Ok(message) => {
                Self::record_own_status(status_map, worker_url, job_type, None, reg_guard);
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
                    reg_guard,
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
                None,
            );
        } else {
            status_map.insert(url.to_string(), JobStatus::pending(job_type, url));
        }
    }

    /// Leaves the entry alone when it belongs to a job of another type, since the in-flight guards
    /// read that entry; `None` removes it. Any registration count drops under the same entry lock
    /// that [`Self::claim_entry`] holds while reading the count.
    fn record_own_status(
        status_map: &DashMap<String, JobStatus>,
        url: &str,
        job_type: &'static str,
        status: Option<JobStatus>,
        reg_guard: Option<ActiveRegGuard>,
    ) {
        let entry = status_map.entry(url.to_string());
        drop(reg_guard);
        match entry {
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
