use std::{
    collections::VecDeque,
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, SystemTime},
};

use async_trait::async_trait;
use dashmap::{
    mapref::{entry::Entry, one::RefMut},
    DashMap, DashSet,
};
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

fn is_in_flight(status: &JobStatus) -> bool {
    matches!(status.status.as_str(), "pending" | "processing")
}

#[derive(Default)]
struct ClaimSlot {
    id: u64,
    displaced: Vec<(u64, JobStatus)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LiveRemoval {
    id: Option<u64>,
    current: bool,
}

/// Claim slots, legacy ids, live removals (`None` while waiting for a slot, `Some(id)` once
/// dispatched), live post-cleanup registrations, and live non-registration/non-removal jobs,
/// written only under the key's `status_map` entry lock (always acquired first). Displaced claims
/// and live registrations are sorted by id, oldest first, with displaced claims below the slot's
/// active id.
#[derive(Default)]
struct Claims {
    slots: DashMap<String, ClaimSlot>,
    legacy: DashMap<(String, &'static str), u64>,
    live_removals: DashMap<String, LiveRemoval>,
    live_regs: DashMap<String, Vec<(u64, Option<JobStatus>)>>,
    live_others: DashMap<String, Vec<(u64, &'static str)>>,
    completed_regs: DashSet<WorkerId>,
    next: AtomicU64,
}

impl Claims {
    fn has_live_reg(&self, url: &str) -> bool {
        self.live_regs.get(url).is_some_and(|v| !v.is_empty())
    }

    fn has_newer_live_reg(&self, url: &str, id: u64) -> bool {
        self.live_regs
            .get(url)
            .is_some_and(|regs| regs.last().is_some_and(|(p, _)| *p > id))
    }

    fn has_live_other(&self, url: &str) -> bool {
        self.live_others.get(url).is_some_and(|v| !v.is_empty())
    }

    fn has_live_other_type(&self, url: &str, job_type: &'static str) -> bool {
        self.live_others
            .get(url)
            .is_some_and(|v| v.iter().any(|(_, jt)| *jt == job_type))
    }

    fn has_live_job(&self, url: &str) -> bool {
        self.live_removals.contains_key(url) || self.has_live_reg(url) || self.has_live_other(url)
    }

    fn retire_regs_through(&self, url: &str, rem_id: u64) {
        if let Entry::Occupied(mut regs) = self.live_regs.entry(url.to_string()) {
            regs.get_mut().retain(|(id, _)| *id > rem_id);
            if regs.get().is_empty() {
                regs.remove();
            }
        }
    }

    fn supersede_older_regs(&self, url: &str, reg_id: u64) {
        if let Some(mut regs) = self.live_regs.get_mut(url) {
            for (id, st) in regs.iter_mut() {
                if *id < reg_id {
                    *st = None;
                }
            }
        }
    }

    fn latest_restorable_reg(&self, url: &str) -> Option<(u64, JobStatus)> {
        self.live_regs.get(url).and_then(|regs| {
            regs.iter()
                .rev()
                .find_map(|(id, st)| st.as_ref().map(|s| (*id, s.clone())))
        })
    }
}

type StatusPair<'a> = (&'a Arc<DashMap<String, JobStatus>>, &'a Arc<Claims>);

#[derive(Clone, Copy, PartialEq, Eq)]
enum LiveKind {
    Removal(Option<u64>),
    Reg(u64),
    Other(u64),
}

struct LiveGuard {
    map: Arc<DashMap<String, JobStatus>>,
    claims: Arc<Claims>,
    url: String,
    kind: LiveKind,
    active: bool,
}

impl LiveGuard {
    fn new((map, claims): StatusPair<'_>, url: &str, kind: LiveKind) -> Self {
        Self {
            map: Arc::clone(map),
            claims: Arc::clone(claims),
            url: url.to_string(),
            kind,
            active: true,
        }
    }

    fn insert_removal_locked(pair: StatusPair<'_>, url: &str, id: Option<u64>) -> Self {
        let current = id.is_none_or(|rem_id| !pair.1.has_newer_live_reg(url, rem_id));
        pair.1
            .live_removals
            .insert(url.to_string(), LiveRemoval { id, current });
        Self::new(pair, url, LiveKind::Removal(id))
    }

    fn acquire_reg_locked(
        pair: StatusPair<'_>,
        url: &str,
        id: u64,
        status: Option<JobStatus>,
    ) -> Self {
        if let Some(mut rem) = pair.1.live_removals.get_mut(url) {
            if rem.id.is_some_and(|rem_id| rem_id < id) {
                rem.current = false;
            }
        }
        let mut regs = pair.1.live_regs.entry(url.to_string()).or_default();
        match regs.binary_search_by_key(&id, |(p, _)| *p) {
            Ok(pos) => regs[pos].1 = status,
            Err(pos) => regs.insert(pos, (id, status)),
        }
        drop(regs);
        Self::new(pair, url, LiveKind::Reg(id))
    }

    fn acquire_other_locked(
        pair: StatusPair<'_>,
        url: &str,
        id: u64,
        job_type: &'static str,
    ) -> Self {
        let mut others = pair.1.live_others.entry(url.to_string()).or_default();
        match others.binary_search_by_key(&id, |(p, _)| *p) {
            Ok(pos) => others[pos].1 = job_type,
            Err(pos) => others.insert(pos, (id, job_type)),
        }
        drop(others);
        Self::new(pair, url, LiveKind::Other(id))
    }

    fn mark_dispatched_locked(&mut self, id: u64) {
        let current = !self.claims.has_newer_live_reg(&self.url, id);
        self.kind = LiveKind::Removal(Some(id));
        self.claims.live_removals.insert(
            self.url.clone(),
            LiveRemoval {
                id: Some(id),
                current,
            },
        );
    }

    fn remove_locked(claims: &Claims, url: &str, kind: LiveKind) -> bool {
        match kind {
            LiveKind::Removal(val) => claims
                .live_removals
                .remove_if(url, |_, v| v.id == val)
                .is_some_and(|(_, v)| v.current),
            LiveKind::Reg(id) => {
                let mut removed = false;
                if let Entry::Occupied(mut regs) = claims.live_regs.entry(url.to_string()) {
                    let before = regs.get().len();
                    regs.get_mut().retain(|(p, _)| *p != id);
                    removed = regs.get().len() < before;
                    if regs.get().is_empty() {
                        regs.remove();
                    }
                }
                removed
            }
            LiveKind::Other(id) => {
                let mut removed = false;
                if let Entry::Occupied(mut others) = claims.live_others.entry(url.to_string()) {
                    let before = others.get().len();
                    others.get_mut().retain(|(p, _)| *p != id);
                    removed = others.get().len() < before;
                    if others.get().is_empty() {
                        others.remove();
                    }
                }
                removed
            }
        }
    }

    fn release_locked(&mut self) -> bool {
        if self.active {
            self.active = false;
            Self::remove_locked(&self.claims, &self.url, self.kind)
        } else {
            false
        }
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        if self.active {
            let _guard = self.map.entry(self.url.clone());
            self.active = false;
            Self::remove_locked(&self.claims, &self.url, self.kind);
        }
    }
}

/// Queues jobs for a host and tracks their status and outcomes.
pub struct JobQueue<H: JobHost> {
    tx: mpsc::Sender<Queued<H::Job>>,
    host: Weak<H>,
    runtime: Option<Handle>,
    status_map: Arc<DashMap<String, JobStatus>>,
    status_claims: Arc<Claims>,
    concurrency_limit: Arc<Semaphore>,
    outcomes: Outcomes,
    next_waiter_id: AtomicU64,
    kept: Arc<DashMap<String, Kept<H::Job>>>,
    cancelled_before_start: Arc<DashSet<WorkerId>>,
    mark_holders: DashMap<WorkerId, usize>,
}

struct Queued<J> {
    job: J,
    waiter: Option<u64>,
    claim_id: u64,
    live: Option<LiveGuard>,
}

/// Why [`JobQueue::submit_and_wait`] returned no success message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobOutcomeError {
    NotQueued(String),
    Failed(String),
    /// The job did not end within the wait; it keeps running.
    TimedOut(Duration),
    /// Another caller is already waiting on the key, or a removal reached its slot while another
    /// removal of its key is live.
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

/// Dropped before its slot is held, the claim gives the key back to the latest live claim it
/// displaced (or live registration); with none, it removes its status entry. A superseded claim drops
/// its displaced record. Unless an in-flight owner remains or the submission was refused, it starts
/// kept jobs.
#[must_use = "dropping StatusClaim releases the claim; pass it to submit_with_claim"]
pub struct StatusClaim<H: JobHost> {
    host: Weak<H>,
    runtime: Option<Handle>,
    status_map: Arc<DashMap<String, JobStatus>>,
    status_claims: Arc<Claims>,
    kept: Arc<DashMap<String, Kept<H::Job>>>,
    cancelled_before_start: Arc<DashSet<WorkerId>>,
    url: String,
    job_type: &'static str,
    claim_id: u64,
    live: Option<LiveGuard>,
    held: bool,
    refused: bool,
}

impl<H: JobHost> std::fmt::Debug for StatusClaim<H> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StatusClaim").field(&self.claim_id).finish()
    }
}

impl<H: JobHost> Drop for StatusClaim<H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        {
            let entry = self.status_map.entry(self.url.clone());
            if let Some(mut live) = self.live.take() {
                live.release_locked();
            }
            if let Entry::Occupied(mut entry) = entry {
                if let Entry::Occupied(mut slot) = self.status_claims.slots.entry(self.url.clone())
                {
                    if slot.get().id == self.claim_id && entry.get().job_type == self.job_type {
                        if let Some((prev_id, prev)) = slot.get_mut().displaced.pop() {
                            slot.get_mut().id = prev_id;
                            entry.insert(prev);
                            return;
                        }
                        slot.remove();
                        if let Some((reg_id, reg_status)) =
                            self.status_claims.latest_restorable_reg(&self.url)
                        {
                            self.status_claims.slots.insert(
                                self.url.clone(),
                                ClaimSlot {
                                    id: reg_id,
                                    displaced: Vec::new(),
                                },
                            );
                            entry.insert(reg_status);
                            return;
                        }
                        entry.remove();
                    } else {
                        slot.get_mut()
                            .displaced
                            .retain(|(id, _)| *id != self.claim_id);
                        if is_in_flight(entry.get()) {
                            return;
                        }
                    }
                } else if is_in_flight(entry.get()) {
                    return;
                }
            }
        }
        if !self.refused {
            JobQueue::<H>::start_kept_turn(self);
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
        let status_claims = Arc::new(Claims::default());
        let concurrency_limit = Arc::new(Semaphore::new(config.max_concurrent_jobs));
        let outcomes: Outcomes = Arc::new(DashMap::new());
        let kept: Arc<DashMap<String, Kept<H::Job>>> = Arc::new(DashMap::new());
        let cancelled_before_start = Arc::new(DashSet::new());

        let queue = Arc::new(Self {
            tx,
            host: host.clone(),
            runtime: Some(Handle::current()),
            status_map: status_map.clone(),
            status_claims: status_claims.clone(),
            concurrency_limit: concurrency_limit.clone(),
            outcomes: outcomes.clone(),
            next_waiter_id: AtomicU64::new(1),
            kept: kept.clone(),
            cancelled_before_start: cancelled_before_start.clone(),
            mark_holders: DashMap::new(),
        });

        let cleanup_claims = Arc::downgrade(&status_claims);
        let host = host.clone();
        let status = status_map.clone();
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
                let claims_clone = status_claims.clone();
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
                        (status_clone, claims_clone),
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
            Self::cleanup_old_statuses(cleanup_status_map, cleanup_claims).await;
        });

        queue
    }

    /// Returns the number of queued jobs and the number of free dispatcher permits.
    pub fn get_load_info(&self) -> (usize, usize) {
        let queue_depth = self.tx.max_capacity() - self.tx.capacity();
        let available_permits = self.concurrency_limit.available_permits();
        (queue_depth, available_permits)
    }

    /// Claims the key if idle for this type, returning a token for [`Self::submit_with_claim`].
    pub fn claim_status_if_idle(&self, job: &H::Job) -> Option<StatusClaim<H>> {
        let (c, k, t) = (Some(&*self.status_claims), job.key(), job.job_type());
        Self::claim(&self.status_map, c, k, t, job.is_removal(), false)
            .map(|id| self.make_claim(k.to_string(), t, id))
    }

    /// Submit a job with the token returned by [`Self::claim_status_if_idle`]. Returns `Ok(true)`
    /// when dispatched onto the queue; a removal that reaches its slot while another removal of
    /// its key runs gives up the claim, is kept to run after that one, and returns `Ok(false)`
    /// (or `Ok(true)` if the running removal cleared in time to dispatch the same group).
    pub async fn submit_with_claim(
        &self,
        job: H::Job,
        claim: StatusClaim<H>,
    ) -> Result<bool, String> {
        if !Arc::ptr_eq(&self.status_map, &claim.status_map)
            || claim.url != job.key()
            || claim.job_type != job.job_type()
        {
            return Err("status claim does not match job or queue".to_string());
        }
        self.submit_inner(job, Some(claim), None).await
    }

    /// Only the caller that holds the claim can prepare the job and pass it to
    /// [`Self::submit_claimed`].
    #[deprecated(note = "use claim_status_if_idle and submit_with_claim")]
    pub fn claim_if_idle(&self, job: &H::Job) -> bool {
        let (c, k, t) = (Some(&*self.status_claims), job.key(), job.job_type());
        Self::claim(&self.status_map, c, k, t, job.is_removal(), true).is_some()
    }

    /// Submit a job whose URL the caller claimed with [`Self::claim_if_idle`].
    /// The call takes over the claim, so the future refused or dropped before its slot, even
    /// unpolled, releases it. Until then `claim_if_idle` refuses the key and type, even once the
    /// key is idle: a claimant that gives up calls this and drops the future.
    #[deprecated(note = "use claim_status_if_idle and submit_with_claim")]
    pub fn submit_claimed(&self, job: H::Job) -> impl Future<Output = Result<(), String>> + '_ {
        let (url, jt) = (job.key().to_string(), job.job_type());
        let _g = self.status_map.entry(url.clone());
        let id = self.status_claims.legacy.remove(&(url.clone(), jt));
        drop(_g);
        let claim = Some(self.make_claim(url, jt, id.map_or(0, |v| v.1)));
        async move { self.submit_inner(job, claim, None).await.map(|_| ()) }
    }

    fn make_claim(&self, url: String, job_type: &'static str, claim_id: u64) -> StatusClaim<H> {
        StatusClaim {
            host: self.host.clone(),
            runtime: self.runtime.clone(),
            status_map: self.status_map.clone(),
            status_claims: self.status_claims.clone(),
            kept: self.kept.clone(),
            cancelled_before_start: self.cancelled_before_start.clone(),
            url,
            job_type,
            claim_id,
            live: None,
            held: false,
            refused: false,
        }
    }

    fn claim_if_free(&self, job: &H::Job, dispatched: bool) -> Option<StatusClaim<H>> {
        let pair = (&self.status_map, &self.status_claims);
        let (url, jt, rem) = (job.key(), job.job_type(), job.is_removal());
        Self::claim_unless_in_flight(&self.status_map, Some(pair), url, jt, rem, dispatched).map(
            |(id, guard)| {
                let mut claim = self.make_claim(url.to_string(), jt, id);
                claim.live = guard;
                claim
            },
        )
    }

    fn stamp_locked<'a>(
        entry: Entry<'a, String, JobStatus>,
        claims: Option<&Claims>,
        job_type: &'static str,
        legacy: bool,
    ) -> (u64, RefMut<'a, String, JobStatus>) {
        let url = entry.key().clone();
        let prev = match &entry {
            Entry::Occupied(e) if is_in_flight(e.get()) => Some(e.get().clone()),
            _ => None,
        };
        let guard = entry.insert(JobStatus::pending(job_type, &url));
        let id = claims.map_or(0, |c| {
            let id = c.next.fetch_add(1, Ordering::Relaxed) + 1;
            let mut slot = c.slots.entry(url.clone()).or_default();
            let old = std::mem::replace(&mut slot.id, id);
            match prev {
                Some(p) if old != 0 => slot.displaced.push((old, p)),
                _ => slot.displaced.clear(),
            }
            drop(slot);
            if legacy {
                c.legacy.insert((url.clone(), job_type), id);
            }
            id
        });
        (id, guard)
    }

    fn stamp(
        entry: Entry<'_, String, JobStatus>,
        claims: Option<&Claims>,
        job_type: &'static str,
        legacy: bool,
    ) -> u64 {
        let (id, _guard) = Self::stamp_locked(entry, claims, job_type, legacy);
        id
    }

    fn claim(
        status_map: &DashMap<String, JobStatus>,
        claims: Option<&Claims>,
        url: &str,
        job_type: &'static str,
        is_removal: bool,
        legacy: bool,
    ) -> Option<u64> {
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e) if e.get().job_type == job_type && is_in_flight(e.get()) => None,
            entry => {
                let reg = H::Job::REGISTRATION_TYPE;
                let busy = (job_type == reg && claims.is_some_and(|c| c.has_live_reg(url)))
                    || (is_removal && claims.is_some_and(|c| c.live_removals.contains_key(url)))
                    || (job_type != reg
                        && !is_removal
                        && claims.is_some_and(|c| c.has_live_other_type(url, job_type)))
                    || (legacy
                        && claims
                            .is_some_and(|c| c.legacy.contains_key(&(url.to_string(), job_type))));
                (!busy).then(|| Self::stamp(entry, claims, job_type, legacy))
            }
        }
    }

    /// `Ok(false)` when a job of any type is in flight; the caller's next occasion submits again.
    pub async fn submit_unless_in_flight(&self, job: H::Job) -> Result<bool, String> {
        let claim = self.claim_if_free(&job, false);
        if claim.is_none() {
            return Ok(false);
        }
        self.submit_inner(job, claim, None).await.map(|_| true)
    }

    /// `Ok(false)` when a registration holds the URL or is still executing behind another job; any
    /// other entry (another type's, or an ended job's) is taken.
    pub async fn submit_unless_registering(&self, job: H::Job) -> Result<bool, String> {
        let (worker_url, job_type, reg) = (
            job.key().to_string(),
            job.job_type(),
            H::Job::REGISTRATION_TYPE,
        );
        let id = match self.status_map.entry(worker_url.clone()) {
            Entry::Occupied(e) if e.get().job_type == reg && is_in_flight(e.get()) => {
                return Ok(false);
            }
            _ if self.status_claims.has_live_reg(&worker_url) => return Ok(false),
            entry => Self::stamp(entry, Some(&self.status_claims), job_type, false),
        };
        let claim = Some(self.make_claim(worker_url, job_type, id));
        self.submit_inner(job, claim, None).await.map(|_| true)
    }

    /// Returns `Ok(true)` when it submits from the same group it kept; non-removals share a group
    /// and removals are grouped by asker.
    pub async fn submit_or_defer(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        let claim = self.claim_if_free(&job, false);
        if claim.is_some() {
            return self.submit_inner(job, claim, None).await.map(|_| true);
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        Self::keep(&self.kept, &worker_url, job);
        let mut claim = None;
        let Some(next) = Self::take_next(&self.kept, &worker_url, |next| {
            claim = self.claim_if_free(next, false);
            claim.is_some()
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
        let submission = pin!(self.submit_inner(next.clone(), claim, None));
        let mut taken = Taken {
            queue: self,
            url: &worker_url,
            job: Some(next),
        };
        let submitted = submission.await;
        taken.job = None;
        submitted.map(|_| own)
    }

    fn start_kept_turn(claim: &StatusClaim<H>) {
        let (job_type, url) = (claim.job_type, claim.url.as_str());
        if !claim.kept.contains_key(url) {
            return;
        }
        let Some(runtime) = claim.runtime.clone().or_else(|| Handle::try_current().ok()) else {
            debug!(
                "No runtime is entered: the jobs kept behind the {} job for worker={} wait for the next job under their key",
                job_type,
                H::Job::shown_key(job_type, url)
            );
            return;
        };
        let url = url.to_string();
        let host = claim.host.clone();
        let status_map = claim.status_map.clone();
        let status_claims = claim.status_claims.clone();
        let kept = claim.kept.clone();
        let marks = claim.cancelled_before_start.clone();
        // Like a job's task, this one is not waited for at shutdown.
        runtime.spawn(async move {
            if let Some(host) = host.upgrade() {
                Self::run_kept(&url, &host, &status_map, &status_claims, &kept, &marks).await;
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
        status_claims: &Arc<Claims>,
        kept: &DashMap<String, Kept<H::Job>>,
        cancelled_before_start: &DashSet<WorkerId>,
    ) {
        let (pair, mut id, mut live) = ((status_map, status_claims), 0, None);
        while let Some(job) = Self::take_next(kept, worker_url, |n| {
            let res = Self::claim_unless_in_flight(
                status_map,
                Some(pair),
                worker_url,
                n.job_type(),
                n.is_removal(),
                true,
            );
            (id, live) = res.unwrap_or((0, None));
            id != 0
        }) {
            let live_guard = live.take();
            let job_type = job.job_type();
            let claim = Some((&**status_claims, id));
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
                claim,
                Some(JobStatus::processing(job_type, worker_url)),
                None,
            );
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
            Self::record_job_completion(
                job_type, worker_url, &result, status_map, claim, live_guard,
            );
            if let Some(id) = own_id {
                status_claims.completed_regs.remove(&id);
                Self::end_mark(status_map, cancelled_before_start, &id);
            }
        }
    }

    fn claim_unless_in_flight(
        status_map: &DashMap<String, JobStatus>,
        pair: Option<StatusPair<'_>>,
        url: &str,
        job_type: &'static str,
        is_removal: bool,
        dispatched: bool,
    ) -> Option<(u64, Option<LiveGuard>)> {
        let claims = pair.map(|(_, c)| &**c);
        match status_map.entry(url.to_string()) {
            Entry::Occupied(e) if is_in_flight(e.get()) => None,
            _ if claims.is_some_and(|c| c.has_live_job(url)) => None,
            entry => {
                let (id, _guard) = Self::stamp_locked(entry, claims, job_type, false);
                let live = if is_removal {
                    if dispatched {
                        if let Some(c) = claims {
                            c.retire_regs_through(url, id);
                        }
                    }
                    pair.map(|p| LiveGuard::insert_removal_locked(p, url, dispatched.then_some(id)))
                } else if dispatched && id != 0 {
                    if job_type == H::Job::REGISTRATION_TYPE {
                        pair.map(|p| {
                            LiveGuard::acquire_reg_locked(
                                p,
                                url,
                                id,
                                Some(JobStatus::pending(job_type, url)),
                            )
                        })
                    } else {
                        pair.map(|p| LiveGuard::acquire_other_locked(p, url, id, job_type))
                    }
                } else {
                    None
                };
                drop(_guard);
                Some((id, live))
            }
        }
    }

    /// Submits a job without first claiming its key. A removal that reaches its slot while another
    /// removal of its key runs is kept and runs after that one.
    pub async fn submit(&self, job: H::Job) -> Result<(), String> {
        self.submit_inner(job, None, None).await.map(|_| ())
    }

    async fn submit_inner(
        &self,
        mut job: H::Job,
        mut claim: Option<StatusClaim<H>>,
        waiter: Option<u64>,
    ) -> Result<bool, String> {
        let job_type = job.job_type();
        let worker_url = job.key().to_string();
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

        let pair = (&self.status_map, &self.status_claims);
        let prior = claim.as_ref().map(|c| c.claim_id);
        let rem = job.is_removal();
        let held_live = claim.as_mut().and_then(|c| c.live.take());
        let mut dispatched = true;
        let handoff = Self::write_pending(
            &self.status_map,
            Some(pair),
            &worker_url,
            job_type,
            prior,
            rem,
            held_live,
        );
        let (claim_id, live) = match handoff {
            Some(res) => res,
            None => {
                drop(claim.take());
                if waiter.is_some() {
                    return Ok(false);
                }
                let removal_asker = job.asker().cloned();
                Self::keep(&self.kept, &worker_url, job);
                let Some(next) = Self::take_next(&self.kept, &worker_url, |n| {
                    claim = self.claim_if_free(n, true);
                    claim.is_some()
                }) else {
                    return Ok(false);
                };
                dispatched = next.is_removal() && next.asker() == removal_asker.as_ref();
                job = next;
                let Some(c) = claim.as_mut() else {
                    return Ok(false);
                };
                (c.claim_id, c.live.take())
            }
        };
        let job_type = job.job_type();
        if let Some(claim) = claim.as_mut() {
            claim.claim_id = claim_id;
        }
        host.accepted(&job);
        if let Some(claim) = claim.as_mut() {
            claim.held = true;
        }
        permit.send(Queued {
            job,
            waiter,
            claim_id,
            live,
        });

        let (queue_depth, available_permits) = self.get_load_info();
        debug!(
            "Job submitted: type={}, worker={}, queue_depth={}, available_slots={}",
            job_type,
            H::Job::shown_key(job_type, &worker_url),
            queue_depth,
            available_permits
        );
        Ok(dispatched)
    }

    /// A job that outlives `timeout` keeps running and its outcome is dropped. A removal that
    /// reaches its slot while another removal of its key runs is refused with
    /// [`JobOutcomeError::InFlight`].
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
        let job_type = job.job_type();
        let _slot = WaiterSlot {
            outcomes: Arc::clone(&self.outcomes),
            key,
            id,
        };
        match self.submit_inner(job, None, Some(id)).await {
            Ok(true) => {}
            Ok(false) => {
                return Err(JobOutcomeError::InFlight(H::Job::shown_key(
                    job_type, &_slot.key,
                )));
            }
            Err(reason) => return Err(JobOutcomeError::NotQueued(reason)),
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

    pub(super) fn has_job_in_flight(&self, url: &str) -> bool {
        let entry = self.status_map.entry(url.to_string());
        matches!(&entry, Entry::Occupied(e) if is_in_flight(e.get()))
            || self.status_claims.has_live_job(url)
    }

    /// Returns whether a registration for the key is pending or executing; one that a removal
    /// claimed after it has dispatched over no longer counts, though its job may still run.
    pub fn has_registration_in_flight(&self, url: &str) -> bool {
        let entry = self.status_map.entry(url.to_string());
        matches!(
            &entry,
            Entry::Occupied(e)
                if e.get().job_type == H::Job::REGISTRATION_TYPE && is_in_flight(e.get())
        ) || self.status_claims.has_live_reg(url)
    }

    /// Marks `id`'s registration workflow as completed before its state is cleaned up, so a
    /// concurrent cancellation check sees completion until the job records its end.
    pub fn mark_registration_completed(&self, id: &WorkerId) {
        self.status_claims.completed_regs.insert(id.clone());
    }

    /// Returns whether `id`'s registration workflow has already confirmed completion.
    pub fn is_registration_completed(&self, id: &WorkerId) -> bool {
        self.status_claims.completed_regs.contains(id)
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
        if let Entry::Occupied(mut count) = self.mark_holders.entry(id.clone()) {
            *count.get_mut() -= 1;
            if *count.get() == 0 {
                self.cancelled_before_start.remove(id);
                count.remove();
            }
        }
    }

    async fn process_job(
        queued: Queued<H::Job>,
        host: Weak<H>,
        statuses: (Arc<DashMap<String, JobStatus>>, Arc<Claims>),
        outcomes: Outcomes,
        kept: Arc<DashMap<String, Kept<H::Job>>>,
        cancelled_before_start: Arc<DashSet<WorkerId>>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let (status_map, status_claims) = statuses;
        let claim = Some((&*status_claims, queued.claim_id));
        let (job, waiter, live) = (queued.job, queued.waiter, queued.live);
        let job_type = job.job_type();
        let worker_url = job.key().to_string();

        Self::record_own_status(
            &status_map,
            &worker_url,
            job_type,
            claim,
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
                let result = host.execute(&job, &run).await;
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
                    &result,
                    &status_map,
                    claim,
                    live,
                );
                if let Some(id) = own_id {
                    status_claims.completed_regs.remove(&id);
                    Self::end_mark(&status_map, &cancelled_before_start, &id);
                }
                Self::deliver_outcome(&outcomes, &worker_url, waiter, result);
                Self::run_kept(
                    &worker_url,
                    &host,
                    &status_map,
                    &status_claims,
                    &kept,
                    &cancelled_before_start,
                )
                .await;
            }
            None => {
                let error_msg = format!("{} dropped", H::NAME);
                let failed = JobStatus::failed(job_type, &worker_url, error_msg.clone());
                Self::record_own_status(
                    &status_map,
                    &worker_url,
                    job_type,
                    claim,
                    Some(failed),
                    live,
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
        result: &Result<String, String>,
        status_map: &Arc<DashMap<String, JobStatus>>,
        claim: Option<(&Claims, u64)>,
        live: Option<LiveGuard>,
    ) {
        match result {
            Ok(message) => {
                Self::record_own_status(status_map, worker_url, job_type, claim, None, live);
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
                    claim,
                    Some(JobStatus::failed(job_type, worker_url, error.clone())),
                    live,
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
        pair: Option<StatusPair<'_>>,
        url: &str,
        job_type: &'static str,
        claim_id: Option<u64>,
        is_removal: bool,
        mut held_live: Option<LiveGuard>,
    ) -> Option<(u64, Option<LiveGuard>)> {
        let claims = pair.map(|(_, c)| &**c);
        let entry = status_map.entry(url.to_string());
        if is_removal
            && held_live.is_none()
            && claims.is_some_and(|c| c.live_removals.contains_key(url))
        {
            return None;
        }
        let active_rem = (!is_removal)
            .then(|| claims.and_then(|c| c.live_removals.get(url).and_then(|r| r.id)))
            .flatten();
        if let Some(id) = claim_id {
            if id != 0 && active_rem.is_some_and(|rem_id| id < rem_id) {
                let live = (job_type != H::Job::REGISTRATION_TYPE)
                    .then(|| pair.map(|p| LiveGuard::acquire_other_locked(p, url, id, job_type)))
                    .flatten();
                drop(entry);
                return Some((id, live));
            }
            if id != 0 && claims.is_some_and(|c| c.has_newer_live_reg(url, id)) {
                if job_type == H::Job::REGISTRATION_TYPE {
                    let live = pair.map(|p| LiveGuard::acquire_reg_locked(p, url, id, None));
                    drop(entry);
                    return Some((id, live));
                }
                if is_removal {
                    if let Some(c) = claims {
                        c.retire_regs_through(url, id);
                        if let Some(mut s) = c.slots.get_mut(url) {
                            s.displaced.retain(|(p, _)| *p != id);
                        }
                    }
                    let live = if let Some(mut live) = held_live.take() {
                        live.mark_dispatched_locked(id);
                        Some(live)
                    } else {
                        pair.map(|p| LiveGuard::insert_removal_locked(p, url, Some(id)))
                    };
                    drop(entry);
                    return Some((id, live));
                }
            }
        }
        let (id, _guard) = match (claim_id, entry) {
            (Some(id), Entry::Occupied(mut e)) if is_in_flight(e.get()) => {
                if let Some(c) = claims {
                    if let Some(mut s) = c.slots.get_mut(url) {
                        if s.id == id && e.get().job_type == job_type {
                            e.insert(JobStatus::pending(job_type, url));
                        } else if id > s.id {
                            let old = std::mem::replace(&mut s.id, id);
                            let prev = e.insert(JobStatus::pending(job_type, url));
                            s.displaced.push((old, prev));
                        } else if id != 0 && id < s.id {
                            if let Err(pos) = s.displaced.binary_search_by_key(&id, |(p, _)| *p) {
                                s.displaced
                                    .insert(pos, (id, JobStatus::pending(job_type, url)));
                            }
                        }
                    }
                } else if e.get().job_type == job_type {
                    e.insert(JobStatus::pending(job_type, url));
                }
                (id, e.into_ref())
            }
            (Some(id), entry) if id != 0 => {
                let guard = entry.insert(JobStatus::pending(job_type, url));
                if let Some(c) = claims {
                    let slot = ClaimSlot {
                        id,
                        displaced: Vec::new(),
                    };
                    c.slots.insert(url.to_string(), slot);
                }
                (id, guard)
            }
            (_, entry) => Self::stamp_locked(entry, claims, job_type, false),
        };
        let live = if is_removal {
            if let Some(c) = claims {
                c.retire_regs_through(url, id);
            }
            if let Some(mut live) = held_live.take() {
                live.mark_dispatched_locked(id);
                Some(live)
            } else {
                pair.map(|p| LiveGuard::insert_removal_locked(p, url, Some(id)))
            }
        } else if id != 0 {
            if job_type == H::Job::REGISTRATION_TYPE {
                pair.map(|p| {
                    LiveGuard::acquire_reg_locked(
                        p,
                        url,
                        id,
                        Some(JobStatus::pending(job_type, url)),
                    )
                })
            } else {
                pair.map(|p| LiveGuard::acquire_other_locked(p, url, id, job_type))
            }
        } else {
            None
        };
        drop(_guard);
        Some((id, live))
    }

    /// Leaves the entry alone when it belongs to another claim or type, since the in-flight guards
    /// read that entry. On a non-removal owner's `None` completion, restores the latest live
    /// un-superseded registration; otherwise `None` removes the entry and terminal statuses write it.
    fn record_own_status(
        status_map: &DashMap<String, JobStatus>,
        url: &str,
        job_type: &'static str,
        claim: Option<(&Claims, u64)>,
        status: Option<JobStatus>,
        mut live: Option<LiveGuard>,
    ) {
        let entry = status_map.entry(url.to_string());
        if let Some(st) = status.as_ref().filter(|st| is_in_flight(st)) {
            if let Some((c, id)) = claim.filter(|_| job_type == H::Job::REGISTRATION_TYPE) {
                if let Some(mut regs) = c.live_regs.get_mut(url) {
                    if let Ok(pos) = regs.binary_search_by_key(&id, |(p, _)| *p) {
                        if regs[pos].1.is_some() {
                            regs[pos].1 = Some(st.clone());
                        }
                    }
                }
            }
        }
        let live_kind = live.as_ref().map(|g| g.kind);
        let is_removal = matches!(live_kind, Some(LiveKind::Removal(_)));
        let is_reg = matches!(live_kind, Some(LiveKind::Reg(_)));
        let mut superseded = false;
        let mut current_removal = false;
        if let Some(mut g) = live.take() {
            let released = g.release_locked();
            if let Some((c, id)) = claim {
                if is_removal {
                    current_removal = released;
                    c.retire_regs_through(url, id);
                } else if is_reg && released {
                    c.supersede_older_regs(url, id);
                    superseded = true;
                }
            }
        }
        match entry {
            Entry::Occupied(entry)
                if entry.get().job_type != job_type
                    || claim.is_some_and(|(c, id)| c.slots.get(url).is_none_or(|s| s.id != id)) =>
            {
                if let Some((c, id)) = claim {
                    let superseded_rem = superseded
                        .then(|| {
                            c.live_removals
                                .get(url)
                                .filter(|r| !r.current)
                                .and_then(|r| r.id)
                        })
                        .flatten();
                    if let Some(mut s) = c.slots.get_mut(url) {
                        match status {
                            Some(st) if is_in_flight(&st) => {
                                if let Ok(pos) = s.displaced.binary_search_by_key(&id, |(p, _)| *p)
                                {
                                    s.displaced[pos].1 = st;
                                }
                            }
                            _ if is_removal => {
                                s.displaced.retain(|(p, _)| *p > id);
                            }
                            _ if superseded => {
                                s.displaced.retain(|(p, st)| {
                                    *p != id
                                        && Some(*p) != superseded_rem
                                        && (*p > id || st.job_type != H::Job::REGISTRATION_TYPE)
                                });
                            }
                            _ => {
                                s.displaced.retain(|(p, _)| *p != id);
                            }
                        }
                    }
                }
                debug!(
                    "Job status of type={} for worker={} left to the {} job under the key",
                    job_type,
                    H::Job::shown_key(job_type, url),
                    entry.get().job_type
                );
            }
            Entry::Occupied(mut entry) => match status {
                Some(status) if is_in_flight(&status) => {
                    entry.insert(status);
                }
                Some(terminal) => {
                    if let Some((c, _)) = claim {
                        if let Some(mut slot) = c.slots.get_mut(url) {
                            slot.displaced.clear();
                        }
                    }
                    entry.insert(terminal);
                }
                None => {
                    let restored = claim
                        .filter(|_| !is_removal)
                        .and_then(|(c, _)| c.latest_restorable_reg(url));
                    if let Some((c, _)) = claim {
                        if let Some((reg_id, reg_status)) = restored {
                            c.slots.insert(
                                url.to_string(),
                                ClaimSlot {
                                    id: reg_id,
                                    displaced: Vec::new(),
                                },
                            );
                            entry.insert(reg_status);
                            return;
                        }
                        c.slots.remove(url);
                    }
                    entry.remove();
                }
            },
            Entry::Vacant(entry) => match status {
                Some(status) if claim.is_none() => {
                    entry.insert(status);
                }
                Some(terminal) if current_removal && !is_in_flight(&terminal) => {
                    if let Some((c, id)) = claim {
                        c.slots.insert(
                            url.to_string(),
                            ClaimSlot {
                                id,
                                displaced: Vec::new(),
                            },
                        );
                    }
                    entry.insert(terminal);
                }
                _ => {}
            },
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
        claims: Weak<Claims>,
    ) {
        const CLEANUP_INTERVAL: Duration = Duration::from_secs(60); // Run every minute
        const STATUS_TTL: u64 = 300; // 5 minutes in seconds

        loop {
            tokio::time::sleep(CLEANUP_INTERVAL).await;
            let (Some(status_map), Some(claims)) = (status_map.upgrade(), claims.upgrade()) else {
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
                    claims.slots.remove(key);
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
