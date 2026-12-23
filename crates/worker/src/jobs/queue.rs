use std::{
    collections::{HashSet, VecDeque},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, OnceLock, Weak,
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

use self::slots::{InFlightSlot, Kept, Outcomes, StatusTrack, Waiter, WaiterSlot};
use super::WorkerJobAsker;
use crate::{registry::WorkerId, worker::JobStatus};

const REPLACE_PREFIX: &str = "replace:";

fn replace_key(worker_id: &str) -> String {
    format!("{REPLACE_PREFIX}{worker_id}")
}

fn is_active(status: &JobStatus) -> bool {
    matches!(status.status.as_str(), "pending" | "processing")
}

fn can_write(
    cur: Option<(u64, bool, &JobStatus)>,
    max_ok: u64,
    seq: u64,
    allow_older_removal: bool,
) -> bool {
    match cur {
        Some((owner, _, _)) if owner == seq => true,
        Some((owner, owner_is_removal, st)) => {
            !is_active(st)
                && seq > max_ok
                && (owner < seq || (allow_older_removal && !owner_is_removal))
        }
        None => seq > max_ok,
    }
}

fn can_clear(
    owner: Option<(u64, &'static str)>,
    owner_is_removal: bool,
    entry: &JobStatus,
    job_type: &str,
    clears_owner_removal: bool,
    seq: u64,
    retire_only: bool,
) -> bool {
    match owner {
        Some((o, t)) if t == entry.job_type => {
            (!retire_only && o == seq)
                || (!is_active(entry)
                    && if owner_is_removal {
                        clears_owner_removal
                    } else {
                        o < seq
                    })
        }
        _ => {
            (!retire_only && entry.job_type == job_type)
                || (!is_active(entry) && (!owner_is_removal || clears_owner_removal))
        }
    }
}

fn registration_retires_removal(
    reg_seq: u64,
    registered_ids: &[String],
    registered_fresh_id: bool,
    rem_seq: u64,
    rem_pins: Option<&HashSet<String>>,
) -> bool {
    match rem_pins {
        Some(pins) if !registered_ids.is_empty() => {
            !registered_ids.iter().any(|reg_id| pins.contains(reg_id))
        }
        _ => registered_fresh_id && rem_seq <= reg_seq,
    }
}

fn pins_overlap(a: Option<&HashSet<String>>, b: Option<&HashSet<String>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.iter().any(|id| b.contains(id)),
        _ => true,
    }
}

fn owns_claim(owner: Option<u64>, entry: &JobStatus, job_type: &str, claim_seq: u64) -> bool {
    entry.job_type == job_type
        && if claim_seq != 0 {
            owner == Some(claim_seq)
        } else {
            owner.is_none()
        }
}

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
    /// Worker id this job targets (e.g. `ReplaceById` or a worker-scoped `PATCH`), binding its
    /// status to that worker.
    fn target_worker_id(&self) -> Option<&str> {
        None
    }
    /// Whether a successful unscoped completion always registers a fresh worker identity.
    fn registers_fresh_identity(&self) -> bool {
        false
    }
    /// Worker ids this job is pinned to: a removal's pins, the worker an update names. Its URL
    /// status shows to them alone; `None` takes the whole URL.
    fn pinned_worker_ids(&self) -> Option<HashSet<String>> {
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
    /// Whether a registration's recorded workers still stand in the host, checked under the
    /// queue's status locks so a successor imported meanwhile cannot have its removal retired.
    fn registration_stands(&self, _job: &Self::Job, _registered_ids: &[String]) -> bool {
        true
    }
}

/// The cancel marks available to a running job.
pub struct JobRun<'a> {
    pub cancelled_before_start: &'a DashSet<WorkerId>,
    pub own_id: Option<&'a WorkerId>,
    pub ended_by_delete: &'a AtomicBool,
    pub registered_fresh_id: &'a AtomicBool,
    pub registered_worker_ids: &'a OnceLock<Vec<String>>,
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

/// Token proving ownership of a URL claim returned by [`JobQueue::claim_if_idle`].
#[derive(Debug, PartialEq, Eq)]
pub struct ClaimToken(u64);

/// Queues jobs for a host and tracks their status and outcomes.
pub struct JobQueue<H: JobHost> {
    tx: mpsc::Sender<Queued<H::Job>>,
    host: Weak<H>,
    status_map: Arc<DashMap<String, JobStatus>>,
    track: Arc<StatusTrack>,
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
    slot: InFlightSlot,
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

    pub type Pins = Arc<HashSet<String>>;

    pub struct UnownedJob {
        pub seq: u64,
        pub job_type: &'static str,
        pub is_removal: bool,
        pub pins: Option<Pins>,
        pub suppressed: bool,
    }

    impl UnownedJob {
        fn new(
            seq: u64,
            job_type: &'static str,
            is_removal: bool,
            pins: Option<Pins>,
            suppressed: bool,
        ) -> Self {
            Self {
                seq,
                job_type,
                is_removal,
                pins,
                suppressed,
            }
        }
    }

    pub struct DeferredRemoval {
        pub seq: u64,
        pub job_type: &'static str,
        pub error: String,
        pub pins: Option<Pins>,
    }

    #[derive(Default)]
    pub struct UrlMeta {
        pub owner: Option<(u64, &'static str)>,
        pub owner_active: bool,
        pub owner_is_removal: bool,
        pub owner_pins: Option<Pins>,
        pub unowned: Vec<UnownedJob>,
        pub max_ok: u64,
        pub removal_max_ok: u64,
        pub deferred_removal_errs: Vec<DeferredRemoval>,
    }

    impl UrlMeta {
        pub(super) fn is_empty(&self) -> bool {
            self.owner.is_none() && self.unowned.is_empty()
        }

        pub(super) fn has_in_flight(&self) -> bool {
            self.owner_active || !self.unowned.is_empty()
        }

        pub(super) fn owner_seq(&self) -> Option<u64> {
            self.owner.map(|(seq, _)| seq)
        }

        pub(super) fn max_ok_for(&self, is_removal: bool) -> u64 {
            if is_removal {
                self.removal_max_ok
            } else {
                self.max_ok
            }
        }

        pub(super) fn set_owner(
            &mut self,
            seq: u64,
            job_type: &'static str,
            active: bool,
            is_removal: bool,
            pins: Option<Pins>,
        ) {
            self.owner = Some((seq, job_type));
            self.owner_active = active;
            self.owner_is_removal = is_removal;
            self.owner_pins = pins;
        }

        pub(super) fn clear_owner(&mut self) {
            self.owner = None;
            self.owner_active = false;
            self.owner_is_removal = false;
            self.owner_pins = None;
        }

        pub(super) fn record_deferred_removal(&mut self, deferred: DeferredRemoval) {
            if let Some(existing) = self
                .deferred_removal_errs
                .iter_mut()
                .find(|entry| entry.pins == deferred.pins)
            {
                if deferred.seq > existing.seq {
                    *existing = deferred;
                }
            } else {
                self.deferred_removal_errs.push(deferred);
            }
        }

        pub(super) fn take_deferred_removal(&mut self) -> Option<DeferredRemoval> {
            let removal_max_ok = self.removal_max_ok;
            self.deferred_removal_errs
                .drain(..)
                .filter(|entry| entry.seq > removal_max_ok)
                .max_by_key(|entry| entry.seq)
        }

        pub(super) fn take_overlapping_deferred_removal(
            &mut self,
            failing_pins: Option<&HashSet<String>>,
        ) -> Option<DeferredRemoval> {
            let removal_max_ok = self.removal_max_ok;
            let mut best: Option<DeferredRemoval> = None;
            let mut kept = Vec::new();
            for entry in self.deferred_removal_errs.drain(..) {
                if entry.seq <= removal_max_ok {
                    continue;
                }
                if pins_overlap(entry.pins.as_deref(), failing_pins) {
                    if best.as_ref().is_none_or(|cur| entry.seq > cur.seq) {
                        best = Some(entry);
                    }
                } else {
                    kept.push(entry);
                }
            }
            self.deferred_removal_errs = kept;
            best
        }

        pub(super) fn remove_unowned(&mut self, seq: u64) {
            self.unowned.retain(|job| job.seq != seq);
        }

        pub(super) fn take_unowned(&mut self, seq: u64) -> Option<UnownedJob> {
            let pos = self.unowned.iter().position(|job| job.seq == seq)?;
            Some(self.unowned.swap_remove(pos))
        }

        pub(super) fn is_suppressed(&self, seq: u64) -> bool {
            self.unowned
                .iter()
                .any(|job| job.seq == seq && job.suppressed)
        }

        pub(super) fn take_suppressed(&mut self, seq: u64) -> bool {
            let Some(pos) = self
                .unowned
                .iter()
                .position(|job| job.seq == seq && job.suppressed)
            else {
                return false;
            };
            self.unowned.swap_remove(pos);
            true
        }
    }

    pub struct StatusTrack {
        pub status: Arc<DashMap<String, JobStatus>>,
        pub urls: DashMap<String, UrlMeta>,
        pub replace_keys: DashMap<String, Vec<String>>,
        next_seq: AtomicU64,
    }

    impl StatusTrack {
        pub(super) fn new(status: Arc<DashMap<String, JobStatus>>) -> Self {
            Self {
                status,
                urls: DashMap::new(),
                replace_keys: DashMap::new(),
                next_seq: AtomicU64::new(0),
            }
        }

        pub(super) fn next_seq(&self) -> u64 {
            self.next_seq.fetch_add(1, Ordering::Relaxed) + 1
        }

        fn record_replace_key(replace_keys: &DashMap<String, Vec<String>>, url: &str, sk: &str) {
            let mut keys = replace_keys.entry(url.to_string()).or_default();
            if !keys.iter().any(|k| k == sk) {
                keys.push(sk.to_string());
            }
        }

        pub(super) fn prune_replace_key(&self, url: &str, sk: &str) {
            if let Entry::Occupied(mut keys) = self.replace_keys.entry(url.to_string()) {
                keys.get_mut().retain(|k| k != sk);
                if keys.get().is_empty() {
                    keys.remove();
                }
            }
        }

        pub(super) fn drop_unowned(&self, key: &str, seq: u64) {
            if let Entry::Occupied(mut meta) = self.urls.entry(key.to_string()) {
                meta.get_mut().remove_unowned(seq);
                if meta.get().is_empty() {
                    meta.remove();
                }
            }
        }

        pub(super) fn claim(
            &self,
            url: &str,
            guard_type: &'static str,
            job_type: &'static str,
            is_removal: bool,
            pins: Option<HashSet<String>>,
        ) -> Option<u64> {
            let seq = self.next_seq();
            Self::claim_in(
                &self.status,
                &self.urls,
                url,
                guard_type,
                job_type,
                is_removal,
                pins.map(Arc::new),
                seq,
            )
            .then_some(seq)
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "claims one URL under the status and metadata locks"
        )]
        pub(super) fn claim_in(
            status_map: &DashMap<String, JobStatus>,
            urls: &DashMap<String, UrlMeta>,
            url: &str,
            guard_type: &'static str,
            job_type: &'static str,
            is_removal: bool,
            pins: Option<Pins>,
            seq: u64,
        ) -> bool {
            let entry = match status_map.entry(url.to_string()) {
                Entry::Occupied(e) if e.get().job_type == guard_type && is_active(e.get()) => {
                    return false;
                }
                entry => entry,
            };
            let mut meta = match urls.entry(url.to_string()) {
                Entry::Occupied(m) if m.get().unowned.iter().any(|u| u.job_type == guard_type) => {
                    return false;
                }
                meta => meta.or_default(),
            };
            if matches!(&entry, Entry::Occupied(e) if is_active(e.get())) {
                if let Some((prev_seq, prev_type)) = meta.owner.take() {
                    let prev_is_removal = meta.owner_is_removal;
                    let prev_pins = meta.owner_pins.take();
                    meta.unowned.push(UnownedJob::new(
                        prev_seq,
                        prev_type,
                        prev_is_removal,
                        prev_pins,
                        false,
                    ));
                }
            }
            let _status = entry.insert(JobStatus::pending(job_type, url));
            meta.set_owner(seq, job_type, true, is_removal, pins);
            drop(meta);
            drop(_status);
            true
        }

        pub(super) fn claim_unless_in_flight(
            &self,
            url: &str,
            job_type: &'static str,
            is_removal: bool,
            pins: Option<HashSet<String>>,
        ) -> Option<u64> {
            let seq = self.next_seq();
            Self::claim_unless_in_flight_in(
                &self.status,
                &self.urls,
                url,
                job_type,
                is_removal,
                pins.map(Arc::new),
                seq,
            )
            .then_some(seq)
        }

        pub(super) fn claim_unless_in_flight_in(
            status_map: &DashMap<String, JobStatus>,
            urls: &DashMap<String, UrlMeta>,
            url: &str,
            job_type: &'static str,
            is_removal: bool,
            pins: Option<Pins>,
            seq: u64,
        ) -> bool {
            let entry = match status_map.entry(url.to_string()) {
                Entry::Occupied(e) if is_active(e.get()) => return false,
                entry => entry,
            };
            let mut meta = match urls.entry(url.to_string()) {
                Entry::Occupied(m) if !m.get().unowned.is_empty() => return false,
                meta => meta.or_default(),
            };
            let _status = entry.insert(JobStatus::pending(job_type, url));
            meta.set_owner(seq, job_type, true, is_removal, pins);
            drop(meta);
            drop(_status);
            true
        }

        fn clear_or_restore(
            entry: Entry<'_, String, JobStatus>,
            url: &str,
            meta: &mut UrlMeta,
        ) -> bool {
            if let Some(deferred) = meta.take_deferred_removal() {
                let _status =
                    entry.insert(JobStatus::failed(deferred.job_type, url, deferred.error));
                meta.set_owner(deferred.seq, deferred.job_type, false, true, deferred.pins);
                false
            } else {
                meta.clear_owner();
                if let Entry::Occupied(e) = entry {
                    e.remove();
                }
                true
            }
        }

        pub(super) fn clear_claim(&self, url: &str, job_type: &'static str, seq: u64) {
            let entry = self.status.entry(url.to_string());
            let Entry::Occupied(mut meta) = self.urls.entry(url.to_string()) else {
                if let Entry::Occupied(e) = entry {
                    if seq == 0 && e.get().job_type == job_type {
                        e.remove();
                    }
                }
                return;
            };
            let owned = match &entry {
                Entry::Occupied(e) => owns_claim(meta.get().owner_seq(), e.get(), job_type, seq),
                Entry::Vacant(_) => seq != 0 && meta.get().owner_seq() == Some(seq),
            };
            if owned {
                Self::clear_or_restore(entry, url, meta.get_mut());
            }
            if seq != 0 {
                if meta.get().owner_seq() == Some(seq) {
                    meta.get_mut().clear_owner();
                    meta.get_mut().deferred_removal_errs.clear();
                }
                meta.get_mut().remove_unowned(seq);
            }
            if meta.get().is_empty() {
                meta.remove();
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "admits one job under the status and metadata locks"
        )]
        pub(super) fn admit(
            self: &Arc<Self>,
            url: &str,
            job_type: &'static str,
            reg_type: &'static str,
            is_removal: bool,
            claimed: Option<u64>,
            target_worker_id: Option<&str>,
            pins: Option<HashSet<String>>,
        ) -> InFlightSlot {
            let seq = self.next_seq();
            let pins = pins.map(Arc::new);
            let status_key = target_worker_id.map(replace_key);
            if let Some(sk) = status_key.as_deref() {
                if claimed.is_none() {
                    let mut meta = self.urls.entry(url.to_string()).or_default();
                    meta.unowned
                        .push(UnownedJob::new(seq, job_type, false, None, false));
                    drop(meta);
                }
                Self::admit_key_with_index(
                    &self.status,
                    &self.urls,
                    Some(&self.replace_keys),
                    sk,
                    url,
                    job_type,
                    reg_type,
                    is_removal,
                    None,
                    None,
                    seq,
                    true,
                );
                if let Some(claim_seq) = claimed {
                    let entry = self.status.entry(url.to_string());
                    let mut meta = self.urls.entry(url.to_string()).or_default();
                    meta.unowned
                        .push(UnownedJob::new(seq, job_type, false, None, false));
                    let owned = match &entry {
                        Entry::Occupied(e) => {
                            owns_claim(meta.owner_seq(), e.get(), job_type, claim_seq)
                        }
                        Entry::Vacant(_) => meta.owner_seq() == Some(claim_seq),
                    };
                    if owned {
                        Self::clear_or_restore(entry, url, &mut meta);
                    }
                    if meta.owner_seq() == Some(claim_seq) {
                        meta.clear_owner();
                        meta.deferred_removal_errs.clear();
                    }
                    meta.remove_unowned(claim_seq);
                }
            } else {
                Self::admit_key(
                    &self.status,
                    &self.urls,
                    url,
                    url,
                    job_type,
                    reg_type,
                    is_removal,
                    pins.clone(),
                    claimed,
                    seq,
                    false,
                );
            }
            InFlightSlot {
                track: Arc::clone(self),
                key: url.to_string(),
                seq,
                status_key,
                is_removal,
                pins,
                armed: true,
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "admits one job under the status entry lock"
        )]
        pub(super) fn admit_key(
            status_map: &DashMap<String, JobStatus>,
            urls: &DashMap<String, UrlMeta>,
            target: &str,
            url: &str,
            job_type: &'static str,
            reg_type: &'static str,
            is_removal: bool,
            pins: Option<Pins>,
            claimed: Option<u64>,
            seq: u64,
            scoped: bool,
        ) {
            Self::admit_key_with_index(
                status_map, urls, None, target, url, job_type, reg_type, is_removal, pins, claimed,
                seq, scoped,
            );
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "admits one job under the status entry lock"
        )]
        fn admit_key_with_index(
            status_map: &DashMap<String, JobStatus>,
            urls: &DashMap<String, UrlMeta>,
            replace_keys: Option<&DashMap<String, Vec<String>>>,
            target: &str,
            url: &str,
            job_type: &'static str,
            reg_type: &'static str,
            is_removal: bool,
            pins: Option<Pins>,
            claimed: Option<u64>,
            seq: u64,
            scoped: bool,
        ) {
            let entry = status_map.entry(target.to_string());
            let mut meta = urls.entry(target.to_string()).or_default();
            if let Some(claim_seq) = claimed {
                let was_suppressed = meta
                    .take_unowned(claim_seq)
                    .is_some_and(|job| job.suppressed);
                if was_suppressed {
                    meta.unowned
                        .push(UnownedJob::new(seq, job_type, is_removal, pins, true));
                } else {
                    match entry {
                        Entry::Occupied(mut e)
                            if owns_claim(meta.owner_seq(), e.get(), job_type, claim_seq)
                                || !is_active(e.get()) =>
                        {
                            e.insert(JobStatus::pending(job_type, url));
                            meta.set_owner(seq, job_type, true, is_removal, pins);
                            if let Some(index) = replace_keys {
                                Self::record_replace_key(index, url, target);
                            }
                        }
                        Entry::Occupied(_) => meta
                            .unowned
                            .push(UnownedJob::new(seq, job_type, is_removal, pins, false)),
                        Entry::Vacant(e) => {
                            let _status = e.insert(JobStatus::pending(job_type, url));
                            meta.set_owner(seq, job_type, true, is_removal, pins);
                            if let Some(index) = replace_keys {
                                Self::record_replace_key(index, url, target);
                            }
                            drop(meta);
                            drop(_status);
                        }
                    }
                }
            } else if !scoped
                && matches!(&entry, Entry::Occupied(e) if e.get().job_type == reg_type && is_active(e.get()))
            {
                meta.unowned
                    .push(UnownedJob::new(seq, job_type, is_removal, pins, false));
            } else {
                if matches!(&entry, Entry::Occupied(e) if is_active(e.get())) {
                    if let Some((prev_seq, prev_type)) = meta.owner.take() {
                        let prev_is_removal = meta.owner_is_removal;
                        let prev_pins = meta.owner_pins.take();
                        meta.unowned.push(UnownedJob::new(
                            prev_seq,
                            prev_type,
                            prev_is_removal,
                            prev_pins,
                            false,
                        ));
                    }
                }
                let _status = entry.insert(JobStatus::pending(job_type, url));
                meta.set_owner(seq, job_type, true, is_removal, pins);
                if let Some(index) = replace_keys {
                    Self::record_replace_key(index, url, target);
                }
                drop(meta);
                drop(_status);
            }
        }

        pub(super) fn start(&self, url: &str, job_type: &'static str, slot: &InFlightSlot) {
            let target = slot.status_key.as_deref().unwrap_or(url);
            let entry = self.status.entry(target.to_string());
            let mut meta = self.urls.entry(target.to_string()).or_default();
            if meta.is_suppressed(slot.seq) {
                return;
            }
            let cur = match &entry {
                Entry::Occupied(e) => Some((
                    meta.owner_seq().unwrap_or(0),
                    meta.owner_is_removal,
                    e.get(),
                )),
                Entry::Vacant(_) => None,
            };
            if can_write(cur, meta.max_ok_for(slot.is_removal), slot.seq, false) {
                let pins = meta
                    .take_unowned(slot.seq)
                    .and_then(|job| job.pins)
                    .or_else(|| slot.pins.clone());
                let _status = entry.insert(JobStatus::processing(job_type, url));
                meta.set_owner(slot.seq, job_type, true, slot.is_removal, pins);
                drop(meta);
                drop(_status);
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "finishes one status key under the status and metadata locks"
        )]
        fn finish_key(
            &self,
            key: &str,
            url: &str,
            job_type: &'static str,
            reg_type: &'static str,
            slot: &InFlightSlot,
            result: Option<&Result<String, String>>,
            retire_only: bool,
            registered_fresh_id: bool,
            registered_ids: &[String],
            registration_stands: impl FnOnce() -> bool,
        ) -> bool {
            let (seq, is_removal) = (slot.seq, slot.is_removal);
            let is_unscoped_reg = job_type == reg_type && !retire_only && slot.status_key.is_none();
            let entry = self.status.entry(key.to_string());
            let mut meta = self.urls.entry(key.to_string()).or_default();
            if is_removal && meta.take_suppressed(seq) {
                let status_absent = if meta.owner_seq() == Some(seq) {
                    Self::clear_or_restore(entry, url, &mut meta)
                } else {
                    matches!(entry, Entry::Vacant(_))
                };
                let empty = meta.is_empty();
                if empty && status_absent && key.starts_with(REPLACE_PREFIX) {
                    self.prune_replace_key(url, key);
                }
                drop(meta);
                if empty {
                    self.urls.remove_if(key, |_, m| m.is_empty());
                }
                return true;
            }
            let status_absent = match result {
                Some(Ok(_)) => {
                    let stands = !is_unscoped_reg || registration_stands();
                    let registered_ids: &[String] = if stands { registered_ids } else { &[] };
                    let registered_fresh_id = stands && registered_fresh_id;
                    let advances_removal = is_removal || (is_unscoped_reg && registered_fresh_id);
                    meta.max_ok = meta.max_ok.max(seq);
                    if advances_removal {
                        let removal_max_ok = meta.removal_max_ok.max(seq);
                        meta.removal_max_ok = removal_max_ok;
                        meta.deferred_removal_errs
                            .retain(|d| d.seq > removal_max_ok);
                    }
                    let mut suppress_active_owner = false;
                    if is_unscoped_reg {
                        meta.deferred_removal_errs.retain(|d| {
                            !registration_retires_removal(
                                seq,
                                registered_ids,
                                registered_fresh_id,
                                d.seq,
                                d.pins.as_deref(),
                            )
                        });
                        for job in &mut meta.unowned {
                            if job.is_removal
                                && registration_retires_removal(
                                    seq,
                                    registered_ids,
                                    registered_fresh_id,
                                    job.seq,
                                    job.pins.as_deref(),
                                )
                            {
                                job.suppressed = true;
                            }
                        }
                        if meta.owner_active
                            && meta.owner_is_removal
                            && meta.owner.is_some_and(|(o_seq, _)| {
                                registration_retires_removal(
                                    seq,
                                    registered_ids,
                                    registered_fresh_id,
                                    o_seq,
                                    meta.owner_pins.as_deref(),
                                )
                            })
                        {
                            if let Some((o_seq, o_type)) = meta.owner.take() {
                                let o_pins = meta.owner_pins.take();
                                meta.unowned
                                    .push(UnownedJob::new(o_seq, o_type, true, o_pins, true));
                            }
                            meta.owner_active = false;
                            meta.owner_is_removal = false;
                            suppress_active_owner = true;
                        }
                    }
                    let clears_owner_removal = if is_removal {
                        meta.owner.is_none_or(|(o_seq, _)| o_seq < seq)
                    } else if is_unscoped_reg {
                        match meta.owner {
                            Some((o_seq, _)) => registration_retires_removal(
                                seq,
                                registered_ids,
                                registered_fresh_id,
                                o_seq,
                                meta.owner_pins.as_deref(),
                            ),
                            None => registered_fresh_id,
                        }
                    } else {
                        false
                    };
                    let clear = suppress_active_owner
                        || match &entry {
                            Entry::Occupied(e) => can_clear(
                                meta.owner,
                                meta.owner_is_removal,
                                e.get(),
                                job_type,
                                clears_owner_removal,
                                seq,
                                retire_only,
                            ),
                            Entry::Vacant(_) => !retire_only && meta.owner_seq() == Some(seq),
                        };
                    if clear {
                        Self::clear_or_restore(entry, url, &mut meta)
                    } else {
                        matches!(entry, Entry::Vacant(_))
                    }
                }
                Some(Err(error)) if !retire_only => {
                    let cur = match &entry {
                        Entry::Occupied(e) => Some((
                            meta.owner_seq().unwrap_or(0),
                            meta.owner_is_removal,
                            e.get(),
                        )),
                        Entry::Vacant(_) => None,
                    };
                    let watermark = meta.max_ok_for(is_removal);
                    let job_pins = meta
                        .unowned
                        .iter()
                        .find(|job| job.seq == seq)
                        .and_then(|job| job.pins.as_deref())
                        .or(slot.pins.as_deref());
                    let allow_older_removal =
                        is_removal && pins_overlap(job_pins, meta.owner_pins.as_deref());
                    if can_write(cur, watermark, seq, allow_older_removal) {
                        let pins = meta
                            .take_unowned(seq)
                            .and_then(|job| job.pins)
                            .or_else(|| slot.pins.clone());
                        // An overlapping removal's failure outranks a non-removal's in both orders.
                        let deferred = if is_removal {
                            let removal_max_ok = meta.removal_max_ok;
                            meta.deferred_removal_errs.retain(|d| {
                                d.seq > removal_max_ok
                                    && !pins_overlap(d.pins.as_deref(), pins.as_deref())
                            });
                            None
                        } else {
                            meta.take_overlapping_deferred_removal(pins.as_deref())
                        };
                        let (owner, kind, removal, message, owner_pins) = match deferred {
                            Some(d) => (d.seq, d.job_type, true, d.error, d.pins),
                            None => (seq, job_type, is_removal, error.clone(), pins),
                        };
                        let _status = entry.insert(JobStatus::failed(kind, url, message));
                        meta.set_owner(owner, kind, false, removal, owner_pins);
                        drop(meta);
                        drop(_status);
                        return false;
                    }
                    if is_removal
                        && seq > watermark
                        && matches!(
                            &entry,
                            Entry::Occupied(e) if is_active(e.get()) && !meta.owner_is_removal
                        )
                    {
                        let pins = meta
                            .take_unowned(seq)
                            .and_then(|job| job.pins)
                            .or_else(|| slot.pins.clone());
                        meta.record_deferred_removal(DeferredRemoval {
                            seq,
                            job_type,
                            error: error.clone(),
                            pins,
                        });
                    }
                    matches!(entry, Entry::Vacant(_))
                }
                _ => matches!(entry, Entry::Vacant(_)),
            };
            meta.remove_unowned(seq);
            let empty = meta.is_empty();
            if empty && status_absent && key.starts_with(REPLACE_PREFIX) {
                self.prune_replace_key(url, key);
            }
            drop(meta);
            if empty {
                self.urls.remove_if(key, |_, m| m.is_empty());
            }
            false
        }

        fn retire_replacements(&self, url: &str, seq: u64, pins: Option<&HashSet<String>>) {
            let Some(keys) = self.replace_keys.get(url).map(|entry| entry.clone()) else {
                return;
            };
            for rk in keys {
                if let Some(pins) = pins {
                    if !rk
                        .strip_prefix(REPLACE_PREFIX)
                        .is_some_and(|id| pins.contains(id))
                    {
                        continue;
                    }
                }
                let entry = self.status.entry(rk.clone());
                match self.urls.entry(rk.clone()) {
                    Entry::Occupied(mut meta) => {
                        let status_absent = match entry {
                            Entry::Occupied(e)
                                if e.get().worker_url == url
                                    && !is_active(e.get())
                                    && meta.get().owner_seq().unwrap_or(0) < seq =>
                            {
                                e.remove();
                                meta.get_mut().clear_owner();
                                true
                            }
                            Entry::Occupied(_) => false,
                            Entry::Vacant(_) => true,
                        };
                        if status_absent && meta.get().is_empty() {
                            self.prune_replace_key(url, &rk);
                            meta.remove();
                        }
                    }
                    Entry::Vacant(_) => {
                        if matches!(entry, Entry::Vacant(_)) {
                            self.prune_replace_key(url, &rk);
                        }
                    }
                }
            }
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "finishes one job across its URL and optional scoped replacement key"
        )]
        pub(super) fn finish(
            &self,
            url: &str,
            job_type: &'static str,
            reg_type: &'static str,
            result: &Result<String, String>,
            registered_fresh_id: bool,
            registered_ids: &[String],
            registration_stands: impl FnOnce() -> bool,
            slot: &mut InFlightSlot,
        ) {
            let suppressed = if let Some(sk) = &slot.status_key {
                self.finish_key(
                    url,
                    url,
                    job_type,
                    reg_type,
                    slot,
                    result.is_ok().then_some(result),
                    true,
                    false,
                    &[],
                    || true,
                );
                self.finish_key(
                    sk,
                    url,
                    job_type,
                    reg_type,
                    slot,
                    Some(result),
                    false,
                    false,
                    &[],
                    || true,
                )
            } else {
                self.finish_key(
                    url,
                    url,
                    job_type,
                    reg_type,
                    slot,
                    Some(result),
                    false,
                    registered_fresh_id,
                    registered_ids,
                    registration_stands,
                )
            };
            slot.armed = false;
            if slot.status_key.is_none() && result.is_ok() && (!suppressed || slot.pins.is_some()) {
                self.retire_replacements(url, slot.seq, slot.pins.as_deref());
            }
        }
    }

    pub struct InFlightSlot {
        pub track: Arc<StatusTrack>,
        pub key: String,
        pub seq: u64,
        pub status_key: Option<String>,
        pub is_removal: bool,
        pub pins: Option<Pins>,
        pub armed: bool,
    }

    impl Drop for InFlightSlot {
        fn drop(&mut self) {
            if !self.armed {
                return;
            }
            self.track.drop_unowned(&self.key, self.seq);
            if let Some(sk) = &self.status_key {
                self.track.drop_unowned(sk, self.seq);
            }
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
    url: String,
    job_type: &'static str,
    seq: u64,
    held: bool,
    refused: bool,
}

impl<H: JobHost> Drop for Claim<'_, H> {
    fn drop(&mut self) {
        if self.held {
            return;
        }
        self.queue
            .track
            .clear_claim(&self.url, self.job_type, self.seq);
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
        let track = Arc::new(StatusTrack::new(status_map.clone()));
        let concurrency_limit = Arc::new(Semaphore::new(config.max_concurrent_jobs));
        let outcomes: Outcomes = Arc::new(DashMap::new());
        let kept: Arc<DashMap<String, Kept<H::Job>>> = Arc::new(DashMap::new());
        let cancelled_before_start = Arc::new(DashSet::new());

        let queue = Arc::new(Self {
            tx,
            host: host.clone(),
            status_map,
            track: track.clone(),
            concurrency_limit: concurrency_limit.clone(),
            outcomes: outcomes.clone(),
            next_waiter_id: AtomicU64::new(1),
            kept: kept.clone(),
            cancelled_before_start: cancelled_before_start.clone(),
            mark_holders: DashMap::new(),
        });

        let host = host.clone();
        let status = track.clone();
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

        let cleanup_track = Arc::downgrade(&track);
        #[expect(
            clippy::disallowed_methods,
            reason = "Status cleanup expires terminal records at regular intervals"
        )]
        tokio::spawn(async move {
            Self::cleanup_old_statuses(cleanup_track).await;
        });

        queue
    }

    /// Returns the number of queued jobs and the number of free dispatcher permits.
    pub fn get_load_info(&self) -> (usize, usize) {
        let queue_depth = self.tx.max_capacity() - self.tx.capacity();
        let available_permits = self.concurrency_limit.available_permits();
        (queue_depth, available_permits)
    }

    fn make_claim(&self, job: &H::Job, seq: u64) -> Claim<'_, H> {
        Claim {
            queue: self,
            url: job.key().to_string(),
            job_type: job.job_type(),
            seq,
            held: false,
            refused: false,
        }
    }

    /// Only the caller that holds the claim can prepare the job and pass it to
    /// [`Self::submit_claimed`].
    pub fn claim_if_idle(&self, job: &H::Job) -> Option<ClaimToken> {
        self.track
            .claim(
                job.key(),
                job.job_type(),
                job.job_type(),
                job.is_removal(),
                job.pinned_worker_ids(),
            )
            .map(ClaimToken)
    }

    /// Submit a job whose URL the caller claimed with [`Self::claim_if_idle`].
    /// A submission refused or dropped before it holds a slot owns no job, so
    /// its claim goes with it, even if the returned future is dropped before its first poll.
    pub fn submit_claimed(
        &self,
        job: H::Job,
        claim: ClaimToken,
    ) -> impl std::future::Future<Output = Result<(), String>> + '_ {
        let claim = self.make_claim(&job, claim.0);
        async move { self.submit_inner(job, Some(claim), None).await }
    }

    /// `Ok(false)` when a job of any type is in flight; the caller's next occasion submits again.
    pub async fn submit_unless_in_flight(&self, job: H::Job) -> Result<bool, String> {
        let Some(seq) = self.track.claim_unless_in_flight(
            job.key(),
            job.job_type(),
            job.is_removal(),
            job.pinned_worker_ids(),
        ) else {
            return Ok(false);
        };
        let claim = self.make_claim(&job, seq);
        self.submit_inner(job, Some(claim), None)
            .await
            .map(|()| true)
    }

    /// `Ok(false)` when a registration holds the URL; any other entry (another type's, or an ended
    /// job's) is taken.
    pub async fn submit_unless_registering(&self, job: H::Job) -> Result<bool, String> {
        let Some(seq) = self.track.claim(
            job.key(),
            H::Job::REGISTRATION_TYPE,
            job.job_type(),
            job.is_removal(),
            job.pinned_worker_ids(),
        ) else {
            return Ok(false);
        };
        let claim = self.make_claim(&job, seq);
        self.submit_inner(job, Some(claim), None)
            .await
            .map(|()| true)
    }

    /// Returns `Ok(true)` when it submits from the same group it kept; non-removals share a group
    /// and removals are grouped by asker.
    pub async fn submit_or_defer(&self, job: H::Job) -> Result<bool, String> {
        let worker_url = job.key().to_string();
        if let Some(seq) = self.track.claim_unless_in_flight(
            &worker_url,
            job.job_type(),
            job.is_removal(),
            job.pinned_worker_ids(),
        ) {
            let claim = self.make_claim(&job, seq);
            return self
                .submit_inner(job, Some(claim), None)
                .await
                .map(|()| true);
        }
        let removal_asker = job.is_removal().then(|| job.asker().cloned());
        Self::keep(&self.kept, &worker_url, job);
        let mut taken_seq = 0;
        let Some(next) = Self::take_next(&self.kept, &worker_url, |next| {
            self.track
                .claim_unless_in_flight(
                    &worker_url,
                    next.job_type(),
                    next.is_removal(),
                    next.pinned_worker_ids(),
                )
                .inspect(|&seq| taken_seq = seq)
                .is_some()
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
        let claim = self.make_claim(&next, taken_seq);
        // Declared before the guard, so dropped after it: the job is put back first, then the
        // submission's claim goes and starts the kept jobs' turn.
        let submission = pin!(self.submit_inner(next.clone(), Some(claim), None));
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
        let track = self.track.clone();
        let kept = self.kept.clone();
        let marks = self.cancelled_before_start.clone();
        // Like a job's task, this one is not waited for at shutdown.
        runtime.spawn(async move {
            if let Some(host) = host.upgrade() {
                Self::run_kept(&url, &host, &track, &kept, &marks).await;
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
        track: &Arc<StatusTrack>,
        kept: &DashMap<String, Kept<H::Job>>,
        cancelled_before_start: &DashSet<WorkerId>,
    ) {
        let mut seq = 0;
        while let Some(job) = Self::take_next(kept, worker_url, |next| {
            track
                .claim_unless_in_flight(
                    worker_url,
                    next.job_type(),
                    next.is_removal(),
                    next.pinned_worker_ids(),
                )
                .inspect(|&s| seq = s)
                .is_some()
        }) {
            let mut slot = if job.target_worker_id().is_some() {
                track.admit(
                    worker_url,
                    job.job_type(),
                    H::Job::REGISTRATION_TYPE,
                    job.is_removal(),
                    Some(seq),
                    job.target_worker_id(),
                    job.pinned_worker_ids(),
                )
            } else {
                InFlightSlot {
                    track: Arc::clone(track),
                    key: worker_url.to_string(),
                    seq,
                    status_key: None,
                    is_removal: job.is_removal(),
                    pins: job.pinned_worker_ids().map(Arc::new),
                    armed: true,
                }
            };
            let job_type = job.job_type();
            debug!(
                asker = job.asker().map(field::debug),
                "Running the {} job kept for worker={} while another job held the URL",
                job_type,
                H::Job::shown_key(job_type, worker_url)
            );
            track.start(worker_url, job_type, &slot);
            let own_id = host.mark_id(&job);
            let ended_by_delete = AtomicBool::new(false);
            let registered_fresh_id = AtomicBool::new(job.registers_fresh_identity());
            let registered_worker_ids = OnceLock::new();
            let run = JobRun {
                cancelled_before_start,
                own_id: own_id.as_ref(),
                ended_by_delete: &ended_by_delete,
                registered_fresh_id: &registered_fresh_id,
                registered_worker_ids: &registered_worker_ids,
            };
            let result = host.execute(&job, &run).await;
            if let (Some(id), Err(error)) = (&own_id, &result) {
                Self::keep_own_failure(
                    &track.status,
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
            let registered_ids = registered_worker_ids.into_inner().unwrap_or_default();
            track.finish(
                worker_url,
                job_type,
                H::Job::REGISTRATION_TYPE,
                &result,
                registered_fresh_id.load(Ordering::Relaxed),
                &registered_ids,
                || host.registration_stands(&job, &registered_ids),
                &mut slot,
            );
            Self::log_completion(job_type, worker_url, &result);
            drop(slot);
            if let Some(id) = own_id {
                Self::end_mark(&track.status, cancelled_before_start, &id);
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
        mut claim: Option<Claim<'_, H>>,
        waiter: Option<u64>,
    ) -> Result<(), String> {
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

        let claimed = claim.as_ref().map(|c| c.seq);
        if let Some(claim) = claim.as_mut() {
            claim.held = true;
        }
        let slot = self.track.admit(
            &worker_url,
            job_type,
            H::Job::REGISTRATION_TYPE,
            job.is_removal(),
            claimed,
            job.target_worker_id(),
            job.pinned_worker_ids(),
        );
        host.accepted(&job);
        permit.send(Queued { job, waiter, slot });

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

    /// Reads the status visible to a live worker, combining URL status with any worker-scoped
    /// status bound to `worker_id` so a stale job for a predecessor cannot leak onto a successor.
    /// A URL status pinned to worker ids shows only to the workers it names.
    pub fn get_worker_status(&self, worker_url: &str, worker_id: &str) -> Option<JobStatus> {
        let read = |key: &str, shown_to: Option<&str>| {
            let (status, seq, pins) = {
                let entry = self.status_map.get(key)?;
                let (seq, pins) = match self.track.urls.get(key) {
                    Some(meta) => (
                        meta.owner_seq().unwrap_or(0),
                        shown_to.and_then(|_| meta.owner_pins.clone()),
                    ),
                    None => (0, None),
                };
                (entry.clone(), seq, pins)
            };
            if let (Some(id), Some(pins)) = (shown_to, pins) {
                if !pins.contains(id) {
                    return None;
                }
            }
            Some((seq, status))
        };
        match (
            read(worker_url, Some(worker_id)),
            read(&replace_key(worker_id), None),
        ) {
            (Some((_, status)), None) | (None, Some((_, status))) => Some(status),
            (None, None) => None,
            (Some((u_seq, u_st)), Some((w_seq, w_st))) => {
                match (is_active(&u_st), is_active(&w_st)) {
                    (true, false) => Some(u_st),
                    (false, true) => Some(w_st),
                    _ if w_seq >= u_seq => Some(w_st),
                    _ => Some(u_st),
                }
            }
        }
    }

    pub(super) fn has_in_flight(&self, worker_url: &str) -> bool {
        self.track
            .urls
            .get(worker_url)
            .is_some_and(|meta| meta.has_in_flight())
            || self
                .status_map
                .get(worker_url)
                .is_some_and(|status| is_active(&status))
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

    /// Drops the cancel mark and all holder counts for an abandoned id.
    pub fn retire_cancel_mark(&self, id: &WorkerId) {
        match self.mark_holders.entry(id.clone()) {
            Entry::Occupied(count) => {
                self.cancelled_before_start.remove(id);
                count.remove();
            }
            Entry::Vacant(_) => {
                self.cancelled_before_start.remove(id);
            }
        }
    }

    async fn process_job(
        queued: Queued<H::Job>,
        host: Weak<H>,
        track: Arc<StatusTrack>,
        outcomes: Outcomes,
        kept: Arc<DashMap<String, Kept<H::Job>>>,
        cancelled_before_start: Arc<DashSet<WorkerId>>,
        permit: tokio::sync::OwnedSemaphorePermit,
    ) {
        let Queued {
            job,
            waiter,
            mut slot,
        } = queued;
        let job_type = job.job_type();
        let worker_url = job.key().to_string();

        track.start(&worker_url, job_type, &slot);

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
                let registered_fresh_id = AtomicBool::new(job.registers_fresh_identity());
                let registered_worker_ids = OnceLock::new();
                let run = JobRun {
                    cancelled_before_start: &cancelled_before_start,
                    own_id: own_id.as_ref(),
                    ended_by_delete: &ended_by_delete,
                    registered_fresh_id: &registered_fresh_id,
                    registered_worker_ids: &registered_worker_ids,
                };
                let result = host.execute(&job, &run).await;
                if let (Some(id), Err(error)) = (&own_id, &result) {
                    Self::keep_own_failure(
                        &track.status,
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
                let registered_ids = registered_worker_ids.into_inner().unwrap_or_default();
                track.finish(
                    &worker_url,
                    job_type,
                    H::Job::REGISTRATION_TYPE,
                    &result,
                    registered_fresh_id.load(Ordering::Relaxed),
                    &registered_ids,
                    || host.registration_stands(&job, &registered_ids),
                    &mut slot,
                );
                Self::log_completion(job_type, &worker_url, &result);
                drop(slot);
                if let Some(id) = own_id {
                    Self::end_mark(&track.status, &cancelled_before_start, &id);
                }
                Self::deliver_outcome(&outcomes, &worker_url, waiter, result);
                Self::run_kept(&worker_url, &host, &track, &kept, &cancelled_before_start).await;
            }
            None => {
                let error_msg = format!("{} dropped", H::NAME);
                let failed = Err(error_msg.clone());
                track.finish(
                    &worker_url,
                    job_type,
                    H::Job::REGISTRATION_TYPE,
                    &failed,
                    false,
                    &[],
                    || false,
                    &mut slot,
                );
                drop(slot);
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

    fn log_completion(job_type: &'static str, worker_url: &str, result: &Result<String, String>) {
        match result {
            Ok(message) => debug!(
                "Completed job: type={}, worker={}, result={}",
                job_type,
                H::Job::shown_key(job_type, worker_url),
                message
            ),
            Err(error) => warn!(
                "Failed job: type={}, worker={}, error={}",
                job_type,
                H::Job::shown_key(job_type, worker_url),
                error
            ),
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
            status_map.retain(|key, kept| {
                key == worker_url
                    || key.starts_with(REPLACE_PREFIX)
                    || kept.worker_url != worker_url
            });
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

    #[cfg(feature = "test-util")]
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

    /// Leaves the entry alone when it belongs to a job of another type, since the in-flight guards
    /// read that entry; `None` removes it.
    #[cfg(feature = "test-util")]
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
        !is_active(status) && now.saturating_sub(status.timestamp) >= ttl
    }

    async fn cleanup_old_statuses(track: Weak<StatusTrack>) {
        const CLEANUP_INTERVAL: Duration = Duration::from_secs(60); // Run every minute
        const STATUS_TTL: u64 = 300; // 5 minutes in seconds

        loop {
            tokio::time::sleep(CLEANUP_INTERVAL).await;
            let Some(track) = track.upgrade() else {
                debug!("Job status cleanup stopped");
                return;
            };

            let now = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            track.status.retain(|key, value| {
                if Self::status_expired(value, now, STATUS_TTL) {
                    if let Entry::Occupied(mut meta) = track.urls.entry(key.clone()) {
                        meta.get_mut().clear_owner();
                        if meta.get().is_empty() {
                            if key.starts_with(REPLACE_PREFIX) {
                                track.prune_replace_key(&value.worker_url, key);
                            }
                            meta.remove();
                        }
                    } else if key.starts_with(REPLACE_PREFIX) {
                        track.prune_replace_key(&value.worker_url, key);
                    }
                    false
                } else {
                    true
                }
            });

            debug!(
                "Cleaned up old job statuses, remaining: {}",
                track.status.len()
            );
        }
    }
}
