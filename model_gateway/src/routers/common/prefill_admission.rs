use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::identity::basic::{Worker, WorkerLoadGuard};
use tokio::sync::Notify;

pub use super::prefill_load::{PrefillAhead, PrefillLoadGuard};
use super::{
    placement::{CountAtSend, Placed, Unsent},
    prefill_load::hold_unbounded,
};
use crate::observability::metrics::Metrics;

const HEAD_RECHECK_INTERVAL: Duration = Duration::from_secs(1);

/// The [`PrefillAdmission::admit`] callback must return `Unavailable` when no healthy,
/// model-matching worker exists, then `AtCapacity` without running its policy: a policy such as
/// cache-aware routing commits state when selecting.
pub enum PrefillAdmissionAttempt<T> {
    Selected(PrefillSelection<T>),
    AtCapacity,
    Unavailable,
}

/// A selected worker and the caller-owned value associated with it.
pub struct PrefillSelection<T> {
    worker: Arc<dyn Worker>,
    value: T,
}

/// Capacity view supplied to a worker selection attempt.
pub struct PrefillSelectionContext<'a> {
    max_inflight_requests_per_worker: usize,
    selection_allowed: bool,
    _lock: &'a PrefillAdmissionState,
}

impl PrefillSelectionContext<'_> {
    /// `false` for a new request while an older one is queued, so the callback can still detect
    /// `Unavailable` but cannot run its policy or bypass the queue.
    pub fn has_capacity(&self, worker: &Arc<dyn Worker>) -> bool {
        self.selection_allowed && worker.load() < self.max_inflight_requests_per_worker
    }

    /// Commit a worker selected from candidates for which [`Self::has_capacity`] returned `true`.
    pub fn select<T>(&self, worker: Arc<dyn Worker>, value: T) -> PrefillAdmissionAttempt<T> {
        if self.has_capacity(&worker) {
            PrefillAdmissionAttempt::Selected(PrefillSelection { worker, value })
        } else {
            PrefillAdmissionAttempt::AtCapacity
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillAdmissionRejection {
    QueueFull,
    QueueTimeout,
    Unavailable,
}

/// A successful Prefill admission: the caller's selected value and the slot reserved for it.
#[must_use = "dropping the result releases the Prefill reservation"]
pub struct AdmittedPrefill<T> {
    pub selected: T,
    pub reservation: PrefillReservation,
}

/// One Router-local Prefill slot on a specific worker.
#[must_use = "the reservation must be held until the Prefill phase ends"]
pub struct PrefillReservation {
    inner: Arc<PrefillAdmissionInner>,
    worker: Arc<dyn Worker>,
    pub(super) load_guard: Option<WorkerLoadGuard>,
}

impl Drop for PrefillReservation {
    fn drop(&mut self) {
        let Some(load_guard) = self.load_guard.take() else {
            return;
        };

        let next = self.inner.release(&self.worker, load_guard);
        if let Some(waiter) = next {
            waiter.notify.notify_one();
        }
    }
}

/// A candidate-selection error that can also mean "every eligible Prefill worker is at its limit",
/// which makes the request wait instead of fail.
pub trait PrefillCandidateError {
    fn is_at_capacity(&self) -> bool;
}

impl<E: PrefillCandidateError + ?Sized> PrefillCandidateError for Box<E> {
    fn is_at_capacity(&self) -> bool {
        (**self).is_at_capacity()
    }
}

/// Why `acquire_prefill` could not reserve Prefill capacity.
pub enum PrefillAcquireError<E> {
    Candidate(E),
    Rejected(PrefillAdmissionRejection),
}

/// Selection outcome handed to [`acquire_prefill_or_local`].
pub(crate) enum CandidateOrLocal<C, L> {
    Prefill(C),
    Local(L),
}

/// Admitted outcome of [`acquire_prefill_or_local`]: either a prefill-admitted
/// disaggregated pair with its [`PrefillAhead`] guard, or a single-worker local
/// overflow selection that bypasses prefill admission.
pub(crate) enum PrefillOrLocal<A, L> {
    Prefill(A, PrefillAhead),
    Local(L),
}

/// Like [`acquire_prefill`], but lets a single-worker local overflow selection
/// bypass prefill admission without queuing or recording a rejection metric.
pub(crate) async fn acquire_prefill_or_local<C, L, A, E, S, P, H>(
    admission: Option<&PrefillAdmission>,
    routing_key: Option<&str>,
    prefill_of: P,
    mut select: S,
    hand_on: H,
) -> Result<PrefillOrLocal<A, L>, PrefillAcquireError<E>>
where
    S: for<'a> FnMut(Option<&PrefillSelectionContext<'a>>) -> Result<CandidateOrLocal<C, L>, E>
        + Send,
    P: Fn(&C) -> &Placed + Send + Sync,
    H: FnOnce(C) -> (A, Option<Unsent>, CountAtSend) + Send,
    E: PrefillCandidateError + Send,
{
    let Some(admission) = admission else {
        return match select(None).map_err(PrefillAcquireError::Candidate)? {
            CandidateOrLocal::Prefill(candidate) => {
                let (handed_on, ahead) =
                    hold_unbounded(candidate, routing_key, prefill_of, hand_on);
                Ok(PrefillOrLocal::Prefill(handed_on, ahead))
            }
            CandidateOrLocal::Local(local) => Ok(PrefillOrLocal::Local(local)),
        };
    };

    let mut verdict = None;
    let admitted = admission
        .admit_or_local(routing_key, |capacity| match select(Some(capacity)) {
            Ok(CandidateOrLocal::Prefill(candidate)) => {
                let prefill = Arc::clone(prefill_of(&candidate).worker());
                match capacity.select(prefill, candidate) {
                    PrefillAdmissionAttempt::Selected(sel) => AttemptOrLocal::Selected(sel),
                    PrefillAdmissionAttempt::AtCapacity => AttemptOrLocal::AtCapacity,
                    PrefillAdmissionAttempt::Unavailable => AttemptOrLocal::Unavailable,
                }
            }
            Ok(CandidateOrLocal::Local(local)) => AttemptOrLocal::Local(local),
            Err(error) if error.is_at_capacity() => AttemptOrLocal::AtCapacity,
            Err(error) => {
                verdict = Some(error);
                AttemptOrLocal::Unavailable
            }
        })
        .await;

    match (admitted, verdict) {
        (Ok(AdmittedOrLocal::Prefill(admitted)), _) => {
            let load = PrefillLoadGuard::Admission {
                _reservation: Arc::new(admitted.reservation),
            };
            let (handed_on, unsent, count) = hand_on(admitted.selected);
            let ahead = PrefillAhead {
                load,
                unsent,
                count,
            };
            Ok(PrefillOrLocal::Prefill(handed_on, ahead))
        }
        (Ok(AdmittedOrLocal::Local(local)), _) => Ok(PrefillOrLocal::Local(local)),
        (Err(PrefillAdmissionRejection::Unavailable), Some(error)) => {
            Err(PrefillAcquireError::Candidate(error))
        }
        (Err(rejection), _) => Err(PrefillAcquireError::Rejected(rejection)),
    }
}
/// With admission enabled `select` runs under the admission lock and must filter with
/// [`PrefillSelectionContext::has_capacity`] before invoking a stateful routing policy.
pub(crate) async fn acquire_prefill<C, A, E, S, P, H>(
    admission: Option<&PrefillAdmission>,
    routing_key: Option<&str>,
    prefill_of: P,
    mut select: S,
    hand_on: H,
) -> Result<(A, PrefillAhead), PrefillAcquireError<E>>
where
    S: for<'a> FnMut(Option<&PrefillSelectionContext<'a>>) -> Result<C, E> + Send,
    P: Fn(&C) -> &Placed + Send + Sync,
    H: FnOnce(C) -> (A, Option<Unsent>, CountAtSend) + Send,
    E: PrefillCandidateError + Send,
{
    let Some(admission) = admission else {
        let candidate = select(None).map_err(PrefillAcquireError::Candidate)?;
        return Ok(hold_unbounded(candidate, routing_key, prefill_of, hand_on));
    };

    let mut verdict = None;
    let admitted = admission
        .admit(routing_key, |capacity| match select(Some(capacity)) {
            Ok(candidate) => {
                let prefill = Arc::clone(prefill_of(&candidate).worker());
                capacity.select(prefill, candidate)
            }
            Err(error) if error.is_at_capacity() => PrefillAdmissionAttempt::AtCapacity,
            Err(error) => {
                verdict = Some(error);
                PrefillAdmissionAttempt::Unavailable
            }
        })
        .await;

    match (admitted, verdict) {
        (Ok(admitted), _) => {
            let load = PrefillLoadGuard::Admission {
                _reservation: Arc::new(admitted.reservation),
            };
            let (handed_on, unsent, count) = hand_on(admitted.selected);
            let ahead = PrefillAhead {
                load,
                unsent,
                count,
            };
            Ok((handed_on, ahead))
        }
        (Err(PrefillAdmissionRejection::Unavailable), Some(error)) => {
            Err(PrefillAcquireError::Candidate(error))
        }
        (Err(rejection), _) => Err(PrefillAcquireError::Rejected(rejection)),
    }
}

/// Router-local, strict FIFO admission for the Prefill phase of PD requests.
#[derive(Clone)]
pub struct PrefillAdmission {
    inner: Arc<PrefillAdmissionInner>,
}

impl std::fmt::Debug for PrefillAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefillAdmission")
            .field(
                "max_inflight_requests_per_worker",
                &self.inner.max_inflight_requests_per_worker,
            )
            .field("queue_size", &self.inner.queue_size)
            .field("queue_timeout", &self.inner.queue_timeout)
            .finish_non_exhaustive()
    }
}

struct PrefillAdmissionInner {
    max_inflight_requests_per_worker: usize,
    queue_size: usize,
    queue_timeout: Duration,
    state: Mutex<PrefillAdmissionState>,
}

struct PrefillAdmissionState {
    waiters: VecDeque<Arc<PrefillWaiter>>,
}

struct PrefillWaiter {
    notify: Notify,
}

impl PrefillAdmission {
    pub fn new(
        max_inflight_requests_per_worker: usize,
        queue_size: usize,
        queue_timeout: Duration,
    ) -> Self {
        assert!(
            max_inflight_requests_per_worker > 0,
            "Prefill admission requires a positive per-worker limit"
        );
        assert!(
            queue_size == 0 || !queue_timeout.is_zero(),
            "Prefill admission requires a positive timeout when its queue is enabled"
        );

        Self {
            inner: Arc::new(PrefillAdmissionInner {
                max_inflight_requests_per_worker,
                queue_size,
                queue_timeout,
                state: Mutex::new(PrefillAdmissionState {
                    waiters: VecDeque::with_capacity(queue_size.min(64)),
                }),
            }),
        }
    }

    /// The callback may run more than once and must refresh the worker set and health state on each
    /// run.
    pub async fn admit<T, F>(
        &self,
        routing_key: Option<&str>,
        mut attempt: F,
    ) -> Result<AdmittedPrefill<T>, PrefillAdmissionRejection>
    where
        F: for<'a> FnMut(&PrefillSelectionContext<'a>) -> PrefillAdmissionAttempt<T> + Send,
    {
        match self
            .admit_or_local::<T, std::convert::Infallible, _>(
                routing_key,
                |capacity| match attempt(capacity) {
                    PrefillAdmissionAttempt::Selected(selected) => {
                        AttemptOrLocal::Selected(selected)
                    }
                    PrefillAdmissionAttempt::AtCapacity => AttemptOrLocal::AtCapacity,
                    PrefillAdmissionAttempt::Unavailable => AttemptOrLocal::Unavailable,
                },
            )
            .await?
        {
            AdmittedOrLocal::Prefill(admitted) => Ok(admitted),
            AdmittedOrLocal::Local(never) => match never {},
        }
    }

    async fn admit_or_local<T, L, F>(
        &self,
        routing_key: Option<&str>,
        mut attempt: F,
    ) -> Result<AdmittedOrLocal<T, L>, PrefillAdmissionRejection>
    where
        F: for<'a> FnMut(&PrefillSelectionContext<'a>) -> AttemptOrLocal<T, L> + Send,
    {
        let (waiter, queued_at) = {
            let mut state = self.inner.state.lock();
            let selection_allowed = state.waiters.is_empty();

            match self.try_admit_locked(&state, routing_key, selection_allowed, &mut attempt) {
                LockedAttempt::Selected(admitted) => return Ok(AdmittedOrLocal::Prefill(admitted)),
                LockedAttempt::Local(local) => return Ok(AdmittedOrLocal::Local(local)),
                LockedAttempt::Unavailable => {
                    Metrics::record_pd_prefill_admission_rejection("unavailable");
                    return Err(PrefillAdmissionRejection::Unavailable);
                }
                LockedAttempt::AtCapacity => {}
            }

            if state.waiters.len() >= self.inner.queue_size {
                Metrics::record_pd_prefill_admission_rejection("queue_full");
                return Err(PrefillAdmissionRejection::QueueFull);
            }

            let waiter = Arc::new(PrefillWaiter {
                notify: Notify::new(),
            });
            let queued_at = Instant::now();
            state.waiters.push_back(Arc::clone(&waiter));
            Metrics::set_pd_prefill_admission_queued(state.waiters.len());
            (waiter, queued_at)
        };

        let mut ticket = QueueTicket {
            inner: Arc::clone(&self.inner),
            waiter,
            queued: true,
            queued_at,
        };
        let timeout = tokio::time::sleep(self.inner.queue_timeout);
        let deadline = timeout.deadline();
        tokio::pin!(timeout);

        loop {
            let waiter = Arc::clone(&ticket.waiter);
            let is_head = {
                let state = self.inner.state.lock();
                ticket.is_head(&state)
            };
            let recheck = tokio::time::sleep(HEAD_RECHECK_INTERVAL);
            tokio::pin!(recheck);
            tokio::select! {
                biased;
                () = &mut timeout => {
                    Metrics::record_pd_prefill_admission_rejection("queue_timeout");
                    return Err(PrefillAdmissionRejection::QueueTimeout);
                }
                () = waiter.notify.notified() => {}
                // Open circuit breakers become HalfOpen on their next state check and emit no
                // registry event, so the queue head polls.
                () = &mut recheck, if is_head => {}
            }

            if tokio::time::Instant::now() >= deadline {
                Metrics::record_pd_prefill_admission_rejection("queue_timeout");
                return Err(PrefillAdmissionRejection::QueueTimeout);
            }

            let decision = {
                let mut state = self.inner.state.lock();
                if ticket.is_head(&state) {
                    match self.try_admit_locked(&state, routing_key, true, &mut attempt) {
                        LockedAttempt::Selected(admitted) => {
                            let next = ticket.remove_head(&mut state);
                            Some(QueuedAttempt::Selected(admitted, next))
                        }
                        LockedAttempt::Local(local) => {
                            let next = ticket.remove_head(&mut state);
                            Some(QueuedAttempt::Local(local, next))
                        }
                        LockedAttempt::Unavailable => {
                            let next = ticket.remove_head(&mut state);
                            Some(QueuedAttempt::Unavailable(next))
                        }
                        LockedAttempt::AtCapacity => None,
                    }
                } else {
                    None
                }
            };

            match decision {
                Some(QueuedAttempt::Selected(admitted, next)) => {
                    if let Some(waiter) = next {
                        waiter.notify.notify_one();
                    }
                    return Ok(AdmittedOrLocal::Prefill(admitted));
                }
                Some(QueuedAttempt::Local(local, next)) => {
                    if let Some(waiter) = next {
                        waiter.notify.notify_one();
                    }
                    return Ok(AdmittedOrLocal::Local(local));
                }
                Some(QueuedAttempt::Unavailable(next)) => {
                    if let Some(waiter) = next {
                        waiter.notify.notify_one();
                    }
                    Metrics::record_pd_prefill_admission_rejection("unavailable");
                    return Err(PrefillAdmissionRejection::Unavailable);
                }
                None => {}
            }
        }
    }

    /// Wakes the queue head to select again; call it after a worker registration, removal,
    /// replacement or health change.
    pub fn notify_capacity_changed(&self) {
        if let Some(waiter) = self.inner.head_waiter() {
            waiter.notify.notify_one();
        }
    }

    pub fn queued_requests(&self) -> usize {
        self.inner.state.lock().waiters.len()
    }

    fn try_admit_locked<T, L, F>(
        &self,
        state: &PrefillAdmissionState,
        routing_key: Option<&str>,
        selection_allowed: bool,
        attempt: &mut F,
    ) -> LockedAttempt<T, L>
    where
        F: for<'a> FnMut(&PrefillSelectionContext<'a>) -> AttemptOrLocal<T, L>,
    {
        let selection = attempt(&PrefillSelectionContext {
            max_inflight_requests_per_worker: self.inner.max_inflight_requests_per_worker,
            selection_allowed,
            _lock: state,
        });

        match selection {
            AttemptOrLocal::Selected(PrefillSelection { worker, value }) => {
                let Some(load_guard) = WorkerLoadGuard::try_new_with_key(
                    Arc::clone(&worker),
                    routing_key,
                    self.inner.max_inflight_requests_per_worker,
                ) else {
                    return LockedAttempt::AtCapacity;
                };
                Metrics::set_pd_prefill_admission_inflight(worker.url(), worker.load());

                LockedAttempt::Selected(AdmittedPrefill {
                    selected: value,
                    reservation: PrefillReservation {
                        inner: Arc::clone(&self.inner),
                        worker,
                        load_guard: Some(load_guard),
                    },
                })
            }
            AttemptOrLocal::Local(local) => LockedAttempt::Local(local),
            AttemptOrLocal::AtCapacity => LockedAttempt::AtCapacity,
            AttemptOrLocal::Unavailable => LockedAttempt::Unavailable,
        }
    }
}

enum AttemptOrLocal<T, L> {
    Selected(PrefillSelection<T>),
    Local(L),
    AtCapacity,
    Unavailable,
}

enum AdmittedOrLocal<T, L> {
    Prefill(AdmittedPrefill<T>),
    Local(L),
}

enum LockedAttempt<T, L> {
    Selected(AdmittedPrefill<T>),
    Local(L),
    AtCapacity,
    Unavailable,
}

enum QueuedAttempt<T, L> {
    Selected(AdmittedPrefill<T>, Option<Arc<PrefillWaiter>>),
    Local(L, Option<Arc<PrefillWaiter>>),
    Unavailable(Option<Arc<PrefillWaiter>>),
}

impl PrefillAdmissionInner {
    fn head_waiter(&self) -> Option<Arc<PrefillWaiter>> {
        self.state.lock().waiters.front().cloned()
    }

    fn release(
        &self,
        worker: &Arc<dyn Worker>,
        load_guard: WorkerLoadGuard,
    ) -> Option<Arc<PrefillWaiter>> {
        let state = self.state.lock();
        drop(load_guard);
        Metrics::set_pd_prefill_admission_inflight(worker.url(), worker.load());

        state.waiters.front().cloned()
    }
}

struct QueueTicket {
    inner: Arc<PrefillAdmissionInner>,
    waiter: Arc<PrefillWaiter>,
    queued: bool,
    queued_at: Instant,
}

impl QueueTicket {
    fn is_head(&self, state: &PrefillAdmissionState) -> bool {
        state
            .waiters
            .front()
            .is_some_and(|head| Arc::ptr_eq(head, &self.waiter))
    }

    fn remove_head(&mut self, state: &mut PrefillAdmissionState) -> Option<Arc<PrefillWaiter>> {
        let _ = state.waiters.pop_front();
        self.queued = false;
        Metrics::set_pd_prefill_admission_queued(state.waiters.len());
        Metrics::record_pd_prefill_admission_wait(self.queued_at.elapsed());
        state.waiters.front().cloned()
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        if !self.queued {
            return;
        }

        let next = {
            let mut state = self.inner.state.lock();
            let Some(position) = state
                .waiters
                .iter()
                .position(|waiter| Arc::ptr_eq(waiter, &self.waiter))
            else {
                return;
            };
            let was_head = position == 0;
            let _ = state.waiters.remove(position);
            self.queued = false;
            Metrics::set_pd_prefill_admission_queued(state.waiters.len());
            Metrics::record_pd_prefill_admission_wait(self.queued_at.elapsed());
            if was_head {
                state.waiters.front().cloned()
            } else {
                None
            }
        };

        if let Some(waiter) = next {
            waiter.notify.notify_one();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/prefill_admission/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/prefill_admission/tests.rs"]
mod tests;
