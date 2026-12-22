use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use smg_worker::identity::basic::{Worker, WorkerLoadGuard};
use tokio::sync::Notify;

use crate::{
    observability::metrics::Metrics,
    routers::common::placement::{CountAtSend, Placed, RequestEnd, Unsent},
};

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
    load_guard: Option<WorkerLoadGuard>,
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

/// The Prefill load one client request holds from its selection until its prefill is sent, when
/// `sent` turns it into a [`PrefillLoadGuard`].
#[must_use = "the load is sent where the prefill goes out, or dropped where it never does"]
pub struct PrefillAhead {
    /// The worker's count and, with admission, its slot. Released first.
    load: PrefillLoadGuard,
    unsent: Option<Unsent>,
    count: CountAtSend,
}

impl PrefillAhead {
    #[inline]
    pub(crate) fn sent(mut self) -> (PrefillLoadGuard, CountAtSend) {
        if let Some(unsent) = self.unsent {
            self.load = self.load.sent_by(unsent);
        }
        (self.load, self.count)
    }

    #[inline]
    pub(crate) fn take_count(&mut self) -> CountAtSend {
        std::mem::take(&mut self.count)
    }

    #[inline]
    pub(crate) fn share_count(&mut self) -> CountAtSend {
        self.count.share()
    }

    #[inline]
    pub(crate) fn ahead_of_its_send<E>(
        &self,
        refusal: impl FnOnce() -> Result<(), E>,
    ) -> Result<(), E> {
        if self.unsent.as_ref().is_some_and(Unsent::owes_send) {
            refusal()
        } else {
            Ok(())
        }
    }

    #[cfg(test)]
    pub(crate) fn classic(load: PrefillLoadGuard) -> Self {
        Self {
            load,
            unsent: None,
            count: CountAtSend::default(),
        }
    }
}

/// The Prefill load held for one client request, from its prefill's send on (`PrefillAhead::sent`).
pub enum PrefillLoadGuard {
    Admission {
        _reservation: Arc<PrefillReservation>,
    },
    Unbounded {
        _guard: WorkerLoadGuard,
    },
}

impl PrefillLoadGuard {
    #[inline(never)]
    fn sent_by(self, unsent: Unsent) -> Self {
        match self {
            Self::Unbounded { _guard } => Self::Unbounded {
                _guard: unsent.sent(_guard),
            },
            Self::Admission { mut _reservation } => {
                let held = Arc::get_mut(&mut _reservation);
                debug_assert!(held.is_some(), "a load that is not sent has one handle");
                if let Some(held) = held {
                    if let Some(guard) = held.load_guard.take() {
                        held.load_guard = Some(unsent.sent(guard));
                    }
                }
                Self::Admission { _reservation }
            }
        }
    }

    #[inline]
    pub(crate) fn end(&self) -> RequestEnd {
        match self {
            Self::Admission { _reservation } => _reservation
                .load_guard
                .as_ref()
                .map_or_else(RequestEnd::default, RequestEnd::of),
            Self::Unbounded { _guard } => RequestEnd::of(_guard),
        }
    }

    /// Not `Clone`: the unbounded variant increments externally visible worker load.
    #[inline]
    pub(crate) fn replicate(&self) -> Self {
        match self {
            Self::Admission { _reservation } => Self::Admission {
                _reservation: Arc::clone(_reservation),
            },
            Self::Unbounded { _guard } if _guard.kept().is_none() => Self::Unbounded {
                _guard: _guard.replicate(),
            },
            Self::Unbounded { _guard } => Self::Unbounded {
                _guard: RequestEnd::kept_by_replica_of(_guard),
            },
        }
    }

    pub(crate) fn replicate_to(self, count: usize) -> Vec<Self> {
        let mut guards: Vec<Self> = (1..count).map(|_| self.replicate()).collect();
        guards.push(self);
        guards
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

#[inline]
pub(crate) fn hold_unbounded<C, A>(
    candidate: C,
    routing_key: Option<&str>,
    prefill_of: impl Fn(&C) -> &Placed,
    hand_on: impl FnOnce(C) -> (A, Option<Unsent>, CountAtSend),
) -> (A, PrefillAhead) {
    let prefill = Arc::clone(prefill_of(&candidate).worker());
    let (handed_on, mut unsent, count) = hand_on(candidate);
    let _guard = match &mut unsent {
        Some(unsent) => unsent.ahead(prefill, routing_key),
        None => WorkerLoadGuard::with_key(prefill, routing_key),
    };
    let ahead = PrefillAhead {
        load: PrefillLoadGuard::Unbounded { _guard },
        unsent,
        count,
    };
    (handed_on, ahead)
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
        let (waiter, queued_at) = {
            let mut state = self.inner.state.lock();
            let selection_allowed = state.waiters.is_empty();

            match self.try_admit_locked(&state, routing_key, selection_allowed, &mut attempt) {
                LockedAttempt::Selected(admitted) => return Ok(admitted),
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
                    return Ok(admitted);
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

    fn try_admit_locked<T, F>(
        &self,
        state: &PrefillAdmissionState,
        routing_key: Option<&str>,
        selection_allowed: bool,
        attempt: &mut F,
    ) -> LockedAttempt<T>
    where
        F: for<'a> FnMut(&PrefillSelectionContext<'a>) -> PrefillAdmissionAttempt<T>,
    {
        let selection = attempt(&PrefillSelectionContext {
            max_inflight_requests_per_worker: self.inner.max_inflight_requests_per_worker,
            selection_allowed,
            _lock: state,
        });

        match selection {
            PrefillAdmissionAttempt::Selected(PrefillSelection { worker, value }) => {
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
            PrefillAdmissionAttempt::AtCapacity => LockedAttempt::AtCapacity,
            PrefillAdmissionAttempt::Unavailable => LockedAttempt::Unavailable,
        }
    }
}

enum LockedAttempt<T> {
    Selected(AdmittedPrefill<T>),
    AtCapacity,
    Unavailable,
}

enum QueuedAttempt<T> {
    Selected(AdmittedPrefill<T>, Option<Arc<PrefillWaiter>>),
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
