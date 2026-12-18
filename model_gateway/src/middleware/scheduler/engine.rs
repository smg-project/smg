//! [`PriorityScheduler::admit`] handles incoming requests. The dispatcher drains queued
//! waiters on slot releases, capacity growth and starvation ticks.

use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::RwLock;
use smg_auth::RequestId;
use smg_worker::load::capacity::WorkerCapacity;
use thiserror::Error;
use tokio::sync::{oneshot, watch, Notify};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use super::{
    inflight::{AdmissionOrder, InflightHandle},
    queue::{ClassQueue, FifoClassQueue, Waiter},
    slots::SlotPool,
    Class, ClassRuntimeConfig, SchedulerSettings,
};
use crate::middleware::edge_body::Permit;

/// Maximum wait budget for a slot after cancelling a victim, before trying the queue.
const PREEMPTION_WAIT_BUDGET: Duration = Duration::from_millis(50);

const PREEMPTION_POLL_INTERVAL: Duration = Duration::from_millis(2);

/// [`PriorityScheduler::new`] checks capacity after `SchedulerSettings` validates fields.
#[derive(Debug, Error, PartialEq)]
pub enum SchedulerInitError {
    #[error("sum of class reservations ({reserved}) exceeds capacity ({capacity})")]
    ReservationsExceedCapacity { reserved: u32, capacity: u16 },
}

pub enum AdmitOutcome {
    Admitted(SchedulerPermit),
    Rejected(RejectionReason),
}

/// See [`super::SchedulerError`] for HTTP status and retry headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionReason {
    QueueFull,
    QueueTimeout,
    Preempted,
    /// Caller cancellation before admission completes, typically a disconnect.
    ClientCancelled,
}

pub struct PriorityScheduler {
    slot_pool: SlotPool,
    class_queues: [Arc<dyn ClassQueue>; 4],
    inflight_registry: RwLock<[AdmissionOrder; 4]>,
    /// Count before registration and decrement only after removal or loss of eligibility.
    /// This upper bound lets victim search skip a class when its count is zero.
    ahead_of_first_byte: [AtomicU32; 4],
    /// The dispatcher can wait without keeping the scheduler alive. Drop wakes it so it
    /// can observe the failed `Weak` upgrade and exit.
    pub(super) release_notify: Arc<Notify>,
    class_config: [ClassRuntimeConfig; 4],
    /// Recompute from fixed floors and shares so capacity recovery restores reservations.
    reserved_floor: [u16; 4],
    reserved_per_slot: [f64; 4],
}

impl Drop for PriorityScheduler {
    fn drop(&mut self) {
        self.release_notify.notify_one();
    }
}

impl PriorityScheduler {
    /// Reject if desired reservations, each capped at initial capacity, together exceed it.
    /// Runtime shortfalls use `clamp_reservations_to_capacity` instead.
    pub fn new(
        settings: &SchedulerSettings,
        capacity: u16,
    ) -> Result<Arc<Self>, SchedulerInitError> {
        let reserved_floor = Class::ALL.map(|c| settings.class_config(c).reserved_floor);
        let reserved_per_slot = Class::ALL.map(|c| settings.class_config(c).reserved_per_slot);

        let desired = desired_reservations(reserved_floor, &reserved_per_slot, capacity);
        let total: u32 = desired.iter().map(|&r| u32::from(r)).sum();
        if total > u32::from(capacity) {
            return Err(SchedulerInitError::ReservationsExceedCapacity {
                reserved: total,
                capacity,
            });
        }

        let class_queues: [Arc<dyn ClassQueue>; 4] = Class::ALL.map(|c| queue_for(settings, c));
        let class_config: [ClassRuntimeConfig; 4] =
            Class::ALL.map(|c| ClassRuntimeConfig::from_class_config(settings.class_config(c)));

        Ok(Arc::new(Self {
            slot_pool: SlotPool::new(capacity, desired),
            class_queues,
            inflight_registry: RwLock::new(Class::ALL.map(|_| AdmissionOrder::new())),
            ahead_of_first_byte: Default::default(),
            release_notify: Arc::new(Notify::new()),
            class_config,
            reserved_floor,
            reserved_per_slot,
        }))
    }

    /// Fast path only. Returns `None` if capacity or higher-class reservations block admission.
    pub fn acquire_inflight(
        self: &Arc<Self>,
        class: Class,
        request_id: RequestId,
    ) -> Option<SchedulerPermit> {
        if !self.slot_pool.try_acquire(class) {
            return None;
        }
        Some(self.register_inflight(class, request_id))
    }

    /// The caller must already hold a slot for `class`.
    fn register_inflight(self: &Arc<Self>, class: Class, request_id: RequestId) -> SchedulerPermit {
        let handle = Arc::new(InflightHandle::new(class, request_id));
        self.ahead_of_first_byte[class as usize].fetch_add(1, Ordering::AcqRel);
        let place = self.inflight_registry.write()[class as usize].push(Arc::clone(&handle));
        SchedulerPermit {
            scheduler: Arc::clone(self),
            handle,
            place,
        }
    }

    /// Try a slot first. On failure, a class with `can_preempt` may try to cancel at most
    /// one lower-class request before its first byte. The dispatcher or another admission
    /// may claim the freed slot first. If the bounded wait for a slot fails, try the queue
    /// unless cancelled. Fire `cancel` on disconnect to interrupt a queued wait.
    pub async fn admit(
        self: &Arc<Self>,
        class: Class,
        request_id: RequestId,
        cancel: CancellationToken,
    ) -> AdmitOutcome {
        if let Some(permit) = self.acquire_inflight(class, request_id.clone()) {
            return AdmitOutcome::Admitted(permit);
        }

        if self.class_config[class as usize].can_preempt {
            // As in the queue, honor cancellation before preempting for a disconnected caller.
            if cancel.is_cancelled() {
                return AdmitOutcome::Rejected(RejectionReason::ClientCancelled);
            }
            if let Some(victim) = self.find_preemption_victim(class) {
                // `PreemptionGuard` lets inference handlers and the HTTP streaming relay unwind
                // early. Otherwise the body holds the slot. Even after the wait budget expires,
                // the edge suppresses the first frame unless `carry_permit` released the permit.
                if victim.try_mark_preempted() {
                    self.leave_ahead_count(&victim);
                    info!(
                        victim_id = %victim.request_id().0,
                        victim_class = ?victim.class(),
                        preemptor_class = ?class,
                        "scheduler: preempting pre-TTFT request to admit higher class"
                    );
                    victim.cancel();
                    super::metrics::record_preemption(victim.class(), class);
                    if let Some(permit) = self
                        .wait_for_slot(class, request_id.clone(), &cancel, PREEMPTION_WAIT_BUDGET)
                        .await
                    {
                        return AdmitOutcome::Admitted(permit);
                    }
                    if cancel.is_cancelled() {
                        return AdmitOutcome::Rejected(RejectionReason::ClientCancelled);
                    }
                    warn!(
                        preemptor_class = ?class,
                        budget_ms = PREEMPTION_WAIT_BUDGET.as_millis() as u64,
                        "scheduler: preempted slot did not free within budget; enqueueing"
                    );
                }
            }
        }

        // A child token lets `drop_cancelled_head` see client cancellation before the guard
        // removes the waiter, without propagating guard cleanup back to the caller.
        let (tx, rx) = oneshot::channel::<SchedulerPermit>();
        let waiter_cancel = cancel.child_token();
        let waiter = Waiter::new(class, waiter_cancel.clone(), request_id, tx);
        let queue: &dyn ClassQueue = &*self.class_queues[class as usize];
        let Ok(ticket) = queue.try_enqueue(waiter) else {
            return AdmitOutcome::Rejected(RejectionReason::QueueFull);
        };
        let enqueued_at = Instant::now();
        let mut queued = QueuedWait {
            class,
            enqueued_at,
            queue,
            ticket,
            admitted: false,
            waiter_cancel: waiter_cancel.clone(),
            release_notify: Arc::clone(&self.release_notify),
            outcome_reached: false,
        };

        // A release after the failed acquire may have woken the dispatcher before enqueue.
        // Wake it again to avoid leaving a waiter behind a free slot.
        self.release_notify.notify_one();

        let timeout = self.class_config[class as usize].queue_timeout;
        // If a permit and timeout are both ready, prefer the permit to avoid dropping a
        // slot the dispatcher already handed out.
        let outcome = tokio::select! {
            biased;
            result = rx => match result {
                Ok(permit) => AdmitOutcome::Admitted(permit),
                // A dropped sender means the dispatcher no longer expects us to need a slot.
                Err(_) => AdmitOutcome::Rejected(RejectionReason::ClientCancelled),
            },
            () = tokio::time::sleep(timeout) => AdmitOutcome::Rejected(RejectionReason::QueueTimeout),
            () = cancel.cancelled() => AdmitOutcome::Rejected(RejectionReason::ClientCancelled),
        };
        queued.outcome_reached = true;
        queued.admitted = matches!(outcome, AdmitOutcome::Admitted(_));
        super::metrics::record_queue_wait(class, enqueued_at.elapsed());
        drop(queued);
        outcome
    }

    fn release_inflight(&self, handle: &InflightHandle, place: usize) {
        self.inflight_registry.write()[handle.class() as usize].remove(place, handle);
        self.leave_ahead_count(handle);
        self.slot_pool.release(handle.class());
        self.release_notify.notify_one();
    }

    fn leave_ahead_count(&self, handle: &InflightHandle) {
        if handle.leave_ahead_count() {
            self.ahead_of_first_byte[handle.class() as usize].fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[cfg(test)]
    pub(crate) fn inflight_for_test(&self, class: Class) -> u16 {
        self.slot_pool.inflight(class)
    }

    /// Call only on contention for a class with `can_preempt`. Among eligible lower classes,
    /// prefer the lowest to minimize cancellation cost, then the newest preemptible request
    /// to waste less work. Take the registry write lock because `AdmissionOrder::newest_kept`
    /// prunes handles that have marked their first byte or been preempted.
    fn find_preemption_victim(&self, waiter_class: Class) -> Option<Arc<InflightHandle>> {
        let ahead = |class: &Class| {
            *class < waiter_class
                && self.ahead_of_first_byte[*class as usize].load(Ordering::Acquire) > 0
        };
        if !Class::ALL.iter().any(ahead) {
            return None;
        }
        let mut registry = self.inflight_registry.write();
        Class::ALL
            .iter()
            .filter(|class| ahead(class))
            .find_map(|class| {
                registry[*class as usize]
                    .newest_kept(|handle| {
                        #[cfg(test)]
                        victim_walk::step();
                        handle.is_preemptible()
                    })
                    .cloned()
            })
    }

    /// Poll after preemption until acquisition, cancellation or budget expiry. Sharing
    /// `release_notify` would let the dispatcher consume the single wakeup.
    async fn wait_for_slot(
        self: &Arc<Self>,
        class: Class,
        request_id: RequestId,
        cancel: &CancellationToken,
        budget: Duration,
    ) -> Option<SchedulerPermit> {
        let deadline = Instant::now() + budget;
        loop {
            // Consume the ID only on success to avoid cloning on each failed poll.
            if self.slot_pool.try_acquire(class) {
                return Some(self.register_inflight(class, request_id));
            }
            if Instant::now() >= deadline {
                return None;
            }
            tokio::select! {
                () = tokio::time::sleep(PREEMPTION_POLL_INTERVAL) => {}
                () = cancel.cancelled() => return None,
            }
        }
    }

    /// Try to send one permit. Call again on `true` to reconsider all classes, even if the
    /// receiver closed during the send. `false` means no send was attempted this pass.
    /// Try heads past their starvation threshold in `Bulk`, `Default`, `Interactive` order.
    /// They may use idle reservations. Then try normal priority, highest first.
    pub fn wake_next_waiter(self: &Arc<Self>) -> bool {
        for class in [Class::Bulk, Class::Default, Class::Interactive] {
            let idx = class as usize;
            self.class_queues[idx].drop_cancelled_head();
            let Some(head_age) = self.class_queues[idx].head_age() else {
                continue;
            };
            if head_age <= self.class_config[idx].starvation_threshold {
                continue;
            }
            if self.slot_pool.try_acquire_ignoring_reservations(class) {
                if self.send_to_head(class) {
                    super::metrics::record_starvation_promotion(class);
                    return true;
                }
                self.slot_pool.release(class);
            }
        }

        for class in [
            Class::System,
            Class::Interactive,
            Class::Default,
            Class::Bulk,
        ] {
            let idx = class as usize;
            self.class_queues[idx].drop_cancelled_head();
            if self.class_queues[idx].depth() == 0 {
                continue;
            }
            if self.slot_pool.try_acquire(class) {
                if self.send_to_head(class) {
                    return true;
                }
                self.slot_pool.release(class);
            }
        }

        false
    }

    /// Caller must hold a slot for `class` and release it on `false` (queue exhausted).
    /// Skip closed receivers without registering them. On `true`, the permit handles release,
    /// even if the receiver closed between the check and send and the permit drops here.
    fn send_to_head(self: &Arc<Self>, class: Class) -> bool {
        loop {
            let Some(Waiter {
                request_id,
                permit_tx,
                ..
            }) = self.class_queues[class as usize].pop_eligible()
            else {
                return false;
            };
            if permit_tx.is_closed() {
                continue;
            }
            let permit = self.register_inflight(class, request_id);
            let _ = permit_tx.send(permit);
            return true;
        }
    }

    /// Drain until no further progress on notifications or starvation ticks. Apply watched
    /// capacity changes and trigger another drain on growth.
    pub fn spawn_dispatcher(self: &Arc<Self>, capacity_watch: watch::Receiver<u16>) {
        self.spawn_dispatcher_inner(capacity_watch, None);
    }

    /// Keep the tracker's watch sender and worker-event task alive for the dispatcher's lifetime.
    pub(crate) fn spawn_dispatcher_retaining_capacity(
        self: &Arc<Self>,
        capacity_watch: watch::Receiver<u16>,
        worker_capacity: Arc<WorkerCapacity>,
    ) {
        self.spawn_dispatcher_inner(capacity_watch, Some(worker_capacity));
    }

    fn spawn_dispatcher_inner(
        self: &Arc<Self>,
        capacity_watch: watch::Receiver<u16>,
        capacity_owner: Option<Arc<WorkerCapacity>>,
    ) {
        let weak = Arc::downgrade(self);
        let notify = Arc::clone(&self.release_notify);
        // Check for starvation even without releases. The shortest threshold keeps the
        // extra delay before a check to roughly one tick.
        let tick_period = Class::ALL
            .iter()
            .map(|c| self.class_config[*c as usize].starvation_threshold)
            .min()
            .unwrap_or(Duration::from_secs(60));
        #[expect(
            clippy::disallowed_methods,
            reason = "dispatcher loop holds only a Weak<Self> and exits when the scheduler is dropped (Drop fires release_notify)"
        )]
        tokio::spawn(async move {
            let capacity_owner = capacity_owner;
            // Disable the watch on closure. Otherwise `changed()` keeps returning `Err`
            // immediately and the dispatcher spins.
            let mut capacity_watch = Some(capacity_watch);
            let mut tick = tokio::time::interval(tick_period);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                // Keep the optional tracker alive across waits without retaining the scheduler.
                let _ = capacity_owner.as_ref();
                let new_capacity = match capacity_watch.as_mut() {
                    Some(rx) => tokio::select! {
                        () = notify.notified() => None,
                        _ = tick.tick() => None,
                        result = rx.changed() => match result {
                            Ok(()) => Some(*rx.borrow()),
                            Err(_) => {
                                capacity_watch = None;
                                continue;
                            }
                        },
                    },
                    None => {
                        tokio::select! {
                            () = notify.notified() => {}
                            _ = tick.tick() => {}
                        }
                        None
                    }
                };
                let Some(scheduler) = weak.upgrade() else {
                    break;
                };
                match new_capacity {
                    Some(new_cap) => scheduler.apply_new_capacity(new_cap),
                    None => while scheduler.wake_next_waiter() {},
                }
            }
        });
    }

    /// Sample capacity and autoscaling gauges off the admission path. The weak reference
    /// lets the sampler exit on the next tick after the scheduler drops.
    pub fn spawn_sampler(self: &Arc<Self>, interval: Duration) {
        let weak = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "sampler holds only a Weak<Self> and exits when the scheduler is dropped"
        )]
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(scheduler) = weak.upgrade() else {
                    break;
                };
                scheduler.sample_metrics();
            }
        });
    }

    /// Read slot atomics and lock queues independently. Never touch the inflight registry.
    fn sample_metrics(&self) {
        let capacity = self.slot_pool.capacity();
        let mut total_inflight: u32 = 0;
        for class in Class::ALL {
            let inflight = self.slot_pool.inflight(class);
            total_inflight += u32::from(inflight);
            let depth = self.class_queues[class as usize].depth();
            let limit = self.class_queues[class as usize].capacity();
            super::metrics::set_inflight(class, inflight);
            super::metrics::set_queue_depth(class, depth);
            super::metrics::set_queue_size_limit(class, limit);
            super::metrics::set_class_capacity_pressure(
                class,
                self.class_pressure(class, inflight, depth, limit, capacity),
            );
        }
        let utilization = if capacity == 0 {
            0.0
        } else {
            f64::from(total_inflight) / f64::from(capacity)
        };
        super::metrics::set_utilization(utilization);
    }

    /// Pressure is the worse of queue and slot pressure, normalized to 0–1.
    fn class_pressure(
        &self,
        class: Class,
        inflight: u16,
        depth: usize,
        limit: usize,
        capacity: u16,
    ) -> f64 {
        let queue_pressure = if limit == 0 {
            0.0
        } else {
            depth as f64 / limit as f64
        };
        let higher_reserved: u32 = Class::ALL
            .iter()
            .filter(|&&c| c > class)
            .map(|&c| u32::from(self.slot_pool.reserved(c)))
            .sum();
        let headroom = u32::from(capacity).saturating_sub(higher_reserved).max(1);
        let overflow =
            u32::from(inflight).saturating_sub(u32::from(self.slot_pool.reserved(class)));
        let slot_pressure = f64::from(overflow) / f64::from(headroom);
        queue_pressure.max(slot_pressure).min(1.0)
    }

    /// Capacity and reservations are separate atomics. Publish reservations first on growth
    /// so new slots aren't exposed before higher classes can claim their share. On shrink,
    /// lower capacity first. `slots_available_to` saturates, so temporary excess reservations
    /// can restrict admissions without creating extra headroom.
    fn apply_new_capacity(&self, new_capacity: u16) {
        let old = self.slot_pool.capacity();
        if new_capacity == old {
            return;
        }

        let desired =
            desired_reservations(self.reserved_floor, &self.reserved_per_slot, new_capacity);
        let desired_total: u32 = desired.iter().map(|&r| u32::from(r)).sum();
        let new_reserved = if desired_total > u32::from(new_capacity) {
            let clamped = clamp_reservations_to_capacity(desired, new_capacity);
            let reserved_total: u32 = clamped.iter().map(|&r| u32::from(r)).sum();
            warn!(
                new_capacity,
                desired_total_reserved = desired_total,
                reserved_system = clamped[Class::System as usize],
                reserved_interactive = clamped[Class::Interactive as usize],
                reserved_default = clamped[Class::Default as usize],
                reserved_bulk = clamped[Class::Bulk as usize],
                unreserved = u32::from(new_capacity).saturating_sub(reserved_total),
                "scheduler: capacity is below the configured reservations; each class keeps the \
                 same fraction of its reservation and the rest of the pool is shared by every class"
            );
            clamped
        } else {
            desired
        };

        if new_capacity > old {
            for class in Class::ALL {
                self.slot_pool
                    .set_reserved(class, new_reserved[class as usize]);
            }
            self.slot_pool.set_capacity(new_capacity);
            self.release_notify.notify_one();
        } else {
            self.slot_pool.set_capacity(new_capacity);
            for class in Class::ALL {
                self.slot_pool
                    .set_reserved(class, new_reserved[class as usize]);
            }
        }
    }
}

/// On exit without admission, call `ClassQueue::leave` so an abandoned waiter stops
/// counting toward the queue limit and depth gauge. If the future drops without an outcome,
/// record the wait and `client_cancelled` here because the caller gets no result. Cancelling
/// the child token on every exit is harmless after dequeue because it has no readers.
struct QueuedWait<'a> {
    class: Class,
    enqueued_at: Instant,
    queue: &'a dyn ClassQueue,
    ticket: u64,
    admitted: bool,
    waiter_cancel: CancellationToken,
    release_notify: Arc<Notify>,
    outcome_reached: bool,
}

impl Drop for QueuedWait<'_> {
    fn drop(&mut self) {
        if !self.outcome_reached {
            super::metrics::record_queue_wait(self.class, self.enqueued_at.elapsed());
            super::metrics::record_admit(self.class, super::metrics::outcome::CLIENT_CANCELLED);
        }
        if !self.admitted {
            self.queue.leave(self.ticket);
        }
        self.waiter_cancel.cancel();
        self.release_notify.notify_one();
    }
}

/// Apply `ClassConfig::reserved_per_slot` and cap each result at capacity. The sum may
/// still exceed capacity.
fn desired_reservations(floor: [u16; 4], per_slot: &[f64; 4], capacity: u16) -> [u16; 4] {
    let cap = u32::from(capacity);
    Class::ALL.map(|class| {
        let i = class as usize;
        // Even a validated finite share can overflow on multiplication.
        let share = (per_slot[i] * f64::from(capacity)).ceil();
        let share = if share.is_finite() && share >= 0.0 {
            share as u32
        } else {
            0
        };
        u32::from(floor[i]).max(share).min(cap) as u16
    })
}

/// Leave fitting reservations alone. Otherwise scale proportionally and round down so
/// a high-priority floor cannot take the entire small pool. Share the remainder. If the
/// scaled reservations fill a nonempty pool exactly, reclaim one slot from the largest
/// so a class without a reservation can still use an idle pool.
fn clamp_reservations_to_capacity(desired: [u16; 4], capacity: u16) -> [u16; 4] {
    let desired_total: u64 = desired.iter().map(|&r| u64::from(r)).sum();
    if desired_total <= u64::from(capacity) {
        return desired;
    }
    // The divisor is positive and scaling down keeps each result within `u16`.
    let mut out = desired.map(|r| (u64::from(r) * u64::from(capacity) / desired_total) as u16);
    let reserved_total: u32 = out.iter().map(|&r| u32::from(r)).sum();
    if capacity > 0 && reserved_total >= u32::from(capacity) {
        // `max_by_key` picks the last maximum, the highest class among those tied.
        if let Some(largest) = Class::ALL
            .iter()
            .copied()
            .max_by_key(|&class| out[class as usize])
        {
            out[largest as usize] = out[largest as usize].saturating_sub(1);
        }
    }
    out
}

fn queue_for(settings: &SchedulerSettings, class: Class) -> Arc<dyn ClassQueue> {
    Arc::new(FifoClassQueue::new(
        settings.class_config(class).queue_size as usize,
    ))
}

/// Holds one slot until drop, which unregisters the handle, releases the slot and wakes
/// the dispatcher.
pub struct SchedulerPermit {
    scheduler: Arc<PriorityScheduler>,
    handle: Arc<InflightHandle>,
    place: usize,
}

impl SchedulerPermit {
    pub fn handle(&self) -> &Arc<InflightHandle> {
        &self.handle
    }

    /// Call once on the first data frame to mark TTFT (see [`InflightHandle`] for units).
    /// If preemption won, this returns `false` and the edge must end the stream without that frame.
    pub fn try_mark_first_byte(&self) -> bool {
        let now_ms = self.handle.admitted_at().elapsed().as_millis() as u64;
        let marked = self.handle.try_mark_first_byte(now_ms);
        if marked {
            self.scheduler.leave_ahead_count(&self.handle);
        }
        marked
    }

    /// The scheduler fires this token on preemption. Handlers can `select!` on it.
    pub fn cancel_token(&self) -> CancellationToken {
        self.handle.cancel_token()
    }
}

impl std::fmt::Debug for SchedulerPermit {
    // Avoid requiring `Debug` on `PriorityScheduler`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerPermit")
            .field("class", &self.handle.class())
            .field("request_id", self.handle.request_id())
            .finish()
    }
}

impl Drop for SchedulerPermit {
    fn drop(&mut self) {
        self.scheduler.release_inflight(&self.handle, self.place);
    }
}

impl Permit for SchedulerPermit {
    fn first_data_frame(&mut self) -> bool {
        self.try_mark_first_byte()
    }
}

/// Count handles inspected by victim search on this thread so tests need no clock.
#[cfg(test)]
mod victim_walk {
    use std::cell::Cell;

    thread_local! {
        static STEPS: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn step() {
        STEPS.with(|steps| steps.set(steps.get() + 1));
    }

    pub(super) fn take() -> u64 {
        STEPS.with(|steps| steps.replace(0))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/engine/tests.rs"]
mod tests;
