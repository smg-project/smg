//! Replica-local evidence for a single HTTP registration, independent of job status.

use std::{
    collections::{hash_map::Entry, HashMap},
    fmt::{Display, Write},
    sync::Arc,
};

use parking_lot::{Mutex, MutexGuard};
use serde::Serialize;
use smg_worker::{
    dispatch::{DispatchGate, DrainState},
    registry::WorkerId,
};
use tokio::time::{Duration, Instant};
use uuid::Uuid;

pub(super) const RECEIPT_CAPACITY: usize = 4096;
pub(super) const RECEIPT_TTL: Duration = Duration::from_secs(48 * 60 * 60);

#[derive(Debug, Serialize)]
pub struct DrainReceipt {
    pub worker_id: WorkerId,
    pub registration_revision: u64,
    pub gateway_instance_id: Uuid,
    pub receipt_id: Uuid,
    pub status_url: String,
}

#[derive(Debug, Serialize)]
pub struct DrainStatus {
    #[serde(flatten)]
    pub receipt: DrainReceipt,
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

struct Slot {
    worker_id: WorkerId,
    gate: Arc<DispatchGate>,
    expires_at: Instant,
    order: u64,
    committed: bool,
    submitting: usize,
}

impl Slot {
    fn idle(&self) -> bool {
        self.committed && self.submitting == 0
    }
}

#[derive(Default)]
struct Receipts {
    slots: HashMap<Uuid, Slot>,
    // Each store serves one registry, where registration revisions are unique.
    by_revision: HashMap<u64, Uuid>,
    next_order: u64,
    // An eviction scan omits busy slots. Restart if one became eligible.
    idle_epoch: u64,
    // Rollback or eviction can leave an early hint, never a late one.
    next_expiry: Option<Instant>,
    refusals: u64,
    expirations: u64,
    evictions: u64,
}

impl Receipts {
    fn remove(&mut self, id: Uuid) {
        if let Some(slot) = self.slots.remove(&id) {
            self.by_revision.remove(&slot.gate.registration_revision());
        }
        if self.slots.is_empty() {
            self.next_expiry = None;
        }
    }

    fn expire(&mut self, now: Instant) {
        if self.next_expiry.is_none_or(|deadline| deadline > now) {
            return;
        }
        let before = self.slots.len();
        let mut next = None;
        self.slots.retain(|_, slot| {
            if slot.expires_at <= now {
                self.by_revision.remove(&slot.gate.registration_revision());
                return false;
            }
            next = Some(slot.expires_at.min(next.unwrap_or(slot.expires_at)));
            true
        });
        self.next_expiry = next;
        self.expirations = self
            .expirations
            .saturating_add((before - self.slots.len()) as u64);
    }
}

pub(crate) struct DrainReceiptStore {
    gateway_instance_id: Uuid,
    inner: Mutex<Receipts>,
}

impl DrainReceiptStore {
    pub(super) fn new(gateway_instance_id: Uuid) -> Self {
        Self {
            gateway_instance_id,
            inner: Mutex::default(),
        }
    }

    /// Expiration needs no timer. Only a management operation at or after the
    /// earliest deadline scans the bounded table.
    fn live(&self) -> (MutexGuard<'_, Receipts>, Instant) {
        let mut records = self.inner.lock();
        let now = Instant::now();
        records.expire(now);
        (records, now)
    }

    fn admission(&self, revision: u64) -> Option<(MutexGuard<'_, Receipts>, Instant)> {
        let (mut records, mut now) = self.live();
        while records.slots.len() == RECEIPT_CAPACITY
            && !records.by_revision.contains_key(&revision)
        {
            let epoch = records.idle_epoch;
            let mut candidates: Vec<_> = records
                .slots
                .iter()
                .filter(|(_, slot)| slot.idle())
                .map(|(&id, slot)| (id, slot.order, Arc::clone(&slot.gate)))
                .collect();
            drop(records);
            #[cfg(test)]
            if tests::AFTER_READ.with(|hook| hook.borrow().is_some()) {
                candidates.sort_unstable_by_key(|(_, order, _)| *order);
            }

            // Read newest first, outside the store lock. Terminal states cannot
            // revert, so every older gate found nonterminal was also nonterminal
            // when we observed the last terminal candidate.
            candidates.sort_unstable_by_key(|(_, order, _)| std::cmp::Reverse(*order));
            let mut oldest = None;
            for (id, order, gate) in candidates {
                let state = gate.state();
                #[cfg(test)]
                if let Some(hook) = tests::AFTER_READ.take() {
                    hook();
                }
                if matches!(state, DrainState::Drained | DrainState::Superseded) {
                    oldest = Some((id, order));
                }
            }
            (records, now) = self.live();
            if records.slots.len() < RECEIPT_CAPACITY || records.by_revision.contains_key(&revision)
            {
                break;
            }
            if records.idle_epoch != epoch {
                continue;
            }
            let Some((id, order)) = oldest else {
                records.refusals = records.refusals.saturating_add(1);
                return None;
            };
            if records
                .slots
                .get(&id)
                .is_some_and(|slot| slot.order == order && slot.idle())
            {
                records.remove(id);
                records.evictions = records.evictions.saturating_add(1);
            }
        }
        Some((records, now))
    }

    pub(super) fn reserve<'a>(
        &'a self,
        worker_id: &'a WorkerId,
        gate: Arc<DispatchGate>,
    ) -> Option<DrainReservation<'a>> {
        let registration_revision = gate.registration_revision();
        let (mut records, now) = self.admission(registration_revision)?;
        let receipt_id = if let Some(&id) = records.by_revision.get(&registration_revision) {
            records.slots.get_mut(&id)?.submitting += 1;
            id
        } else {
            let expires_at = now + RECEIPT_TTL;
            let order = records.next_order;
            records.next_order += 1;
            let id = loop {
                let id = Uuid::now_v7();
                if let Entry::Vacant(entry) = records.slots.entry(id) {
                    entry.insert(Slot {
                        worker_id: worker_id.clone(),
                        gate,
                        expires_at,
                        order,
                        committed: false,
                        submitting: 1,
                    });
                    break id;
                }
            };
            records.by_revision.insert(registration_revision, id);
            records.next_expiry = Some(expires_at.min(records.next_expiry.unwrap_or(expires_at)));
            id
        };
        Some(DrainReservation {
            store: self,
            worker_id,
            registration_revision,
            receipt_id,
            committed: false,
        })
    }

    fn receipt(
        &self,
        worker_id: WorkerId,
        registration_revision: u64,
        receipt_id: Uuid,
    ) -> DrainReceipt {
        let gateway_instance_id = self.gateway_instance_id;
        DrainReceipt {
            worker_id,
            registration_revision,
            gateway_instance_id,
            receipt_id,
            status_url: format!("/worker-drains/{gateway_instance_id}/{receipt_id}"),
        }
    }

    #[cfg(test)]
    pub(super) fn committed_id(&self, revision: u64) -> Option<Uuid> {
        let (records, _) = self.live();
        let id = *records.by_revision.get(&revision)?;
        records.slots.get(&id)?.committed.then_some(id)
    }

    pub(super) fn lookup(
        &self,
        gateway_instance_id: Uuid,
        receipt_id: Uuid,
    ) -> Option<DrainStatus> {
        if gateway_instance_id != self.gateway_instance_id {
            return None;
        }
        let (worker_id, gate) = {
            let (records, _) = self.live();
            let slot = records
                .slots
                .get(&receipt_id)
                .filter(|slot| slot.committed)?;
            (slot.worker_id.clone(), Arc::clone(&slot.gate))
        };
        let (state, reason) = match gate.state() {
            DrainState::Stopped => ("stopped", None),
            DrainState::Drained => ("drained", None),
            DrainState::Superseded => ("not_proven", Some("registration_changed")),
            _ => ("pending", None),
        };
        Some(DrainStatus {
            receipt: self.receipt(worker_id, gate.registration_revision(), receipt_id),
            state,
            reason,
        })
    }
}

pub(super) struct DrainReceiptMetrics {
    pub(super) occupied: usize,
    pub(super) refusals: u64,
    pub(super) expirations: u64,
    pub(super) evictions: u64,
    pub(super) oldest_pending: Duration,
}

impl DrainReceiptStore {
    pub(super) fn metrics_snapshot(&self) -> DrainReceiptMetrics {
        let (records, now) = self.live();
        let mut metrics = DrainReceiptMetrics {
            occupied: records.slots.len(),
            refusals: records.refusals,
            expirations: records.expirations,
            evictions: records.evictions,
            oldest_pending: Duration::ZERO,
        };
        let candidates: Vec<_> = records
            .slots
            .values()
            .filter(|slot| slot.committed)
            .map(|slot| (slot.expires_at, Arc::clone(&slot.gate)))
            .collect();
        drop(records);

        // A gate can change state without any change to the receipt table.
        for (expiry, gate) in candidates {
            let age = RECEIPT_TTL.saturating_sub(expiry.saturating_duration_since(now));
            if age > metrics.oldest_pending && gate.state() == DrainState::Pending {
                metrics.oldest_pending = age;
            }
        }
        metrics
    }

    pub(crate) fn render_series(&self, out: &mut String) {
        fn series(out: &mut String, name: &str, kind: &str, help: &str, value: impl Display) {
            let _ = writeln!(
                out,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
            );
        }
        let metrics = self.metrics_snapshot();
        series(
            out,
            "smg_worker_drain_receipts",
            "gauge",
            "Unexpired worker drain receipt slots, including provisional reservations.",
            metrics.occupied,
        );
        series(
            out,
            "smg_worker_drain_receipt_capacity_refusals_total",
            "counter",
            "Worker drain receipt reservations refused because no slot could be reclaimed.",
            metrics.refusals,
        );
        series(out, "smg_worker_drain_receipt_evictions_total", "counter",
            "Terminal worker drain receipts evicted before expiry to make room for new registrations.", metrics.evictions);
        series(out, "smg_worker_drain_receipt_expirations_total", "counter",
            "Worker drain receipt slots reclaimed after expiry, including provisional reservations.", metrics.expirations);
        series(out, "smg_worker_drain_oldest_pending_age_seconds", "gauge",
            "Seconds since reservation of the oldest unexpired committed pending worker drain receipt, or zero.",
            metrics.oldest_pending.as_secs_f64());
    }
}

/// Each submission holds one claim. Only the last cancellation of an
/// uncommitted reservation releases the slot.
#[must_use]
pub(super) struct DrainReservation<'a> {
    store: &'a DrainReceiptStore,
    worker_id: &'a WorkerId,
    registration_revision: u64,
    receipt_id: Uuid,
    committed: bool,
}

impl DrainReservation<'_> {
    pub(super) fn retain_on_drop(&mut self) {
        self.committed = true;
    }

    pub(super) fn commit(mut self) -> DrainReceipt {
        self.retain_on_drop();
        self.store.receipt(
            self.worker_id.clone(),
            self.registration_revision,
            self.receipt_id,
        )
    }
}

impl Drop for DrainReservation<'_> {
    fn drop(&mut self) {
        let (mut records, _) = self.store.live();
        // An expired submission must never affect a later receipt for this gate.
        if let Some(slot) = records.slots.get_mut(&self.receipt_id) {
            slot.committed |= self.committed;
            slot.submitting -= 1;
            if slot.idle() {
                records.idle_epoch = records.idle_epoch.wrapping_add(1);
            } else if slot.submitting == 0 {
                records.remove(self.receipt_id);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/admin/worker_drains/tests.rs"]
mod tests;
