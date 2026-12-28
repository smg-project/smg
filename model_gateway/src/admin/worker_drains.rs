//! Replica-local evidence for a single HTTP registration, independent of job status.

use std::{
    collections::{hash_map::Entry, HashMap},
    fmt::{Display, Write},
    sync::Arc,
};

use parking_lot::{Mutex, MutexGuard};
use serde::Serialize;
use smg_worker::{
    http_dispatch::{HttpDispatchGate, HttpDrainState},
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
    gate: Arc<HttpDispatchGate>,
    expires_at: Instant,
    committed: bool,
}

#[derive(Default)]
struct Receipts {
    slots: HashMap<Uuid, Slot>,
    // Rollback can leave an early hint, never a late one.
    next_expiry: Option<Instant>,
    refusals: u64,
    expirations: u64,
}

pub(crate) struct DrainReceiptStore {
    gateway_instance_id: Uuid,
    inner: Mutex<Receipts>,
}

impl DrainReceiptStore {
    pub(super) fn new() -> Self {
        Self {
            gateway_instance_id: Uuid::now_v7(),
            inner: Mutex::default(),
        }
    }

    /// Expiration needs no timer. Only a management operation at or after the
    /// earliest deadline scans the bounded table.
    fn live(&self) -> (MutexGuard<'_, Receipts>, Instant) {
        let mut records = self.inner.lock();
        let now = Instant::now();
        if records.next_expiry.is_some_and(|deadline| deadline <= now) {
            let before = records.slots.len();
            let mut next = None;
            records.slots.retain(|_, slot| {
                if slot.expires_at <= now {
                    return false;
                }
                next = Some(slot.expires_at.min(next.unwrap_or(slot.expires_at)));
                true
            });
            records.next_expiry = next;
            records.expirations = records
                .expirations
                .saturating_add((before - records.slots.len()) as u64);
        }
        (records, now)
    }

    pub(super) fn reserve<'a>(
        &'a self,
        worker_id: &'a WorkerId,
        gate: Arc<HttpDispatchGate>,
    ) -> Option<DrainReservation<'a>> {
        let registration_revision = gate.registration_revision();
        let (mut records, now) = self.live();
        if records.slots.len() >= RECEIPT_CAPACITY {
            records.refusals = records.refusals.saturating_add(1);
            return None;
        }
        let expires_at = now + RECEIPT_TTL;
        let receipt_id = loop {
            let id = Uuid::now_v7();
            if let Entry::Vacant(entry) = records.slots.entry(id) {
                entry.insert(Slot {
                    worker_id: worker_id.clone(),
                    gate,
                    expires_at,
                    committed: false,
                });
                break id;
            }
        };
        records.next_expiry = Some(expires_at.min(records.next_expiry.unwrap_or(expires_at)));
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
            HttpDrainState::Pending => ("pending", None),
            HttpDrainState::Stopped => ("stopped", None),
            HttpDrainState::Drained => ("drained", None),
            HttpDrainState::Superseded => ("not_proven", Some("registration_changed")),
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
    pub(super) oldest_pending: Duration,
}

impl DrainReceiptStore {
    pub(super) fn metrics_snapshot(&self) -> DrainReceiptMetrics {
        let (records, now) = self.live();
        let mut metrics = DrainReceiptMetrics {
            occupied: records.slots.len(),
            refusals: records.refusals,
            expirations: records.expirations,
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
            if age > metrics.oldest_pending && gate.state() == HttpDrainState::Pending {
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
        series(out, "smg_worker_drain_receipt_capacity_refusals_total", "counter",
            "Worker drain receipt reservations refused because the store was full after expiry cleanup.", metrics.refusals);
        series(out, "smg_worker_drain_receipt_expirations_total", "counter",
            "Worker drain receipt slots reclaimed after expiry, including provisional reservations.", metrics.expirations);
        series(out, "smg_worker_drain_oldest_pending_age_seconds", "gauge",
            "Seconds since reservation of the oldest unexpired committed pending worker drain receipt, or zero.",
            metrics.oldest_pending.as_secs_f64());
    }
}

/// A cancelled submission releases its receipt, not any job the queue kept.
#[must_use]
pub(super) struct DrainReservation<'a> {
    store: &'a DrainReceiptStore,
    worker_id: &'a WorkerId,
    registration_revision: u64,
    receipt_id: Uuid,
    committed: bool,
}

impl DrainReservation<'_> {
    pub(super) fn commit(mut self) -> DrainReceipt {
        // A very late handoff cannot restart a receipt's lifetime.
        if let Some(slot) = self.store.live().0.slots.get_mut(&self.receipt_id) {
            slot.committed = true;
        }
        self.committed = true;
        self.store.receipt(
            self.worker_id.clone(),
            self.registration_revision,
            self.receipt_id,
        )
    }
}

impl Drop for DrainReservation<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let (mut records, _) = self.store.live();
            records.slots.remove(&self.receipt_id);
            if records.slots.is_empty() {
                records.next_expiry = None;
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/admin/worker_drains/tests.rs"]
mod tests;
