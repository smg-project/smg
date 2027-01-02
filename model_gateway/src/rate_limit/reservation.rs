use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use tokio::runtime::Handle;
use tracing::warn;
use uuid::Uuid;

use super::{backend::UsageSettlement, backend_in_use::Backend};
use crate::routers::common::placement::{relay_slot, RelaySlot};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReservationState {
    Open = 0,
    Settled = 1,
    Closed = 2,
    Abandoned = 3,
}

/// Only the first of settle_success, close_reserved_only or abandon_if_open takes effect; later
/// calls are no-ops, so a Drop-triggered abandon after an explicit close is safe.
pub struct SharedReservationHandle {
    state: AtomicU8,
    backend: Backend,
    request_charge_id: Uuid,
}

impl SharedReservationHandle {
    pub(crate) fn new(backend: impl Into<Backend>, request_charge_id: Uuid) -> Self {
        Self {
            state: AtomicU8::new(ReservationState::Open as u8),
            backend: backend.into(),
            request_charge_id,
        }
    }

    fn try_transition(&self, target: ReservationState) -> bool {
        self.state
            .compare_exchange(
                ReservationState::Open as u8,
                target as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Settle from final, authoritative usage.
    pub async fn settle_success(&self, usage: UsageSettlement) {
        if self.try_transition(ReservationState::Settled) {
            self.backend
                .settle_success(self.request_charge_id, usage)
                .await;
        }
    }

    /// Close without settlement (success-with-no-usage, or terminal failure after admission) —
    /// keeps the reserved-input debit.
    pub async fn close_reserved_only(&self) {
        if self.try_transition(ReservationState::Closed) {
            self.backend
                .close_reserved_only(self.request_charge_id)
                .await;
        }
    }

    /// Abandon keeps the reserved debit rather than refunding it; already-admitted budget is not
    /// returned.
    pub(crate) fn abandon_if_open(self: &Arc<Self>) {
        if !self.try_transition(ReservationState::Abandoned) {
            return;
        }
        let request_charge_id = self.request_charge_id;
        match &self.backend {
            Backend::Local(local) => local.abandon_now(request_charge_id),
            Backend::Dyn(_) => {
                let Ok(runtime) = Handle::try_current() else {
                    warn!(
                        %request_charge_id,
                        "rate-limit reservation dropped without a Tokio runtime; skipping detached abandon"
                    );
                    return;
                };
                let backend = self.backend.clone();
                runtime.spawn(async move {
                    backend.abandon(request_charge_id).await;
                });
            }
        }
    }
}

/// Held by a streaming response's body so an aborted or disconnected stream still abandons an open
/// reservation instead of leaking it.
pub struct ReservationAttachment {
    handle: Arc<SharedReservationHandle>,
    relay_slot: Option<RelaySlot>,
}

impl ReservationAttachment {
    pub fn new(handle: Arc<SharedReservationHandle>) -> Self {
        let relay_slot = relay_slot();
        Self { handle, relay_slot }
    }
}

impl Drop for ReservationAttachment {
    fn drop(&mut self) {
        if !self.relay_slot.as_ref().is_some_and(RelaySlot::is_requeued) {
            self.handle.abandon_if_open();
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/reservation/tests.rs"]
mod tests;
