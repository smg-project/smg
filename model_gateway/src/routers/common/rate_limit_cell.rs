use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use axum::response::Response;
use parking_lot::Mutex;

use crate::{
    middleware::TenantRequestMeta,
    rate_limit::{
        rejection_response, RateLimitManager, Reservation, ReservationAttachment, ReserveRequest,
        SharedReservationHandle, UsageSettlement,
    },
};

#[derive(Clone)]
pub(crate) enum RateLimitOutcome {
    Admitted(Arc<SharedReservationHandle>),
    Denied,
}

/// Unless handed off, an open reservation is abandoned on drop; the first resolution wins by CAS.
/// Streaming bodies can outlive the cell and need [`Self::take_for_streaming_handoff`].
pub(crate) struct RateLimitCell {
    outcome: Mutex<Option<RateLimitOutcome>>,
    handed_off: AtomicBool,
}

impl RateLimitCell {
    pub(crate) fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            handed_off: AtomicBool::new(false),
        }
    }

    pub(crate) fn peek(&self) -> Option<RateLimitOutcome> {
        self.outcome.lock().clone()
    }

    #[cfg(test)]
    pub(crate) fn set_for_test(&self, outcome: RateLimitOutcome) {
        self.set(outcome);
    }

    fn set(&self, outcome: RateLimitOutcome) {
        *self.outcome.lock() = Some(outcome);
    }

    /// Call once per logical request before any dispatch; repeating could create two handles for
    /// one charge ID.
    pub(crate) async fn reserve(
        &self,
        manager: &RateLimitManager,
        tenant_meta: &TenantRequestMeta,
        model_id: &str,
        estimated_input_tokens: u32,
    ) -> Result<(), Response> {
        let request = ReserveRequest {
            request_charge_id: tenant_meta.request_charge_id,
            tenant_key: tenant_meta.tenant_key.clone(),
            model_id: Some(model_id),
            estimated_input_tokens,
        };
        match manager.reserve(request).await {
            Reservation::Admitted(handle) => {
                self.set(RateLimitOutcome::Admitted(handle));
                Ok(())
            }
            Reservation::Denied { retry_after_secs } => {
                self.set(RateLimitOutcome::Denied);
                Err(rejection_response(retry_after_secs))
            }
        }
    }

    /// Call just before attaching a `ReservationAttachment` to a streaming response, so the cell's
    /// drop cannot preempt settlement.
    pub(crate) fn take_for_streaming_handoff(&self) -> Option<Arc<SharedReservationHandle>> {
        match self.peek() {
            Some(RateLimitOutcome::Admitted(handle)) => {
                self.handed_off.store(true, Ordering::Release);
                Some(handle)
            }
            _ => None,
        }
    }

    pub(crate) fn stream_reservation(cell: Option<&Self>) -> Option<Arc<SharedReservationHandle>> {
        cell.and_then(Self::take_for_streaming_handoff)
    }

    pub(crate) async fn settle(&self, usage: UsageSettlement) {
        if let Some(RateLimitOutcome::Admitted(handle)) = self.peek() {
            handle.settle_success(usage).await;
        }
    }

    pub(crate) async fn close_unsettled(&self) {
        if let Some(RateLimitOutcome::Admitted(handle)) = self.peek() {
            handle.close_reserved_only().await;
        }
    }
}

impl Drop for RateLimitCell {
    fn drop(&mut self) {
        if self.handed_off.load(Ordering::Acquire) {
            return;
        }
        if let Some(RateLimitOutcome::Admitted(handle)) = self.outcome.get_mut().take() {
            // Dropping the attachment calls the private `SharedReservationHandle::abandon_if_open`.
            drop(ReservationAttachment::new(handle));
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/rate_limit_cell/tests.rs"]
mod tests;
