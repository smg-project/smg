//! Tenant rate-limit reservations shared across a router's retry attempts.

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

/// One cell per logical request. Retries reuse its outcome. Neither `peek` nor `set`
/// holds the mutex across an await.
///
/// Unless handed off, an open reservation is abandoned on drop, even if the scheduler
/// preempts routing before any response. The first resolution wins by CAS, so inline
/// settlement or a close after retries makes abandonment a no-op. Streaming bodies
/// can outlive the cell and need [`Self::take_for_streaming_handoff`].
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

    /// Call once per logical request before any dispatch. Repeating the reservation
    /// could create two handles for one charge ID. A denial returns HTTP 429 with
    /// `Retry-After` for a positive finite wait.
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

    /// Call just before attaching a `ReservationAttachment` to a streaming response.
    /// Handoff defers abandonment of an open handle until the body drops, so the
    /// cell's earlier drop cannot preempt settlement.
    /// Returns `None` without a handoff if reservation was skipped or denied.
    pub(crate) fn take_for_streaming_handoff(&self) -> Option<Arc<SharedReservationHandle>> {
        match self.peek() {
            Some(RateLimitOutcome::Admitted(handle)) => {
                self.handed_off.store(true, Ordering::Release);
                Some(handle)
            }
            _ => None,
        }
    }

    /// Like [`Self::take_for_streaming_handoff`]. Only unit test contexts may lack a cell.
    /// On gRPC success the streaming processor settles actual usage. On error or early
    /// disconnect the body's attachment abandons the reservation if still open.
    pub(crate) fn stream_reservation(cell: Option<&Self>) -> Option<Arc<SharedReservationHandle>> {
        cell.and_then(Self::take_for_streaming_handoff)
    }

    /// Settle a buffered success with the engine's counts. No effect without an open
    /// reservation, including when rate limiting is off or preparation failed before reserve.
    pub(crate) async fn settle(&self, usage: UsageSettlement) {
        if let Some(RateLimitOutcome::Admitted(handle)) = self.peek() {
            handle.settle_success(usage).await;
        }
    }

    /// On terminal failure, close any open reservation and keep the reserved debit.
    /// Safe alongside settlement or a streaming attachment (see [`RateLimitCell`]).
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
