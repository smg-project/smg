use std::sync::Arc;

use tokio_util::sync::CancellationToken;

use super::inflight::InflightHandle;
use crate::middleware::edge_body::Permit;

/// What a permit asks of the scheduler that issued it.
pub(super) trait PermitIssuer: Send + Sync {
    fn release_inflight(&self, handle: &InflightHandle, place: usize);

    fn leave_ahead_count(&self, handle: &InflightHandle);
}

/// Holds one slot until drop, which unregisters the handle, releases the slot and wakes the
/// dispatcher.
pub struct SchedulerPermit {
    scheduler: Arc<dyn PermitIssuer>,
    handle: Arc<InflightHandle>,
    place: usize,
}

impl SchedulerPermit {
    pub(super) fn new(
        scheduler: Arc<dyn PermitIssuer>,
        handle: Arc<InflightHandle>,
        place: usize,
    ) -> Self {
        Self {
            scheduler,
            handle,
            place,
        }
    }

    pub fn handle(&self) -> &Arc<InflightHandle> {
        &self.handle
    }

    /// If preemption won, this returns `false` and the edge must end the stream without that frame.
    pub fn try_mark_first_byte(&self) -> bool {
        let now_ms = self.handle.admitted_at().elapsed().as_millis() as u64;
        let marked = self.handle.try_mark_first_byte(now_ms);
        if marked {
            self.scheduler.leave_ahead_count(&self.handle);
        }
        marked
    }

    /// Returns the token the scheduler cancels when it preempts this request.
    pub fn cancel_token(&self) -> CancellationToken {
        self.handle.cancel_token()
    }

    /// See [`InflightHandle::is_preemptible`].
    pub fn is_preemptible(&self) -> bool {
        self.handle.is_preemptible()
    }
}

impl std::fmt::Debug for SchedulerPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.handle.fmt_as("SchedulerPermit", f)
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
