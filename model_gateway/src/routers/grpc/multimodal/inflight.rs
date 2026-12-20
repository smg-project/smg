use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::response::Response;
use http::{header::RETRY_AFTER, HeaderValue, StatusCode};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::{middleware::SHED_RETRY_AFTER_SECS, observability::metrics::Metrics, routers::error};

/// Granularity of the budget, so the permit count stays within the semaphore's range;
/// a budget below one unit rounds to nothing, which the configuration refuses.
pub(crate) const UNIT_BYTES: usize = 1024;
const WAIT: Duration = Duration::from_secs(2);

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum InflightRefusal {
    TooLarge,
    Busy,
}

pub(crate) struct MultimodalInflight {
    budget_bytes: usize,
    units: usize,
    semaphore: Arc<Semaphore>,
    waiting: AtomicUsize,
    wait: Duration,
}

impl MultimodalInflight {
    pub(crate) fn new(budget_bytes: usize) -> Self {
        // Rounded down; a budget under one unit admits nothing.
        let units = (budget_bytes / UNIT_BYTES).min(Semaphore::MAX_PERMITS);
        Self {
            budget_bytes: units * UNIT_BYTES,
            units,
            semaphore: Arc::new(Semaphore::new(units)),
            waiting: AtomicUsize::new(0),
            wait: WAIT,
        }
    }

    #[cfg(test)]
    fn with_wait(mut self, wait: Duration) -> Self {
        self.wait = wait;
        self
    }

    pub(crate) fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub(crate) async fn reserve(&self, bytes: usize) -> Result<InflightPermit, InflightRefusal> {
        let units = bytes.div_ceil(UNIT_BYTES);
        if units > self.units {
            return Err(InflightRefusal::TooLarge);
        }
        let Ok(permit_units) = u32::try_from(units) else {
            return Err(InflightRefusal::TooLarge);
        };
        // A queued request keeps its media, so arrivals past one budget's worth of queue are turned
        // away to bound what the gateway holds.
        let queued = Waiting::enter(&self.waiting, units);
        if queued.total() > self.units {
            return Err(InflightRefusal::Busy);
        }
        let acquire = Arc::clone(&self.semaphore).acquire_many_owned(permit_units);
        match tokio::time::timeout(self.wait, acquire).await {
            Ok(Ok(permit)) => Ok(InflightPermit::counting(bytes, Some(permit))),
            Ok(Err(_)) | Err(_) => Err(InflightRefusal::Busy),
        }
    }
}

struct Waiting<'a> {
    waiting: &'a AtomicUsize,
    units: usize,
    total: usize,
}

impl<'a> Waiting<'a> {
    fn enter(waiting: &'a AtomicUsize, units: usize) -> Self {
        let total = waiting.fetch_add(units, Ordering::AcqRel) + units;
        Self {
            waiting,
            units,
            total,
        }
    }

    fn total(&self) -> usize {
        self.total
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.waiting.fetch_sub(self.units, Ordering::AcqRel);
    }
}

#[derive(Debug)]
pub(crate) struct InflightPermit {
    _permit: Option<OwnedSemaphorePermit>,
    bytes: usize,
}

impl InflightPermit {
    fn counting(bytes: usize, permit: Option<OwnedSemaphorePermit>) -> Self {
        Metrics::record_mm_inflight_reserved(bytes);
        Self {
            _permit: permit,
            bytes,
        }
    }
}

impl Drop for InflightPermit {
    fn drop(&mut self) {
        Metrics::record_mm_inflight_released(self.bytes);
    }
}

pub(crate) async fn reserve_multimodal_inflight(
    inflight: Option<&MultimodalInflight>,
    bytes: usize,
) -> Result<Option<InflightPermit>, Response> {
    let Some(inflight) = inflight else {
        return Ok(Some(InflightPermit::counting(bytes, None)));
    };
    match inflight.reserve(bytes).await {
        Ok(permit) => Ok(Some(permit)),
        Err(InflightRefusal::TooLarge) => {
            Metrics::record_admission_rejected("multimodal_too_large");
            Err(error::create_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "multimodal_payload_too_large",
                format!(
                    "the request carries {bytes} bytes of preprocessed media, more than the {} bytes this gateway holds in flight",
                    inflight.budget_bytes()
                ),
            ))
        }
        Err(InflightRefusal::Busy) => {
            Metrics::record_admission_rejected("multimodal_inflight");
            let mut response = error::too_many_requests(
                "multimodal_inflight_budget",
                "the gateway is already holding its budget of preprocessed media in flight; retry shortly",
            );
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(SHED_RETRY_AFTER_SECS));
            Err(response)
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/inflight/tests.rs"]
mod tests;
