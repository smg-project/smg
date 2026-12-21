use std::{fmt::Display, sync::Arc};

use axum::{http::StatusCode, response::Response};
use smg_worker::identity::{basic::Worker, endpoint::Endpoint};
use tracing::warn;

use crate::{
    observability::metrics::metrics_labels,
    routers::{common::snapshot::WorkerRegistry, error},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdSide {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SidePhase {
    /// The call failed below HTTP or the worker answered a status before the side's first byte.
    Start,
    Silent,
    Stream,
}

impl PdSide {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Prefill => metrics_labels::WORKER_PREFILL,
            Self::Decode => metrics_labels::WORKER_DECODE,
        }
    }

    pub(crate) fn partner(self) -> Self {
        match self {
            Self::Prefill => Self::Decode,
            Self::Decode => Self::Prefill,
        }
    }

    pub(crate) fn code(self, phase: SidePhase) -> &'static str {
        match (self, phase) {
            (Self::Prefill, SidePhase::Start) => "prefill_worker_failed_to_start",
            (Self::Decode, SidePhase::Start) => "decode_worker_failed_to_start",
            (Self::Prefill, SidePhase::Silent) => "prefill_worker_silent",
            (Self::Decode, SidePhase::Silent) => "decode_worker_silent",
            (Self::Prefill, SidePhase::Stream) => "prefill_stream_error",
            (Self::Decode, SidePhase::Stream) => "decode_stream_error",
        }
    }

    pub(crate) fn description(self, phase: SidePhase) -> &'static str {
        match (self, phase) {
            (Self::Prefill, SidePhase::Start) => "Prefill worker failed to start",
            (Self::Decode, SidePhase::Start) => "Decode worker failed to start",
            (Self::Prefill, SidePhase::Silent) => "Prefill worker silent",
            (Self::Decode, SidePhase::Silent) => "Decode worker silent",
            (Self::Prefill, SidePhase::Stream) => "Prefill stream error",
            (Self::Decode, SidePhase::Stream) => "Decode stream error",
        }
    }

    /// Keep the worker's status for retries and client backoff. Use Bad Gateway for a call
    /// that failed below HTTP. `detail` carries the worker's message or the transport error.
    pub(crate) fn answer(
        self,
        phase: SidePhase,
        status: StatusCode,
        detail: impl Display,
    ) -> Response {
        error::create_error(
            status,
            self.code(phase),
            format!("{}: {detail}", self.description(phase)),
        )
    }
}

pub(crate) fn is_current_worker(registry: &WorkerRegistry, worker: &Arc<dyn Worker>) -> bool {
    registry
        .get_by_url(worker.url())
        .is_some_and(|current| Arc::ptr_eq(&current, worker))
}

pub(crate) fn deregistered_decode_response(decode: &dyn Worker) -> Response {
    warn!(
        worker = Endpoint::redacted_str(decode.url()),
        "Selected decode worker is no longer the live registered instance; \
         aborting sequential decode dispatch"
    );
    PdSide::Decode.answer(
        SidePhase::Start,
        StatusCode::SERVICE_UNAVAILABLE,
        "selected decode worker is no longer registered",
    )
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_failure/tests.rs"]
mod tests;
