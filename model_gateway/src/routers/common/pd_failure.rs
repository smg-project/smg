//! HTTP and gRPC share `error.code` and the message prefix for each failed side and phase.
//! These codes apply while the router can still send a whole response. Once the response
//! starts, its status is fixed. On worker failure both routers end the stream with a
//! typed `stream_error` event (see their `stream_failure` modules).

use std::fmt::Display;

use axum::{http::StatusCode, response::Response};

use crate::{observability::metrics::metrics_labels, routers::error};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PdSide {
    Prefill,
    Decode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SidePhase {
    /// The call failed below HTTP or the worker returned a status before the side's first byte.
    Start,
    /// The side produced nothing within its liveness bound.
    Silent,
    /// The side's stream ended with an error after it began.
    Stream,
}

impl PdSide {
    /// The side's `worker_type` label, as its metrics and log lines name it.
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

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/pd_failure/tests.rs"]
mod tests;
