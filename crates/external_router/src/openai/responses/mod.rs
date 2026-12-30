mod accumulator;
mod common;
pub(crate) mod history;
mod non_streaming;
pub(crate) mod route;
mod streaming;
mod usage;
pub(crate) mod utils;

pub(crate) use accumulator::StreamingResponseAccumulator;
pub(crate) use common::{extract_output_index, get_event_type};
pub use non_streaming::handle_non_streaming_response;
pub use streaming::handle_streaming_response;
pub(crate) use usage::state_usage;

use crate::metrics::{metrics_labels, Metrics};

fn record_error(model: &str, kind: &'static str, reason: &'static str) {
    Metrics::record_router_error(
        metrics_labels::ROUTER_OPENAI,
        metrics_labels::BACKEND_EXTERNAL,
        metrics_labels::CONNECTION_HTTP,
        model,
        metrics_labels::ENDPOINT_RESPONSES,
        kind,
        reason,
    );
}
