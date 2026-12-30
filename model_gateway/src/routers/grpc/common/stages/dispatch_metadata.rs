//! Dispatch metadata: per-attempt response metadata derived from the stamped
//! plan and the attempt's worker selection.

use tracing::Span;

use crate::{
    observability::selection_tag,
    routers::grpc::context::{DispatchMetadata, ExecutionPlan, WorkerSelection},
};

pub(crate) fn prepare_dispatch_metadata(
    plan: &ExecutionPlan,
    dispatch_model: &str,
    workers: Option<&WorkerSelection>,
    created: u64,
) -> DispatchMetadata {
    let weight_version = weight_version_of(workers);

    DispatchMetadata {
        request_id: plan.request_id().to_string(),
        model: dispatch_model.to_string(),
        created,
        weight_version: Some(weight_version),
        selection: selection_of(workers),
        span: Span::current(),
    }
}

/// `None` where no cache-aware decision chose the worker; for a pair it is the prefill's pick
/// class.
fn selection_of(workers: Option<&WorkerSelection>) -> Option<selection_tag::PickClass> {
    let worker = match workers? {
        WorkerSelection::Single { worker } => worker.worker(),
        WorkerSelection::Disaggregated { prefill, .. } => prefill,
    };
    selection_tag::class_for(worker.as_ref())
}

/// The weight version comes from the single worker or a pair's decode, and is `default` where there
/// is no worker or no `weight_version` label.
#[inline(always)]
pub(super) fn weight_version_of(workers: Option<&WorkerSelection>) -> String {
    workers
        .map(|w| match w {
            WorkerSelection::Single { worker } => worker.worker(),
            WorkerSelection::Disaggregated { decode, .. } => decode.worker(),
        })
        .and_then(|w| w.metadata().spec.labels.get("weight_version").cloned())
        .unwrap_or_else(|| "default".to_string())
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/dispatch_metadata/tests.rs"]
mod tests;
