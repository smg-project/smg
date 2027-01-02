pub(crate) mod scoring;

mod preparation;
mod request_building;
mod response_processing;

pub(crate) use preparation::DecisionsPreparationStage;
pub(crate) use request_building::DecisionsRequestBuildingStage;
pub(crate) use response_processing::DecisionsResponseProcessingStage;
use smg_worker::identity::basic::{ConnectionMode, Worker, WorkerType};

use crate::routers::grpc::common::runtime_caps::GrpcRuntimeCaps;

pub(crate) fn supports_worker(worker: &dyn Worker) -> bool {
    *worker.connection_mode() == ConnectionMode::Grpc
        && GrpcRuntimeCaps::of(worker.metadata().spec.runtime_type).supports_decisions()
        && worker.worker_type() == &WorkerType::Regular
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/decisions/tests.rs"]
mod tests;
