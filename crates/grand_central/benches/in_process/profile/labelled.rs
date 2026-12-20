use std::sync::Arc;

use smg_grand_central::{document::PolicySpec, stages::StageRegistry};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    model_card::ModelCard,
    test_support::no_health_check,
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use super::{address, MODEL};

pub(super) const LABEL: (&str, &str) = ("bench", "held");

pub(super) fn worker(at: usize, label: (&str, &str)) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(address(at))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .label(label.0, label.1)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

pub(super) fn typed(url: String, worker_type: WorkerType) -> Arc<dyn Worker> {
    let spec = WorkerSpec {
        worker_type,
        ..WorkerSpec::new(url)
    };
    let worker = <BasicWorkerBuilder>::from_spec(spec)
        .label(LABEL.0, LABEL.1)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

pub(super) fn held(document: &mut PolicySpec, at: usize) {
    let label = format!("{}={}", LABEL.0, LABEL.1);
    document.view.labels.push(label.clone());
    document.bindings[at].labels.push(label);
}

pub(super) fn catalog() -> StageRegistry {
    StageRegistry::builtin()
        .holding_labels()
        .following_first_decisions()
}
