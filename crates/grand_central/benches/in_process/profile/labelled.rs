//! `--labels N`: the cell's binding holds its workers to a label
//! (`labels`), which the first worker of each `N` of the list
//! carries. Each request of the cell is then held to those workers. Under
//! the rotation one pick among them answers a plain request of the placing
//! call, as one pick answers it under no label. Under any other picker,
//! and by the host's own entry, the request is decided whole, where the
//! same cell under no label may be answered by one pick. Under
//! `--labels 1` every worker carries the label: the count
//! beside the plain cell's is then what the hold costs over the same
//! workers. On a pair's cell the first worker of each `N` of each of its
//! two lists carries the label, and each side is held to those
//! ([`typed`]). An encode request's cell does the same over its three
//! lists. Under `--labels-at K` the document's binding at `K` lists the
//! label in the place of the cell's own: the cell's requests are held to
//! no label, and the count beside the same run under no label is what a
//! labelled document costs a request of another binding.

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

/// The label such a run's binding lists, as a worker's registration
/// carries it: its key and its value.
pub(super) const LABEL: (&str, &str) = ("bench", "held");

/// The list's worker at `at` with `label` in its registration: ready,
/// and else as the bench makes every worker of a single request's list.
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

/// A pair's worker of `worker_type` at `url` with the label in its
/// registration: ready, and else as the bench makes every worker of a
/// pair's list.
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

/// Writes the label into `document`: its view lists it, and its binding
/// at `at` holds its workers to it, the cell's own or another.
pub(super) fn held(document: &mut PolicySpec, at: usize) {
    let label = format!("{}={}", LABEL.0, LABEL.1);
    document.view.labels.push(label.clone());
    document.bindings[at].labels.push(label);
}

/// The host holds a binding's labels and hands a later decode its pair's
/// first decision, as a pair's canary requires.
pub(super) fn catalog() -> StageRegistry {
    StageRegistry::builtin()
        .holding_labels()
        .following_first_decisions()
}
