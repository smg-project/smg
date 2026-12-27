//! The worker side of the workflows a host runs over its workers: the steps, the data they pass
//! along and what they ask of their host.

mod create_worker;
mod data;
mod detect_connection;
mod detect_runtime;
mod discover_dp;
mod discover_metadata;
mod drain_workers;
mod find_workers_to_remove;
mod host;
mod metadata;
mod model_list;
mod reach;
mod registration;
mod removal;
mod remove_from_worker_registry;
mod retry;
mod runtimes;
mod select;

pub use create_worker::{
    build_model_card, build_model_card_quiet, card_for_worker_labels, kv_transfer_value,
    labels_for_rank, model_card_for_labels, report_for_rank, resolve_model_id,
    resolve_zmq_health_config, unnamed_grammar_start_warning, validate_bootstrap_port_label,
    validate_constrained_decoding_label, CreateLocalWorkerStep, CREATE_LOCAL_WORKER_STEP,
    DP_WIDTH_LABELS, MAX_SYNTHETIC_CLASS_LABELS,
};
pub use data::{
    DpInfo, WorkerKind, WorkerList, WorkerRegistrationWorkflowData, WorkerRemovalWorkflowData,
};
pub use detect_connection::DetectConnectionModeStep;
pub use detect_runtime::DetectRuntimeStep;
pub use discover_dp::{dp_info_from_labels, DiscoverDpInfoStep};
pub use discover_metadata::DiscoverMetadataStep;
pub use drain_workers::{pin, DrainWorkersStep, Pin, SettleDrainedWorkersStep};
pub use find_workers_to_remove::{FindWorkersToRemoveStep, WorkerRemovalRequest};
pub use host::{require_host, WorkflowHost};
pub use metadata::{discover_engine_labels, discover_engine_labels_guarded};
pub use reach::{
    connect_grpc_for_probe, grpc_health_answer, grpc_reachable_url, http_base_url, http_health_url,
    http_reachable_with, try_grpc_reachable, try_grpc_reachable_with, try_http_reachable,
};
pub use registration::{
    startup_attempts, worker_registration_workflow, RegistrationGates, DETECT_CONNECTION_MODE_STEP,
    DETECT_RUNTIME_STEP, DISCOVER_DP_STEP, DISCOVER_METADATA_STEP, WORKER_REGISTRATION_WORKFLOW,
};
pub use removal::{
    worker_removal_workflow, RemovalOrder, DRAIN_WORKERS_STEP, FIND_WORKERS_TO_REMOVE_STEP,
    REMOVE_FROM_WORKER_REGISTRY_STEP, SETTLE_DRAINED_WORKERS_STEP, SETTLE_STEP_TIMEOUT,
    WORKER_REMOVAL_WORKFLOW,
};
pub use remove_from_worker_registry::RemoveFromWorkerRegistryStep;
pub use retry::single_attempt;
pub use select::find_workers_by_url;
