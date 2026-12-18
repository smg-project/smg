//! Typed workflow data structures: each workflow has its own strongly-typed data, so steps are
//! typed to their workflow at compile time and state can persist.
//!
//! Steps shared by the local and external worker workflows read worker data through the
//! `WorkerRegistrationData` trait.

use std::{collections::HashMap, sync::Arc};

use openai_protocol::worker::WorkerUpdateRequest as ProtocolWorkerUpdateRequest;
pub use openai_protocol::worker::{WorkerSpec, WorkerUpdateRequest as ProtocolUpdateRequest};
use serde::{Deserialize, Serialize};
pub use smg_worker::jobs::WorkerRegistrationMode;
use smg_worker::{
    identity::basic::Worker, jobs::WorkerJobAsker, registry::WorkerId, workflow as worker_workflow,
};
use wfaas::{WorkflowData, WorkflowError, WorkflowResult};

use super::{
    mcp_registration::McpServerConfigRequest, tokenizer_registration::TokenizerConfigRequest,
    wasm_module_registration::WasmModuleConfigRequest,
    wasm_module_removal::WasmModuleRemovalRequest,
};
use crate::app_context::AppContext;

/// The application context a workflow's data was given, or the workflow's
/// error for a run that was started without one.
pub(crate) fn require_app_context(
    app_context: Option<&Arc<AppContext>>,
) -> WorkflowResult<&Arc<AppContext>> {
    app_context.ok_or_else(|| WorkflowError::ContextValueNotFound("app_context".to_string()))
}

/// Trait for workflow data that supports worker registration operations.
///
/// Implemented by `WorkerWorkflowData`, allowing shared steps
/// (register, activate, update policies) to work generically.
pub trait WorkerRegistrationData: WorkflowData {
    /// Get the application context (transient, not serialized).
    fn get_app_context(&self) -> Option<&Arc<AppContext>>;

    /// Get the actual worker objects (transient, not serialized).
    fn get_actual_workers(&self) -> Option<&Vec<Arc<dyn Worker>>>;

    /// Get the labels for policy registration.
    fn get_labels(&self) -> Option<&HashMap<String, String>>;

    /// The Symphony table whose failure classes exist at zero once the
    /// workers are registered, when the workflow resolved one.
    fn symphony_table(&self) -> Option<&'static str> {
        None
    }

    /// The semantics of the final registry write; defaults to upsert.
    fn registration_mode(&self) -> WorkerRegistrationMode {
        WorkerRegistrationMode::Upsert
    }

    /// Expected `InferencePool` `BackendTlsPolicyConfig` BLAKE3 digest for a
    /// discovery-queued `https://` pool registration, if any.
    fn expected_pool_tls_digest(&self) -> Option<[u8; 32]> {
        None
    }
}

/// What the gateway's own steps keep on a registration between them.
#[derive(Debug, Clone, Default)]
pub struct RegistrationNotes {
    /// The table whose failure classes the registration step publishes at zero once the worker
    /// is in the registry; the create step resolves it from the model card and names (none for
    /// an HTTP worker whose engine formats its own responses).
    pub symphony_table: Option<&'static str>,
}

/// Unified data for worker registration workflows (both local and external),
/// with the gateway as their host.
///
/// A `ClassifyWorkerTypeStep` runs first to populate `worker_kind`, then
/// branch-specific steps check `worker_kind` and return `StepResult::Skip`
/// when they don't apply.
pub type WorkerWorkflowData = worker_workflow::WorkerRegistrationWorkflowData<AppContext>;

impl WorkerRegistrationData for WorkerWorkflowData {
    fn get_app_context(&self) -> Option<&Arc<AppContext>> {
        self.host.as_ref()
    }

    fn get_actual_workers(&self) -> Option<&Vec<Arc<dyn Worker>>> {
        self.actual_workers.as_ref()
    }

    fn get_labels(&self) -> Option<&HashMap<String, String>> {
        Some(&self.final_labels)
    }

    fn symphony_table(&self) -> Option<&'static str> {
        self.host_notes.symphony_table
    }

    fn registration_mode(&self) -> WorkerRegistrationMode {
        self.registration_mode.clone()
    }

    fn expected_pool_tls_digest(&self) -> Option<[u8; 32]> {
        self.expected_pool_tls_digest
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerWorkflowData {
    pub config: TokenizerConfigRequest,
    pub vocab_size: Option<usize>,
    /// Application context (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for TokenizerWorkflowData {
    fn workflow_type() -> &'static str {
        "tokenizer_registration"
    }
}

/// Data for worker removal workflow: the worker crate's, with this gateway's
/// context as the host its steps read.
pub type WorkerRemovalWorkflowData = worker_workflow::WorkerRemovalWorkflowData<AppContext>;

/// Data for worker update workflow
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerUpdateWorkflowData {
    pub config: ProtocolWorkerUpdateRequest,
    /// Who asked for the update or label refresh. A host's own step reads it.
    pub asker: WorkerJobAsker,
    /// URL of worker(s) to update
    pub worker_url: String,
    /// Application context (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
    /// Workers to update (transient, not serialized)
    #[serde(skip, default)]
    pub workers_to_update: Option<Vec<Arc<dyn Worker>>>,
    /// Updated worker objects (transient, not serialized)
    #[serde(skip, default)]
    pub updated_workers: Option<Vec<Arc<dyn Worker>>>,
    /// Set by a label refresh (the worker's engine came back into service or finished loading):
    /// labels are re-read from the engine and replace the discovered set, not merged from `config`.
    #[serde(default)]
    pub refresh_discovered_labels: bool,
    /// The labels the engine reports now, read by the re-discovery step for
    /// the update step (transient).
    #[serde(skip, default)]
    pub fresh_engine_labels: Option<HashMap<String, String>>,
    /// The pending endpoint whose connected ranks now stand in `updated_workers`.
    #[serde(skip, default)]
    pub expanded_zmq_source: Option<Arc<dyn Worker>>,
    /// Registry id and revision of each worker as the find step found it, in `workers_to_update`
    /// order, captured once so the write-back targets that registration whatever happens
    /// meanwhile (transient).
    #[serde(skip, default)]
    pub snapshot: Option<Vec<(WorkerId, u64)>>,
}

impl WorkflowData for WorkerUpdateWorkflowData {
    fn workflow_type() -> &'static str {
        "worker_update"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpWorkflowData {
    pub config: McpServerConfigRequest,
    pub validated: bool,
    #[serde(default)]
    pub connected: bool,
    /// Application context (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for McpWorkflowData {
    fn workflow_type() -> &'static str {
        "mcp_registration"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmRegistrationWorkflowData {
    pub config: WasmModuleConfigRequest,
    #[serde(skip, default)]
    pub wasm_bytes: Option<Arc<Vec<u8>>>,
    /// SHA256 hash of the module file (32 bytes)
    pub sha256_hash: Option<[u8; 32]>,
    /// File size in bytes
    pub file_size_bytes: Option<u64>,
    /// UUID assigned to the registered module
    pub module_uuid: Option<uuid::Uuid>,
    /// Application context (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for WasmRegistrationWorkflowData {
    fn workflow_type() -> &'static str {
        "wasm_module_registration"
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmRemovalWorkflowData {
    pub config: WasmModuleRemovalRequest,
    pub module_id: Option<String>,
    /// Application context (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for WasmRemovalWorkflowData {
    fn workflow_type() -> &'static str {
        "wasm_module_removal"
    }
}
