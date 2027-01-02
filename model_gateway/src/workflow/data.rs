use std::{collections::HashMap, sync::Arc};

use openai_protocol::worker::WorkerUpdateRequest as ProtocolWorkerUpdateRequest;
pub use openai_protocol::worker::{WorkerSpec, WorkerUpdateRequest as ProtocolUpdateRequest};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
pub use smg_worker::jobs::WorkerRegistrationMode;
use smg_worker::{
    identity::basic::Worker, jobs::WorkerJobAsker, registry::WorkerId, workflow as worker_workflow,
};
use tokio::time::Instant;
use wfaas::{WorkflowData, WorkflowError, WorkflowResult};

use super::{
    mcp_registration::McpServerConfigRequest, tokenizer_registration::TokenizerConfigRequest,
    wasm_module_registration::WasmModuleConfigRequest,
    wasm_module_removal::WasmModuleRemovalRequest,
};
use crate::app_context::AppContext;

pub(crate) fn require_app_context(
    app_context: Option<&Arc<AppContext>>,
) -> WorkflowResult<&Arc<AppContext>> {
    app_context.ok_or_else(|| WorkflowError::ContextValueNotFound("app_context".to_string()))
}

/// Workflow data that supports worker registration, so the shared steps (register, activate, update
/// policies) work generically.
pub trait WorkerRegistrationData: WorkflowData {
    /// The application context (transient, not serialized).
    fn get_app_context(&self) -> Option<&Arc<AppContext>>;

    /// The worker objects (transient, not serialized).
    fn get_actual_workers(&self) -> Option<&Vec<Arc<dyn Worker>>>;

    fn get_labels(&self) -> Option<&HashMap<String, String>>;

    /// The Symphony table whose failure classes exist at zero once the workers are registered, when
    /// the workflow resolved one.
    fn symphony_table(&self) -> Option<&'static str> {
        None
    }

    /// Absolute job deadline for waiting on URL cleanup and starting the registry write.
    fn registration_deadline(&self) -> Option<Instant> {
        None
    }

    /// The semantics of the final registry write; defaults to upsert.
    fn registration_mode(&self) -> WorkerRegistrationMode {
        WorkerRegistrationMode::Upsert
    }

    fn asker(&self) -> WorkerJobAsker {
        WorkerJobAsker::Api
    }

    /// Expected `InferencePool` `BackendTlsPolicyConfig` BLAKE3 digest for a discovery-queued
    /// `https://` pool registration, if any.
    fn expected_pool_tls_digest(&self) -> Option<[u8; 32]> {
        None
    }

    /// Ids that a `POST` (`CreateOnly`, `Api`) run of [`crate::workflow::RegisterWorkersStep`]
    /// acquired, pushed as each lands (other modes/askers push none); clones share the list.
    fn registered_ids(&self) -> Option<&Arc<Mutex<Vec<WorkerId>>>> {
        None
    }

    fn registration_admission(&self) -> Option<u64> {
        None
    }
}

/// What the gateway's own steps keep on a registration between them.
#[derive(Debug, Clone, Default)]
pub struct RegistrationNotes {
    pub symphony_table: Option<&'static str>,
    pub(crate) registration_deadline: Option<Instant>,
    pub registered_ids: Arc<Mutex<Vec<WorkerId>>>,
    pub registration_admission: Option<u64>,
}

/// `ClassifyWorkerTypeStep` runs first and sets `worker_kind`; branch-specific steps return
/// `StepResult::Skip` when `worker_kind` is not theirs.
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

    fn registration_deadline(&self) -> Option<Instant> {
        self.host_notes.registration_deadline
    }

    fn registration_mode(&self) -> WorkerRegistrationMode {
        self.registration_mode.clone()
    }

    fn asker(&self) -> WorkerJobAsker {
        self.asker.clone()
    }

    fn expected_pool_tls_digest(&self) -> Option<[u8; 32]> {
        self.expected_pool_tls_digest
    }

    fn registered_ids(&self) -> Option<&Arc<Mutex<Vec<WorkerId>>>> {
        Some(&self.host_notes.registered_ids)
    }

    fn registration_admission(&self) -> Option<u64> {
        self.host_notes.registration_admission
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerWorkflowData {
    pub config: TokenizerConfigRequest,
    pub vocab_size: Option<usize>,
    /// Transient: re-initialize after deserialization.
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for TokenizerWorkflowData {
    fn workflow_type() -> &'static str {
        "tokenizer_registration"
    }
}

/// The worker crate's removal data, with this gateway's context as the host its steps read.
pub type WorkerRemovalWorkflowData = worker_workflow::WorkerRemovalWorkflowData<AppContext>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerUpdateWorkflowData {
    pub config: ProtocolWorkerUpdateRequest,
    pub asker: WorkerJobAsker,
    pub worker_url: String,
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
    #[serde(skip, default)]
    pub workers_to_update: Option<Vec<Arc<dyn Worker>>>,
    #[serde(skip, default)]
    pub updated_workers: Option<Vec<Arc<dyn Worker>>>,
    /// Set by a label refresh (the engine came back into service or finished loading): labels
    /// are re-read from the engine and replace the discovered set, not merged from `config`.
    #[serde(default)]
    pub refresh_discovered_labels: bool,
    #[serde(skip, default)]
    pub fresh_engine_labels: Option<HashMap<String, String>>,
    #[serde(skip, default)]
    pub expanded_zmq_source: Option<Arc<dyn Worker>>,
    /// Registry id and revision of each worker as the find step found it, in `workers_to_update`
    /// order, so the write-back targets that registration whatever happens meanwhile (transient).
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
    pub sha256_hash: Option<[u8; 32]>,
    pub file_size_bytes: Option<u64>,
    pub module_uuid: Option<uuid::Uuid>,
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
    #[serde(skip, default)]
    pub app_context: Option<Arc<AppContext>>,
}

impl WorkflowData for WasmRemovalWorkflowData {
    fn workflow_type() -> &'static str {
        "wasm_module_removal"
    }
}
