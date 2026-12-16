use std::{
    path::{Component as PathComponent, Path},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use sha2::{Digest, Sha256};
use tracing::{debug, info, warn};
use uuid::Uuid;
use wasmtime::{component::Component, Config, Engine};
use wfaas::{
    BackoffStrategy, FailureAction, RetryPolicy, StepDefinition, StepExecutor, StepId, StepResult,
    WorkflowContext, WorkflowDefinition, WorkflowError, WorkflowResult,
};

use super::data::{require_app_context, WasmRegistrationWorkflowData};
use crate::{
    app_context::AppContext,
    wasm::{
        module::{WasmModule, WasmModuleDescriptor, WasmModuleMeta},
        module_manager::WasmModuleManager,
    },
};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WasmModuleConfigRequest {
    pub descriptor: WasmModuleDescriptor,
    /// The submitter assigns this UUID so the response, job key and registered module agree.
    pub module_uuid: Uuid,
    /// The uuid as the job key (`Job::worker_url` lends it).
    pub(crate) uuid_string: String,
}

impl WasmModuleConfigRequest {
    pub fn new(descriptor: WasmModuleDescriptor, module_uuid: Uuid) -> Self {
        Self {
            descriptor,
            module_uuid,
            uuid_string: module_uuid.to_string(),
        }
    }
}

/// Block sensitive system paths to prevent information disclosure.
const BLOCKED_PATH_PREFIXES: &[&str] = &[
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/boot/",
    "/root/",
    "/var/log/",
    "/var/run/",
];

fn find_blocked_prefix(path: &str) -> Option<&'static str> {
    BLOCKED_PATH_PREFIXES
        .iter()
        .find(|&&prefix| path.starts_with(prefix))
        .copied()
}

fn has_wasm_extension(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wasm"))
}

pub(super) fn module_manager<'a>(
    app_context: &'a AppContext,
    step: &str,
) -> WorkflowResult<&'a Arc<WasmModuleManager>> {
    app_context
        .wasm_manager
        .as_ref()
        .ok_or_else(|| WorkflowError::StepFailed {
            step_id: StepId::new(step),
            message: "WASM module manager not initialized".to_string(),
        })
}

/// A symlink can point to a blocked directory or a file with a different extension.
/// Apply the prefix and `.wasm` checks to both the supplied and resolved paths.
pub struct ValidateDescriptorStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for ValidateDescriptorStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let descriptor = &context.data.config.descriptor;

        debug!("Validating WASM module descriptor: {}", descriptor.name);

        if descriptor.name.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: "Module name cannot be empty".to_string(),
            });
        }

        if descriptor.file_path.is_empty() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: "Module file path cannot be empty".to_string(),
            });
        }

        let path = Path::new(&descriptor.file_path);

        if !path.is_absolute() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: format!(
                    "Module file path must be absolute, got: {}",
                    descriptor.file_path
                ),
            });
        }

        for component in path.components() {
            match component {
                PathComponent::ParentDir => {
                    warn!(
                        "Path traversal attempt detected in WASM module path: {}",
                        descriptor.file_path
                    );
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new("validate_descriptor"),
                        message: "Path traversal (..) not allowed in module file path".to_string(),
                    });
                }
                PathComponent::CurDir => {
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new("validate_descriptor"),
                        message: "Current directory (.) not allowed in module file path"
                            .to_string(),
                    });
                }
                _ => {}
            }
        }

        if !has_wasm_extension(path) {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: "Module file must have .wasm extension".to_string(),
            });
        }

        if let Some(prefix) = find_blocked_prefix(&descriptor.file_path) {
            warn!(
                "Attempt to access blocked directory in WASM module path: {}",
                descriptor.file_path
            );
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: format!("Access to {prefix} directory is not allowed"),
            });
        }

        let metadata = tokio::fs::metadata(&descriptor.file_path)
            .await
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: format!("Failed to access file {}: {}", descriptor.file_path, e),
            })?;

        if metadata.len() == 0 {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: "Module file size cannot be 0".to_string(),
            });
        }

        let canonical_path = tokio::fs::canonicalize(&descriptor.file_path)
            .await
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: format!(
                    "Failed to canonicalize path {}: {}",
                    descriptor.file_path, e
                ),
            })?;

        let canonical_str = canonical_path.to_string_lossy();
        if let Some(prefix) = find_blocked_prefix(&canonical_str) {
            warn!(
                "Symlink resolved to blocked directory: {} -> {}",
                descriptor.file_path, canonical_str
            );
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: format!("Path resolves to blocked directory {prefix} (via symlink)"),
            });
        }

        if !has_wasm_extension(&canonical_path) {
            warn!(
                "Symlink target is not a .wasm file: {} -> {}",
                descriptor.file_path, canonical_str
            );
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("validate_descriptor"),
                message: "Symlink target must be a .wasm file".to_string(),
            });
        }

        let module_name = descriptor.name.clone();

        context.data.file_size_bytes = Some(metadata.len());

        info!(
            "Descriptor validated successfully for module: {}",
            module_name
        );
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Hash in chunks for deduplication so memory use stays bounded even for large files.
pub struct CalculateHashStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for CalculateHashStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let file_path = &context.data.config.descriptor.file_path;

        debug!("Calculating SHA256 hash for: {}", file_path);

        let mut file =
            tokio::fs::File::open(file_path)
                .await
                .map_err(|e| WorkflowError::StepFailed {
                    step_id: StepId::new("calculate_hash"),
                    message: format!("Failed to open file {file_path}: {e}"),
                })?;

        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024]; // 1 MiB buffer

        loop {
            use tokio::io::AsyncReadExt;
            let bytes_read =
                file.read(&mut buffer)
                    .await
                    .map_err(|e| WorkflowError::StepFailed {
                        step_id: StepId::new("calculate_hash"),
                        message: format!("Failed to read file {file_path}: {e}"),
                    })?;

            if bytes_read == 0 {
                break;
            }

            hasher.update(&buffer[..bytes_read]);
        }

        let hash: [u8; 32] = hasher.finalize().into();

        let path_for_log = file_path.clone();

        context.data.sha256_hash = Some(hash);

        info!("SHA256 hash calculated for: {}", path_for_log);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

pub struct CheckDuplicateStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for CheckDuplicateStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.app_context.as_ref())?;
        let sha256_hash = context
            .data
            .sha256_hash
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("sha256_hash".to_string()))?;

        debug!(
            "Checking for duplicate SHA256 hash for module: {}",
            context.data.config.descriptor.name
        );

        let wasm_manager = module_manager(app_context, "check_duplicate")?;

        wasm_manager
            .check_duplicate_sha256_hash(sha256_hash)
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("check_duplicate"),
                message: format!("Duplicate SHA256 hash detected: {e}"),
            })?;

        info!(
            "No duplicate found for module: {}",
            context.data.config.descriptor.name
        );
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Keep bytes in memory for faster execution. Cloning the `Arc` avoids copying the module.
pub struct LoadWasmBytesStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for LoadWasmBytesStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let file_path = &context.data.config.descriptor.file_path;

        debug!("Loading WASM bytes from: {}", file_path);

        let path_for_log = file_path.clone();

        let wasm_bytes =
            tokio::fs::read(file_path)
                .await
                .map_err(|e| WorkflowError::StepFailed {
                    step_id: StepId::new("load_wasm_bytes"),
                    message: format!("Failed to read WASM file {file_path}: {e}"),
                })?;

        context.data.wasm_bytes = Some(Arc::new(wasm_bytes));

        info!("WASM bytes loaded from: {}", path_for_log);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }
}

/// Catch component format errors during registration, before execution.
pub struct ValidateWasmComponentStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for ValidateWasmComponentStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let wasm_bytes = context
            .data
            .wasm_bytes
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("wasm_bytes".to_string()))?;

        debug!(
            "Validating WASM component format for module: {}",
            context.data.config.descriptor.name
        );

        let mut config = Config::new();
        config.wasm_component_model(true);

        let engine = Engine::new(&config).map_err(|e| WorkflowError::StepFailed {
            step_id: StepId::new("validate_wasm_component"),
            message: format!("Failed to create WASM engine: {e}"),
        })?;

        Component::new(&engine, wasm_bytes.as_ref())
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("validate_wasm_component"),
                message: format!(
                    "Invalid WASM component: {e}. \
                     Hint: The WASM file must be in component format. \
                     If you're using wit-bindgen, use 'wasm-tools component new' to wrap the WASM module into a component."
                ),
            })?;

        info!(
            "WASM component validated successfully for module: {}",
            context.data.config.descriptor.name
        );
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Registration makes the module available for execution.
pub struct RegisterModuleStep;

#[async_trait]
impl StepExecutor<WasmRegistrationWorkflowData> for RegisterModuleStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRegistrationWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.app_context.as_ref())?;
        let sha256_hash = context
            .data
            .sha256_hash
            .ok_or_else(|| WorkflowError::ContextValueNotFound("sha256_hash".to_string()))?;
        let file_size_bytes = context
            .data
            .file_size_bytes
            .ok_or_else(|| WorkflowError::ContextValueNotFound("file_size_bytes".to_string()))?;
        let wasm_bytes = context
            .data
            .wasm_bytes
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("wasm_bytes".to_string()))?
            .clone();

        let descriptor = &context.data.config.descriptor;

        debug!("Registering WASM module in manager: {}", descriptor.name);

        let wasm_manager = module_manager(app_context, "register_module")?;

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_else(|_| Duration::from_nanos(0))
            .as_nanos() as u64;

        let module_uuid = context.data.config.module_uuid;

        let module = WasmModule {
            module_uuid,
            module_meta: WasmModuleMeta {
                name: descriptor.name.clone(),
                file_path: descriptor.file_path.clone(),
                sha256_hash,
                size_bytes: file_size_bytes,
                created_at: now,
                last_accessed_at: now,
                access_count: 0,
                attach_points: descriptor.attach_points.clone(),
                wasm_bytes,
            },
        };

        let module_name = descriptor.name.clone();

        wasm_manager
            .register_module_internal(module)
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("register_module"),
                message: format!("Failed to register module: {e}"),
            })?;

        context.data.module_uuid = Some(module_uuid);

        info!(
            "WASM module registered successfully: {} (UUID: {})",
            module_name, module_uuid
        );

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Large files may take time to hash and load. Allow retries for transient I/O errors
/// such as network filesystem failures. Component validation gets extra time for compilation.
pub fn create_wasm_module_registration_workflow() -> WorkflowDefinition<WasmRegistrationWorkflowData>
{
    WorkflowDefinition::new("wasm_module_registration", "WASM Module Registration")
        .add_step(
            StepDefinition::new(
                "validate_descriptor",
                "Validate Descriptor",
                Arc::new(ValidateDescriptorStep),
            )
            .with_timeout(Duration::from_secs(5))
            .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new(
                "calculate_hash",
                "Calculate SHA256 Hash",
                Arc::new(CalculateHashStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(1)),
            })
            .with_timeout(Duration::from_secs(60))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["validate_descriptor"]),
        )
        .add_step(
            StepDefinition::new(
                "check_duplicate",
                "Check Duplicate Hash",
                Arc::new(CheckDuplicateStep),
            )
            .with_timeout(Duration::from_secs(5))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["calculate_hash"]),
        )
        .add_step(
            StepDefinition::new(
                "load_wasm_bytes",
                "Load WASM Bytes",
                Arc::new(LoadWasmBytesStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(1)),
            })
            .with_timeout(Duration::from_secs(60))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["check_duplicate"]),
        )
        .add_step(
            StepDefinition::new(
                "validate_wasm_component",
                "Validate WASM Component",
                Arc::new(ValidateWasmComponentStep),
            )
            .with_timeout(Duration::from_secs(30))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["load_wasm_bytes"]),
        )
        .add_step(
            StepDefinition::new(
                "register_module",
                "Register Module",
                Arc::new(RegisterModuleStep),
            )
            .with_timeout(Duration::from_secs(5))
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["validate_wasm_component"]),
        )
}

pub fn create_wasm_registration_workflow_data(
    config: WasmModuleConfigRequest,
    app_context: Arc<AppContext>,
) -> WasmRegistrationWorkflowData {
    WasmRegistrationWorkflowData {
        config,
        wasm_bytes: None,
        sha256_hash: None,
        file_size_bytes: None,
        module_uuid: None,
        app_context: Some(app_context),
    }
}
