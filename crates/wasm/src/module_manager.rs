use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use uuid::Uuid;

use crate::{
    config::WasmRuntimeConfig,
    errors::{Result, WasmError, WasmManagerError, WasmModuleError},
    module::{WasmModule, WasmModuleAttachPoint},
    runtime::WasmRuntime,
    spec::smg::gateway::middleware_types::Action as MiddlewareAction,
    types::{WasmComponentInput, WasmComponentOutput},
};

/// The counters are atomics, so an execution bumps them under the table's read lock; the write lock
/// belongs to registration and removal alone.
struct ModuleEntry {
    module: WasmModule,
    last_accessed_at: AtomicU64,
    access_count: AtomicU64,
}

impl ModuleEntry {
    fn new(module: WasmModule) -> Self {
        let last_accessed_at = AtomicU64::new(module.module_meta.last_accessed_at);
        let access_count = AtomicU64::new(module.module_meta.access_count);
        Self {
            module,
            last_accessed_at,
            access_count,
        }
    }

    fn snapshot(&self) -> WasmModule {
        let mut module = self.module.clone();
        module.module_meta.last_accessed_at = self.last_accessed_at.load(Ordering::Relaxed);
        module.module_meta.access_count = self.access_count.load(Ordering::Relaxed);
        module
    }

    /// The stamp only moves forward: two executions may store in the other order than they sampled
    /// the clock, and the later stamp stays.
    fn touch(&self, now: u64) {
        self.last_accessed_at.fetch_max(now, Ordering::Relaxed);
        self.access_count.fetch_add(1, Ordering::Relaxed);
    }
}

fn now_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_nanos() as u64
}

fn lock_failed(poisoned: impl ToString) -> WasmError {
    WasmManagerError::LockFailed(poisoned.to_string()).into()
}

pub struct WasmModuleManager {
    modules: Arc<RwLock<HashMap<Uuid, ModuleEntry>>>,
    runtime: Arc<WasmRuntime>,
    total_executions: AtomicU64,
    successful_executions: AtomicU64,
    failed_executions: AtomicU64,
    total_execution_time_ms: AtomicU64,
    max_execution_time_ms: AtomicU64,
}

impl WasmModuleManager {
    pub fn new(config: WasmRuntimeConfig) -> Self {
        let runtime = Arc::new(WasmRuntime::new(config));
        Self {
            modules: Arc::new(RwLock::new(HashMap::new())),
            runtime,
            total_executions: AtomicU64::new(0),
            successful_executions: AtomicU64::new(0),
            failed_executions: AtomicU64::new(0),
            total_execution_time_ms: AtomicU64::new(0),
            max_execution_time_ms: AtomicU64::new(0),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(WasmRuntimeConfig::default())
    }

    /// Adds `module`, replacing any module with the same UUID.
    pub fn register_module_internal(&self, module: WasmModule) -> Result<()> {
        let mut modules = self.modules.write().map_err(lock_failed)?;
        modules.insert(module.module_uuid, ModuleEntry::new(module));
        Ok(())
    }

    /// Removes the module with `module_uuid`; errors with `ModuleNotFound` when there is none.
    pub fn remove_module_internal(&self, module_uuid: Uuid) -> Result<()> {
        let mut modules = self.modules.write().map_err(lock_failed)?;
        if !modules.contains_key(&module_uuid) {
            return Err(WasmManagerError::ModuleNotFound(module_uuid).into());
        }
        modules.remove(&module_uuid);
        Ok(())
    }

    pub fn check_duplicate_sha256_hash(&self, sha256_hash: &[u8; 32]) -> Result<()> {
        let modules = self.modules.read().map_err(lock_failed)?;
        if modules
            .values()
            .any(|entry| entry.module.module_meta.sha256_hash == *sha256_hash)
        {
            return Err(WasmModuleError::DuplicateSha256((*sha256_hash).into()).into());
        }
        Ok(())
    }

    pub fn get_module(&self, module_uuid: Uuid) -> Result<Option<WasmModule>> {
        let modules = self.modules.read().map_err(lock_failed)?;
        Ok(modules.get(&module_uuid).map(ModuleEntry::snapshot))
    }

    pub fn get_modules(&self) -> Result<Vec<WasmModule>> {
        let modules = self.modules.read().map_err(lock_failed)?;
        Ok(modules.values().map(ModuleEntry::snapshot).collect())
    }

    pub fn get_modules_by_attach_point(
        &self,
        attach_point: WasmModuleAttachPoint,
    ) -> Result<Vec<WasmModule>> {
        let modules = self.modules.read().map_err(lock_failed)?;
        Ok(modules
            .values()
            .filter(|entry| {
                entry
                    .module
                    .module_meta
                    .attach_points
                    .contains(&attach_point)
            })
            .map(ModuleEntry::snapshot)
            .collect())
    }

    /// Get the configured maximum body size for HTTP request/response processing.
    pub fn get_max_body_size(&self) -> usize {
        self.runtime.get_config().max_body_size
    }

    /// Runs the module with `module_uuid` at `attach_point` on `input` and counts the run in the
    /// manager's metrics; errors with `ModuleNotFound` when there is no such module.
    pub async fn execute_module_interface(
        &self,
        module_uuid: Uuid,
        attach_point: WasmModuleAttachPoint,
        input: WasmComponentInput,
    ) -> Result<WasmComponentOutput> {
        let start_time = Instant::now();

        let (sha256_hash, wasm_bytes) = {
            let modules = self.modules.read().map_err(lock_failed)?;
            let entry = modules
                .get(&module_uuid)
                .ok_or_else(|| WasmError::from(WasmManagerError::ModuleNotFound(module_uuid)))?;
            entry.touch(now_nanos());

            (
                entry.module.module_meta.sha256_hash,
                entry.module.module_meta.wasm_bytes.clone(),
            )
        };

        let result = self
            .runtime
            .execute_component_async(sha256_hash, wasm_bytes, attach_point, input)
            .await;

        self.record_execution(start_time.elapsed().as_millis() as u64, result.is_ok());

        result
    }

    fn record_execution(&self, elapsed_ms: u64, ok: bool) {
        self.total_executions.fetch_add(1, Ordering::Relaxed);
        self.total_execution_time_ms
            .fetch_add(elapsed_ms, Ordering::Relaxed);
        self.max_execution_time_ms
            .fetch_max(elapsed_ms, Ordering::Relaxed);
        if ok {
            self.successful_executions.fetch_add(1, Ordering::Relaxed);
        } else {
            self.failed_executions.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn get_metrics(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.total_executions.load(Ordering::Relaxed),
            self.successful_executions.load(Ordering::Relaxed),
            self.failed_executions.load(Ordering::Relaxed),
            self.total_execution_time_ms.load(Ordering::Relaxed),
            self.max_execution_time_ms.load(Ordering::Relaxed),
        )
    }

    /// Returns None if execution failed.
    pub async fn execute_module_for_attach_point(
        &self,
        module: &WasmModule,
        attach_point: WasmModuleAttachPoint,
        input: WasmComponentInput,
    ) -> Option<MiddlewareAction> {
        use tracing::error;

        let action_result = self
            .execute_module_interface(module.module_uuid, attach_point, input)
            .await;

        match action_result {
            Ok(output) => match output {
                WasmComponentOutput::MiddlewareAction(action) => Some(action),
            },
            Err(e) => {
                error!(
                    "Failed to execute WASM module {}: {}",
                    module.module_meta.name, e
                );
                None
            }
        }
    }
}

impl Default for WasmModuleManager {
    fn default() -> Self {
        Self::with_default_config()
    }
}

#[cfg(test)]
#[path = "../tests/unit/module_manager/tests.rs"]
mod tests;
