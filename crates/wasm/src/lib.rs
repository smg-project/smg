//! WebAssembly component support for Shepherd Model Gateway: runs middleware at attach points such
//! as OnRequest and OnResponse.

pub mod config;
pub mod errors;
pub mod module;
pub mod module_manager;
pub mod runtime;
pub mod spec;
#[cfg(feature = "storage-hooks")]
pub mod storage_hook;
#[cfg(feature = "storage-hooks")]
mod storage_spec;
pub mod types;

pub use config::WasmRuntimeConfig;
pub use errors::{Result, WasmError, WasmManagerError, WasmModuleError, WasmRuntimeError};
pub use module::{
    MiddlewareAttachPoint, WasmMetrics, WasmModule, WasmModuleAddRequest, WasmModuleAddResponse,
    WasmModuleAddResult, WasmModuleAttachPoint, WasmModuleDescriptor, WasmModuleListResponse,
    WasmModuleMeta, WasmModuleType,
};
pub use module_manager::WasmModuleManager;
pub use runtime::WasmRuntime;
pub use spec::{apply_modify_action_to_headers, build_wasm_headers_from_axum_headers, smg, Smg};
#[cfg(feature = "storage-hooks")]
pub use storage_hook::WasmStorageHook;
pub use types::{WasiState, WasmComponentInput, WasmComponentOutput};
