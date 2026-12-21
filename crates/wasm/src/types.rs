use wasmtime::{component::ResourceTable, StoreLimits};
use wasmtime_wasi::{WasiCtx, WasiCtxView, WasiView};

use crate::spec::smg::gateway::middleware_types;

/// What a WASM component runs on: a middleware request or response.
#[derive(Debug, Clone)]
pub enum WasmComponentInput {
    MiddlewareRequest(middleware_types::Request),
    MiddlewareResponse(middleware_types::Response),
}

/// What a WASM component returns: a middleware action.
#[derive(Debug, Clone)]
pub enum WasmComponentOutput {
    MiddlewareAction(middleware_types::Action),
}

pub struct WasiState {
    pub ctx: WasiCtx,
    pub table: ResourceTable,
    pub limits: StoreLimits,
}

impl WasiView for WasiState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.ctx,
            table: &mut self.table,
        }
    }
}
