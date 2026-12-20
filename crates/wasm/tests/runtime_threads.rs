//! The target holds this test alone, so no other test starts or ends a thread beside its count.

#![cfg(target_os = "linux")]

use std::{fs, sync::Arc};

use smg_wasm::{
    module::{MiddlewareAttachPoint, WasmModuleAttachPoint},
    spec::smg::gateway::middleware_types::Response,
    WasmComponentInput, WasmRuntime, WasmRuntimeConfig,
};

fn threads() -> Option<usize> {
    fs::read_dir("/proc/self/task").ok().map(Iterator::count)
}

#[test]
fn a_worker_of_the_pool_adds_two_threads() {
    let before = threads().unwrap();
    let runtime = WasmRuntime::new(WasmRuntimeConfig {
        thread_pool_size: 1,
        ..WasmRuntimeConfig::default()
    });

    let driver = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let answer = driver.block_on(runtime.execute_component_async(
        [0; 32],
        Arc::new(b"no component".to_vec()),
        WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
        WasmComponentInput::MiddlewareResponse(Response {
            status: 200,
            headers: Vec::new(),
            body: Vec::new(),
        }),
    ));
    assert!(answer.is_err(), "bytes that are no component must not run");

    let added = threads().unwrap().saturating_sub(before);
    assert_eq!(
        added, 2,
        "a pool of one worker adds {added} threads: the worker and the one its epoch ticker \
         runs on"
    );
}
