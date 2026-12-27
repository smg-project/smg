use std::{sync::Arc, time::Duration};

use smg_wasm::{
    module::{MiddlewareAttachPoint, WasmModuleAttachPoint},
    spec::smg::gateway::middleware_types::Response,
    WasmComponentInput, WasmRuntime, WasmRuntimeConfig,
};

#[test]
fn a_call_is_answered_with_an_error_where_no_worker_is_left() {
    // No memory pool of this size can be mapped, so the one worker of the pool cannot build
    // its engine and leaves at its start.
    let runtime = WasmRuntime::new(WasmRuntimeConfig {
        max_memory_pages: u32::MAX,
        thread_pool_size: 1,
        ..WasmRuntimeConfig::default()
    });

    let driver = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();

    for call in ["first", "second"] {
        let answer = driver.block_on(async {
            tokio::time::timeout(
                Duration::from_secs(30),
                runtime.execute_component_async(
                    [0; 32],
                    Arc::new(b"no component".to_vec()),
                    WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
                    WasmComponentInput::MiddlewareResponse(Response {
                        status: 200,
                        headers: Vec::new(),
                        body: Vec::new(),
                    }),
                ),
            )
            .await
        });

        assert!(
            answer.is_ok(),
            "the {call} call still waits: no worker is left to take it"
        );
        let error = answer
            .ok()
            .and_then(Result::err)
            .map(|error| error.to_string());
        assert!(
            error
                .as_deref()
                .is_some_and(|text| text.contains("thread pool")),
            "the {call} call must read the error of the pool, not of a worker that ran it: {error:?}"
        );
    }
}
