use std::{num::NonZeroUsize, time::Instant};

use lru::LruCache;
use tokio::sync::oneshot::error::TryRecvError;

use super::*;
use crate::{
    config::WasmRuntimeConfig,
    spec::smg::gateway::middleware_types::{Action, Request, Response},
};

#[test]
fn test_get_cpu_info() {
    let (cpu_count, max_recommended) = WasmRuntime::get_cpu_info();
    assert!(cpu_count > 0);
    assert!(max_recommended > 0);
    assert!(max_recommended >= cpu_count);
}

#[test]
fn test_config_default_values() {
    let config = WasmRuntimeConfig::default();

    assert_eq!(config.max_memory_pages, 1024);
    assert_eq!(config.max_execution_time_ms, 1000);
    assert_eq!(config.max_stack_size, 1024 * 1024);
    assert!(config.thread_pool_size > 0);
    assert_eq!(config.module_cache_size, 10);
}

#[test]
fn test_config_clone() {
    let config = WasmRuntimeConfig::default();
    let cloned_config = config.clone();

    assert_eq!(config.max_memory_pages, cloned_config.max_memory_pages);
    assert_eq!(
        config.max_execution_time_ms,
        cloned_config.max_execution_time_ms
    );
    assert_eq!(config.max_stack_size, cloned_config.max_stack_size);
    assert_eq!(config.thread_pool_size, cloned_config.thread_pool_size);
    assert_eq!(config.module_cache_size, cloned_config.module_cache_size);
}
#[test]
fn test_wasm_instantiation_performance_threshold() {
    const WASM_WAT: &str = r#"
            (module
                (memory (export "memory") 1)
                (func (export "run") (param i32 i32) (result i32)
                    local.get 0
                    local.get 1
                    i32.add)
            )
        "#;

    let iterations = 1000;

    let engine_standard = Engine::default();
    let start_standard = Instant::now();
    for _ in 0..iterations {
        let module = wasmtime::Module::new(&engine_standard, WASM_WAT).unwrap();
        let mut store = Store::new(&engine_standard, ());
        let instance = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let run_func = instance
            .get_typed_func::<(i32, i32), i32>(&mut store, "run")
            .unwrap();
        let _ = run_func.call(&mut store, (10, 20)).unwrap();
    }
    let duration_standard = start_standard.elapsed();

    let mut pool_config = PoolingAllocationConfig::default();

    pool_config.total_core_instances(100);

    let mut config = Config::new();
    config.allocation_strategy(InstanceAllocationStrategy::Pooling(pool_config));

    let engine_pooled = Engine::new(&config).unwrap();

    let cache_capacity = NonZeroUsize::new(100).unwrap();
    let mut cache: LruCache<Vec<u8>, wasmtime::Module> = LruCache::new(cache_capacity);

    let key = WASM_WAT.as_bytes().to_vec();
    let module_compiled = wasmtime::Module::new(&engine_pooled, WASM_WAT).unwrap();
    cache.push(key.clone(), module_compiled);

    let start_pooled = Instant::now();
    for _ in 0..iterations {
        let module = cache.get(&key).unwrap().clone();
        let mut store = Store::new(&engine_pooled, ());
        let instance = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let run_func = instance
            .get_typed_func::<(i32, i32), i32>(&mut store, "run")
            .unwrap();
        let _ = run_func.call(&mut store, (10, 20)).unwrap();
    }
    let duration_pooled = start_pooled.elapsed();

    let standard_secs = duration_standard.as_secs_f64();
    let pooled_secs = duration_pooled.as_secs_f64();

    if pooled_secs > 0.0 {
        let speedup = standard_secs / pooled_secs;

        assert!(
            speedup > 5.0,
            "Optimization regression: Pooling+Caching was only {speedup:.2}x faster",
        );
    }
}

fn queued_task() -> (WasmTask, oneshot::Receiver<Result<WasmComponentOutput>>) {
    component_task([0; 32], Vec::new())
}

fn component_task(
    sha256_hash: [u8; 32],
    wasm_bytes: Vec<u8>,
) -> (WasmTask, oneshot::Receiver<Result<WasmComponentOutput>>) {
    let (response, answer) = oneshot::channel();
    let task = WasmTask::ExecuteComponent {
        sha256_hash,
        wasm_bytes: Arc::new(wasm_bytes),
        attach_point: WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
        input: WasmComponentInput::MiddlewareResponse(Response {
            status: 200,
            headers: Vec::new(),
            body: Vec::new(),
        }),
        response,
    };
    (task, answer)
}

#[test]
fn only_the_last_worker_to_leave_closes_the_pool_and_drops_its_queue() {
    let (sender, receiver) = async_channel::unbounded();
    let alive = Arc::new(AtomicUsize::new(2));
    let first = WorkerGuard {
        alive: Arc::clone(&alive),
        receiver: receiver.clone(),
    };
    let last = WorkerGuard {
        alive: Arc::clone(&alive),
        receiver: receiver.clone(),
    };
    let (task, mut answer) = queued_task();
    let (later_task, mut later_answer) = queued_task();
    assert!(sender.try_send(task).is_ok());
    assert!(sender.try_send(later_task).is_ok());

    drop(first);
    assert!(!sender.is_closed());
    assert_eq!(receiver.len(), 2);
    assert!(matches!(answer.try_recv(), Err(TryRecvError::Empty)));
    assert!(matches!(later_answer.try_recv(), Err(TryRecvError::Empty)));

    drop(last);
    assert!(sender.is_closed());
    assert_eq!(receiver.len(), 0);
    assert!(matches!(answer.try_recv(), Err(TryRecvError::Closed)));
    assert!(matches!(later_answer.try_recv(), Err(TryRecvError::Closed)));
}

const EMPTY_COMPONENT: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];

#[tokio::test]
async fn a_task_whose_caller_stopped_waiting_is_not_run() {
    // A worker caches the compiled component under the task's key, so a later task with that key
    // and no bytes gets past compiling only if an earlier task with that key ran.
    let keys = [[1; 32], [2; 32], [3; 32]];
    let (sender, receiver) = async_channel::unbounded();
    for key in keys {
        let (task, answer) = component_task(key, EMPTY_COMPONENT.to_vec());
        drop(answer);
        assert!(sender.try_send(task).is_ok());
    }
    let mut probes = Vec::new();
    for key in keys {
        let (task, answer) = component_task(key, Vec::new());
        assert!(sender.try_send(task).is_ok());
        probes.push(answer);
    }
    drop(sender);
    WasmThreadPool::worker_loop(0, receiver, WasmRuntimeConfig::default()).await;

    let mut ran_with_no_caller = 0;
    for probe in probes {
        let answer = probe.await.expect("a caller that waits is answered");
        if !matches!(
            answer,
            Err(WasmError::Runtime(WasmRuntimeError::CompileFailed(_)))
        ) {
            ran_with_no_caller += 1;
        }
    }
    assert_eq!(ran_with_no_caller, 0);
}

const MIDDLEWARE_EXPORTS_WAT: &str = r#"
            (component $types
                (type $header (record (field "name" string) (field "value" string)))
                (export $header_named "header" (type $header))
                (type $request (record
                    (field "method" string)
                    (field "path" string)
                    (field "query" string)
                    (field "headers" (list $header_named))
                    (field "body" (list u8))
                    (field "request-id" string)
                    (field "now-epoch-ms" u64)))
                (export "request" (type $request))
                (type $response (record
                    (field "status" u16)
                    (field "headers" (list $header_named))
                    (field "body" (list u8))))
                (export "response" (type $response))
                (type $modify_action (record
                    (field "status" (option u16))
                    (field "headers-set" (list $header_named))
                    (field "headers-add" (list $header_named))
                    (field "headers-remove" (list string))
                    (field "body-replace" (option (list u8)))))
                (export $modify_action_named "modify-action" (type $modify_action))
                (type $action (variant
                    (case "continue")
                    (case "reject" u16)
                    (case "modify" $modify_action_named)))
                (export "action" (type $action)))
            (instance $types_instance (instantiate $types))
            (export $shared "smg:gateway/middleware-types" (instance $types_instance))
            (alias export $shared "request" (type $request))
            (alias export $shared "response" (type $response))
            (alias export $shared "action" (type $action))

            (type $on_request_type (func (param "req" $request) (result $action)))
            (func $on_request (type $on_request_type)
                (canon lift (core func $instance "on-request")
                    (memory (core memory $instance "memory"))
                    (realloc (core func $instance "cabi_realloc"))))
            (instance $on_request_instance (export "on-request" (func $on_request)))
            (export "smg:gateway/middleware-on-request" (instance $on_request_instance))

            (type $on_response_type (func (param "resp" $response) (result $action)))
            (func $on_response (type $on_response_type)
                (canon lift (core func $instance "on-response")
                    (memory (core memory $instance "memory"))
                    (realloc (core func $instance "cabi_realloc"))))
            (instance $on_response_instance (export "on-response" (func $on_response)))
            (export "smg:gateway/middleware-on-response" (instance $on_response_instance)))
"#;

/// Both hooks return address 0 (`Action::Continue`), which stays zero because `cabi_realloc`
/// allocates past the first kibibyte.
fn middleware_component(
    start_body: &str,
    on_request_body: &str,
    on_response_body: &str,
) -> Vec<u8> {
    format!(
        r#"
        (component
            (core module $guest
                (memory (export "memory") 1)
                (global $next (mut i32) (i32.const 1024))
                (func $spin
                    (local $n i64)
                    (local.set $n (i64.const 5000000000))
                    (loop $again
                        (i32.store (i32.const 512) (i32.wrap_i64 (local.get $n)))
                        (br_if $again
                            (i64.gt_u
                                (local.tee $n (i64.sub (local.get $n) (i64.const 1)))
                                (i64.const 0)))))
                (func $start
                    {start_body})
                (start $start)
                (func (export "cabi_realloc")
                    (param i32 i32) (param $align i32) (param $size i32) (result i32)
                    (local $at i32)
                    (local.set $at
                        (i32.and
                            (i32.add (global.get $next) (i32.sub (local.get $align) (i32.const 1)))
                            (i32.sub (i32.const 0) (local.get $align))))
                    (global.set $next (i32.add (local.get $at) (local.get $size)))
                    (local.get $at))
                (func (export "on-request")
                    (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i64) (result i32)
                    {on_request_body})
                (func (export "on-response")
                    (param i32 i32 i32 i32 i32) (result i32)
                    {on_response_body}))
            (core instance $instance (instantiate $guest))
{MIDDLEWARE_EXPORTS_WAT}
        "#
    )
    .into_bytes()
}

fn wasi_sleep_middleware_component(
    start_body: &str,
    on_request_body: &str,
    on_response_body: &str,
) -> Vec<u8> {
    format!(
        r#"
        (component
            (import "wasi:io/poll@0.2.0" (instance $poll
                (export "pollable" (type $pollable (sub resource)))
                (export "[method]pollable.block" (func (param "self" (borrow $pollable))))
                (export "poll" (func (param "in" (list (borrow $pollable))) (result (list u32))))))
            (alias export $poll "pollable" (type $pollable))
            (import "wasi:clocks/monotonic-clock@0.2.0" (instance $clock
                (export "pollable" (type $clock_pollable (eq $pollable)))
                (export "subscribe-duration" (func (param "when" u64) (result (own $clock_pollable))))))
            (alias export $poll "[method]pollable.block" (func $pollable_block))
            (alias export $poll "poll" (func $poll_list))
            (alias export $clock "subscribe-duration" (func $subscribe_duration))

            (core module $mem_mod
                (memory (export "memory") 1)
                (global $next (mut i32) (i32.const 1024))
                (func (export "cabi_realloc")
                    (param i32 i32) (param $align i32) (param $size i32) (result i32)
                    (local $at i32)
                    (local.set $at
                        (i32.and
                            (i32.add (global.get $next) (i32.sub (local.get $align) (i32.const 1)))
                            (i32.sub (i32.const 0) (local.get $align))))
                    (global.set $next (i32.add (local.get $at) (local.get $size)))
                    (local.get $at)))
            (core instance $mem (instantiate $mem_mod))

            (core func $core_subscribe (canon lower (func $subscribe_duration)))
            (core func $core_block (canon lower (func $pollable_block)))
            (core func $core_poll
                (canon lower (func $poll_list)
                    (memory (core memory $mem "memory"))
                    (realloc (core func $mem "cabi_realloc"))))
            (core func $core_drop (canon resource.drop $pollable))
            (core instance $wasi
                (export "subscribe-duration" (func $core_subscribe))
                (export "block" (func $core_block))
                (export "poll" (func $core_poll))
                (export "drop" (func $core_drop)))

            (core module $guest
                (import "mem" "memory" (memory $mem 1))
                (import "mem" "cabi_realloc"
                    (func $cabi_realloc (param i32 i32 i32 i32) (result i32)))
                (import "wasi" "subscribe-duration" (func $subscribe (param i64) (result i32)))
                (import "wasi" "block" (func $block (param i32)))
                (import "wasi" "poll" (func $poll (param i32 i32 i32)))
                (import "wasi" "drop" (func $drop (param i32)))
                (export "memory" (memory $mem))
                (export "cabi_realloc" (func $cabi_realloc))
                (func $sleep_block (param $ns i64)
                    (local $p i32)
                    (local.set $p (call $subscribe (local.get $ns)))
                    (call $block (local.get $p))
                    (call $drop (local.get $p)))
                (func $sleep_poll (param $ns i64)
                    (local $p i32)
                    (local.set $p (call $subscribe (local.get $ns)))
                    (i32.store (i32.const 512) (local.get $p))
                    (call $poll (i32.const 512) (i32.const 1) (i32.const 520))
                    (call $drop (local.get $p)))
                (func $start
                    {start_body})
                (start $start)
                (func (export "on-request")
                    (param i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i32 i64) (result i32)
                    {on_request_body})
                (func (export "on-response")
                    (param i32 i32 i32 i32 i32) (result i32)
                    {on_response_body}))
            (core instance $instance (instantiate $guest
                (with "mem" (instance $mem))
                (with "wasi" (instance $wasi))))
{MIDDLEWARE_EXPORTS_WAT}
        "#
    )
    .into_bytes()
}

fn sample_request() -> WasmComponentInput {
    WasmComponentInput::MiddlewareRequest(Request {
        method: "GET".to_string(),
        path: "/v1/models".to_string(),
        query: String::new(),
        headers: Vec::new(),
        body: Vec::new(),
        request_id: "req-1".to_string(),
        now_epoch_ms: 0,
    })
}

fn sample_response() -> WasmComponentInput {
    WasmComponentInput::MiddlewareResponse(Response {
        status: 200,
        headers: Vec::new(),
        body: Vec::new(),
    })
}

fn single_worker_runtime(max_execution_time_ms: u64) -> WasmRuntime {
    WasmRuntime::new(WasmRuntimeConfig {
        max_execution_time_ms,
        thread_pool_size: 1,
        ..WasmRuntimeConfig::default()
    })
}

#[tokio::test]
async fn infinite_loop_in_on_request_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(middleware_component(
        "",
        "(call $spin) (i32.const 0)",
        "(i32.const 0)",
    ));

    let err = runtime
        .execute_component_async(
            [11; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect_err("a long-running loop must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn infinite_loop_in_on_response_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(middleware_component(
        "",
        "(i32.const 0)",
        "(call $spin) (i32.const 0)",
    ));

    let err = runtime
        .execute_component_async(
            [12; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
            sample_response(),
        )
        .await
        .expect_err("a long-running loop must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn infinite_loop_in_start_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(middleware_component(
        "(call $spin)",
        "(i32.const 0)",
        "(i32.const 0)",
    ));

    let err = runtime
        .execute_component_async(
            [13; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect_err("a long-running start must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn normal_middleware_execution_returns_action() {
    let runtime = single_worker_runtime(5_000);
    let wasm = Arc::new(middleware_component("", "(i32.const 0)", "(i32.const 0)"));

    let on_req = runtime
        .execute_component_async(
            [14; 32],
            Arc::clone(&wasm),
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect("normal on-request execution must succeed");
    assert!(matches!(
        on_req,
        WasmComponentOutput::MiddlewareAction(Action::Continue)
    ));

    let on_resp = runtime
        .execute_component_async(
            [14; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
            sample_response(),
        )
        .await
        .expect("normal on-response execution must succeed");
    assert!(matches!(
        on_resp,
        WasmComponentOutput::MiddlewareAction(Action::Continue)
    ));
}

#[tokio::test]
async fn explicit_middleware_trap_reports_call_failed() {
    let runtime = single_worker_runtime(5_000);
    let wasm = Arc::new(middleware_component("", "(unreachable)", "(i32.const 0)"));

    let err = runtime
        .execute_component_async(
            [15; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect_err("an unreachable trap must fail");

    assert!(
        matches!(
            err,
            WasmError::Runtime(WasmRuntimeError::CallFailed(ref msg)) if msg.contains("unreachable")
        ),
        "expected CallFailed naming unreachable, got {err:?} ({err})"
    );
}

#[tokio::test]
async fn explicit_start_trap_reports_instance_create_failed() {
    let runtime = single_worker_runtime(5_000);
    let wasm = Arc::new(middleware_component(
        "(unreachable)",
        "(i32.const 0)",
        "(i32.const 0)",
    ));

    let err = runtime
        .execute_component_async(
            [16; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect_err("an unreachable trap in start must fail");

    assert!(
        matches!(
            err,
            WasmError::Runtime(WasmRuntimeError::InstanceCreateFailed(ref msg))
                if msg.contains("unreachable")
        ),
        "expected InstanceCreateFailed naming unreachable, got {err:?} ({err})"
    );
}

#[tokio::test]
async fn worker_serves_normal_call_after_timeout() {
    let runtime = single_worker_runtime(200);
    let slow = Arc::new(middleware_component(
        "",
        "(call $spin) (i32.const 0)",
        "(i32.const 0)",
    ));
    let fast = Arc::new(middleware_component("", "(i32.const 0)", "(i32.const 0)"));

    let err = runtime
        .execute_component_async(
            [17; 32],
            slow,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect_err("the long-running loop must time out");
    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(200))),
        "expected Timeout(200), got {err:?} ({err})"
    );

    let ok = runtime
        .execute_component_async(
            [18; 32],
            fast,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect("the worker must serve a normal call after a timeout");
    assert!(matches!(
        ok,
        WasmComponentOutput::MiddlewareAction(Action::Continue)
    ));
}

#[tokio::test]
async fn wasi_sleep_in_on_request_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(wasi_sleep_middleware_component(
        "",
        "(call $sleep_block (i64.const 10000000000)) (i32.const 0)",
        "(i32.const 0)",
    ));

    let err = tokio::time::timeout(
        Duration::from_secs(3),
        runtime.execute_component_async(
            [19; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        ),
    )
    .await
    .expect("blocking WASI sleep in on-request must not outlive max_execution_time_ms")
    .expect_err("a WASI sleep past the timeout must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn wasi_poll_in_on_response_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(wasi_sleep_middleware_component(
        "",
        "(i32.const 0)",
        "(call $sleep_poll (i64.const 10000000000)) (i32.const 0)",
    ));

    let err = tokio::time::timeout(
        Duration::from_secs(3),
        runtime.execute_component_async(
            [20; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
            sample_response(),
        ),
    )
    .await
    .expect("blocking WASI poll in on-response must not outlive max_execution_time_ms")
    .expect_err("a WASI poll past the timeout must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn wasi_sleep_in_start_reports_timeout() {
    let runtime = single_worker_runtime(50);
    let wasm = Arc::new(wasi_sleep_middleware_component(
        "(call $sleep_block (i64.const 10000000000))",
        "(i32.const 0)",
        "(i32.const 0)",
    ));

    let err = tokio::time::timeout(
        Duration::from_secs(3),
        runtime.execute_component_async(
            [21; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        ),
    )
    .await
    .expect("blocking WASI sleep in start must not outlive max_execution_time_ms")
    .expect_err("a WASI sleep in start past the timeout must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(50))),
        "expected Timeout(50), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 50ms");
}

#[tokio::test]
async fn wasi_sleep_split_across_start_and_hook_shares_timeout_budget() {
    let runtime = single_worker_runtime(1_000);
    let wasm = Arc::new(wasi_sleep_middleware_component(
        "(call $sleep_block (i64.const 700000000))",
        "(call $block (call $subscribe (i64.const 700000000))) (i32.const 0)",
        "(i32.const 0)",
    ));

    let err = tokio::time::timeout(
        Duration::from_secs(3),
        runtime.execute_component_async(
            [22; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        ),
    )
    .await
    .expect("split WASI sleep must not outlive max_execution_time_ms")
    .expect_err("combined start + hook WASI sleep past the timeout must time out");

    assert!(
        matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(1_000))),
        "expected Timeout(1000), got {err:?} ({err})"
    );
    assert_eq!(err.to_string(), "execution timeout after 1000ms");
}

#[tokio::test]
async fn short_wasi_sleep_within_budget_returns_action() {
    let runtime = single_worker_runtime(5_000);
    let wasm = Arc::new(wasi_sleep_middleware_component(
        "",
        "(call $sleep_block (i64.const 5000000)) (i32.const 0)",
        "(call $sleep_poll (i64.const 5000000)) (i32.const 0)",
    ));

    let on_req = runtime
        .execute_component_async(
            [23; 32],
            Arc::clone(&wasm),
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
            sample_request(),
        )
        .await
        .expect("short WASI sleep in on-request must succeed");
    assert!(matches!(
        on_req,
        WasmComponentOutput::MiddlewareAction(Action::Continue)
    ));

    let on_resp = runtime
        .execute_component_async(
            [23; 32],
            wasm,
            WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
            sample_response(),
        )
        .await
        .expect("short WASI poll in on-response must succeed");
    assert!(matches!(
        on_resp,
        WasmComponentOutput::MiddlewareAction(Action::Continue)
    ));
}

#[tokio::test]
async fn worker_recovers_and_reclaims_pool_after_repeated_wasi_timeouts() {
    let runtime = single_worker_runtime(200);
    let slow = Arc::new(wasi_sleep_middleware_component(
        "",
        "(call $sleep_poll (i64.const 10000000000)) (i32.const 0)",
        "(i32.const 0)",
    ));
    let fast = Arc::new(middleware_component("", "(i32.const 0)", "(i32.const 0)"));

    // Each WASI store takes 2 core instances ($mem_mod, $guest), so 11 runs exceed total_core_instances(20).
    for iteration in 0..11 {
        let err = tokio::time::timeout(
            Duration::from_secs(3),
            runtime.execute_component_async(
                [24; 32],
                Arc::clone(&slow),
                WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
                sample_request(),
            ),
        )
        .await
        .unwrap_or_else(|_| panic!("iteration {iteration} outlived outer timeout"))
        .expect_err("timed-out WASI poll must return an error");
        assert!(
            matches!(err, WasmError::Runtime(WasmRuntimeError::Timeout(200))),
            "iteration {iteration}: expected Timeout(200), got {err:?} ({err})"
        );
    }

    let (slow_res, fast_res) = tokio::time::timeout(Duration::from_secs(3), async {
        tokio::join!(
            runtime.execute_component_async(
                [24; 32],
                slow,
                WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
                sample_request(),
            ),
            runtime.execute_component_async(
                [25; 32],
                fast,
                WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
                sample_request(),
            ),
        )
    })
    .await
    .expect("queued fast call must not stall behind timed-out WASI call");

    assert!(
        matches!(
            slow_res,
            Err(WasmError::Runtime(WasmRuntimeError::Timeout(200)))
        ),
        "expected Timeout(200) for slow call, got {slow_res:?}"
    );
    assert!(
        matches!(
            fast_res,
            Ok(WasmComponentOutput::MiddlewareAction(Action::Continue))
        ),
        "expected Action::Continue for queued fast call, got {fast_res:?}"
    );
}
