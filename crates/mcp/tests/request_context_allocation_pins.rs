//! Creating a per-request MCP context must not allocate empty dynamic server or tool maps on
//! every tool call. A separate executable declares the counting allocator the pin reads.

#![expect(
    clippy::print_stderr,
    reason = "allocation pin test prints measured counts"
)]

use std::collections::HashMap;

use smg_mcp::{ApprovalMode, McpConfig, McpOrchestrator, TenantContext};

#[expect(
    unsafe_code,
    reason = "a counting global allocator is required to measure allocations on the calling thread"
)]
mod counting_alloc {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    thread_local! {
        static CALLS: Cell<usize> = const { Cell::new(0) };
        static BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            CALLS.with(|c| c.set(c.get() + 1));
            BYTES.with(|b| b.set(b.get() + layout.size()));
            // SAFETY: forwards the caller's layout contract unchanged to System.
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            CALLS.with(|c| c.set(c.get() + 1));
            BYTES.with(|b| b.set(b.get() + layout.size()));
            // SAFETY: forwards the caller's layout contract unchanged to System.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: `ptr` was allocated by System with `layout`.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            CALLS.with(|c| c.set(c.get() + 1));
            BYTES.with(|b| b.set(b.get() + new_size));
            // SAFETY: `ptr` was allocated by System with `layout`; caller upholds `new_size`.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    pub fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
        let calls_before = CALLS.with(Cell::get);
        let bytes_before = BYTES.with(Cell::get);
        let out = work();
        (
            out,
            CALLS.with(Cell::get) - calls_before,
            BYTES.with(Cell::get) - bytes_before,
        )
    }
}

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

#[tokio::test]
async fn creating_a_request_context_allocates_nothing_for_empty_dynamic_maps() {
    let orchestrator = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("default orchestrator initializes");
    let request_id = String::from("req-alloc-pin");
    let tenant = TenantContext::new("tenant-alloc-pin");
    let headers = HashMap::new();

    // Warm any process-wide initialization before measuring.
    let _warm = orchestrator.create_request_context_with_headers(
        request_id.clone(),
        tenant.clone(),
        ApprovalMode::PolicyOnly,
        HashMap::new(),
    );

    let (ctx, calls, bytes) = counting_alloc::allocations_during(|| {
        orchestrator.create_request_context_with_headers(
            request_id,
            tenant,
            ApprovalMode::PolicyOnly,
            headers,
        )
    });
    assert!(ctx.dynamic_server_keys().is_empty());
    eprintln!("create_request_context_with_headers: {calls} calls, {bytes} bytes");
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "creating a request context with prebuilt inputs allocated {calls} times ({bytes} bytes)"
    );
}
