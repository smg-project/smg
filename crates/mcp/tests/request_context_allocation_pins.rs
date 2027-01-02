#![expect(
    clippy::print_stderr,
    reason = "allocation pin test prints measured counts"
)]

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use smg_mcp::{
    ApprovalMode, McpConfig, McpOrchestrator, QualifiedToolName, TenantContext, Tool, ToolEntry,
};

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

#[test]
fn qualified_tool_name_serde_and_from_server_tool_avoid_temp_strings() {
    let qname = QualifiedToolName::new("brave", "web_search");
    let mut buf = Vec::with_capacity(64);
    let ((), writer_calls, writer_bytes) = counting_alloc::allocations_during(|| {
        serde_json::to_writer(&mut buf, &qname).expect("serialize to writer");
    });
    assert_eq!(buf, br#""brave:web_search""#);

    let (json, to_str_calls, to_str_bytes) = counting_alloc::allocations_during(|| {
        serde_json::to_string(&qname).expect("serialize to string")
    });
    assert_eq!(json, r#""brave:web_search""#);

    let (parsed, de_calls, de_bytes) = counting_alloc::allocations_during(|| {
        serde_json::from_str::<QualifiedToolName>(r#""brave:web_search""#)
            .expect("deserialize QualifiedToolName")
    });
    assert_eq!(parsed, qname);

    let schema = Arc::new(serde_json::Map::new());
    let tool = Tool::new(Cow::Borrowed("web_search"), Cow::Borrowed("search"), schema);
    let (entry, entry_calls, entry_bytes) =
        counting_alloc::allocations_during(|| ToolEntry::from_server_tool("brave", tool));
    assert_eq!(entry.qualified_name, qname);

    eprintln!(
        "QualifiedToolName to_writer=({writer_calls} calls, {writer_bytes} B) \
         to_string=({to_str_calls} calls, {to_str_bytes} B) \
         from_str=({de_calls} calls, {de_bytes} B) \
         from_server_tool=({entry_calls} calls, {entry_bytes} B)"
    );

    assert_eq!(
        (writer_calls, writer_bytes),
        (0, 0),
        "serializing QualifiedToolName into a pre-sized buffer must not allocate"
    );
    assert_eq!(
        to_str_calls, 1,
        "serde_json::to_string should allocate only the output JSON string"
    );
    assert_eq!(
        de_calls, 2,
        "deserializing QualifiedToolName from borrowed JSON should allocate only its two Arc<str> fields"
    );
    assert_eq!(
        entry_calls, 2,
        "ToolEntry::from_server_tool should allocate only the two Arc<str> fields"
    );
}
