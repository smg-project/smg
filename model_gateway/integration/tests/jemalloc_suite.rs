//! Integration tests sharing the gateway's stock jemalloc global allocator.

#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

smg::stock_allocator!();

#[path = "jemalloc/allocator_metrics_test.rs"]
mod allocator_metrics_test;
#[path = "jemalloc/departed_worker_bytes.rs"]
mod departed_worker_bytes;
#[path = "jemalloc/responses_tool_loop_allocation_pins.rs"]
mod responses_tool_loop_allocation_pins;
