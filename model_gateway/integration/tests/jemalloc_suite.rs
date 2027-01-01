//! Integration tests sharing the gateway's stock jemalloc global allocator with no metrics recorder.

#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

smg::stock_allocator!();

#[path = "jemalloc/departed_worker_bytes.rs"]
mod departed_worker_bytes;
#[path = "jemalloc/responses_tool_loop_allocation_pins.rs"]
mod responses_tool_loop_allocation_pins;
