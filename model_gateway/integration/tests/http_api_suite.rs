//! HTTP, API, routing, security, discovery, reliability, spec, and SSE integration tests.

pub use smg_test_harness as common;
use smg_test_harness::sse_keepalive_support as support;

mod api;
mod catalogue;
mod discovery;
mod http;
mod reliability;
mod routing;
mod security;
mod spec;
mod sse_keepalive;
