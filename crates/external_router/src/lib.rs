//! Routers for third-party providers and the contract they build on, [`ExternalRouter`] and
//! [`ExternalContext`]. Each built-in router sits behind its own Cargo feature.

#[cfg(feature = "anthropic")]
pub mod anthropic;
pub mod context;
pub mod error;
#[cfg(feature = "gemini")]
pub mod gemini;
pub mod header_utils;
#[cfg(any(feature = "gemini", feature = "openai"))]
mod json_utils;
pub mod mcp_utils;
pub mod metrics;
#[cfg(feature = "openai")]
pub mod openai;
pub mod openai_bridge;
pub mod persistence_utils;
pub mod realtime;
pub mod retry;
pub mod retry_config;
pub mod router;
pub mod sglang_fields;
pub mod sse;
pub mod tenant;
pub mod upstream_body;
pub mod usage;
pub mod worker;

#[cfg(test)]
#[path = "../tests/unit/test_support.rs"]
pub(crate) mod test_support;

pub use context::ExternalContext;
pub use retry_config::RetryConfig;
pub use router::{
    builtin_routers, home_among, ids, known, spec_for_backend, spec_for_provider, BuildFuture,
    ExternalRouter, ExternalRouterSpec,
};
