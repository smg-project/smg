//! Building blocks for native Kubernetes Gateway API support.
//!
//! Compiled only when the opt-in `gateway-api` Cargo feature is enabled.

pub mod dispatcher;
pub mod listeners;
pub mod service_proxy;
