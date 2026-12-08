//! Building blocks for native Kubernetes Gateway API support.
//!
//! Compiled only when the opt-in `gateway-api` Cargo feature is enabled.

pub mod config;
pub mod dispatcher;
pub mod listeners;
pub mod runtime;
pub mod service_proxy;

pub use config::{
    parse_endpoint_picker, GatewayAddress, GatewayAddressType, GatewayApiArgs, GatewayApiConfig,
    GatewayRef, DEFAULT_GATEWAY_CLASS_NAME, DEFAULT_GATEWAY_CONTROLLER_NAME,
    DEFAULT_LEASE_NAME_PREFIX, MAX_GATEWAY_STATUS_ADDRESSES,
};
