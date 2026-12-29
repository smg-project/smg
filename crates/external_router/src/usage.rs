//! What the provider calls behind a request used, stated to the host that charged the request.

use std::sync::Arc;

/// The tokens of one provider call; `cached` is a part of `input`. All zero where the call states
/// no usage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallUsage {
    pub input: u32,
    pub output: u32,
    pub cached: u32,
}

/// An extension of the caller's [`TenantRequestMeta`](crate::tenant::TenantRequestMeta), set by a
/// host that counts tokens. A router calls it once for each provider call that it got an answer of,
/// as soon as it has read the call's usage; where none is set it reads none.
#[derive(Clone)]
pub struct UsageSink(pub Arc<dyn Fn(CallUsage) + Send + Sync>);
