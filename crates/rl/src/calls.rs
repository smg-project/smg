use std::{fmt, time::Duration};

use async_trait::async_trait;
use serde_json::{json, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankReply {
    pub success: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallFailure {
    Timeout,
    Failed(String),
    /// The engine's wire has no control calls, so the route is answered as for a worker without a
    /// control endpoint.
    Unsupported(String),
}

#[async_trait]
pub trait RlControlCalls: Send + Sync + fmt::Debug {
    async fn call(
        &self,
        method: &str,
        body: Option<Value>,
        timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure>;
}

/// 200 with `success: true` when every rank succeeded, else 400 (the route's status for `success:
/// false`) with the failing ranks' distinct messages.
pub(crate) fn route_answer(replies: &[RankReply]) -> (u16, Value) {
    let success = replies.iter().all(|reply| reply.success);
    let mut messages: Vec<&str> = Vec::new();
    for reply in replies.iter().filter(|reply| success || !reply.success) {
        if !reply.message.is_empty() && !messages.contains(&reply.message.as_str()) {
            messages.push(&reply.message);
        }
    }
    let status = if success { 200 } else { 400 };
    (
        status,
        json!({"success": success, "message": messages.join("; ")}),
    )
}

#[cfg(test)]
#[path = "../tests/unit/calls/tests.rs"]
mod tests;
