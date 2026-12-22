use std::{fmt, time::Duration};

use async_trait::async_trait;
use serde_json::{json, Value};

/// One rank's answer to a control call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankReply {
    pub success: bool,
    pub message: String,
}

/// Why a control call did not complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallFailure {
    Timeout,
    Failed(String),
    /// The engine's wire has no control calls, so the route is answered as for a worker without a
    /// control endpoint.
    Unsupported(String),
}

/// One rank's DP index (when known) paired with its individual control-call outcome.
pub type RankedOutcome = (Option<usize>, Result<RankReply, CallFailure>);

/// A worker whose engine connection carries the RL routes as control calls.
#[async_trait]
pub trait RlControlCalls: Send + Sync + fmt::Debug {
    /// Run the route `method` (`pause_generation`, ...) with its JSON `body` (`None` when the
    /// request carried none) on every rank the worker drives, each within `timeout`, and return
    /// each rank's reply.
    async fn call(
        &self,
        method: &str,
        body: Option<Value>,
        timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure>;

    /// [`Self::call`] preserving each reply's DP rank and individual outcome when available,
    /// calling `on_rank_ok` with each rank's DP index as soon as that rank confirms `success: true`.
    async fn call_ranked(
        &self,
        method: &str,
        body: Option<Value>,
        timeout: Duration,
        on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
    ) -> Result<Vec<RankedOutcome>, CallFailure> {
        let replies = self.call(method, body, timeout).await?;
        for r in &replies {
            if r.success {
                on_rank_ok(None);
            }
        }
        Ok(replies.into_iter().map(|r| (None, Ok(r))).collect())
    }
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
