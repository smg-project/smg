//! RL control over a worker's own engine connection, for a worker with no
//! HTTP control app: a TokenSpeed engine on the gateway's direct ZMQ lane
//! takes the engine-native RL routes as control calls named after them, with
//! the route's JSON body as the call's argument, on every rank it drives.

use std::{collections::HashSet, fmt, time::Duration};

use async_trait::async_trait;
use serde_json::{json, Value};

/// One rank's answer to a control call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankReply {
    pub success: bool,
    /// The engine's words, empty when it said nothing.
    pub message: String,
}

/// Why a control call did not complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallFailure {
    /// A rank did not answer within the control deadline.
    Timeout,
    /// The call could not be made or the engine failed it: not connected,
    /// a dead engine.
    Failed(String),
    /// The connection cannot carry the call at all: the engine's wire has no
    /// control calls (its handshake declared no control reply), so the route
    /// is answered as for a worker without a control endpoint.
    Unsupported(String),
}

/// A worker whose engine connection carries the RL routes as control calls.
#[async_trait]
pub trait RlControlCalls: Send + Sync + fmt::Debug {
    /// Run the route `method` (`pause_generation`, ...) with its JSON
    /// `body` (`None` when the request carried none) on every rank the
    /// worker drives, each within `timeout`; each rank's reply.
    async fn call(
        &self,
        method: &str,
        body: Option<Value>,
        timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure>;
}

/// The kept messages a reply's message is compared with by a walk of the
/// list. A list this long has its messages in a set beside it, so that no
/// reply walks more of them than these.
const WALKED_MESSAGES: usize = 16;

#[cfg(test)]
thread_local! {
    /// The steps the answers took to search their kept messages, one a kept
    /// message a walk compared and one a search of the set or an entry put
    /// into it: for a test to count.
    static SEARCH_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One step of a message search, counted in tests alone.
fn search_step() {
    #[cfg(test)]
    SEARCH_STEPS.with(|steps| steps.set(steps.get() + 1));
}

/// The route's answer from its ranks' replies: `(status, body)` in the shape
/// the engine's HTTP route answers, 200 with `success: true` when every rank
/// succeeded, else 400 (the route's status for `success: false`) with the
/// failing ranks' distinct messages.
pub(crate) fn route_answer(replies: &[RankReply]) -> (u16, Value) {
    let success = replies.iter().all(|reply| reply.success);
    let mut messages: Vec<&str> = Vec::new();
    if replies.len() <= WALKED_MESSAGES {
        // So few replies never need the set: each walks the kept messages.
        for reply in replies.iter().filter(|reply| success || !reply.success) {
            let message = reply.message.as_str();
            if !message.is_empty()
                && !messages
                    .iter()
                    .inspect(|_| search_step())
                    .any(|earlier| *earlier == message)
            {
                messages.push(message);
            }
        }
    } else {
        keep_bounded(&mut messages, replies, success);
    }
    let status = if success { 200 } else { 400 };
    (
        status,
        json!({"success": success, "message": messages.join("; ")}),
    )
}

/// The distinct messages of more replies than `WALKED_MESSAGES`, in the order
/// of the ranks: searched by a walk while fewer than `WALKED_MESSAGES` are
/// kept, in a set of the kept messages from there. Out of line, so that an
/// answer of few replies pays nothing for the set.
#[inline(never)]
fn keep_bounded<'a>(messages: &mut Vec<&'a str>, replies: &'a [RankReply], success: bool) {
    // The kept messages as a set, made when the list is `WALKED_MESSAGES` long.
    let mut kept: Option<HashSet<&str>> = None;
    for reply in replies.iter().filter(|reply| success || !reply.success) {
        let message = reply.message.as_str();
        if message.is_empty() {
            continue;
        }
        let new = if messages.len() < WALKED_MESSAGES {
            !messages
                .iter()
                .inspect(|_| search_step())
                .any(|earlier| *earlier == message)
        } else {
            search_step();
            kept.get_or_insert_with(|| {
                messages
                    .iter()
                    .copied()
                    .inspect(|_| search_step())
                    .collect()
            })
            .insert(message)
        };
        if new {
            messages.push(message);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/calls/tests.rs"]
mod tests;
