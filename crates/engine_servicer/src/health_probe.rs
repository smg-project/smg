//! Deep `HealthCheck` for wires whose Python servicers probe the scheduler. Each wire submits
//! a one-token request through normal admission, placement and translation. Dropping the
//! future aborts the engine request. The wire supplies its own message for each [`Verdict`].
//! This module holds the wait, so every wire answers the same case the same way, as those
//! servicers judge it.

use std::{
    future::Future,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use tokio::time::{Instant, MissedTickBehavior};
use tonic::Status;

use crate::kv_events::env_usize;

/// Seconds the probe waits with neither a push nor an answer before the RPC answers unhealthy,
/// unless the wire's knob says otherwise.
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);

/// How often the wait reads the engine's last push while the probe is out; a push is answered
/// at most this late.
pub(crate) const STEP: Duration = Duration::from_millis(500);
/// The resolution of the connector's output stamp (`last_output_at`).
const STAMP_RESOLUTION: Duration = Duration::from_millis(1);

/// The probe request's id: the `HEALTH_CHECK_` prefix the registry and tests read, then
/// nanoseconds since the epoch (the Python servicers stamp their probes the same way).
pub(crate) fn probe_request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    format!("HEALTH_CHECK_{nanos}")
}

/// What `HealthCheck` says of a disaggregated role, which the probe skips: a prefill or decode
/// worker pairs each request with a peer, so a lone probe would exercise the rendezvous, not
/// the scheduler; an encode worker serves no generate.
pub(crate) const SHALLOW_MESSAGE: &str =
    "Health check passed (disaggregation worker; shallow probe)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The probe produced output or the engine pushed since the wait started.
    Passed,
    /// The probe failed on its own (refused at submit, stream error, or ended without output)
    /// and nothing was pushed since the wait started: answered at once, not at the deadline.
    Failed,
    /// No pass or failure within `timeout`.
    TimedOut,
}

impl Verdict {
    pub(crate) fn healthy(self) -> bool {
        self == Self::Passed
    }
}

/// The probe's bound in whole seconds from the wire's knob, [`DEFAULT_TIMEOUT`] when unset.
pub(crate) fn timeout_from_env(knob: &str) -> Duration {
    let default = usize::try_from(DEFAULT_TIMEOUT.as_secs()).unwrap_or(usize::MAX);
    Duration::from_secs(u64::try_from(env_usize(knob, default)).unwrap_or(u64::MAX))
}

/// Whether the launch's server args name a disaggregation role: a string `disaggregation_mode`
/// other than the engines' `"null"`.
pub(crate) fn disaggregated_role(server_args_json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(server_args_json)
        .ok()
        .is_some_and(|args| {
            args.get("disaggregation_mode")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|mode| mode != "null")
        })
}

/// Wait up to `timeout` for the probe's first output (`Ok`) or failure (`Err`). Check
/// `last_output_at` every [`STEP`] and, as in Python, before taking the probe's verdict.
/// Any engine output since the wait began counts because a busy scheduler may still have
/// the probe queued.
pub(crate) async fn run<F>(
    timeout: Duration,
    last_output_at: impl Fn() -> Option<Instant>,
    probe: F,
) -> Verdict
where
    F: Future<Output = Result<(), Status>>,
{
    let started = Instant::now();
    // The connector rounds down to milliseconds. Count the starting millisecond too
    // so a batch routed just after submission qualifies.
    let pushed_since_start = || last_output_at().is_some_and(|at| at + STAMP_RESOLUTION > started);
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    tokio::pin!(probe);
    let mut steps = tokio::time::interval_at(Instant::now() + STEP, STEP);
    steps.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            outcome = &mut probe => {
                return if pushed_since_start() || outcome.is_ok() {
                    Verdict::Passed
                } else {
                    Verdict::Failed
                };
            }
            _ = steps.tick() => {
                if pushed_since_start() {
                    return Verdict::Passed;
                }
            }
            () = &mut deadline => return Verdict::TimedOut,
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/health_probe/tests.rs"]
mod tests;
