use std::{
    future::Future,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use tokio::time::{Instant, MissedTickBehavior};
use tonic::Status;

use crate::kv_events::env_usize;

pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);

pub(crate) const STEP: Duration = Duration::from_millis(500);
const STAMP_RESOLUTION: Duration = Duration::from_millis(1);

pub(crate) fn probe_request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    format!("HEALTH_CHECK_{nanos}")
}

/// Disaggregated roles skip the probe: prefill or decode pairs each request with a peer, so a lone
/// probe exercises the rendezvous; encode serves no generate.
pub(crate) const SHALLOW_MESSAGE: &str =
    "Health check passed (disaggregation worker; shallow probe)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Passed,
    Failed,
    TimedOut,
}

impl Verdict {
    pub(crate) fn healthy(self) -> bool {
        self == Self::Passed
    }
}

pub(crate) fn timeout_from_env(knob: &str) -> Duration {
    let default = usize::try_from(DEFAULT_TIMEOUT.as_secs()).unwrap_or(usize::MAX);
    Duration::from_secs(u64::try_from(env_usize(knob, default)).unwrap_or(u64::MAX))
}

pub(crate) fn disaggregated_role(server_args_json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(server_args_json)
        .ok()
        .is_some_and(|args| {
            args.get("disaggregation_mode")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|mode| mode != "null")
        })
}

/// Any engine output since the wait began counts, because a busy scheduler may still have the probe
/// queued.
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
