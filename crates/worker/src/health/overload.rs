//! The predicate runs once per ingested load report, never per request; the verdict is latched into
//! routing state.

#[cfg(feature = "runtime")]
use tracing::info;

#[cfg(feature = "runtime")]
use crate::identity::basic::Worker;
use crate::worker::{OverloadUpdate, WorkerLoadResponse};

/// Default KV token-usage ceiling (mean across DP ranks).
pub const DEFAULT_TOKEN_USAGE_CEILING: f64 = 0.8;

/// Default waiting-requests ceiling (summed across DP ranks).
pub const DEFAULT_WAITING_REQUESTS: usize = 8;

/// Decision-log branch: every worker selection could have used is overloaded, so the request is
/// shed immediately instead of queued.
pub const BRANCH_ALL_OVERLOADED_SHED: &str = "all_overloaded_shed";

/// Decision-log branch: the chosen worker crossed the threshold between selection and dispatch;
/// others may be idle.
pub const BRANCH_OVERLOADED_AT_DISPATCH: &str = "overloaded_at_dispatch";

/// Decision-log branch: every ready candidate is vetoed and shedding is off, so the request goes to
/// an overloaded worker instead of being refused.
pub const BRANCH_ALL_OVERLOADED_FALLBACK: &str = "all_overloaded_fallback";

/// Decision-log branch: every ready candidate is vetoed and none can take the overload fallback, so
/// the request goes to a worker the liveness tracker vetoed.
pub const BRANCH_ALL_STALLED_FALLBACK: &str = "all_stalled_fallback";

/// Decision-log branch: the decode worker of a prefill/decode pair could not admit the request
/// within its running window, so the request is shed.
pub const BRANCH_PD_ADMISSION_SHED: &str = "pd_admission_shed";

/// Shed detected while assembling the candidate pool.
pub const STAGE_SELECTION: &str = "selection";

/// Shed detected by the dispatch-time re-check of the chosen worker.
pub const STAGE_DISPATCH: &str = "dispatch";

/// Shed detected by the PD admission gate, between selection and the paired dispatch.
pub const STAGE_PD_ADMISSION: &str = "pd_admission";

/// Both fields unset disables the feature: the flag is never written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OverloadThresholds {
    /// Queued (waiting) requests summed across DP ranks, `>= 1` when set.
    pub waiting_requests: Option<usize>,
    /// Mean KV-cache token usage across DP ranks, in `(0.0, 1.0]` when set.
    /// `f64`, as reported: an `f32` threshold widens `0.8` to just above the engine's `0.8`.
    pub token_usage: Option<f64>,
}

/// The line does not say a figure crossed a threshold: a writer mirroring a verdict judged
/// elsewhere states figures that need not explain it; `source` says who judged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverloadReading {
    pub waiting_requests: i64,
    pub kv_pressure: f64,
    pub thresholds: OverloadThresholds,
}

/// Every writer of the overload veto calls this to log its edge.
#[cfg(feature = "runtime")]
pub fn log_overload_edge(
    worker: &dyn Worker,
    overloaded: bool,
    reading: &OverloadReading,
    source: &'static str,
) {
    info!(
        target: "smg_worker::load::monitor",
        worker_url = %worker.redacted_url(),
        overloaded,
        waiting_requests = reading.waiting_requests,
        kv_pressure = reading.kv_pressure,
        waiting_threshold = ?reading.thresholds.waiting_requests,
        kv_pressure_threshold = ?reading.thresholds.token_usage,
        source,
        "Worker overload veto {}",
        if overloaded { "set" } else { "cleared" }
    );
}

impl OverloadThresholds {
    /// Whether any signal is configured.
    pub const fn is_enabled(&self) -> bool {
        self.waiting_requests.is_some() || self.token_usage.is_some()
    }

    /// Per-worker effective thresholds: each signal takes the worker's spec override, else the
    /// gateway value.
    pub fn resolve(overrides: &OverloadUpdate, gateway: Self) -> Self {
        Self {
            waiting_requests: overrides.waiting_requests.or(gateway.waiting_requests),
            token_usage: overrides.token_usage.or(gateway.token_usage),
        }
    }

    /// Both comparisons are `>=`: the excluded ends of the validated ranges (`0` waiting, `0.0`
    /// usage) would mark every worker overloaded.
    pub fn is_overloaded(&self, load: &WorkerLoadResponse) -> bool {
        if let Some(threshold) = self.waiting_requests {
            if i64::try_from(threshold).is_ok_and(|t| load.total_waiting_reqs() >= t) {
                return true;
            }
        }
        if let Some(threshold) = self.token_usage {
            if load.effective_kv_pressure() >= threshold {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::SchedulerLoadSnapshot;

    fn response(waiting: i32, token_usage: f64) -> WorkerLoadResponse {
        WorkerLoadResponse {
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_reqs: waiting,
                token_usage,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn unset_thresholds_never_veto() {
        let thresholds = OverloadThresholds::default();
        assert!(!thresholds.is_enabled());
        assert!(!thresholds.is_overloaded(&response(10_000, 1.0)));
    }

    #[test]
    fn waiting_requests_vetoes_at_and_above_threshold() {
        let thresholds = OverloadThresholds {
            waiting_requests: Some(8),
            token_usage: None,
        };
        assert!(!thresholds.is_overloaded(&response(7, 0.0)));
        assert!(thresholds.is_overloaded(&response(8, 0.0)));
        assert!(thresholds.is_overloaded(&response(9, 0.0)));
    }

    #[test]
    fn token_usage_vetoes_at_and_above_threshold() {
        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(0.9),
        };
        assert!(!thresholds.is_overloaded(&response(0, 0.89)));
        assert!(thresholds.is_overloaded(&response(0, 0.9)));
        assert!(thresholds.is_overloaded(&response(0, 0.95)));
    }

    #[test]
    fn signals_are_independent_and_either_vetoes() {
        let thresholds = OverloadThresholds {
            waiting_requests: Some(4),
            token_usage: Some(0.8),
        };
        assert!(!thresholds.is_overloaded(&response(3, 0.7)));
        assert!(thresholds.is_overloaded(&response(4, 0.1)));
        assert!(thresholds.is_overloaded(&response(0, 0.8)));
    }

    #[test]
    fn resolve_applies_worker_overrides_per_signal() {
        let gateway = OverloadThresholds {
            waiting_requests: Some(16),
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        let resolved = OverloadThresholds::resolve(
            &OverloadUpdate {
                waiting_requests: None,
                token_usage: Some(0.5),
            },
            gateway,
        );
        assert_eq!(
            resolved,
            OverloadThresholds {
                waiting_requests: Some(16),
                token_usage: Some(0.5),
            }
        );

        let solo = OverloadThresholds::resolve(
            &OverloadUpdate {
                waiting_requests: Some(4),
                token_usage: None,
            },
            OverloadThresholds::default(),
        );
        assert!(solo.is_enabled());
        assert_eq!(solo.waiting_requests, Some(4));
        assert_eq!(solo.token_usage, None);

        assert!(!OverloadThresholds::resolve(
            &OverloadUpdate::default(),
            OverloadThresholds::default()
        )
        .is_enabled());
    }

    #[test]
    fn token_usage_averages_across_dp_ranks() {
        let thresholds = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(0.9),
        };
        let load = WorkerLoadResponse {
            loads: vec![
                SchedulerLoadSnapshot {
                    token_usage: 1.0,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    token_usage: 0.5,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert!(!thresholds.is_overloaded(&load));
    }

    #[test]
    fn waiting_requests_threshold_above_i64_max_never_wraps_negative() {
        let max_thresholds = OverloadThresholds {
            waiting_requests: Some(usize::MAX),
            token_usage: None,
        };
        assert!(!max_thresholds.is_overloaded(&response(0, 0.0)));
        assert!(!max_thresholds.is_overloaded(&response(-1, 0.0)));
        assert!(!max_thresholds.is_overloaded(&response(i32::MAX, 0.0)));

        #[cfg(target_pointer_width = "64")]
        {
            let just_above_i64_max = OverloadThresholds {
                waiting_requests: Some((i64::MAX as usize) + 1),
                token_usage: None,
            };
            assert!(!just_above_i64_max.is_overloaded(&response(0, 0.0)));
            assert!(!just_above_i64_max.is_overloaded(&response(i32::MAX, 0.0)));

            let at_i64_max = OverloadThresholds {
                waiting_requests: Some(i64::MAX as usize),
                token_usage: None,
            };
            assert!(!at_i64_max.is_overloaded(&response(0, 0.0)));
            assert!(!at_i64_max.is_overloaded(&response(i32::MAX, 0.0)));
        }

        // Multi-rank totals can exceed `i32::MAX`, so thresholds above `i32::MAX` must still fire.
        if let Ok(above_i32_max) = usize::try_from(i64::from(i32::MAX) + 1) {
            let multi_rank_threshold = OverloadThresholds {
                waiting_requests: Some(above_i32_max),
                token_usage: None,
            };
            let one_full_rank = response(i32::MAX, 0.0);
            let two_full_ranks = WorkerLoadResponse {
                loads: vec![
                    SchedulerLoadSnapshot {
                        num_waiting_reqs: i32::MAX,
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        num_waiting_reqs: i32::MAX,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            assert!(!multi_rank_threshold.is_overloaded(&one_full_rank));
            assert!(multi_rank_threshold.is_overloaded(&two_full_ranks));
        }

        // Token-usage signal remains active when waiting_requests exceeds i64::MAX.
        let paired = OverloadThresholds {
            waiting_requests: Some(usize::MAX),
            token_usage: Some(DEFAULT_TOKEN_USAGE_CEILING),
        };
        assert!(!paired.is_overloaded(&response(0, 0.7)));
        assert!(paired.is_overloaded(&response(0, DEFAULT_TOKEN_USAGE_CEILING)));
    }
}
