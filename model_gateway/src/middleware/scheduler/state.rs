//! Startup wiring for the priority scheduler: builds the admission mode
//! the route layer branches on.

use std::{sync::Arc, time::Duration};

use smg_external_router::metrics::BoundedLabels;
use smg_worker::load::capacity::{CapacityTrackerSettings, WorkerCapacity};
use tracing::{error, info, warn};

use super::{
    Class, PriorityScheduler, SchedulerSettings, SettingsValidationError,
    StaticTenantPolicyResolver, TenantPolicyResolver,
};
use crate::{
    config::types::RouterConfig, middleware::token_bucket::TokenBucket,
    routers::common::snapshot::WorkerRegistry,
};

/// How often the metrics sampler refreshes the capacity / autoscaling gauges.
const SAMPLER_INTERVAL: Duration = Duration::from_secs(5);

/// State handed to `priority_admission_middleware` via `from_fn_with_state`.
/// Cheap to clone (all `Arc`).
pub struct SchedulerState {
    pub scheduler: Arc<PriorityScheduler>,
    pub resolver: Arc<dyn TenantPolicyResolver>,
    /// Per-second RPS sibling check, run before admission. Set only when an
    /// explicit `rate_limit_tokens_per_second` is configured; the bucket's
    /// concurrency-cap role is owned by the scheduler, so we must not consult
    /// it as a concurrency limiter (that would double-limit). `None` =
    /// no RPS limit.
    pub rate_limiter: Option<Arc<TokenBucket>>,
    /// The `tenant` label of the clamp and unknown-priority counters, bounded
    /// by the settings' `tenant_metric_top_n`: the first tenant keys up to the
    /// cap keep a series of their own, every later one counts under `other`,
    /// so a client population cannot grow the series set or the process's
    /// interner (the keys are client-chosen: a trusted header's value, an
    /// address).
    pub tenant_labels: BoundedLabels,
}

/// Which admission path the protected routes use. Chosen once at startup.
#[derive(Clone)]
pub enum AdmissionMode {
    /// Legacy concurrency limit layer (default; zero behavior change).
    Legacy,
    /// Priority scheduler enabled.
    Priority(Arc<SchedulerState>),
}

impl AdmissionMode {
    /// Build the admission mode from runtime config.
    ///
    /// When `priority_scheduler_enabled` is false, returns `Legacy` without
    /// constructing anything. When true, constructs `WorkerCapacity` over
    /// the worker fleet, builds the scheduler against its current capacity,
    /// spawns the dispatcher on its watch channel, and returns
    /// `Priority(..)`.
    ///
    /// Startup validation rejects unreachable tenant keys. If the file
    /// changes after validation or a caller skips it, warn and keep the
    /// usable policies. Other load errors or reservations above the fleet's
    /// initial capacity are logged at ERROR and fall back to `Legacy`.
    pub fn from_config(
        rc: &RouterConfig,
        registry: Arc<WorkerRegistry>,
        rate_limiter: Option<Arc<TokenBucket>>,
    ) -> Self {
        if !rc.priority_scheduler_enabled {
            return Self::Legacy;
        }
        match Self::try_build_priority(rc, registry, rate_limiter) {
            Ok(mode) => {
                info!("priority scheduler enabled");
                mode
            }
            Err(e) => {
                error!(
                    error = %e,
                    "priority scheduler failed to start; falling back to legacy admission"
                );
                Self::Legacy
            }
        }
    }

    fn try_build_priority(
        rc: &RouterConfig,
        registry: Arc<WorkerRegistry>,
        rate_limiter: Option<Arc<TokenBucket>>,
    ) -> Result<Self, String> {
        // Tier-4 fallback for WorkerCapacity comes from the legacy
        // --max-concurrent-requests (clamped to u16; <=0 means "disabled",
        // for which we keep the tracker default).
        let cap_settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: u16::try_from(rc.max_concurrent_requests)
                .unwrap_or_else(|_| {
                    CapacityTrackerSettings::default().legacy_max_concurrent_requests
                }),
            ..CapacityTrackerSettings::default()
        };
        let worker_capacity = WorkerCapacity::spawn(registry, cap_settings);
        // Keep a receiver alive as soon as the tracker exists. Tokio's
        // `watch::Sender::send` does not retain a value when no receiver is
        // subscribed, so parsing the scheduler configuration must not create
        // a gap where the first fleet update is lost.
        let capacity_watch = worker_capacity.watch();

        let settings = settings_for_runtime(rc).map_err(|e| e.to_string())?;

        // The atomic value covers any update that won the race before the
        // receiver subscribed; subsequent updates remain queued for the
        // dispatcher through `capacity_watch`.
        let scheduler = PriorityScheduler::new(&settings, worker_capacity.current())
            .map_err(|e| e.to_string())?;
        scheduler.spawn_dispatcher_retaining_capacity(capacity_watch, worker_capacity);
        scheduler.spawn_sampler(SAMPLER_INTERVAL);

        let resolver: Arc<dyn TenantPolicyResolver> =
            Arc::new(StaticTenantPolicyResolver::from_settings(&settings));

        // The scheduler owns concurrency, so the shared bucket only survives
        // as an RPS check when an explicit per-second limit is configured.
        let rate_limiter = match rc.rate_limit_tokens_per_second {
            Some(rps) if rps > 0 => rate_limiter,
            _ => None,
        };

        Ok(Self::Priority(Arc::new(SchedulerState {
            scheduler,
            resolver,
            rate_limiter,
            tenant_labels: BoundedLabels::new(settings.tenant_metric_top_n as usize),
        })))
    }
}

/// Why a router configuration's scheduler settings are refused: the
/// configuration field at fault, its value and the reason, the shape
/// `ConfigValidator` reports a start-up error in.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{field} `{value}`: {reason}")]
pub struct SchedulerConfigError {
    /// The `RouterConfig` field.
    pub field: &'static str,
    /// Its configured value (the file's path for the YAML's errors).
    pub value: String,
    pub reason: String,
}

/// Validate the scheduler flags and optional YAML file before startup.
/// An error names the field, its value and why the gateway refused it.
pub fn settings_from_config(rc: &RouterConfig) -> Result<SchedulerSettings, SchedulerConfigError> {
    read_settings(
        &rc.priority_scheduler_default_max_class,
        rc.priority_scheduler_config.as_deref(),
        rc.priority_scheduler_tenant_metric_top_n,
        rc.tenant_resolution.trust_tenant_header,
        Err,
    )
}

/// Admission and placement can read the file again after validation.
pub(crate) fn settings_for_runtime(
    rc: &RouterConfig,
) -> Result<SchedulerSettings, SchedulerConfigError> {
    let path = rc.priority_scheduler_config.as_deref();
    read_settings(
        &rc.priority_scheduler_default_max_class,
        path,
        rc.priority_scheduler_tenant_metric_top_n,
        rc.tenant_resolution.trust_tenant_header,
        |skipped| {
            let error = file_error(path, skipped.to_string());
            warn!("{error}. Skipping these keys and keeping valid caps and the default");
            Ok(())
        },
    )
}

/// [`settings_for_runtime`] without its warning, for a check that only compares caps.
pub(crate) fn settings_skipping_unreachable_keys(
    rc: &RouterConfig,
) -> Result<SchedulerSettings, SchedulerConfigError> {
    read_settings(
        &rc.priority_scheduler_default_max_class,
        rc.priority_scheduler_config.as_deref(),
        rc.priority_scheduler_tenant_metric_top_n,
        rc.tenant_resolution.trust_tenant_header,
        |_| Ok(()),
    )
}

fn read_settings(
    default_class: &str,
    path: Option<&str>,
    tenant_metric_top_n: u32,
    trust_tenant_header: bool,
    on_unreachable_keys: impl FnOnce(SettingsValidationError) -> Result<(), SettingsValidationError>,
) -> Result<SchedulerSettings, SchedulerConfigError> {
    let default_max_class = Class::parse_name(default_class).map_err(|e| SchedulerConfigError {
        field: "priority_scheduler_default_max_class",
        value: default_class.to_owned(),
        reason: e.to_string(),
    })?;
    let yaml = load_yaml(path).map_err(|reason| file_error(path, reason))?;
    SchedulerSettings::assemble(
        true,
        default_max_class,
        tenant_metric_top_n,
        yaml.as_ref(),
        trust_tenant_header,
        on_unreachable_keys,
    )
    .map_err(|e| file_error(path, e.to_string()))
}

/// A refusal of the YAML file (or of the settings it yields), named after
/// the path field.
fn file_error(path: Option<&str>, reason: String) -> SchedulerConfigError {
    SchedulerConfigError {
        field: "priority_scheduler_config",
        value: path.unwrap_or_default().to_owned(),
        reason,
    }
}

/// Load + parse the optional priority-scheduler YAML file.
fn load_yaml(path: Option<&str>) -> Result<Option<super::PrioritySchedulerYaml>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let contents = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let parsed = serde_yaml::from_str(&contents).map_err(|e| format!("parsing {path}: {e}"))?;
    Ok(Some(parsed))
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/state/tests.rs"]
mod tests;
