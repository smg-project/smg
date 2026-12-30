use std::{sync::Arc, time::Duration};

use smg_external_router::metrics::BoundedLabels;
use smg_worker::load::capacity::{CapacityTrackerSettings, WorkerCapacity};
use tracing::{error, info, warn};

use super::{
    Class, PriorityScheduler, SchedulerSettings, SettingsValidationError,
    StaticTenantPolicyResolver, TenantPolicyResolver,
};
use crate::{
    config::types::RouterConfig,
    middleware::{body_timeout::RequestBodyTimeouts, token_bucket::TokenBucket},
    routers::common::snapshot::WorkerRegistry,
};

const SAMPLER_INTERVAL: Duration = Duration::from_secs(5);

pub struct SchedulerState {
    pub scheduler: Arc<PriorityScheduler>,
    pub resolver: Arc<dyn TenantPolicyResolver>,
    /// Only for an explicit positive `rate_limit_tokens_per_second`. Use it for rate alone
    /// before admission or concurrency would be limited twice. `None` disables the rate check.
    pub rate_limiter: Option<Arc<TokenBucket>>,
    pub tenant_labels: BoundedLabels,
    /// Bound the read of a body whose request admission refuses.
    pub refused_body: RequestBodyTimeouts,
}

/// Which admission path the protected routes use.
#[derive(Clone)]
pub enum AdmissionMode {
    Legacy,
    Priority(Arc<SchedulerState>),
}

impl AdmissionMode {
    /// The priority scheduler when enabled and it builds, else `Legacy` (a failed build is logged).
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
        let cap_settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: u16::try_from(rc.max_concurrent_requests)
                .unwrap_or_else(|_| {
                    CapacityTrackerSettings::default().legacy_max_concurrent_requests
                }),
            ..CapacityTrackerSettings::default()
        };
        let worker_capacity = WorkerCapacity::spawn(registry, cap_settings);
        // Subscribe before parsing settings. A watch send retains no value without a receiver.
        // `current()` covers earlier changes and the watch carries later updates to the dispatcher.
        let capacity_watch = worker_capacity.watch();

        let settings = settings_for_runtime(rc).map_err(|e| e.to_string())?;

        let scheduler = PriorityScheduler::new(&settings, worker_capacity.current())
            .map_err(|e| e.to_string())?;
        scheduler.spawn_dispatcher_retaining_capacity(capacity_watch, worker_capacity);
        scheduler.spawn_sampler(SAMPLER_INTERVAL);

        let resolver: Arc<dyn TenantPolicyResolver> =
            Arc::new(StaticTenantPolicyResolver::from_settings(&settings));

        let rate_limiter = match rc.rate_limit_tokens_per_second {
            Some(rps) if rps > 0 => rate_limiter,
            _ => None,
        };

        Ok(Self::Priority(Arc::new(SchedulerState {
            scheduler,
            resolver,
            rate_limiter,
            tenant_labels: BoundedLabels::new(settings.tenant_metric_top_n as usize),
            refused_body: RequestBodyTimeouts::from_config(rc),
        })))
    }
}

/// Startup error in the form `ConfigValidator` reports.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{field} `{value}`: {reason}")]
pub struct SchedulerConfigError {
    pub field: &'static str,
    /// Its configured value (the file's path for the YAML's errors).
    pub value: String,
    pub reason: String,
}

/// Read the scheduler settings from the flags and the optional YAML file; any invalid value is an
/// error.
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

fn file_error(path: Option<&str>, reason: String) -> SchedulerConfigError {
    SchedulerConfigError {
        field: "priority_scheduler_config",
        value: path.unwrap_or_default().to_owned(),
        reason,
    }
}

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
