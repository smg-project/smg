use std::{collections::HashMap, time::Duration};

use serde::{Deserialize, Serialize};

use super::Class;
use crate::tenant::{
    is_canonical_serving_tenant_key, is_header_tenant_key, TenantKey, MAX_TENANT_ID_LEN,
};

/// The scheduler settings of one priority class, as the YAML file gives them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassConfig {
    /// Minimum slots when all reservations fit. On runtime shortfalls the scheduler scales
    /// reservations proportionally, leaving shared space in a nonempty pool.
    pub reserved_floor: u16,
    #[serde(default)]
    pub reserved_per_slot: f64,
    pub queue_size: u32,
    /// Seconds a waiter may queue before a 503.
    pub queue_timeout_secs: u64,
    /// To prevent starvation, a head waiter outside `System` may bypass normal priority once
    /// its queue wait exceeds this threshold in seconds.
    pub starvation_threshold_secs: u64,
    pub can_preempt: bool,
}

impl ClassConfig {
    /// Returns the built-in settings of `class`, used when the YAML file does not override it.
    pub fn default_for(class: Class) -> Self {
        match class {
            Class::System => Self {
                reserved_floor: 32,
                reserved_per_slot: 0.0,
                queue_size: 64,
                queue_timeout_secs: 30,
                starvation_threshold_secs: 5,
                can_preempt: true,
            },
            Class::Interactive => Self {
                reserved_floor: 128,
                reserved_per_slot: 0.25,
                queue_size: 256,
                queue_timeout_secs: 30,
                starvation_threshold_secs: 5,
                can_preempt: true,
            },
            Class::Default => Self {
                reserved_floor: 0,
                reserved_per_slot: 0.10,
                queue_size: 512,
                queue_timeout_secs: 60,
                starvation_threshold_secs: 30,
                can_preempt: false,
            },
            Class::Bulk => Self {
                reserved_floor: 0,
                reserved_per_slot: 0.0,
                queue_size: 1024,
                queue_timeout_secs: 300,
                starvation_threshold_secs: 120,
                can_preempt: false,
            },
        }
    }
}

/// The queue timeout, starvation threshold and preemption right of one class, as admission and
/// dispatch use them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassRuntimeConfig {
    pub queue_timeout: Duration,
    pub starvation_threshold: Duration,
    pub can_preempt: bool,
}

impl ClassRuntimeConfig {
    pub fn from_class_config(cfg: &ClassConfig) -> Self {
        Self {
            queue_timeout: Duration::from_secs(cfg.queue_timeout_secs),
            starvation_threshold: Duration::from_secs(cfg.starvation_threshold_secs),
            can_preempt: cfg.can_preempt,
        }
    }
}

/// A tenant's scheduler policy: the highest priority class its requests may take.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TenantPolicyConfig {
    pub max_class: Class,
}

/// The contents of the optional `--priority-scheduler-config` file: class overrides and tenant
/// policies.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrioritySchedulerYaml {
    #[serde(default)]
    pub classes: HashMap<Class, ClassConfig>,
    #[serde(default)]
    pub tenant_policies: HashMap<String, TenantPolicyConfig>,
}

/// Why the scheduler settings are invalid, judged from the settings alone.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SettingsValidationError {
    #[error("class {class:?}: queue_timeout_secs must be > 0")]
    ZeroQueueTimeout { class: Class },
    #[error("class {class:?}: starvation_threshold_secs must be > 0")]
    ZeroStarvationThreshold { class: Class },
    #[error("class {class:?}: reserved_per_slot must be finite and >= 0")]
    InvalidReservedPerSlot { class: Class },
    #[error(
        "no request can match these tenant_policies keys {keys:?}. Use auth:<id>, header:<value>, \
         ip:<address>, or anonymous. IDs and header values must be 1 to {MAX_TENANT_ID_LEN} \
         bytes without surrounding whitespace. Header values allow printable ASCII and tabs. \
         Header keys require tenant_resolution.trust_tenant_header (--trust-tenant-header). \
         IP addresses must be canonical"
    )]
    UnreachableTenantKeys { keys: Vec<String> },
}

/// The priority scheduler's settings, fixed at startup.
#[derive(Debug, Clone)]
pub struct SchedulerSettings {
    pub enabled: bool,
    pub default_max_class: Class,
    /// All four classes, indexed by `class as usize`.
    classes: [ClassConfig; 4],
    /// Tenant keys must match `RouteRequestMeta::tenant_key`.
    pub tenant_policies: HashMap<TenantKey, TenantPolicyConfig>,
    /// The first N distinct keys get their own clamp and unknown-priority series.
    /// Later keys share `tenant="other"`.
    pub tenant_metric_top_n: u32,
}

impl SchedulerSettings {
    pub fn class_config(&self, class: Class) -> &ClassConfig {
        &self.classes[class as usize]
    }

    /// Builds the settings, each class in the YAML replacing that class's defaults; errors on an
    /// invalid class setting or a tenant key no request can match.
    pub fn from_cli_and_yaml(
        enabled: bool,
        default_max_class: Class,
        tenant_metric_top_n: u32,
        yaml: Option<&PrioritySchedulerYaml>,
    ) -> Result<Self, SettingsValidationError> {
        Self::assemble(
            enabled,
            default_max_class,
            tenant_metric_top_n,
            yaml,
            true,
            Err,
        )
    }

    pub(super) fn assemble(
        enabled: bool,
        default_max_class: Class,
        tenant_metric_top_n: u32,
        yaml: Option<&PrioritySchedulerYaml>,
        trust_tenant_header: bool,
        on_unreachable_keys: impl FnOnce(SettingsValidationError) -> Result<(), SettingsValidationError>,
    ) -> Result<Self, SettingsValidationError> {
        let mut classes: [ClassConfig; 4] = [
            ClassConfig::default_for(Class::Bulk),
            ClassConfig::default_for(Class::Default),
            ClassConfig::default_for(Class::Interactive),
            ClassConfig::default_for(Class::System),
        ];

        if let Some(yaml) = yaml {
            for (class, override_cfg) in &yaml.classes {
                classes[*class as usize] = *override_cfg;
            }
        }

        for class in Class::ALL {
            let cfg = &classes[class as usize];
            if cfg.queue_timeout_secs == 0 {
                return Err(SettingsValidationError::ZeroQueueTimeout { class });
            }
            if cfg.starvation_threshold_secs == 0 {
                return Err(SettingsValidationError::ZeroStarvationThreshold { class });
            }
            if !cfg.reserved_per_slot.is_finite() || cfg.reserved_per_slot < 0.0 {
                return Err(SettingsValidationError::InvalidReservedPerSlot { class });
            }
        }

        let mut tenant_policies = HashMap::new();
        let mut unreachable = Vec::new();
        if let Some(yaml) = yaml {
            tenant_policies.reserve(yaml.tenant_policies.len());
            for (key, &policy) in &yaml.tenant_policies {
                if is_canonical_serving_tenant_key(key)
                    && (trust_tenant_header || !is_header_tenant_key(key))
                {
                    tenant_policies.insert(TenantKey::new(key), policy);
                } else {
                    unreachable.push(key.clone());
                }
            }
        }
        if !unreachable.is_empty() {
            unreachable.sort_unstable();
            on_unreachable_keys(SettingsValidationError::UnreachableTenantKeys {
                keys: unreachable,
            })?;
        }

        Ok(Self {
            enabled,
            default_max_class,
            classes,
            tenant_policies,
            tenant_metric_top_n,
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/config/tests.rs"]
mod tests;
