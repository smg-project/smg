use std::{collections::HashMap, sync::Arc};

use super::{Class, SchedulerSettings};
use crate::tenant::TenantKey;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TenantPolicy {
    pub max_class: Class,
}

pub trait TenantPolicyResolver: Send + Sync {
    fn policy(&self, tenant: &TenantKey) -> TenantPolicy;
}

/// Static in-memory resolver: a `HashMap` of explicit per-tenant overrides plus a single default
/// policy applied to every other tenant.
pub struct StaticTenantPolicyResolver {
    pub(crate) policies: HashMap<TenantKey, TenantPolicy>,
    pub(crate) default: TenantPolicy,
}

impl StaticTenantPolicyResolver {
    pub fn from_settings(settings: &SchedulerSettings) -> Self {
        let policies = settings
            .tenant_policies
            .iter()
            .map(|(key, cfg)| {
                (
                    key.clone(),
                    TenantPolicy {
                        max_class: cfg.max_class,
                    },
                )
            })
            .collect();
        Self {
            policies,
            default: TenantPolicy {
                max_class: settings.default_max_class,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn with_default(default_max_class: Class) -> Self {
        Self {
            policies: HashMap::new(),
            default: TenantPolicy {
                max_class: default_max_class,
            },
        }
    }
}

impl TenantPolicyResolver for StaticTenantPolicyResolver {
    fn policy(&self, tenant: &TenantKey) -> TenantPolicy {
        self.policies.get(tenant).copied().unwrap_or(self.default)
    }
}

impl TenantPolicyResolver for Arc<dyn TenantPolicyResolver> {
    fn policy(&self, tenant: &TenantKey) -> TenantPolicy {
        (**self).policy(tenant)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/policy/tests.rs"]
mod tests;
