use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use super::{Class, SchedulerSettings};
use crate::{
    config::RouterConfig,
    middleware::auth::AuthConfig,
    tenant::{is_canonical_serving_tenant_key, TenantKey, MAX_TENANT_ID_LEN},
};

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
    policies: HashMap<TenantKey, TenantPolicy>,
    default: TenantPolicy,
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

#[derive(Default)]
pub(crate) struct ServingTenants {
    authenticated: HashSet<TenantKey>,
    trust_header: bool,
}

impl ServingTenants {
    pub(crate) fn from_config(config: &RouterConfig) -> Self {
        let keys = AuthConfig::with_tenant_keys(config.api_key.clone(), &config.tenant_api_keys);
        Self {
            authenticated: keys.tenant_keys(),
            trust_header: config.tenant_resolution.trust_tenant_header,
        }
    }

    pub(crate) fn served_by(&self, keys: &AuthConfig) -> Self {
        Self {
            authenticated: keys.tenant_keys(),
            trust_header: self.trust_header,
        }
    }

    /// With serving auth, the keys exhaust the callers. Otherwise an unlisted
    /// IP can take the default under the same wildcard as a band-zero probe.
    pub(crate) fn candidates<'a>(
        &'a self,
        classes: Option<&'a StaticTenantPolicyResolver>,
    ) -> (i32, impl Iterator<Item = &'a str>) {
        let open = classes.filter(|_| self.authenticated.is_empty());
        let unlisted = open.map_or(0, |resolver| resolver.default.max_class.band().max(0));
        let overrides = open
            .into_iter()
            .flat_map(|resolver| resolver.policies.keys());
        let keys = self.authenticated.iter().chain(overrides);
        (unlisted, keys.map(TenantKey::as_str))
    }

    pub(crate) fn band_for(
        &self,
        classes: Option<&StaticTenantPolicyResolver>,
        key: &str,
    ) -> Option<i32> {
        let tenant = TenantKey::new(key);
        let resolves = if self.authenticated.is_empty() {
            is_canonical_serving_tenant_key(key)
                && !key.starts_with("auth:")
                && key
                    .strip_prefix("header:")
                    .is_none_or(|id| self.trust_header && id.len() <= MAX_TENANT_ID_LEN)
        } else {
            self.authenticated.contains(&tenant)
        };
        resolves.then(|| classes.map_or(0, |resolver| resolver.policy(&tenant).max_class.band()))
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
