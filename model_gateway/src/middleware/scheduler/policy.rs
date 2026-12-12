//! Tenant policy resolver: maps a `TenantKey` to a [`TenantPolicy`].
//!
//! Trait-shaped so a future store-backed implementation (with async lookup +
//! sync cache) can land without touching the admission middleware.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use sha2::{Digest, Sha256};

use super::{Class, SchedulerSettings};
use crate::{
    config::RouterConfig,
    tenant::{
        authenticated_tenant_key_from_sha256, is_canonical_serving_tenant_key, TenantIdentity,
        TenantKey, MAX_TENANT_ID_LEN,
    },
};

/// Per-tenant policy. The single field today is [`Self::max_class`]; future
/// non-breaking additions: `weight: u32`, `slot_quota: Option<usize>`,
/// `rps_cap: Option<u32>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TenantPolicy {
    pub max_class: Class,
}

/// Tenant policy lookup. Returns the [`TenantPolicy`] for a tenant,
/// with a default fallback for unknown keys. Trait-shaped so an async
/// store-backed implementation can swap in behind a sync cache without
/// changing call sites.
pub trait TenantPolicyResolver: Send + Sync {
    fn policy(&self, tenant: &TenantKey) -> TenantPolicy;
}

/// Static in-memory resolver: a `HashMap` of explicit per-tenant
/// overrides plus a single default policy applied to every other tenant.
/// Built once from [`SchedulerSettings`] at gateway startup.
pub struct StaticTenantPolicyResolver {
    policies: HashMap<TenantKey, TenantPolicy>,
    default: TenantPolicy,
}

impl StaticTenantPolicyResolver {
    /// Build from the runtime settings. Reads `tenant_policies` and
    /// `default_max_class`; never returns an error (validation happens
    /// inside [`SchedulerSettings::from_cli_and_yaml`]).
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

    /// Test-only constructor used by call sites that don't want to build
    /// a full [`SchedulerSettings`] just to exercise the resolver.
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

/// The serving identities configured at startup. A key reload can change them,
/// so the request path keeps every scheduler override.
#[derive(Default)]
pub(crate) struct ServingTenants {
    authenticated: HashSet<TenantKey>,
    trust_header: bool,
}

impl ServingTenants {
    pub(crate) fn from_config(config: &RouterConfig) -> Self {
        let named = config
            .tenant_api_keys
            .iter()
            .map(|entry| TenantIdentity::Authenticated(entry.tenant_id.as_str().into()).into_key());
        let shared = config
            .api_key
            .as_ref()
            .map(|key| authenticated_tenant_key_from_sha256(Sha256::digest(key.as_bytes()).into()));
        Self {
            authenticated: named.chain(shared).collect(),
            trust_header: config.tenant_resolution.trust_tenant_header,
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
