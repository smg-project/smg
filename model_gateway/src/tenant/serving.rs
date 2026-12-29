use std::collections::HashSet;

use super::{is_canonical_serving_tenant_key, TenantKey, MAX_TENANT_ID_LEN};
use crate::{
    config::RouterConfig,
    middleware::{
        auth::AuthConfig,
        scheduler::{StaticTenantPolicyResolver, TenantPolicyResolver},
    },
};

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
