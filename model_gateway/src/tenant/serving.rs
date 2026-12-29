use std::collections::HashSet;

use super::{is_canonical_serving_tenant_key, TenantKey, MAX_TENANT_ID_LEN};
use crate::{config::RouterConfig, middleware::auth::AuthConfig};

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

    /// With serving auth, the keys exhaust the callers.
    pub(crate) fn candidates(&self) -> impl Iterator<Item = &str> {
        self.authenticated.iter().map(TenantKey::as_str)
    }

    /// The band of the caller that `key` names: zero, or none where no caller resolves to it.
    pub(crate) fn band_for(&self, key: &str) -> Option<i32> {
        let resolves = if self.authenticated.is_empty() {
            is_canonical_serving_tenant_key(key)
                && !key.starts_with("auth:")
                && key
                    .strip_prefix("header:")
                    .is_none_or(|id| self.trust_header && id.len() <= MAX_TENANT_ID_LEN)
        } else {
            self.authenticated.contains(&TenantKey::new(key))
        };
        resolves.then_some(0)
    }
}
