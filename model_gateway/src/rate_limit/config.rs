//! With `--tenant-rate-limit-enabled`, the gateway reads the required `--tenant-rate-limit-config`
//! file once at startup. The YAML policy stays separate from `RouterConfig`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::tenant::is_canonical_serving_tenant_key;

/// Per request, tenant-wide limits apply with at most one model rule, even in the default policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TenantPolicySpec {
    /// Required canonical key (e.g. `auth:team-red`) in [`RateLimitYaml::tenants`].
    /// [`RateLimitYaml::default_policy`] requires `None` so the wire format omits it per schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_key: Option<String>,
    pub tokens_per_minute: u32,
    pub requests_per_minute: u32,
    #[serde(default)]
    pub model_rules: Vec<ModelRuleSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRuleSpec {
    /// Stable identifier, unique within the tenant. `[A-Za-z0-9._-]+`.
    pub rule_id: String,
    pub matcher: ModelMatcherSpec,
    pub tokens_per_minute: u32,
    pub requests_per_minute: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelMatcherSpec {
    Exact { value: String },
    Prefix { value: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitYaml {
    pub default_policy: TenantPolicySpec,
    #[serde(default)]
    pub tenants: Vec<TenantPolicySpec>,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum RateLimitConfigError {
    #[error("default_policy must not set tenant_key")]
    DefaultPolicyHasTenantKey,
    #[error("tenants[{index}] is missing tenant_key")]
    MissingTenantKey { index: usize },
    #[error("duplicate tenant_key '{tenant_key}'")]
    DuplicateTenantKey { tenant_key: String },
    #[error("tenant_key '{tenant_key}' must not have surrounding whitespace")]
    PaddedTenantKey { tenant_key: String },
    #[error(
        "tenant_key '{tenant_key}' is not a canonical serving-path tenant key (expected auth:<id>, header:<id>, ip:<address>, or anonymous)"
    )]
    NonCanonicalTenantKey { tenant_key: String },
    #[error("policy '{label}': tokens_per_minute must be > 0")]
    ZeroTokensPerMinute { label: String },
    #[error("policy '{label}': requests_per_minute must be > 0")]
    ZeroRequestsPerMinute { label: String },
    #[error("policy '{label}': rule_id '{rule_id}' must match [A-Za-z0-9._-]+")]
    InvalidRuleId { label: String, rule_id: String },
    #[error("policy '{label}': duplicate rule_id '{rule_id}'")]
    DuplicateRuleId { label: String, rule_id: String },
    #[error("policy '{label}': rule '{rule_id}' tokens_per_minute must be > 0")]
    ZeroRuleTokensPerMinute { label: String, rule_id: String },
    #[error("policy '{label}': rule '{rule_id}' requests_per_minute must be > 0")]
    ZeroRuleRequestsPerMinute { label: String, rule_id: String },
    #[error("policy '{label}': rule '{rule_id}' matcher value must not be empty")]
    EmptyMatcherValue { label: String, rule_id: String },
    #[error("policy '{label}': rule '{rule_id}' matcher value '{value}' must not have surrounding whitespace")]
    PaddedMatcherValue {
        label: String,
        rule_id: String,
        value: String,
    },
    #[error("policy '{label}': rule '{rule_id}' matcher duplicates rule '{other_rule_id}'")]
    DuplicateMatcher {
        label: String,
        rule_id: String,
        other_rule_id: String,
    },
}

fn is_valid_rule_id(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

fn validate_policy(label: &str, spec: &TenantPolicySpec) -> Result<(), RateLimitConfigError> {
    if spec.tokens_per_minute == 0 {
        return Err(RateLimitConfigError::ZeroTokensPerMinute {
            label: label.to_string(),
        });
    }
    if spec.requests_per_minute == 0 {
        return Err(RateLimitConfigError::ZeroRequestsPerMinute {
            label: label.to_string(),
        });
    }

    let mut seen_rule_ids = HashSet::new();
    // These validation-only maps own strings to simplify borrowing across matcher arms.
    let mut seen_exact: HashMap<String, String> = HashMap::new();
    let mut seen_prefix: HashMap<String, String> = HashMap::new();

    for rule in &spec.model_rules {
        if !is_valid_rule_id(&rule.rule_id) {
            return Err(RateLimitConfigError::InvalidRuleId {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
            });
        }
        if !seen_rule_ids.insert(rule.rule_id.as_str()) {
            return Err(RateLimitConfigError::DuplicateRuleId {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
            });
        }
        if rule.tokens_per_minute == 0 {
            return Err(RateLimitConfigError::ZeroRuleTokensPerMinute {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
            });
        }
        if rule.requests_per_minute == 0 {
            return Err(RateLimitConfigError::ZeroRuleRequestsPerMinute {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
            });
        }

        let (value, table): (&str, &mut HashMap<String, String>) = match &rule.matcher {
            ModelMatcherSpec::Exact { value } => (value.as_str(), &mut seen_exact),
            ModelMatcherSpec::Prefix { value } => (value.as_str(), &mut seen_prefix),
        };
        let trimmed_value = value.trim();
        if trimmed_value.is_empty() {
            return Err(RateLimitConfigError::EmptyMatcherValue {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
            });
        }
        // `matching_rule` compares verbatim, so padding can silently miss unpadded model IDs.
        if trimmed_value != value {
            return Err(RateLimitConfigError::PaddedMatcherValue {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
                value: value.to_string(),
            });
        }
        if let Some(other_rule_id) = table.insert(value.to_string(), rule.rule_id.clone()) {
            return Err(RateLimitConfigError::DuplicateMatcher {
                label: label.to_string(),
                rule_id: rule.rule_id.clone(),
                other_rule_id,
            });
        }
    }

    Ok(())
}

impl RateLimitYaml {
    /// Check positive limits and unique tenant keys at load time. Within a policy, rule IDs must
    /// be valid and unique. Matcher values must be nonempty, unpadded and unique per matcher kind.
    pub fn validate(&self) -> Result<(), RateLimitConfigError> {
        if self.default_policy.tenant_key.is_some() {
            return Err(RateLimitConfigError::DefaultPolicyHasTenantKey);
        }
        validate_policy("default", &self.default_policy)?;

        let mut seen_tenants = HashSet::new();
        for (index, spec) in self.tenants.iter().enumerate() {
            let Some(tenant_key) = spec.tenant_key.as_deref() else {
                return Err(RateLimitConfigError::MissingTenantKey { index });
            };
            let trimmed = tenant_key.trim();
            // Blank, padded or noncanonical keys (e.g. a bare auth ID) would compile verbatim
            // and miss serving requests. Those tenants could silently fall back to the default.
            if trimmed.is_empty() {
                return Err(RateLimitConfigError::MissingTenantKey { index });
            }
            if trimmed != tenant_key {
                return Err(RateLimitConfigError::PaddedTenantKey {
                    tenant_key: tenant_key.to_string(),
                });
            }
            if !is_canonical_serving_tenant_key(tenant_key) {
                return Err(RateLimitConfigError::NonCanonicalTenantKey {
                    tenant_key: tenant_key.to_string(),
                });
            }
            if !seen_tenants.insert(tenant_key) {
                return Err(RateLimitConfigError::DuplicateTenantKey {
                    tenant_key: tenant_key.to_string(),
                });
            }
            validate_policy(tenant_key, spec)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/config/tests.rs"]
mod tests;
