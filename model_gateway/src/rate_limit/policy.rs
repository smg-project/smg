use std::{collections::HashMap, sync::Arc};

use super::config::{ModelMatcherSpec, RateLimitConfigError, RateLimitYaml, TenantPolicySpec};
use crate::tenant::TenantKey;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopeLimits {
    pub tokens_per_minute: u32,
    pub requests_per_minute: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledModelRule {
    pub rule_id: Arc<str>,
    pub limits: ScopeLimits,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledPrefixRule {
    prefix: String,
    rule: CompiledModelRule,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledTenantPolicy {
    pub limits: ScopeLimits,
    exact_model_rules: HashMap<String, CompiledModelRule>,
    /// Sorted longest-prefix-first once at compile time, so matching is a single linear scan that
    /// returns on the first hit.
    prefix_model_rules: Vec<CompiledPrefixRule>,
}

impl CompiledTenantPolicy {
    /// Exact wins over prefix, longest wins among prefixes. Rules never stack.
    pub(crate) fn matching_rule(&self, model_id: &str) -> Option<&CompiledModelRule> {
        if let Some(exact) = self.exact_model_rules.get(model_id) {
            return Some(exact);
        }
        self.prefix_model_rules
            .iter()
            .find(|r| model_id.starts_with(r.prefix.as_str()))
            .map(|r| &r.rule)
    }

    pub(crate) fn rule_by_id(&self, rule_id: &str) -> Option<&CompiledModelRule> {
        self.exact_model_rules
            .values()
            .chain(self.prefix_model_rules.iter().map(|r| &r.rule))
            .find(|rule| &*rule.rule_id == rule_id)
    }

    fn compile(spec: &TenantPolicySpec) -> Self {
        let mut exact_model_rules = HashMap::new();
        let mut prefix_model_rules = Vec::new();

        for r in &spec.model_rules {
            let rule = CompiledModelRule {
                rule_id: Arc::from(r.rule_id.as_str()),
                limits: ScopeLimits {
                    tokens_per_minute: r.tokens_per_minute,
                    requests_per_minute: r.requests_per_minute,
                },
            };
            match &r.matcher {
                ModelMatcherSpec::Exact { value } => {
                    exact_model_rules.insert(value.clone(), rule);
                }
                ModelMatcherSpec::Prefix { value } => {
                    prefix_model_rules.push(CompiledPrefixRule {
                        prefix: value.clone(),
                        rule,
                    });
                }
            }
        }
        // Longest-first so `matching_rule`'s linear scan can return on the first hit.
        prefix_model_rules.sort_by_key(|r| std::cmp::Reverse(r.prefix.len()));

        Self {
            limits: ScopeLimits {
                tokens_per_minute: spec.tokens_per_minute,
                requests_per_minute: spec.requests_per_minute,
            },
            exact_model_rules,
            prefix_model_rules,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompiledPolicySet {
    default: CompiledTenantPolicy,
    tenants: HashMap<TenantKey, CompiledTenantPolicy>,
}

impl CompiledPolicySet {
    pub fn compile(yaml: &RateLimitYaml) -> Result<Self, RateLimitConfigError> {
        yaml.validate()?;
        let default = CompiledTenantPolicy::compile(&yaml.default_policy);
        let tenants = yaml
            .tenants
            .iter()
            .filter_map(|spec| {
                spec.tenant_key
                    .clone()
                    .map(|k| (TenantKey::from(k), CompiledTenantPolicy::compile(spec)))
            })
            .collect();
        Ok(Self { default, tenants })
    }

    pub(crate) fn policy_for(&self, tenant: &TenantKey) -> &CompiledTenantPolicy {
        self.tenants.get(tenant).unwrap_or(&self.default)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/policy/tests.rs"]
mod tests;
