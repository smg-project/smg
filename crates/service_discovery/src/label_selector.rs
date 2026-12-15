//! The Kubernetes label selector, matched in full: `matchLabels` and every
//! `matchExpressions` operator (`In`, `NotIn`, `Exists`, `DoesNotExist`).
//!
//! The selectors the Kubernetes provider reads from its own settings are
//! plain label maps ([`super::kubernetes::matches_selector`]). A selector an
//! API object carries, an `InferencePool`'s `spec.selector` for one, is a
//! `LabelSelector` and may say more: a `LeaderWorkerSet` pool selects its
//! leaders alone with `leaderworkerset.sigs.k8s.io/worker-index: "0"`, and a
//! pool may exclude a rollout with `NotIn`. [`LabelSelectorMatcher`] checks
//! such a selector once, the way the API server validates it, and then
//! matches label sets with the API server's semantics:
//!
//! - every `matchLabels` pair and every expression must hold (they AND);
//! - `In` holds when the key is present with one of the values;
//! - `NotIn` holds when the key is absent or its value is none of them;
//! - `Exists` holds when the key is present, `DoesNotExist` when absent;
//! - an empty selector (no pair, no expression) matches every label set.
//!   A caller that must not sweep a whole namespace checks
//!   [`LabelSelectorMatcher::is_empty`] first.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use k8s_openapi::{
    api::core::v1::Pod,
    apimachinery::pkg::apis::meta::v1::{LabelSelector, LabelSelectorRequirement},
};

/// One requirement of a selector, its values sorted and deduplicated.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Requirement {
    Equals(String, String),
    In(String, BTreeSet<String>),
    NotIn(String, BTreeSet<String>),
    Exists(String),
    DoesNotExist(String),
}

impl Requirement {
    fn holds(&self, labels: Option<&BTreeMap<String, String>>) -> bool {
        let value_of = |key: &str| labels.and_then(|labels| labels.get(key));
        match self {
            Self::Equals(key, value) => value_of(key) == Some(value),
            Self::In(key, values) => value_of(key).is_some_and(|value| values.contains(value)),
            Self::NotIn(key, values) => value_of(key).is_none_or(|value| !values.contains(value)),
            Self::Exists(key) => value_of(key).is_some(),
            Self::DoesNotExist(key) => value_of(key).is_none(),
        }
    }
}

/// Why a `LabelSelector` is not one the API server would accept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelSelectorError {
    /// An expression names an operator other than `In`, `NotIn`, `Exists`
    /// and `DoesNotExist`.
    UnknownOperator { key: String, operator: String },
    /// An `In` or `NotIn` expression lists no value.
    MissingValues { key: String, operator: String },
    /// An `Exists` or `DoesNotExist` expression lists values.
    UnexpectedValues { key: String, operator: String },
    /// A key is empty.
    EmptyKey,
    /// A key is not a valid Kubernetes qualified name (`[prefix/]name`).
    InvalidKey { key: String },
    /// A value is not a valid Kubernetes label value.
    InvalidValue { key: String, value: String },
}

impl fmt::Display for LabelSelectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOperator { key, operator } => write!(
                f,
                "label selector expression on {key:?} has unknown operator {operator:?}"
            ),
            Self::MissingValues { key, operator } => write!(
                f,
                "label selector expression {operator} on {key:?} must list at least one value"
            ),
            Self::UnexpectedValues { key, operator } => write!(
                f,
                "label selector expression {operator} on {key:?} must list no values"
            ),
            Self::EmptyKey => f.write_str("label selector names an empty key"),
            Self::InvalidKey { key } => write!(
                f,
                "label selector key {key:?} is not a valid Kubernetes qualified name"
            ),
            Self::InvalidValue { key, value } => write!(
                f,
                "label selector value {value:?} for key {key:?} is not a valid Kubernetes label value"
            ),
        }
    }
}

impl std::error::Error for LabelSelectorError {}

/// A checked `LabelSelector`, ready to match label sets.
///
/// Renders (`Display`) in the API's query syntax, `a=b,k in (x,y),!gone`, for
/// a watch that filters on the server: pairs in key order, then expressions
/// in the order the selector lists them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSelectorMatcher {
    requirements: Vec<Requirement>,
}

impl LabelSelectorMatcher {
    /// Check `selector` and compile it.
    pub fn new(selector: &LabelSelector) -> Result<Self, LabelSelectorError> {
        let mut requirements = Vec::new();
        for (key, value) in selector.match_labels.iter().flatten() {
            validate_key(key)?;
            validate_value(key, value)?;
            requirements.push(Requirement::Equals(key.clone(), value.clone()));
        }
        for expression in selector.match_expressions.iter().flatten() {
            requirements.push(compile_expression(expression)?);
        }
        Ok(Self { requirements })
    }

    /// A selector of `matchLabels` alone, validated with the same Kubernetes
    /// label key and value rules as [`Self::new`].
    ///
    /// An empty `labels` yields a selector that matches every label set, unlike
    /// [`crate::matches_selector`], which matches nothing on an empty map;
    /// check [`Self::is_empty`] before using it to choose Pods.
    pub fn from_match_labels<K, V>(
        labels: impl IntoIterator<Item = (K, V)>,
    ) -> Result<Self, LabelSelectorError>
    where
        K: Into<String>,
        V: Into<String>,
    {
        let mut map = BTreeMap::new();
        for (key, value) in labels {
            let key = key.into();
            let value = value.into();
            validate_key(&key)?;
            validate_value(&key, &value)?;
            map.insert(key, value);
        }
        Ok(Self {
            requirements: map
                .into_iter()
                .map(|(key, value)| Requirement::Equals(key, value))
                .collect(),
        })
    }

    /// Whether the selector states no requirement, and so matches everything.
    pub fn is_empty(&self) -> bool {
        self.requirements.is_empty()
    }

    /// Whether `labels` satisfy every requirement.
    pub fn matches(&self, labels: &BTreeMap<String, String>) -> bool {
        self.matches_optional(Some(labels))
    }

    /// Whether an object's labels satisfy every requirement, with an object
    /// that carries no labels read as one with an empty set.
    pub fn matches_optional(&self, labels: Option<&BTreeMap<String, String>>) -> bool {
        self.requirements
            .iter()
            .all(|requirement| requirement.holds(labels))
    }

    /// Whether the Pod's labels satisfy every requirement.
    pub fn matches_pod(&self, pod: &Pod) -> bool {
        self.matches_optional(pod.metadata.labels.as_ref())
    }
}

impl TryFrom<&LabelSelector> for LabelSelectorMatcher {
    type Error = LabelSelectorError;

    fn try_from(selector: &LabelSelector) -> Result<Self, Self::Error> {
        Self::new(selector)
    }
}

/// Maximum length of a Kubernetes qualified name segment or label value.
const MAX_LABEL_NAME_LEN: usize = 63;
/// Maximum length of a Kubernetes DNS1123 subdomain prefix.
const MAX_DNS1123_SUBDOMAIN_LEN: usize = 253;

fn validate_key(key: &str) -> Result<(), LabelSelectorError> {
    if key.is_empty() {
        return Err(LabelSelectorError::EmptyKey);
    }
    if !is_qualified_name(key) {
        return Err(LabelSelectorError::InvalidKey {
            key: key.to_string(),
        });
    }
    Ok(())
}

fn validate_value(key: &str, value: &str) -> Result<(), LabelSelectorError> {
    if !is_valid_label_value(value) {
        return Err(LabelSelectorError::InvalidValue {
            key: key.to_string(),
            value: value.to_string(),
        });
    }
    Ok(())
}

/// Kubernetes `validation.IsQualifiedName`: optional DNS1123 subdomain prefix
/// (<= 253 chars) followed by `/` and a 1..=63 char name matching
/// `[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?`.
fn is_qualified_name(value: &str) -> bool {
    match value.split_once('/') {
        None => is_label_segment(value),
        Some((prefix, name)) => {
            !name.contains('/') && is_dns1123_subdomain(prefix) && is_label_segment(name)
        }
    }
}

/// Kubernetes `validation.IsValidLabelValue`: empty or 1..=63 chars matching
/// `[A-Za-z0-9]([-A-Za-z0-9_.]*[A-Za-z0-9])?`.
fn is_valid_label_value(value: &str) -> bool {
    value.is_empty() || is_label_segment(value)
}

fn is_label_segment(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_LABEL_NAME_LEN
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_dns1123_subdomain(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_DNS1123_SUBDOMAIN_LEN
        && value.split('.').all(|label| {
            let bytes = label.as_bytes();
            !bytes.is_empty()
                && bytes
                    .first()
                    .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                && bytes
                    .last()
                    .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
        })
}

fn compile_expression(
    expression: &LabelSelectorRequirement,
) -> Result<Requirement, LabelSelectorError> {
    validate_key(&expression.key)?;
    let key = expression.key.clone();
    let values: BTreeSet<String> = expression.values.iter().flatten().cloned().collect();
    let operator = expression.operator.as_str();
    let missing = || LabelSelectorError::MissingValues {
        key: key.clone(),
        operator: operator.to_string(),
    };
    let unexpected = || LabelSelectorError::UnexpectedValues {
        key: key.clone(),
        operator: operator.to_string(),
    };
    match operator {
        "In" if values.is_empty() => Err(missing()),
        "NotIn" if values.is_empty() => Err(missing()),
        "Exists" | "DoesNotExist" if !values.is_empty() => Err(unexpected()),
        "In" | "NotIn" => {
            for value in &values {
                validate_value(&key, value)?;
            }
            if operator == "In" {
                Ok(Requirement::In(key, values))
            } else {
                Ok(Requirement::NotIn(key, values))
            }
        }
        "Exists" => Ok(Requirement::Exists(key)),
        "DoesNotExist" => Ok(Requirement::DoesNotExist(key)),
        _ => Err(LabelSelectorError::UnknownOperator {
            key,
            operator: operator.to_string(),
        }),
    }
}

impl fmt::Display for LabelSelectorMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let set = |values: &BTreeSet<String>| values.iter().cloned().collect::<Vec<_>>().join(",");
        for (index, requirement) in self.requirements.iter().enumerate() {
            if index > 0 {
                f.write_str(",")?;
            }
            match requirement {
                Requirement::Equals(key, value) => write!(f, "{key}={value}")?,
                Requirement::In(key, values) => write!(f, "{key} in ({})", set(values))?,
                Requirement::NotIn(key, values) => write!(f, "{key} notin ({})", set(values))?,
                Requirement::Exists(key) => write!(f, "{key}")?,
                Requirement::DoesNotExist(key) => write!(f, "!{key}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../tests/unit/label_selector/tests.rs"]
mod tests;
