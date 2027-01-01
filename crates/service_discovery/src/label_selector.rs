//! Matches a Kubernetes `LabelSelector` with the API server's semantics; an empty selector matches
//! every label set.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use k8s_openapi::{
    api::core::v1::Pod,
    apimachinery::pkg::apis::meta::v1::{LabelSelector, LabelSelectorRequirement},
};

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
    UnknownOperator { key: String, operator: String },
    MissingValues { key: String, operator: String },
    UnexpectedValues { key: String, operator: String },
    EmptyKey,
    InvalidKey { key: String },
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

/// Renders (`Display`) in the API's query syntax for a server-side watch filter: pairs in key
/// order, then expressions in listed order.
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

    /// An empty `labels` matches every label set, unlike [`crate::matches_selector`]; check
    /// [`Self::is_empty`] before using it to choose Pods.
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

    /// Whether an object's labels satisfy every requirement; no labels reads as an empty set.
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

const MAX_LABEL_NAME_LEN: usize = 63;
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

fn is_qualified_name(value: &str) -> bool {
    match value.split_once('/') {
        None => is_label_segment(value),
        Some((prefix, name)) => {
            !name.contains('/') && is_dns1123_subdomain(prefix) && is_label_segment(name)
        }
    }
}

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

fn write_value_set(
    f: &mut fmt::Formatter<'_>,
    key: &str,
    operator: &str,
    values: &BTreeSet<String>,
) -> fmt::Result {
    write!(f, "{key} {operator} (")?;
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            f.write_str(",")?;
        }
        f.write_str(value)?;
    }
    f.write_str(")")
}

impl fmt::Display for LabelSelectorMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, requirement) in self.requirements.iter().enumerate() {
            if index > 0 {
                f.write_str(",")?;
            }
            match requirement {
                Requirement::Equals(key, value) => write!(f, "{key}={value}")?,
                Requirement::In(key, values) => write_value_set(f, key, "in", values)?,
                Requirement::NotIn(key, values) => write_value_set(f, key, "notin", values)?,
                Requirement::Exists(key) => f.write_str(key)?,
                Requirement::DoesNotExist(key) => write!(f, "!{key}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../tests/unit/label_selector/tests.rs"]
mod tests;
