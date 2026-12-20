//! A peer is known by the one URI name of its certificate (a SPIFFE ID, for example), never by a
//! host name: workers are dialed by address.

use std::{fmt, str::FromStr};

const MODEL: &str = "{model}";

/// One URI name a peer may carry, as a setting writes it: an exact name, a prefix that ends in `*`,
/// or a pattern with `{model}`, whose text in that place is the peer's model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameRule {
    Exact(String),
    Prefix(String),
    Model {
        before: String,
        /// May be empty.
        after: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NameRuleError {
    #[error("a URI name rule cannot be empty")]
    Empty,
    #[error("'{0}': a '*' is read only at the end of a URI name, after some text")]
    Star(String),
    #[error("'{0}': '{{model}}' is read once, after some text")]
    Model(String),
}

impl FromStr for NameRule {
    type Err = NameRuleError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.is_empty() {
            return Err(NameRuleError::Empty);
        }
        if let Some((before, after)) = text.split_once(MODEL) {
            if before.is_empty() || after.contains(MODEL) || text.contains('*') {
                return Err(NameRuleError::Model(text.to_owned()));
            }
            return Ok(Self::Model {
                before: before.to_owned(),
                after: after.to_owned(),
            });
        }
        match text.split_once('*') {
            None => Ok(Self::Exact(text.to_owned())),
            Some((prefix, "")) if !prefix.is_empty() => Ok(Self::Prefix(prefix.to_owned())),
            Some(_) => Err(NameRuleError::Star(text.to_owned())),
        }
    }
}

impl fmt::Display for NameRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(name) => f.write_str(name),
            Self::Prefix(prefix) => write!(f, "{prefix}*"),
            Self::Model { before, after } => write!(f, "{before}{MODEL}{after}"),
        }
    }
}

impl NameRule {
    pub fn matches(&self, name: &str) -> bool {
        self.admits(name).is_some()
    }

    /// `None` when `name` does not pass; the model the name holds when the rule is a pattern.
    pub(crate) fn admits<'a>(&self, name: &'a str) -> Option<Option<&'a str>> {
        match self {
            Self::Exact(exact) => (name == exact).then_some(None),
            Self::Prefix(prefix) => name.starts_with(prefix.as_str()).then_some(None),
            Self::Model { before, after } => name
                .strip_prefix(before.as_str())
                .and_then(|rest| rest.strip_suffix(after.as_str()))
                .filter(|model| !model.is_empty())
                .map(Some),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Names {
    Any,
    /// The certificate has exactly one URI name, which passes one of the rules; an empty list
    /// admits nobody. Of two `{model}` patterns a name passes, the first in the list reads the
    /// model.
    OneOf(Vec<NameRule>),
}

impl Names {
    pub fn one_of<T: AsRef<str>>(
        rules: impl IntoIterator<Item = T>,
    ) -> Result<Self, NameRuleError> {
        rules
            .into_iter()
            .map(|rule| rule.as_ref().parse())
            .collect::<Result<Vec<_>, _>>()
            .map(Self::OneOf)
    }

    pub(crate) fn admit(&self, uri_names: Vec<String>) -> Option<(Option<String>, Option<String>)> {
        let mut uri_names = uri_names.into_iter();
        let one = match (uri_names.next(), uri_names.next()) {
            (Some(name), None) => Some(name),
            _ => None,
        };
        match (self, one) {
            (Self::Any, one) => Some((one, None)),
            (Self::OneOf(_), None) => None,
            (Self::OneOf(rules), Some(name)) => {
                // Every rule is asked, not the first that passes alone: a prefix ahead of a pattern
                // would leave the peer with no model.
                let mut passed = false;
                let mut model = None;
                for rule in rules {
                    match rule.admits(&name) {
                        None => {}
                        Some(None) => passed = true,
                        Some(Some(held)) => {
                            passed = true;
                            model = Some(held.to_owned());
                            break;
                        }
                    }
                }
                passed.then_some((Some(name), model))
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/name/tests.rs"]
mod tests;
