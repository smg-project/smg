//! The URI names a peer may carry.
//!
//! A peer is known by the one URI subject alternative name of its
//! certificate (a SPIFFE ID, for example), never by a host name: workers are
//! dialed by address.

use std::{fmt, str::FromStr};

/// The placeholder of a [`NameRule::Model`] pattern.
const MODEL: &str = "{model}";

/// One URI name a peer may carry, as a setting writes it.
///
/// - `spiffe://example/router` is an exact name.
/// - `spiffe://example/engine/*` is every name that starts with the text
///   before the `*`.
/// - `spiffe://example/engine/{model}` is every name with some text in the
///   place of `{model}`. That text is the peer's model ([`Peer::model`]), so
///   a caller can hold it against the model the peer says it serves.
///
/// [`Peer::model`]: crate::Peer::model
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameRule {
    /// The name is this text.
    Exact(String),
    /// The name starts with this text.
    Prefix(String),
    /// The name starts with `before`, ends with `after`, and holds a model
    /// between them.
    Model {
        /// The text before the model.
        before: String,
        /// The text after the model. It may be empty.
        after: String,
    },
}

/// Why a text is no [`NameRule`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NameRuleError {
    /// The text is empty.
    #[error("a URI name rule cannot be empty")]
    Empty,
    /// A `*` stands elsewhere than at the end, or alone.
    #[error("'{0}': a '*' is read only at the end of a URI name, after some text")]
    Star(String),
    /// `{model}` stands more than once, or with no text before it.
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
    /// Whether `name` passes the rule.
    pub fn matches(&self, name: &str) -> bool {
        self.admits(name).is_some()
    }

    /// Whether `name` passes the rule: `None` when it does not, and the
    /// model the name holds when it does and the rule is a pattern.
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

/// Which URI names a peer may carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Names {
    /// Any certificate that passes the other checks, whatever its names.
    Any,
    /// A certificate with exactly one URI name, which passes one of the
    /// rules. An empty list admits nobody. A name that passes a pattern
    /// with `{model}` holds that model, whatever other rules it passes and
    /// in whatever order they are listed; of two such patterns, the first
    /// in the list reads the model.
    OneOf(Vec<NameRule>),
}

impl Names {
    /// The names of a list of settings, each a [`NameRule`] as text.
    pub fn one_of<T: AsRef<str>>(
        rules: impl IntoIterator<Item = T>,
    ) -> Result<Self, NameRuleError> {
        rules
            .into_iter()
            .map(|rule| rule.as_ref().parse())
            .collect::<Result<Vec<_>, _>>()
            .map(Self::OneOf)
    }

    /// The one URI name of a certificate and the model it holds, when the
    /// certificate's names pass. `None` when they do not.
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
                // Every rule is asked, not the first that passes alone: a
                // name that passes a pattern holds its model wherever the
                // pattern stands in the list. A prefix ahead of the
                // pattern would otherwise leave the peer with no model,
                // and its caller with nothing to hold against the model
                // the peer serves.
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
