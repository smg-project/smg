//! Loading distinguishes invalid templates from unsupported features. Parsing tracks
//! transformers' Python exception classes.

use std::fmt;

/// Why loading or reading failed, or why a read template cannot run
/// ([`ResponseTemplate::unsupported`](crate::ResponseTemplate::unsupported)).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// transformers rejects this template too.
    #[error("{scope}: {message}")]
    Invalid { scope: String, message: String },
    /// The reader cannot read a pattern or the parser cannot match transformers' behavior.
    /// transformers may accept the template or reject it for another reason.
    #[error("{scope}: unsupported {feature}")]
    Unsupported { scope: String, feature: Unsupported },
}

/// What a template uses that this crate does not reproduce.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Unsupported {
    /// A regex construct outside the ported subset (listed in the README).
    Regex(String),
    /// transformers can loop if a start anchor or tag pattern matches the empty string,
    /// or if both delimiters of one field can match it.
    EmptyMatch,
    /// `content_args` that transformers only reads while parsing and that
    /// fail there or depend on Python typing.
    ContentArgs(&'static str),
    /// A value transformers stores in two places and then changes in place: a
    /// list default of a repeated field, or one value used twice by a transform.
    SharedValue,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Regex(what) => write!(f, "regex: {what}"),
            Self::EmptyMatch => f.write_str("empty match"),
            Self::ContentArgs(what) => write!(f, "content_args: {what}"),
            Self::SharedValue => f.write_str("shared value"),
        }
    }
}

/// The class of the Python exception transformers raises while parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PyErrorKind {
    Value,
    Key,
    Type,
    Attribute,
    /// JSON nested 512 deep. transformers raises `RecursionError` only near
    /// Python's C recursion limit, about 10,000 deep (see the README).
    Recursion,
}

impl fmt::Display for PyErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Value => "ValueError",
            Self::Key => "KeyError",
            Self::Type => "TypeError",
            Self::Attribute => "AttributeError",
            Self::Recursion => "RecursionError",
        })
    }
}

/// Errors from `ResponseParser` and [`parse_response`](crate::parse_response).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ParseError {
    /// transformers raises this exception while closing a region of `field`.
    #[error("field '{field}': {kind}: {message}")]
    Content {
        field: String,
        kind: PyErrorKind,
        message: String,
    },
    #[error("required response_template fields missing from parsed output: {0:?}")]
    MissingRequired(Vec<String>),
    /// NaN, infinity, integers outside both i64 and u64 or lone surrogates fail the call whose
    /// events or message would carry them and each `finalize` while the message holds them.
    #[error("value not representable in JSON: {0}")]
    Unrepresentable(&'static str),
    /// See [`ResponseTemplate::unsupported`](crate::ResponseTemplate::unsupported).
    #[error("{scope}: unsupported {feature}")]
    Unsupported { scope: String, feature: Unsupported },
}

/// A Python exception raised inside the port, before it is tied to a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PyError(pub(crate) PyErrorKind, pub(crate) String);

impl PyError {
    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self(PyErrorKind::Value, message.into())
    }

    pub(crate) fn in_field(self, field: &str) -> ParseError {
        ParseError::Content {
            field: field.to_owned(),
            kind: self.0,
            message: self.1,
        }
    }
}

pub(crate) type PyResult<T> = Result<T, PyError>;

/// Why JSON cannot hold a value replaced by a placeholder of the same Python type.
pub(crate) type Taint = Option<&'static str>;
