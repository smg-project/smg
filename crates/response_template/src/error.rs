use std::fmt;

/// Why loading or reading failed, or why a read template cannot run
/// ([`ResponseTemplate::unsupported`](crate::ResponseTemplate::unsupported)).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// transformers rejects this template too.
    #[error("{scope}: {message}")]
    Invalid { scope: String, message: String },
    /// The template uses a feature this crate does not reproduce; transformers may accept it or
    /// reject it for another reason.
    #[error("{scope}: unsupported {feature}")]
    Unsupported { scope: String, feature: Unsupported },
}

/// What a template uses that this crate does not reproduce.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Unsupported {
    Regex(String),
    /// transformers can loop if a start anchor or tag pattern matches the empty string,
    /// or if both delimiters of one field can match it.
    EmptyMatch,
    ContentArgs(&'static str),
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
    #[error("field '{field}': {kind}: {message}")]
    Content {
        field: String,
        kind: PyErrorKind,
        message: String,
    },
    #[error("required response_template fields missing from parsed output: {0:?}")]
    MissingRequired(Vec<String>),
    #[error("value not representable in JSON: {0}")]
    Unrepresentable(&'static str),
    #[error("{scope}: unsupported {feature}")]
    Unsupported { scope: String, feature: Unsupported },
}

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

pub(crate) type Taint = Option<&'static str>;
