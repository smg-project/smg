use std::{error::Error, fmt};

/// Logs, metrics and pinned outcomes use [`Construct::code`]; never rename its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Construct {
    InlineFlags,
    Backreference,
    LookBehind,
    NegativeLookAround,
    ZeroWidthOpen,
    LookAhead,
    StartOfText,
    EndOfText,
    NotWordBoundary,
    NestedRepeat,
    Possessive,
    LongRepeat,
    Property,
    OtherRegex,
    Alternation,
    Capture,
    AnchorNotFinite,
    NoLiteral,
    TextFieldDelimiter,
    UntrimmedSlack,
    SlackBeforeMarker,
    AlternativeOrder,
    ImplicitField,
    SharedField,
    TextFieldContent,
    TextFieldTransform,
    RepeatedTextField,
    Default,
    NonRepeatingCalls,
    TransformEach,
    CallTransform,
    DottedPath,
    CallContent,
    JsonArguments,
    JsonEnvelope,
    JsonDialect,
    TaggedParameters,
    KeyValueLines,
    MergeDuplicates,
    HeaderName,
    UnboundedHeaderRun,
    SharedOpenMarker,
    MarkerInsideMarker,
    Table,
    TagPattern,
    EndBeforeTrailer,
    NestedValueParser,
    CallAlternatives,
}

impl Construct {
    /// The stable code: the variant's name.
    pub fn code(self) -> &'static str {
        match self {
            Self::InlineFlags => "InlineFlags",
            Self::Backreference => "Backreference",
            Self::LookBehind => "LookBehind",
            Self::NegativeLookAround => "NegativeLookAround",
            Self::ZeroWidthOpen => "ZeroWidthOpen",
            Self::LookAhead => "LookAhead",
            Self::StartOfText => "StartOfText",
            Self::EndOfText => "EndOfText",
            Self::NotWordBoundary => "NotWordBoundary",
            Self::NestedRepeat => "NestedRepeat",
            Self::Possessive => "Possessive",
            Self::LongRepeat => "LongRepeat",
            Self::Property => "Property",
            Self::OtherRegex => "OtherRegex",
            Self::Alternation => "Alternation",
            Self::Capture => "Capture",
            Self::AnchorNotFinite => "AnchorNotFinite",
            Self::NoLiteral => "NoLiteral",
            Self::TextFieldDelimiter => "TextFieldDelimiter",
            Self::UntrimmedSlack => "UntrimmedSlack",
            Self::SlackBeforeMarker => "SlackBeforeMarker",
            Self::AlternativeOrder => "AlternativeOrder",
            Self::ImplicitField => "ImplicitField",
            Self::SharedField => "SharedField",
            Self::TextFieldContent => "TextFieldContent",
            Self::TextFieldTransform => "TextFieldTransform",
            Self::RepeatedTextField => "RepeatedTextField",
            Self::Default => "Default",
            Self::NonRepeatingCalls => "NonRepeatingCalls",
            Self::TransformEach => "TransformEach",
            Self::CallTransform => "CallTransform",
            Self::DottedPath => "DottedPath",
            Self::CallContent => "CallContent",
            Self::JsonArguments => "JsonArguments",
            Self::JsonEnvelope => "JsonEnvelope",
            Self::JsonDialect => "JsonDialect",
            Self::TaggedParameters => "TaggedParameters",
            Self::KeyValueLines => "KeyValueLines",
            Self::MergeDuplicates => "MergeDuplicates",
            Self::HeaderName => "HeaderName",
            Self::UnboundedHeaderRun => "UnboundedHeaderRun",
            Self::SharedOpenMarker => "SharedOpenMarker",
            Self::MarkerInsideMarker => "MarkerInsideMarker",
            Self::Table => "Table",
            Self::TagPattern => "TagPattern",
            Self::EndBeforeTrailer => "EndBeforeTrailer",
            Self::NestedValueParser => "NestedValueParser",
            Self::CallAlternatives => "CallAlternatives",
        }
    }
}

impl fmt::Display for Construct {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.code())
    }
}

/// A construct of the template that the compile cannot carry, scoped to `response_template` or
/// `Field 'name'`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{scope}: {construct}: {detail}")]
pub struct Refusal {
    pub scope: String,
    pub construct: Construct,
    pub detail: String,
}

/// Displays the first refusal. See [`Refusals::refusals`] for the full list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusals(pub(super) Vec<Refusal>);

impl Refusals {
    /// Every refusal, in the order the compile met them.
    pub fn refusals(&self) -> &[Refusal] {
        &self.0
    }

    /// The distinct constructs refused, sorted.
    pub fn constructs(&self) -> Vec<Construct> {
        let mut codes: Vec<Construct> = self.0.iter().map(|refusal| refusal.construct).collect();
        codes.sort_unstable();
        codes.dedup();
        codes
    }
}

impl fmt::Display for Refusals {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.first() {
            Some(first) => first.fmt(formatter),
            None => formatter.write_str("no refusal"),
        }
    }
}

impl Error for Refusals {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Refused(pub(super) Construct, pub(super) String);

impl Refused {
    pub(super) fn new(construct: Construct, detail: impl Into<String>) -> Self {
        Self(construct, detail.into())
    }

    pub(super) fn scoped(self, scope: &str) -> Refusal {
        Refusal {
            scope: scope.to_owned(),
            construct: self.0,
            detail: self.1,
        }
    }
}
