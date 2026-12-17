//! Stable reasons for refusing to compile a template into a symphony table.

use std::{error::Error, fmt};

/// Logs, metrics and pinned outcomes use [`Construct::code`]. Adding support removes
/// refusals for a construct. Never rename its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Construct {
    /// Inline flags that change what a pattern matches (`(?i)`, `(?m)`, ...).
    InlineFlags,
    /// A backreference (`\1`, `(?P=name)`).
    Backreference,
    /// A lookbehind (`(?<=...)`).
    LookBehind,
    /// A negative lookahead or lookbehind (`(?!...)`, `(?<!...)`).
    NegativeLookAround,
    /// An open consisting of a lookahead would require guessing the region from the start.
    ZeroWidthOpen,
    /// Other lookaheads occur in delimiters, before a tagged value or partway through its end.
    LookAhead,
    /// `^` or `\A` (the `(?:^|<think>)` open of a region the output may start in).
    StartOfText,
    /// `$`, `\Z` or `\z` in a close or at the end of a value, for example.
    EndOfText,
    /// `\B`.
    NotWordBoundary,
    /// Repeating more than a single character, except for a greedy optional group.
    NestedRepeat,
    /// A possessive repeat (`*+`, `++`, `?+`).
    Possessive,
    /// A counted repeat with a bound above 65,535.
    LongRepeat,
    /// A Unicode property or a POSIX class.
    Property,
    /// Other `regex` features include atomic or branch reset groups, conditionals, fuzzy matches,
    /// group calls, verbs, `\K`, `\G`, `\X`, `\R`, `\m` and `\M`.
    OtherRegex,
    /// More than 32 alternatives or an alternation inside a captured group.
    Alternation,
    /// A transform capture, tag key or tag value that is not a single run of a class.
    Capture,
    /// A start anchor pattern that is not a finite set of literals.
    AnchorNotFinite,
    /// After optional whitespace an open must start with a literal. A close must end
    /// with a literal before any optional whitespace.
    NoLiteral,
    /// More than optional whitespace beside a text marker, e.g. `[^<]*`, a required run or capture.
    TextFieldDelimiter,
    /// Delimiter whitespace beside a state that keeps it, e.g. a field with `strip: false`.
    UntrimmedSlack,
    /// Delimiter whitespace can take the start of another marker that moves the same state.
    /// After a marker it can consume that start. Before one it can win by matching earlier.
    SlackBeforeMarker,
    /// The pattern tries a shorter prefix first. The table takes the longest marker.
    AlternativeOrder,
    /// Only content or a field with no place in the message can omit its open.
    ImplicitField,
    /// Two fields that are the same field of a message (`thinking` and `reasoning_content`).
    SharedField,
    /// A text field (the thought, the content) whose content is not `text`.
    TextFieldContent,
    TextFieldTransform,
    /// A text field that repeats, with no `join` or one that is not empty.
    RepeatedTextField,
    /// A default value for the thought, the content or the calls.
    Default,
    /// Tool calls that do not repeat: one region holds every call.
    NonRepeatingCalls,
    /// Tool calls given as a list (`transform_each`).
    TransformEach,
    /// A call transform other than `{"function": {"name": ..., "arguments": "{content}"}}` or an
    /// object that names the call.
    CallTransform,
    /// A transform placeholder with a dotted path (`{content.name}`).
    DottedPath,
    /// Calls need a name and arguments. `text`, `int`, `float` and `bool` are unsupported here.
    CallContent,
    /// JSON arguments for a call named by its open or the template.
    JsonArguments,
    /// A JSON object naming the call, with fallback to text for invalid JSON (`allow_non_json`).
    JsonEnvelope,
    /// JSON written in a dialect (`unquoted_keys`, `string_delims`).
    JsonDialect,
    /// Tagged parameters (`xml-inline`) in a call that the parameters name themselves
    /// (`"function": "{content}"`): the call's name would be a parameter's value.
    TaggedParameters,
    /// Arguments as `key: value` lines (`kv-lines`).
    KeyValueLines,
    /// `merge_duplicates` on tagged parameters.
    MergeDuplicates,
    /// The transform's name is no group the open captures once.
    HeaderName,
    /// An unbounded greedy run of any character in a header or trailer can need the whole output.
    UnboundedHeaderRun,
    /// Two fields whose opens begin with the same marker.
    SharedOpenMarker,
    /// A marker that holds, or runs into, a marker that moves the state it is read in: the table
    /// would read the longer one where the template reads the other.
    MarkerInsideMarker,
    /// The assembled table does not pass the table's own check.
    Table,
    /// A stream needs a readable tag with a literal start, one path through the value, one key
    /// and value capture each, a value end and no unbounded greedy run of any character.
    TagPattern,
    /// With a trailer, a value end must neither read past itself nor end in a literal the
    /// trailer could take. Only the closing marker reveals where the trailer starts.
    EndBeforeTrailer,
    /// A tagged value is one value, so its parser cannot be `xml-inline` or `kv-lines`.
    NestedValueParser,
    /// Open alternatives must share one header and close alternatives one trailer.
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

/// A refusal scoped to `response_template` or `Field 'name'`.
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

    /// The distinct codes, sorted.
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
