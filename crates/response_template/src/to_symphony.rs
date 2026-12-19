//! [`compile`] lowers a template's pattern trees into a symphony [`Format`]. Streaming
//! uses literal markers and state transitions without running regexes. At any chunking,
//! the table matches transformers' whole-text `parse_response(output, prefix=prompt, tools=tools)`,
//! subject to the streaming differences and API policies in the README.
//!
//! - Prompt replay starts after the last turn anchor. Literal anchors and finite literal
//!   patterns retain the order in which the template tries them.
//! - Explicit fields open from the outside and close back into it. Outside text is
//!   implicit `content` or discarded framing. Content and reasoning (`thinking` or
//!   `reasoning_content`) trim unless `strip: false`.
//! - Each delimiter alternative needs a literal marker, first in an open after optional
//!   whitespace or last in a close before it. See [`Construct::SlackBeforeMarker`]
//!   and [`Construct::MarkerInsideMarker`] for conflicts.
//! - Repeating `tool_calls` use [`CallSyntax::Shaped`]. Tagged parameters use [`Transformers`].
//!   A plain JSON envelope supplies `name` and `arguments` and preserves argument text,
//!   including string members that transformers would type by schema.
//!
//! For tagged parameters, [`layout::learn`] tries to infer the structural tag layout
//! from probe conversations rendered by the model's chat template.

pub mod layout;
mod lower;
mod refusal;
mod values;

use std::{
    fmt::Write as _,
    sync::{Arc, LazyLock},
};

use serde_json::Value;
use symphony::{
    shape::{
        self, Arguments, CallShape, Dialect, End, NameSource, Path, ShapeError, Slot, ValueParser,
        HOLD_CAP,
    },
    CallSyntax, Emits, Format, ValueRead,
};

use self::{
    lower::{
        anchor_literals, describe, literals, lower, lower_tag, pattern, split_close, split_open,
        word, Branches, Captures, Item, Tag,
    },
    refusal::Refused,
};
pub use self::{
    refusal::{Construct, Refusal, Refusals},
    values::{Transformers, TRANSFORMERS},
};
use crate::{
    content_parsers::{placeholder, Content, ContentParser},
    py,
    pyre::{Node, Regex},
    response_templates::{Delimiter, ResponseTemplate, ResponseTemplateField, Template},
};

/// Readers compare by identity, so repeated compiles of a template must share one.
fn transformers() -> Arc<dyn ValueRead> {
    static SHARED: LazyLock<Arc<dyn ValueRead>> = LazyLock::new(|| Arc::new(Transformers));
    Arc::clone(&SHARED)
}

/// The summary is one line for logs and pinned outcomes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compiled {
    pub format: Format,
    pub summary: String,
}

/// Pass the texts of the model's end-of-sequence and stop tokens in `stops`.
/// The decoder hides them. The stream ends there, so an outside close that is a stop
/// adds no row. The table marks matching terminals as stops.
/// Compilation collects [`Refusals`] across fields before checking the assembled table.
pub fn compile(template: &ResponseTemplate, stops: &[&str]) -> Result<Compiled, Refusals> {
    let mut compiler = Compiler {
        template: &template.0,
        stops,
        refusals: Vec::new(),
        table: Table::default(),
        slack_after: Vec::new(),
        slack_before: Vec::new(),
    };
    compiler.anchors();
    compiler.outside();
    compiler.fields();
    compiler.defaults();
    if !compiler.refusals.is_empty() {
        return Err(Refusals(compiler.refusals));
    }
    compiler.table.derive();
    let mut refused = compiler.table.hidden_markers();
    refused.extend(compiler.slack_before_markers());
    if !refused.is_empty() {
        return Err(Refusals(
            refused.into_iter().map(|r| r.scoped(TEMPLATE)).collect(),
        ));
    }
    let format = compiler.table.format(stops);
    if let Err(why) = format.validate() {
        return Err(Refusals(vec![
            Refused::new(Construct::Table, why).scoped(TEMPLATE)
        ]));
    }
    let summary = compiler.table.summary(&format);
    Ok(Compiled { format, summary })
}

const TEMPLATE: &str = "response_template";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Content,
    Calls,
    /// A field the message has no place for: its text is dropped.
    Other,
}

impl Kind {
    fn of(name: &str) -> Self {
        match name {
            "thinking" | "reasoning_content" => Self::Reasoning,
            "content" => Self::Content,
            "tool_calls" => Self::Calls,
            _ => Self::Other,
        }
    }
}

fn scope(field: &ResponseTemplateField) -> String {
    format!("Field '{}'", field.name)
}

struct Compiler<'t> {
    template: &'t Template,
    stops: &'t [&'t str],
    refusals: Vec<Refusal>,
    table: Table,
    /// Delimiter whitespace after the marker (destination state, whitespace, scope).
    slack_after: Vec<(usize, Vec<Item>, String)>,
    /// Delimiter whitespace before the marker (source state, whitespace, scope, marker).
    slack_before: Vec<(usize, Vec<Item>, String, String)>,
}

impl Compiler<'_> {
    fn refuse(&mut self, scope: &str, refused: Refused) {
        self.refusals.push(refused.scoped(scope));
    }

    fn refuse_all(&mut self, scope: &str, refused: Vec<Refused>) {
        for one in refused {
            self.refuse(scope, one);
        }
    }

    fn anchors(&mut self) {
        let anchor = &self.template.start_anchor;
        let lowered = match branches(anchor, &Captures::default()) {
            Ok(branches) => branches,
            Err(refused) => return self.refuse_all(TEMPLATE, refused),
        };
        if let Err(refused) = self.table.anchors_from(&lowered) {
            self.refuse(TEMPLATE, refused);
        }
    }

    fn outside(&mut self) {
        let implicit = self.template.implicit.map(|i| &self.template.fields[i]);
        let (emits, framing, trims) = match implicit {
            None => (Emits::Content, true, false),
            Some(field) => match Kind::of(&field.name) {
                Kind::Content => {
                    let ok = self.text_field(field);
                    (Emits::Content, false, ok && field.content.strips())
                }
                Kind::Other => (Emits::Content, true, false),
                Kind::Reasoning | Kind::Calls => {
                    self.refuse(
                        &scope(field),
                        Refused::new(
                            Construct::ImplicitField,
                            format!("the field with no open is {:?}", field.name),
                        ),
                    );
                    (Emits::Content, true, false)
                }
            },
        };
        self.table.state(
            "outside",
            implicit.map(|field| field.name.as_str()),
            emits,
            framing,
            trims,
        );
        if let Some(field) = implicit {
            self.implicit_closes(field);
        }
    }

    /// Streams concatenate repeated text without a separator, so repeats require `"join": ""`.
    fn text_field(&mut self, field: &ResponseTemplateField) -> bool {
        let scope = scope(field);
        let before = self.refusals.len();
        if field.content.parser != ContentParser::Text {
            self.refuse(
                &scope,
                Refused::new(
                    Construct::TextFieldContent,
                    "a text field whose content is not text",
                ),
            );
        }
        if field.transform.is_some() {
            self.refuse(
                &scope,
                Refused::new(Construct::TextFieldTransform, "a transform of a text field"),
            );
        }
        if field.repeats && field.join.as_deref() != Some("") {
            self.refuse(
                &scope,
                Refused::new(Construct::RepeatedTextField, "a text field that repeats"),
            );
        }
        self.refusals.len() == before
    }

    /// A non-stop close needs a self-loop to drop it from content. Framing already drops it.
    fn implicit_closes(&mut self, field: &ResponseTemplateField) {
        let Some(close) = &field.close else {
            return;
        };
        let scope = scope(field);
        let closes = match self.closes(&scope, close, 0) {
            Some(closes) => closes,
            None => return,
        };
        for close in closes {
            if self.stops.contains(&close.as_str()) {
                continue;
            }
            self.table.implicit_close(&close);
        }
    }

    fn fields(&mut self) {
        let mut seen: Vec<(Kind, String)> = Vec::new();
        if let Some(field) = self.template.implicit.map(|i| &self.template.fields[i]) {
            seen.push((Kind::of(&field.name), field.name.clone()));
        }
        for field in self.template.fields.iter().filter(|f| f.open.is_some()) {
            let kind = Kind::of(&field.name);
            if kind != Kind::Other {
                if let Some((_, other)) = seen.iter().find(|(k, _)| *k == kind) {
                    let other = other.clone();
                    self.refuse(
                        &scope(field),
                        Refused::new(
                            Construct::SharedField,
                            format!("{:?} and {other:?} are one field of a message", field.name),
                        ),
                    );
                }
                seen.push((kind, field.name.clone()));
            }
            match kind {
                Kind::Calls => self.calls(field),
                Kind::Reasoning | Kind::Content | Kind::Other => self.text_region(field, kind),
            }
        }
    }

    fn text_region(&mut self, field: &ResponseTemplateField, kind: Kind) {
        let scope = scope(field);
        let (emits, framing, trims) = match kind {
            Kind::Reasoning | Kind::Content => {
                let ok = self.text_field(field);
                let emits = if kind == Kind::Reasoning {
                    Emits::Reasoning
                } else {
                    Emits::Content
                };
                (emits, false, ok && field.content.strips())
            }
            Kind::Calls | Kind::Other => (Emits::Content, true, false),
        };
        let state = self.table.state(
            &field.name,
            Some(field.name.as_str()),
            emits,
            framing,
            trims,
        );
        if let Some(open) = &field.open {
            if let Some(opens) = self.opens(&scope, open, state) {
                self.shared_open_markers(&scope, &opens, state);
            }
        }
        if let Some(close) = &field.close {
            if let Some(closes) = self.closes(&scope, close, state) {
                for marker in closes {
                    let on = self.table.terminal(&marker);
                    self.table.row(state, on, 0);
                }
            }
        }
    }

    fn opens(&mut self, scope: &str, open: &Delimiter, state: usize) -> Option<Vec<String>> {
        if open
            .regex
            .as_ref()
            .is_some_and(|regex| zero_width(&regex.node))
        {
            self.refuse(
                scope,
                Refused::new(
                    Construct::ZeroWidthOpen,
                    "an open that is a lookahead as a whole",
                ),
            );
            return None;
        }
        let branches = match branches(open, &Captures::default()) {
            Ok(branches) => branches,
            Err(refused) => {
                self.refuse_all(scope, refused);
                return None;
            }
        };
        let mut markers = Vec::new();
        for branch in &branches {
            let open = match split_open(branch) {
                Ok(open) => open,
                Err(refused) => {
                    self.refuse(scope, refused);
                    continue;
                }
            };
            if !open.header.iter().all(Item::is_slack) {
                self.refuse(
                    scope,
                    Refused::new(
                        Construct::TextFieldDelimiter,
                        format!(
                            "the open {:?} is followed by more than whitespace",
                            open.marker
                        ),
                    ),
                );
            }
            if self.slack_beside(scope, &open.slack, 0, "before the open") {
                self.slack_before.push((
                    0,
                    open.slack.clone(),
                    scope.to_owned(),
                    open.marker.clone(),
                ));
            }
            if self.slack_beside(scope, &open.header, state, "after the open") {
                self.slack_after
                    .push((state, open.header.clone(), scope.to_owned()));
            }
            markers.push(open.marker);
        }
        self.alternative_order(scope, &markers);
        Some(markers)
    }

    fn closes(&mut self, scope: &str, close: &Delimiter, state: usize) -> Option<Vec<String>> {
        let branches = match branches(close, &Captures::default()) {
            Ok(branches) => branches,
            Err(refused) => {
                self.refuse_all(scope, refused);
                return None;
            }
        };
        let mut markers = Vec::new();
        for branch in &branches {
            let close = match split_close(branch) {
                Ok(close) => close,
                Err(refused) => {
                    self.refuse(scope, refused);
                    continue;
                }
            };
            if !close.trailer.iter().all(Item::is_slack) {
                self.refuse(
                    scope,
                    Refused::new(
                        Construct::TextFieldDelimiter,
                        format!("the close {:?} follows more than whitespace", close.marker),
                    ),
                );
            }
            if self.slack_beside(scope, &close.trailer, state, "before the close") {
                self.slack_before.push((
                    state,
                    close.trailer.clone(),
                    scope.to_owned(),
                    close.marker.clone(),
                ));
            }
            let stop = self.stops.contains(&close.marker.as_str());
            if !stop && self.slack_beside(scope, &close.slack, 0, "after the close") {
                self.slack_after
                    .push((0, close.slack.clone(), scope.to_owned()));
            }
            markers.push(close.marker);
        }
        self.alternative_order(scope, &markers);
        Some(markers)
    }

    /// The adjacent state must trim or drop delimiter whitespace. Returns whether any is present.
    fn slack_beside(&mut self, scope: &str, slack: &[Item], state: usize, place: &str) -> bool {
        let slack: Vec<&Item> = slack.iter().filter(|item| item.is_slack()).collect();
        if slack.is_empty() {
            return false;
        }
        if let Some(name) = self.table.keeps_slack(state) {
            self.refuse(
                scope,
                Refused::new(
                    Construct::UntrimmedSlack,
                    format!("whitespace {place} is taken from {name:?}, which keeps it"),
                ),
            );
        }
        true
    }

    fn alternative_order(&mut self, scope: &str, markers: &[String]) {
        for (at, earlier) in markers.iter().enumerate() {
            if let Some(later) = markers[at + 1..]
                .iter()
                .find(|later| later.len() > earlier.len() && later.starts_with(earlier.as_str()))
            {
                let later = later.clone();
                self.refuse(
                    scope,
                    Refused::new(
                        Construct::AlternativeOrder,
                        format!("{earlier:?} is tried before {later:?}, which it begins"),
                    ),
                );
            }
        }
    }

    /// Each call region has a header after its open marker and, if closed by a marker,
    /// a trailer before it. See [`Construct::CallAlternatives`] and `call_arguments`.
    fn calls(&mut self, field: &ResponseTemplateField) {
        let scope = scope(field);
        if !field.repeats {
            self.refuse(
                &scope,
                Refused::new(
                    Construct::NonRepeatingCalls,
                    "tool calls that do not repeat: one region holds every call",
                ),
            );
        }
        let named = self.call_name(&scope, field);
        let arguments = self.call_arguments(&scope, &field.content, named.as_ref());
        let state = self.table.state(
            &field.name,
            Some(field.name.as_str()),
            Emits::Arguments,
            false,
            false,
        );
        let header = self.call_open(field, named.as_ref(), state);
        let close = self.call_close(field, state);
        let (Some(named), Some((arguments, described, clean)), Some(header), Some(trailer)) =
            (named, arguments, header, close)
        else {
            return;
        };
        let shape = CallShape {
            header: pattern(&header),
            name: match named {
                Named::Literal(name) => NameSource::Literal(name.into()),
                Named::Group(_) => NameSource::Header,
                Named::Envelope => NameSource::Body,
            },
            arguments,
            trailer: pattern(&trailer),
            word: word(),
            hold_cap: u32::try_from(HOLD_CAP).unwrap_or(u32::MAX),
        };
        if let Err(error) = shape.check() {
            if let Some(refused) = shape_refusal(error) {
                self.refuse(&scope, refused);
            }
            return;
        }
        if !clean {
            return;
        }
        self.table
            .call_region(state, shape, &header, &described, &trailer);
    }

    fn call_name(&mut self, scope: &str, field: &ResponseTemplateField) -> Option<Named> {
        if field.transform_each {
            self.refuse(
                scope,
                Refused::new(Construct::TransformEach, "tool calls given as a list"),
            );
            return None;
        }
        match call_transform(field.transform.as_ref()) {
            Ok(named) => Some(named),
            Err(refused) => {
                self.refuse(scope, refused);
                None
            }
        }
    }

    /// Tagged parameters need a name from the open or template. Plain JSON must name the
    /// call without `allow_non_json`. Even a bad name permits further content checks.
    fn call_arguments(
        &mut self,
        scope: &str,
        content: &Content,
        named: Option<&Named>,
    ) -> Option<(Arguments, String, bool)> {
        let (_, _, allow_non_json) = content.json_args();
        let arguments = match (named, content.parser) {
            (Some(Named::Group(_) | Named::Literal(_)), ContentParser::XmlInline) => {
                self.params(scope, content)
            }
            (Some(Named::Envelope), ContentParser::Json) if !allow_non_json => {
                (!content.json_dialect()).then(envelope)
            }
            (Some(named), parser) => {
                self.refuse(scope, unlowered(parser, named));
                None
            }
            (None, _) => None,
        };
        if content.parser == ContentParser::Json && content.json_dialect() {
            self.refuse(
                scope,
                Refused::new(
                    Construct::JsonDialect,
                    "JSON with unquoted keys or its own string delimiters",
                ),
            );
        }
        if content.parser == ContentParser::XmlInline && content.merges_duplicates() {
            self.refuse(
                scope,
                Refused::new(Construct::MergeDuplicates, "merge_duplicates"),
            );
        }
        arguments
    }

    /// `xml-inline` follows `finditer`. A single path through the value can have several ends,
    /// each split into consumed text and optional final lookahead (e.g. the next tag).
    /// Keep partial results for shape checks. Only a clean result can build a call.
    fn params(&mut self, scope: &str, content: &Content) -> Option<(Arguments, String, bool)> {
        let values = match value_parser(content.value_parser()) {
            Ok(values) => Some(values),
            Err(refused) => {
                self.refuse(scope, refused);
                None
            }
        };
        let (regex, key, value) = self.tag_groups(scope, content)?;
        let captures = Captures(vec![(key, Slot::Key), (value, Slot::Value)]);
        let (tag, refused) = lower_tag(regex, &captures, value);
        let mut clean = refused.is_empty() && values.is_some();
        self.refuse_all(scope, refused);
        let tag = tag?;
        let mut refuse = |detail: String| {
            self.refuse(scope, Refused::new(Construct::TagPattern, detail));
            clean = false;
        };
        if !matches!(tag.tag.first(), Some(Item::Lit(_))) {
            refuse("a tag that does not begin with literal text".to_owned());
        }
        if let Err(error) = pattern(&tag.tag).check() {
            refuse(format!("the tag: {error}"));
        }
        let ends: Vec<End> = tag
            .ends
            .iter()
            .map(|end| End {
                consume: pattern(&end.consume),
                ahead: pattern(&end.ahead),
            })
            .collect();
        for (index, end) in ends.iter().enumerate() {
            if let Err(error) = end.check() {
                refuse(format!("value's end {index}: {error}"));
            }
        }
        let (values, parser) = values.unwrap_or((ValueParser::Raw, String::new()));
        let described = describe_params(&tag, &parser);
        let arguments = Arguments::Params {
            tag: pattern(&tag.tag),
            ends: ends.into(),
            values,
        };
        Some((arguments, described, clean))
    }

    fn tag_groups<'c>(
        &mut self,
        scope: &str,
        content: &'c Content,
    ) -> Option<(&'c Regex, usize, usize)> {
        let Some(regex) = content.tag_regex() else {
            self.refuse(
                scope,
                Refused::new(
                    Construct::TagPattern,
                    "no tag pattern that this crate's reader runs",
                ),
            );
            return None;
        };
        let group = |name: &str| {
            regex
                .names
                .iter()
                .find(|(named, _)| named == name)
                .map(|(_, number)| *number)
        };
        let (Some(key), Some(value)) = (group("key"), group("value")) else {
            self.refuse(
                scope,
                Refused::new(
                    Construct::TagPattern,
                    "a tag pattern without a key group or a value group",
                ),
            );
            return None;
        };
        Some((regex, key, value))
    }

    /// When the transform names a group, the header must capture the tool name there.
    fn call_open(
        &mut self,
        field: &ResponseTemplateField,
        named: Option<&Named>,
        state: usize,
    ) -> Option<Vec<Item>> {
        let scope = scope(field);
        let open = field.open.as_ref()?;
        let captures = self.name_capture(&scope, named, open);
        let branches = match branches(open, &captures) {
            Ok(branches) => branches,
            Err(refused) => {
                self.refuse_all(&scope, refused);
                return None;
            }
        };
        let mut header: Option<Vec<Item>> = None;
        let mut markers = Vec::new();
        for branch in &branches {
            let open = match split_open(branch) {
                Ok(open) => open,
                Err(refused) => {
                    self.refuse(&scope, refused);
                    continue;
                }
            };
            if let Err(error) = pattern(&open.header).check() {
                self.refuse(
                    &scope,
                    Refused::new(
                        Construct::UnboundedHeaderRun,
                        format!("the header after {:?}: {error}", open.marker),
                    ),
                );
            }
            if self.slack_beside(&scope, &open.slack, 0, "before the open") {
                self.slack_before
                    .push((0, open.slack.clone(), scope.clone(), open.marker.clone()));
            }
            match &header {
                None => header = Some(open.header.clone()),
                Some(first) if *first != open.header => self.refuse(
                    &scope,
                    Refused::new(
                        Construct::CallAlternatives,
                        format!(
                            "the open {:?} is followed by another header than the first",
                            open.marker
                        ),
                    ),
                ),
                Some(_) => {}
            }
            markers.push(open.marker);
        }
        self.alternative_order(&scope, &markers);
        self.shared_open_markers(&scope, &markers, state);
        header
    }

    /// A name taken from a group requires the open pattern to capture it exactly once.
    fn name_capture(&mut self, scope: &str, named: Option<&Named>, open: &Delimiter) -> Captures {
        match (named, open.regex.as_ref()) {
            (Some(Named::Group(group)), Some(regex)) => {
                let numbers: Vec<usize> = regex
                    .names
                    .iter()
                    .filter(|(name, _)| name == group)
                    .map(|(_, number)| *number)
                    .collect();
                match numbers.as_slice() {
                    [number] => Captures(vec![(*number, Slot::Name)]),
                    _ => {
                        self.refuse(
                            scope,
                            Refused::new(
                                Construct::HeaderName,
                                format!("the name {group:?} is no group the open captures once"),
                            ),
                        );
                        Captures::default()
                    }
                }
            }
            (Some(Named::Group(group)), None) => {
                self.refuse(
                    scope,
                    Refused::new(
                        Construct::HeaderName,
                        format!("the name {group:?} is no group of a literal open"),
                    ),
                );
                Captures::default()
            }
            _ => Captures::default(),
        }
    }

    /// One marker cannot lead from the outside to two different states.
    fn shared_open_markers(&mut self, scope: &str, markers: &[String], state: usize) {
        for marker in markers {
            if let Some(other) = self.table.open(marker, state) {
                self.refuse(
                    scope,
                    Refused::new(
                        Construct::SharedOpenMarker,
                        format!("the open {marker:?} also opens {other:?}"),
                    ),
                );
            }
        }
    }

    /// Without a close the call extends to the end of the output.
    fn call_close(&mut self, field: &ResponseTemplateField, state: usize) -> Option<Vec<Item>> {
        let scope = scope(field);
        let Some(close) = &field.close else {
            return Some(Vec::new());
        };
        let branches = match branches(close, &Captures::default()) {
            Ok(branches) => branches,
            Err(refused) => {
                self.refuse_all(&scope, refused);
                return None;
            }
        };
        let mut trailer: Option<Vec<Item>> = None;
        let mut markers = Vec::new();
        for branch in &branches {
            let close = match split_close(branch) {
                Ok(close) => close,
                Err(refused) => {
                    self.refuse(&scope, refused);
                    continue;
                }
            };
            if let Err(error) = pattern(&close.trailer).check() {
                self.refuse(
                    &scope,
                    Refused::new(
                        Construct::UnboundedHeaderRun,
                        format!("the trailer before {:?}: {error}", close.marker),
                    ),
                );
            }
            let stop = self.stops.contains(&close.marker.as_str());
            if !stop && self.slack_beside(&scope, &close.slack, 0, "after the close") {
                self.slack_after
                    .push((0, close.slack.clone(), scope.clone()));
            }
            match &trailer {
                None => trailer = Some(close.trailer.clone()),
                Some(first) if *first != close.trailer => self.refuse(
                    &scope,
                    Refused::new(
                        Construct::CallAlternatives,
                        format!(
                            "the close {:?} follows another trailer than the first",
                            close.marker
                        ),
                    ),
                ),
                Some(_) => {}
            }
            markers.push(close.marker);
        }
        self.alternative_order(&scope, &markers);
        for marker in &markers {
            let on = self.table.terminal(marker);
            self.table.row(state, on, 0);
        }
        Some(trailer.unwrap_or_default())
    }

    /// transformers can supply nonempty reasoning, content or calls even without a matching
    /// field. The stream omits those defaults.
    fn defaults(&mut self) {
        for (key, value) in &self.template.defaults {
            if key == "role" || is_empty(value) {
                continue;
            }
            if Kind::of(key) != Kind::Other {
                self.refuse(
                    TEMPLATE,
                    Refused::new(Construct::Default, format!("a default for {key:?}")),
                );
            }
        }
    }

    fn slack_before_markers(&self) -> Vec<Refused> {
        let after = self
            .slack_after
            .iter()
            .map(|(state, slack, scope)| (*state, slack.as_slice(), scope.as_str(), None));
        let before = self.slack_before.iter().map(|(state, slack, scope, own)| {
            (*state, slack.as_slice(), scope.as_str(), Some(own.as_str()))
        });
        self.table.slack_before_markers(after.chain(before))
    }
}

fn branches(delimiter: &Delimiter, captures: &Captures) -> Result<Branches, Vec<Refused>> {
    match &delimiter.regex {
        Some(regex) => lower(regex, captures),
        None => Ok(literals(&delimiter.texts)),
    }
}

/// Python's `_is_empty` in `finalize`: `None`, or an empty list, dict or str.
fn is_empty(value: &Value) -> bool {
    matches!(value, Value::Null)
        || matches!(value, Value::String(_) | Value::Array(_) | Value::Object(_))
            && !py::truthy(value)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Named {
    /// A group the open captures.
    Group(String),
    /// The template's own text.
    Literal(String),
    /// The arguments' own object (`"function": "{content}"`).
    Envelope,
}

fn envelope() -> (Arguments, String, bool) {
    let arguments = Arguments::Envelope {
        dialect: Dialect::default(),
        name: Path::new(["name"]),
        arguments: Path::new(["arguments"]),
    };
    (arguments, "envelope".to_owned(), true)
}

fn unlowered(parser: ContentParser, named: &Named) -> Refused {
    match (parser, named) {
        (ContentParser::Json, Named::Envelope) => Refused::new(
            Construct::JsonEnvelope,
            "a call as one JSON object, kept as text where it is not JSON",
        ),
        (ContentParser::Json, Named::Group(_) | Named::Literal(_)) => Refused::new(
            Construct::JsonArguments,
            "a call named by its open or the template, its arguments JSON",
        ),
        (ContentParser::XmlInline, _) => Refused::new(
            Construct::TaggedParameters,
            "tagged parameters that name the call themselves",
        ),
        (ContentParser::KvLines, _) => {
            Refused::new(Construct::KeyValueLines, "arguments as key-value lines")
        }
        (
            ContentParser::Text | ContentParser::Int | ContentParser::Float | ContentParser::Bool,
            _,
        ) => Refused::new(
            Construct::CallContent,
            "tool calls whose content is a text or a number: a call needs a name and arguments",
        ),
    }
}

fn describe_params(tag: &Tag, parser: &str) -> String {
    let described_ends: Vec<String> = tag
        .ends
        .iter()
        .map(|end| {
            let mut way = describe(&end.consume);
            if !end.ahead.is_empty() {
                let _ = write!(way, " (?={})", describe(&end.ahead));
            }
            format!("[{}]", way.trim_start())
        })
        .collect();
    format!(
        "params [{}] ends [{}] values {parser}",
        describe(&tag.tag),
        described_ends.join(" ")
    )
}

/// Without a `value_parser`, keep the raw text.
fn value_parser(content: Option<&Content>) -> Result<(ValueParser, String), Refused> {
    let Some(content) = content else {
        return Ok((ValueParser::Raw, "raw".to_owned()));
    };
    let strip = content.strips();
    let stripped = |name: &str| {
        if strip {
            name.to_owned()
        } else {
            format!("{name}(strip: false)")
        }
    };
    Ok(match content.parser {
        ContentParser::Text => (ValueParser::Text { strip }, stripped("text")),
        ContentParser::Int => (ValueParser::Int, "int".to_owned()),
        ContentParser::Float => (ValueParser::Float, "float".to_owned()),
        ContentParser::Bool => (ValueParser::Bool { strip }, stripped("bool")),
        ContentParser::Json => {
            let (bare_keys, delims, allow_non_json) = content.json_args();
            let mut args = Vec::new();
            if bare_keys {
                args.push("unquoted keys".to_owned());
            }
            if !delims.is_empty() {
                args.push(format!("string delims {delims:?}"));
            }
            if allow_non_json {
                args.push("allow_non_json".to_owned());
            }
            if !strip {
                args.push("strip: false".to_owned());
            }
            let described = if args.is_empty() {
                "json".to_owned()
            } else {
                format!("json({})", args.join(", "))
            };
            let parser = ValueParser::Json {
                dialect: Dialect {
                    bare_keys,
                    string_delims: delims
                        .iter()
                        .map(|(open, close)| (open.as_str().into(), close.as_str().into()))
                        .collect(),
                },
                allow_non_json,
                strip,
            };
            (parser, described)
        }
        ContentParser::XmlInline | ContentParser::KvLines => {
            return Err(Refused::new(
                Construct::NestedValueParser,
                "a value parser that is itself structured",
            ))
        }
    })
}

/// Individual parts already report pattern and trigger errors. With a trailer,
/// a lookahead or final run, `\b` or optional literal can read past a value's end.
fn shape_refusal(error: ShapeError) -> Option<Refused> {
    let construct = match &error {
        ShapeError::Pattern { .. } | ShapeError::NoTrigger => return None,
        ShapeError::NoName => Construct::HeaderName,
        ShapeError::ReadsPastTheText(_) | ShapeError::TrailerReadsTheEnd(_) => {
            Construct::EndBeforeTrailer
        }
        ShapeError::Capture { .. } | ShapeError::Uncaptured(_) | ShapeError::NoEnds => {
            Construct::TagPattern
        }
        ShapeError::NoEnvelope
        | ShapeError::NamedTwice
        | ShapeError::Dialect
        | ShapeError::EnvelopePath(_) => Construct::Table,
    };
    Some(Refused::new(
        construct,
        format!("the call's shape: {error}"),
    ))
}

/// Ignore extra keys such as `"type": "function"` that have no place in the API call.
fn call_transform(transform: Option<&Value>) -> Result<Named, Refused> {
    let refuse = |detail: &str| Err(Refused::new(Construct::CallTransform, detail));
    let Some(Value::Object(transform)) = transform else {
        return refuse("tool calls with no transform, or one that is not an object");
    };
    match transform.get("function") {
        Some(Value::String(content)) if placeholder(content) == Some("content") => {
            Ok(Named::Envelope)
        }
        Some(Value::Object(function)) => {
            let arguments = function.get("arguments").and_then(Value::as_str);
            match arguments.and_then(placeholder) {
                Some("content") => {}
                Some(path) if path.contains('.') => {
                    return Err(Refused::new(
                        Construct::DottedPath,
                        format!("the arguments at {{{path}}}"),
                    ))
                }
                _ => return refuse("arguments that are not the content"),
            }
            match function.get("name") {
                Some(Value::String(name)) => match placeholder(name) {
                    Some(path) if path.contains('.') => Err(Refused::new(
                        Construct::DottedPath,
                        format!("the name at {{{path}}}"),
                    )),
                    Some(group) => Ok(Named::Group(group.to_owned())),
                    None => Ok(Named::Literal(name.clone())),
                },
                _ => refuse("a call with no name"),
            }
        }
        Some(Value::String(content)) => match placeholder(content) {
            Some(path) if path.contains('.') => Err(Refused::new(
                Construct::DottedPath,
                format!("the call at {{{path}}}"),
            )),
            _ => refuse("a function that is not the content"),
        },
        _ => refuse("a transform with no function"),
    }
}

#[derive(Clone, Debug)]
struct State {
    name: String,
    field: Option<String>,
    emits: Emits,
    framing: bool,
    trims: bool,
}

struct Calls {
    state: usize,
    shape: CallShape,
    summary: String,
}

/// Rows are `(from, marker, to)` indices.
#[derive(Default)]
struct Table {
    terminals: Vec<String>,
    states: Vec<State>,
    rows: Vec<(usize, usize, usize)>,
    anchors: Vec<String>,
    calls: Option<Calls>,
}

#[cfg(test)]
thread_local! {
    /// The rows the lowering was handed to read, the rows of one state at a time: for a test
    /// to count.
    static ROWS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Table {
    fn terminal(&mut self, text: &str) -> usize {
        match self.terminals.iter().position(|t| t == text) {
            Some(index) => index,
            None => {
                self.terminals.push(text.to_owned());
                self.terminals.len() - 1
            }
        }
    }

    /// Adds the state named `index:label` and returns its index.
    fn state(
        &mut self,
        label: &str,
        field: Option<&str>,
        emits: Emits,
        framing: bool,
        trims: bool,
    ) -> usize {
        let index = self.states.len();
        self.states.push(State {
            name: format!("{index}:{label}"),
            field: field.map(str::to_owned),
            emits,
            framing,
            trims,
        });
        index
    }

    fn anchors_from(&mut self, lowered: &Branches) -> Result<(), Refused> {
        self.anchors = anchor_literals(lowered)?;
        Ok(())
    }

    /// The rows of each state, in their order: the marker and where it moves.
    fn by_state(&self) -> Vec<Vec<(usize, usize)>> {
        let mut out = vec![Vec::new(); self.states.len()];
        for &(from, on, to) in &self.rows {
            if from >= out.len() {
                out.resize(from + 1, Vec::new());
            }
            out[from].push((on, to));
        }
        out
    }

    fn rows_of(rows: &[Vec<(usize, usize)>], state: usize) -> &[(usize, usize)] {
        let rows = rows.get(state).map_or(&[][..], Vec::as_slice);
        #[cfg(test)]
        ROWS_READ.with(|read| read.set(read.get() + rows.len()));
        rows
    }

    fn next(&self, from: usize, on: usize) -> Option<usize> {
        self.rows
            .iter()
            .find(|&&(f, o, _)| f == from && o == on)
            .map(|&(_, _, to)| to)
    }

    /// Keep the first row for `(from, on)`. In transformers an open wins a tie with
    /// a close. Return the existing destination only if it differs from `to`.
    fn row(&mut self, from: usize, on: usize, to: usize) -> Option<usize> {
        match self.next(from, on) {
            Some(existing) => (existing != to).then_some(existing),
            None => {
                self.rows.push((from, on, to));
                None
            }
        }
    }

    fn implicit_close(&mut self, marker: &str) {
        let on = self.terminal(marker);
        if !self.states[0].framing {
            self.row(0, on, 0);
        }
    }

    /// Returns the field `marker` already opens from the outside, if that is not `state`.
    fn open(&mut self, marker: &str, state: usize) -> Option<String> {
        let on = self.terminal(marker);
        let to = self.row(0, on, state)?;
        Some(self.states[to].field.clone().unwrap_or_default())
    }

    /// The field of `state` if it keeps whitespace: it neither trims nor frames.
    fn keeps_slack(&self, state: usize) -> Option<String> {
        let kept = &self.states[state];
        (!kept.trims && !kept.framing).then(|| {
            kept.field
                .clone()
                .unwrap_or_else(|| "the outside".to_owned())
        })
    }

    /// For a marker without a direct row, try the transitions of its parts.
    /// transformers resumes matching immediately after the first part.
    fn derive(&mut self) {
        let direct = self.by_state();
        for from in 0..self.states.len() {
            for on in 0..self.terminals.len() {
                if Self::rows_of(&direct, from).iter().any(|&(o, _)| o == on) {
                    continue;
                }
                if let Some(to) = self.walk(&direct, from, &self.terminals[on]) {
                    self.rows.push((from, on, to));
                }
            }
        }
    }

    /// Take at least one transition, longest matching marker first. A leftover suffix
    /// is safe only in framing and only if no marker that moves that state can start in it.
    fn walk(&self, direct: &[Vec<(usize, usize)>], from: usize, text: &str) -> Option<usize> {
        let (mut state, mut rest, mut steps) = (from, text, 0);
        loop {
            if rest.is_empty() {
                return (steps > 0).then_some(state);
            }
            let rows = Self::rows_of(direct, state);
            let step = rows
                .iter()
                .filter(|&&(on, _)| rest.starts_with(self.terminals[on].as_str()))
                .max_by_key(|&&(on, _)| self.terminals[on].len());
            match step {
                Some(&(on, to)) => {
                    rest = &rest[self.terminals[on].len()..];
                    state = to;
                    steps += 1;
                }
                None => {
                    if steps == 0 || !self.states[state].framing {
                        return None;
                    }
                    let read = rows
                        .iter()
                        .any(|&(on, _)| runs_into(rest, &self.terminals[on], 0));
                    return (!read).then_some(state);
                }
            }
        }
    }

    /// The scanner takes the longest marker at the earliest position regardless of state.
    /// A marker without a row becomes text and could hide a transition within or across it.
    fn hidden_markers(&self) -> Vec<Refused> {
        let mut out = Vec::new();
        let rows = self.by_state();
        for from in 0..self.states.len() {
            let moving: Vec<&str> = Self::rows_of(&rows, from)
                .iter()
                .map(|&(on, _)| self.terminals[on].as_str())
                .collect();
            for (on, text) in self.terminals.iter().enumerate() {
                if Self::rows_of(&rows, from).iter().any(|&(o, _)| o == on) {
                    continue;
                }
                let hides = moving.iter().find(|marker| {
                    (text.len() > marker.len() && text.starts_with(**marker))
                        || runs_into(text, marker, 1)
                });
                if let Some(marker) = hides {
                    out.push(Refused::new(
                        Construct::MarkerInsideMarker,
                        format!(
                            "in {:?}, the marker {text:?} hides {marker:?}, which moves it",
                            self.states[from].name
                        ),
                    ));
                }
            }
        }
        out
    }

    /// See [`Construct::SlackBeforeMarker`]. Check the adjacent state's transitions,
    /// excluding the delimiter's own marker when checking leading whitespace.
    fn slack_before_markers<'a>(
        &self,
        delimiters: impl Iterator<Item = (usize, &'a [Item], &'a str, Option<&'a str>)>,
    ) -> Vec<Refused> {
        let mut out = Vec::new();
        let rows = self.by_state();
        for (state, slack, scope, own) in delimiters {
            for &(on, _) in Self::rows_of(&rows, state) {
                let marker = self.terminals[on].as_str();
                if own == Some(marker) {
                    continue;
                }
                let Some(first) = marker.chars().next() else {
                    continue;
                };
                if slack.iter().any(|item| item.takes(first)) {
                    let place = match own {
                        Some(own) => format!("before {own:?}"),
                        None => "after a marker".to_owned(),
                    };
                    out.push(Refused::new(
                        Construct::SlackBeforeMarker,
                        format!("{scope}: whitespace {place} can take the start of {marker:?}"),
                    ));
                }
            }
        }
        out
    }

    fn format(&self, stops: &[&str]) -> Format {
        let mut format = Format::new("response_template").reads_values_with(transformers());
        for text in &self.terminals {
            format = format.terminal(text, text);
        }
        for state in &self.states {
            format = format.state(&state.name, state.emits);
        }
        for &(from, on, to) in &self.rows {
            format = format.transition(
                &self.states[from].name,
                &self.terminals[on],
                &self.states[to].name,
            );
        }
        for state in &self.states {
            if state.framing {
                format = format.framing(&state.name);
            }
            if state.trims {
                format = format.trims(&state.name);
            } else if state.emits == Emits::Content && !state.framing {
                // A `strip: false` field: the reader keeps whitespace alone as its value.
                format = format.keeps(&state.name);
            }
        }
        for anchor in &self.anchors {
            format = format.turn_anchor(anchor);
        }
        if let Some(calls) = &self.calls {
            // A stop closes any open call as transformers does at end of text, even without
            // a matching close. A length cutoff leaves it cut.
            format = format
                .calls(CallSyntax::Shaped(shape::intern(calls.shape.clone())))
                .closes_at_stop(&self.states[calls.state].name);
        }
        format.stop_tokens(stops.iter().copied())
    }

    /// The call region in `state`, summarized by its header, its arguments and its trailer.
    fn call_region(
        &mut self,
        state: usize,
        shape: CallShape,
        header: &[Item],
        arguments: &str,
        trailer: &[Item],
    ) {
        let mut summary = format!("header [{}] {arguments}", describe(header));
        if !trailer.is_empty() {
            let _ = write!(summary, " trailer [{}]", describe(trailer));
        }
        self.calls = Some(Calls {
            state,
            shape,
            summary,
        });
    }

    fn summary(&self, format: &Format) -> String {
        let mut out = format!("anchors {:?}", self.anchors);
        for (index, state) in self.states.iter().enumerate() {
            let markers = |into: bool| -> Vec<&str> {
                self.rows
                    .iter()
                    .filter(|&&(from, _, to)| {
                        from != to && if into { to == index } else { from == index }
                    })
                    .map(|&(_, on, _)| self.terminals[on].as_str())
                    .collect()
            };
            let emits = match state.emits {
                Emits::Content => "content",
                Emits::Reasoning => "reasoning",
                Emits::Arguments => "calls",
                Emits::Wrapper => "wrapper",
            };
            let _ = write!(out, "; {} {emits}", state.name);
            if state.framing {
                out.push_str(" framing");
            }
            if state.trims {
                out.push_str(" trimmed");
            }
            if index > 0 {
                let _ = write!(out, " in {:?} out {:?}", markers(true), markers(false));
            }
            if let Some(calls) = self.calls.as_ref().filter(|calls| calls.state == index) {
                let _ = write!(out, " {}", calls.summary);
            }
            let dropped: Vec<&str> = self
                .rows
                .iter()
                .filter(|&&(from, _, to)| from == index && to == index)
                .map(|&(_, on, _)| self.terminals[on].as_str())
                .collect();
            if !dropped.is_empty() {
                let _ = write!(out, " drops {dropped:?}");
            }
        }
        let stops: Vec<&str> = self
            .terminals
            .iter()
            .map(String::as_str)
            .filter(|text| format.is_stop_token(text))
            .collect();
        if !stops.is_empty() {
            let _ = write!(out, "; stop tokens {stops:?}");
        }
        out
    }
}

fn zero_width(node: &Node) -> bool {
    match node {
        Node::Around {
            behind: false,
            negated: false,
            ..
        } => true,
        Node::Group(None, inner) => zero_width(inner),
        Node::Cat(nodes) => matches!(nodes.as_slice(), [only] if zero_width(only)),
        _ => false,
    }
}

/// `from` counts characters. A marker may extend past the end of `text`.
fn runs_into(text: &str, marker: &str, from: usize) -> bool {
    text.char_indices().skip(from).any(|(at, _)| {
        let rest = &text[at..];
        rest.starts_with(marker) || (rest.len() < marker.len() && marker.starts_with(rest))
    })
}

#[cfg(test)]
#[path = "../tests/unit/to_symphony/tests.rs"]
mod tests;
