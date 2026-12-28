//! How a chat template writes a table's turn where the response template's patterns leave the text
//! open; a structural tag must write the spelling the chat template renders.

use super::{
    Arguments, Atom, CallShape, Class, Match, Matcher, NameSource, Pattern, Slot, Verdict,
};
use crate::format::{CallSyntax, Emits, Format};

/// A text as the template writes it, with the places where a call's name, a parameter's key and its
/// value stand.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Written(pub Box<[Segment]>);

/// One segment of a [`Written`] text.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    Lit(Box<str>),
    Slot(Slot),
    /// The call's index (Kimi K2's `functions.NAME:N`), which no request knows ahead; a tag writes
    /// any run of digits there, and a written-out text reads `0`.
    Index,
}

const INDEX_SAMPLE: &str = "0";
/// A second index the check reads the header with: two digits, since the tag writes any run of
/// digits and a pattern that reads one digit alone would pass `INDEX_SAMPLE` but not the tag.
const INDEX_SAMPLE_LONG: &str = "10";

impl Written {
    /// A text with no place in it.
    pub fn literal(text: &str) -> Self {
        if text.is_empty() {
            return Self::default();
        }
        Self([Segment::Lit(text.into())].into())
    }

    fn places(&self, slot: Slot) -> usize {
        self.0
            .iter()
            .filter(|segment| **segment == Segment::Slot(slot))
            .count()
    }

    fn indexes(&self) -> usize {
        self.0
            .iter()
            .filter(|segment| **segment == Segment::Index)
            .count()
    }

    pub(crate) fn around_the_value(&self, name: &str, key: &str) -> (String, String) {
        let (mut before, mut after) = (String::new(), String::new());
        let mut out = &mut before;
        for segment in &*self.0 {
            match segment {
                Segment::Lit(text) => out.push_str(text),
                Segment::Slot(Slot::Name) => out.push_str(name),
                Segment::Slot(Slot::Key) => out.push_str(key),
                Segment::Slot(Slot::Value) => out = &mut after,
                Segment::Index => out.push_str(INDEX_SAMPLE),
            }
        }
        (before, after)
    }

    pub(crate) fn around_the_index(&self, name: &str) -> (String, Option<String>) {
        let (mut before, mut after) = (String::new(), None);
        for segment in &*self.0 {
            let out = after.as_mut().unwrap_or(&mut before);
            match segment {
                Segment::Lit(text) => out.push_str(text),
                Segment::Slot(Slot::Name) => out.push_str(name),
                Segment::Slot(Slot::Key | Slot::Value) => {}
                Segment::Index => after = Some(String::new()),
            }
        }
        (before, after)
    }

    fn filled(
        &self,
        name: &str,
        key: &str,
        value: &str,
        index: &str,
    ) -> (String, [Option<(usize, usize)>; 3]) {
        let mut text = String::new();
        let mut spans = [None; 3];
        for segment in &*self.0 {
            let (slot, written) = match segment {
                Segment::Lit(lit) => {
                    text.push_str(lit);
                    continue;
                }
                Segment::Index => {
                    text.push_str(index);
                    continue;
                }
                Segment::Slot(slot) => match slot {
                    Slot::Name => (0, name),
                    Slot::Key => (1, key),
                    Slot::Value => (2, value),
                },
            };
            spans[slot] = Some((text.len(), text.len() + written.len()));
            text.push_str(written);
        }
        (text, spans)
    }
}

/// Text that `between` and `after` both begin with follows every parameter, so a call with no
/// parameter has `before`, then the rest of `after`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CallLayout {
    pub lead: Written,
    pub header: Written,
    pub before: Box<str>,
    pub parameter: Written,
    pub between: Box<str>,
    pub after: Box<str>,
    pub trailer: Box<str>,
    /// The terminal that closes each call; `None` when the stream's stop closes the last (a stop
    /// token, hidden by the stop decoder), and [`Layout::between_calls`] holds a closing terminal.
    pub close: Option<Box<str>>,
}

/// How a template writes a thought or an answer around the terminals of the rows that open and
/// close it, as its rendering showed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Message {
    pub before: Box<str>,
    pub after: Box<str>,
    pub stops: bool,
    /// The close the rendering wrote, since a region may close more than one way; `None` where the
    /// stop ends the region or the layout does not say, and the tags write the region's first row
    /// out.
    pub close: Option<Box<str>>,
}

/// How a template writes `true`, `false` and `null`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Words {
    #[default]
    Json,
    Python,
}

/// How a template writes a list or an object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Nested {
    #[default]
    Json,
    Text,
}

/// How a template writes a value its schema types as other than a string, as its rendering of a
/// call showed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Spellings {
    pub words: Words,
    pub nested: Nested,
}

/// How a chat template writes a turn of a table where the response template's patterns leave the
/// text open, as it rendered one.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Layout {
    pub call: CallLayout,
    /// `None` when the template writes one call in a turn: a tag then holds one call.
    pub between_calls: Option<Box<str>>,
    /// A stop token that ends the turn is not written, since the stop decoder hides it.
    pub after_calls: Box<str>,
    pub values: Spellings,
    pub thought: Option<Message>,
    pub answer: Option<Message>,
}

/// Why a layout does not fit a table.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("the table's calls are not tagged parameters or a JSON value given as data")]
    Calls,
    #[error(
        "the table's arguments are one JSON value, which takes no parameter and no text around it"
    )]
    JsonArguments,
    #[error("the {0} as written has places its part does not hold")]
    Places(&'static str),
    #[error("the {0} as written does not match its pattern where the layout says")]
    Unmatched(&'static str),
    #[error("the text {0} the parameters holds the literal a parameter's tag begins with")]
    Trigger(&'static str),
    #[error("the {0} is no terminal that closes it in the table")]
    Close(&'static str),
    #[error("the table has no state for the {0}")]
    Region(&'static str),
}

fn sample(class: &Class, min: u16) -> String {
    let one = ['f', 'a', 'x', 'k', '0', '_', '-', '.']
        .into_iter()
        .chain(('\u{21}'..='\u{7e}').chain('\u{a1}'..='\u{2fff}'))
        .find(|&c| class.contains(c))
        .unwrap_or('f');
    std::iter::repeat_n(one, usize::from(min.max(1))).collect()
}

fn captured(pattern: &Pattern, slot: Slot) -> Option<(&Class, u16)> {
    pattern.0.iter().find_map(|atom| match atom {
        Atom::Run {
            class,
            min,
            capture: Some(captured),
            ..
        } if *captured == slot => Some((class, *min)),
        _ => None,
    })
}

fn fits(found: &Match, length: usize, spans: &[Option<(usize, usize)>; 3], slots: &[Slot]) -> bool {
    found.end() == length
        && slots.iter().all(|&slot| {
            let at = match slot {
                Slot::Name => 0,
                Slot::Key => 1,
                Slot::Value => 2,
            };
            found.span(slot).map(|span| (span.start, span.end)) == spans[at]
        })
}

impl Layout {
    /// The header's text is not read back as the object the JSON syntax reads: that it spells one
    /// is for whoever gives the layout to get right.
    pub fn check(&self, format: &Format) -> Result<(), LayoutError> {
        let shape = match format.call_syntax() {
            Some(CallSyntax::Shaped(shape)) => shape,
            Some(CallSyntax::Json) => {
                self.json_parts()?;
                return self.check_rows(format);
            }
            _ => return Err(LayoutError::Calls),
        };
        let tag = match &shape.arguments {
            Arguments::Params { tag, .. } => Some(tag),
            Arguments::Json(_) => None,
            Arguments::Envelope { .. } => return Err(LayoutError::Calls),
        };
        let call = &self.call;
        let header_names = matches!(shape.name, NameSource::Header);
        let names = |written: &Written| written.places(Slot::Key) + written.places(Slot::Value);
        if names(&call.lead) > 0 || call.lead.places(Slot::Name) > 1 || call.lead.indexes() > 0 {
            return Err(LayoutError::Places("lead"));
        }
        if names(&call.header) > 0
            || call.header.places(Slot::Name) != usize::from(header_names)
            || call.header.indexes() > 1
        {
            return Err(LayoutError::Places("header"));
        }
        let parameter = &call.parameter;
        match tag {
            Some(_) => {
                if parameter.places(Slot::Name) > 0
                    || parameter.places(Slot::Key) != 1
                    || parameter.places(Slot::Value) != 1
                    || parameter.indexes() > 0
                {
                    return Err(LayoutError::Places("parameter"));
                }
            }
            None => {
                if !parameter.0.is_empty()
                    || !call.before.is_empty()
                    || !call.between.is_empty()
                    || !call.after.is_empty()
                {
                    return Err(LayoutError::JsonArguments);
                }
            }
        }
        let name = captured(&shape.header, Slot::Name)
            .map_or_else(|| "f".to_string(), |(class, min)| sample(class, min));
        let name = match &shape.name {
            NameSource::Literal(literal) => literal.to_string(),
            _ => name,
        };
        let terminal = call_terminal(format).unwrap_or_default();
        if self.header_for(shape, terminal, &name).is_none() {
            return Err(LayoutError::Unmatched("header"));
        }
        // The tag writes any run of digits where the index stands: the header has to read a
        // longer index back as well, not the first call's alone.
        if call.header.indexes() == 1
            && self
                .header_written(shape, terminal, &name, INDEX_SAMPLE_LONG)
                .is_none()
        {
            return Err(LayoutError::Unmatched("header"));
        }
        if let Some(tag) = tag {
            let key =
                captured(tag, Slot::Key).map_or_else(|| "k".to_string(), |(c, m)| sample(c, m));
            if self.parameter_for(shape, &key).is_none() {
                return Err(LayoutError::Unmatched("parameter"));
            }
        }
        if shape.trailer.0.is_empty() != call.trailer.is_empty() {
            return Err(LayoutError::Unmatched("trailer"));
        }
        if !shape.trailer.0.is_empty() {
            let mut matcher = Matcher::new(&shape.trailer, &[], &shape.word, None).hold_cap(None);
            let trailer: &str = &call.trailer;
            if !reads(&mut matcher, trailer, trailer.len(), &[None; 3], &[]) {
                return Err(LayoutError::Unmatched("trailer"));
            }
        }
        if let Some(Atom::Lit(trigger)) = tag.and_then(|tag| tag.0.first()) {
            for (part, text) in [
                ("before", &call.before),
                ("between", &call.between),
                ("after", &call.after),
            ] {
                if text.contains(&**trigger) {
                    return Err(LayoutError::Trigger(part));
                }
            }
        }
        self.check_rows(format)
    }

    /// `Ok(false)` for a call that writes nothing, `Ok(true)` for a header that holds the name once
    /// and no other place, with its trailer.
    fn json_parts(&self) -> Result<bool, LayoutError> {
        let call = &self.call;
        if !call.lead.0.is_empty() {
            return Err(LayoutError::Places("lead"));
        }
        let header = &call.header;
        let written = !header.0.is_empty() || !call.trailer.is_empty();
        if written
            && (header.places(Slot::Name) != 1
                || header.places(Slot::Key) + header.places(Slot::Value) > 0
                || header.indexes() > 0)
        {
            return Err(LayoutError::Places("header"));
        }
        if !call.parameter.0.is_empty()
            || !call.before.is_empty()
            || !call.between.is_empty()
            || !call.after.is_empty()
        {
            return Err(LayoutError::JsonArguments);
        }
        if call.close.is_some() {
            return Err(LayoutError::Close("call's close"));
        }
        Ok(written)
    }

    /// `name` is the name as a JSON string without the quotes; `None` where the call is not one
    /// [`Self::check`] holds for the syntax, or writes nothing, and the call takes the family's
    /// spelling.
    pub(crate) fn json_call(&self, name: &str) -> Option<(String, &str)> {
        match self.json_parts() {
            Ok(true) => Some((
                self.call.header.around_the_index(name).0,
                &self.call.trailer,
            )),
            _ => None,
        }
    }

    pub(crate) fn header_for(
        &self,
        shape: &CallShape,
        terminal: &str,
        name: &str,
    ) -> Option<String> {
        self.header_written(shape, terminal, name, INDEX_SAMPLE)
    }

    fn header_written(
        &self,
        shape: &CallShape,
        terminal: &str,
        name: &str,
        index: &str,
    ) -> Option<String> {
        let header_names = match &shape.name {
            NameSource::Header => true,
            NameSource::Literal(literal) if **literal == *name => false,
            NameSource::Literal(_) | NameSource::Body => return None,
        };
        let call = &self.call;
        let (header, spans) = call.header.filled(name, "", "", index);
        let follows = format!("{header}{}{}", call.before, self.sample_parameters(shape));
        let mut matcher = Matcher::new(
            &shape.header,
            &[],
            &shape.word,
            terminal.chars().next_back(),
        )
        .hold_cap(Some(shape.cap()));
        let slots: &[Slot] = if header_names { &[Slot::Name] } else { &[] };
        reads(&mut matcher, &follows, header.len(), &spans, slots).then_some(header)
    }

    pub(crate) fn parameter_for(&self, shape: &CallShape, key: &str) -> Option<(String, String)> {
        let Arguments::Params { tag, ends, .. } = &shape.arguments else {
            return None;
        };
        let call = &self.call;
        let value =
            captured(tag, Slot::Value).map_or_else(|| "v".to_string(), |(c, m)| sample(c, m));
        let (written, spans) = call.parameter.filled("", key, &value, INDEX_SAMPLE);
        let rest = format!(
            "{written}{}{written}{}{}",
            call.between, call.after, call.trailer
        );
        // A tag begins with its trigger, a literal, so no `\b` reads the text before it.
        let mut matcher = Matcher::new(tag, ends, &shape.word, None).hold_cap(None);
        let slots = [Slot::Key, Slot::Value];
        reads(&mut matcher, &rest, written.len(), &spans, &slots)
            .then(|| call.parameter.around_the_value("", key))
    }

    fn sample_parameters(&self, shape: &CallShape) -> String {
        let call = &self.call;
        let (key, value) = match &shape.arguments {
            Arguments::Params { tag, .. } => (
                captured(tag, Slot::Key).map_or_else(|| "k".to_string(), |(c, m)| sample(c, m)),
                captured(tag, Slot::Value).map_or_else(|| "v".to_string(), |(c, m)| sample(c, m)),
            ),
            Arguments::Json(_) => return format!("{{}}{}", call.trailer),
            Arguments::Envelope { .. } => ("k".to_string(), "v".to_string()),
        };
        let (written, _) = call.parameter.filled("", &key, &value, INDEX_SAMPLE);
        format!(
            "{written}{}{written}{}{}",
            call.between, call.after, call.trailer
        )
    }

    fn check_rows(&self, format: &Format) -> Result<(), LayoutError> {
        let calls = (0..format.states()).find(|&s| format.emits(s) == Emits::Arguments);
        let Some(calls) = calls else {
            return Err(LayoutError::Calls);
        };
        let closes = |state: usize, text: &str| {
            format.transitions().any(|(source, on, target)| {
                source == state && target != state && format.terminal_text(on) == text
            })
        };
        match &self.call.close {
            Some(close) if !closes(calls, close) => return Err(LayoutError::Close("call's close")),
            // Under the JSON syntax the table's closing marker ends each call.
            None if !format.stop_closes(calls)
                && !matches!(format.call_syntax(), Some(CallSyntax::Json)) =>
            {
                return Err(LayoutError::Close("call's stop"));
            }
            _ => {}
        }
        if let Some(thought) = &self.thought {
            let reasoning = (0..format.states()).find(|&s| format.emits(s) == Emits::Reasoning);
            let Some(reasoning) = reasoning else {
                return Err(LayoutError::Region("thought"));
            };
            if let Some(close) = &thought.close {
                if !closes(reasoning, close) {
                    return Err(LayoutError::Close("thought's close"));
                }
            }
        }
        if let Some(answer) = &self.answer {
            let state = (0..format.states())
                .find(|&s| format.emits(s) == Emits::Content && !format.is_framing(s));
            let Some(state) = state else {
                return Err(LayoutError::Region("answer"));
            };
            let stopped = format.transitions().any(|(source, on, target)| {
                source == state && target != state && format.is_stop_token(format.terminal_text(on))
            });
            if answer.stops && state != 0 && !stopped {
                return Err(LayoutError::Close("answer's stop"));
            }
            if let Some(close) = &answer.close {
                if !closes(state, close) {
                    return Err(LayoutError::Close("answer's close"));
                }
            }
        }
        Ok(())
    }
}

fn call_terminal(format: &Format) -> Option<&str> {
    format
        .transitions()
        .find(|&(source, _, target)| source != target && format.emits(target) == Emits::Arguments)
        .map(|(_, on, _)| format.terminal_text(on))
}

fn reads(
    matcher: &mut Matcher<'_>,
    text: &str,
    length: usize,
    spans: &[Option<(usize, usize)>; 3],
    slots: &[Slot],
) -> bool {
    let verdict = match matcher.feed(text) {
        Verdict::Pending => matcher.finish(),
        decided => decided,
    };
    matches!(verdict, Verdict::Matched(found) if fits(&found, length, spans, slots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{intern, CallShape, Dialect, End, ValueParser};

    fn none_of(chars: &str) -> Class {
        Class::new(chars.chars().map(|c| (c, c)), true)
    }

    fn run(class: Class, min: u16, greedy: bool, capture: Option<Slot>) -> Atom {
        Atom::Run {
            class,
            min,
            max: None,
            greedy,
            capture,
        }
    }

    fn lit(text: &str) -> Atom {
        Atom::Lit(text.into())
    }

    fn shape(trailer: Pattern) -> CallShape {
        CallShape {
            header: Pattern(
                [
                    Atom::Boundary,
                    run(none_of(">"), 0, false, None),
                    Atom::Boundary,
                    lit("n=\""),
                    run(none_of("\""), 1, true, Some(Slot::Name)),
                    lit("\">"),
                ]
                .into(),
            ),
            name: NameSource::Header,
            arguments: Arguments::Params {
                tag: Pattern(
                    [
                        lit("<p "),
                        run(none_of(">"), 1, true, Some(Slot::Key)),
                        lit(">"),
                        run(Class::any(), 0, false, Some(Slot::Value)),
                    ]
                    .into(),
                ),
                ends: [End {
                    consume: Pattern([lit("</p>")].into()),
                    ahead: Pattern::default(),
                }]
                .into(),
                values: ValueParser::Raw,
            },
            trailer,
            word: Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false),
            hold_cap: 8192,
        }
    }

    fn table(shape: CallShape) -> Format {
        Format::new("laid out")
            .terminal("open", "<c")
            .terminal("close", "</c>")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("answer_open", "<a>")
            .terminal("stop", "<s>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .transition("call", "close", "outside")
            .transition("outside", "think_open", "reasoning")
            .transition("reasoning", "think_close", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "stop", "outside")
            .calls(CallSyntax::Shaped(intern(shape)))
            .framing("outside")
            .stop_tokens(["<s>"])
    }

    fn written(segments: impl IntoIterator<Item = Segment>) -> Written {
        Written(segments.into_iter().collect())
    }

    fn text(text: &str) -> Segment {
        Segment::Lit(text.into())
    }

    fn layout() -> Layout {
        Layout {
            call: CallLayout {
                lead: written([text("@"), Segment::Slot(Slot::Name), text("\n")]),
                header: written([text(" n=\""), Segment::Slot(Slot::Name), text("\">")]),
                before: "\n".into(),
                parameter: written([
                    text("<p "),
                    Segment::Slot(Slot::Key),
                    text(">"),
                    Segment::Slot(Slot::Value),
                    text("</p>"),
                ]),
                between: "\n".into(),
                after: "\n".into(),
                trailer: "".into(),
                close: Some("</c>".into()),
            },
            between_calls: Some("\n".into()),
            after_calls: "".into(),
            values: Spellings::default(),
            thought: Some(Message::default()),
            answer: Some(Message {
                stops: true,
                ..Message::default()
            }),
        }
    }

    #[test]
    fn a_layout_whose_parts_match_the_shape_fits() {
        let format = table(shape(Pattern::default()));
        assert_eq!(layout().check(&format), Ok(()));
        let with_layout = format.clone().with_layout(layout());
        assert_eq!(with_layout.layout(), Some(&layout()));
        assert_eq!(format.layout(), None);
        assert_eq!(with_layout.validate(), Ok(()), "parsing does not read it");
    }

    #[test]
    fn each_text_holds_the_places_its_part_holds() {
        let format = table(shape(Pattern::default()));
        let mut unnamed = layout();
        unnamed.call.header = Written::literal(" n=\"f\">");
        assert_eq!(unnamed.check(&format), Err(LayoutError::Places("header")));
        let mut keyed_lead = layout();
        keyed_lead.call.lead = written([Segment::Slot(Slot::Key)]);
        assert_eq!(keyed_lead.check(&format), Err(LayoutError::Places("lead")));
        let mut valueless = layout();
        valueless.call.parameter = written([text("<p "), Segment::Slot(Slot::Key), text(">")]);
        assert_eq!(
            valueless.check(&format),
            Err(LayoutError::Places("parameter"))
        );
        let mut literal = layout();
        literal.call.header = Written::literal(" n=\"f\">");
        let named = CallShape {
            name: NameSource::Literal("f".into()),
            ..shape(Pattern::default())
        };
        assert_eq!(
            literal.check(&table(named)),
            Ok(()),
            "a name the template writes has no place in the header"
        );
    }

    #[test]
    fn a_part_its_pattern_does_not_read_where_the_layout_says_does_not_fit() {
        let format = table(shape(Pattern::default()));
        let mut header = layout();
        header.call.header = written([text(" m=\""), Segment::Slot(Slot::Name), text("\">")]);
        assert_eq!(header.check(&format), Err(LayoutError::Unmatched("header")));
        let mut parameter = layout();
        parameter.call.parameter = written([
            text("<p "),
            Segment::Slot(Slot::Key),
            text(">"),
            Segment::Slot(Slot::Value),
            text("</q>"),
        ]);
        assert_eq!(
            parameter.check(&format),
            Err(LayoutError::Unmatched("parameter"))
        );
        let mut swapped = layout();
        swapped.call.parameter = written([
            text("<p "),
            Segment::Slot(Slot::Value),
            text(">"),
            Segment::Slot(Slot::Key),
            text("</p>"),
        ]);
        assert_eq!(
            swapped.check(&format),
            Err(LayoutError::Unmatched("parameter"))
        );
        let mut trigger = layout();
        trigger.call.between = "\n<p \n".into();
        assert_eq!(trigger.check(&format), Err(LayoutError::Trigger("between")));
    }

    #[test]
    fn a_trailer_as_written_matches_the_shapes() {
        let space = Class::new([(' ', ' '), ('\n', '\n')], false);
        let trailer = Pattern([lit("</f>"), run(space, 0, true, None)].into());
        let format = table(shape(trailer));
        let mut fits = layout();
        fits.call.trailer = "</f>\n".into();
        assert_eq!(fits.check(&format), Ok(()));
        assert_eq!(
            layout().check(&format),
            Err(LayoutError::Unmatched("trailer"))
        );
        let mut other = layout();
        other.call.trailer = "</g>".into();
        assert_eq!(other.check(&format), Err(LayoutError::Unmatched("trailer")));
        let mut surplus = layout();
        surplus.call.trailer = "</f>".into();
        assert_eq!(
            surplus.check(&table(shape(Pattern::default()))),
            Err(LayoutError::Unmatched("trailer")),
            "a shape without a trailer has none written"
        );
    }

    #[test]
    fn the_terminals_a_layout_names_close_what_it_says() {
        let format = table(shape(Pattern::default()));
        let mut other = layout();
        other.call.close = Some("<a>".into());
        assert_eq!(
            other.check(&format),
            Err(LayoutError::Close("call's close"))
        );
        let mut stopped = layout();
        stopped.call.close = None;
        assert_eq!(
            stopped.check(&format),
            Err(LayoutError::Close("call's stop"))
        );
        assert_eq!(
            stopped.check(&format.clone().closes_at_stop("call")),
            Ok(())
        );
        let mut answer = layout();
        answer.answer = Some(Message {
            stops: true,
            ..Message::default()
        });
        let unstopped = Format::new("laid out")
            .terminal("open", "<c")
            .terminal("close", "</c>")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "</a>")
            .state("outside", Emits::Content)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .transition("call", "close", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .calls(CallSyntax::Shaped(intern(shape(Pattern::default()))))
            .framing("outside");
        answer.thought = None;
        assert_eq!(
            answer.check(&unstopped),
            Err(LayoutError::Close("answer's stop"))
        );
        assert_eq!(
            layout().check(&unstopped),
            Err(LayoutError::Region("thought"))
        );
        let mut thought = layout();
        thought.thought = Some(Message {
            close: Some("</t>".into()),
            ..Message::default()
        });
        assert_eq!(thought.check(&format), Ok(()));
        thought.thought = Some(Message {
            close: Some("<a>".into()),
            ..Message::default()
        });
        assert_eq!(
            thought.check(&format),
            Err(LayoutError::Close("thought's close"))
        );
        let mut answer = layout();
        answer.answer = Some(Message {
            close: Some("</t>".into()),
            ..Message::default()
        });
        assert_eq!(
            answer.check(&format),
            Err(LayoutError::Close("answer's close"))
        );
    }

    #[test]
    fn only_calls_given_as_data_or_under_the_json_syntax_have_a_layout() {
        let plain = Format::new("plain")
            .terminal("open", "<c")
            .state("outside", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .calls(CallSyntax::JsonList);
        assert_eq!(layout().check(&plain), Err(LayoutError::Calls));
    }

    fn json_layout() -> Layout {
        Layout {
            call: CallLayout {
                lead: Written::default(),
                header: written([text(" n=\""), Segment::Slot(Slot::Name), text("\">")]),
                before: "".into(),
                parameter: Written::default(),
                between: "".into(),
                after: "".into(),
                trailer: "".into(),
                close: Some("</c>".into()),
            },
            between_calls: Some("".into()),
            after_calls: "".into(),
            values: Spellings::default(),
            thought: Some(Message::default()),
            answer: None,
        }
    }

    #[test]
    fn arguments_that_are_one_json_value_take_the_header_alone() {
        let json = CallShape {
            arguments: Arguments::Json(Dialect::default()),
            ..shape(Pattern::default())
        };
        let format = table(json);
        assert_eq!(json_layout().check(&format), Ok(()));
        assert_eq!(layout().check(&format), Err(LayoutError::JsonArguments));
        for part in 0..4 {
            let mut laid = json_layout();
            match part {
                0 => laid.call.parameter = written([text("<p ")]),
                1 => laid.call.before = "\n".into(),
                2 => laid.call.between = "\n".into(),
                _ => laid.call.after = "\n".into(),
            }
            assert_eq!(
                laid.check(&format),
                Err(LayoutError::JsonArguments),
                "{part}"
            );
        }
        let mut unread = json_layout();
        unread.call.header = written([text(" m=\""), Segment::Slot(Slot::Name), text("\">")]);
        assert_eq!(unread.check(&format), Err(LayoutError::Unmatched("header")));
        assert_eq!(
            json_layout().check(&table(shape(Pattern::default()))),
            Err(LayoutError::Places("parameter"))
        );
    }

    fn numbered() -> CallShape {
        CallShape {
            header: Pattern(
                [
                    lit("f."),
                    run(none_of(":"), 1, true, Some(Slot::Name)),
                    lit(":"),
                    run(Class::new([('0', '9')], false), 1, true, None),
                    lit(">"),
                ]
                .into(),
            ),
            arguments: Arguments::Json(Dialect::default()),
            ..shape(Pattern::default())
        }
    }

    #[test]
    fn the_calls_index_has_a_place_in_the_header_alone_and_reads_zero_written_out() {
        let format = table(numbered());
        let mut laid = json_layout();
        laid.call.header = written([
            text("f."),
            Segment::Slot(Slot::Name),
            text(":"),
            Segment::Index,
            text(">"),
        ]);
        assert_eq!(laid.check(&format), Ok(()));
        assert_eq!(
            laid.header_for(&numbered(), "<c", "lookup").as_deref(),
            Some("f.lookup:0>")
        );
        assert_eq!(
            laid.call.header.around_the_index("lookup"),
            ("f.lookup:".to_string(), Some(">".to_string()))
        );
        assert_eq!(
            json_layout().call.header.around_the_index("lookup"),
            (" n=\"lookup\">".to_string(), None)
        );
        let one_digit = CallShape {
            header: Pattern(
                [
                    lit("f."),
                    run(none_of(":"), 1, true, Some(Slot::Name)),
                    lit(":"),
                    Atom::Run {
                        class: Class::new([('0', '9')], false),
                        min: 1,
                        max: Some(1),
                        greedy: true,
                        capture: None,
                    },
                    lit(">"),
                ]
                .into(),
            ),
            ..numbered()
        };
        assert_eq!(
            laid.check(&table(one_digit)),
            Err(LayoutError::Unmatched("header"))
        );
        let mut unnumbered = json_layout();
        unnumbered.call.header = written([text("f."), Segment::Slot(Slot::Name), text(">")]);
        assert_eq!(
            unnumbered.check(&format),
            Err(LayoutError::Unmatched("header"))
        );
        let mut twice = laid.clone();
        twice.call.header = written([
            text("f."),
            Segment::Slot(Slot::Name),
            text(":"),
            Segment::Index,
            Segment::Index,
            text(">"),
        ]);
        assert_eq!(twice.check(&format), Err(LayoutError::Places("header")));
        let mut led = laid.clone();
        led.call.lead = written([Segment::Index, text("\n")]);
        assert_eq!(led.check(&format), Err(LayoutError::Places("lead")));
        let mut tagged = layout();
        tagged.call.parameter = written([
            text("<p "),
            Segment::Slot(Slot::Key),
            Segment::Index,
            text(">"),
            Segment::Slot(Slot::Value),
            text("</p>"),
        ]);
        assert_eq!(
            tagged.check(&table(shape(Pattern::default()))),
            Err(LayoutError::Places("parameter"))
        );
    }
}
