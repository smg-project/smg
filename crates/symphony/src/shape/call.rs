//! Events from one call given as data, a [`CallShape`], as its bytes arrive; the engine holds the
//! terminal and moves nothing until the header is decided.

use super::params::Params;
use crate::{
    event::{
        drop_carried, release_between, runs, CallEnd, DropReason, Event, Events, MalformedReason,
        Text,
    },
    format::CallId,
    json::{self, arguments::Strings},
    shape::{
        Arguments, Atom, CallShape, Match, Matcher, NameSource, Pattern, Schema, Slot, Suffix,
        ValueParser, Values, Verdict,
    },
    Declared,
};

fn header_id(header: &str, pattern: &Pattern) -> Option<String> {
    let written = match pattern.0.last() {
        Some(Atom::Lit(lit)) => header.strip_suffix(&**lit).unwrap_or(header),
        _ => header,
    };
    let id = written.trim();
    (!id.is_empty()).then(|| id.to_string())
}

/// What a call's header says, once the bytes fed after the terminal decide it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Header {
    Pending,
    Matched,
    /// The header cannot match: the terminal opened no call, and
    /// `Assembler::into_header_bytes` gives back what the header read.
    Failed,
}

/// The events of one shaped call, from the bytes after its region's terminal.
#[derive(Clone, Debug)]
pub struct Assembler {
    index: u32,
    id: String,
    call_id: CallId,
    shape: &'static CallShape,
    values: Values,
    /// The terminal's last character, which a `\b` at the header's start reads.
    before: Option<char>,
    stage: Stage,
}

#[derive(Clone, Debug)]
enum Stage {
    Header(Box<Matcher<'static>>),
    Matched { held: String, found: Match },
    Body(Body),
    Done,
}

#[derive(Clone, Debug)]
enum Body {
    Value(Box<Value>),
    Params(Box<Params>),
}

#[derive(Clone, Debug)]
struct Value {
    reader: JsonReader,
    name: String,
    /// The last character the call took, which a `\b` at the start of the trailer reads.
    before: Option<char>,
    after: String,
    tail: Option<Suffix<'static>>,
    trailer_at: Option<usize>,
    carried: String,
    released: bool,
}

#[derive(Clone, Debug)]
enum JsonReader {
    Json(json::Arguments),
    Envelope(json::Assembler),
}

impl JsonReader {
    fn over(&self) -> bool {
        match self {
            Self::Json(arguments) => arguments.over(),
            Self::Envelope(assembler) => assembler.done(),
        }
    }

    fn refused_tail(&mut self) -> Option<(String, Option<char>)> {
        match self {
            Self::Json(arguments) => arguments.refused_tail(),
            Self::Envelope(assembler) => assembler.refused_tail(),
        }
    }

    fn surplus(&self) -> MalformedReason {
        let ended_where_refused = match self {
            Self::Json(arguments) => arguments.ended_where_refused(),
            Self::Envelope(assembler) => assembler.ended_where_refused(),
        };
        if ended_where_refused {
            return MalformedReason::InvalidArguments;
        }
        MalformedReason::TextAfterTheArguments
    }
}

impl Assembler {
    pub(crate) fn new(
        index: u32,
        id: impl Into<String>,
        shape: &'static CallShape,
        values: Values,
        before: Option<char>,
    ) -> Self {
        let matcher =
            Matcher::new(&shape.header, &[], &shape.word, before).hold_cap(Some(shape.cap()));
        Self {
            index,
            id: id.into(),
            call_id: CallId::Minted,
            shape,
            values,
            before,
            stage: Stage::Header(Box::new(matcher)),
        }
    }

    /// A header's id goes out as written: the engine holds the ids the output's earlier calls were
    /// given, and puts the minted one in its place where it repeats one of them.
    #[must_use]
    pub(crate) fn with_call_id(mut self, source: CallId) -> Self {
        self.call_id = source;
        self
    }

    /// Read the next bytes after the terminal into the header, and say what they decide.
    pub fn header(&mut self, bytes: &str) -> Header {
        match &mut self.stage {
            Stage::Header(matcher) => {
                let verdict = matcher.feed(bytes);
                self.decided(verdict)
            }
            Stage::Matched { .. } | Stage::Body(_) | Stage::Done => Header::Matched,
        }
    }

    pub(crate) fn header_opener(&mut self, opener: &str) -> Header {
        match &mut self.stage {
            Stage::Header(matcher) => {
                let verdict = matcher.feed_opener(opener);
                self.decided(verdict)
            }
            Stage::Matched { .. } | Stage::Body(_) | Stage::Done => Header::Matched,
        }
    }

    pub(crate) fn restart_header(&mut self) -> Option<String> {
        match &mut self.stage {
            Stage::Header(matcher) => matcher.restart(),
            Stage::Matched { .. } | Stage::Body(_) | Stage::Done => None,
        }
    }

    /// No more bytes come: what the bytes read decide.
    pub fn header_end(&mut self) -> Header {
        match &mut self.stage {
            Stage::Header(matcher) => {
                let verdict = matcher.finish();
                self.decided(verdict)
            }
            Stage::Matched { .. } | Stage::Body(_) | Stage::Done => Header::Matched,
        }
    }

    fn decided(&mut self, verdict: Verdict) -> Header {
        match verdict {
            Verdict::Pending => Header::Pending,
            Verdict::NoMatch => Header::Failed,
            Verdict::Matched(found) => {
                let Stage::Header(matcher) = std::mem::replace(&mut self.stage, Stage::Done) else {
                    return Header::Matched;
                };
                self.stage = Stage::Matched {
                    held: matcher.into_held(),
                    found,
                };
                Header::Matched
            }
        }
    }

    /// What the header read, given back when it did not match.
    pub fn into_header_bytes(self) -> String {
        match self.stage {
            Stage::Header(matcher) => matcher.into_held(),
            Stage::Matched { held, .. } => held,
            Stage::Body(_) | Stage::Done => String::new(),
        }
    }

    /// Returns the bytes that followed the header, which the engine reads again, now inside the
    /// call.
    pub fn start(&mut self, out: &mut Events) -> String {
        let Stage::Matched { held, found } = std::mem::replace(&mut self.stage, Stage::Done) else {
            return String::new();
        };
        let end = found.end();
        let header = &held[..end];
        let before = header.chars().next_back().or(self.before);
        let shape = self.shape;
        if let Arguments::Envelope {
            name, arguments, ..
        } = &shape.arguments
        {
            if !header.is_empty() {
                out.push(Event::Dropped {
                    text: Text::uncounted(header.to_owned()),
                    why: DropReason::Wrapper,
                });
            }
            // With a trailer, an object ends where its bytes stop being a call's object and the
            // trailer reads what follows; without one, the region's terminal closes the call
            // wherever the object stands.
            let mut assembler = json::Assembler::new(self.index, self.id.clone());
            if let ([name], [arguments]) = (&*name.0, &*arguments.0) {
                assembler = assembler.keyed(name, arguments);
            }
            let reader = JsonReader::Envelope(if shape.trailer.0.is_empty() {
                assembler
            } else {
                assembler.ending_where_refused()
            });
            let value = Value::new(reader, String::new(), before);
            self.stage = Stage::Body(Body::Value(Box::new(value)));
            return held[end..].to_string();
        }
        let name = match &shape.name {
            NameSource::Literal(name) => name.to_string(),
            NameSource::Header | NameSource::Body => found
                .span(Slot::Name)
                .map(|span| held[span].to_string())
                .unwrap_or_default(),
        };
        let id = match self.call_id {
            CallId::Minted => self.id.clone(),
            CallId::Header => header_id(header, &shape.header).unwrap_or_else(|| self.id.clone()),
        };
        out.push(Event::ToolCallStart {
            index: self.index,
            id,
            name: name.clone(),
            source: Text::uncounted(header.to_owned()),
        });
        let body = match &shape.arguments {
            Arguments::Params { tag, ends, values } => Body::Params(Box::new(Params::new(
                self.index,
                shape,
                (tag, ends, values),
                (name, self.values.clone()),
                before,
            ))),
            Arguments::Json(_) | Arguments::Envelope { .. } => {
                let arguments = json::Arguments::new(self.index);
                let reader = JsonReader::Json(if shape.trailer.0.is_empty() {
                    arguments
                } else {
                    arguments.ending_where_refused()
                });
                Body::Value(Box::new(Value::new(reader, name, before)))
            }
        };
        self.stage = Stage::Body(body);
        held[end..].to_string()
    }

    /// Append the next bytes of the call, after its start, and push the events they complete, a
    /// parameter's value typed by `declared`.
    pub fn feed<'d>(&mut self, bytes: &'d str, declared: &Declared, out: &mut Events<'d>) {
        let shape = self.shape;
        let Stage::Body(body) = &mut self.stage else {
            return;
        };
        match body {
            Body::Value(value) => value.feed(shape, (&self.values, declared), bytes, out),
            Body::Params(params) => params.feed(bytes, declared, out),
        }
    }

    /// Whether the region closes at `terminal` (empty for the stream's stop); when it does not, the
    /// engine feeds the terminal to the call as its text.
    pub fn closes(&mut self, terminal: &str) -> bool {
        let shape = self.shape;
        let Stage::Body(body) = &mut self.stage else {
            return true;
        };
        match body {
            Body::Value(value) => value.closes(shape, terminal),
            Body::Params(params) => params.closes(terminal),
        }
    }

    /// Only after [`Self::closes`] said yes for `terminal`, since it finds the trailer. Returns
    /// whether the terminal was taken; when the arguments' own object named the call, its close
    /// was the call's end, and the trailer and the terminal are the region's.
    pub fn close(mut self, terminal: &str, declared: &Declared, out: &mut Events) -> bool {
        let Stage::Body(body) = std::mem::replace(&mut self.stage, Stage::Done) else {
            return false;
        };
        let trailer = match body {
            Body::Value(value) => match value.close(out) {
                Some(trailer) => trailer,
                None => return false,
            },
            Body::Params(params) => params.close(declared, out),
        };
        out.push(Event::ToolCallEnd {
            index: self.index,
            source: Text::uncounted(format!("{trailer}{terminal}")),
            ended: CallEnd::Closed,
        });
        true
    }

    /// The stream was cut inside the region: the call ends with what arrived.
    pub fn finish(mut self, declared: &Declared, out: &mut Events) {
        let Stage::Body(body) = std::mem::replace(&mut self.stage, Stage::Done) else {
            return;
        };
        let ends = match body {
            Body::Value(value) => value.finish(out),
            Body::Params(params) => {
                let open = params.finish(declared, out);
                out.push(Event::Malformed {
                    text: Text::uncounted(open),
                    why: MalformedReason::UnterminatedRegion,
                });
                true
            }
        };
        if ends {
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::default(),
                ended: CallEnd::Closed,
            });
        }
    }
}

struct Typing<'a> {
    values: &'a Values,
    declared: &'a Declared,
    name: &'a str,
}

impl Typing<'_> {
    fn schema(&self, key: &str) -> Option<Schema<'_>> {
        self.declared
            .parameter(self.name, key)
            .map(|(root, property)| Schema { root, property })
    }
}

impl Strings for Typing<'_> {
    fn holds(&self, key: &str) -> bool {
        !self
            .values
            .reader()
            .streams(&ValueParser::json(), self.schema(key))
    }

    fn typed(&self, key: &str, raw: &str) -> Option<String> {
        self.values.reader().member(raw, self.schema(key))
    }
}

impl Value {
    fn new(reader: JsonReader, name: String, before: Option<char>) -> Self {
        Self {
            reader,
            name,
            before,
            after: String::new(),
            tail: None,
            trailer_at: None,
            carried: String::new(),
            released: false,
        }
    }

    fn feed<'d>(
        &mut self,
        shape: &'static CallShape,
        (values, declared): (&Values, &Declared),
        bytes: &'d str,
        out: &mut Events<'d>,
    ) {
        let mut rest = bytes;
        let handed_back;
        // The character before a value refused at its first byte, which has none of its own.
        let before_feed = self.before;
        if !self.reader.over() {
            let typing = Typing {
                values,
                declared,
                name: &self.name,
            };
            // The reader takes the delta's own bytes, so a fragment within them borrows them.
            let taken = match &mut self.reader {
                JsonReader::Json(arguments) => arguments.feed(bytes, &typing, out),
                JsonReader::Envelope(assembler) => {
                    assembler.start_at_name(declared.calls_start_at_name());
                    assembler.feed(bytes, out)
                }
            };
            if let Some(last) = bytes[..taken].chars().next_back() {
                self.before = Some(last);
            }
            rest = &bytes[taken..];
            if !self.reader.over() {
                return;
            }
            // A reader that ends where its bytes stop being a value hands back the bytes it took
            // past that point, so the trailer reads them too.
            if let Some((tail, before)) = self.reader.refused_tail() {
                self.before = before.or(before_feed);
                handed_back = format!("{tail}{rest}");
                rest = &handed_back;
            }
        }
        if shape.trailer.0.is_empty() {
            self.surplus(rest, out);
            return;
        }
        let tail = self.tail.get_or_insert_with(|| {
            Suffix::new(&shape.trailer, &shape.word, self.before).hold_cap(Some(shape.cap()))
        });
        tail.feed(rest);
        self.after.push_str(rest);
    }

    fn closes(&mut self, shape: &'static CallShape, terminal: &str) -> bool {
        let at = if shape.trailer.0.is_empty() {
            Some(self.after.len())
        } else {
            let next = terminal.chars().next();
            match &mut self.tail {
                Some(tail) => tail.start(next),
                // Nothing has come after the arguments: only a trailer that matches no text can
                // end here.
                None => Suffix::new(&shape.trailer, &shape.word, self.before)
                    .hold_cap(Some(shape.cap()))
                    .start(next),
            }
        };
        self.trailer_at = at;
        at.is_some()
    }

    fn surplus(&mut self, text: &str, out: &mut Events) {
        let why = self.reader.surplus();
        for (run, space) in runs(text) {
            if !space {
                release_between(
                    &mut self.carried,
                    &mut self.released,
                    run.to_owned().into(),
                    why,
                    out,
                );
            } else if self.released {
                self.carried.push_str(run);
            } else {
                out.push(Event::Dropped {
                    text: Text::uncounted(run.to_owned()),
                    why: DropReason::Wrapper,
                });
            }
        }
    }

    fn close(self, out: &mut Events) -> Option<String> {
        let Self {
            reader,
            after,
            trailer_at,
            carried,
            ..
        } = self;
        let at = trailer_at.unwrap_or(after.len());
        let (between, trailer) = after.split_at(at);
        let surplus = reader.surplus();
        let enveloped = match reader {
            JsonReader::Json(mut arguments) => {
                arguments.finish(out);
                false
            }
            JsonReader::Envelope(assembler) => {
                assembler.finish(out);
                true
            }
        };
        drop_carried(carried, out);
        wrapping(between, surplus, out);
        if enveloped {
            if !trailer.is_empty() {
                out.push(Event::Dropped {
                    text: Text::uncounted(trailer.to_owned()),
                    why: DropReason::Wrapper,
                });
            }
            return None;
        }
        Some(trailer.to_string())
    }

    /// Returns whether the caller pushes the call's end; it does not when the arguments' object
    /// ended the call.
    fn finish(self, out: &mut Events) -> bool {
        let Self {
            reader,
            after,
            carried,
            ..
        } = self;
        let ends = match reader {
            JsonReader::Json(mut arguments) => {
                arguments.finish(out);
                true
            }
            JsonReader::Envelope(assembler) => {
                assembler.finish(out);
                false
            }
        };
        drop_carried(carried, out);
        wrapping(&after, MalformedReason::UnterminatedRegion, out);
        ends
    }
}

fn wrapping(text: &str, why: MalformedReason, out: &mut Events) {
    let (mut carried, mut released) = (String::new(), false);
    for (run, space) in runs(text) {
        if space {
            carried.push_str(run);
        } else {
            release_between(&mut carried, &mut released, run.to_owned().into(), why, out);
        }
    }
    drop_carried(carried, out);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        engine::Engine,
        format::{CallSyntax, Emits, Format},
        ids::CallIds,
        input::{EngineFinish, Input, TokenSpan},
        parser::Parser,
        shape::{
            intern, Atom, Class, Dialect, Duplicates, End, Path, Pattern, ShapeError, ValueRead,
        },
    };

    fn word() -> Class {
        Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
    }

    fn space() -> Class {
        Class::new([('\t', '\r'), (' ', ' ')], false)
    }

    fn lit(text: &str) -> Atom {
        Atom::Lit(text.into())
    }

    fn named_header() -> Pattern {
        Pattern(
            [
                lit("<n="),
                Atom::Run {
                    class: word(),
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: Some(Slot::Name),
                },
                lit(">"),
            ]
            .into(),
        )
    }

    fn named(trailer: Pattern) -> &'static CallShape {
        intern(CallShape {
            header: named_header(),
            name: NameSource::Header,
            arguments: Arguments::Json(Dialect::default()),
            trailer,
            word: word(),
            hold_cap: 64,
        })
    }

    fn closing_f() -> Pattern {
        Pattern(
            [
                lit("</f>"),
                Atom::Run {
                    class: space(),
                    min: 0,
                    max: None,
                    greedy: true,
                    capture: None,
                },
            ]
            .into(),
        )
    }

    fn table(shape: &'static CallShape) -> Format {
        Format::new("shaped")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "call")
            .transition("reasoning", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Shaped(shape))
    }

    fn joined(events: Vec<Event<'static>>) -> Vec<Event<'static>> {
        let mut out: Vec<Event<'static>> = Vec::new();
        for event in events {
            match (out.last_mut(), event) {
                (
                    Some(Event::Dropped { text, why }),
                    Event::Dropped {
                        text: more,
                        why: again,
                    },
                ) if *why == again => text.text.to_mut().push_str(&more.text),
                (
                    Some(Event::Malformed { text, why }),
                    Event::Malformed {
                        text: more,
                        why: again,
                    },
                ) if *why == again => text.text.to_mut().push_str(&more.text),
                (
                    Some(Event::ToolCallArguments {
                        index,
                        json,
                        source,
                    }),
                    Event::ToolCallArguments {
                        index: other,
                        json: more,
                        source: bytes,
                    },
                ) if *index == other => {
                    json.to_mut().push_str(&more);
                    source.text.to_mut().push_str(&bytes.text);
                }
                (Some(Event::Content(text)), Event::Content(more))
                | (Some(Event::Reasoning(text)), Event::Reasoning(more)) => {
                    text.text.to_mut().push_str(&more.text);
                }
                (_, event) => out.push(event),
            }
        }
        out
    }

    fn run_after(
        format: &Format,
        prompt: &str,
        output: &str,
        finish: EngineFinish,
    ) -> Vec<Event<'static>> {
        run_declared(format, &Declared::default(), prompt, output, finish)
    }

    fn run_declared(
        format: &Format,
        declared: &Declared,
        prompt: &str,
        output: &str,
        finish: EngineFinish,
    ) -> Vec<Event<'static>> {
        let engine = || Engine::with_call_ids(Arc::new(format.clone()), declared.clone(), ids());
        run_engine(engine, prompt, output, finish)
    }

    fn run_engine(
        engine: impl Fn() -> Engine,
        prompt: &str,
        output: &str,
        finish: EngineFinish,
    ) -> Vec<Event<'static>> {
        let starts: Vec<usize> = output.char_indices().map(|(at, _)| at).skip(1).collect();
        let mut plans: Vec<Vec<usize>> = vec![vec![], starts.clone()];
        plans.extend(starts.iter().map(|&cut| vec![cut]));
        let mut runs = plans.iter().map(|cuts| {
            let mut engine = engine();
            let mut out = Events::new();
            engine
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: prompt,
                    },
                    &mut out,
                )
                .expect("the prompt");
            let mut from = 0;
            for &cut in cuts.iter().chain([&output.len()]) {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: &output[from..cut],
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("a delta");
                from = cut;
            }
            engine
                .feed(
                    Input::End {
                        finish: finish.clone(),
                    },
                    &mut out,
                )
                .expect("the end");
            assert_eq!(out.text(), output, "every byte, cut at {cuts:?}");
            joined(out.into_owned().drain())
        });
        let whole = runs.next().expect("the whole output is one plan");
        for (events, cuts) in runs.zip(plans.iter().skip(1)) {
            assert_eq!(events, whole, "cut at {cuts:?}");
        }
        whole
    }

    fn run(format: &Format, output: &str) -> Vec<Event<'static>> {
        run_after(format, "", output, EngineFinish::Stop)
    }

    fn content(text: &str) -> Event<'static> {
        Event::Content(Text::uncounted(text.to_owned()))
    }

    fn wrapper(text: &str) -> Event<'static> {
        Event::Dropped {
            text: Text::uncounted(text.to_owned()),
            why: DropReason::Wrapper,
        }
    }

    fn malformed(text: &str) -> Event<'static> {
        Event::Malformed {
            text: Text::uncounted(text.to_owned()),
            why: MalformedReason::UnterminatedRegion,
        }
    }

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }

    fn start(name: &str, source: &str) -> Event<'static> {
        Event::ToolCallStart {
            index: 0,
            id: ids().id(0),
            name: name.to_string(),
            source: Text::uncounted(source.to_owned()),
        }
    }

    fn arguments(json: &str) -> Event<'static> {
        Event::ToolCallArguments {
            index: 0,
            json: json.to_string().into(),
            source: Text::uncounted(json.to_owned()),
        }
    }

    fn end(source: &str) -> Event<'static> {
        Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted(source.to_owned()),
            ended: CallEnd::Closed,
        }
    }

    fn left_open(ended: CallEnd) -> Event<'static> {
        Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted(String::new()),
            ended,
        }
    }

    fn finish(calls: u32) -> Event<'static> {
        Event::Finish {
            reason: crate::event::FinishReason::Stop,
            tool_calls: calls,
            reasoning_tokens: 0,
        }
    }

    #[test]
    fn a_header_names_the_call_and_the_closing_terminal_ends_it() {
        let events = run(
            &table(named(Pattern::default())),
            "Sure.<c><n=get_weather>{\"city\": \"Paris\"}\n</c>Done.",
        );
        assert_eq!(
            events,
            [
                content("Sure."),
                wrapper("<c>"),
                start("get_weather", "<n=get_weather>"),
                arguments("{\"city\": \"Paris\"}"),
                wrapper("\n"),
                end("</c>"),
                content("Done."),
                finish(1),
            ]
        );
    }

    #[test]
    fn a_terminal_whose_header_does_not_match_is_the_text_where_it_came() {
        let format = table(named(Pattern::default()));
        assert_eq!(
            run(&format, "Hi <c><x>bye"),
            [content("Hi <c><x>bye"), finish(0)],
            "the search goes on after the terminal's first character"
        );
        assert_eq!(
            run(&format, "<t>plan <c>oops</t>ok"),
            [
                wrapper("<t>"),
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("plan <c>oops")),
                wrapper("</t>"),
                Event::ReasoningEnd,
                content("ok"),
                finish(0),
            ],
            "in a thought, the thought's text, and its close is still its close"
        );
        assert_eq!(
            run(&format, "<c><c><n=f>{}</c>"),
            [
                content("<c>"),
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                end("</c>"),
                finish(1),
            ],
            "the next terminal after the first character opens the call"
        );
        assert_eq!(
            run(&format, "<c><n=f<c><n=g>{}</c>"),
            [
                content("<c><n=f"),
                wrapper("<c>"),
                start("g", "<n=g>"),
                arguments("{}"),
                end("</c>"),
                finish(1),
            ],
            "a terminal inside a header is the header's text until the header fails"
        );
    }

    #[test]
    fn the_end_of_the_stream_decides_a_header_still_being_read() {
        let format = table(named(Pattern::default()));
        assert_eq!(run(&format, "<c><n=f"), [content("<c><n=f"), finish(0)]);
        let events = run_after(&format, "", "<c><n=f>", EngineFinish::Length);
        assert_eq!(
            events,
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::UnterminatedRegion,
                },
                left_open(CallEnd::Cut),
                Event::Finish {
                    reason: crate::event::FinishReason::Length,
                    tool_calls: 1,
                    reasoning_tokens: 0,
                },
            ],
            "a header that matched at the end starts a call the end cut, which says so before its end"
        );
    }

    #[test]
    fn a_call_whose_value_never_began_says_so_before_its_end() {
        let format = table(named(Pattern::default()));
        assert_eq!(
            run(&format, "<c><n=f></c>"),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::BlockWithoutACompleteCall,
                },
                end("</c>"),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c><n=f>\n</c>"),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                Event::Dropped {
                    text: Text::uncounted("\n"),
                    why: DropReason::Whitespace,
                },
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::BlockWithoutACompleteCall,
                },
                end("</c>"),
                finish(1),
            ]
        );
    }

    #[test]
    fn a_given_back_terminal_is_read_by_the_rows_of_the_state_it_came_in() {
        let trimmed = table(named(Pattern::default())).trims("content");
        assert_eq!(
            run(&trimmed, " Hi <c>x "),
            [
                Event::Dropped {
                    text: Text::uncounted(" "),
                    why: DropReason::Whitespace,
                },
                content("Hi <c>x"),
                Event::Dropped {
                    text: Text::uncounted(" "),
                    why: DropReason::Whitespace,
                },
                finish(0),
            ],
            "the space held before the terminal was inside the text"
        );
        let framed = table(named(Pattern::default())).framing("content");
        assert_eq!(
            run(&framed, "x<c>y<c><n=f>{}</c>"),
            [
                wrapper("x<c>y<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                end("</c>"),
                finish(1),
            ]
        );
        let starts_in_thought = table(named(Pattern::default()))
            .framing("content")
            .starts_in("reasoning");
        assert_eq!(
            run(&starts_in_thought, "<c>plan</t>"),
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("<c>plan")),
                wrapper("</t>"),
                Event::ReasoningEnd,
                finish(0),
            ],
            "a terminal that opens no call is the turn's first text, in the start row's state"
        );
        assert_eq!(
            run(&starts_in_thought, "<c><n=f>{}</c>"),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                end("</c>"),
                finish(1),
            ],
            "a call at the turn's first byte opens from the turn's own state"
        );
    }

    #[test]
    fn a_turns_first_terminal_opens_its_call_from_the_state_the_turn_starts_in() {
        // The call's row leaves the start state only, not the first one.
        let format = Format::new("shaped")
            .terminal("think_close", "</t>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("reasoning", "think_close", "outside")
            .transition("reasoning", "call_open", "call")
            .transition("call", "call_close", "outside")
            .calls(CallSyntax::Shaped(named(Pattern::default())))
            .framing("outside")
            .starts_in("reasoning");
        assert_eq!(
            run(&format, "<c><n=f>{}</c>"),
            [
                Event::ReasoningStart,
                wrapper("<c>"),
                Event::ReasoningEnd,
                start("f", "<n=f>"),
                arguments("{}"),
                end("</c>"),
                finish(1),
            ],
            "the turn starts where its first piece says, and the call opens from there"
        );
        assert_eq!(
            run(&format, "<c>x</t>"),
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("<c>x")),
                wrapper("</t>"),
                Event::ReasoningEnd,
                finish(0),
            ],
            "a header that does not match leaves the terminal to the start state's text"
        );
    }

    fn skipping() -> &'static CallShape {
        intern(CallShape {
            header: Pattern(
                [
                    Atom::Run {
                        class: Class::new([('!', '!')], true),
                        min: 0,
                        max: None,
                        greedy: false,
                        capture: None,
                    },
                    lit("<n="),
                    Atom::Run {
                        class: word(),
                        min: 1,
                        max: None,
                        greedy: true,
                        capture: Some(Slot::Name),
                    },
                    lit(">"),
                ]
                .into(),
            ),
            name: NameSource::Header,
            arguments: Arguments::Json(Dialect::default()),
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        })
    }

    #[test]
    fn a_header_started_again_is_read_again_where_its_terminal_takes_no_call() {
        let in_a_string = table(skipping());
        let engine = || {
            Engine::with_call_ids(Arc::new(in_a_string.clone()), Declared::default(), ids())
                .reads_json_answer()
        };
        assert_eq!(
            run_engine(engine, "", "<c>\"<c>!\"", EngineFinish::Stop),
            [content("<c>\"<c>!\""), finish(0)],
            "inside a string of the JSON answer the terminal is the answer's text"
        );
        let starts_in_thought = Format::new("shaped")
            .terminal("think_close", "</t>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Shaped(skipping()))
            .starts_in("reasoning");
        assert_eq!(
            run(&starts_in_thought, "<c>x<c>!</t>"),
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("<c>x<c>!")),
                wrapper("</t>"),
                Event::ReasoningEnd,
                finish(0),
            ],
            "without a row the terminal is the text of the state the turn started in"
        );
    }

    #[test]
    fn the_end_of_the_stream_decides_a_header_that_started_again() {
        let format = table(skipping());
        assert_eq!(run(&format, "<c>x<c>y"), [content("<c>x<c>y"), finish(0)]);
    }

    #[test]
    fn a_shaped_call_has_no_structural_tag_yet() {
        let tools = [openai_protocol::common::Tool {
            tool_type: "function".to_string(),
            function: openai_protocol::common::Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }];
        let format = table(named(Pattern::default()));
        for (at_least_one, reasoning_open) in [(true, false), (false, false), (true, true)] {
            assert_eq!(format.grammar(&tools, at_least_one, reasoning_open), None);
        }
    }

    #[test]
    fn a_closing_terminal_closes_only_where_the_trailer_ends_before_it() {
        let format = table(named(closing_f()));
        assert_eq!(
            run(&format, "<c><n=f>{\"a\": 1} </f>\n</c>Done."),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{\"a\": 1}"),
                wrapper(" "),
                end("</f>\n</c>"),
                content("Done."),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c><n=f>{\"a\": 1} x y </f>\n</c>Done."),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{\"a\": 1}"),
                wrapper(" "),
                Event::Malformed {
                    text: Text::uncounted("x y"),
                    why: MalformedReason::TextAfterTheArguments,
                },
                wrapper(" "),
                end("</f>\n</c>"),
                content("Done."),
                finish(1),
            ],
            "the whitespace between two words after the arguments is the model's"
        );
        let events = run_after(
            &format,
            "",
            "<c><n=f>{\"a\": 1}</c>x</f></c>",
            EngineFinish::Stop,
        );
        assert_eq!(
            events,
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{\"a\": 1}"),
                Event::Malformed {
                    text: Text::uncounted("</c>x"),
                    why: MalformedReason::TextAfterTheArguments,
                },
                end("</f></c>"),
                finish(1),
            ],
            "a close without the trailer is the call's text"
        );
        let events = run_after(&format, "", "<c><n=f>{}</c>", EngineFinish::Length);
        assert_eq!(
            events,
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                Event::Malformed {
                    text: Text::uncounted("</c>"),
                    why: MalformedReason::UnterminatedRegion,
                },
                left_open(CallEnd::Cut),
                Event::Finish {
                    reason: crate::event::FinishReason::Length,
                    tool_calls: 1,
                    reasoning_tokens: 0,
                },
            ],
            "a region the trailer never closed is cut by the end"
        );
    }

    #[test]
    fn a_refused_value_hands_what_follows_to_the_trailer() {
        let no_whole_value = || Event::Malformed {
            text: Text::default(),
            why: MalformedReason::InvalidArguments,
        };
        let format = table(named(closing_f()));
        assert_eq!(
            run(&format, "<c><n=f>{\"a\": 1</f>\n</c>Done."),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{\"a\": 1"),
                no_whole_value(),
                end("</f>\n</c>"),
                content("Done."),
                finish(1),
            ]
        );
        let format = table(named(Pattern([Atom::Boundary, lit("END")].into())));
        assert_eq!(
            run(&format, "<c><n=f>END</c>Done."),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                no_whole_value(),
                end("END</c>"),
                content("Done."),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c><n=f> END</c>Done."),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                Event::Dropped {
                    text: Text::uncounted(" "),
                    why: DropReason::Whitespace,
                },
                no_whole_value(),
                end("END</c>"),
                content("Done."),
                finish(1),
            ]
        );
    }

    #[test]
    fn a_refused_envelope_hands_what_follows_to_the_trailer() {
        let envelope = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: Arguments::Envelope {
                dialect: Dialect::default(),
                name: Path::new(["name"]),
                arguments: Path::new(["arguments"]),
            },
            trailer: closing_f(),
            word: word(),
            hold_cap: 64,
        });
        let format = table(envelope);
        let events = run(
            &format,
            "<c>{\"name\": \"f\", \"arguments\": {\"a\": 1</f>\n</c>Done.",
        );
        let ended = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallEnd { .. }))
            .expect("the call ends");
        let content_at = events
            .iter()
            .position(|event| matches!(event, Event::Content(_)))
            .expect("the text after the call is content");
        assert!(ended < content_at, "{events:#?}");
        let said: Vec<usize> = events
            .iter()
            .enumerate()
            .filter_map(|(at, event)| match event {
                Event::Malformed { .. } => Some(at),
                _ => None,
            })
            .collect();
        assert_eq!(said.len(), 1, "{events:#?}");
        assert!(said[0] < ended, "{events:#?}");
        assert!(
            matches!(
                &events[said[0]],
                Event::Malformed { text, why: MalformedReason::InvalidArguments } if text.text.is_empty()
            ),
            "{events:#?}"
        );
        let shown: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Content(text) => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(shown, "Done.", "{events:#?}");
        assert_eq!(
            run(
                &format,
                "<c>{\"name\": \"f\", \"arguments\": {\"a\": 1}</f>\n</c>Done.",
            ),
            [
                wrapper("<c>"),
                start("f", "{\"name\": \"f\", \"arguments\": "),
                arguments("{\"a\": 1}"),
                end(""),
                wrapper("</f>\n</c>"),
                content("Done."),
                finish(1),
            ],
            "the brace left off"
        );
        assert_eq!(
            run(
                &format,
                "<c>{\"name\": \"f\", \"arguments\": {\"a\": 1}, junk</f>\n</c>Done.",
            ),
            [
                wrapper("<c>"),
                start("f", "{\"name\": \"f\", \"arguments\": "),
                arguments("{\"a\": 1}"),
                end(", "),
                Event::Malformed {
                    text: Text::uncounted("junk"),
                    why: MalformedReason::TextAfterTheArguments,
                },
                wrapper("</f>\n</c>"),
                content("Done."),
                finish(1),
            ],
            "text where a member should be"
        );
        let long = " Done.".repeat(500);
        assert_eq!(
            run(
                &format,
                &format!("<c>{{\"name\": \"f\", \"arguments\": {{\"a\": 1}}, junk{long}</f>\n</c>")
            ),
            [
                wrapper("<c>"),
                start("f", "{\"name\": \"f\", \"arguments\": "),
                arguments("{\"a\": 1}"),
                end(", "),
                Event::Malformed {
                    text: Text::uncounted(format!("junk{long}")),
                    why: MalformedReason::TextAfterTheArguments,
                },
                wrapper("</f>\n</c>"),
                finish(1),
            ],
            "text where a member should be, with a long text before the trailer"
        );
        assert_eq!(
            run(
                &format,
                "<c>{\"name\": \"f\", \"arguments\": {\"a\": 1}, \"strict\": true</f>\n</c>Done.",
            ),
            [
                wrapper("<c>"),
                start("f", "{\"name\": \"f\", \"arguments\": "),
                arguments("{\"a\": 1}"),
                end(", \"strict\": true"),
                wrapper("</f>\n</c>"),
                content("Done."),
                finish(1),
            ],
            "a literal in another member runs into the trailer"
        );
    }

    #[test]
    fn an_envelope_starts_its_call_at_the_name_under_an_engine_that_starts_calls_there() {
        let format = table(intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: Arguments::Envelope {
                dialect: Dialect::default(),
                name: Path::new(["name"]),
                arguments: Path::new(["arguments"]),
            },
            trailer: closing_f(),
            word: word(),
            hold_cap: 64,
        }));
        let mut at_name = Declared::default();
        at_name.start_calls_at_name();
        assert_eq!(
            run_declared(
                &format,
                &at_name,
                "",
                "<c>{\"name\": \"f\", \"arguments\": {\"a\": 1}</f>\n</c>Done.",
                EngineFinish::Stop,
            ),
            [
                wrapper("<c>"),
                start("f", "{\"name\": \"f\""),
                Event::ToolCallArguments {
                    index: 0,
                    json: "{\"a\": 1}".to_string().into(),
                    source: Text::uncounted(", \"arguments\": {\"a\": 1}".to_owned()),
                },
                end(""),
                wrapper("</f>\n</c>"),
                content("Done."),
                finish(1),
            ],
        );
    }

    #[test]
    fn a_stop_closes_the_call_where_the_trailer_ends_with_the_stream() {
        let format = table(named(closing_f())).closes_at_stop("call");
        assert_eq!(
            run(&format, "<c><n=f>{}</f>"),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                end("</f>"),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c><n=f>{}"),
            [
                wrapper("<c>"),
                start("f", "<n=f>"),
                arguments("{}"),
                left_open(CallEnd::Stop),
                finish(1),
            ],
            "with no trailer the stop does not close the call, which is cut"
        );
    }

    #[test]
    fn an_envelope_names_its_call_and_a_literal_name_needs_no_header() {
        let envelope = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: Arguments::Envelope {
                dialect: Dialect::default(),
                name: Path::new(["name"]),
                arguments: Path::new(["arguments"]),
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        });
        assert_eq!(
            run(
                &table(envelope),
                "<c>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</c>"
            ),
            [
                wrapper("<c>"),
                start("f", "\n{\"name\": \"f\", \"arguments\": "),
                arguments("{\"a\": 1}"),
                end("}"),
                wrapper("\n</c>"),
                finish(1),
            ]
        );
        let literal = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Literal("lookup".into()),
            arguments: Arguments::Json(Dialect::default()),
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        });
        assert_eq!(
            run(&table(literal), "<c>[1, 2]</c>"),
            [
                wrapper("<c>"),
                start("lookup", ""),
                arguments("[1, 2]"),
                end("</c>"),
                finish(1),
            ]
        );
    }

    #[test]
    fn an_envelope_after_the_marker_reads_as_the_json_syntax_does() {
        let envelope = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Body,
            arguments: Arguments::Envelope {
                dialect: Dialect::default(),
                name: Path::new(["name"]),
                arguments: Path::new(["arguments"]),
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        });
        let json = crate::formats::qwen3(CallSyntax::Json);
        let shaped = crate::formats::qwen3(CallSyntax::Shaped(envelope));
        for output in [
            "<think>\nplan\n</think>\n\nSure.\n<tool_call>\n{\"name\": \"get_weather\", \
             \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "<tool_call>junk</tool_call><tool_call>{\"name\": \"f\", \"arguments\": {}}\
             </tool_call>",
            "<tool_call>{\"arguments\": {\"a\": 1}, \"name\": \"f\"}</tool_call>",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": [1, 2",
            "<tool_call>{\"name\": \"f\", \"arguments\": {}}x y</tool_call>",
            "<tool_call>{\"name\": \"f\"}<tool_call>{\"name\": \"g\", \"arguments\": 12abc}",
            "<tool_call>{\"name\": \"f\", \"arguments\": 12abc} x</tool_call>",
            "<tool_call>{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
        ] {
            for finish in [EngineFinish::Stop, EngineFinish::Length] {
                assert_eq!(
                    run_after(&shaped, "", output, finish.clone()),
                    run_after(&json, "", output, finish),
                    "{output:?}"
                );
            }
        }
    }

    fn word_run(capture: Option<Slot>) -> Atom {
        Atom::Run {
            class: word(),
            min: 1,
            max: None,
            greedy: true,
            capture,
        }
    }

    fn value() -> Atom {
        Atom::Run {
            class: Class::any(),
            min: 0,
            max: None,
            greedy: false,
            capture: Some(Slot::Value),
        }
    }

    fn spaces() -> Atom {
        Atom::Run {
            class: space(),
            min: 0,
            max: None,
            greedy: true,
            capture: None,
        }
    }

    fn ends_at(
        consume: impl IntoIterator<Item = Atom>,
        ahead: impl IntoIterator<Item = Atom>,
    ) -> End {
        End {
            consume: Pattern(consume.into_iter().collect()),
            ahead: Pattern(ahead.into_iter().collect()),
        }
    }

    fn tagged(ends: Vec<End>, trailer: Pattern) -> &'static CallShape {
        intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Literal("f".into()),
            arguments: Arguments::Params {
                tag: Pattern([lit("<k="), word_run(Some(Slot::Key)), lit(">"), value()].into()),
                ends: ends.into(),
                values: ValueParser::Raw,
            },
            trailer,
            word: word(),
            hold_cap: 64,
        })
    }

    fn closed_by_tag() -> Vec<End> {
        vec![ends_at([lit("</k>")], [])]
    }

    fn member(json: &str, source: &str) -> Event<'static> {
        Event::ToolCallArguments {
            index: 0,
            json: json.to_string().into(),
            source: Text::uncounted(source.to_owned()),
        }
    }

    fn closed() -> Event<'static> {
        Event::ToolCallArguments {
            index: 0,
            json: "}".into(),
            source: Text::default(),
        }
    }

    #[test]
    fn each_parameter_is_written_when_its_value_ends_and_text_between_is_skipped() {
        let format = table(tagged(closed_by_tag(), Pattern::default()));
        assert_eq!(
            run(&format, "<c>junk<k=a>1</k> mid <k=b>x y</k>tail</c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                wrapper("junk"),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper(" mid "),
                member(", \"b\": \"x y\"", "<k=b>x y</k>"),
                wrapper("tail"),
                closed(),
                end("</c>"),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{}", ""),
                end("</c>"),
                finish(1),
            ],
            "a call with no parameter has an empty object"
        );
    }

    #[test]
    fn a_tag_that_does_not_match_is_passed_over_from_its_next_character() {
        let format = table(tagged(closed_by_tag(), Pattern::default()));
        assert_eq!(
            run(&format, "<c><k=a b>1</k><k=c>2</k></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                wrapper("<k=a b>1</k>"),
                member("{\"c\": 2}", "<k=c>2</k>"),
                end("</c>"),
                finish(1),
            ]
        );
        assert_eq!(
            run(&format, "<c><k=a>1<k=b>2</k></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": \"1<k=b>2\"}", "<k=a>1<k=b>2</k>"),
                end("</c>"),
                finish(1),
            ],
            "without a lookahead end, the first tag's value runs to the first close"
        );
    }

    #[test]
    fn a_value_ends_where_the_next_tag_begins_when_an_end_looks_ahead_at_it() {
        let ends = vec![ends_at([lit("</k>")], []), ends_at([], [lit("<k=")])];
        let format = table(tagged(ends, Pattern::default()));
        assert_eq!(
            run(&format, "<c><k=a>1<k=b>2</k></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1, \"b\": 2}", "<k=a>1<k=b>2</k>"),
                end("</c>"),
                finish(1),
            ],
            "the first value ends before the next tag, which the lookahead does not take"
        );
        assert_eq!(
            run(&format, "<c><k=a>1<k=b>2</c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1"),
                wrapper("<k=b>2"),
                closed(),
                end("</c>"),
                finish(1),
            ],
            "the last value never ends: no parameter, as at the end of the call's text"
        );
    }

    #[test]
    fn a_key_written_twice_is_written_again_and_values_are_typed_by_the_tools() {
        let format = table(tagged(closed_by_tag(), Pattern::default()));
        assert_eq!(
            run(&format, "<c><k=a>1</k><k=a>2</k></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1, \"a\": 2}", "<k=a>1</k><k=a>2</k>"),
                end("</c>"),
                finish(1),
            ]
        );
        let declared = Declared::of(&[openai_protocol::common::Tool {
            tool_type: "function".to_string(),
            function: openai_protocol::common::Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(serde_json::json!({"type": "object", "properties": {
                    "s": {"type": "string"},
                    "n": {"type": "integer"},
                }})),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]);
        let events = run_declared(
            &format,
            &declared,
            "",
            "<c><k=s>5</k><k=n>5</k><k=x>5</k></c>",
            EngineFinish::Stop,
        );
        assert_eq!(
            events[2],
            member(
                "{\"s\": \"5\", \"n\": 5, \"x\": 5}",
                "<k=s>5</k><k=n>5</k><k=x>5</k>"
            ),
            "a declared string is its text; anything else is read as the tagged tables read it"
        );
    }

    #[test]
    fn a_cut_call_decides_what_it_holds_at_the_end_and_closes() {
        let ends = vec![ends_at([lit("</k>"), spaces()], [])];
        let format = table(tagged(ends, Pattern::default()));
        let length = Event::Finish {
            reason: crate::event::FinishReason::Length,
            tool_calls: 1,
            reasoning_tokens: 0,
        };
        let events = run_after(&format, "", "<c><k=a>1</k>  <k=b>2", EngineFinish::Length);
        assert_eq!(
            events,
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1}", "<k=a>1</k>  "),
                malformed("<k=b>2"),
                left_open(CallEnd::Cut),
                length.clone(),
            ],
            "the parameter whose end waited for more whitespace is whole at the end, the object \
             closes over it, and the one the cut left open is the cut's marker, its bytes \
             malformed, not wrapping"
        );
        assert_eq!(
            run_after(&format, "", "<c><k=b>2", EngineFinish::Length),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{}", ""),
                malformed("<k=b>2"),
                left_open(CallEnd::Cut),
                length.clone(),
            ],
            "a call cut before any parameter finished closes with no arguments and says the cut"
        );
        assert_eq!(
            run_after(&format, "", "<c><k=a>1</k>\n<k", EngineFinish::Length),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1}", "<k=a>1</k>\n"),
                malformed("<k"),
                left_open(CallEnd::Cut),
                length.clone(),
            ],
            "a start of the trigger the cut left unfinished is the cut's marker, not wrapping"
        );
        assert_eq!(
            run_after(&format, "", "<c><k=a>1</k>\n", EngineFinish::Length),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1}", "<k=a>1</k>\n"),
                malformed(""),
                left_open(CallEnd::Cut),
                length,
            ],
            "a cut between parameters is said with a marker of no bytes, as the tagged syntax says it"
        );
        let stopped = table(tagged(closed_by_tag(), Pattern::default())).closes_at_stop("call");
        assert_eq!(
            run(&stopped, "<c><k=a>1</k>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1}", "<k=a>1</k>"),
                end(""),
                finish(1),
            ],
            "the stream's stop closes the call and its object"
        );
    }

    #[test]
    fn parameters_end_where_the_trailer_begins() {
        let format = table(tagged(closed_by_tag(), closing_f()));
        assert_eq!(
            run(&format, "<c><k=a>1</k>\n</f>\n</c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper("\n</f>\n"),
                closed(),
                end("</c>"),
                finish(1),
            ],
            "the trailer's bytes were passed over as they came"
        );
        assert_eq!(
            run(&format, "<c><k=a>1</c><k=b>2</k></f></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": \"1</c><k=b>2\"", "<k=a>1</c><k=b>2</k>"),
                wrapper("</f>"),
                closed(),
                end("</c>"),
                finish(1),
            ],
            "a close the trailer does not end at is the call's text"
        );
        assert_eq!(
            run(&format, "<c><k=a>1</f></c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                wrapper("<k=a>1"),
                member("{}", ""),
                end("</f></c>"),
                finish(1),
            ],
            "a value the trailer cut short is no parameter; the trailer's bytes are the end's"
        );
    }

    #[test]
    fn a_stop_closes_tagged_parameters_wherever_the_trailer_stands() {
        let format = table(tagged(closed_by_tag(), closing_f())).closes_at_stop("call");
        assert_eq!(
            run(&format, "<c><k=a>1</k>\n</c>"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper("\n</c>"),
                closed(),
                end(""),
                finish(1),
            ],
            "a close the trailer does not end at is the call's text, and the stop closes the call"
        );
        assert_eq!(
            run(&format, "<c><k=a>1</k>\n</f>\n"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper("\n</f>\n"),
                closed(),
                end(""),
                finish(1),
            ],
            "a trailer that ends with the stream closes the call as before"
        );
        assert_eq!(
            run(&format, "<c><k=a>1</k><k=b>2"),
            [
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper("<k=b>2"),
                closed(),
                end(""),
                finish(1),
            ],
            "a parameter the stop came inside is no parameter, as at the end of the text"
        );
        let cut = |reason, ended| {
            vec![
                wrapper("<c>"),
                start("f", ""),
                member("{\"a\": 1", "<k=a>1</k>"),
                wrapper("\n</c>"),
                closed(),
                malformed(""),
                left_open(ended),
                Event::Finish {
                    reason,
                    tool_calls: 1,
                    reasoning_tokens: 0,
                },
            ]
        };
        assert_eq!(
            run(
                &table(tagged(closed_by_tag(), closing_f())),
                "<c><k=a>1</k>\n</c>"
            ),
            cut(crate::event::FinishReason::Stop, CallEnd::Stop),
            "without the row the stop does not close the region, which is cut and closes as at \
             the end of the text, saying the cut once before its end"
        );
        assert_eq!(
            run_after(&format, "", "<c><k=a>1</k>\n</c>", EngineFinish::Length),
            cut(crate::event::FinishReason::Length, CallEnd::Cut),
            "a stream cut for length closes the call as at the end of the text"
        );
    }

    #[test]
    fn a_parameters_shape_is_checked() {
        let check = |ends: Vec<End>, trailer: Pattern| {
            CallShape {
                header: Pattern::default(),
                name: NameSource::Literal("f".into()),
                arguments: Arguments::Params {
                    tag: Pattern([lit("<k="), word_run(Some(Slot::Key)), lit(">"), value()].into()),
                    ends: ends.into(),
                    values: ValueParser::Raw,
                },
                trailer,
                word: word(),
                hold_cap: 64,
            }
            .check()
        };
        assert_eq!(check(closed_by_tag(), closing_f()), Ok(()));
        assert_eq!(
            check(Vec::new(), Pattern::default()),
            Err(ShapeError::NoEnds)
        );
        let ahead = vec![ends_at([lit("</k>")], []), ends_at([], [lit("<k=")])];
        assert_eq!(check(ahead.clone(), Pattern::default()), Ok(()));
        assert_eq!(
            check(ahead, closing_f()),
            Err(ShapeError::ReadsPastTheText(1)),
            "a lookahead could read the trailer, which ends the call's text"
        );
        let spaced = vec![ends_at([lit("</k>"), spaces()], [])];
        assert_eq!(check(spaced.clone(), Pattern::default()), Ok(()));
        assert_eq!(
            check(spaced, closing_f()),
            Err(ShapeError::ReadsPastTheText(0)),
            "a run after the close reads past it, where the trailer may begin"
        );
        assert_eq!(
            check(closed_by_tag(), Pattern([lit(">!")].into())),
            Err(ShapeError::TrailerReadsTheEnd(0)),
            "the trailer could begin inside the close"
        );
        let skipping = Pattern(
            [
                Atom::Run {
                    class: Class::any(),
                    min: 0,
                    max: None,
                    greedy: false,
                    capture: None,
                },
                lit("</f>"),
            ]
            .into(),
        );
        assert_eq!(
            check(closed_by_tag(), skipping),
            Err(ShapeError::TrailerReadsTheEnd(0)),
            "the trailer could begin before the close and read it whole"
        );
        let shape = |tag: Vec<Atom>| CallShape {
            header: Pattern::default(),
            name: NameSource::Literal("f".into()),
            arguments: Arguments::Params {
                tag: Pattern(tag.into()),
                ends: closed_by_tag().into(),
                values: ValueParser::Raw,
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        };
        assert_eq!(
            shape(vec![word_run(Some(Slot::Key)), lit(">"), value()]).check(),
            Err(ShapeError::NoTrigger)
        );
        assert_eq!(
            shape(vec![lit("<k>"), value()]).check(),
            Err(ShapeError::Uncaptured(Slot::Key))
        );
        assert_eq!(
            shape(vec![lit("<k="), word_run(Some(Slot::Key)), lit(">")]).check(),
            Err(ShapeError::Uncaptured(Slot::Value))
        );
    }

    #[derive(Debug)]
    struct Strict;

    fn integer(schema: Option<Schema<'_>>) -> bool {
        schema.and_then(|schema| schema.property.get("type")) == Some(&serde_json::json!("integer"))
    }

    impl ValueRead for Strict {
        fn read(&self, parser: &ValueParser, text: &str, schema: Option<Schema<'_>>) -> String {
            let text = match parser {
                ValueParser::Text { strip: true } => text.trim(),
                _ => text,
            };
            match text.parse::<i64>() {
                Ok(number) if integer(schema) => number.to_string(),
                _ => serde_json::Value::String(text.to_string()).to_string(),
            }
        }

        fn streams(&self, _parser: &ValueParser, schema: Option<Schema<'_>>) -> bool {
            !integer(schema)
        }

        fn member(&self, raw: &str, schema: Option<Schema<'_>>) -> Option<String> {
            let text: String = serde_json::from_str(raw).ok()?;
            integer(schema)
                .then(|| text.parse::<i64>().ok())
                .flatten()
                .map(|number| number.to_string())
        }

        fn duplicates(&self) -> Duplicates {
            Duplicates::First
        }
    }

    fn tools() -> Declared {
        Declared::of(&[openai_protocol::common::Tool {
            tool_type: "function".to_string(),
            function: openai_protocol::common::Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(serde_json::json!({"type": "object", "properties": {
                    "n": {"type": "integer"},
                    "s": {"type": "string"},
                }})),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }])
    }

    #[test]
    fn a_tables_reader_holds_and_types_the_json_members_it_says() {
        let format = table(named(Pattern::default())).reads_values_with(Arc::new(Strict));
        let events = run_declared(
            &format,
            &tools(),
            "",
            "<c><n=f>{\"n\": \"5\", \"s\": \"5\", \"m\": [\"5\"], \"x\": \"1\"}</c>",
            EngineFinish::Stop,
        );
        assert_eq!(
            events[2],
            Event::ToolCallArguments {
                index: 0,
                json: "{\"n\": 5, \"s\": \"5\", \"m\": [\"5\"], \"x\": \"1\"}".into(),
                source: Text::uncounted(
                    "{\"n\": \"5\", \"s\": \"5\", \"m\": [\"5\"], \"x\": \"1\"}"
                ),
            },
            "the integer's string is held and written as the integer; the rest stream as written"
        );
        let broken = run_declared(
            &format,
            &tools(),
            "",
            "<c><n=f>{\"n\": \"5\", x}</c>",
            EngineFinish::Stop,
        );
        assert_eq!(
            broken[2..5],
            [
                Event::ToolCallArguments {
                    index: 0,
                    json: "{\"n\": 5, ".into(),
                    source: Text::uncounted("{\"n\": \"5\", "),
                },
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                },
                Event::ToolCallArguments {
                    index: 0,
                    json: "x}".into(),
                    source: Text::uncounted("x}"),
                },
            ],
            "a held string that closed before the bytes broke is typed at every cut, and the \
             bytes from the break on are the model's as written"
        );
        let mut engine = Engine::new(format, tools());
        let mut out = Events::new();
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: "<c><n=f>{\"s\": \"a\", \"n\": \"12",
                    spans: &[],
                },
                &mut out,
            )
            .expect("a delta");
        let sent: String = out
            .drain()
            .into_iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json),
                _ => None,
            })
            .collect();
        assert_eq!(
            sent, "{\"s\": \"a\", \"n\": ",
            "a held string waits for its close; the members before it are sent"
        );
    }

    #[test]
    fn a_tables_reader_reads_each_value_by_its_parser_and_may_keep_the_first_of_two() {
        let shape = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Literal("f".into()),
            arguments: Arguments::Params {
                tag: Pattern([lit("<k="), word_run(Some(Slot::Key)), lit(">"), value()].into()),
                ends: closed_by_tag().into(),
                values: ValueParser::Text { strip: true },
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 64,
        });
        let format = table(shape).reads_values_with(Arc::new(Strict));
        let events = run_declared(
            &format,
            &tools(),
            "",
            "<c><k=n> 7 </k><k=s> x </k><k=n>8</k></c>",
            EngineFinish::Stop,
        );
        assert_eq!(
            &events[2..],
            [
                member("{\"n\": 7, \"s\": \"x\"", "<k=n> 7 </k><k=s> x </k>"),
                Event::Malformed {
                    text: Text::uncounted("<k=n>8</k>"),
                    why: MalformedReason::KeyWrittenTwice,
                },
                closed(),
                end("</c>"),
                finish(1),
            ]
        );
    }

    #[test]
    fn a_key_is_found_among_the_keys_written_before_it_in_one_step() {
        use crate::{
            shape::STEPS,
            testing::{arguments, drive_to, malformed},
        };

        let format =
            table(tagged(closed_by_tag(), Pattern::default())).reads_values_with(Arc::new(Strict));
        let read = |format: &Format, parameters: usize, more: &str| {
            let members: String = (0..parameters)
                .map(|at| format!("<k=k{at}>1</k>"))
                .collect();
            let output = format!("<c>{members}{more}</c>");
            let events = drive_to(
                &mut Engine::new(format.clone(), tools()),
                "",
                &[output.as_str()],
                EngineFinish::Stop,
            );
            let written: serde_json::Value =
                serde_json::from_str(&arguments(&events)).expect("the arguments");
            (written, malformed(&events))
        };
        let steps: Vec<usize> = [125, 1_000, 8_000]
            .into_iter()
            .map(|parameters| {
                STEPS.with(|steps| steps.set(0));
                let (written, refused) = read(&format, parameters, "");
                assert_eq!(
                    written.as_object().map(|members| members.len()),
                    Some(parameters)
                );
                assert!(refused.is_empty(), "{refused:?}");
                STEPS.with(|steps| steps.get())
            })
            .collect();
        // `LISTED` (64) by value: each count is its parameters and 64 * 63 / 2 = 2_016 more.
        assert_eq!(steps, [2_141, 3_016, 10_016]);

        let plain = table(tagged(closed_by_tag(), Pattern::default()));
        STEPS.with(|steps| steps.set(0));
        let (_, refused) = read(&plain, 2, "<k=k0>2</k>");
        assert!(refused.is_empty(), "{refused:?}");
        assert_eq!(STEPS.with(|steps| steps.get()), 0);

        for (parameters, key) in [(2, 0), (200, 0), (200, 199)] {
            let again = format!("<k=k{key}>2</k>");
            let (written, refused) = read(&format, parameters, &again);
            assert_eq!(written[format!("k{key}")], "1", "k{key} of {parameters}");
            assert_eq!(
                refused,
                [(again, MalformedReason::KeyWrittenTwice)],
                "k{key} of {parameters}"
            );
        }
    }

    #[test]
    fn tokens_given_back_are_counted_in_the_outputs_order() {
        let format = table(named(Pattern::default()));
        let text = "a<c>b<c><n=f>{}</c>";
        // One token per character but the markers, each one token.
        let mut spans = Vec::new();
        let mut at = 0;
        for (token_id, piece) in (0..).zip([
            "a", "<c>", "b", "<c>", "<", "n", "=", "f", ">", "{", "}", "</c>",
        ]) {
            spans.push(TokenSpan {
                token_id,
                start: at,
                end: at + piece.len(),
                continued: false,
            });
            at += piece.len();
        }
        let mut engine = Engine::new(format, Declared::default());
        let mut out = Events::new();
        for input in [
            Input::Delta {
                token_ids: &[],
                text,
                spans: &spans,
            },
            Input::End {
                finish: EngineFinish::Stop,
            },
        ] {
            engine.feed(input, &mut out).expect("in order");
        }
        let counted: Vec<(String, Option<u32>)> = out
            .drain()
            .into_iter()
            .filter_map(|event| match event {
                Event::Content(text) | Event::Dropped { text, .. } => {
                    Some((text.text.into_owned(), text.tokens))
                }
                Event::ToolCallStart { source, .. }
                | Event::ToolCallArguments { source, .. }
                | Event::ToolCallEnd { source, .. } => {
                    Some((source.text.into_owned(), source.tokens))
                }
                _ => None,
            })
            .collect();
        let as_said: Vec<(&str, Option<u32>)> = counted
            .iter()
            .map(|(text, tokens)| (text.as_str(), *tokens))
            .collect();
        assert_eq!(
            as_said,
            [
                ("a<c>b", Some(3)),
                ("<c>", Some(1)),
                ("<n=f>", Some(5)),
                ("{}", Some(2)),
                ("</c>", Some(1)),
            ],
            "the given-back terminal's token counts where its first byte is shown"
        );
    }

    #[test]
    fn what_a_parameter_leaves_behind_it_stays_within_a_piece() {
        use crate::{
            shape::params::BEHIND,
            testing::{arguments, drive},
        };

        let format = table(tagged(closed_by_tag(), Pattern::default()));
        let read = |pieces: &[&str]| {
            arguments(&drive(
                &mut Engine::new(format.clone(), tools()),
                "",
                pieces,
            ))
        };
        let behind: Vec<usize> = [500, 2_000, 8_000]
            .into_iter()
            .map(|parameters| {
                let members: String = (0..parameters)
                    .map(|at| format!("<k=k{at}>€</k>"))
                    .collect();
                let output = format!("<c>{members}</c>");
                let mut pieces = Vec::new();
                let mut rest = output.as_str();
                while !rest.is_empty() {
                    let (piece, after) = rest.split_at(rest.floor_char_boundary(1_000));
                    pieces.push(piece);
                    rest = after;
                }
                let in_pieces = read(&pieces);
                BEHIND.with(|behind| behind.set(0));
                let in_one = read(&[output.as_str()]);
                let behind = BEHIND.with(|behind| behind.get());
                assert_eq!(in_one, in_pieces, "{parameters} parameters");
                let written: serde_json::Value =
                    serde_json::from_str(&in_one).expect("the arguments");
                assert_eq!(
                    written.as_object().map(|members| members.len()),
                    Some(parameters)
                );
                behind
            })
            .collect();
        assert_eq!(behind, [1_891_966, 7_964_158, 32_754_942]);
    }
}
