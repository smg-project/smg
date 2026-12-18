//! A response template may accept many spellings of a call. Structural tags need the
//! one the chat template renders so constraints follow the model's training text.
//! [`learn`] infers that [`Layout`] from probe conversations for tagged parameters.
//! Without a layout the table has no structural tag for calls.
//!
//! - Read each selected turn through the table after its prompt, up to the first stop.
//!   Require the probe's calls (names and typed arguments) or its answer, plus the
//!   probe's thought when requested, with no extra content or reasoning.
//! - Use events and shape captures to locate the parts, including the actual closing
//!   terminals when the template allows several. Calls and parameters must agree
//!   apart from tool names, keys and values. Parameters follow schema order.
//! - The parts must reproduce the calls byte for byte and agree across the applicable
//!   one-call, thought and answer probes. If the two-call probe is absent or reads as
//!   just its first call, learning from one call limits a tag to one call.
//!   The layout must pass [`Layout::check`].
//!
//! See [`Learned`] for when tags must write a thought first and [`NoLayout::code`]
//! for stable failure codes.

#[cfg(test)]
#[path = "../../tests/unit/to_symphony/layout/tests.rs"]
mod tests;

use std::{fmt, ops::Range};

use openai_protocol::common::Tool;
use serde_json::{json, Map, Value};
use symphony::{
    adapt,
    shape::{
        Arguments, CallLayout, CallShape, Class, End, Layout, LayoutError, Match, Matcher, Message,
        NameSource, Nested, Pattern, Segment, Slot, Spellings, Suffix, Verdict, Words, Written,
    },
    CallSyntax, Declared, DropReason, Engine, EngineFinish, Event, Events, Format, Input, Parser,
};

const ASK: &str = "Call the probe tools.";
const THOUGHT: &str = "Probe thought.";
const ANSWER: &str = "{\"probe\": 1}";
/// The keys of `fn_alpha`'s parameters, in the order of its schema.
const ALPHA_KEYS: [&str; 7] = ["s", "i", "n", "b", "a", "o", "z"];

/// Request `tools` for the probe. `fn_alpha` covers every JSON type and `fn_beta`
/// takes one string.
pub fn tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "fn_alpha",
                "description": "A probe tool with one parameter of each JSON type.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string"},
                        "i": {"type": "integer"},
                        "n": {"type": "number"},
                        "b": {"type": "boolean"},
                        "a": {"type": "array", "items": {"type": "integer"}},
                        "o": {"type": "object"},
                        "z": {"type": "string", "nullable": true},
                    },
                    "required": ["s", "i", "n", "b", "a", "o", "z"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fn_beta",
                "description": "A probe tool with one string parameter.",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        },
    ])
}

fn probe_calls() -> [Value; 2] {
    [
        json!({
            "id": "call_alpha",
            "type": "function",
            "function": {
                "name": "fn_alpha",
                "arguments": {
                    "s": "sigma", "i": 42, "n": 2.5, "b": true, "a": [1, 2], "o": {"m": "mu"},
                    "z": null,
                },
            },
        }),
        json!({
            "id": "call_beta",
            "type": "function",
            "function": {"name": "fn_beta", "arguments": {"q": "kappa"}},
        }),
    ]
}

/// Assistant message fields chat templates may read for reasoning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThoughtField {
    ReasoningContent,
    Reasoning,
    Thinking,
}

impl ThoughtField {
    /// Every field, in the order [`learn`] tries them.
    pub const ALL: [Self; 3] = [Self::ReasoningContent, Self::Reasoning, Self::Thinking];

    pub fn key(self) -> &'static str {
        match self {
            Self::ReasoningContent => "reasoning_content",
            Self::Reasoning => "reasoning",
            Self::Thinking => "thinking",
        }
    }
}

/// One conversation of the probe, which the chat template renders with the probe's [`tools`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Case {
    /// The user's message, with the generation prompt: the prompt every turn below follows.
    Prompt,
    /// The user's message and an assistant turn with the probe's two calls.
    Calls,
    /// The same turn with its first call alone.
    OneCall,
    /// The user's message and an assistant turn with the probe's JSON answer.
    Answer,
    /// [`Case::Calls`] with the probe's thought in a field.
    ThoughtCalls(ThoughtField),
    /// [`Case::OneCall`] with the probe's thought in a field.
    ThoughtOneCall(ThoughtField),
    /// [`Case::Answer`] with the probe's thought in a field.
    ThoughtAnswer(ThoughtField),
}

impl Case {
    /// Every case, the prompt first.
    pub const ALL: [Self; 13] = [
        Self::Prompt,
        Self::Calls,
        Self::OneCall,
        Self::Answer,
        Self::ThoughtCalls(ThoughtField::ReasoningContent),
        Self::ThoughtCalls(ThoughtField::Reasoning),
        Self::ThoughtCalls(ThoughtField::Thinking),
        Self::ThoughtOneCall(ThoughtField::ReasoningContent),
        Self::ThoughtOneCall(ThoughtField::Reasoning),
        Self::ThoughtOneCall(ThoughtField::Thinking),
        Self::ThoughtAnswer(ThoughtField::ReasoningContent),
        Self::ThoughtAnswer(ThoughtField::Reasoning),
        Self::ThoughtAnswer(ThoughtField::Thinking),
    ];

    /// Cases with a thought append the field name, e.g. `calls+reasoning_content`.
    pub fn name(self) -> String {
        match self {
            Self::Prompt => "prompt".to_owned(),
            Self::Calls => "calls".to_owned(),
            Self::OneCall => "one_call".to_owned(),
            Self::Answer => "answer".to_owned(),
            Self::ThoughtCalls(field) => format!("calls+{}", field.key()),
            Self::ThoughtOneCall(field) => format!("one_call+{}", field.key()),
            Self::ThoughtAnswer(field) => format!("answer+{}", field.key()),
        }
    }

    /// Request `messages`. If the chat template raises on object arguments, render them
    /// as compact JSON text instead, as in `scripts/record_chat_template_renders.py`.
    pub fn messages(self) -> Value {
        let user = json!({"role": "user", "content": ASK});
        let [alpha, beta] = probe_calls();
        let (thought, key, body) = match self {
            Self::Prompt => return json!([user]),
            Self::Calls => (None, "tool_calls", json!([alpha, beta])),
            Self::OneCall => (None, "tool_calls", json!([alpha])),
            Self::Answer => (None, "content", json!(ANSWER)),
            Self::ThoughtCalls(field) => (Some(field), "tool_calls", json!([alpha, beta])),
            Self::ThoughtOneCall(field) => (Some(field), "tool_calls", json!([alpha])),
            Self::ThoughtAnswer(field) => (Some(field), "content", json!(ANSWER)),
        };
        let mut turn = Map::new();
        turn.insert("role".to_owned(), json!("assistant"));
        if let Some(field) = thought {
            turn.insert(field.key().to_owned(), json!(THOUGHT));
        }
        turn.insert(key.to_owned(), body);
        json!([user, turn])
    }

    pub fn generation_prompt(self) -> bool {
        self == Self::Prompt
    }

    fn thinking(self, field: ThoughtField) -> Self {
        match self {
            Self::Calls => Self::ThoughtCalls(field),
            Self::OneCall => Self::ThoughtOneCall(field),
            Self::Answer => Self::ThoughtAnswer(field),
            other => other,
        }
    }
}

impl fmt::Display for Case {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.name())
    }
}

/// Why [`learn`] could not infer a layout.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum NoLayout {
    /// Layouts only support shaped calls with tagged parameters.
    #[error("the table's calls are not tagged parameters given as data")]
    Calls,
    /// An invalid table cannot run in the engine.
    #[error("the table is not valid: {0}")]
    Table(String),
    /// A case the layout needs has no rendering: the chat template raised, or it was not rendered.
    #[error("the chat template has no rendering of {0}")]
    Unrendered(Case),
    /// Without the prompt prefix, the model's part of the rendering is unknown.
    #[error("the rendering of {0} does not begin with the prompt's")]
    Prompt(Case),
    /// The table failed to read the turn or read a different message than the probe sent.
    #[error("the rendering of {case} reads back as {read}, not as the probe's message")]
    ReadBack { case: Case, read: String },
    /// A part varies between calls, parameters or probe turns.
    #[error("the {0} is not written alike in every call and turn")]
    Uneven(&'static str),
    /// Text shared across tools contains a probe tool's name outside a name slot.
    #[error("the {0} names a tool where the layout has no place for its name")]
    Named(&'static str),
    /// The parameter order differs from the tool schema.
    #[error("the parameters are not written in the order of the tool's schema")]
    Order,
    /// Numbers, lists and objects must be JSON. The pair `true`, `null` must use JSON or Python.
    #[error("the {0} is spelled in a way a layout does not write")]
    Spelling(&'static str),
    /// The events cannot be split into parts that reproduce the turn. Tags write transitions,
    /// so thought suffixes and prefixes before answer openers must contain no table markers.
    #[error("the parts taken from the rendering of {0} do not write it again")]
    Unexplained(Case),
    /// The inferred layout failed [`Layout::check`].
    #[error("the layout does not fit the table: {0}")]
    Unfit(LayoutError),
}

impl NoLayout {
    /// Stable code matching the variant name.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Calls => "Calls",
            Self::Table(_) => "Table",
            Self::Unrendered(_) => "Unrendered",
            Self::Prompt(_) => "Prompt",
            Self::ReadBack { .. } => "ReadBack",
            Self::Uneven(_) => "Uneven",
            Self::Named(_) => "Named",
            Self::Order => "Order",
            Self::Spelling(_) => "Spelling",
            Self::Unexplained(_) => "Unexplained",
            Self::Unfit(_) => "Unfit",
        }
    }
}

/// If `thinks_first` is set, tags write a thought first unless the prompt opened one.
/// Set it when neither plain call turn renders, or when the template opens its own
/// thought before plain calls and either does the same for the plain answer or leaves
/// that answer unrendered. When both plain turns render, they must agree on whether
/// to open a thought.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Learned {
    pub layout: Layout,
    /// Whether to start with a thought, as described on [`Learned`].
    pub thinks_first: bool,
}

impl Learned {
    /// Apply the layout and mark [`Format::thinks_first`] when learned.
    pub fn apply(self, format: Format) -> Format {
        let format = format.with_layout(self.layout);
        if self.thinks_first {
            format.thinks_first()
        } else {
            format
        }
    }
}

/// Learn a layout for `format`. Render each [`Case`] with [`tools`], [`Case::messages`]
/// and a generation prompt only for [`Case::Prompt`]. Return `None` from `render` if
/// the template raised or the case was not rendered. Supply stop token texts as for
/// [`compile`](super::compile). The first nonempty stop in a turn ends it.
pub fn learn(
    format: &Format,
    stops: &[&str],
    render: impl Fn(Case) -> Option<String>,
) -> Result<Learned, NoLayout> {
    let shape = match format.call_syntax() {
        Some(CallSyntax::Shaped(shape)) => *shape,
        _ => return Err(NoLayout::Calls),
    };
    let Arguments::Params { tag, ends, .. } = &shape.arguments else {
        return Err(NoLayout::Calls);
    };
    format.validate().map_err(NoLayout::Table)?;
    let tools: Vec<Tool> = serde_json::from_value(tools()).unwrap_or_default();
    let prompt = render(Case::Prompt).ok_or(NoLayout::Unrendered(Case::Prompt))?;
    Learner {
        format,
        shape,
        tag,
        ends,
        stops,
        declared: Declared::of(&tools),
        prompt,
        render: &render,
    }
    .learn()
}

/// One line for logs and pinned lists, with `{name}`, `{key}` and `{value}` placeholders.
pub fn summary(layout: &Layout) -> String {
    let call = &layout.call;
    let message = |message: Option<&Message>| match message {
        None => "none".to_owned(),
        Some(message) => format!(
            "before {:?}{} after {:?}{}",
            message.before,
            message
                .close
                .as_ref()
                .map_or_else(String::new, |close| format!(" close {close:?}")),
            message.after,
            if message.stops { " stops" } else { "" }
        ),
    };
    format!(
        "lead {:?} header {:?} before {:?} parameter {:?} between {:?} after {:?} trailer {:?} \
         close {:?}; between calls {:?}; after calls {:?}; values {:?} {:?}; thought {}; answer {}",
        spelled(&call.lead),
        spelled(&call.header),
        call.before,
        spelled(&call.parameter),
        call.between,
        call.after,
        call.trailer,
        call.close,
        layout.between_calls,
        layout.after_calls,
        layout.values.words,
        layout.values.nested,
        message(layout.thought.as_ref()),
        message(layout.answer.as_ref()),
    )
}

fn spelled(written: &Written) -> String {
    written
        .0
        .iter()
        .map(|segment| match segment {
            Segment::Lit(text) => text.to_string(),
            Segment::Slot(Slot::Name) => "{name}".to_owned(),
            Segment::Slot(Slot::Key) => "{key}".to_owned(),
            Segment::Slot(Slot::Value) => "{value}".to_owned(),
            Segment::Index => "{index}".to_owned(),
        })
        .collect()
}

struct Learner<'a, R> {
    format: &'a Format,
    shape: &'static CallShape,
    tag: &'static Pattern,
    ends: &'static [End],
    stops: &'a [&'a str],
    declared: Declared,
    prompt: String,
    render: &'a R,
}

/// Event ranges are byte offsets in the output between the prompt and the first stop.
struct Reading {
    case: Case,
    output: String,
    events: Vec<(Range<usize>, Event<'static>)>,
}

#[derive(Debug, PartialEq)]
struct Said {
    reasoning: Option<String>,
    content: Option<String>,
    calls: Vec<(String, Value)>,
}

impl Said {
    fn probe(calls: usize, thought: bool) -> Self {
        let called = probe_calls()
            .into_iter()
            .take(calls)
            .map(|call| {
                let function = &call["function"];
                let name = function["name"].as_str().unwrap_or_default().to_owned();
                (name, function["arguments"].clone())
            })
            .collect();
        Self {
            reasoning: thought.then(|| THOUGHT.to_owned()),
            content: (calls == 0).then(|| ANSWER.to_owned()),
            calls: called,
        }
    }

    fn describe(&self) -> String {
        let calls: Vec<Value> = self
            .calls
            .iter()
            .map(|(name, arguments)| json!({"name": name, "arguments": arguments}))
            .collect();
        json!({"reasoning": self.reasoning, "content": self.content, "calls": calls}).to_string()
    }
}

struct Call {
    name: String,
    terminal: Range<usize>,
    header: Range<usize>,
    name_at: Option<Range<usize>>,
    params: Vec<Param>,
    /// Where the trailer starts, in the text from the last parameter to the close.
    trailer_at: usize,
    /// Empty when a stream stop closed the call.
    close: Range<usize>,
}

/// `span` includes the tag through the matched end of the value.
struct Param {
    span: Range<usize>,
    key: Range<usize>,
    value: Range<usize>,
}

/// No `open` when the prompt opened the thought.
struct Thought {
    open: Option<Range<usize>>,
    close: Range<usize>,
}

/// No `open` when the turn starts in the answer region, no `close` when a stop ends it.
struct Answer {
    open: Option<Range<usize>>,
    text: Range<usize>,
    close: Option<Range<usize>>,
}

impl Answer {
    fn start(&self) -> usize {
        self.open
            .as_ref()
            .map_or(self.text.start, |open| open.start)
    }
}

/// `region` runs from the answer's opener (or text) to the turn's end. `plain` means
/// no probe thought was supplied. `opened` means the turn opened a thought itself.
struct Answered {
    message: Message,
    region: String,
    plain: bool,
    opened: bool,
}

struct Calls {
    reading: Reading,
    calls: Vec<Call>,
    thought: Option<Thought>,
}

/// `many` distinguishes both calls from just the first. `field` identifies the probe thought.
struct Turn {
    calls: Calls,
    many: bool,
    field: Option<ThoughtField>,
}

impl Turn {
    fn new(calls: Calls, many: bool, field: Option<ThoughtField>) -> Self {
        Self { calls, many, field }
    }
}

impl<R: Fn(Case) -> Option<String>> Learner<'_, R> {
    fn learn(&self) -> Result<Learned, NoLayout> {
        let turn = self.calls()?;
        let mut layout = call_layout(&turn.calls)?;
        unnamed(&layout)?;
        if turn.many {
            self.check_one_call(&turn, &layout)?;
        }
        let (thought, field) = match turn.field {
            Some(field) => (held(&turn.calls), Some(field)),
            None => self.thought(&turn.calls, &layout)?,
        };
        if thought
            .as_ref()
            .is_some_and(|thought| self.marked(&thought.after))
        {
            let case = turn.calls.reading.case;
            return Err(NoLayout::Unexplained(match (turn.field, field) {
                (None, Some(field)) => case.thinking(field),
                _ => case,
            }));
        }
        layout.thought = thought;
        unnamed(&layout)?;
        let answer = self.answer(&layout, field)?;
        layout.answer = Some(answer.message);
        unnamed(&layout)?;
        if let (Some(field), true) = (field, answer.plain) {
            self.check_thought_answer(field, &layout, &answer.region)?;
        }
        layout.check(self.format).map_err(NoLayout::Unfit)?;
        let opened = |thought: Option<&Thought>| thought.is_some_and(|t| t.open.is_some());
        let thinks_first = match turn.field {
            Some(_) => true,
            None => {
                let calls = opened(turn.calls.thought.as_ref());
                if answer.plain && answer.opened != calls {
                    return Err(NoLayout::Uneven("thought"));
                }
                calls
            }
        };
        Ok(Learned {
            layout,
            thinks_first,
        })
    }

    /// If neither plain call turn renders, try thought fields in order until the
    /// thought and calls read back together.
    fn calls(&self) -> Result<Turn, NoLayout> {
        if let Some(turn) = self.calls_in(None)? {
            return Ok(turn);
        }
        for field in ThoughtField::ALL {
            if let Some(turn) = self.calls_in(Some(field))? {
                return Ok(turn);
            }
        }
        Err(NoLayout::Unrendered(Case::Calls))
    }

    /// Try one call when the two-call turn is absent or reads back as just the first.
    /// With a thought, `Prompt` and `ReadBack` errors also allow a one-call attempt.
    /// Skip fields that do not yield the probe thought and calls.
    fn calls_in(&self, field: Option<ThoughtField>) -> Result<Option<Turn>, NoLayout> {
        let thought = field.is_some();
        let case = |case: Case| field.map_or(case, |field| case.thinking(field));
        let skip = |error: &NoLayout| match error {
            NoLayout::Unrendered(_) => true,
            NoLayout::Prompt(_) | NoLayout::ReadBack { .. } => thought,
            _ => false,
        };
        let mut first_only = false;
        match self.read(case(Case::Calls)) {
            Ok(reading) => {
                let read = said(&reading);
                if read == Said::probe(2, thought) {
                    let calls = self.cut(reading)?;
                    return Ok(Some(Turn::new(calls, true, field)));
                }
                if read != Said::probe(1, thought) {
                    if thought {
                        return Ok(None);
                    }
                    return Err(NoLayout::ReadBack {
                        case: Case::Calls,
                        read: read.describe(),
                    });
                }
                first_only = true;
            }
            Err(error) if skip(&error) => {}
            Err(error) => return Err(error),
        }
        match self.read(case(Case::OneCall)) {
            Ok(reading) => {
                let read = said(&reading);
                if read == Said::probe(1, thought) {
                    let calls = self.cut(reading)?;
                    return Ok(Some(Turn::new(calls, false, field)));
                }
                if thought {
                    return Ok(None);
                }
                Err(NoLayout::ReadBack {
                    case: Case::OneCall,
                    read: read.describe(),
                })
            }
            // If the plain two-call turn gave only the first call, the one-call turn is required.
            Err(error) if skip(&error) && (thought || !first_only) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn read(&self, case: Case) -> Result<Reading, NoLayout> {
        let rendering = (self.render)(case).ok_or(NoLayout::Unrendered(case))?;
        let turn = rendering
            .strip_prefix(self.prompt.as_str())
            .ok_or(NoLayout::Prompt(case))?;
        let end = self
            .stops
            .iter()
            .filter(|stop| !stop.is_empty())
            .filter_map(|stop| turn.find(stop))
            .min()
            .unwrap_or(turn.len());
        let output = turn[..end].to_owned();
        let mut engine = Engine::new(self.format.clone(), self.declared.clone());
        let mut out = Events::new();
        let prompt = Input::Prompt {
            token_ids: &[],
            text: &self.prompt,
        };
        let delta = Input::Delta {
            token_ids: &[],
            text: &output,
            spans: &[],
        };
        let end = Input::End {
            finish: EngineFinish::Stop,
        };
        let fed = engine
            .feed(prompt, &mut out)
            .and_then(|()| engine.feed(delta, &mut out))
            .and_then(|()| engine.feed(end, &mut out));
        if let Err(error) = fed {
            return Err(NoLayout::ReadBack {
                case,
                read: error.to_string(),
            });
        }
        // Events account for every output byte once, in order, so their spans are contiguous.
        if out.text() != output {
            return Err(NoLayout::Unexplained(case));
        }
        let mut events = Vec::new();
        let mut at = 0;
        for event in out.into_owned().drain() {
            let length = bytes_of(&event).len();
            events.push((at..at + length, event));
            at += length;
        }
        Ok(Reading {
            case,
            output,
            events,
        })
    }

    fn cut(&self, reading: Reading) -> Result<Calls, NoLayout> {
        let calls = self
            .cut_calls(&reading)
            .ok_or(NoLayout::Unexplained(reading.case))?;
        let thought = thought_of(&reading, calls[0].terminal.start);
        Ok(Calls {
            reading,
            calls,
            thought,
        })
    }

    /// The dropped bytes directly before a call start must be its terminal.
    /// Start, argument and end events supply the header, tagged parameters (with key
    /// and value captures) and close. Return `None` if the events cannot be split this way.
    fn cut_calls(&self, reading: &Reading) -> Option<Vec<Call>> {
        let output = reading.output.as_str();
        let mut calls: Vec<Call> = Vec::new();
        for (at, (range, event)) in reading.events.iter().enumerate() {
            match event {
                Event::ToolCallStart { name, .. } => {
                    let (terminal, before) = &reading.events[at.checked_sub(1)?];
                    if !matches!(before, Event::Dropped { .. })
                        || terminal.is_empty()
                        || terminal.end != range.start
                    {
                        return None;
                    }
                    calls.push(Call {
                        name: name.clone(),
                        terminal: terminal.clone(),
                        header: range.clone(),
                        name_at: self.header_name(output, range.clone())?,
                        params: Vec::new(),
                        trailer_at: range.end,
                        close: range.end..range.end,
                    });
                }
                Event::ToolCallArguments { .. } if !range.is_empty() => {
                    let param = self.param(output, range.clone())?;
                    calls.last_mut()?.params.push(param);
                }
                Event::ToolCallEnd { .. } => {
                    let call = calls.last_mut()?;
                    let last = call.params.last().map_or(call.header.end, |p| p.span.end);
                    call.trailer_at = self.trailer_start(output, last, range.start)?;
                    call.close = range.clone();
                }
                _ => {}
            }
        }
        if calls.is_empty() || calls.iter().any(|call| call.params.is_empty()) {
            return None;
        }
        Some(calls)
    }

    /// `Some(None)` for a name supplied by the template itself.
    fn header_name(&self, output: &str, header: Range<usize>) -> Option<Option<Range<usize>>> {
        if !matches!(self.shape.name, NameSource::Header) {
            return Some(None);
        }
        let before = output[..header.start].chars().next_back();
        let found = matched(
            &self.shape.header,
            &[],
            &self.shape.word,
            before,
            &output[header.start..],
        )?;
        if found.end() != header.len() {
            return None;
        }
        let span = found.span(Slot::Name)?;
        Some(Some(header.start + span.start..header.start + span.end))
    }

    fn param(&self, output: &str, span: Range<usize>) -> Option<Param> {
        let before = output[..span.start].chars().next_back();
        let found = matched(
            self.tag,
            self.ends,
            &self.shape.word,
            before,
            &output[span.start..],
        )?;
        if found.end() != span.len() {
            return None;
        }
        let at = |slot: Slot| {
            let range = found.span(slot)?;
            Some(span.start + range.start..span.start + range.end)
        };
        Some(Param {
            key: at(Slot::Key)?,
            value: at(Slot::Value)?,
            span,
        })
    }

    /// Earliest trailer in `from..close` ending at the closing terminal or output end at a stop.
    /// Without a trailer, return `close`.
    fn trailer_start(&self, output: &str, from: usize, close: usize) -> Option<usize> {
        let trailer = &self.shape.trailer;
        if trailer.0.is_empty() {
            return Some(close);
        }
        let before = output[..from].chars().next_back();
        let mut search = Suffix::new(trailer, &self.shape.word, before).hold_cap(None);
        search.feed(&output[from..close]);
        let start = search.start(output[close..].chars().next())?;
        Some(from + start)
    }

    /// If both calls were learned and the one-call turn renders, it must reproduce
    /// the first call followed by the layout's suffix for the last call.
    fn check_one_call(&self, turn: &Turn, layout: &Layout) -> Result<(), NoLayout> {
        let case = turn
            .field
            .map_or(Case::OneCall, |field| Case::OneCall.thinking(field));
        let one = match self.read(case) {
            Ok(one) => one,
            Err(NoLayout::Unrendered(_)) => return Ok(()),
            Err(error) => return Err(error),
        };
        expect(&one, &Said::probe(1, turn.field.is_some()))?;
        let calls = &turn.calls;
        let first = &calls.calls[0];
        let end = match layout.call.close {
            Some(_) => first.close.end,
            None => first.close.start,
        };
        let written = format!("{}{}", &calls.reading.output[..end], layout.after_calls);
        if one.output != written {
            return Err(NoLayout::Uneven("turn with one call"));
        }
        Ok(())
    }

    /// Try fields in order for a thought that reads back with the calls. Its close and
    /// following text up to the first lead must agree with any thought in the base turn.
    /// The calls must match the layout. Fall back to the base turn's thought, if any.
    fn thought(
        &self,
        calls: &Calls,
        layout: &Layout,
    ) -> Result<(Option<Message>, Option<ThoughtField>), NoLayout> {
        let lead = &layout.call.lead;
        let one = layout.between_calls.is_none();
        let (case, count) = if one {
            (Case::OneCall, 1)
        } else {
            (Case::Calls, 2)
        };
        let held = held(calls);
        for field in ThoughtField::ALL {
            let Ok(reading) = self.read(case.thinking(field)) else {
                continue;
            };
            if said(&reading) != Said::probe(count, true) {
                continue;
            }
            let turn = self.cut(reading)?;
            let first = &turn.calls[0];
            let Some(thought) = &turn.thought else {
                continue;
            };
            let output = turn.reading.output.as_str();
            let mut message = around(output, thought, first.terminal.start);
            let first_lead = fill(lead, &first.name);
            let after = message
                .after
                .strip_suffix(first_lead.as_str())
                .ok_or(NoLayout::Uneven("lead"))?;
            message.after = after.into();
            if held
                .as_ref()
                .is_some_and(|held| held.after != message.after || held.close != message.close)
            {
                return Err(NoLayout::Uneven("thought"));
            }
            let from = first.terminal.start - first_lead.len();
            if write_calls(output, layout, &turn.calls) != output[from..] {
                return Err(NoLayout::Uneven("turn with the thought"));
            }
            return Ok((Some(message), Some(field)));
        }
        Ok((held, None))
    }

    /// Only an unrendered plain answer permits fallback to the learned thought field.
    /// After a thought, its suffix must come before the answer's prefix. The answer's
    /// suffix starts after its close, or after its text if the stream stop ends it.
    fn answer(&self, layout: &Layout, field: Option<ThoughtField>) -> Result<Answered, NoLayout> {
        let (reading, plain) = match (self.read(Case::Answer), field) {
            (Ok(reading), _) => (reading, true),
            (Err(NoLayout::Unrendered(_)), Some(field)) => {
                (self.read(Case::ThoughtAnswer(field))?, false)
            }
            (Err(error), _) => return Err(error),
        };
        expect(&reading, &Said::probe(0, !plain))?;
        let answer = answer_of(&reading).ok_or(NoLayout::Unexplained(reading.case))?;
        whole(&reading, &answer)?;
        let output = reading.output.as_str();
        let thought = thought_of(&reading, answer.start());
        let opened = thought
            .as_ref()
            .is_some_and(|thought| thought.open.is_some());
        let before = match thought {
            Some(thought) => {
                if closed_otherwise(layout, &output[thought.close.clone()]) {
                    return Err(NoLayout::Uneven("thought"));
                }
                let after = layout.thought.as_ref().map_or("", |m| &*m.after);
                output[thought.close.end..answer.start()]
                    .strip_prefix(after)
                    .ok_or(NoLayout::Uneven("thought"))?
            }
            None => &output[..answer.start()],
        };
        if answer.open.is_some() && self.marked(before) {
            return Err(NoLayout::Unexplained(reading.case));
        }
        let (after, stops) = match &answer.close {
            Some(close) => (&output[close.end..], false),
            None => (&output[answer.text.end..], true),
        };
        let message = Message {
            before: before.into(),
            after: after.into(),
            stops,
            close: answer
                .close
                .as_ref()
                .map(|close| output[close.clone()].into()),
        };
        Ok(Answered {
            message,
            region: output[answer.start()..].to_owned(),
            plain,
            opened,
        })
    }

    /// Whether `text` holds a terminal of the table: a marker its rows move on, or one it ignores.
    fn marked(&self, text: &str) -> bool {
        self.format
            .terminal_texts()
            .any(|terminal| !terminal.is_empty() && text.contains(terminal))
    }

    /// When the turn reads with reasoning, require the probe's thought and answer.
    /// The gap must equal the thought suffix plus the answer prefix. From the answer
    /// region onward, the bytes must match the plain turn.
    fn check_thought_answer(
        &self,
        field: ThoughtField,
        layout: &Layout,
        region: &str,
    ) -> Result<(), NoLayout> {
        let reading = match self.read(Case::ThoughtAnswer(field)) {
            Ok(reading) => reading,
            Err(NoLayout::Unrendered(_) | NoLayout::Prompt(_)) => return Ok(()),
            Err(error) => return Err(error),
        };
        // A template may render the thought with calls alone, leaving nothing to compare here.
        if said(&reading).reasoning.is_none() {
            return Ok(());
        }
        expect(&reading, &Said::probe(0, true))?;
        let answer = answer_of(&reading).ok_or(NoLayout::Unexplained(reading.case))?;
        let thought = thought_of(&reading, answer.start()).ok_or(NoLayout::Uneven("thought"))?;
        if closed_otherwise(layout, &reading.output[thought.close.clone()]) {
            return Err(NoLayout::Uneven("thought"));
        }
        let message = |message: Option<&Message>, at: fn(&Message) -> &str| {
            message.map_or(String::new(), |message| at(message).to_owned())
        };
        let written = format!(
            "{}{}",
            message(layout.thought.as_ref(), |m| &m.after),
            message(layout.answer.as_ref(), |m| &m.before),
        );
        if reading.output[thought.close.end..answer.start()] != written {
            return Err(NoLayout::Uneven("thought"));
        }
        if reading.output[answer.start()..] != *region {
            return Err(NoLayout::Uneven("answer"));
        }
        Ok(())
    }
}

fn call_layout(turn: &Calls) -> Result<Layout, NoLayout> {
    let Calls {
        reading,
        calls,
        thought,
    } = turn;
    let output = reading.output.as_str();
    let first = &calls[0];
    // After a thought, the gap to the first call's terminal belongs to the thought.
    let lead = match thought {
        Some(_) => Written::default(),
        None => named(&output[..first.terminal.start], &first.name),
    };
    let text = |range: Range<usize>| output[range].to_owned();
    let header = |call: &Call| {
        let places: Vec<(Range<usize>, Slot)> = call
            .name_at
            .iter()
            .map(|range| (range.clone(), Slot::Name))
            .collect();
        written(output, call.header.clone(), &places)
    };
    let parameter = |param: &Param| {
        let places = [
            (param.key.clone(), Slot::Key),
            (param.value.clone(), Slot::Value),
        ];
        written(output, param.span.clone(), &places)
    };
    let before = |call: &Call| text(call.header.end..call.params[0].span.start);
    let after = |call: &Call| {
        let last = call.params.last().map_or(call.header.end, |p| p.span.end);
        text(last..call.trailer_at)
    };
    let trailer = |call: &Call| text(call.trailer_at..call.close.start);
    let between: Vec<String> = calls
        .iter()
        .flat_map(|call| {
            call.params
                .windows(2)
                .map(|pair| text(pair[0].span.end..pair[1].span.start))
        })
        .collect();
    alike("header", calls.iter().map(header))?;
    alike(
        "parameter",
        calls
            .iter()
            .flat_map(|call| call.params.iter().map(parameter)),
    )?;
    alike("text before the parameters", calls.iter().map(before))?;
    alike("text between two parameters", between.iter())?;
    alike("text after the parameters", calls.iter().map(after))?;
    alike("trailer", calls.iter().map(trailer))?;
    let order: Vec<&str> = first
        .params
        .iter()
        .map(|param| &output[param.key.clone()])
        .collect();
    if order != ALPHA_KEYS {
        return Err(NoLayout::Order);
    }
    // If a stop closed the last call, an earlier close belongs to the gap between calls.
    let last = &calls[calls.len() - 1];
    let stopped = last.close.is_empty();
    if !stopped {
        alike("close", calls.iter().map(|call| text(call.close.clone())))?;
    }
    let between_calls = match calls.get(1) {
        Some(next) => {
            let from = if stopped {
                first.close.start
            } else {
                first.close.end
            };
            let gap = &output[from..next.terminal.start];
            let lead = fill(&lead, &next.name);
            let between = gap
                .strip_suffix(lead.as_str())
                .ok_or(NoLayout::Uneven("lead"))?;
            Some(Box::from(between))
        }
        None => None,
    };
    let layout = Layout {
        call: CallLayout {
            lead: lead.clone(),
            header: header(first),
            before: before(first).into(),
            parameter: parameter(&first.params[0]),
            between: between.first().cloned().unwrap_or_default().into(),
            after: after(first).into(),
            trailer: trailer(first).into(),
            close: (!stopped).then(|| text(last.close.clone()).into()),
        },
        between_calls,
        after_calls: output[last.close.end..].into(),
        values: spellings(output, first)?,
        thought: None,
        answer: None,
    };
    let from = first.terminal.start - fill(&lead, &first.name).len();
    if write_calls(output, &layout, calls) != output[from..] {
        return Err(NoLayout::Unexplained(reading.case));
    }
    Ok(layout)
}

fn bytes_of<'a>(event: &'a Event<'_>) -> &'a str {
    match event {
        Event::Content(text) | Event::Reasoning(text) => &text.text,
        Event::Dropped { text, .. }
        | Event::Malformed { text, .. }
        | Event::ToolCallStart { source: text, .. }
        | Event::ToolCallArguments { source: text, .. }
        | Event::ToolCallEnd { source: text, .. } => &text.text,
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => "",
    }
}

fn said(reading: &Reading) -> Said {
    let message = adapt::chat::message(0, reading.events.iter().map(|(_, event)| event)).message;
    Said {
        reasoning: message.reasoning_content.filter(|text| !text.is_empty()),
        content: message.content.filter(|text| !text.is_empty()),
        calls: message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|call| {
                let arguments = call
                    .function
                    .arguments
                    .and_then(|text| serde_json::from_str(&text).ok())
                    .unwrap_or(Value::Null);
                (call.function.name, arguments)
            })
            .collect(),
    }
}

fn expect(reading: &Reading, wanted: &Said) -> Result<(), NoLayout> {
    let read = said(reading);
    if read == *wanted {
        return Ok(());
    }
    Err(NoLayout::ReadBack {
        case: reading.case,
        read: read.describe(),
    })
}

/// The first thought must close by byte offset `before`. Dropped bytes immediately
/// before reasoning start and end supply the opener (if present) and close.
fn thought_of(reading: &Reading, before: usize) -> Option<Thought> {
    let events = &reading.events;
    let start = events
        .iter()
        .position(|(_, event)| matches!(event, Event::ReasoningStart))?;
    let end = start
        + events[start..]
            .iter()
            .position(|(_, event)| matches!(event, Event::ReasoningEnd))?;
    let marker = |at: Option<usize>| match at.map(|at| &events[at]) {
        Some((range, Event::Dropped { .. })) if !range.is_empty() => Some(range.clone()),
        _ => None,
    };
    let close = marker(end.checked_sub(1))?;
    if close.end > before {
        return None;
    }
    Some(Thought {
        open: marker(start.checked_sub(1)),
        close,
    })
}

/// A prompt-opened thought has no prefix. The suffix extends to the call terminal.
fn around(output: &str, thought: &Thought, call: usize) -> Message {
    let before = thought
        .open
        .as_ref()
        .map_or("", |open| &output[..open.start]);
    Message {
        before: before.into(),
        after: output[thought.close.end..call].into(),
        stops: false,
        close: Some(output[thought.close.clone()].into()),
    }
}

fn closed_otherwise(layout: &Layout, close: &str) -> bool {
    layout
        .thought
        .as_ref()
        .and_then(|thought| thought.close.as_deref())
        .is_some_and(|written| written != close)
}

fn held(calls: &Calls) -> Option<Message> {
    let first = calls.calls[0].terminal.start;
    let thought = calls.thought.as_ref()?;
    Some(around(&calls.reading.output, thought, first))
}

/// Look outward from the content for nonempty dropped bytes on each side.
/// Skip whitespace drops and stop at the first event that isn't a drop.
fn answer_of(reading: &Reading) -> Option<Answer> {
    let events = &reading.events;
    let first = events
        .iter()
        .position(|(_, event)| matches!(event, Event::Content(_)))?;
    let last = events
        .iter()
        .rposition(|(_, event)| matches!(event, Event::Content(_)))?;
    let marker = |(range, event): &(Range<usize>, Event)| match event {
        Event::Dropped { why, .. } if *why != DropReason::Whitespace && !range.is_empty() => {
            Some(Some(range.clone()))
        }
        Event::Dropped { .. } => None,
        _ => Some(None),
    };
    Some(Answer {
        open: events[..first].iter().rev().find_map(marker).flatten(),
        text: events[first].0.start..events[last].0.end,
        close: events[last + 1..].iter().find_map(marker).flatten(),
    })
}

/// Answer text must touch its opening and closing terminals when present.
/// Tags cannot reproduce a gap such as a trimmed newline.
fn whole(reading: &Reading, answer: &Answer) -> Result<(), NoLayout> {
    let opens = answer
        .open
        .as_ref()
        .is_none_or(|open| open.end == answer.text.start);
    let closes = answer
        .close
        .as_ref()
        .is_none_or(|close| close.start == answer.text.end);
    if opens && closes {
        Ok(())
    } else {
        Err(NoLayout::Unexplained(reading.case))
    }
}

/// `before` is the character preceding `text`. Match at the start, including any required end.
fn matched(
    pattern: &Pattern,
    ends: &[End],
    word: &Class,
    before: Option<char>,
    text: &str,
) -> Option<Match> {
    let mut matcher = Matcher::new(pattern, ends, word, before).hold_cap(None);
    let verdict = match matcher.feed(text) {
        Verdict::Pending => matcher.finish(),
        decided => decided,
    };
    match verdict {
        Verdict::Matched(found) => Some(found),
        Verdict::Pending | Verdict::NoMatch => None,
    }
}

/// The text of `output` at `range`, with the places at `places`: sorted, inside it, apart.
fn written(output: &str, range: Range<usize>, places: &[(Range<usize>, Slot)]) -> Written {
    let mut segments = Vec::new();
    let mut at = range.start;
    for (place, slot) in places {
        if place.start > at {
            segments.push(Segment::Lit(output[at..place.start].into()));
        }
        segments.push(Segment::Slot(*slot));
        at = place.end;
    }
    if range.end > at {
        segments.push(Segment::Lit(output[at..range.end].into()));
    }
    Written(segments.into())
}

fn named(text: &str, name: &str) -> Written {
    let places: Vec<(Range<usize>, Slot)> = text
        .match_indices(name)
        .map(|(at, found)| (at..at + found.len(), Slot::Name))
        .collect();
    written(text, 0..text.len(), &places)
}

fn fill(written: &Written, name: &str) -> String {
    written
        .0
        .iter()
        .map(|segment| match segment {
            Segment::Lit(text) => &**text,
            Segment::Slot(_) => name,
            // A learned layout places no index: a rendering's digits are read as text.
            Segment::Index => "0",
        })
        .collect()
}

fn alike<T: PartialEq>(
    part: &'static str,
    parts: impl IntoIterator<Item = T>,
) -> Result<(), NoLayout> {
    let mut parts = parts.into_iter();
    match parts.next() {
        Some(first) if !parts.all(|other| other == first) => Err(NoLayout::Uneven(part)),
        _ => Ok(()),
    }
}

/// Must reproduce the turn from the first lead onward using the rendered names, keys and values.
fn write_calls(output: &str, layout: &Layout, calls: &[Call]) -> String {
    let call = &layout.call;
    let mut text = String::new();
    for (at, written) in calls.iter().enumerate() {
        if at > 0 {
            text.push_str(layout.between_calls.as_deref().unwrap_or(""));
        }
        text.push_str(&fill(&call.lead, &written.name));
        text.push_str(&output[written.terminal.clone()]);
        text.push_str(&fill(&call.header, &written.name));
        text.push_str(&call.before);
        for (index, param) in written.params.iter().enumerate() {
            if index > 0 {
                text.push_str(&call.between);
            }
            for segment in &*call.parameter.0 {
                text.push_str(match segment {
                    Segment::Lit(lit) => lit,
                    Segment::Slot(Slot::Key) => &output[param.key.clone()],
                    Segment::Slot(Slot::Value) => &output[param.value.clone()],
                    Segment::Slot(Slot::Name) => written.name.as_str(),
                    Segment::Index => "0",
                });
            }
        }
        text.push_str(&call.after);
        text.push_str(&call.trailer);
        text.push_str(call.close.as_deref().unwrap_or(""));
    }
    text.push_str(&layout.after_calls);
    text
}

fn spellings(output: &str, call: &Call) -> Result<Spellings, NoLayout> {
    let value = |key: &str| {
        call.params
            .iter()
            .find(|param| &output[param.key.clone()] == key)
            .map_or("", |param| &output[param.value.clone()])
    };
    let json = |text: &str| serde_json::from_str::<Value>(text).ok();
    if json(value("i")) != Some(json!(42)) || json(value("n")) != Some(json!(2.5)) {
        return Err(NoLayout::Spelling("number"));
    }
    let words = match (value("b"), value("z")) {
        ("true", "null") => Words::Json,
        ("True", "None") => Words::Python,
        _ => return Err(NoLayout::Spelling("boolean or null")),
    };
    // List and object casts accept JSON alone.
    if json(value("a")) != Some(json!([1, 2])) || json(value("o")) != Some(json!({"m": "mu"})) {
        return Err(NoLayout::Spelling("list or object"));
    }
    Ok(Spellings {
        words,
        nested: Nested::Json,
    })
}

/// A probe name in shared text would hard-code one tool's name for all tools.
fn unnamed(layout: &Layout) -> Result<(), NoLayout> {
    let literals = |written: &Written| -> String {
        written
            .0
            .iter()
            .filter_map(|segment| match segment {
                Segment::Lit(text) => Some(&**text),
                Segment::Slot(_) | Segment::Index => None,
            })
            .collect::<Vec<_>>()
            .join("\u{0}")
    };
    let call = &layout.call;
    let message = |message: Option<&Message>| {
        message.map_or(String::new(), |m| format!("{}\u{0}{}", m.before, m.after))
    };
    let parts = [
        ("lead", literals(&call.lead)),
        ("header", literals(&call.header)),
        ("parameter", literals(&call.parameter)),
        ("text before the parameters", call.before.to_string()),
        ("text between two parameters", call.between.to_string()),
        ("text after the parameters", call.after.to_string()),
        ("trailer", call.trailer.to_string()),
        ("close", call.close.as_deref().unwrap_or("").to_owned()),
        (
            "text between two calls",
            layout.between_calls.as_deref().unwrap_or("").to_owned(),
        ),
        ("text after the calls", layout.after_calls.to_string()),
        ("text around the thought", message(layout.thought.as_ref())),
        ("text around the answer", message(layout.answer.as_ref())),
    ];
    for (part, text) in parts {
        if ["fn_alpha", "fn_beta"]
            .iter()
            .any(|name| text.contains(name))
        {
            return Err(NoLayout::Named(part));
        }
    }
    Ok(())
}
