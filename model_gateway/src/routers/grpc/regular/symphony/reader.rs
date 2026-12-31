//! The reader: Symphony's assignment to a response and the reader the drivers run over the
//! stop decoder's output, one per choice.

use std::sync::{atomic::AtomicBool, Arc, LazyLock};

use llm_tokenizer::stop::StopSequenceDecoder;
use openai_protocol::{
    common::{Tool, ToolChoice},
    profile::ProviderProfile,
};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use symphony::{
    grammar::GrammarStart, Declared, DropReason, Engine, EngineFinish, Event, Events, ForcedCall,
    Format, Input, Parser as _, Text, TokenSpan,
};
use tracing::{debug, Span};

use super::{
    constraint::{Asks, Forbids},
    names::Reading,
    telemetry::{self, Tally, Who},
    SymphonyError,
};
#[cfg(test)]
use super::{names::reading, template::Templates};
#[cfg(test)]
use crate::routers::grpc::utils::ModelNames;
use crate::routers::grpc::utils::{decode_in_chunks, isolation, CallIdFamily};

#[derive(Clone, Debug)]
pub(crate) struct Assignment {
    pub format: Arc<Format>,
    pub prompt: String,
    pub forbids_calls: Forbids,
    pub past_the_end: bool,
    pub forcing: Option<String>,
    pub opener: Option<u8>,
    pub forced_ids: Option<(CallIdFamily, usize)>,
    pub json_answer: bool,
    pub(crate) fold_reasoning: bool,
    pub span: Span,
    pub marked: Option<Arc<AtomicBool>>,
}

impl Assignment {
    pub(crate) fn plain() -> Self {
        Self {
            format: symphony::formats::Table::Plain.shared(),
            prompt: String::new(),
            forbids_calls: Forbids::Nothing,
            past_the_end: false,
            forcing: None,
            opener: None,
            forced_ids: None,
            json_answer: false,
            fold_reasoning: false,
            span: Span::none(),
            marked: None,
        }
    }

    pub(crate) fn table(&self) -> &'static str {
        telemetry::table_label(self.format.name())
    }
}

pub(super) fn assignment(
    format: Arc<Format>,
    model: &str,
    prompt: &str,
    forbids_calls: Forbids,
    past_the_end: bool,
    forcing: Option<String>,
    forced_ids: Option<(CallIdFamily, usize)>,
) -> Assignment {
    debug!(model, table = format.name(), "Symphony reads the response");
    let prompt = format.replay(prompt).to_string();
    let span = Span::current();
    let marked = (!span.is_disabled()).then(Arc::default);
    Assignment {
        format,
        prompt,
        forbids_calls,
        past_the_end,
        forcing,
        opener: None,
        forced_ids,
        json_answer: false,
        fold_reasoning: false,
        span,
        marked,
    }
}

pub(crate) fn asked(format: Arc<Format>, no_calls: bool, no_reasoning: bool) -> Arc<Format> {
    if !no_calls && !no_reasoning {
        return format;
    }
    variant(
        format,
        Ask {
            calls: if no_calls { Calls::None } else { Calls::Read },
            no_reasoning,
        },
    )
}

pub(super) fn forced(format: Arc<Format>, written: ForcedCall, no_reasoning: bool) -> Arc<Format> {
    variant(
        format,
        Ask {
            calls: Calls::Forced(written),
            no_reasoning,
        },
    )
}

pub(crate) fn handing_on(format: Arc<Format>) -> Arc<Format> {
    variant(
        format,
        Ask {
            calls: Calls::NoneAsWritten,
            no_reasoning: false,
        },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Calls {
    Read,
    None,
    NoneAsWritten,
    Forced(ForcedCall),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Ask {
    calls: Calls,
    no_reasoning: bool,
}

fn variant(format: Arc<Format>, ask: Ask) -> Arc<Format> {
    // A table nobody else holds (one built for this request) is made over in place; a shared
    // table's variant is kept, so the next request that asks the same of it reads with one copy.
    if Arc::strong_count(&format) == 1 {
        return Arc::new(variant_of(Arc::unwrap_or_clone(format), ask));
    }
    let key = (Arc::as_ptr(&format) as usize, ask);
    if let Some(kept) = ASKED_VARIANTS.read().get(&key) {
        return Arc::clone(&kept.variant);
    }
    let variant = Arc::new(variant_of((*format).clone(), ask));
    let mut kept = ASKED_VARIANTS.write();
    // Another request may have kept the same variant between the read and the write: theirs is
    // the one every reader shares from here on.
    if let Some(kept) = kept.get(&key) {
        return Arc::clone(&kept.variant);
    }
    if kept.len() >= ASKED_VARIANTS_KEPT {
        kept.clear();
    }
    kept.insert(
        key,
        AskedVariant {
            table: format,
            variant: Arc::clone(&variant),
        },
    );
    variant
}

fn variant_of(mut format: Format, ask: Ask) -> Format {
    format = match ask.calls {
        Calls::Read => format,
        Calls::None => format.without_calls(),
        Calls::NoneAsWritten => format.without_calls_as_written(),
        Calls::Forced(written) => format.with_forced_call(written),
    };
    if ask.no_reasoning {
        format = format.without_reasoning();
    }
    format
}

static ASKED_VARIANTS: LazyLock<RwLock<AskedVariants>> =
    LazyLock::new(|| RwLock::new(FxHashMap::default()));

type AskedVariants = FxHashMap<(usize, Ask), AskedVariant>;

/// Tables built per worker cannot grow the map without bound: it starts over at this size.
const ASKED_VARIANTS_KEPT: usize = 1024;

/// One kept variant and the shared table it was made of, held so the address the entry is keyed
/// by stays its own while the entry lives.
struct AskedVariant {
    #[expect(
        dead_code,
        reason = "held so the address the entry is keyed by cannot be reused"
    )]
    table: Arc<Format>,
    variant: Arc<Format>,
}

#[cfg(test)]
pub(crate) fn assign(
    names: &ModelNames<'_>,
    asks: Asks<'_>,
    constraint: Option<&(String, String)>,
    prompt: &str,
    templates: &Templates,
) -> Result<Assignment, SymphonyError> {
    Ok(assign_for(
        reading(names, asks.model(), templates)?,
        asks,
        constraint,
        prompt,
        ProviderProfile::for_model(asks.model()),
        || GrammarStart::Unknown,
    ))
}

fn folds_reasoning(format: &Format) -> bool {
    format.name() == symphony::formats::Table::GptOss.name()
        || format.name() == symphony::formats::Table::Beam.name()
}

pub(crate) fn assign_for(
    read: Reading,
    asks: Asks<'_>,
    constraint: Option<&(String, String)>,
    prompt: &str,
    provider: ProviderProfile,
    pool_start: impl FnOnce() -> GrammarStart,
) -> Assignment {
    let Reading(format, _) = read;
    // Read once for its two uses below (`Asks::no_calls_for`, `Asks::forbids_for`); request
    // building reads it for the table as assigned (its variant without calls answers `false`).
    let table_reads = format.reads_calls_without_tools();
    // Harmony turns frame every message with a header; folding reasoning events into content
    // keeps those headers out of chat without changing the parse routes' variants.
    let fold_reasoning = asks.no_reasoning() && folds_reasoning(&format);
    let no_reasoning = asks.no_reasoning() && !fold_reasoning;
    let schema_alone = constraint.is_some_and(|(kind, _)| kind == "json_schema");
    let (format, forcing, is_forced) = if schema_alone {
        match asks.choice().as_deref() {
            Some(ToolChoice::Function { function, .. }) => (
                forced(format, ForcedCall::Arguments, no_reasoning),
                Some(function.name.clone()),
                true,
            ),
            Some(choice) if choice.forces_call() => {
                (forced(format, ForcedCall::List, no_reasoning), None, true)
            }
            _ => (asked(format, true, no_reasoning), None, false),
        }
    } else {
        (
            asked(
                format,
                asks.no_calls_for(provider, table_reads),
                no_reasoning,
            ),
            None,
            false,
        )
    };
    // Forced JSON has no call ID. Kimi's generic format also takes its IDs from the
    // model family so its calls continue the numbering in the request history.
    let forced_ids = (is_forced || format.name() == symphony::formats::Table::Kimi.name())
        .then(|| CallIdFamily::of(asks.model()))
        .flatten()
        .map(|family| (family, asks.history_tool_calls_count()));
    let (prompt, opener) = match is_forced.then(|| ForcedStart::of(pool_start())) {
        Some(ForcedStart::InTheCall) => ("", None),
        Some(ForcedStart::ByTheFirstBytes) => match &forcing {
            None => (prompt, Some(b'[')),
            // Kept in the content, arguments that may open with any byte: no byte tells that
            // JSON from a thought, and read as a thought it is content and no call.
            Some(_)
                if asks.no_reasoning()
                    && !constraint.is_some_and(|(_, schema)| holds_to_an_object(schema)) =>
            {
                ("", None)
            }
            Some(_) => (prompt, Some(b'{')),
        },
        Some(ForcedStart::AfterTheReplay) | None => (prompt, None),
    };
    Assignment {
        opener,
        json_answer: asks.json_answer(),
        fold_reasoning,
        ..assignment(
            format,
            asks.model(),
            prompt,
            asks.forbids_for(provider, table_reads),
            asks.past_the_end(),
            forcing,
            forced_ids,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForcedStart {
    InTheCall,
    AfterTheReplay,
    /// Workers that do not say leave the start to the output's first bytes; a thought that opens as
    /// the JSON does reads as the call, as no reader can tell them apart.
    ByTheFirstBytes,
}

impl ForcedStart {
    fn of(start: GrammarStart) -> Self {
        match start {
            GrammarStart::FirstToken => Self::InTheCall,
            GrammarStart::AfterReasoning => Self::AfterTheReplay,
            GrammarStart::Unknown | GrammarStart::Either => Self::ByTheFirstBytes,
        }
    }
}

/// Only the root's `type` is read; a root that names no type or several, such as a `$ref` or a
/// union, does not count as an object.
fn holds_to_an_object(schema: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Root<'a> {
        #[serde(borrow, rename = "type")]
        kind: Option<&'a str>,
    }
    serde_json::from_str::<Root<'_>>(schema).is_ok_and(|root| root.kind == Some("object"))
}

fn follows_the_opener(opener: u8, byte: u8) -> bool {
    matches!((opener, byte), (b'{', b'"' | b'}') | (b'[', b'{' | b']'))
}

/// A matched string is a request stop sequence, read as `Other("stop")` so it closes no open
/// call; a single-token stop string forwarded as a stop id reads as the model's stop unless the
/// decoder matched it first.
pub(crate) fn engine_finish(
    reason: &str,
    matched_stop: Option<&serde_json::Value>,
) -> EngineFinish {
    match reason {
        "stop" if matched_stop.is_some_and(serde_json::Value::is_string) => {
            EngineFinish::Other(reason.to_string())
        }
        "stop" => EngineFinish::Stop,
        "length" => EngineFinish::Length,
        "abort" => EngineFinish::Abort,
        other => EngineFinish::Other(other.to_string()),
    }
}

pub(crate) struct Finished {
    pub tool_calls: u32,
    pub reasoning_tokens: u32,
}

pub(crate) fn finished(events: &[Event]) -> Option<Finished> {
    events.iter().find_map(|event| match event {
        Event::Finish {
            tool_calls,
            reasoning_tokens,
            ..
        } => Some(Finished {
            tool_calls: *tool_calls,
            reasoning_tokens: *reasoning_tokens,
        }),
        _ => None,
    })
}

#[derive(Debug, Default)]
pub(crate) struct Delta {
    text: String,
    spans: Vec<TokenSpan>,
    tokens: Vec<u32>,
}

impl Delta {
    fn clear(&mut self) {
        self.text.clear();
        self.spans.clear();
        self.tokens.clear();
    }

    fn start(&mut self, tokens: usize) {
        self.clear();
        if tokens > 1 {
            self.spans.reserve(tokens);
            self.tokens.reserve(tokens);
        }
    }

    fn input(&self) -> Input<'_> {
        Input::Delta {
            token_ids: &self.tokens,
            text: &self.text,
            spans: &self.spans,
        }
    }

    fn append(&mut self, other: &Self) {
        let at = self.text.len();
        self.text.push_str(&other.text);
        self.spans.extend(other.spans.iter().map(|span| TokenSpan {
            start: span.start + at,
            end: span.end + at,
            ..*span
        }));
        self.tokens.extend_from_slice(&other.tokens);
    }
}

/// The newline and indentation a pretty-printed JSON writes after its opener fit under it.
const DECIDING_BYTES: usize = 64;

struct Undecided {
    prompt: Box<str>,
    opener: u8,
    opened: bool,
    held: Delta,
}

#[derive(Default)]
struct FoldedLead {
    prompt_begun: bool,
    continuing: bool,
    begun: bool,
    held: Option<Text<'static>>,
    continued: Option<Text<'static>>,
    pending: Vec<Event<'static>>,
}

impl FoldedLead {
    fn for_assignment(assignment: &Assignment) -> Self {
        Self {
            prompt_begun: prompt_thought_begun(&assignment.format, &assignment.prompt),
            ..Self::default()
        }
    }

    fn hold(&mut self, text: Text<'_>) {
        hold_option(&mut self.held, text);
    }

    fn hold_continued(&mut self, text: Text<'_>) {
        hold_option(&mut self.continued, text);
    }

    fn push_pending(&mut self, event: Event<'_>) {
        match (event, self.pending.last_mut()) {
            (Event::Dropped { text, .. }, _) if text.text.is_empty() && text.tokens.is_none() => {}
            (
                Event::Dropped { text, why },
                Some(Event::Dropped {
                    text: prev,
                    why: prev_why,
                }),
            ) if why == *prev_why => append_text(prev, text),
            (event, _) => self.pending.push(event.into_owned()),
        }
    }

    fn take_continued(&mut self) -> Option<(Text<'static>, Vec<Event<'static>>)> {
        self.continued
            .take()
            .map(|cont| (cont, std::mem::take(&mut self.pending)))
    }

    fn take_with<'d>(&mut self, text: Text<'d>) -> Text<'d> {
        match self.held.take() {
            Some(mut held) => {
                append_text(&mut held, text);
                held
            }
            None => text,
        }
    }
}

fn hold_option(slot: &mut Option<Text<'static>>, text: Text<'_>) {
    match slot {
        Some(held) => append_text(held, text),
        None => *slot = Some(text.into_owned()),
    }
}

/// Whether `prompt` already wrote non-whitespace text inside the reasoning segment it left open.
fn prompt_thought_begun(format: &Arc<Format>, prompt: &str) -> bool {
    if !format.reasoning_open(prompt) {
        return false;
    }
    let mut engine = Engine::shared(asked(Arc::clone(format), false, true), Declared::default());
    let mut out = Events::new();
    let _ = engine.feed(
        Input::Prompt {
            token_ids: &[],
            text: prompt,
        },
        &mut out,
    );
    let _ = engine.feed(
        Input::Delta {
            token_ids: &[],
            text: "\t",
            spans: &[],
        },
        &mut out,
    );
    let _ = engine.feed(
        Input::End {
            finish: EngineFinish::Stop,
        },
        &mut out,
    );
    out.iter().any(|event| matches!(event, Event::Content(_)))
}

fn append_text(dst: &mut Text<'static>, src: Text<'_>) {
    dst.text.to_mut().push_str(&src.text);
    dst.tokens = dst.tokens.zip(src.tokens).map(|(a, b)| a + b);
}

fn is_strip_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) struct Reader {
    engine: Engine,
    table: &'static str,
    tally: Tally,
    last_token: Option<u32>,
    read: usize,
    ended: bool,
    fold: Option<FoldedLead>,
    first_call_only: bool,
    forbidden: ForbiddenCalls,
    forced_ids: Option<(CallIdFamily, usize)>,
    shown: bool,
    unshown: String,
    called: bool,
    refused: String,
    framing: Vec<Framing>,
    framing_text: String,
    trap: Option<&'static str>,
    span: Span,
    marked: Option<Arc<AtomicBool>>,
    undecided: Option<Box<Undecided>>,
}

impl Reader {
    pub(crate) fn new(
        assignment: &Assignment,
        tools: Arc<[Tool]>,
        out: &mut Events<'_>,
    ) -> Result<Self, SymphonyError> {
        let forbids = assignment.forbids_calls.over(&tools);
        let declared = match &assignment.forcing {
            Some(name) => Declared::shared(tools).forcing(name.clone()),
            None => Declared::shared(tools),
        };
        let mut engine = Engine::shared(Arc::clone(&assignment.format), declared);
        if assignment.json_answer {
            engine = engine.reads_json_answer();
        }
        if assignment.past_the_end {
            engine = engine.past_the_end();
        }
        let mut reader = Self {
            table: assignment.table(),
            engine,
            tally: Tally::new(assignment.past_the_end),
            last_token: None,
            read: 0,
            ended: false,
            fold: assignment
                .fold_reasoning
                .then(|| FoldedLead::for_assignment(assignment)),
            first_call_only: false,
            forbidden: ForbiddenCalls {
                any: forbids != Forbids::Nothing,
                forbids,
                dropping: None,
                dropped: 0,
            },
            forced_ids: assignment.forced_ids,
            shown: false,
            unshown: String::new(),
            called: false,
            refused: String::new(),
            framing: Vec::new(),
            framing_text: String::new(),
            trap: isolation::test_trap(),
            span: assignment.span.clone(),
            marked: assignment.marked.clone(),
            undecided: assignment.opener.map(|opener| {
                Box::new(Undecided {
                    prompt: assignment.prompt.as_str().into(),
                    opener,
                    opened: false,
                    held: Delta::default(),
                })
            }),
        };
        if reader.undecided.is_none() {
            reader.start(&assignment.prompt, None, out)?;
        }
        Ok(reader)
    }

    fn start(
        &mut self,
        prompt: &str,
        held: Option<&Delta>,
        out: &mut Events<'_>,
    ) -> Result<(), SymphonyError> {
        let mut early = Events::new();
        self.feed(
            Input::Prompt {
                token_ids: &[],
                text: prompt,
            },
            &mut early,
        )?;
        // Held text, or held tokens whose bytes the decoder kept back: both are the output's.
        if let Some(held) = held.filter(|held| !held.text.is_empty() || !held.spans.is_empty()) {
            self.feed(held.input(), &mut early)?;
        }
        for event in early.consume() {
            out.push(event.into_owned());
        }
        Ok(())
    }

    /// `true`: the start's events are in `out` and the caller reads `delta`; `false`: the delta is
    /// held and the caller reads nothing.
    fn decide(&mut self, delta: &Delta, out: &mut Events<'_>) -> Result<bool, SymphonyError> {
        let Some(mut undecided) = self.undecided.take() else {
            return Ok(true);
        };
        let left = DECIDING_BYTES.saturating_sub(undecided.held.text.len());
        let deciding = &delta.text.as_bytes()[..delta.text.len().min(left)];
        let mut bytes = deciding.iter().filter(|byte| !byte.is_ascii_whitespace());
        let mut next = bytes.next();
        if !undecided.opened && next == Some(&undecided.opener) {
            undecided.opened = true;
            next = bytes.next();
        }
        let prompt = match next {
            Some(&byte) if undecided.opened && follows_the_opener(undecided.opener, byte) => "",
            Some(_) => &*undecided.prompt,
            None if deciding.len() < left => {
                undecided.held.append(delta);
                self.undecided = Some(undecided);
                return Ok(false);
            }
            None => "",
        };
        self.start(prompt, Some(&undecided.held), out)?;
        Ok(true)
    }

    pub(crate) fn first_call_only(mut self, on: bool) -> Self {
        self.first_call_only = on;
        self
    }

    /// Not applied under a choice that drops calls or first-call-only: a call ending before its
    /// arguments must stay content, which a call dropped at its name would take with it.
    pub(crate) fn starts_calls_at_name(mut self) -> Self {
        if self.forbidden.forbids == Forbids::Nothing && !self.first_call_only {
            self.engine = self.engine.starts_calls_at_name();
        }
        self
    }

    /// Returns whether the decoder matched a stop, after which the rest of the tokens are not read.
    pub(crate) fn read<'d>(
        &mut self,
        decoder: &mut StopSequenceDecoder,
        token_ids: &[u32],
        delta: &'d mut Delta,
        out: &mut Events<'d>,
    ) -> Result<bool, SymphonyError> {
        delta.start(token_ids.len());
        let stopped = self.decode(decoder, token_ids, delta)?;
        self.fed(stopped, delta, out)
    }

    pub(crate) async fn read_whole<'d>(
        &mut self,
        decoder: &mut StopSequenceDecoder,
        token_ids: &[u32],
        delta: &'d mut Delta,
        out: &mut Events<'d>,
    ) -> Result<bool, SymphonyError> {
        delta.start(token_ids.len());
        let stopped =
            decode_in_chunks(token_ids, |chunk| self.decode(decoder, chunk, delta)).await?;
        self.fed(stopped, delta, out)
    }

    /// Always inlined: the streamed read stays one function.
    #[inline(always)]
    fn decode(
        &mut self,
        decoder: &mut StopSequenceDecoder,
        token_ids: &[u32],
        delta: &mut Delta,
    ) -> Result<bool, SymphonyError> {
        let mut stopped = false;
        for &token_id in token_ids {
            let start = delta.text.len();
            stopped = decoder
                .process_token_into(token_id, &mut delta.text)
                .map_err(|e| {
                    self.failed(format!(
                        "Stop decoder failed to process token {token_id}: {e}"
                    ))
                })?
                .stopped();
            delta.spans.push(TokenSpan {
                token_id,
                start,
                end: delta.text.len(),
                continued: false,
            });
            delta.tokens.push(token_id);
            self.last_token = Some(token_id);
            if stopped {
                break;
            }
        }
        Ok(stopped)
    }

    #[inline(always)]
    fn fed<'d>(
        &mut self,
        stopped: bool,
        delta: &'d Delta,
        out: &mut Events<'d>,
    ) -> Result<bool, SymphonyError> {
        self.read += delta.text.len();
        if let Some(marker) = self.trap {
            if delta.text.contains(marker) {
                isolation::spring_test_trap(marker);
            }
        }
        if self.undecided.is_some() && !self.decide(delta, out)? {
            return Ok(stopped);
        }
        self.feed(delta.input(), out)?;
        Ok(stopped)
    }

    pub(crate) fn tail<'d>(
        &mut self,
        text: String,
        delta: &'d mut Delta,
        out: &mut Events<'d>,
    ) -> Result<(), SymphonyError> {
        if text.is_empty() {
            return Ok(());
        }
        delta.clear();
        delta
            .spans
            .extend(self.last_token.map(|token_id| TokenSpan {
                token_id,
                start: 0,
                end: text.len(),
                continued: true,
            }));
        delta.text = text;
        self.read += delta.text.len();
        if self.undecided.is_some() && !self.decide(delta, out)? {
            return Ok(());
        }
        self.feed(delta.input(), out)
    }

    pub(crate) fn end(
        &mut self,
        finish: EngineFinish,
        who: Who<'_>,
        out: &mut Events<'_>,
    ) -> Result<(), SymphonyError> {
        if self.ended {
            return Ok(());
        }
        self.ended = true;
        if let Some(undecided) = self.undecided.take() {
            self.start(&undecided.prompt, Some(&undecided.held), out)?;
        }
        self.feed(Input::End { finish }, out)?;
        if self.tally.is_empty() && !self.unshown.is_empty() {
            let released = std::mem::take(&mut self.unshown);
            self.tally.released(released.len());
            release_before_the_finish(released, out);
        } else if !self.refused.is_empty() {
            let released = std::mem::take(&mut self.refused);
            self.tally.released(released.len());
            release_before_the_finish(released, out);
        }
        if let Some(marked) = &self.marked {
            self.tally.mark(&self.span, marked, self.table, who.choice);
        }
        // Inside the span, after the mark: a streamed reading runs outside it, and only from
        // within does the line carry the span's request id and the fields just marked.
        self.span.in_scope(|| self.tally.report(self.table, who));
        Ok(())
    }

    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    pub(crate) fn failed(&mut self, why: String) -> SymphonyError {
        self.ended = true;
        telemetry::record_failed(self.table);
        if let Some(marked) = &self.marked {
            telemetry::mark_failed(&self.span, marked, self.table, self.read);
        }
        SymphonyError::Read(why)
    }

    fn feed<'d>(&mut self, input: Input<'d>, out: &mut Events<'d>) -> Result<(), SymphonyError> {
        let is_prompt = matches!(input, Input::Prompt { .. });
        let before = out.len();
        let last = out.as_slice().last().map_or(0, telemetry::bytes_of);
        self.engine.feed(input, out).map_err(|e| {
            self.failed(format!(
                "Symphony failed to read the output with the {} table: {e}",
                self.table
            ))
        })?;
        // Text pushed right after text of its kind joins it (`Events::push`): such bytes are
        // counted without an event of their own.
        if let Some(grown) = before.checked_sub(1).map(|at| &out.as_slice()[at]) {
            self.tally.grew(telemetry::bytes_of(grown) - last);
        }
        let fresh = &mut out.as_mut_slice()[before..];
        if let Some((family, history)) = self.forced_ids {
            for event in fresh.iter_mut() {
                if let Event::ToolCallStart {
                    index, id, name, ..
                } = event
                {
                    *id = family.id(name, *index as usize, history);
                }
            }
        }
        if fresh.is_empty() {
            return Ok(());
        }
        if let Some(fold) = &mut self.fold {
            for idx in 0..fresh.len() {
                match &mut fresh[idx] {
                    Event::Reasoning(text)
                        if fold.continuing && text.text.chars().all(is_strip_space) =>
                    {
                        self.tally.hold(text.text.len());
                        fold.hold_continued(std::mem::take(text));
                        fresh[idx] = Event::Dropped {
                            text: Text::default(),
                            why: DropReason::Wrapper,
                        };
                    }
                    Event::Reasoning(text)
                        if !fold.begun && text.text.chars().all(is_strip_space) =>
                    {
                        fold.hold(std::mem::take(text));
                        fresh[idx] = Event::Dropped {
                            text: Text::default(),
                            why: DropReason::Wrapper,
                        };
                    }
                    Event::Reasoning(text) => {
                        let was_continuing = fold.continuing;
                        fold.begun = true;
                        fold.continuing = false;
                        let mut content = fold.take_with(std::mem::take(text));
                        if was_continuing {
                            if let Some((mut cont, _)) = fold.take_continued() {
                                self.tally.unhold(cont.text.len());
                                append_text(&mut cont, content);
                                content = cont;
                            }
                        }
                        fresh[idx] = Event::Content(content);
                    }
                    Event::ReasoningStart => {
                        if is_prompt {
                            fold.continuing = fold.prompt_begun;
                        }
                        fresh[idx] = Event::Dropped {
                            text: Text::default(),
                            why: DropReason::Wrapper,
                        };
                    }
                    Event::ReasoningEnd => {
                        fold.begun = false;
                        fold.continuing = false;
                        match fold.held.take() {
                            Some(held) => {
                                fresh[idx] = Event::Dropped {
                                    text: held,
                                    why: DropReason::Whitespace,
                                };
                                if idx > 0
                                    && matches!(
                                        &fresh[idx - 1],
                                        Event::Dropped {
                                            text,
                                            why: DropReason::Wrapper,
                                        } if !text.text.is_empty()
                                    )
                                {
                                    fresh.swap(idx - 1, idx);
                                }
                            }
                            None => {
                                fresh[idx] = Event::Dropped {
                                    text: Text::default(),
                                    why: DropReason::Wrapper,
                                };
                            }
                        }
                    }
                    Event::Finish {
                        reasoning_tokens, ..
                    } => *reasoning_tokens = 0,
                    _ => {}
                }
            }
        }
        let start = self.tally.at();
        // Under a choice that forbids calls the step is tallied where they are dropped
        // ([`ForbiddenCalls::drop_from`]).
        if !self.forbidden.any {
            for event in fresh.iter() {
                self.tally.see(event, self.first_call_only);
            }
        }
        if !self.called {
            let mut at = start;
            for event in fresh.iter() {
                let bytes = telemetry::bytes_of(event);
                match event {
                    Event::Dropped {
                        text,
                        why: DropReason::MalformedCall,
                    } => self.hold_refused(&text.text),
                    Event::Dropped { text, why } => {
                        // A marker leads into a block; the whitespace a call syntax drops as
                        // wrapping (the newline before a block's first tag) is not one.
                        let marker =
                            matches!(why, DropReason::Wrapper) && !text.text.trim().is_empty();
                        self.hold_framing(&text.text, at, marker);
                    }
                    Event::Content(text) | Event::Malformed { text, .. }
                        if !text.text.is_empty() =>
                    {
                        self.drop_held();
                    }
                    Event::ToolCallStart { .. } => {
                        self.called = true;
                        self.drop_held();
                        break;
                    }
                    Event::Reasoning(_) | Event::ReasoningStart | Event::ReasoningEnd => {
                        self.clear_framing();
                    }
                    Event::Content(_)
                    | Event::Malformed { .. }
                    | Event::ToolCallArguments { .. }
                    | Event::ToolCallEnd { .. }
                    | Event::Finish { .. } => {}
                }
                at += bytes;
            }
        }
        if self.forbidden.any {
            let (tally, first_call_only) = (&mut self.tally, self.first_call_only);
            self.forbidden.drop_from(fresh, |event, forbidden| {
                if forbidden {
                    tally.see_forbidden(event);
                } else {
                    tally.see(event, first_call_only);
                }
            });
            // A call kept after a dropped one moved down: where the family numbers its ids by the
            // conversation, its id is the one of the place it is returned in.
            if self.forbidden.dropped > 0 {
                if let Some((family, history)) = self.forced_ids {
                    for event in fresh.iter_mut() {
                        if let Event::ToolCallStart {
                            index, id, name, ..
                        } = event
                        {
                            *id = family.id(name, *index as usize, history);
                        }
                    }
                }
            }
        }
        if self.first_call_only {
            symphony::event::first_call_only(fresh);
        }
        if let Some(fold) = &mut self.fold {
            if fold.continued.is_some() {
                let mut substantive = false;
                let mut finished = false;
                for event in &out.as_slice()[before..] {
                    match event {
                        Event::Content(_)
                        | Event::Reasoning(_)
                        | Event::Malformed { .. }
                        | Event::ToolCallStart { .. }
                        | Event::ToolCallArguments { .. }
                        | Event::ToolCallEnd { .. } => substantive = true,
                        Event::Finish { .. } => finished = true,
                        Event::Dropped { .. } | Event::ReasoningStart | Event::ReasoningEnd => {}
                    }
                }
                if !substantive && !finished {
                    for event in take_fresh(out, before) {
                        fold.push_pending(event);
                    }
                    return Ok(());
                }
                if let Some((cont, pending)) = fold.take_continued() {
                    self.tally.classify_held(&cont, substantive);
                    let head = if substantive {
                        Event::Content(cont)
                    } else {
                        Event::Dropped {
                            text: cont,
                            why: DropReason::Whitespace,
                        }
                    };
                    let tail = take_fresh(out, before);
                    out.push(head);
                    for event in pending {
                        out.push(event);
                    }
                    for event in tail {
                        out.push(event);
                    }
                }
            }
        }
        if !self.shown {
            for event in &out.as_slice()[before..] {
                match event {
                    Event::Dropped {
                        text,
                        why: DropReason::Whitespace,
                    } => {
                        hold_text(&mut self.unshown, &text.text);
                    }
                    Event::Content(_)
                    | Event::Reasoning(_)
                    | Event::Malformed { .. }
                    | Event::ToolCallStart { .. }
                    | Event::ToolCallArguments { .. }
                    | Event::ToolCallEnd { .. } => {
                        self.shown = true;
                        self.unshown = String::new();
                        break;
                    }
                    Event::Dropped { .. }
                    | Event::ReasoningStart
                    | Event::ReasoningEnd
                    | Event::Finish { .. } => {}
                }
            }
        }
        Ok(())
    }

    fn hold_framing(&mut self, text: &str, at: usize, marker: bool) {
        if text.is_empty() {
            return;
        }
        let start = self.framing_text.len();
        hold_text(&mut self.framing_text, text);
        if self.framing.capacity() == 0 {
            self.framing.reserve(HELD_RUNS_FLOOR);
        }
        match self.framing.last_mut() {
            Some(last) if !marker && !last.marker && last.at + last.text.len() == at => {
                last.text.end = self.framing_text.len();
            }
            _ => self.framing.push(Framing {
                text: start..self.framing_text.len(),
                at,
                marker,
            }),
        }
    }

    fn hold_refused(&mut self, text: &str) {
        let from = if self.refused.is_empty() {
            self.framing
                .iter()
                .rposition(|run| run.marker)
                .unwrap_or(self.framing.len())
        } else {
            0
        };
        for run in self.framing.drain(from..) {
            hold_text(&mut self.refused, &self.framing_text[run.text]);
        }
        self.clear_framing();
        hold_text(&mut self.refused, text);
    }

    fn clear_framing(&mut self) {
        self.framing.clear();
        self.framing_text.clear();
    }

    fn drop_held(&mut self) {
        self.refused.clear();
        self.clear_framing();
    }
}

struct ForbiddenCalls {
    any: bool,
    forbids: Forbids,
    dropping: Option<u32>,
    dropped: u32,
}

impl ForbiddenCalls {
    fn drop_from(&mut self, fresh: &mut [Event<'_>], mut seen: impl FnMut(&Event<'_>, bool)) {
        match self.forbids {
            Forbids::Nothing => {}
            Forbids::Every | Forbids::Undeclared | Forbids::AllBut(_) => {
                let mut undeclared = false;
                for event in fresh {
                    let announced = std::mem::take(&mut undeclared);
                    let forbidden = match event {
                        Event::Malformed {
                            why: symphony::MalformedReason::UnknownTool,
                            ..
                        } => {
                            undeclared = true;
                            true
                        }
                        Event::ToolCallStart { index, name, .. } => {
                            let forbidden = self.forbids.call_to(name, !announced);
                            if forbidden {
                                self.dropping = Some(*index);
                                self.dropped += 1;
                            } else {
                                *index -= self.dropped;
                            }
                            forbidden
                        }
                        Event::Malformed { text, .. } if self.dropping.is_some() => {
                            *event = Event::Dropped {
                                text: std::mem::take(text),
                                why: DropReason::ForbiddenCall,
                            };
                            false
                        }
                        Event::Dropped {
                            why: why @ DropReason::Whitespace,
                            ..
                        } if self.dropping.is_some() => {
                            *why = DropReason::ForbiddenCall;
                            false
                        }
                        Event::ToolCallArguments { index, .. } => {
                            let forbidden = self.dropping == Some(*index);
                            if !forbidden {
                                *index -= self.dropped;
                            }
                            forbidden
                        }
                        Event::ToolCallEnd { index, .. } => {
                            let forbidden = self.dropping == Some(*index);
                            if forbidden {
                                self.dropping = None;
                            } else {
                                *index -= self.dropped;
                            }
                            forbidden
                        }
                        Event::Finish { tool_calls, .. } => {
                            *tool_calls -= self.dropped;
                            self.dropped > 0 && *tool_calls == 0
                        }
                        _ => false,
                    };
                    seen(&*event, forbidden);
                    if forbidden {
                        symphony::event::forbidden_calls(std::slice::from_mut(event));
                    }
                }
            }
        }
    }
}

const HELD_BYTES_FLOOR: usize = 256;
const HELD_RUNS_FLOOR: usize = 8;

fn hold_text(held: &mut String, text: &str) {
    if held.capacity() == 0 {
        held.reserve(HELD_BYTES_FLOOR.max(text.len()));
    }
    held.push_str(text);
}

struct Framing {
    text: std::ops::Range<usize>,
    at: usize,
    marker: bool,
}

fn take_fresh<'d>(out: &mut Events<'d>, before: usize) -> Vec<Event<'d>> {
    let mut all = out.drain();
    let tail = all.split_off(before);
    for event in all {
        out.push(event);
    }
    tail
}

fn release_before_the_finish(released: String, out: &mut Events<'_>) {
    let content = Event::Content(Text::uncounted(released));
    match out.as_mut_slice().last_mut() {
        Some(last) if matches!(last, Event::Finish { .. }) => {
            let finish = std::mem::replace(last, content);
            out.push(finish);
        }
        _ => out.push(content),
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/reader/tests.rs"]
mod tests;
