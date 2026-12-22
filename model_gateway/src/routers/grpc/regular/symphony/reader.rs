//! The reader: Symphony's assignment to a response and the reader the drivers run over the
//! stop decoder's output, one per choice.

use std::{
    collections::VecDeque,
    ops::Range,
    sync::{atomic::AtomicBool, Arc, LazyLock},
};

use llm_tokenizer::{stop::StopSequenceDecoder, traits::Tokenizer};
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
use tracing::{debug, warn, Span};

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
    let schema_alone = constraint.is_some_and(|(kind, _)| kind == "json_schema");
    let (format, forcing, is_forced) = if schema_alone {
        match asks.choice().as_deref() {
            Some(ToolChoice::Function { function, .. }) => (
                forced(format, ForcedCall::Arguments, asks.no_reasoning()),
                Some(function.name.clone()),
                true,
            ),
            Some(choice) if choice.forces_call() => (
                forced(format, ForcedCall::List, asks.no_reasoning()),
                None,
                true,
            ),
            _ => (asked(format, true, asks.no_reasoning()), None, false),
        }
    } else {
        (
            asked(
                format,
                asks.no_calls_for(provider, table_reads),
                asks.no_reasoning(),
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

pub(crate) struct Reader {
    engine: Engine,
    format: Arc<Format>,
    past_the_end: bool,
    table: &'static str,
    tally: Tally,
    last_token: Option<u32>,
    last_non_stop_token: Option<u32>,
    stop_atoms: Vec<(u32, Option<String>)>,
    pending_stop_origins: VecDeque<(u32, Range<usize>)>,
    read: usize,
    ended: bool,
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
            format: Arc::clone(&assignment.format),
            past_the_end: assignment.past_the_end,
            engine,
            tally: Tally::new(assignment.past_the_end),
            last_token: None,
            last_non_stop_token: None,
            stop_atoms: Vec::new(),
            pending_stop_origins: VecDeque::new(),
            read: 0,
            ended: false,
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

    pub(crate) fn with_stop_tokenizer(
        mut self,
        tokenizer: &dyn Tokenizer,
        marked_by_the_model: bool,
    ) -> Self {
        if !self.past_the_end {
            return self;
        }
        let mut atoms: Vec<(u32, Option<String>)> = Vec::new();
        for stop in self.format.all_stop_tokens() {
            let resolved = resolve_stop_token_id(tokenizer, self.table, stop).or_else(|| {
                marked_by_the_model
                    .then(|| {
                        self.format
                            .engine_stops()
                            .iter()
                            .find(|(text, _)| text == stop)
                            .map(|(_, id)| *id)
                            .filter(|&id| !fallback_id_conflicts(tokenizer, id, stop))
                    })
                    .flatten()
            });
            if let Some(id) = resolved {
                push_stop_atom(&mut atoms, id, Some(stop.to_string()));
            }
        }
        if marked_by_the_model {
            for (text, own_id) in self.format.engine_stops() {
                if self.format.all_stop_tokens().any(|stop| stop == text) {
                    continue;
                }
                let resolved = resolve_stop_token_id(tokenizer, self.table, text).or_else(|| {
                    (!fallback_id_conflicts(tokenizer, *own_id, text)).then_some(*own_id)
                });
                if let Some(id) = resolved {
                    push_stop_atom(&mut atoms, id, Some(text.clone()));
                }
            }
        }
        for &id in tokenizer.eos_token_ids() {
            if atoms.iter().any(|(known, _)| *known == id) {
                continue;
            }
            let atom = match tokenizer.decode(&[id], false) {
                Ok(decoded) if !decoded.is_empty() => Some(decoded),
                Ok(_) => None,
                Err(e) => {
                    warn!(
                        table = self.table,
                        token_id = id,
                        error = %e,
                        "Failed to decode EOS token for past-the-end matching"
                    );
                    tokenizer.id_to_token(id).filter(|s| !s.is_empty())
                }
            };
            push_stop_atom(&mut atoms, id, atom);
        }
        if !atoms.is_empty() {
            let ids: Vec<u32> = atoms.iter().map(|(id, _)| *id).collect();
            self.engine = self.engine.with_stop_token_ids(ids);
            self.stop_atoms = atoms;
        }
        self
    }

    fn stop_atom(&self, token_id: u32) -> Option<&str> {
        self.stop_atoms
            .iter()
            .find(|(id, _)| *id == token_id)
            .and_then(|(_, atom)| atom.as_deref())
    }

    fn is_stop_token_id(&self, token_id: u32) -> bool {
        self.stop_atoms.iter().any(|(id, _)| *id == token_id)
    }

    #[expect(clippy::too_many_arguments)]
    fn push_released_spans(
        &mut self,
        delta: &mut Delta,
        base: usize,
        start: usize,
        end: usize,
        token_id: u32,
        origin: Option<Range<usize>>,
        continued_current: bool,
    ) {
        let abs_end = base + end;
        let mut cursor = start;
        if let Some(orig) = &origin {
            if orig.end > abs_end {
                let held_start = orig.start.max(abs_end);
                if held_start < orig.end {
                    self.pending_stop_origins
                        .push_back((token_id, held_start..orig.end));
                }
            }
        }
        while let Some(&(stop_id, ref range)) = self.pending_stop_origins.front() {
            if range.end <= base + cursor {
                self.pending_stop_origins.pop_front();
                continue;
            }
            if range.start >= abs_end {
                break;
            }
            let ov_start = range.start.max(base + cursor) - base;
            let ov_end = range.end.min(abs_end) - base;
            if !delta.text.is_char_boundary(ov_start) || !delta.text.is_char_boundary(ov_end) {
                break;
            }
            if ov_start > cursor {
                let pre_id = self.last_non_stop_token.unwrap_or(token_id);
                delta.spans.push(TokenSpan {
                    token_id: pre_id,
                    start: cursor,
                    end: ov_start,
                    continued: true,
                });
            }
            delta.spans.push(TokenSpan {
                token_id: stop_id,
                start: ov_start,
                end: ov_end,
                continued: true,
            });
            cursor = ov_end;
            if range.end <= abs_end {
                self.pending_stop_origins.pop_front();
            } else {
                if let Some((_, front)) = self.pending_stop_origins.front_mut() {
                    front.start = abs_end;
                }
                break;
            }
        }
        if !continued_current || cursor < end {
            if !continued_current {
                if let Some(orig) = origin.filter(|orig| orig.start > base + cursor) {
                    let split_abs = orig.start.min(abs_end);
                    if split_abs > base + cursor {
                        let stop_start = split_abs - base;
                        if delta.text.is_char_boundary(stop_start) {
                            let pre_id = self.last_non_stop_token.unwrap_or(token_id);
                            delta.spans.push(TokenSpan {
                                token_id: pre_id,
                                start: cursor,
                                end: stop_start,
                                continued: true,
                            });
                            cursor = stop_start;
                        }
                    }
                }
            }
            delta.spans.push(TokenSpan {
                token_id,
                start: cursor,
                end,
                continued: continued_current,
            });
        }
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
        let base = self.read;
        let track_origins = !self.stop_atoms.is_empty();
        for &token_id in token_ids {
            let start = delta.text.len();
            let origin = if track_origins {
                let atom = self.stop_atom(token_id);
                let (step, origin) = decoder
                    .process_token_into_with_origin(token_id, &mut delta.text, atom)
                    .map_err(|e| {
                        self.failed(format!(
                            "Stop decoder failed to process token {token_id}: {e}"
                        ))
                    })?;
                stopped = step.stopped();
                origin
            } else {
                stopped = decoder
                    .process_token_into(token_id, &mut delta.text)
                    .map_err(|e| {
                        self.failed(format!(
                            "Stop decoder failed to process token {token_id}: {e}"
                        ))
                    })?
                    .stopped();
                None
            };
            let end = delta.text.len();
            if track_origins {
                self.push_released_spans(delta, base, start, end, token_id, origin, false);
                if !self.is_stop_token_id(token_id) {
                    self.last_non_stop_token = Some(token_id);
                }
            } else {
                delta.spans.push(TokenSpan {
                    token_id,
                    start,
                    end,
                    continued: false,
                });
            }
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
        let len = text.len();
        delta.text = text;
        if let Some(token_id) = self.last_token {
            if !self.pending_stop_origins.is_empty() {
                let base = self.read;
                self.push_released_spans(delta, base, 0, len, token_id, None, true);
            } else {
                delta.spans.push(TokenSpan {
                    token_id,
                    start: 0,
                    end: len,
                    continued: true,
                });
            }
        }
        self.read += len;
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
        if !self.shown {
            for event in fresh.iter() {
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
        Ok(())
    }

    fn hold_framing(&mut self, text: &str, at: usize, marker: bool) {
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
    text: Range<usize>,
    at: usize,
    marker: bool,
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

fn fallback_id_conflicts(tokenizer: &dyn Tokenizer, id: u32, stop: &str) -> bool {
    if let Some(token) = tokenizer.id_to_token(id) {
        if token != stop {
            return true;
        }
    }
    if let Ok(decoded) = tokenizer.decode(&[id], false) {
        if !decoded.is_empty() && decoded != stop {
            return true;
        }
    }
    false
}

fn push_stop_atom(atoms: &mut Vec<(u32, Option<String>)>, id: u32, atom: Option<String>) {
    if let Some((_, existing)) = atoms.iter_mut().find(|(known, _)| *known == id) {
        if existing.is_none() {
            *existing = atom;
        }
    } else {
        atoms.push((id, atom));
    }
}

fn verify_stop_spelling(
    tokenizer: &dyn Tokenizer,
    table: &'static str,
    id: u32,
    stop: &str,
) -> bool {
    match tokenizer.decode(&[id], false) {
        Ok(decoded) => decoded == stop,
        Err(e) => {
            warn!(
                table,
                token_id = id,
                error = %e,
                "Failed to decode stop token for past-the-end matching"
            );
            false
        }
    }
}

fn resolve_stop_token_id(
    tokenizer: &dyn Tokenizer,
    table: &'static str,
    stop: &str,
) -> Option<u32> {
    if let Some(id) = tokenizer.token_to_id(stop) {
        if tokenizer.id_to_token(id).as_deref() == Some(stop)
            && verify_stop_spelling(tokenizer, table, id, stop)
        {
            return Some(id);
        }
    }
    match tokenizer.encode(stop, false) {
        Ok(encoding) => match encoding.token_ids() {
            [id] if verify_stop_spelling(tokenizer, table, *id, stop) => Some(*id),
            _ => None,
        },
        Err(e) => {
            warn!(
                table,
                error = %e,
                "Failed to encode stop token for past-the-end matching"
            );
            None
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/reader/tests.rs"]
mod tests;
