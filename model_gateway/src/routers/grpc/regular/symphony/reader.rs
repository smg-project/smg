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

/// Symphony's assignment to a response: the table that reads it, as the request's asks make it
/// ([`assign_for`]), and the part of the rendered prompt the engine replays.
#[derive(Clone, Debug)]
pub(crate) struct Assignment {
    /// The table, shared with every reader of the response.
    pub format: Arc<Format>,
    pub prompt: String,
    /// Calls `tool_choice` forbids among those the table reads ([`Asks::forbids_for`]): all
    /// under `none`; under a named function, allowed list or `required`, those outside the
    /// callable tools.
    pub forbids_calls: Forbids,
    /// Generation past the model's end of output was asked (`ignore_eos`, [`Asks::past_the_end`]);
    /// a table marker kept as text in the tail is no failed reading ([`Tally::new`]).
    pub past_the_end: bool,
    /// The function `tool_choice` forces where the output's JSON is its arguments alone under the
    /// JSON-schema constraint: read as the forced call ([`forced`]), named so by the reader.
    pub forcing: Option<String>,
    /// First byte of the forced JSON (`{` for a named function's arguments, `[` for a required
    /// list) where the first output bytes decide the start ([`ForcedStart::ByTheFirstBytes`]).
    pub opener: Option<u8>,
    /// Family and call-history length for formats that number forced tool calls within a
    /// conversation.
    pub forced_ids: Option<(CallIdFamily, usize)>,
    /// The request holds the answer to JSON ([`Asks::json_answer`]): the engine reads it under
    /// [`Engine::reads_json_answer`], so a marker spelled inside an answer string is its text.
    pub json_answer: bool,
    /// The request's span as of [`assignment`], carried because a streamed reading runs outside it,
    /// for the record an unclean reading leaves ([`Reader::end`], [`Reader::failed`]).
    pub span: Span,
    /// Set by the first reading that marks the span ([`Tally::mark`], [`telemetry::mark_failed`]):
    /// a later choice's reading or failure of the same request leaves the span as it is.
    pub marked: Option<Arc<AtomicBool>>,
}

impl Assignment {
    /// Unformatted output for a response spec built directly without preparation.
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

    /// The `table` label of the format, for the counters and the lines.
    pub(crate) fn table(&self) -> &'static str {
        telemetry::table_label(self.format.name())
    }
}

/// The assignment of `format` to a response, with the part of `prompt` the engine replays,
/// under the span current here: the request's.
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

/// Derive the format variant that exposes the requested channels, reusing the shared table when
/// both channels are active.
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

/// The table for a call the JSON-schema constraint forces: the output is the thought (where the
/// engine lets the model think first), then the JSON alone, read as the call, written as
/// `written` says ([`Format::with_forced_call`]). Without its thought when the request keeps
/// reasoning in the content, which then holds the thought ahead of the call.
pub(super) fn forced(format: Arc<Format>, written: ForcedCall, no_reasoning: bool) -> Arc<Format> {
    variant(
        format,
        Ask {
            calls: Calls::Forced(written),
            no_reasoning,
        },
    )
}

/// The table as a route reads a whole text with its thought taken out and the rest handed to a
/// reader of calls: without calls, and where the table frames its messages, each frame as the
/// model wrote it ([`Format::without_calls_as_written`]), so the text still tells its answer from
/// each call. Kept per table like [`asked`]'s variants.
pub(crate) fn handing_on(format: Arc<Format>) -> Arc<Format> {
    variant(
        format,
        Ask {
            calls: Calls::NoneAsWritten,
            no_reasoning: false,
        },
    )
}

/// What a request asks of the table's calls: read as the table reads them, none
/// ([`Format::without_calls`]), none with each message's frame kept as written
/// ([`Format::without_calls_as_written`]), or the one the JSON-schema constraint forces
/// ([`Format::with_forced_call`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Calls {
    Read,
    None,
    NoneAsWritten,
    Forced(ForcedCall),
}

/// What a request asks of the table that reads it: the key of a kept variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Ask {
    calls: Calls,
    no_reasoning: bool,
}

/// The variant of `format` that `ask` makes, kept per shared table.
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

/// The variants made of the shared tables, by the table's address and the ask.
static ASKED_VARIANTS: LazyLock<RwLock<AskedVariants>> =
    LazyLock::new(|| RwLock::new(FxHashMap::default()));

/// Keyed by the shared table's address, which is the process's own, and the ask.
type AskedVariants = FxHashMap<(usize, Ask), AskedVariant>;

/// Variants kept before the map starts over: tables come to a few hundred, each with up to three
/// asks, one more for a parse route and four for a forced call; the tables of the models a
/// gateway runs stay under it, and tables built per worker cannot grow the map without bound.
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

/// [`assign_for`] with the table decision read here ([`reading`]), the provider profile derived
/// from the model and workers that do not say where they start a grammar, as the tests ask it.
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

/// Assign the resolved format, rendered prompt and request constraints to one response.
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
            // The required call's list opens with its bracket: the schema's root is the
            // gateway's own.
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

/// Where the reader of a forced call under the JSON schema starts, by where the model's workers
/// start a grammar together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForcedStart {
    /// The output is held to the schema from the first token, so the JSON comes alone whatever the
    /// prompt opened: the reader starts in the call, with nothing of the prompt replayed.
    InTheCall,
    /// The grammar starts after the reasoning: the thought and its close come first, and the
    /// prompt's replay reads them (as reasoning, or as content where the request keeps it there).
    AfterTheReplay,
    /// Workers that do not say, or start at both places, leave the shape to the output. The
    /// reader stands after the prompt's replay; an output that opens as the JSON does (its
    /// opener, then a byte the JSON can write after it, whitespace aside) is the call from the
    /// opener, nothing replayed ([`Reader::decide`]). Misread, as no reader can tell them apart:
    /// a thought that itself opens as the JSON does, or behind whitespace that fills the deciding
    /// bytes ([`DECIDING_BYTES`], the opener counted where one came), reads as the call; where
    /// reasoning is separated, a named call's JSON opening with a byte other than the brace
    /// reads as the thought ([`assign_for`]).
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

/// Whether `schema`, the text of the JSON schema the engine holds the output to, says at its
/// root that the output is an object (`"type": "object"`), so its first byte is a brace. A root
/// that names no type, or several, does not say so: the empty schema of a function declared
/// without parameters, a `$ref` or a union at the root, whatever they resolve to. Only the
/// root's `type` is read.
fn holds_to_an_object(schema: &str) -> bool {
    #[derive(serde::Deserialize)]
    struct Root<'a> {
        #[serde(borrow, rename = "type")]
        kind: Option<&'a str>,
    }
    serde_json::from_str::<Root<'_>>(schema).is_ok_and(|root| root.kind == Some("object"))
}

/// Whether `byte` can follow `opener` in the JSON it opens, whitespace aside: a member's key
/// (`"`) or `}` after `{`, a call's `{` or `]` after `[`.
fn follows_the_opener(opener: u8, byte: u8) -> bool {
    matches!((opener, byte), (b'{', b'"' | b'}') | (b'[', b'{' | b']'))
}

/// The engine's finish reason as Symphony takes it, beside the matched stop the client is told
/// (the stop decoder's, else the engine's). A matched string is a stop sequence of the request's
/// and reaches Symphony as `Other("stop")`: a stop sequence never completes a call, while a
/// table's stop row closes the call it finds open at the model's stop alone
/// (`symphony::Format::closes_at_stop`). A matched token id is the model's stop, with one
/// exception this reads wrong: a single-token stop string the gateway forwards as a stop id
/// (`resolve_string_stops`, for SGLang and the token-only wires) comes back as that id and reads
/// as a stop sequence only where the stop decoder matched its text first; a special token
/// `skip_special_tokens` hides reads as the model's stop. The API's reason is `stop` either way.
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
    /// The calls made in the output.
    pub tool_calls: u32,
    /// The engine tokens spent on reasoning, markers excluded.
    pub reasoning_tokens: u32,
}

/// The `Finish` event among `events`, if the output ended.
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

/// The delta the reader feeds the engine for one engine chunk: the text the stop decoder released,
/// the span of every token in it and the tokens read. The step's events borrow its text, so it
/// lives with the caller, and a stream refills the same one every step.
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

    /// Empties the delta for a read of `tokens` tokens, reserving room first so a whole output
    /// read in one step does not grow both vectors by doubling. A one-token step skips it: its
    /// push grows an empty vector the same way, and a stream's delta keeps its capacity.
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

    /// Adds `other`'s text and tokens after this one's, each span at its place in the joined
    /// text.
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

/// The most text the reader holds before it decides a start ([`Undecided`]): the newline and
/// indentation a pretty-printed JSON writes after its opener fit under it.
const DECIDING_BYTES: usize = 64;

/// A forced call's start that the output's first bytes decide ([`Assignment::opener`]): what the
/// reader keeps until they arrive.
struct Undecided {
    /// The part of the prompt the engine replays, unless the output starts in the call.
    prompt: Box<str>,
    opener: u8,
    /// Whether the output's first byte that is not whitespace came and was the opener: the next
    /// such byte decides. Kept so each step scans its own delta alone.
    opened: bool,
    /// What the output wrote before its start was decided (leading whitespace, the opener, the
    /// whitespace after it) with its tokens' spans, read once decided. Text stays short of
    /// [`DECIDING_BYTES`] (the step that fills them decides); a kept-back token adds a span and
    /// no text.
    held: Delta,
}

/// One choice's reader: the engine over the choice's output, fed what the stop decoder releases
/// with each token's span. A step's events go into the caller's [`Events`] and borrow the step's
/// [`Delta`] text, so the caller reads them in place and recycles the buffer (`docs/engine.md`).
/// What it reads is counted as it goes ([`telemetry`]) and recorded when the output ends.
pub(crate) struct Reader {
    engine: Engine,
    /// The `table` label ([`Assignment::table`]).
    table: &'static str,
    /// What the output said so far that was not content, reasoning or a call.
    tally: Tally,
    /// The last token the decoder saw: text it releases later belongs to it.
    last_token: Option<u32>,
    /// The bytes of the output read so far.
    read: usize,
    ended: bool,
    /// Drop the events of every call after the first.
    first_call_only: bool,
    /// The calls `tool_choice` forbids ([`Assignment::forbids_calls`]), dropped as the output
    /// makes them; the table read them whole.
    forbidden: ForbiddenCalls,
    /// Give every call the family's id by its place in the conversation
    /// ([`Assignment::forced_ids`]).
    forced_ids: Option<(CallIdFamily, usize)>,
    /// Whether the output showed the client anything yet: text, reasoning or a call.
    shown: bool,
    /// Whitespace dropped before the output showed anything: the template's if text follows, else
    /// the model's whole answer, released as one content event before the `Finish` ([`Self::end`]).
    unshown: String,
    /// Whether the output made a call (one that started). Nothing is held past one: what the table
    /// refuses beside a call is debris.
    called: bool,
    /// The bytes of the call blocks the table refused since the output's last text, while no call
    /// was made (`Dropped { MalformedCall }`: a block that names no call, Python or prose where the
    /// name goes): the slice from the first block's opener, with its leading marker and what was
    /// dropped between blocks, to the last refused byte ([`Self::hold_refused`]). Debris when
    /// text or a call follows; else released before the `Finish` ([`Self::end`]).
    refused: String,
    /// What the table dropped since the last event that was not a drop, while no call was made, run
    /// by run with its place in the output; a refused block's leading marker and the bytes between
    /// refused blocks go out with them ([`Self::hold_refused`]), the rest is the template's.
    framing: Vec<Framing>,
    /// The bytes of the runs `framing` holds in one buffer: a run is a range of it, and a run that
    /// follows the last one grows the last.
    framing_text: String,
    /// The test trap's text, if this process has one ([`isolation::test_trap`]): a step whose
    /// delta carries it panics the reader. `None` elsewhere: one branch per step.
    trap: Option<&'static str>,
    /// The request's span ([`Assignment::span`]), marked by [`Tally::mark`].
    span: Span,
    /// The request's mark ([`Assignment::marked`]).
    marked: Option<Arc<AtomicBool>>,
    /// The start the output's first bytes decide, until they do ([`Self::decide`]); `None` where
    /// the assignment knew it, and from the deciding byte on: one branch per step.
    undecided: Option<Box<Undecided>>,
}

impl Reader {
    /// A reader for one choice, seeded with the assignment's prompt; the events the prompt's
    /// replay gives (a thought the prompt opens) go into `out`, before the first delta's. `tools`
    /// are shared by every choice's reader. Where the output's first bytes decide the start
    /// ([`Assignment::opener`]) nothing is replayed here; the deciding step brings its events.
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
        let engine = Engine::shared(Arc::clone(&assignment.format), declared);
        let mut reader = Self {
            table: assignment.table(),
            engine: if assignment.json_answer {
                engine.reads_json_answer()
            } else {
                engine
            },
            tally: Tally::new(assignment.past_the_end),
            last_token: None,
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

    /// Starts the reader after `prompt`'s replay (an empty one leaves it at the table's first
    /// state), then reads what the output `held` before its start was decided. The events borrow
    /// nothing of the caller's (a thought the prompt opens or closes carries no prompt text, and
    /// held text is the reader's own), so they move from a buffer of their own into `out`.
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

    /// Decides a start the output's first bytes decide ([`Undecided`]), by the bytes among the
    /// output's first [`DECIDING_BYTES`] that are not whitespace, wherever the steps cut them.
    /// The first such byte picks: any byte but the JSON's opener starts the reader where the
    /// prompt's replay leaves it. After the opener the next such byte can only refute: one the
    /// JSON can write there ([`follows_the_opener`]) starts the reader in the call, nothing of
    /// the prompt replayed; any other is a thought that began with the opener's byte, read after
    /// the replay. Deciding bytes that run out on whitespace, before the opener or after it,
    /// start the reader in the call. Whitespace is ASCII's, the form feed among it, which JSON
    /// does not take: no grammar writes it, so none comes where the schema holds the output.
    /// `true`: the start's events and the held ones are in `out` ahead of the step's own, and the
    /// caller reads `delta`. `false`: the delta decides nothing (whitespace alone, or the opener
    /// with nothing after it, short of the deciding bytes), is held with its spans, and the caller
    /// reads nothing.
    fn decide(&mut self, delta: &Delta, out: &mut Events<'_>) -> Result<bool, SymphonyError> {
        let Some(mut undecided) = self.undecided.take() else {
            return Ok(true);
        };
        // The deciding bytes this delta holds: what was held is short of them.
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

    /// Under `parallel_tool_calls: false` or `disable_parallel_tool_use`, the events of every call
    /// after the first are dropped: the table's grammar limits a forced call, the reader limits a
    /// free one.
    pub(crate) fn first_call_only(mut self, on: bool) -> Self {
        self.first_call_only = on;
        self
    }

    /// For a stream: a call starts at its name ([`Engine::starts_calls_at_name`]), so the client
    /// reads which function is called before the arguments' key arrives. A whole answer is read
    /// without it: an output cut behind a name holds no call there. The engine stays as built
    /// under a choice that drops a call (`none`, a named function, an allowed list, and a
    /// `required` list, which drops a call to a function the request does not declare) and where
    /// only the first call is taken ([`Self::first_call_only`], called before this): a call that
    /// ends before its arguments is no call there and its bytes stay content, which a call
    /// dropped at its name would take with it.
    pub(crate) fn starts_calls_at_name(mut self) -> Self {
        if self.forbidden.forbids == Forbids::Nothing && !self.first_call_only {
            self.engine = self.engine.starts_calls_at_name();
        }
        self
    }

    /// Reads `token_ids` through `decoder` as one delta: the text the decoder releases, with each
    /// token's span in it (zero-width for a token whose bytes it holds back), into `delta`, and
    /// the events into `out`, where they borrow the text. Says whether the decoder matched a
    /// stop, after which the rest of the tokens are not read.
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

    /// [`Self::read`] for a whole output that is not streamed, decoded a chunk of tokens at a
    /// time with the runtime worker handed back between chunks ([`decode_in_chunks`]).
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

    /// Decodes `token_ids` through `decoder` onto the end of `delta`: the released text, each
    /// token's span in it and the tokens. Says whether the decoder matched a stop, after which
    /// the rest of the tokens are not read. Always inlined: the streamed read stays one function.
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

    /// What a read does with the delta its tokens were decoded onto: the text counted, the
    /// start decided where the output's first bytes decide it, and the delta fed to the engine.
    /// Hands `stopped` on. Always inlined, as [`Self::decode`] is.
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

    /// Reads `text` the decoder released after its last token, which held it back as a possible
    /// stop: bytes of that token. The text moves into `delta`, whose text the events borrow.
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

    /// Ends the output with the engine's finish, once: the events, the last of them the `Finish`,
    /// go into `out`; nothing when the output already ended. Dropped bytes of two kinds are
    /// released as one content event right before the `Finish`:
    /// - an output that showed nothing (no text, no reasoning, no call) releases the whitespace it
    ///   dropped: the whole answer, not the template's spacing around text that never came. A
    ///   whole response's adapter applies its own rule for whitespace-only content. The markers
    ///   and separators dropped with it stay dropped;
    /// - an output that made no call and ended in call blocks the table refused (a call written as
    ///   Python where the name goes), after its thought or its text, releases the slice from the
    ///   first block's opener to the last refused byte, in the model's order. Whitespace before
    ///   the first opener and after the last refused byte stays the template's, and a block that
    ///   text or a call follows stays dropped.
    ///
    /// Recorded here under `who`: the span's mark when not clean ([`Tally::mark`]), then the
    /// counters and the line inside the span ([`Tally::report`]). Whitespace alone counts as
    /// `empty`, refused blocks as `malformed`, whether or not bytes were released.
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
        // An output that ended before its bytes decided its start (whitespace alone, or the
        // opener and nothing after it) stands where the prompt's replay leaves it.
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

    /// The error of an output the reader could not read whole: the decoder refused a token or
    /// the text it held, or the table refused the output ([`Self::feed`]). The output is recorded
    /// as failed for the table, left on the request's span with the bytes read so far, and is
    /// over: its end counts nothing more.
    pub(crate) fn failed(&mut self, why: String) -> SymphonyError {
        self.ended = true;
        telemetry::record_failed(self.table);
        if let Some(marked) = &self.marked {
            telemetry::mark_failed(&self.span, marked, self.table, self.read);
        }
        SymphonyError::Read(why)
    }

    /// Feeds `input` to the engine, its events into `out` after the ones already there: the
    /// reader's one way in. Calls take their family's id where the assignment gives one
    /// ([`Assignment::forced_ids`]), calls the request's choice forbids are dropped
    /// ([`ForbiddenCalls`]), and the rest are limited to the first call where the request asks.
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
        // Where the step's first event starts in the output: places the held runs below.
        let start = self.tally.at();
        // Under a choice that forbids calls the step is tallied where they are dropped
        // ([`ForbiddenCalls::drop_from`]).
        if !self.forbidden.any {
            for event in fresh.iter() {
                self.tally.see(event, self.first_call_only);
            }
        }
        // While no call is made, the bytes of the call blocks the table refuses are kept for the
        // end ([`Self::end`]), with the marker that led into the first and what was dropped
        // between two ([`Self::hold_refused`]); text after them makes them debris and the hold
        // starts over behind it, a call makes them debris for good. What the table dropped before
        // a thought is the template's.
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
        // Until the output shows something, the whitespace it drops is kept for the end
        // ([`Self::end`]); the first text, reasoning or call makes it the template's for good.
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

    /// `text` the table dropped at `at` in the output, a `marker` of the table or not: held after
    /// the runs dropped since the last event that was not a drop, joined to the last when neither
    /// is a marker and it follows it, so a run of whitespace is one entry however it arrived.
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

    /// `text`, bytes of a call block the table refused: held for the end after the block's opener
    /// when it is the first block (the last marker the table dropped before it; what came before
    /// the marker is the template's), else after everything dropped since the last refused byte
    /// (the whitespace between two blocks, the next opener).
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

    /// The held runs go, their one buffer kept for the next.
    fn clear_framing(&mut self) {
        self.framing.clear();
        self.framing_text.clear();
    }

    /// The output went on past what was held, with text or a call: the held runs are debris
    /// beside it, as the table says. After text the hold starts over, for the blocks that may end
    /// the answer; after a call nothing more is held (`called`).
    fn drop_held(&mut self) {
        self.refused.clear();
        self.clear_framing();
    }
}

/// The calls of one output that the request's `tool_choice` forbids ([`Forbids`]), dropped as the
/// reader meets them: every call under `none`; under a named function, an allowed list or
/// `required`, each call to a function outside the tools the choice leaves callable; none under
/// `auto`.
struct ForbiddenCalls {
    /// The choice forbids a call, some or every one: the one test a step pays under `auto`, which
    /// forbids none ([`Reader::feed`] tallies those steps itself).
    any: bool,
    forbids: Forbids,
    /// The engine's index of the call being dropped, from its start to its end.
    dropping: Option<u32>,
    /// How many calls were dropped so far, by which a call kept after them moves down.
    dropped: u32,
}

impl ForbiddenCalls {
    /// For a step under a choice that forbids calls ([`Self::any`]): tells `seen` of each of the
    /// step's `fresh` events whether the choice forbids it, then rewrites a forbidden call's
    /// events as dropped text (`event::forbidden_calls`), never a call or content.
    /// - A call is asked once, at its start ([`Forbids::call_to`]): by its function's name and by
    ///   the engine's word on whether the request declares it (the `Malformed { UnknownTool }`
    ///   event of no bytes right before the start, which goes with the call it announces).
    /// - The call's later events follow that answer by index, so no name is compared on a delta;
    ///   text the table could not read inside a dropped call goes with it.
    /// - A call kept after a dropped one moves down by the count dropped before it, so the calls
    ///   delivered are numbered from zero. The finish counts the calls kept; with none kept it is
    ///   forbidden too: a `tool_calls` finish is the engine's `stop` again.
    fn drop_from(&mut self, fresh: &mut [Event<'_>], mut seen: impl FnMut(&Event<'_>, bool)) {
        match self.forbids {
            Forbids::Nothing => {}
            Forbids::Every | Forbids::Undeclared | Forbids::AllBut(_) => {
                let mut undeclared = false;
                for event in fresh {
                    let announced = std::mem::take(&mut undeclared);
                    let forbidden = match event {
                        // The mark of a call to a function the request did not declare, which no
                        // choice leaves callable.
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
                        // Text the table could not read inside the call being dropped is that
                        // call's: it goes with it, as dropped text.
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

/// The capacity a held buffer takes on its first push, enough for a turn of a few calls and a
/// refused block; before it nothing is reserved.
const HELD_BYTES_FLOOR: usize = 256;
/// The runs `framing` holds before its first regrow.
const HELD_RUNS_FLOOR: usize = 8;

/// `text` onto `held`, the buffer reserved to the floor on its first push.
fn hold_text(held: &mut String, text: &str) {
    if held.capacity() == 0 {
        held.reserve(HELD_BYTES_FLOOR.max(text.len()));
    }
    held.push_str(text);
}

/// A run the table dropped, held until what follows says whose it is: a refused block's opener
/// and the bytes between two refused blocks go out with the blocks; the rest is the template's.
struct Framing {
    /// The run's bytes, in the reader's one buffer of held runs (`framing_text`).
    text: std::ops::Range<usize>,
    /// Where the run starts in the output.
    at: usize,
    /// Whether the run is a marker of the table (`Dropped { Wrapper }` with a byte that is not
    /// whitespace), as a block's opener is.
    marker: bool,
}

/// `released` goes into `out` as one content event right before the `Finish`, which stays the
/// last event: it makes way for the content and follows it.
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
