//! What the reader records about an output: counters per table, a sampled line per output with a
//! malformed run, an undeclared call or nothing shown, and the request span's `symphony.*` fields.
//! A run's text is model output and is never logged, but for the first undeclared function's name,
//! cut to `NAME_SHOWN` bytes, and above DEBUG only where it reads as a name.

use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        OnceLock,
    },
    time::Instant,
};

use metrics::{Counter, Key, Label, Level, Metadata};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_external_router::metrics::handles::keep_handles;
use symphony::{formats::Table, DropReason, Event, FinishReason, MalformedReason};
use tracing::{debug, warn, Span};

pub(crate) const OUTPUTS: &str = "smg_symphony_outputs_total";
pub(crate) const MALFORMED: &str = "smg_symphony_malformed_total";
pub(crate) const MALFORMED_BYTES: &str = "smg_symphony_malformed_bytes";
pub(crate) const CALLS_SUPPRESSED: &str = "smg_symphony_calls_suppressed_total";
pub(crate) const CALLS_FORBIDDEN: &str = "smg_symphony_calls_forbidden_total";
/// Whole Messages responses refused after the output was read (no outcome of its own), by
/// `table` and `reason` ([`record_refused`]): `tool_use_input`, a `tool_use` block that cannot
/// carry the arguments the model wrote.
pub(crate) const REFUSED: &str = "smg_symphony_refused_total";
/// The buckets of [`MALFORMED_BYTES`]: a marker's worth to a whole answer.
pub(crate) const MALFORMED_BYTES_BUCKETS: [f64; 9] = [
    1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0,
];

pub(crate) const TEMPLATE: &str = "response_template";
const OTHER_TABLE: &str = "other";
const NO_TABLE: &str = "none";

/// The `reason` labels, in the order of [`Tally::reasons`]: every reason the crate names
/// (`MalformedReason`, in its order, each under the crate's own spelling), so a dashboard tells a
/// stray tag from a call written in the wrong syntax without the sampled line; and `other` for a
/// reason this build does not know (the crate's enum is non-exhaustive).
const REASONS: [&str; 33] = [
    "unterminated_region",
    "invalid_arguments",
    "unknown_tool",
    "text_between_tags",
    "tag_out_of_place",
    "tag_cut_short",
    "tag_tail",
    "empty_name",
    "call_without_name",
    "call_without_function_tag",
    "second_function_tag",
    "closed_before_the_name",
    "text_where_the_name_should_be",
    "text_between_calls",
    "text_where_an_argument_should_begin",
    "text_in_place_of_the_list",
    "text_after_the_arguments",
    "text_after_the_list",
    "name_without_arguments",
    "name_without_a_call",
    "key_written_twice",
    "key_without_a_value",
    "key_cut_short",
    "value_cut_short",
    "empty_key",
    "block_without_a_complete_call",
    "no_forced_function",
    "marker_out_of_place",
    "open_at_the_stop",
    "open_at_the_marker",
    "open_at_a_siblings_tag",
    "stray_closing_tag",
    "other",
];
/// The place of `other` in [`REASONS`]: a reason the match below does not know.
const OTHER_REASON: usize = REASONS.len() - 1;
const OUTCOMES: [&str; 6] = [
    "clean",
    "malformed",
    "failed",
    "empty",
    "unknown_tool",
    "panicked",
];
const REFUSED_TOOL_USE_INPUT: &str = "tool_use_input";
const CLEAN: usize = 0;
const MALFORMED_OUTCOME: usize = 1;
const FAILED: usize = 2;
const EMPTY: usize = 3;
const UNKNOWN_TOOL: usize = 4;
const PANICKED: usize = 5;
/// The place of `unknown_tool` in [`REASONS`]; must match that array.
const UNKNOWN_TOOL_REASON: usize = 2;
const NAME_SHOWN: usize = 64;

pub(crate) fn table_label(name: &str) -> &'static str {
    Table::ALL
        .iter()
        .map(|table| table.name())
        .find(|table| *table == name)
        .unwrap_or(if name == TEMPLATE {
            TEMPLATE
        } else {
            OTHER_TABLE
        })
}

/// The arms follow the crate's enum; a variant this build does not know lands on `other`.
fn reason_index(why: MalformedReason) -> usize {
    match why {
        MalformedReason::UnterminatedRegion => 0,
        MalformedReason::InvalidArguments => 1,
        MalformedReason::UnknownTool => 2,
        MalformedReason::TextBetweenTags => 3,
        MalformedReason::TagOutOfPlace => 4,
        MalformedReason::TagCutShort => 5,
        MalformedReason::TagTail => 6,
        MalformedReason::EmptyName => 7,
        MalformedReason::CallWithoutName => 8,
        MalformedReason::CallWithoutFunctionTag => 9,
        MalformedReason::SecondFunctionTag => 10,
        MalformedReason::ClosedBeforeTheName => 11,
        MalformedReason::TextWhereTheNameShouldBe => 12,
        MalformedReason::TextBetweenCalls => 13,
        MalformedReason::TextWhereAnArgumentShouldBegin => 14,
        MalformedReason::TextInPlaceOfTheList => 15,
        MalformedReason::TextAfterTheArguments => 16,
        MalformedReason::TextAfterTheList => 17,
        MalformedReason::NameWithoutArguments => 18,
        MalformedReason::NameWithoutACall => 19,
        MalformedReason::KeyWrittenTwice => 20,
        MalformedReason::KeyWithoutAValue => 21,
        MalformedReason::KeyCutShort => 22,
        MalformedReason::ValueCutShort => 23,
        MalformedReason::EmptyKey => 24,
        MalformedReason::BlockWithoutACompleteCall => 25,
        MalformedReason::NoForcedFunction => 26,
        MalformedReason::MarkerOutOfPlace => 27,
        MalformedReason::OpenAtTheStop => 28,
        MalformedReason::OpenAtTheMarker => 29,
        MalformedReason::OpenAtASiblingsTag => 30,
        MalformedReason::StrayClosingTag => 31,
        _ => OTHER_REASON,
    }
}

fn streamed_a_piece_at_a_time(why: MalformedReason) -> bool {
    match why {
        MalformedReason::TextBetweenCalls
        | MalformedReason::TextBetweenTags
        | MalformedReason::TextInPlaceOfTheList
        | MalformedReason::TextAfterTheArguments
        | MalformedReason::TextAfterTheList => true,
        // The crate's enum is open: a reason this build does not know counts an event a run.
        _ => false,
    }
}

pub(crate) fn reason_label(why: MalformedReason) -> &'static str {
    REASONS[reason_index(why)]
}

/// The engine's finish as the line spells it, the public API's words: a stop sequence, which
/// the reader takes as another finish spelled `stop` (`reader::engine_finish`), is `stop`.
fn finish_label(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Other(other) if other == "stop" => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Abort => "abort",
        FinishReason::Other(_) => "other",
    }
}

pub(super) fn bytes_of(event: &Event) -> usize {
    match event {
        Event::Content(text) | Event::Reasoning(text) => text.text.len(),
        Event::Dropped { text, .. } | Event::Malformed { text, .. } => text.text.len(),
        Event::ToolCallStart { source, .. }
        | Event::ToolCallArguments { source, .. }
        | Event::ToolCallEnd { source, .. } => source.text.len(),
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => 0,
    }
}

fn shown_name(name: &str) -> Box<str> {
    let mut end = name.len().min(NAME_SHOWN);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    name[..end].into()
}

/// Whether what the model wrote as a function's name can be one, and is not other text it wrote.
fn reads_as_a_name(name: &str) -> bool {
    let name = name.strip_prefix('$').unwrap_or(name);
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_-.:/".contains(c))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Who<'a> {
    pub request_id: &'a str,
    pub model: &'a str,
    pub choice: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FirstRun {
    pub reason: &'static str,
    pub why: &'static str,
    pub at: usize,
    pub bytes: usize,
}

#[derive(Debug)]
struct Undeclared {
    name: Box<str>,
    reads_as_a_name: bool,
    bytes: usize,
    at: usize,
}

#[derive(Debug, Default)]
pub(crate) struct Tally {
    at: usize,
    reasons: Option<Box<[u32; REASONS.len()]>>,
    malformed_bytes: u64,
    first: Option<FirstRun>,
    run: Option<MalformedReason>,
    announced: bool,
    naming: bool,
    undeclared: Option<Undeclared>,
    suppressed_calls: u32,
    forbidden_calls: u32,
    tool_calls: u32,
    shown: u64,
    calls_begun: u32,
    dropped_space: u64,
    dropped_wrapping: u64,
    dropped_tokens: u32,
    finish: &'static str,
    released: u64,
    past_the_end: bool,
    markers_past_the_end: u32,
}

impl Tally {
    /// `past_the_end`: the stop decoder was told not to stop at the end-of-turn token, so every
    /// marker kept as text in such an output is counted apart and is no run.
    pub(crate) fn new(past_the_end: bool) -> Self {
        Self {
            past_the_end,
            ..Self::default()
        }
    }

    pub(crate) fn see(&mut self, event: &Event, first_call_only: bool) {
        let announced = std::mem::take(&mut self.announced);
        let naming = std::mem::take(&mut self.naming);
        let run = self.run.take();
        match event {
            Event::Content(text) | Event::Reasoning(text) => {
                self.shown += text.text.len() as u64;
            }
            Event::ToolCallArguments { source, .. } | Event::ToolCallEnd { source, .. } => {
                self.shown += source.text.len() as u64;
            }
            // The guard is per output, not per position.
            Event::Malformed {
                text,
                why: MalformedReason::MarkerOutOfPlace,
            } if self.past_the_end => {
                self.shown += text.text.len() as u64;
                self.markers_past_the_end += 1;
            }
            Event::Malformed { text, why }
                if run == Some(*why) && streamed_a_piece_at_a_time(*why) =>
            {
                self.shown += text.text.len() as u64;
                self.malformed_bytes += text.text.len() as u64;
                self.run = run;
                if announced {
                    self.announced = true;
                    if let Some(first) = &mut self.first {
                        first.bytes += text.text.len();
                    }
                }
            }
            Event::Malformed { text, why } => {
                self.shown += text.text.len() as u64;
                self.reasons
                    .get_or_insert_with(|| Box::new([0; REASONS.len()]))[reason_index(*why)] += 1;
                self.malformed_bytes += text.text.len() as u64;
                self.run = Some(*why);
                if matches!(why, MalformedReason::UnknownTool) {
                    self.naming = true;
                } else if self.first.is_none() {
                    self.first = Some(FirstRun {
                        reason: reason_label(*why),
                        why: why.sentence(),
                        at: self.at,
                        bytes: text.text.len(),
                    });
                    self.announced = true;
                }
            }
            // At a cut call's end the bytes held come before the event (`tagged::end_cut_call`):
            // they count, and the run keeps the size its event carried.
            Event::Dropped {
                text,
                why: DropReason::MalformedCall,
            } => {
                self.malformed_bytes += text.text.len() as u64;
                // A run goes on over the bytes it refuses.
                self.run = run;
                if announced {
                    self.announced = true;
                    if let Some(first) = &mut self.first {
                        first.bytes += text.text.len();
                    }
                }
            }
            Event::Dropped { text, why } => {
                match why {
                    DropReason::Whitespace => self.dropped_space += text.text.len() as u64,
                    _ => self.dropped_wrapping += text.text.len() as u64,
                }
                self.dropped_tokens += text.tokens.unwrap_or(0);
            }
            Event::ToolCallStart {
                index,
                name,
                source,
                ..
            } => {
                self.calls_begun += 1;
                self.shown += source.text.len() as u64;
                if first_call_only && *index > 0 {
                    self.suppressed_calls += 1;
                }
                if naming && self.undeclared.is_none() {
                    self.undeclared = Some(Undeclared {
                        name: shown_name(name),
                        reads_as_a_name: reads_as_a_name(name),
                        bytes: name.len(),
                        at: self.at,
                    });
                }
            }
            Event::Finish {
                reason, tool_calls, ..
            } => {
                // The count the client gets: the pass that drops the calls after the first caps
                // it after this tally sees the event (`event::first_call_only`).
                self.tool_calls = if first_call_only {
                    (*tool_calls).min(1)
                } else {
                    *tool_calls
                };
                self.finish = finish_label(reason);
            }
            Event::ReasoningStart | Event::ReasoningEnd => {}
        }
        self.at += bytes_of(event);
    }

    /// The reader drops the call after this tally sees it (`event::forbidden_calls`); a finish
    /// given as `tool_calls` with no call kept is the `stop` the client gets.
    pub(crate) fn see_forbidden(&mut self, event: &Event) {
        match event {
            Event::ToolCallStart { source, .. } => {
                self.forbidden_calls += 1;
                self.dropped_wrapping += source.text.len() as u64;
                self.dropped_tokens += source.tokens.unwrap_or(0);
            }
            Event::ToolCallArguments { source, .. } | Event::ToolCallEnd { source, .. } => {
                self.dropped_wrapping += source.text.len() as u64;
                self.dropped_tokens += source.tokens.unwrap_or(0);
            }
            Event::Malformed {
                why: MalformedReason::UnknownTool,
                ..
            } => {}
            Event::Finish { reason, .. } => {
                self.tool_calls = 0;
                self.finish = finish_label(match reason {
                    FinishReason::ToolCalls => &FinishReason::Stop,
                    other => other,
                });
            }
            _ => {
                self.see(event, false);
                return;
            }
        }
        // The flags a `Malformed` event sets for the event after it belong to a run this tally
        // did not see as such: an announced run is never a call's events.
        self.announced = false;
        self.naming = false;
        self.run = None;
        self.at += bytes_of(event);
    }

    /// Text pushed right after text of its kind joins the last event rather than making one, so the
    /// next event starts after these bytes.
    pub(crate) fn grew(&mut self, bytes: usize) {
        self.at += bytes;
        self.shown += bytes as u64;
    }

    pub(super) fn at(&self) -> usize {
        self.at
    }

    pub(super) fn is_empty(&self) -> bool {
        self.shown == 0 && self.calls_begun == 0 && self.malformed() == 0
    }

    pub(super) fn released(&mut self, bytes: usize) {
        self.released += bytes as u64;
    }

    #[cfg(test)]
    pub(super) fn first_run(&self) -> Option<&FirstRun> {
        self.first.as_ref()
    }

    fn reasons(&self) -> &[u32] {
        self.reasons.as_deref().map_or(&[], |reasons| &reasons[..])
    }

    fn malformed(&self) -> u32 {
        self.reasons().iter().sum()
    }

    fn undeclared_calls(&self) -> u32 {
        self.reasons()
            .get(UNKNOWN_TOOL_REASON)
            .copied()
            .unwrap_or(0)
    }

    fn reasons_seen(&self) -> String {
        let mut seen = String::new();
        for (count, label) in self.reasons().iter().zip(REASONS) {
            if *count > 0 {
                if !seen.is_empty() {
                    seen.push(',');
                }
                seen.push_str(label);
            }
        }
        seen
    }

    fn write_unknown_tool(
        &self,
        series: &Series,
        table: &'static str,
        who: Who<'_>,
        undeclared: u32,
    ) {
        let Some(suppressed_lines) = series.unknown_tool_lines.allow() else {
            return;
        };
        let (mut tool, tool_bytes, at, shown) = match &self.undeclared {
            Some(call) => (&*call.name, call.bytes, call.at, call.reads_as_a_name),
            None => ("", 0, 0, true),
        };
        if !shown {
            debug!(
                target: "smg::symphony",
                request_id = who.request_id,
                choice = who.choice,
                tool,
                "The undeclared function's name does not read as one"
            );
            tool = "";
        }
        warn!(
            target: "smg::symphony",
            request_id = who.request_id,
            choice = who.choice,
            model = who.model,
            table,
            outcome = OUTCOMES[UNKNOWN_TOOL],
            finish = self.finish,
            undeclared_calls = undeclared,
            tool,
            tool_bytes,
            at,
            tool_calls = self.tool_calls,
            suppressed_calls = self.suppressed_calls,
            suppressed_lines,
            "Symphony read a call to a function the request did not declare; the call went out as the model named it"
        );
    }

    fn outcome(&self) -> usize {
        let malformed = self.malformed();
        let undeclared = self.undeclared_calls();
        if malformed > undeclared {
            MALFORMED_OUTCOME
        } else if undeclared > 0 {
            UNKNOWN_TOOL
        } else if self.is_empty() {
            EMPTY
        } else {
            CLEAN
        }
    }

    /// `marked` is the request's: the first reading that is not clean sets it and stands on the
    /// span, so the span never shows the fields of two readings.
    pub(crate) fn mark(&self, span: &Span, marked: &AtomicBool, table: &'static str, choice: u32) {
        let outcome = self.outcome();
        if outcome == CLEAN || marked.swap(true, Ordering::AcqRel) {
            return;
        }
        let reason = match outcome {
            UNKNOWN_TOOL => REASONS[UNKNOWN_TOOL_REASON],
            _ => self.first.as_ref().map_or("", |first| first.reason),
        };
        Mark {
            table,
            outcome: OUTCOMES[outcome],
            choice: Some(choice),
            reason,
            bytes: Some(self.at as u64),
            malformed_bytes: self.malformed_bytes,
            finish: self.finish,
        }
        .on(span);
    }

    pub(crate) fn report(&self, table: &'static str, who: Who<'_>) {
        let series = series(table);
        let malformed = self.malformed();
        let undeclared = self.undeclared_calls();
        let empty = self.is_empty();
        let outcome = self.outcome();
        increment(&series.outputs[outcome], 1);
        // A forbidden call is counted whatever the outcome: an output of forbidden calls alone
        // is an empty one for the client, and this counter says why.
        if self.forbidden_calls > 0 {
            increment(&series.calls_forbidden, u64::from(self.forbidden_calls));
        }
        if empty {
            let Some(suppressed_lines) = series.empty_lines.allow() else {
                return;
            };
            warn!(
                target: "smg::symphony",
                request_id = who.request_id,
                choice = who.choice,
                model = who.model,
                table,
                outcome = OUTCOMES[EMPTY],
                finish = self.finish,
                bytes = self.at,
                whitespace_bytes = self.dropped_space,
                wrapper_bytes = self.dropped_wrapping,
                dropped_tokens = self.dropped_tokens,
                forbidden_calls = self.forbidden_calls,
                released_bytes = self.released,
                suppressed_lines,
                "Symphony read an output with no text, reasoning or call: whitespace and framing alone, or nothing"
            );
            return;
        }
        if self.markers_past_the_end > 0 {
            debug!(
                target: "smg::symphony",
                request_id = who.request_id,
                choice = who.choice,
                model = who.model,
                table,
                markers = self.markers_past_the_end,
                finish = self.finish,
                bytes = self.at,
                "Symphony kept markers of the table as text in an output the request ran past the model's own end"
            );
        }
        if malformed == 0 && self.suppressed_calls == 0 {
            return;
        }
        for (count, key) in self.reasons().iter().zip(&series.malformed) {
            if *count > 0 {
                increment(key, u64::from(*count));
            }
        }
        if outcome == MALFORMED_OUTCOME {
            observe(&series.malformed_bytes, self.malformed_bytes as f64);
        }
        if self.suppressed_calls > 0 {
            increment(&series.calls_suppressed, u64::from(self.suppressed_calls));
        }
        if malformed == 0 {
            return;
        }
        if outcome == UNKNOWN_TOOL {
            self.write_unknown_tool(series, table, who, undeclared);
            return;
        }
        let (reason, why, at, bytes) = match &self.first {
            Some(first) => (first.reason, first.why, first.at, first.bytes),
            None => ("", "", 0, 0),
        };
        let Some(suppressed_lines) = series.malformed_lines[reason_slot(reason)].allow() else {
            return;
        };
        let outcome = OUTCOMES[outcome];
        warn!(
            target: "smg::symphony",
            request_id = who.request_id,
            choice = who.choice,
            model = who.model,
            table,
            outcome,
            malformed,
            malformed_bytes = self.malformed_bytes,
            reason,
            why,
            at,
            bytes,
            reasons = %self.reasons_seen(),
            tool_calls = self.tool_calls,
            suppressed_calls = self.suppressed_calls,
            released_bytes = self.released,
            suppressed_lines,
            "Symphony did not read the whole output as content, reasoning and calls"
        );
    }
}

pub(crate) fn record_failed(table: &'static str) {
    increment(&series(table).outputs[FAILED], 1);
}

/// Leaves a failed output on `span`, the request's: the table, the outcome and the `bytes` read
/// when it failed. No run names a reason and the engine's finish is not known yet. `marked` is
/// the request's, as for [`Tally::mark`]: a failure after a reading's mark leaves the mark (the
/// failure has its ERROR line and its counter).
pub(crate) fn mark_failed(span: &Span, marked: &AtomicBool, table: &'static str, bytes: usize) {
    if marked.swap(true, Ordering::AcqRel) {
        return;
    }
    Mark {
        table,
        outcome: OUTCOMES[FAILED],
        choice: None,
        reason: "",
        bytes: Some(bytes as u64),
        malformed_bytes: 0,
        finish: "",
    }
    .on(span);
}

/// The boundary that catches the panic records after any reading's mark: table and outcome
/// overwrite, and a reading's other fields stay as before the panic.
pub(crate) fn mark_panicked(span: &Span, table: Option<&'static str>) {
    Mark {
        table: table.unwrap_or(NO_TABLE),
        outcome: OUTCOMES[PANICKED],
        choice: None,
        reason: "",
        bytes: None,
        malformed_bytes: 0,
        finish: "",
    }
    .on(span);
}

pub(crate) struct Mark {
    pub table: &'static str,
    pub outcome: &'static str,
    pub choice: Option<u32>,
    pub reason: &'static str,
    pub bytes: Option<u64>,
    pub malformed_bytes: u64,
    pub finish: &'static str,
}

impl Mark {
    pub(crate) fn on(&self, span: &Span) {
        span.record("symphony.table", self.table);
        span.record("symphony.outcome", self.outcome);
        if let Some(choice) = self.choice {
            span.record("symphony.choice", choice);
        }
        if !self.reason.is_empty() {
            span.record("symphony.reason", self.reason);
        }
        if let Some(bytes) = self.bytes {
            span.record("symphony.bytes", bytes);
        }
        if self.malformed_bytes > 0 {
            span.record("symphony.malformed_bytes", self.malformed_bytes);
        }
        if !self.finish.is_empty() {
            span.record("symphony.finish", self.finish);
        }
    }
}

fn reason_slot(label: &str) -> usize {
    REASONS
        .iter()
        .position(|reason| *reason == label)
        .unwrap_or(0)
}

pub(crate) fn record_refused(table: &'static str) {
    increment(&series(table).refused, 1);
}

pub(crate) fn record_panicked(table: &'static str) {
    increment(&series(table).outputs[PANICKED], 1);
}

pub(crate) fn init_table_series(table: &'static str) {
    let series = series(table);
    for key in series.outputs.iter().chain(series.malformed.iter()).chain([
        &series.calls_suppressed,
        &series.calls_forbidden,
        &series.refused,
    ]) {
        publish(key);
    }
    // A histogram has no zero to set: registering it publishes the family with an empty
    // distribution.
    let _ = metrics::with_recorder(|recorder| {
        recorder.register_histogram(&series.malformed_bytes, &METADATA)
    });
}

/// The counter under `key`, at zero if it did not exist: `absolute(0)` never lowers a counter.
fn publish(key: &Key) {
    metrics::with_recorder(|recorder| recorder.register_counter(key, &METADATA)).absolute(0);
}

static METADATA: Metadata<'static> =
    Metadata::new(module_path!(), Level::INFO, Some(module_path!()));

thread_local! {
    /// Keyed by the series key's address: every key lives in [`SERIES`] for the process's life, so
    /// its address names it.
    static KEPT_COUNTERS: RefCell<FxHashMap<usize, Counter>> = RefCell::new(FxHashMap::default());
}

fn register_counter(key: &Key) -> Counter {
    metrics::with_recorder(|recorder| recorder.register_counter(key, &METADATA))
}

fn increment(key: &Key, by: u64) {
    if !keep_handles() {
        register_counter(key).increment(by);
        return;
    }
    KEPT_COUNTERS.with_borrow_mut(|kept| {
        kept.entry(std::ptr::from_ref(key) as usize)
            .or_insert_with(|| register_counter(key))
            .increment(by);
    });
}

#[cfg(test)]
fn reset_kept() {
    KEPT_COUNTERS.with_borrow_mut(|kept| kept.clear());
}

fn observe(key: &Key, value: f64) {
    metrics::with_recorder(|recorder| recorder.register_histogram(key, &METADATA)).record(value);
}

/// The keys of one table's series, built once, and the bucket for its lines.
struct Series {
    /// [`OUTPUTS`] by outcome, in the order of [`OUTCOMES`].
    outputs: [Key; OUTCOMES.len()],
    /// [`MALFORMED`] by reason, in the order of [`REASONS`].
    malformed: [Key; REASONS.len()],
    malformed_bytes: Key,
    calls_suppressed: Key,
    calls_forbidden: Key,
    refused: Key,
    malformed_lines: [Sampler; REASONS.len()],
    empty_lines: Sampler,
    unknown_tool_lines: Sampler,
}

impl Series {
    fn new(table: &'static str) -> Self {
        let key = |name: &'static str, labels: &[(&'static str, &'static str)]| {
            let mut all = vec![Label::from_static_parts("table", table)];
            all.extend(
                labels
                    .iter()
                    .map(|(key, value)| Label::from_static_parts(key, value)),
            );
            Key::from_parts(name, all)
        };
        Self {
            outputs: OUTCOMES.map(|outcome| key(OUTPUTS, &[("outcome", outcome)])),
            malformed: REASONS.map(|reason| key(MALFORMED, &[("reason", reason)])),
            malformed_bytes: key(MALFORMED_BYTES, &[]),
            calls_suppressed: key(CALLS_SUPPRESSED, &[]),
            calls_forbidden: key(CALLS_FORBIDDEN, &[]),
            refused: key(REFUSED, &[("reason", REFUSED_TOOL_USE_INPUT)]),
            malformed_lines: std::array::from_fn(|_| Sampler::new()),
            empty_lines: Sampler::new(),
            unknown_tool_lines: Sampler::new(),
        }
    }
}

/// Series for the registry's tables in order, followed by the template and other formats.
static SERIES: SeriesSlots = SeriesSlots::new();

const SERIES_COUNT: usize = Table::ALL.len() + 2;

struct SeriesSlots([OnceLock<Box<Series>>; SERIES_COUNT]);

impl SeriesSlots {
    const fn new() -> Self {
        Self([const { OnceLock::new() }; SERIES_COUNT])
    }

    fn get(&self, index: usize) -> &Series {
        self.0[index].get_or_init(|| Box::new(build_series(index)))
    }
}

fn build_series(index: usize) -> Series {
    let label = match Table::ALL.get(index) {
        Some(table) => table.name(),
        None if index == Table::ALL.len() => TEMPLATE,
        None => OTHER_TABLE,
    };
    Series::new(label)
}

#[cfg(test)]
thread_local! {
    /// Built on first use and kept for the process's life as the shared ones are, because a key's
    /// address names its kept counter.
    static OWN_SERIES: RefCell<Option<FxHashMap<usize, &'static Series>>> =
        const { RefCell::new(None) };
}

fn series_index(table: &'static str) -> usize {
    Table::ALL
        .iter()
        .position(|candidate| candidate.name() == table)
        .unwrap_or_else(|| Table::ALL.len() + usize::from(table != TEMPLATE))
}

fn series(table: &'static str) -> &'static Series {
    let index = series_index(table);
    #[cfg(test)]
    if let Some(own) = OWN_SERIES.with_borrow_mut(|own| {
        own.as_mut().map(|own| {
            *own.entry(index)
                .or_insert_with(|| Box::leak(Box::new(build_series(index))))
        })
    }) {
        return own;
    }
    SERIES.get(index)
}

#[cfg(test)]
pub(crate) fn own_series() -> OwnSeries {
    let owner = OWN_SERIES.with_borrow_mut(|own| {
        let first = own.is_none();
        if first {
            *own = Some(FxHashMap::default());
        }
        first
    });
    OwnSeries { owner }
}

#[cfg(test)]
#[must_use = "the series are the thread's own only while the guard lives"]
pub(crate) struct OwnSeries {
    owner: bool,
}

#[cfg(test)]
impl Drop for OwnSeries {
    fn drop(&mut self) {
        if self.owner {
            OWN_SERIES.with_borrow_mut(|own| *own = None);
        }
    }
}

#[derive(Debug)]
pub(crate) struct Sampler {
    burst: f64,
    refill_per_second: f64,
    state: Mutex<(f64, Option<Instant>)>,
    suppressed: AtomicU32,
}

impl Sampler {
    const BURST: f64 = 20.0;
    const REFILL_PER_SECOND: f64 = 2.0;

    fn new() -> Self {
        Self::with(Self::BURST, Self::REFILL_PER_SECOND)
    }

    pub(crate) fn with(burst: f64, refill_per_second: f64) -> Self {
        Self {
            burst,
            refill_per_second,
            state: Mutex::new((burst, None)),
            suppressed: AtomicU32::new(0),
        }
    }

    /// Whether a line may be written now: the lines refused since the last one written, when it
    /// may; `None` when it may not.
    pub(crate) fn allow(&self) -> Option<u32> {
        let mut state = self.state.lock();
        let now = Instant::now();
        let (tokens, last) = &mut *state;
        if let Some(last) = last {
            *tokens = (*tokens
                + now.saturating_duration_since(*last).as_secs_f64() * self.refill_per_second)
                .min(self.burst);
        }
        *last = Some(now);
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            drop(state);
            Some(self.suppressed.swap(0, Ordering::Relaxed))
        } else {
            drop(state);
            self.suppressed.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/telemetry/tests.rs"]
mod tests;
