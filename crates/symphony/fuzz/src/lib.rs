//! The harness every fuzz target shares: [`decode`] reads the fuzzer's bytes as a case, and
//! [`check`] replays it whole and in pieces and asserts the crate's contract. Every breach message
//! starts with `breach <name>:`.

#![forbid(unsafe_code)]

use std::{fs, io::Write, path::Path, sync::OnceLock};

pub use libfuzzer_sys::fuzz_target;
use openai_protocol::common::{Function, Tool};
use serde_json::{json, Value};
use symphony::{
    adapt::{chat, messages, responses},
    formats::{deepseek_v4_1::TAG_TOKENS, Table},
    json::{PartialJson, Prefix},
    CallIds, CallSyntax, Declared, DropReason, Engine, EngineFinish, Event, Events, FinishReason,
    Input, MalformedReason, Parser,
};

#[path = "../../tests/common/slices.rs"]
pub mod slices;

pub use slices::{Recorded, Slice};

#[path = "../../tests/common/quoting.rs"]
mod quoting;

pub const TARGETS: &[(&str, Option<Table>)] = &[
    ("any_table", None),
    ("json_calls", Some(Table::Qwen3)),
    ("tagged_calls", Some(Table::Qwen3Tagged)),
    ("keyed_calls", Some(Table::Glm)),
    ("attributed_calls", Some(Table::DeepSeekV4_1)),
    ("message_calls", Some(Table::KimiK3)),
    ("xml_calls", Some(Table::MinimaxM3)),
    ("gemma_calls", Some(Table::Gemma4)),
    ("pythonic_calls", Some(Table::Lfm2_5)),
];

/// The breach names this run looks past: `SYMPHONY_FUZZ_ALLOW`, comma separated, read once.
fn allowances() -> &'static [String] {
    static ALLOWED: OnceLock<Vec<String>> = OnceLock::new();
    ALLOWED.get_or_init(|| {
        std::env::var("SYMPHONY_FUZZ_ALLOW")
            .map(|list| list.split(',').map(|n| n.trim().to_string()).collect())
            .unwrap_or_default()
    })
}

pub fn allowed(name: &str) -> bool {
    allowances().iter().any(|allowed| allowed == name)
}

fn breach(name: &str, holds: bool, message: impl FnOnce() -> String) {
    if !holds && !allowed(name) {
        panic!("breach {name}: {}", message());
    }
}

pub fn table_of(target: &str) -> Option<Option<Table>> {
    TARGETS
        .iter()
        .find(|(name, _)| *name == target)
        .map(|(_, table)| *table)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub table: Table,
    pub prompt: String,
    pub output: String,
    pub cuts: Vec<usize>,
    pub empty_between: bool,
    pub finish: EngineFinish,
}

const TAIL: usize = 12;
const FLAG_EMPTY_BETWEEN: u8 = 1;
const FLAG_WHOLE: u8 = 8;

/// Shorter than the tail, the bytes are the output alone, read whole with a stop.
pub fn decode(data: &[u8], table: Option<Table>) -> Case {
    let (text, tail) = if data.len() >= TAIL {
        data.split_at(data.len() - TAIL)
    } else {
        (data, &[][..])
    };
    let text = String::from_utf8_lossy(text).into_owned();
    let byte = |at: usize| tail.get(at).copied().unwrap_or(0);
    let table = table.unwrap_or(Table::ALL[byte(11) as usize % Table::ALL.len()]);
    let flags = byte(8);
    let finish = match (flags >> 1) & 3 {
        0 => EngineFinish::Stop,
        1 => EngineFinish::Length,
        2 => EngineFinish::Abort,
        _ => EngineFinish::Other("content_filter".to_string()),
    };
    let (prompt, output) = split_prompt(text, byte(9) as usize);
    let scale = 1 + byte(10) as usize % 8;
    let cuts = if flags & FLAG_WHOLE != 0 || tail.is_empty() {
        Vec::new()
    } else {
        let sizes: Vec<usize> = tail[..8]
            .iter()
            .map(|b| scale * (1 + *b as usize % 16))
            .collect();
        plan(&output, &sizes)
    };
    Case {
        table,
        prompt,
        output,
        cuts,
        empty_between: flags & FLAG_EMPTY_BETWEEN != 0,
        finish,
    }
}

pub fn encode(table: Table, prompt: &str, output: &str) -> Result<Vec<u8>, String> {
    let prompt_len = u8::try_from(prompt.len()).map_err(|_| {
        format!(
            "a prompt tail of {} bytes does not fit the seed",
            prompt.len()
        )
    })?;
    let Some(index) = Table::ALL.iter().position(|t| *t == table) else {
        return Err(format!("{} is not in Table::ALL", table.name()));
    };
    let mut data = Vec::with_capacity(prompt.len() + output.len() + TAIL);
    data.extend_from_slice(prompt.as_bytes());
    data.extend_from_slice(output.as_bytes());
    data.extend_from_slice(&[3; 8]);
    data.push(0);
    data.push(prompt_len);
    data.push(0);
    data.push(index as u8);
    Ok(data)
}

fn split_prompt(text: String, len: usize) -> (String, String) {
    let mut at = len.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    let output = text[at..].to_string();
    let mut prompt = text;
    prompt.truncate(at);
    (prompt, output)
}

fn plan(text: &str, sizes: &[usize]) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut in_piece = 0;
    let mut which = 0;
    for (at, _) in text.char_indices() {
        if at > 0 && in_piece == sizes[which % sizes.len()] {
            cuts.push(at);
            in_piece = 0;
            which += 1;
        }
        in_piece += 1;
    }
    cuts
}

pub fn run(data: &[u8], table: Option<Table>) {
    let mut case = decode(data, table);
    check(&case);
    if case.table != Table::DeepSeekV4_1 {
        return;
    }
    // The output again, read by token, with the tags the data picks spelled in other tokens.
    let written = |at: usize| data[at % data.len()] & 1 == 0;
    let pieces = quoting::at_tokens(TAG_TOKENS, &case.output);
    let (marked, starts, quoted) = quoting::quoting(TAG_TOKENS, &pieces, written);
    let output = std::mem::replace(&mut case.output, marked);
    case.cuts = starts;
    check(&case);
    let mut events = replay(&case, &case.cuts).events;
    quoted.unmark(&mut events);
    let said: String = events.iter().map(bytes_of).collect();
    let sent = output.replace('\u{FDD0}', "");
    breach("by-token-bytes", said == sent, || {
        format!("{}: {said:?} for {output:?}", describe(&case))
    });
}

pub fn events(case: &Case, cuts: &[usize]) -> Vec<Event<'static>> {
    replay(case, cuts).events
}

pub fn check(case: &Case) {
    let whole = replay(case, &[]);
    let pieces = replay(case, &case.cuts);
    for (which, replayed) in [("whole", &whole), ("pieces", &pieces)] {
        let conserved: String = replayed.events.iter().map(bytes_of).collect();
        breach("conservation", conserved == case.output, || {
            format!(
                "{}: the {which} replay does not conserve the output; its events carry {conserved:?}",
                describe(case)
            )
        });
        breach(
            "finish-last",
            matches!(replayed.events.last(), Some(Event::Finish { .. })),
            || {
                format!(
                    "{}: the {which} replay does not end with Finish",
                    describe(case)
                )
            },
        );
        check_well_formed(case, which, replayed);
    }
    let whole_said = Said::of(&whole.events);
    let pieces_said = Said::of(&pieces.events);
    breach("chunking", whole_said == pieces_said, || {
        format!(
            "{}: the pieces say something else than the whole: whole {whole_said:?}, pieces {pieces_said:?}",
            describe(case)
        )
    });
    check_adapters(case, &whole.events, &pieces.events);
}

fn declared_shared() -> Declared {
    static DECLARED: OnceLock<Declared> = OnceLock::new();
    DECLARED.get_or_init(declared).clone()
}

pub fn declared() -> Declared {
    let tool = |name: &str, parameters: Value| Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
    };
    Declared::of(&[
        tool(
            "get_weather",
            json!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            }}),
        ),
        tool(
            "change_drink",
            json!({"type": "object", "properties": {
                "drink_id": {"type": "string"},
                "new_preferences": {"type": "object"},
            }}),
        ),
    ])
}

pub fn declared_names() -> Vec<&'static str> {
    vec![
        "get_weather",
        "change_drink",
        "city",
        "days",
        "drink_id",
        "new_preferences",
    ]
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub dictionaries: usize,
    pub seeds: usize,
    pub missing: Vec<String>,
}

/// libFuzzer's longest dictionary word, in bytes: a longer entry it skips without a word.
pub const DICTIONARY_WORD_MAX: usize = 64;

fn dictionary_words(entry: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut rest = entry;
    while rest.len() > DICTIONARY_WORD_MAX {
        let mut at = DICTIONARY_WORD_MAX;
        while !rest.is_char_boundary(at) {
            at -= 1;
        }
        let (word, tail) = rest.split_at(at);
        words.push(word);
        rest = tail;
    }
    words.push(rest);
    words
}

pub fn prepare(root: &Path, out: &Path) -> Result<Prepared, String> {
    let dict = out.join("dict");
    fs::create_dir_all(&dict).map_err(|e| format!("{}: {e}", dict.display()))?;
    for (target, table) in TARGETS {
        let tables: Vec<Table> = match table {
            Some(table) => vec![*table],
            None => Table::ALL.to_vec(),
        };
        let path = dict.join(format!("{target}.dict"));
        let mut file = fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut entries: Vec<String> = Vec::new();
        for table in tables {
            let format = table.format();
            entries.extend(format.terminal_texts().map(str::to_owned));
        }
        entries.extend(declared_names().into_iter().map(str::to_owned));
        entries.extend(ATOMS.iter().map(|atom| (*atom).to_owned()));
        let mut words: Vec<&str> = entries
            .iter()
            .flat_map(|entry| dictionary_words(entry))
            .collect();
        words.sort_unstable();
        words.dedup();
        for word in words {
            writeln!(file, "{}", quoted(word)).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    let recorded = slices::recorded(root)?;
    let mut seeds = 0;
    for (table, slice) in &recorded.slices {
        let dir = out.join("seeds").join(table.name());
        fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(&slice.family);
        let seed = encode(*table, &slice.prompt, &slice.output)?;
        fs::write(&path, seed).map_err(|e| format!("{}: {e}", path.display()))?;
        seeds += 1;
    }
    Ok(Prepared {
        dictionaries: TARGETS.len(),
        seeds,
        missing: recorded.missing,
    })
}

const ATOMS: &[&str] = &[
    "{\"name\": \"get_weather\", \"arguments\": ",
    "{\"city\": \"Paris\", \"days\": 3}}",
    "\"arguments\"",
    "\"name\"",
    "city",
    "days",
    "Paris",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<function=",
    "<parameter=",
    "</parameter>",
    "</function>",
    " name=\"",
    " string=\"true\"",
    " key=\"",
    " type=\"string\"",
    " index=\"1\"",
    "call:",
    "<|\"|>",
    "[get_weather(city='Paris')]",
    "\\u00e9",
    "\\\"",
    "\u{fffd}",
];

fn quoted(entry: &str) -> String {
    let mut out = String::from("\"");
    for byte in entry.bytes() {
        match byte {
            b'"' | b'\\' => out.push_str(&format!("\\x{byte:02x}")),
            0x20..=0x7e => out.push(byte as char),
            _ => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push('"');
    out
}

struct Replayed {
    events: Vec<Event<'static>>,
}

/// Both replays of a case count their call ids from this nonce; an engine draws a random one, so
/// two engines would name the same call differently and the chunking check could not compare them.
const NONCE: &str = "0123456789abcdef00000000";

fn replay(case: &Case, cuts: &[usize]) -> Replayed {
    let Some(ids) = CallIds::from_nonce(NONCE) else {
        unreachable!("NONCE is not 24 hex characters")
    };
    let mut engine = Engine::with_call_ids(case.table.shared(), declared_shared(), ids);
    let mut out = Events::new();
    let mut events = Vec::new();
    let delta = |text: &'static str| Input::Delta {
        token_ids: &[],
        text,
        spans: &[],
    };
    feed(
        case,
        &mut engine,
        Input::Prompt {
            token_ids: &[],
            text: &case.prompt,
        },
        &mut out,
        &mut events,
    );
    let mut from = 0;
    for &cut in cuts.iter().chain(std::iter::once(&case.output.len())) {
        if cut > from {
            if case.empty_between {
                feed(case, &mut engine, delta(""), &mut out, &mut events);
            }
            feed(
                case,
                &mut engine,
                Input::Delta {
                    token_ids: &[],
                    text: &case.output[from..cut],
                    spans: &[],
                },
                &mut out,
                &mut events,
            );
            from = cut;
        }
    }
    if case.empty_between {
        feed(case, &mut engine, delta(""), &mut out, &mut events);
    }
    feed(
        case,
        &mut engine,
        Input::End {
            finish: case.finish.clone(),
        },
        &mut out,
        &mut events,
    );
    Replayed { events }
}

fn feed<'d>(
    case: &Case,
    engine: &mut Engine,
    input: Input<'d>,
    out: &mut Events<'d>,
    events: &mut Vec<Event<'static>>,
) {
    let step = input.clone();
    let fed = engine.feed(input, out);
    breach("feed-failed", fed.is_ok(), || {
        let why = fed
            .as_ref()
            .err()
            .map_or_else(String::new, ToString::to_string);
        format!("{}: feed of {step:?} failed: {why}", describe(case))
    });
    events.extend(out.drain().into_iter().map(Event::into_owned));
}

fn describe(case: &Case) -> String {
    format!(
        "table {} prompt {:?} output {:?} cuts {:?} empty_between {} finish {:?}",
        case.table.name(),
        case.prompt,
        case.output,
        case.cuts,
        case.empty_between,
        case.finish
    )
}

fn bytes_of<'a>(event: &'a Event<'_>) -> &'a str {
    match event {
        Event::Content(t) | Event::Reasoning(t) => &t.text,
        Event::Dropped { text, .. } | Event::Malformed { text, .. } => &text.text,
        Event::ToolCallStart { source, .. }
        | Event::ToolCallArguments { source, .. }
        | Event::ToolCallEnd { source, .. } => &source.text,
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => "",
    }
}

fn closes_an_open_string(so_far: &str, fragment: &str) -> bool {
    let mut inside = false;
    let mut escaped = false;
    for c in so_far.chars() {
        if !inside {
            inside = c == '"';
        } else if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            inside = false;
        }
    }
    if !inside {
        return false;
    }
    for c in fragment.chars() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return true;
        }
    }
    false
}

fn made_up_empty_string(json: &str, source: &str) -> bool {
    let json = json.strip_suffix(['}', ',', ']']).unwrap_or(json);
    if !json.ends_with("\"\"") {
        return false;
    }
    let member = json
        .strip_prefix('{')
        .or_else(|| json.strip_prefix(", "))
        .unwrap_or(json);
    let key = member
        .strip_prefix('"')
        .and_then(|rest| rest.split_once("\": "))
        .map(|(key, _)| key)
        .filter(|key| !key.is_empty());
    match key {
        Some(key) => source
            .replacen(key, "", 1)
            .chars()
            .all(|c| c.is_whitespace() || matches!(c, '=' | ':' | ',')),
        None => source.trim().is_empty(),
    }
}

/// `serde_json`'s `Value` refuses `9.99e999999` for its range alone, so `IgnoredAny` is used: it
/// walks the same grammar without converting numbers.
fn whole_json(text: &str) -> bool {
    serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
}

fn closed_structure(text: &str) -> bool {
    let text = text.trim();
    if text.is_empty() || (text.starts_with(['{', '[']) && !text.ends_with(['}', ']'])) {
        return false;
    }
    let mut open: Vec<char> = Vec::new();
    let mut inside = false;
    let mut escaped = false;
    for c in text.chars() {
        if inside {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                inside = false;
            }
        } else {
            match c {
                '"' => inside = true,
                '{' | '[' => open.push(c),
                '}' | ']' => {
                    let opener = if c == '}' { '{' } else { '[' };
                    if open.pop() != Some(opener) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    open.is_empty() && !inside
}

fn prefix_breach(so_far: &str) -> Option<&'static str> {
    Prefix::default().feed(so_far)?;
    let tolerated = matches!(
        PartialJson::default().parse(so_far, true),
        Ok((_, consumed)) if consumed == so_far.len()
    );
    Some(if tolerated {
        "tolerated-json"
    } else {
        "json-prefix"
    })
}

fn check_well_formed(case: &Case, which: &str, replayed: &Replayed) {
    let pythonic = matches!(
        case.table.format().call_syntax(),
        Some(CallSyntax::Pythonic(_))
    );
    let mut started: Vec<u32> = Vec::new();
    let mut ended: Vec<u32> = Vec::new();
    let mut arguments: Vec<(u32, String)> = Vec::new();
    let mut malformed_inside: Vec<u32> = Vec::new();
    let mut broke: Vec<u32> = Vec::new();
    let mut reasoning_open = false;
    let mut finished = false;
    // Whether the last event was a `Malformed` of no bytes for a call or string that the stop, the
    // call's marker or a sibling's tag closed; the next fragment may then close the string with no
    // output byte behind it.
    let mut after_the_stops_word = false;
    for (at, event) in replayed.events.iter().enumerate() {
        let place = || format!("{} ({which}), event {at}: {event:?}", describe(case));
        breach("after-finish", !finished, || {
            format!("{}: an event after Finish", place())
        });
        let stop_closed = std::mem::take(&mut after_the_stops_word);
        match event {
            Event::ToolCallStart { index, .. } => {
                breach("second-start", !started.contains(index), || {
                    format!("{}: a second start", place())
                });
                started.push(*index);
                arguments.push((*index, String::new()));
            }
            Event::ToolCallArguments {
                index,
                json,
                source,
            } => {
                breach("arguments-before-start", started.contains(index), || {
                    format!("{}: arguments before the call's start", place())
                });
                breach("arguments-after-end", !ended.contains(index), || {
                    format!("{}: arguments after the call's end", place())
                });
                if let Some((_, so_far)) = arguments.iter_mut().find(|(i, _)| i == index) {
                    breach(
                        "made-up-quote",
                        !closes_an_open_string(so_far, json)
                            || !source.text.trim().is_empty()
                            || stop_closed,
                        || {
                            format!(
                                "{}: the fragment {json:?} closes a string with no byte of the output behind it",
                                place()
                            )
                        },
                    );
                    let member = json
                        .strip_prefix('{')
                        .or_else(|| json.strip_prefix(", "))
                        .unwrap_or(json);
                    breach(
                        "empty-key-member",
                        !(member.starts_with("\"\": ") && !source.text.contains("\"\"")),
                        || {
                            format!(
                                "{}: the fragment {json:?} writes a member under an empty key the output did not write",
                                place()
                            )
                        },
                    );
                    breach(
                        "made-up-empty-string",
                        !made_up_empty_string(json, &source.text),
                        || {
                            format!(
                                "{}: the fragment {json:?} writes an empty string with no byte of a value behind it",
                                place()
                            )
                        },
                    );
                    so_far.push_str(json);
                    if broke.contains(index) {
                        breach("verbatim-after-break", json == &source.text, || {
                            format!(
                                "{}: the fragment {json:?} after the break is not the model's bytes as written",
                                place()
                            )
                        });
                    } else if let Some(name) = prefix_breach(so_far) {
                        breach(name, false, || {
                            format!(
                                "{}: the arguments so far, {so_far:?}, are no prefix of JSON a strict reader accepts",
                                place()
                            )
                        });
                    }
                }
            }
            Event::ToolCallEnd { index, source, .. } => {
                breach("end-before-start", started.contains(index), || {
                    format!("{}: an end before the call's start", place())
                });
                breach("second-end", !ended.contains(index), || {
                    format!("{}: a second end", place())
                });
                ended.push(*index);
                if !malformed_inside.contains(index) {
                    let so_far = arguments
                        .iter()
                        .find(|(i, _)| i == index)
                        .map(|(_, so_far)| so_far.as_str())
                        .unwrap_or_default();
                    if so_far.is_empty() {
                        breach("empty-arguments", false, || {
                            format!(
                                "{}: the call ended with no arguments fragment at all",
                                place()
                            )
                        });
                    } else if closed_structure(so_far) {
                        breach("tolerated-json", whole_json(so_far), || {
                            format!(
                                "{}: the call ended with arguments whose shape closed but which JSON refuses: {so_far:?}",
                                place()
                            )
                        });
                    } else {
                        breach("whole-json", whole_json(so_far), || {
                            format!(
                                "{}: the call ended with arguments that are the prefix of a value that never closed: {so_far:?}",
                                place()
                            )
                        });
                    }
                }
                if pythonic && source.text.is_empty() {
                    let so_far = arguments
                        .iter()
                        .find(|(i, _)| i == index)
                        .map(|(_, so_far)| so_far.as_str())
                        .unwrap_or_default();
                    breach("pythonic-cut-call-closed", !whole_json(so_far), || {
                        format!(
                            "{}: a pythonic call ended without its `)` with arguments {so_far:?}: a cut call's object stays open",
                            place()
                        )
                    });
                }
            }
            Event::Malformed { text, why } => {
                let stops_word = matches!(
                    why,
                    MalformedReason::OpenAtTheStop
                        | MalformedReason::OpenAtTheMarker
                        | MalformedReason::OpenAtASiblingsTag
                ) && text.text.is_empty();
                after_the_stops_word = stops_word;
                // A word of a reading that costs the call nothing (a closing tag that names
                // nothing open, ignored): the call stays whole, and its end checks its arguments
                // as for a call no word was said about. No quote with nothing behind it follows.
                let costs_nothing =
                    matches!(why, MalformedReason::StrayClosingTag) && text.text.is_empty();
                for index in &started {
                    if !ended.contains(index)
                        && !malformed_inside.contains(index)
                        && !stops_word
                        && !costs_nothing
                    {
                        malformed_inside.push(*index);
                    }
                    if !ended.contains(index)
                        && *why == MalformedReason::InvalidArguments
                        && text.text.is_empty()
                        && !broke.contains(index)
                    {
                        broke.push(*index);
                    }
                }
            }
            Event::ReasoningStart => {
                breach("reasoning-reopened", !reasoning_open, || {
                    format!("{}: reasoning already open", place())
                });
                reasoning_open = true;
            }
            Event::Reasoning(_) => {
                breach("reasoning-outside", reasoning_open, || {
                    format!("{}: reasoning outside a region", place())
                });
            }
            Event::ReasoningEnd => {
                breach("reasoning-closed-twice", reasoning_open, || {
                    format!("{}: no reasoning open", place())
                });
                reasoning_open = false;
            }
            Event::Finish { tool_calls, .. } => {
                breach(
                    "finish-count",
                    *tool_calls as usize == started.len(),
                    || {
                        format!(
                            "{}: the finish counts {tool_calls} calls, {} started",
                            place(),
                            started.len()
                        )
                    },
                );
                finished = true;
            }
            Event::Content(_) | Event::Dropped { .. } => {}
        }
    }
    let place = format!("{} ({which})", describe(case));
    breach("no-finish", finished, || format!("{place}: no Finish"));
    breach("reasoning-left-open", !reasoning_open, || {
        format!("{place}: reasoning left open")
    });
    breach("call-without-end", started.len() == ended.len(), || {
        format!(
            "{place}: {} calls started, {} ended",
            started.len(),
            ended.len()
        )
    });
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Said {
    content: String,
    reasoning: Vec<String>,
    dropped: Vec<(DropReason, String)>,
    malformed: Vec<(MalformedReason, String)>,
    calls: Vec<(u32, String, String)>,
    arguments: Vec<(u32, String)>,
    ended: Vec<u32>,
    finish: Option<(FinishReason, u32, u32)>,
}

impl Said {
    fn of(events: &[Event]) -> Self {
        let mut said = Self::default();
        let mut region_open = false;
        for event in events {
            match event {
                Event::Content(t) => said.content.push_str(&t.text),
                Event::ReasoningStart => {
                    said.reasoning.push(String::new());
                    region_open = true;
                }
                Event::Reasoning(t) => {
                    if !region_open {
                        said.reasoning.push(String::new());
                        region_open = true;
                    }
                    if let Some(region) = said.reasoning.last_mut() {
                        region.push_str(&t.text);
                    }
                }
                Event::ReasoningEnd => region_open = false,
                Event::Dropped { text, why } => joined_by(&mut said.dropped, why, &text.text),
                Event::Malformed { text, why } => joined_by(&mut said.malformed, why, &text.text),
                Event::ToolCallStart {
                    index, id, name, ..
                } => {
                    said.calls.push((*index, id.clone(), name.clone()));
                    said.arguments.push((*index, String::new()));
                }
                Event::ToolCallArguments { index, json, .. } => {
                    if let Some((_, so_far)) = said.arguments.iter_mut().find(|(i, _)| i == index) {
                        so_far.push_str(json);
                    }
                }
                Event::ToolCallEnd { index, .. } => said.ended.push(*index),
                Event::Finish {
                    reason,
                    tool_calls,
                    reasoning_tokens,
                } => said.finish = Some((reason.clone(), *tool_calls, *reasoning_tokens)),
            }
        }
        said
    }
}

fn joined_by<R: Clone + PartialEq>(list: &mut Vec<(R, String)>, why: &R, text: &str) {
    match list.iter_mut().find(|(reason, _)| reason == why) {
        Some((_, joined)) => joined.push_str(text),
        None => list.push((why.clone(), text.to_string())),
    }
}

fn check_adapters(case: &Case, whole: &[Event], pieces: &[Event]) {
    let message = chat::message(0, whole);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<(u32, Option<String>, String)> = Vec::new();
    for choice in pieces
        .iter()
        .cloned()
        .filter_map(|event| chat::into_delta(0, event))
    {
        if let Some(text) = &choice.delta.content {
            content.push_str(text);
        }
        if let Some(text) = &choice.delta.reasoning_content {
            reasoning.push_str(text);
        }
        for call in choice.delta.tool_calls.iter().flatten() {
            let at = match calls.iter().position(|(index, _, _)| *index == call.index) {
                Some(at) => at,
                None => {
                    calls.push((call.index, None, String::new()));
                    calls.len() - 1
                }
            };
            if let Some(function) = &call.function {
                if let Some(name) = &function.name {
                    calls[at].1 = Some(name.clone());
                }
                if let Some(arguments) = &function.arguments {
                    calls[at].2.push_str(arguments);
                }
            }
        }
    }
    if content.trim().is_empty() {
        content.clear();
    }
    let message_content = message.message.content.clone().unwrap_or_default();
    breach("chat-content", message_content == content, || {
        format!(
            "{}: the chat stream's content {content:?} is not the message's {message_content:?}",
            describe(case)
        )
    });
    let message_reasoning = message
        .message
        .reasoning_content
        .clone()
        .unwrap_or_default();
    breach("chat-reasoning", message_reasoning == reasoning, || {
        format!(
            "{}: the chat stream's reasoning {reasoning:?} is not the message's {message_reasoning:?}",
            describe(case)
        )
    });
    let message_calls: Vec<(u32, Option<String>, String)> = message
        .message
        .tool_calls
        .iter()
        .flatten()
        .enumerate()
        .map(|(index, call)| {
            (
                index as u32,
                Some(call.function.name.clone()),
                call.function.arguments.clone().unwrap_or_default(),
            )
        })
        .collect();
    breach("chat-calls", message_calls == calls, || {
        format!(
            "{}: the chat stream's calls {calls:?} are not the message's {message_calls:?}",
            describe(case)
        )
    });

    let mut stream = messages::Stream::new();
    let mut out = Vec::new();
    let mut stop = None;
    for event in pieces {
        if let Some(reason) = stream.feed(event, &mut out) {
            stop = Some(reason);
        }
    }
    stream.close(&mut out);
    let output = messages::output(whole);
    let output_stop = serde_json::to_string(&output.stop_reason).ok();
    let stream_stop = serde_json::to_string(&stop).ok();
    breach("messages-stop", output_stop == stream_stop, || {
        format!(
            "{}: the Messages stream's stop reason {stream_stop:?} is not the output's {output_stop:?}",
            describe(case)
        )
    });

    let mut stream = responses::Stream::new("resp");
    let mut out = Vec::new();
    for event in pieces {
        stream.feed(event, &mut out);
    }
    stream.close(&mut out);
    let _ = responses::output("resp", whole);
}

#[cfg(test)]
mod tests {
    use symphony::{CallEnd, Text};

    use super::*;

    fn fixtures() -> Option<std::path::PathBuf> {
        let root = slices::root();
        if root.is_none() {
            eprintln!(
                "skipping: {} is not set; point it at the tree `bellwether unpack` writes",
                slices::ENV
            );
        }
        root
    }

    fn recorded_slices(root: &Path) -> Result<Recorded, String> {
        let recorded = slices::recorded(root)?;
        for notice in &recorded.missing {
            eprintln!("skipping {notice}");
        }
        if recorded.slices.is_empty() {
            return Err(format!(
                "none of the eight groups is recorded under {}",
                root.display()
            ));
        }
        for group in &slices::GROUPS {
            let families: Vec<&str> = recorded
                .slices
                .iter()
                .filter(|(table, _)| table.name() == group.table)
                .map(|(_, slice)| slice.family.as_str())
                .collect();
            if families.is_empty() {
                continue;
            }
            println!("{}: {}", group.table, families.join(", "));
            for family in ["plain", "one_call", "parallel_calls", "malformed"] {
                if !families.contains(&family) {
                    return Err(format!(
                        "{}: no {family} slice among {families:?}",
                        group.table
                    ));
                }
            }
        }
        Ok(recorded)
    }

    #[test]
    fn every_recorded_slice_holds_the_contract() -> Result<(), String> {
        let Some(root) = fixtures() else {
            return Ok(());
        };
        for (table, slice) in &recorded_slices(&root)?.slices {
            let data = encode(*table, &slice.prompt, &slice.output)?;
            let case = decode(&data, None);
            assert_eq!(case.table, *table, "{}", slice.family);
            assert_eq!(case.prompt, slice.prompt, "{}", slice.family);
            assert_eq!(case.output, slice.output, "{}", slice.family);
            assert!(
                !case.cuts.is_empty(),
                "{}: a seed replays in pieces",
                slice.family
            );
            check(&case);
            check(&decode(&data, Some(*table)));
            if slice.family == "malformed" {
                let whole = replay(&case, &[]);
                assert!(
                    whole.events.iter().any(|event| matches!(
                        event,
                        Event::Malformed { why, .. } if *why != MalformedReason::UnknownTool
                    )),
                    "{}: the malformed slice reads whole: {:?}",
                    table.name(),
                    slice.output
                );
            }
        }
        Ok(())
    }

    fn word_len(line: &str) -> usize {
        let inner = line.trim_matches('"');
        inner
            .split("\\x")
            .enumerate()
            .map(|(i, part)| {
                if i == 0 {
                    part.len()
                } else {
                    1 + part.len().saturating_sub(2)
                }
            })
            .sum()
    }

    #[test]
    fn the_seeds_prepare_writes_decode_as_the_slices() -> Result<(), String> {
        let Some(root) = fixtures() else {
            return Ok(());
        };
        let recorded = recorded_slices(&root)?;
        let out =
            std::env::temp_dir().join(format!("symphony-fuzz-prepare-{}", std::process::id()));
        let prepared = prepare(&root, &out)?;
        assert_eq!(prepared.dictionaries, TARGETS.len());
        assert_eq!(prepared.seeds, recorded.slices.len());
        assert_eq!(prepared.missing, recorded.missing);
        for (table, slice) in &recorded.slices {
            let family = slice.family.as_str();
            let path = out.join("seeds").join(table.name()).join(family);
            let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            for case in [decode(&data, None), decode(&data, Some(*table))] {
                assert_eq!(case.table, *table, "{family}");
                assert_eq!(case.prompt, slice.prompt, "{family}");
                assert_eq!(case.output, slice.output, "{family}");
                assert_eq!(case.finish, EngineFinish::Stop, "{family}");
                assert!(!case.cuts.is_empty(), "{family}: a seed replays in pieces");
            }
        }
        fs::remove_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        Ok(())
    }

    #[test]
    fn the_dictionaries_prepare_writes_fit_libfuzzers_words() -> Result<(), String> {
        let out = std::env::temp_dir().join(format!("symphony-fuzz-dict-{}", std::process::id()));
        let empty = out.join("empty-tree");
        fs::create_dir_all(&empty).map_err(|e| format!("{}: {e}", empty.display()))?;
        let prepared = prepare(&empty, &out.join("prepared"))?;
        assert_eq!((prepared.dictionaries, prepared.seeds), (TARGETS.len(), 0));
        assert_eq!(prepared.missing.len(), slices::GROUPS.len());
        let out_dir = out.join("prepared");
        for (target, table) in TARGETS {
            let path = out_dir.join("dict").join(format!("{target}.dict"));
            let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            assert!(text.lines().count() > 1, "{target}: an empty dictionary");
            for line in text.lines() {
                assert!(
                    word_len(line) <= DICTIONARY_WORD_MAX,
                    "{target}: {line} is longer than a dictionary word"
                );
            }
            let mut once: Vec<&str> = text.lines().collect();
            once.sort_unstable();
            once.dedup();
            assert_eq!(
                once.len(),
                text.lines().count(),
                "{target}: a word is written twice"
            );
            let tables: Vec<Table> = match table {
                Some(table) => vec![*table],
                None => Table::ALL.to_vec(),
            };
            for table in tables {
                for terminal in table.format().terminal_texts() {
                    let words = dictionary_words(terminal);
                    assert_eq!(words.concat(), terminal, "{target}: a byte is lost");
                    for word in words {
                        let line = quoted(word);
                        assert!(
                            text.lines().any(|written| written == line),
                            "{target}: {word:?} of {terminal:?} is not in the dictionary"
                        );
                    }
                }
            }
        }
        fs::remove_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        Ok(())
    }

    #[test]
    fn an_entry_longer_than_a_word_is_cut_on_character_boundaries() {
        let fits = "a".repeat(DICTIONARY_WORD_MAX);
        assert_eq!(dictionary_words("<tool_call>"), ["<tool_call>"]);
        assert_eq!(dictionary_words(&fits), [fits.as_str()]);
        let over = format!("{fits}b");
        assert_eq!(dictionary_words(&over), [fits.as_str(), "b"]);
        let spaced = format!("{} b", &fits[1..]);
        assert_eq!(
            dictionary_words(&spaced),
            [&spaced[..DICTIONARY_WORD_MAX], "b"]
        );
        let across = format!("{}\u{ff5c}>", &fits[1..]);
        assert_eq!(dictionary_words(&across), [&fits[1..], "\u{ff5c}>"]);
        let two_before = format!("{}\u{ff5c}>", &fits[2..]);
        assert_eq!(dictionary_words(&two_before), [&fits[2..], "\u{ff5c}>"]);
        let three_before = format!("{}\u{1f600}>", &fits[3..]);
        assert_eq!(dictionary_words(&three_before), [&fits[3..], "\u{1f600}>"]);
        let long = "\u{ff5c}".repeat(50);
        let words = dictionary_words(&long);
        let lengths: Vec<usize> = words.iter().map(|word| word.len()).collect();
        assert_eq!(lengths, [63, 63, 24]);
        assert_eq!(words.concat(), long);
    }

    fn breach_in(table: Table, events: Vec<Event<'static>>) -> Option<String> {
        assert!(
            allowances().is_empty(),
            "the harness's own tests run with SYMPHONY_FUZZ_ALLOW unset; it allows {:?}",
            allowances()
        );
        let case = Case {
            table,
            prompt: String::new(),
            output: String::new(),
            cuts: Vec::new(),
            empty_between: false,
            finish: EngineFinish::Stop,
        };
        let replayed = Replayed { events };
        let outcome = std::panic::catch_unwind(|| check_well_formed(&case, "synthetic", &replayed));
        let payload = outcome.err()?;
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()));
        match message.as_deref().and_then(|m| m.strip_prefix("breach ")) {
            Some(rest) => rest.split(':').next().map(str::to_string),
            None => std::panic::resume_unwind(payload),
        }
    }

    fn start(index: u32) -> Event<'static> {
        Event::ToolCallStart {
            index,
            id: format!("call_{index}"),
            name: "get_weather".to_string(),
            source: Text::uncounted("<tool_call>"),
        }
    }

    fn arguments(index: u32, json: &str, source: &str) -> Event<'static> {
        Event::ToolCallArguments {
            index,
            json: json.to_string().into(),
            source: Text::uncounted(source.to_string()),
        }
    }

    fn end(index: u32, source: &str) -> Event<'static> {
        Event::ToolCallEnd {
            index,
            source: Text::uncounted(source.to_string()),
            ended: CallEnd::Closed,
        }
    }

    fn malformed() -> Event<'static> {
        Event::Malformed {
            text: Text::uncounted(""),
            why: MalformedReason::UnterminatedRegion,
        }
    }

    fn finish(tool_calls: u32) -> Event<'static> {
        Event::Finish {
            reason: FinishReason::ToolCalls,
            tool_calls,
            reasoning_tokens: 0,
        }
    }

    #[test]
    fn a_call_the_streams_end_closed_keeps_the_whole_json_promise() {
        let cut = || {
            vec![
                start(0),
                arguments(0, "{\"city\": \"Par", "{\"city\": \"Par"),
            ]
        };
        let mut without_a_word = cut();
        without_a_word.extend([end(0, ""), finish(1)]);
        assert_eq!(
            breach_in(Table::Qwen3Tagged, without_a_word).as_deref(),
            Some("whole-json")
        );
        let mut said = cut();
        said.extend([malformed(), end(0, ""), finish(1)]);
        assert_eq!(breach_in(Table::Qwen3Tagged, said), None);
        let mut whole = cut();
        whole.extend([
            arguments(0, "is\"}", "is</parameter>"),
            end(0, ""),
            finish(1),
        ]);
        assert_eq!(breach_in(Table::Qwen3Tagged, whole), None);
    }

    #[test]
    fn a_quote_that_closes_a_value_carries_a_byte_of_the_output() {
        let open = || {
            vec![
                start(0),
                arguments(0, "{\"city\": \"Par", "{\"city\": \"Par"),
            ]
        };
        for source in ["", "\n"] {
            let mut made_up = open();
            made_up.extend([arguments(0, "\"}", source), end(0, ""), finish(1)]);
            assert_eq!(
                breach_in(Table::Qwen3Tagged, made_up).as_deref(),
                Some("made-up-quote"),
                "source {source:?}"
            );
        }
        let mut closed = open();
        closed.extend([
            arguments(0, "\"}", "</parameter>\n</function>"),
            end(0, "</tool_call>"),
            finish(1),
        ]);
        assert_eq!(breach_in(Table::Qwen3Tagged, closed), None);
        let mut at_a_sibling = open();
        at_a_sibling.extend([
            Event::Malformed {
                text: Text::uncounted(""),
                why: MalformedReason::OpenAtASiblingsTag,
            },
            arguments(0, "\"", ""),
            arguments(0, ", \"days\": 3", "<days>3</days>"),
            arguments(0, "}", ""),
            end(0, "</invoke>"),
            finish(1),
        ]);
        assert_eq!(breach_in(Table::MinimaxM3, at_a_sibling), None);
        assert!(closes_an_open_string("{\"a\": \"x", "\""));
        assert!(closes_an_open_string("{\"a\": \"x\\\"", "y\""));
        assert!(!closes_an_open_string("{\"a\": \"x\"", "}"));
        assert!(!closes_an_open_string("{\"a\": \"x", "\\\""));
    }

    #[test]
    fn a_member_under_an_empty_key_is_the_models_or_a_breach() {
        let models = vec![
            start(0),
            arguments(0, "{", "{"),
            arguments(0, "\"\": ", "\"\": "),
            arguments(0, "\"Paris\"}", "\"Paris\"}"),
            end(0, "</tool_call>"),
            finish(1),
        ];
        assert_eq!(breach_in(Table::Qwen3, models), None);
        let whole = vec![
            start(0),
            arguments(0, "{\"\": \"Paris\"}", "{\"\": \"Paris\"}"),
            end(0, "</tool_call>"),
            finish(1),
        ];
        assert_eq!(breach_in(Table::Qwen3, whole), None);
        for (json, source) in [
            ("\"\": ", ":"),
            ("\"\": ", "<parameter=>"),
            ("\"\": ", ""),
            ("{\"\": \"", "<parameter=>"),
            (", \"\": 1", "<arg_key></arg_key><arg_value>1</arg_value>"),
        ] {
            let readers = vec![
                start(0),
                arguments(0, "{\"a\": 1", "{\"a\": 1"),
                arguments(0, json, source),
                arguments(0, "}", "}"),
                end(0, ""),
                finish(1),
            ];
            assert_eq!(
                breach_in(Table::Gemma4, readers).as_deref(),
                Some("empty-key-member"),
                "fragment {json:?} with source {source:?}"
            );
        }
    }

    #[test]
    fn an_empty_string_carries_a_byte_of_the_output() {
        let first = || {
            vec![
                start(0),
                arguments(0, "{\"city\": \"Paris\"", "city='Paris'"),
            ]
        };
        for (json, source) in [
            (", \"days\": \"\"", ", days="),
            (", \"days\": \"\"", "days:"),
            (", \"days\": \"\"", "\n"),
        ] {
            let mut made_up = first();
            made_up.extend([
                arguments(0, json, source),
                arguments(0, "}", ""),
                end(0, ")"),
                finish(1),
            ]);
            assert_eq!(
                breach_in(Table::Lfm2_5, made_up).as_deref(),
                Some("made-up-empty-string"),
                "fragment {json:?} with source {source:?}"
            );
        }
        for (json, source) in [
            (", \"days\": \"\"", ", days=\"\""),
            (", \"days\": \"\"", ", days=''"),
            (", \"days\": \"\"", "\n<parameter=days>\n</parameter>"),
            (
                ", \"days\": \"\"",
                "<arg_key>days</arg_key><arg_value></arg_value>",
            ),
            (", \"days\": \"\"", ", \"days\": \"\""),
        ] {
            let mut written = first();
            written.extend([
                arguments(0, json, source),
                arguments(0, "}", ")"),
                end(0, "]"),
                finish(1),
            ]);
            assert_eq!(
                breach_in(Table::Lfm2_5, written),
                None,
                "fragment {json:?} with source {source:?}"
            );
        }
        for (before, json, source, close) in [
            ("{\"city\": ", "\"\"", "", "}"),
            ("{\"city\": ", "\"\"", " ", "}"),
            ("{\"tags\": ", "[\"\"", "", "]}"),
        ] {
            let lone = vec![
                start(0),
                arguments(0, before, before),
                arguments(0, json, source),
                arguments(0, close, close),
                end(0, ""),
                finish(1),
            ];
            assert_eq!(
                breach_in(Table::Gemma4, lone).as_deref(),
                Some("made-up-empty-string"),
                "fragment {json:?} with source {source:?}"
            );
        }
        let written = vec![
            start(0),
            arguments(0, "{\"city\": ", "{\"city\": "),
            arguments(0, "\"\"", "</parameter>"),
            arguments(0, "}", "</function>"),
            end(0, "</tool_call>"),
            finish(1),
        ];
        assert_eq!(breach_in(Table::Qwen3Tagged, written), None);
        assert!(made_up_empty_string("{\"city\": \"\"", "city="));
        assert!(!made_up_empty_string("{\"city\": \"\"", "city=\"\""));
        assert!(!made_up_empty_string("{\"city\": \"x\"", ""));
        assert!(made_up_empty_string("{\"city\": \"\"}", "city="));
        assert!(made_up_empty_string(", \"city\": \"\",", "city="));
        assert!(made_up_empty_string("\"tags\": [\"\"]", "tags="));
        assert!(made_up_empty_string("[\"\"]", " "));
        assert!(!made_up_empty_string("{\"city\": \"\"}", "city=\"\""));
        assert!(!made_up_empty_string("\"tags\": [\"\"]", "tags=[\"\"]"));
    }

    #[test]
    fn the_json_syntaxes_own_empty_key_holds_in_pieces() -> Result<(), String> {
        let output = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"\": \"Paris\"}}\n</tool_call>";
        let data = encode(Table::Qwen3, "", output)?;
        let case = decode(&data, Some(Table::Qwen3));
        assert!(!case.cuts.is_empty());
        check(&case);
        Ok(())
    }

    #[test]
    fn the_whole_json_judge_is_the_syntax_not_a_readers_number_range() -> Result<(), String> {
        for whole in [
            "9.99e999999",
            "8888E8888",
            "{\"days\": -1e999}",
            "{}",
            "[1, 2]",
            "\"x\"",
            "null",
            "{\"a\": \"\\ud800\"}",
        ] {
            assert!(whole_json(whole), "{whole}");
        }
        for refused in [
            "84.",
            "0e",
            "1e+",
            "-",
            "nu",
            "{\"a\": ,}",
            "{\"a\": 1,}",
            "[,,]",
            "\"\\h\"",
            "\"\\u0l\"",
            "{\"a\": \"b",
            "",
            "{\"a\":\u{b}1}",
            "\"a\nb\"",
            "{\"a\": \"b\tc\"}",
        ] {
            assert!(!whole_json(refused), "{refused:?}");
        }
        let output = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"days\": 9.99e999999}}\n</tool_call>";
        let data = encode(Table::Qwen3, "", output)?;
        check(&decode(&data, Some(Table::Qwen3)));
        Ok(())
    }

    #[test]
    fn the_whole_json_promise_names_its_three_breaches() {
        let ended_with = |json: &str| {
            let mut events = vec![start(0)];
            if !json.is_empty() {
                events.push(arguments(0, json, json));
            }
            events.extend([end(0, "</tool_call>"), finish(1)]);
            breach_in(Table::Qwen3, events)
        };
        assert_eq!(ended_with("").as_deref(), Some("empty-arguments"));
        for tolerated in [
            "{\"city\": \"Paris\", \"days\": ,}",
            "{\"a\": 1,}",
            "\"\\h\"",
            "0e",
            "n",
            "1.",
        ] {
            assert_eq!(
                ended_with(tolerated).as_deref(),
                Some("tolerated-json"),
                "{tolerated:?}"
            );
        }
        for prefix in [
            "{\"city\": \"Par",
            "{\"city\": \"Paris\"",
            "[1, [2",
            "\"Par",
        ] {
            assert_eq!(
                ended_with(prefix).as_deref(),
                Some("whole-json"),
                "{prefix:?}"
            );
        }
        for whole in ["{\"city\": \"Paris\"}", "{}", "[]", "1", "\"x\""] {
            assert_eq!(ended_with(whole), None, "{whole:?}");
        }
        assert!(closed_structure("{\"a\": \"}\"}") && !closed_structure("{\"a\": \"}\""));
        assert!(!closed_structure("}") && !closed_structure("{]") && !closed_structure("  "));
    }

    #[test]
    fn a_fragments_breach_is_named_by_what_the_partial_parser_makes_of_it() {
        let past_the_bound = format!("{{\"a\": {}", "[".repeat(33));
        for (so_far, name) in [
            (past_the_bound.as_str(), "json-prefix"),
            ("{\"a\": 1}x", "json-prefix"),
            ("{\"a\": [\"\\u1\"]", "tolerated-json"),
            ("{\"a\": [1,]", "tolerated-json"),
        ] {
            assert_eq!(prefix_breach(so_far), Some(name), "{so_far:?}");
            let events = vec![
                start(0),
                arguments(0, so_far, so_far),
                end(0, "</tool_call>"),
                finish(1),
            ];
            assert_eq!(
                breach_in(Table::Qwen3, events).as_deref(),
                Some(name),
                "{so_far:?}"
            );
        }
        for taken in [
            "{\"a\": [1,",
            "{\"a\": \"\\u1",
            "{\"a\": 1.",
            "{\"a\": -",
            "",
            "  ",
        ] {
            assert_eq!(prefix_breach(taken), None, "{taken:?}");
        }
    }

    #[test]
    fn the_events_of_both_replays_are_the_streams_a_reader_sees() -> Result<(), String> {
        let output = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let case = decode(&encode(Table::Qwen3, "", output)?, Some(Table::Qwen3));
        let (whole, pieces) = (events(&case, &[]), events(&case, &case.cuts));
        assert!(
            pieces.len() > whole.len(),
            "the pieces come as the deltas arrive"
        );
        for replay in [&whole, &pieces] {
            let conserved: String = replay.iter().map(bytes_of).collect();
            assert_eq!(conserved, output);
            assert!(matches!(
                replay.last(),
                Some(Event::Finish { tool_calls: 1, .. })
            ));
        }
        Ok(())
    }

    #[test]
    fn a_pythonic_call_that_ended_without_its_close_said_so_and_stays_open() {
        let closed_for_it = vec![
            start(0),
            arguments(0, "{\"city\": \"Paris\"}", "city='Paris'"),
            end(0, ""),
            finish(1),
        ];
        assert_eq!(
            breach_in(Table::Lfm2_5, closed_for_it).as_deref(),
            Some("pythonic-cut-call-closed")
        );
        let said_and_closed = vec![
            start(0),
            arguments(0, "{\"city\": \"Paris\"", "city='Paris'"),
            malformed(),
            arguments(0, "}", ""),
            end(0, ""),
            finish(1),
        ];
        assert_eq!(
            breach_in(Table::Lfm2_5, said_and_closed).as_deref(),
            Some("pythonic-cut-call-closed")
        );
        let said = vec![
            start(0),
            arguments(0, "{\"city\": \"Paris\"", "city='Paris'"),
            malformed(),
            end(0, ""),
            finish(1),
        ];
        assert_eq!(breach_in(Table::Lfm2_5, said), None);
        let closed_itself = vec![
            start(0),
            arguments(0, "{\"city\": \"Paris\"}", "city='Paris')"),
            end(0, ")"),
            finish(1),
        ];
        assert_eq!(breach_in(Table::Lfm2_5, closed_itself), None);
        let tagged = vec![start(0), arguments(0, "{}", ""), end(0, ""), finish(1)];
        assert_eq!(breach_in(Table::Qwen3Tagged, tagged), None);
    }

    #[test]
    fn short_bytes_are_an_output_read_whole() {
        let case = decode(b"Hello", Some(Table::Qwen3));
        assert_eq!(case.output, "Hello");
        assert!(case.cuts.is_empty() && case.prompt.is_empty());
        assert_eq!(case.finish, EngineFinish::Stop);
        check(&case);
        check(&decode(b"", None));
    }

    #[test]
    fn the_nonce_is_one_the_engine_takes() {
        assert!(CallIds::from_nonce(NONCE).is_some(), "{NONCE}");
    }

    #[test]
    fn the_plan_cuts_on_character_boundaries_in_the_sizes_given() {
        assert_eq!(plan("héllo wörld", &[2, 3]), vec![3, 6, 8, 12]);
        assert_eq!(plan("ab", &[5]), Vec::<usize>::new());
    }

    #[test]
    fn the_targets_name_the_tables_their_files_fuzz() -> Result<(), String> {
        for (name, table) in TARGETS {
            let path =
                Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("fuzz_targets/{name}.rs"));
            let source =
                fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let spelled = match table {
                Some(table) => format!("Some(Table::{table:?})"),
                None => "None".to_string(),
            };
            assert!(source.contains(&spelled), "{name}: expected {spelled}");
        }
        Ok(())
    }
}
